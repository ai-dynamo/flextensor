# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Real spawned SHM follower: one compressed payload and coordinated lifetime."""

from __future__ import annotations

import hashlib
import itertools
import multiprocessing
import traceback
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import torch

from flextensor import SharedOffloadSession, get_offload_manager
from flextensor.compression import runtime
from flextensor.state_handler import TensorManagerState
from tests.integration.L0_cpu_ans.test_model import Model, _config, _drive, _force_winners

if TYPE_CHECKING:
    from flextensor.offload_manager import OffloadManager

pytestmark = pytest.mark.gpu_sm_min_80


def _meta_model() -> Model:
    with torch.device("meta"):
        return Model()


def _unexpected_creator() -> Model:
    raise AssertionError("Follower must not load checkpoint weights")


def _assert_shared_state(manager: OffloadManager) -> None:
    tm = manager.get_tensor_manager()
    ans = tm.tensor_layer_loader.allocation_controller.ans_transfer
    assert ans.blocks
    # The creator/follower role is consumed by construction; SHM backing persists.
    assert tm.use_shm and not tm.load_from_shm
    expected = {
        label: {
            "metadata": block.metadata.to_dict(),
            "sha256": hashlib.sha256(block.payload.numpy()).hexdigest(),
            "buffer_bytes": ans.capacity,
        }
        for label, block in ans.blocks.items()
    }
    exported = tm.export_state()
    for state in (tm.tensor_manager_state, exported):
        assert state.ans_block_descriptors == expected
        assert state.to_dict()["version"] == 5
    # State export rebuilds restored tensor IDs before serialization for another process.
    assert TensorManagerState.from_dict(exported.to_dict()).ans_block_descriptors == expected


def _follower(namespace: str, connection: Any) -> None:
    torch.set_num_threads(1)
    session = SharedOffloadSession(namespace, wait_timeout=30)
    try:
        proxy = session.offload_from_profile(
            "/unused-follower-profile",
            config=_config("allocation_block_transfer"),
            name="weights",
            creator_model_factory=_unexpected_creator,
            follower_model_factory=_meta_model,
        )
        manager = get_offload_manager("weights")
        ans = manager._tensor_manager.tensor_layer_loader.allocation_controller.ans_transfer
        assert ans.blocks and all(not block.shm_creator for block in ans.segments.values())
        _assert_shared_state(manager)
        value = torch.ones(2, 1024, device="cuda")
        reference = Model().cuda()
        with torch.no_grad():
            expected = reference(value)
            for _ in range(3):
                torch.testing.assert_close(proxy(value), expected, rtol=0, atol=0)
        connection.send(("ready", {label: segment.name for label, segment in ans.segments.items()}))
        assert connection.recv() == "creator-closed"
        with torch.no_grad():
            torch.testing.assert_close(proxy(value), expected, rtol=0, atol=0)
        session.close()
        connection.send(("done", None))
    except BaseException:
        connection.send(("error", traceback.format_exc()))
        raise
    finally:
        session.close()
        connection.close()


def test_shared_session_real_process_survives_creator_close(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _force_winners(monkeypatch)
    name = f"ans_shared_seed_{uuid.uuid4().hex}"
    manager = get_offload_manager(name)
    try:
        proxy = manager.offload(Model(), config=_config("allocation_block_transfer"))
        _drive(proxy, torch.ones(2, 1024, device="cuda"), manager)
        manager.save_profile(str(tmp_path))
    finally:
        manager.release()

    namespace = f"ans_session_{uuid.uuid4().hex[:12]}"
    session = SharedOffloadSession(namespace, wait_timeout=30)
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    process = None
    segments = {}
    try:
        # Reset deterministic samples for the new creator generation.
        times = itertools.cycle([2.0, 1.0])
        monkeypatch.setattr(runtime, "measure", lambda *_args, **_kwargs: next(times))
        session.offload_from_profile(
            tmp_path,
            config=_config("allocation_block_transfer"),
            name="weights",
            creator_model_factory=Model,
            follower_model_factory=_meta_model,
        )
        manager = get_offload_manager("weights")
        ans = manager.get_tensor_manager().tensor_layer_loader.allocation_controller.ans_transfer
        _assert_shared_state(manager)
        segments = {label: segment.name for label, segment in ans.segments.items()}
        assert segments
        process = ctx.Process(target=_follower, args=(namespace, child))
        process.start()
        child.close()
        assert parent.poll(90), "SHM follower did not become ready"
        status, detail = parent.recv()
        assert status == "ready", detail
        assert detail == segments
        session.close()
        parent.send("creator-closed")
        assert parent.poll(30), "SHM follower did not finish after creator close"
        status, detail = parent.recv()
        assert status == "done", detail
        process.join(15)
        assert process.exitcode == 0
    finally:
        if process is not None and process.is_alive():
            process.terminate()
            process.join(15)
        parent.close()
        child.close()
        session.close()
    for segment in segments.values():
        assert not (Path("/dev/shm") / segment).exists()  # noqa: S108 - actual POSIX SHM names.
