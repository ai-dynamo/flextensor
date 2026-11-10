# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Real codec, controller ownership and SHM attachment, with deterministic admission timing."""

from __future__ import annotations

import gc
import logging
import mmap
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.multiprocessing.reductions import StorageWeakRef

from flextensor.collectors import LayerStatistics, TensorStatistics
from flextensor.compression import runtime
from flextensor.compression.codec import Decoder
from flextensor.core.transfer import TransferStreamSynchronizationError
from flextensor.host_pinning import HostPinner, HostPinRegistry
from flextensor.loaders import AllocationBlockController, PreallocatedBatchTransferTensorLoader, RawBlockController
from flextensor.shared_gpu_blocks import SharedGpuBlocks
from flextensor.strategy import NthLayerStrategy
from flextensor.tensor_manager import TensorManager
from flextensor.utils import set_tensor_data

pytestmark = pytest.mark.gpu_sm_min_80
SHM_PATH = Path("/dev/shm")  # noqa: S108 - inspect POSIX SHM names, never create ordinary temp files.


def _weights(device: str = "cpu") -> dict[int, torch.Tensor]:
    return {
        1: torch.nn.Parameter(torch.zeros(768, 1024, device=device).t(), requires_grad=False),
        2: torch.nn.Parameter(torch.ones(512, 1024, dtype=torch.bfloat16, device=device), requires_grad=False),
        3: torch.nn.Parameter(torch.full((16,), 17.0, device=device), requires_grad=False),
    }


def _controller(
    kind: str,
    weights: dict[int, torch.Tensor],
    *,
    pin_mode: str = "host_register",
    defer_shm: bool = True,
    **kwargs: object,
) -> AllocationBlockController | RawBlockController:
    strategy = {
        "ans": [
            TensorStatistics(
                tensor_id=tid,
                name=f"w{tid}",
                size_bytes=weights[tid].numel() * weights[tid].element_size(),
                load_time_ms=1.0,
            )
            for tid in (1, 2)
        ],
        "raw": [TensorStatistics(tensor_id=3, name="w3", size_bytes=64, load_time_ms=1.0)],
    }
    sizes = {label: sum(info.size_bytes for info in stats) for label, stats in strategy.items()}
    pinner = HostPinner(HostPinRegistry() if pin_mode == "host_register" else None)
    if kind == "allocation":
        return AllocationBlockController(
            {0: ["ans", "raw"]},
            torch.device("cuda:0"),
            weights,
            strategy,
            {"ans": 0, "raw": 0},
            host_pinner=pinner,
            defer_shm=defer_shm,
            **kwargs,
        )
    return RawBlockController(
        sizes,
        {0: max(sizes.values())},
        torch.device("cuda:0"),
        weights,
        strategy,
        {"ans": 0, "raw": 0},
        host_pinner=pinner,
        retain_rollback=True,
    )


@pytest.mark.parametrize("backing", ["private", "pool", "deferred", "shm"])
@pytest.mark.parametrize("failed_block_kind", ["cpu", "slot"])
def test_raw_shutdown_retries_partial_release_with_real_storage(backing: str, failed_block_kind: str) -> None:
    """Raw fallback must retry preserving shutdown with real CUDA, pins, and SHM mappings."""
    pool = (
        SharedGpuBlocks("cuda:0", defer_allocation=backing == "deferred") if backing in {"pool", "deferred"} else None
    )
    weights = _weights()
    expected = {tid: tensor.detach().clone() for tid, tensor in weights.items()}
    parameter_ids = {tid: id(tensor) for tid, tensor in weights.items()}
    for _cycle in range(2):
        prefix = f"ft_retry_{uuid.uuid4().hex[:12]}"
        controller = _controller(
            "allocation",
            weights,
            defer_shm=False,
            use_shm=backing == "shm",
            block_name_fn=lambda _, prefix=prefix: prefix,
            shared_gpu_blocks=pool,
        )
        assert isinstance(controller, AllocationBlockController)
        manager = TensorManager("cuda:0", NthLayerStrategy(1), pinned_memory_mode="host_register")
        manager.host_pinner = controller.host_pinner
        manager.tensors_map = weights
        try:
            if pool is not None and pool.defer_allocation:
                pool.allocate()
            labels = list(controller.block_map_cpu)
            manager.tensor_layer_loader = PreallocatedBatchTransferTensorLoader(
                layer_stats=[LayerStatistics(label=label, tensors=[], duration=1.0) for label in labels],
                device_gpu=torch.device("cuda:0"),
                label_to_block_id=dict.fromkeys(labels, 0),
                transfer_to_compute_map={label: label for label in labels},
                allocation_controller=controller,
                gpu_blocks=pool,
            )
            source_storages = {
                StorageWeakRef(block._require_block().untyped_storage()) for block in controller.block_map_cpu.values()
            }
            shm_paths = {
                label: SHM_PATH / block.shm_block_name
                for label, block in controller.block_map_cpu.items()
                if block.shm_block_name is not None
            }
            for tid, view in controller.tensor_id_to_view_map.items():
                set_tensor_data(weights[tid], view)
            controller.commit_construction()
            for label in labels:
                controller.schedule_transfer(label, non_blocking=False)
                for tid in controller.label_to_cpu_tensor_id_map[label]:
                    torch.testing.assert_close(weights[tid].cpu(), expected[tid], rtol=0, atol=0)
            failed_block = (
                controller.block_map_cpu["ans"] if failed_block_kind == "cpu" else controller.label_to_gpu_block["ans"]
            )
            released_cpu_block = controller.block_map_cpu["raw"]
            storage = pool.storage if pool is not None else None
            with (
                patch.object(failed_block, "release", side_effect=RuntimeError("injected block release failure")),
                pytest.raises(RuntimeError, match="cleanup remains incomplete for 1 block"),
            ):
                manager.shutdown(preserve_model=True)

            assert controller._owned_blocks == [failed_block]
            assert released_cpu_block.block is None and released_cpu_block.views == []
            if pool is not None:
                assert pool.storage is storage and pool._clients == {controller._shared_layout_key}
            for tid, tensor in weights.items():
                assert tensor.device.type == "cpu" and id(tensor) == parameter_ids[tid]
                assert tensor.stride() == expected[tid].stride()
                torch.testing.assert_close(tensor, expected[tid], rtol=0, atol=0)
                assert backing != "shm" or StorageWeakRef(tensor.untyped_storage()) not in source_storages

            manager.shutdown(preserve_model=True)
            manager.shutdown(preserve_model=True)
            assert controller._owned_blocks == [] and failed_block.block is None
            assert controller.block_map_cpu == {} and controller.tensor_id_to_view_map == {}
            assert not manager.host_pinner.registry
            assert not any(path.exists() for path in shm_paths.values())
            if pool is not None:
                assert pool.storage is None and pool.allocated_bytes == 0 and pool._clients == set()
            for tid, tensor in weights.items():
                torch.testing.assert_close(tensor, expected[tid], rtol=0, atol=0)
        finally:
            # Bypass restoration on test failure so the old ordering also releases retained handles.
            loader = manager.tensor_layer_loader
            (loader if loader is not None else controller).shutdown()
            manager.host_pinner.release_all()


@pytest.mark.parametrize("kind", ["allocation", "raw"])
@pytest.mark.parametrize("prefix_bytes", [3, 4], ids=["unaligned", "aligned"])
def test_mixed_dtype_scalar_gpu_views_and_restore(kind: str, prefix_bytes: int) -> None:
    """Raw rejection precedes packing; supported layouts survive two real CUDA cycles."""
    weights = {
        1: torch.nn.Parameter(torch.ones(4, 4), requires_grad=False),
        2: torch.arange(1, prefix_bytes + 1, dtype=torch.uint8),
        3: torch.nn.Parameter(torch.tensor(0.5), requires_grad=False),
    }
    expected = {tid: tensor.detach().clone() for tid, tensor in weights.items()}
    identities = {tid: (id(tensor), type(tensor)) for tid, tensor in weights.items()}
    strategy = {
        label: [
            TensorStatistics(tensor_id=tid, name=f"w{tid}", size_bytes=weights[tid].nbytes, load_time_ms=1.0)
            for tid in ids
        ]
        for label, ids in {"first": [1], "mixed": [2, 3]}.items()
    }
    sizes = {label: sum(stat.size_bytes for stat in stats) for label, stats in strategy.items()}
    labels = dict.fromkeys(strategy, 0)
    for _cycle in range(2):
        pinner = HostPinner(HostPinRegistry())
        controller = None
        try:
            if kind == "allocation":
                controller = AllocationBlockController(
                    {0: list(strategy)}, torch.device("cuda:0"), weights, strategy, labels, host_pinner=pinner
                )
            else:
                storage_ids = {tid: StorageWeakRef(tensor.untyped_storage()) for tid, tensor in weights.items()}
                try:
                    controller = RawBlockController(
                        sizes,
                        {0: max(sizes.values())},
                        torch.device("cuda:0"),
                        weights,
                        strategy,
                        labels,
                        host_pinner=pinner,
                        retain_rollback=True,
                    )
                except ValueError as error:
                    assert prefix_bytes == 3 and "allocation_block_transfer" in str(error)
                    assert not pinner.registry
                    for tid, tensor in weights.items():
                        assert StorageWeakRef(tensor.untyped_storage()) == storage_ids[tid]
                        assert torch.equal(tensor, expected[tid])
                        assert (id(tensor), type(tensor)) == identities[tid]
                    continue
                assert prefix_bytes == 4, "The raw loader accepted an unaligned scalar"
            assert all(tensor.numel() == 0 for tensor in weights.values())
            for label in strategy:
                controller.schedule_transfer(label, non_blocking=False)
                for tid in controller.label_to_cpu_tensor_id_map[label]:
                    view = controller.tensor_id_to_view_map[tid]
                    assert view.device.type == "cuda"
                    torch.testing.assert_close(view.cpu(), expected[tid], rtol=0, atol=0, check_stride=True)
        finally:
            if controller is not None:
                controller.shutdown()
            pinner.release_all()
        for tid, tensor in weights.items():
            assert tensor.device.type == "cpu" and (id(tensor), type(tensor)) == identities[tid]
            torch.testing.assert_close(tensor, expected[tid], rtol=0, atol=0, check_stride=True)


def _force_measured_win(monkeypatch: pytest.MonkeyPatch) -> None:
    # Lifecycle tests must not depend on GPU clock/PCIe noise. Real timing is
    # covered by the selection matrix and separate measured end-to-end checks.
    times = iter([2.0, 1.0])
    monkeypatch.setattr(runtime, "measure", lambda *_args, **_kwargs: next(times))


@pytest.mark.parametrize("kind", ["allocation", "raw"])
def test_winner_sole_backing_mixed_restore_and_repeated_slots(kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    _force_measured_win(monkeypatch)
    weights = _weights()
    expected = {tid: tensor.detach().clone() for tid, tensor in weights.items()}
    original_storages = [StorageWeakRef(tensor.untyped_storage()) for tensor in weights.values()]
    controller = _controller(kind, weights)
    raw = controller.block_map_cpu["ans"]
    if isinstance(controller, AllocationBlockController):
        raw = raw.block
    raw_ptr = raw.data_ptr()
    raw_storage = StorageWeakRef(raw.untyped_storage())
    del raw
    stream = torch.cuda.Stream(device="cuda:0")
    ans = runtime.CpuAnsTransfer(controller, 2 << 20, None)
    controller.ans_transfer = ans
    ans.prepare(stream, slots_ready=True)
    controller.commit_construction()
    try:
        gc.collect()
        assert raw_storage.expired() and all(storage.expired() for storage in original_storages)
        assert not controller.host_pinner.registry.is_registered(raw_ptr)
        assert set(ans.blocks) == {"ans"} and ans.gpu_bytes > 0
        if isinstance(controller, AllocationBlockController):
            assert controller.block_map_cpu["ans"].block is None and not controller.block_map_cpu["ans"].views
        else:
            assert "ans" not in controller.block_map_cpu
        for _ in range(3):
            for label in ("ans", "raw", "ans"):
                with torch.cuda.stream(stream):
                    controller.schedule_transfer(label)
                stream.synchronize()
                for tid in controller.label_to_cpu_tensor_id_map[label]:
                    torch.testing.assert_close(
                        controller.tensor_id_to_view_map[tid].cpu(), expected[tid], rtol=0, atol=0
                    )
        for tid, tensor in weights.items():
            tensor.data = controller.tensor_id_to_view_map[tid]
        manager = TensorManager.__new__(TensorManager)
        manager.tensor_layer_loader = SimpleNamespace(allocation_controller=controller)
        manager.tensors_map = weights
        manager.device_gpu = torch.device("cuda:0")
        manager._restore_block_loader_tensor_data()
        manager._restore_block_loader_tensor_data()  # Idempotent; no duplicate reconstruction.
        for tid, tensor in weights.items():
            assert tensor.device.type == "cpu" and tensor.stride() == expected[tid].stride()
            torch.testing.assert_close(tensor, expected[tid], rtol=0, atol=0)
    finally:
        controller.shutdown()
    assert not controller.host_pinner.registry


@pytest.mark.parametrize("kind", ["allocation", "raw"])
def test_construction_failure_restores_from_compressed_only(kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    _force_measured_win(monkeypatch)
    weights = _weights()
    expected = {tid: tensor.detach().clone() for tid, tensor in weights.items()}
    controller = _controller(kind, weights)
    stream = torch.cuda.Stream(device="cuda:0")
    controller.ans_transfer = runtime.CpuAnsTransfer(controller, 2 << 20, None)
    controller.ans_transfer.prepare(stream, slots_ready=True)
    # No commit: this models failure after selection but before loader handoff.
    controller.shutdown()
    for tid, tensor in weights.items():
        torch.testing.assert_close(tensor, expected[tid], rtol=0, atol=0)
        assert tensor.stride() == expected[tid].stride()


def test_shared_winner_has_no_raw_segment_and_follower_has_no_private_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    _force_measured_win(monkeypatch)
    prefix = f"ft_ans_test_{uuid.uuid4().hex[:8]}"
    creator = _controller("allocation", _weights(), use_shm=True, block_name_fn=lambda _: prefix)
    creator.ans_transfer = runtime.CpuAnsTransfer(creator, 2 << 20, None)
    stream = torch.cuda.Stream(device="cuda:0")
    follower = None
    try:
        creator.ans_transfer.prepare(stream, slots_ready=True)
        creator.commit_construction()
        descriptors = creator.ans_transfer.export()
        assert set(descriptors) == {"ans"}
        assert not creator.ans_transfer._private_payloads
        assert not creator.host_pinner.registry
        assert not (SHM_PATH / f"{prefix}_0").exists()
        assert (SHM_PATH / f"{prefix}_0_ans1").exists()
        follower = _controller(
            "allocation",
            _weights("meta"),
            use_shm=True,
            load_from_shm=True,
            shm_block_name_map=creator.shm_block_name_map,
            compressed_labels=frozenset(descriptors),
        )
        follower.ans_transfer = runtime.CpuAnsTransfer(follower, 2 << 20, None, follower=True, descriptors=descriptors)
        follower.ans_transfer.prepare(torch.cuda.Stream(device="cuda:0"), slots_ready=True)
        follower.commit_construction()
        assert follower.block_map_cpu["ans"].block is None
        assert not follower.ans_transfer._private_payloads
        assert follower.ans_transfer._payload_pinner is follower.host_pinner
        assert not follower.host_pinner.registry  # Shared segments own their registrations separately.
        assert follower.ans_transfer.segments["ans"].name == creator.ans_transfer.segments["ans"].name
        for controller in (creator, follower):
            views = controller.ans_transfer.cpu_views("ans")
            assert torch.equal(views[0], torch.zeros(768, 1024).t())
            assert torch.equal(views[1], torch.ones(512, 1024, dtype=torch.bfloat16))
            del views
        creator.shutdown()
        # Follower still owns canonical shared bytes after creator exit.
        assert torch.equal(follower.ans_transfer.cpu_views("ans")[1], torch.ones(512, 1024, dtype=torch.bfloat16))
    finally:
        if follower is not None:
            follower.shutdown()
        creator.shutdown()
    assert not (SHM_PATH / f"{prefix}_0_ans1").exists()


@pytest.mark.parametrize("kind", ["allocation", "raw"])
def test_compressed_pinned_bytes_follow_payload_size(kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Include allocator caches and page-rounded registrations, not just tensor sizes."""
    empty_cache = getattr(torch._C, "_host_emptyCache", None)
    host_stats = getattr(torch.cuda, "host_memory_stats", None)
    if not callable(empty_cache) or not callable(host_stats):
        pytest.skip("This PyTorch build cannot report/trim pinned allocator bytes")
    _force_measured_win(monkeypatch)
    torch.cuda.synchronize()
    gc.collect()
    empty_cache()
    baseline = host_stats()["allocated_bytes.current"]
    controller = _controller(kind, _weights())
    ans = runtime.CpuAnsTransfer(controller, 2 << 20, None)
    controller.ans_transfer = ans
    raw_bytes = ans._raw("ans").numel()
    small_raw_bytes = ans._raw("raw").numel()
    try:
        ans.prepare(torch.cuda.Stream(device="cuda:0"), slots_ready=True)
        controller.commit_construction()
        assert set(ans.blocks) == {"ans"}
        payload = ans.blocks["ans"].payload
        assert payload.device.type == "cpu" and payload.is_pinned()
        assert payload.data_ptr() % mmap.PAGESIZE == 0
        registry = ans._payload_pinner.registry
        assert registry is not None and registry.is_registered(payload.data_ptr())
        assert ans._payload_pinner is controller.host_pinner
        assert sum(size for size, _ in registry._entries.values()) < raw_bytes + small_raw_bytes
        registered = sum(
            ((ptr % mmap.PAGESIZE + size + mmap.PAGESIZE - 1) // mmap.PAGESIZE) * mmap.PAGESIZE
            for ptr, (size, _) in registry._entries.items()
        )
        held = host_stats()["allocated_bytes.current"] - baseline
        small_raw_pinned = 2 * mmap.PAGESIZE
        assert held + registered <= payload.numel() + mmap.PAGESIZE + small_raw_pinned
        assert held + registered < raw_bytes * 0.6  # This fixture compresses to about half.
        assert held == 0
        # Every steady-state transfer still uses the prepared payload/decoder.
        with torch.cuda.stream(ans.stream):
            controller.schedule_transfer("ans")
        ans.synchronize()
    finally:
        controller.shutdown()
    assert not registry


@pytest.mark.parametrize("reason", ["latency", "invalid-timing", "combined-memory"])
def test_rejected_payload_registration_is_released(
    reason: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger=runtime.__name__)
    if reason in {"latency", "invalid-timing"}:
        monkeypatch.setattr(runtime, "measure", lambda *_args, **_kwargs: 1.0 if reason == "latency" else float("nan"))
    else:
        _force_measured_win(monkeypatch)
    weights = _weights()
    expected = {tid: tensor.detach().clone() for tid, tensor in weights.items()}
    controller = _controller("allocation", weights)
    ans = runtime.CpuAnsTransfer(controller, 2 << 20, None)
    controller.ans_transfer = ans
    if reason == "combined-memory":

        def reject() -> None:
            raise runtime.AnsMemoryError("injected combined admission rejection")

        monkeypatch.setattr(ans, "_bind_selected", reject)
    try:
        ans.prepare(torch.cuda.Stream(device="cuda:0"), slots_ready=True)
        controller.commit_construction()
        assert not ans.blocks and not ans._private_payloads
        registry = ans._payload_pinner.registry
        assert registry is not None
        raw_ptrs = {ans._raw(label).data_ptr() for label in ans.layouts}
        assert set(registry._entries) == raw_ptrs
        assert all(block.block is not None for block in controller.block_map_cpu.values())
        rejection = {"latency": "not-faster", "invalid-timing": "invalid-timing", "combined-memory": "memory"}[reason]
        rejections = {"not-smaller": 1, rejection: 1}
        assert ans._rejections == rejections and ans.gpu_bytes == 0 and ans.decoder is None
        warnings = [
            record for record in caplog.records if record.getMessage().startswith("CPU-ANS selected no compressed")
        ]
        assert len(warnings) == 1 and warnings[0].levelno == logging.WARNING
        assert "device=cuda:0 compressed_blocks=0/2" in warnings[0].getMessage()
        for rejection in ("not-smaller", "not-faster", "invalid-timing", "memory"):
            assert f"{rejection}={rejections.get(rejection, 0)}" in warnings[0].getMessage()
        for label in ("ans", "raw"):
            with torch.cuda.stream(ans.stream):
                controller.schedule_transfer(label)
            ans.synchronize()
            for tid in controller.label_to_cpu_tensor_id_map[label]:
                torch.testing.assert_close(controller.tensor_id_to_view_map[tid].cpu(), expected[tid], rtol=0, atol=0)
    finally:
        controller.shutdown()
    assert not registry


def test_shared_all_raw_selection_warns_only_on_creator(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger=runtime.__name__)
    monkeypatch.setattr(runtime, "measure", lambda *_args, **_kwargs: 1.0)
    weights = _weights()
    expected = {tid: tensor.detach().clone() for tid, tensor in weights.items()}
    prefix = f"ft_ans_raw_{uuid.uuid4().hex[:8]}"
    creator = _controller("allocation", weights, use_shm=True, block_name_fn=lambda _: prefix)
    creator.ans_transfer = runtime.CpuAnsTransfer(creator, 2 << 20, None)
    stream = torch.cuda.Stream(device="cuda:0")
    follower = None
    try:
        creator.ans_transfer.prepare(stream, slots_ready=True)
        creator.commit_construction()
        assert creator.ans_transfer.export() == {} and not creator.ans_transfer.blocks
        assert creator.ans_transfer._rejections == {"not-smaller": 1, "not-faster": 1}
        warnings = [
            record for record in caplog.records if record.getMessage().startswith("CPU-ANS selected no compressed")
        ]
        assert len(warnings) == 1 and warnings[0].levelno == logging.WARNING
        caplog.clear()
        monkeypatch.setattr(runtime, "encode_block", lambda *_args, **_kwargs: pytest.fail("Follower calibrated"))
        follower = _controller(
            "allocation",
            _weights("meta"),
            use_shm=True,
            load_from_shm=True,
            shm_block_name_map=creator.shm_block_name_map,
        )
        follower.ans_transfer = runtime.CpuAnsTransfer(follower, 2 << 20, None, follower=True)
        follower.ans_transfer.prepare(stream, slots_ready=True)
        follower.ans_transfer.prepare(stream, slots_ready=True)
        follower.commit_construction()
        assert not follower.ans_transfer._rejections
        assert not any(record.getMessage().startswith("CPU-ANS selected no compressed") for record in caplog.records)
        for controller in (creator, follower):
            ans = controller.ans_transfer
            assert ans.prepared and not ans.blocks and not ans._private_payloads and ans.gpu_bytes == 0
            for label in ("ans", "raw"):
                with torch.cuda.stream(stream):
                    controller.schedule_transfer(label)
                stream.synchronize()
                for tid in controller.label_to_cpu_tensor_id_map[label]:
                    torch.testing.assert_close(
                        controller.tensor_id_to_view_map[tid].cpu(), expected[tid], rtol=0, atol=0
                    )
        creator.shutdown()
        for label, tids in follower.label_to_cpu_tensor_id_map.items():
            for view, tid in zip(follower.ans_transfer.cpu_views(label), tids, strict=True):
                torch.testing.assert_close(view, expected[tid], rtol=0, atol=0)
            del view
    finally:
        if follower is not None:
            follower.shutdown()
        creator.shutdown()
    assert not list(SHM_PATH.glob(f"{prefix}*"))


def test_failed_trial_sync_keeps_payload_registered_for_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    _force_measured_win(monkeypatch)
    controller = _controller("allocation", _weights())
    ans = runtime.CpuAnsTransfer(controller, 2 << 20, None)
    controller.ans_transfer = ans
    try:
        with monkeypatch.context() as injected:

            def fail_close(_decoder: Decoder) -> None:
                raise TransferStreamSynchronizationError("injected trial sync failure")

            injected.setattr(Decoder, "close", fail_close)
            with pytest.raises(TransferStreamSynchronizationError, match="trial sync"):
                ans.prepare(torch.cuda.Stream(device="cuda:0"), slots_ready=True)
        payload = ans._private_payloads["ans"]
        registry = ans._payload_pinner.registry
        assert registry is not None and registry.is_registered(payload.data_ptr())
        assert payload.is_pinned()
    finally:
        controller.shutdown()
    assert not ans._private_payloads and not registry


@pytest.mark.parametrize("kind", ["allocation", "raw"])
def test_torch_controller_rejects_ans_without_breaking_raw_transfers(kind: str) -> None:
    weights = _weights()
    expected = {tid: tensor.detach().clone() for tid, tensor in weights.items()}
    controller = _controller(kind, weights, pin_mode="torch")
    stream = torch.cuda.Stream(device="cuda:0")
    try:
        with pytest.raises(ValueError, match="pinned_memory_mode='host_register'"):
            runtime.CpuAnsTransfer(controller, 2 << 20, None)
        assert controller.host_pinner.registry is None
        for label in ("ans", "raw"):
            with torch.cuda.stream(stream):
                controller.schedule_transfer(label)
            stream.synchronize()
            for tid in controller.label_to_cpu_tensor_id_map[label]:
                torch.testing.assert_close(controller.tensor_id_to_view_map[tid].cpu(), expected[tid], rtol=0, atol=0)
    finally:
        stream.synchronize()
        controller.shutdown()
    for tid, tensor in weights.items():
        torch.testing.assert_close(tensor, expected[tid], rtol=0, atol=0)


def test_resource_rejection_leaves_raw_plan_intact(caplog: pytest.LogCaptureFixture) -> None:
    weights = _weights()
    controller = _controller("allocation", weights)
    labels = dict(controller.label_to_cpu_tensor_id_map)
    views = {tid: view.data_ptr() for tid, view in controller.tensor_id_to_view_map.items()}
    controller.ans_transfer = runtime.CpuAnsTransfer(controller, 2 << 20, 0)
    controller.ans_transfer.prepare(torch.cuda.Stream(device="cuda:0"), slots_ready=True)
    controller.commit_construction()
    try:
        assert not controller.ans_transfer.blocks and controller.ans_transfer.gpu_bytes == 0
        assert controller.ans_transfer._rejections == {"memory": 2}
        warnings = [
            record for record in caplog.records if record.getMessage().startswith("CPU-ANS selected no compressed")
        ]
        assert len(warnings) == 1 and warnings[0].levelno == logging.WARNING
        assert "compressed_blocks=0/2 not-smaller=0 not-faster=0 invalid-timing=0 memory=2" in warnings[0].getMessage()
        assert controller.label_to_cpu_tensor_id_map == labels
        assert {tid: view.data_ptr() for tid, view in controller.tensor_id_to_view_map.items()} == views
        assert all(block.block is not None for block in controller.block_map_cpu.values())
    finally:
        controller.shutdown()


@pytest.mark.parametrize("failure", ["verify", "bind", "unregister", "synchronize"])
@pytest.mark.parametrize("kind", ["allocation", "raw"])
def test_failed_handoff_keeps_retryable_canonical_source(
    failure: str, kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _force_measured_win(monkeypatch)
    weights = _weights()
    expected = {tid: tensor.detach().clone() for tid, tensor in weights.items()}
    controller = _controller(kind, weights)
    ans = runtime.CpuAnsTransfer(controller, 2 << 20, None)
    controller.ans_transfer = ans
    try:
        with monkeypatch.context() as injected:

            def fail(*_args: object) -> None:
                error_type = TransferStreamSynchronizationError if failure == "synchronize" else RuntimeError
                raise error_type(f"injected {failure} failure")

            if failure == "verify":
                injected.setattr(runtime.Decoder, "verify", lambda *_args: False)
            elif failure == "bind":
                injected.setattr(ans, "_bind_selected", fail)
            elif failure == "unregister":
                injected.setattr(controller.host_pinner, "release_registered", fail)
            else:
                injected.setattr(ans, "synchronize", fail)
            with pytest.raises(RuntimeError):
                ans.prepare(torch.cuda.Stream(device="cuda:0"), slots_ready=True)
        # Injection removed: shutdown must recover exactly, with no raw backup
        # needed if the failure happened after compressed selection.
        controller.shutdown()
        for tid, tensor in weights.items():
            torch.testing.assert_close(tensor, expected[tid], rtol=0, atol=0)
    finally:
        controller.shutdown()


def _two_winners(
    kind: str,
) -> tuple[AllocationBlockController | RawBlockController, dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    weights = {
        1: torch.nn.Parameter(torch.zeros(768, 1024).t(), requires_grad=False),
        2: torch.nn.Parameter(torch.ones(512, 1024, dtype=torch.bfloat16), requires_grad=False),
    }
    expected = {tid: tensor.detach().clone() for tid, tensor in weights.items()}
    strategy = {
        label: [
            TensorStatistics(
                tensor_id=tid,
                name=f"w{tid}",
                size_bytes=weights[tid].numel() * weights[tid].element_size(),
                load_time_ms=1.0,
            )
        ]
        for label, tid in (("a", 1), ("b", 2))
    }
    pinner = HostPinner(HostPinRegistry())
    if kind == "allocation":
        controller = AllocationBlockController(
            {0: ["a", "b"]},
            torch.device("cuda:0"),
            weights,
            strategy,
            {"a": 0, "b": 0},
            host_pinner=pinner,
            defer_shm=True,
        )
    else:
        sizes = {label: stats[0].size_bytes for label, stats in strategy.items()}
        controller = RawBlockController(
            sizes,
            {0: max(sizes.values())},
            torch.device("cuda:0"),
            weights,
            strategy,
            {"a": 0, "b": 0},
            host_pinner=pinner,
            retain_rollback=True,
        )
    controller.ans_transfer = runtime.CpuAnsTransfer(controller, 2 << 20, None, plan={"a": True, "b": True})
    return controller, weights, expected


def _has_raw(controller: AllocationBlockController | RawBlockController, label: str) -> bool:
    if isinstance(controller, AllocationBlockController):
        return controller.block_map_cpu[label].block is not None
    return label in controller.block_map_cpu


@pytest.mark.parametrize("kind", ["allocation", "raw"])
def test_each_winner_drops_its_raw_copy_before_the_next_block_encodes(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    controller, _, expected = _two_winners(kind)
    ans = controller.ans_transfer
    candidate = ans._candidate
    raw_seen: dict[str, bool] = {}

    def observe(label: str) -> object:
        raw_seen.update({other: _has_raw(controller, other) for other in ("a", "b") if other != label})
        return candidate(label)

    monkeypatch.setattr(ans, "_candidate", observe)
    stream = torch.cuda.Stream(device="cuda:0")
    try:
        ans.prepare(stream, slots_ready=True)
        controller.commit_construction()
        assert raw_seen == {"a": False, "b": True}
        assert set(ans.blocks) == {"a", "b"} and not any(_has_raw(controller, label) for label in ("a", "b"))
        for label in ("a", "b"):
            with torch.cuda.stream(stream):
                controller.schedule_transfer(label)
            stream.synchronize()
            for tid in controller.label_to_cpu_tensor_id_map[label]:
                torch.testing.assert_close(controller.tensor_id_to_view_map[tid].cpu(), expected[tid], rtol=0, atol=0)
    finally:
        controller.shutdown()


@pytest.mark.parametrize("kind", ["allocation", "raw"])
def test_failure_after_a_retired_winner_restores_it_from_its_payload(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    controller, weights, expected = _two_winners(kind)
    ans = controller.ans_transfer
    candidate = ans._candidate

    def fail_second(label: str) -> object:
        if label == "b":
            raise RuntimeError("injected failure after the first winner retired its raw copy")
        return candidate(label)

    monkeypatch.setattr(ans, "_candidate", fail_second)
    try:
        with pytest.raises(RuntimeError, match="injected failure"):
            ans.prepare(torch.cuda.Stream(device="cuda:0"), slots_ready=True)
        assert ans.decoder is None and not _has_raw(controller, "a")
        controller.shutdown()
        for tid, tensor in weights.items():
            torch.testing.assert_close(tensor, expected[tid], rtol=0, atol=0)
            assert tensor.stride() == expected[tid].stride()
    finally:
        controller.shutdown()


@pytest.mark.parametrize("kind", ["allocation", "raw"])
def test_winner_dropped_at_final_bind_gets_its_raw_copy_back(kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    controller, _, expected = _two_winners(kind)
    ans = controller.ans_transfer
    bind = ans._bind_selected
    calls = iter([runtime.AnsMemoryError("injected combined rejection"), None])

    def reject_once() -> None:
        error = next(calls)
        if error is not None:
            raise error
        bind()

    monkeypatch.setattr(ans, "_bind_selected", reject_once)
    stream = torch.cuda.Stream(device="cuda:0")
    try:
        ans.prepare(stream, slots_ready=True)
        controller.commit_construction()
        assert set(ans.blocks) == {"a"} and set(ans._private_payloads) == {"a"}
        assert _has_raw(controller, "b") and not _has_raw(controller, "a")
        registry = controller.host_pinner.registry
        assert registry is not None and registry.is_registered(ans._raw("b").data_ptr())
        for label in ("a", "b"):
            with torch.cuda.stream(stream):
                controller.schedule_transfer(label)
            stream.synchronize()
            for tid in controller.label_to_cpu_tensor_id_map[label]:
                torch.testing.assert_close(controller.tensor_id_to_view_map[tid].cpu(), expected[tid], rtol=0, atol=0)
    finally:
        controller.shutdown()
    assert not controller.host_pinner.registry


def test_corrupt_shared_payload_rejected_before_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    _force_measured_win(monkeypatch)
    prefix = f"ft_ans_corrupt_{uuid.uuid4().hex[:8]}"
    creator = _controller("allocation", _weights(), use_shm=True, block_name_fn=lambda _: prefix)
    creator.ans_transfer = runtime.CpuAnsTransfer(creator, 2 << 20, None)
    follower = None
    try:
        creator.ans_transfer.prepare(torch.cuda.Stream(device="cuda:0"), slots_ready=True)
        creator.commit_construction()
        descriptors = creator.ans_transfer.export()
        payload = creator.ans_transfer.blocks["ans"].payload
        original = int(payload[0])
        payload[0] = original ^ 1
        follower = _controller(
            "allocation",
            _weights("meta"),
            use_shm=True,
            load_from_shm=True,
            shm_block_name_map=creator.shm_block_name_map,
            compressed_labels=frozenset(descriptors),
        )
        follower.ans_transfer = runtime.CpuAnsTransfer(follower, 2 << 20, None, follower=True, descriptors=descriptors)
        monkeypatch.setattr(Decoder, "enqueue", lambda *_args: pytest.fail("Corrupt bytes reached native decode"))
        with pytest.raises(ValueError, match="checksum mismatch"):
            follower.ans_transfer.prepare(torch.cuda.Stream(device="cuda:0"), slots_ready=True)
        payload[0] = original
        del payload
    finally:
        if follower is not None:
            follower.shutdown()
        creator.shutdown()
