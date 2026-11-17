# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Verify stage-pool setup, failure recovery and profile reuse without LTX downloads."""

import copy
import importlib.util
from pathlib import Path

import pytest
import torch

import flextensor


@pytest.fixture(autouse=True)
def mock_cuda_device_properties():
    yield


@pytest.fixture
def shared_module():
    path = Path(__file__).resolve().parents[2] / "examples/ltx23/_shared_stages.py"
    spec = importlib.util.spec_from_file_location("ltx_shared_stages", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("failure", ["stage1", "stage2", "allocate", None])
def test_partial_setup_and_shutdown(shared_module, monkeypatch, failure):
    events = []

    class Pool:
        def __init__(self, **kwargs):
            assert kwargs == {"device": "cuda:2", "defer_allocation": True}

        def allocate(self):
            events.append("allocate")
            if failure == "allocate":
                raise RuntimeError("startup failed")

    monkeypatch.setattr(shared_module.flextensor, "SharedGpuBlocks", Pool)
    monkeypatch.setattr(shared_module.flextensor, "release", lambda name, **kw: events.append((name, kw)))
    stages = shared_module.SharedStageBuffers("cuda:2")
    models = {}

    def build(stage, index):
        assert stage == index
        events.append(index)
        if failure == f"stage{index}":
            raise RuntimeError("startup failed")
        return object()

    with pytest.raises(RuntimeError, match="Prepare both"):
        stages.claim(1)
    if failure:
        with pytest.raises(RuntimeError, match="startup failed"):
            stages.prepare((1, 2), build, models)
        assert models == {}
    else:
        stages.prepare((1, 2), build, models)
        assert events == [1, 2, "allocate"]
    stages.close()
    count = len(events)
    stages.close()
    assert len(events) == count
    releases = [event for event in events if isinstance(event, tuple)]
    expected = ["ltx_stage1"] if failure == "stage1" else ["ltx_stage2", "ltx_stage1"]
    assert releases == [(name, {"preserve_model": False}) for name in expected]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("residency", ["streaming", "full_model"])
def test_saved_unequal_stages_recover_after_failed_claim(shared_module, tmp_path, residency):
    inputs = torch.randn(1, 256, device="cuda")
    originals = [torch.nn.Sequential(*[torch.nn.Linear(256, 256) for _ in range(n)]).eval() for n in (3, 5)]
    references = [copy.deepcopy(model).cuda() for model in originals]
    config = flextensor.OffloadConfig(
        include_patterns=["*"],
        residency=residency,
        discovery_iters=1,
        profiling_iters=1,
        num_blocks=2,
        min_blocks=2,
    )
    # Create actual disk profiles; serving must restore them without inference first.
    with torch.no_grad():
        for index, model in enumerate(originals, 1):
            name = f"profile{index}"
            try:
                managed = flextensor.offload(copy.deepcopy(model), config=config, name=name)
                for _ in range(flextensor.get_offload_manager(name).iters_before_inference):
                    managed(inputs)
                flextensor.save_profile(str(tmp_path / name), name=name)
            finally:
                flextensor.release(name, preserve_model=False)

    stages = shared_module.SharedStageBuffers("cuda:0")
    models = {}

    def restore(model, index):
        return flextensor.offload_from_profile(
            model,
            str(tmp_path / f"profile{index}"),
            config=config.model_copy(update={"gpu_blocks": stages.pool}),
            name=f"ltx_stage{index}",
        )

    try:
        stages.prepare(tuple(originals), restore, models)
        assert stages.pool.allocated_bytes > 0
        with torch.no_grad():
            for index in (1, 2, 1):
                with stages.claim(index):
                    for _ in range(2):
                        torch.testing.assert_close(models[index](inputs), references[index - 1](inputs))
            with pytest.raises(RuntimeError, match="stage failure"), stages.claim(1):
                models[1](inputs)
                raise RuntimeError("stage failure")
            # The other stage can claim after failure, and the next request can restart.
            for index in (2, 1, 2):
                with stages.claim(index):
                    torch.testing.assert_close(models[index](inputs), references[index - 1](inputs))
    finally:
        stages.close()
    assert stages.pool.allocated_bytes == 0
