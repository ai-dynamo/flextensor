# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Real-CUDA v2 planning/takeover with unnamed, aliased and padded resident storage.

Only vLLM's logger is stubbed. This is a tiny raw-loader check, not an engine,
GLM, TP8, FP8-kernel, or CPU-ANS performance qualification.
"""

from __future__ import annotations

import importlib
import logging
import sys
import uuid
from types import ModuleType
from typing import TYPE_CHECKING, Any

import pytest
import torch
from torch import nn

import flextensor as ft
from flextensor.contrib.vllm.v2.model_scan import scan_loaded_model
from flextensor.model_state_capture import capture_model_state
from flextensor.strategy import NthLayerStrategy
from flextensor.tensor_processors import compute_reachable_tensor_map

if TYPE_CHECKING:
    from collections.abc import Iterator

pytestmark = pytest.mark.gpu_sm_min_80


@pytest.fixture
def state_builder(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    """Exercise real planner code without an optional vLLM engine installation."""
    package = importlib.import_module("flextensor.contrib.vllm.v2")
    name = "flextensor.contrib.vllm.v2.state_builder"
    missing = object()
    previous_module = sys.modules.pop(name, None)
    previous_attribute = vars(package).pop("state_builder", missing)
    logger = ModuleType("vllm.logger")
    vars(logger)["init_logger"] = logging.getLogger
    monkeypatch.setitem(sys.modules, "vllm.logger", logger)
    try:
        yield importlib.import_module(name)
    finally:
        sys.modules.pop(name, None)
        if previous_module is not None:
            sys.modules[name] = previous_module
        if previous_attribute is missing:
            vars(package).pop("state_builder", None)
        else:
            vars(package)["state_builder"] = previous_attribute


class StorageModel(nn.Sequential):
    sidecars: Any


def storage_bytes(tensors: list[torch.Tensor]) -> int:
    storages = {
        (tensor.device, tensor.untyped_storage()._cdata): tensor.untyped_storage().nbytes() for tensor in tensors
    }
    return sum(storages.values())


@pytest.mark.parametrize("hidden_device", ["cpu", "cuda"])
@pytest.mark.parametrize("padded_index", [0, 1], ids=["resident-padding", "offloaded-padding"])
def test_raw_plan_and_actual_cuda_storage_fit_with_unnamed_aliases_and_padding(
    state_builder: Any, hidden_device: str, padded_index: int
) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    model = StorageModel(*(nn.Linear(4, 4, bias=False) for _ in range(4)))
    # One independent 96-byte allocation has an unnamed view and registered alias.
    # Another 32-byte allocation is entirely unregistered, like a model sidecar.
    model.sidecar = torch.arange(24, dtype=torch.float32, device=hidden_device)[3:7]
    model.sidecars = [model.sidecar, {"view": model.sidecar[1:]}]
    model.register_buffer("sidecar_alias", model.sidecar)
    model.unnamed = torch.arange(8, dtype=torch.float32, device=hidden_device)
    model[padded_index].weight = nn.Parameter(torch.arange(32, dtype=torch.float32).div_(128)[5:21].view(4, 4))
    expected = {name: tensor.detach().clone() for name, tensor in model.named_parameters()}
    geometry = {
        name: (id(tensor), tensor.shape, tensor.stride(), tensor.dtype) for name, tensor in model.named_parameters()
    }
    cpu_input = torch.ones(1, 4)
    with torch.no_grad():
        expected_output = model(cpu_input)
    snapshot = capture_model_state(model)
    baseline = sum(storage.nbytes for storage in snapshot.storages)
    assert baseline == 256 + 64 + 96 + 32
    scan = scan_loaded_model(model, tuple((0, index, model[index]) for index in range(4)), device)
    config = ft.OffloadConfig(
        enabled=True,
        transfer_mode="raw_block_transfer",
        load_strategy=NthLayerStrategy(1, threshold_mb=0.0, n_blocks=2),
        num_blocks=2,
        min_blocks=2,
        include_patterns=[str(index) for index in range(4)],
        exclude_patterns=[],
        gpu_device=device.index or 0,
        max_gpu_mem_fraction=385 / torch.cuda.get_device_properties(device).total_memory,
        pinned_memory=False,
    )
    state = state_builder.build_conservative_state(scan, config, device, memory_stats={64: 0.1})
    selected_names = {tensor.name for row in state.load_strategy.values() for tensor in row}
    parameters = dict(model.named_parameters())
    selected_storage = storage_bytes([parameters[name] for name in selected_names])
    state.validate_internal()
    manager_name = f"vllm-storage-budget-{uuid.uuid4().hex}"
    print(f"phase=storage-budget-cuda hidden_device={hidden_device} padded_index={padded_index} baseline={baseline}")
    try:
        proxy = ft.offload_from_state(model, state, config=config, name=manager_name, allow_strategy_replan=False)
        manager = ft.get_offload_manager(manager_name)
        tm = manager.get_tensor_manager()
        assert tm is not None
        controller = tm.tensor_layer_loader.allocation_controller
        slots = list(controller.block_map_gpu.values())
        live = list(compute_reachable_tensor_map(model).values())
        assert all(tensor.device == device for tensor in live)
        weight_bytes = storage_bytes(live + slots)
        slot_bytes = storage_bytes(slots)
        assert baseline - weight_bytes == selected_storage - slot_bytes
        assert slot_bytes == 128 and selected_storage == (192 if padded_index == 0 else 256)
        assert weight_bytes == (384 if padded_index == 0 else 320)
        assert weight_bytes <= state.gpu_budget_bytes <= 385
        assert controller.get_gpu_memory_bytes() == slot_bytes
        assert model.sidecar.untyped_storage().nbytes() == 96
        assert model.sidecar.untyped_storage()._cdata == model.sidecars[1]["view"].untyped_storage()._cdata
        assert model.sidecar is model.sidecar_alias
        with torch.no_grad():
            torch.testing.assert_close(proxy(cpu_input.to(device)).cpu(), expected_output)
        assert geometry == {
            name: (id(tensor), tensor.shape, tensor.stride(), tensor.dtype) for name, tensor in model.named_parameters()
        }
        print(f"phase=storage-budget-cuda status=passed resident={weight_bytes - slot_bytes} slots={slot_bytes}")
    finally:
        ft.release(name=manager_name)
    for name, tensor in model.named_parameters():
        torch.testing.assert_close(tensor.cpu(), expected[name], rtol=0, atol=0)
