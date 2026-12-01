# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-ANS state takeover frees each source weight once its block is packed."""

from __future__ import annotations

import uuid
from typing import Any

import pytest
import torch
from torch import nn
from torch.multiprocessing.reductions import StorageWeakRef

import flextensor as ft
from flextensor.allocation_block import AllocationBlock
from flextensor.collectors import LayerStatistics, TensorStatistics
from flextensor.loaders import RawBlockController
from flextensor.state_handler import TensorManagerState

pytestmark = pytest.mark.gpu_sm_min_80

_LAYERS = 3


def _model() -> nn.Sequential:
    model = nn.Sequential(*(nn.Linear(1024, 1024, bias=False) for _ in range(_LAYERS))).eval()
    with torch.no_grad():
        for index, layer in enumerate(model):
            layer.weight.copy_(torch.eye(1024) * (0.5 + index / 16) + torch.eye(1024).roll(1, dims=1) / 8)
    return model


def _compressed_state(model: nn.Sequential, loader_type: str) -> TensorManagerState:
    """One label and one block per layer, every block planned as CPU-ANS."""
    labels = [str(index) for index in range(_LAYERS)]
    stats = {
        label: [
            TensorStatistics(
                tensor_id=id(model[int(label)].weight),
                name=f"{label}.weight",
                size_bytes=model[int(label)].weight.numel() * model[int(label)].weight.element_size(),
                load_time_ms=1.0,
            )
        ]
        for label in labels
    }
    label_bytes = {label: stats[label][0].size_bytes for label in labels}
    managed = [stat for label in labels for stat in stats[label]]
    return TensorManagerState(
        loader_type=loader_type,
        tensor_id_to_name_map={id(tensor): name for name, tensor in model.named_parameters()},
        allocation_ordered={index: [label] for index, label in enumerate(labels)},
        label_to_size_map=label_bytes,
        block_sizes={index: label_bytes[label] for index, label in enumerate(labels)},
        load_strategy=stats,
        release_strategy={},
        label_to_block_id={label: index for index, label in enumerate(labels)},
        stats=[LayerStatistics(label=label, tensors=stats[label], duration=1.0) for label in labels],
        transfer_to_compute_map={label: label for label in labels},
        view_tensors_ids=[stat.tensor_id for stat in managed],
        view_tensors_names=[stat.name for stat in managed],
        gpu_tensors_names=[],
        shm_block_name_map=None,
        ans_plan=dict.fromkeys(labels, True),
    )


@pytest.mark.parametrize("loader_type", ["allocation_block_transfer", "raw_block_transfer"])
def test_cpu_ans_takeover_frees_each_source_once_its_block_is_packed(
    loader_type: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    live_sources_per_block: list[set[str]] = []
    sources: dict[str, StorageWeakRef] = {}

    def record_live_sources() -> None:
        live_sources_per_block.append({name for name, storage in sources.items() if not storage.expired()})

    pack_allocation_block = AllocationBlock._tensors_to_memory_block  # noqa: SLF001
    combine_raw_block = RawBlockController.combine_tensors

    def pack_and_record(self: AllocationBlock) -> None:
        if self.tensors:
            record_live_sources()
        pack_allocation_block(self)

    def combine_and_record(self: RawBlockController, *args: Any, **kwargs: Any) -> Any:
        record_live_sources()
        return combine_raw_block(self, *args, **kwargs)

    monkeypatch.setattr(AllocationBlock, "_tensors_to_memory_block", pack_and_record)
    monkeypatch.setattr(RawBlockController, "combine_tensors", combine_and_record)
    config = ft.OffloadConfig(
        include_patterns=[str(index) for index in range(_LAYERS)],
        exclude_patterns=[],
        transfer_mode=loader_type,
        gpu_device=device.index or 0,
        pinned_memory_mode="host_register",
        cpu_ans_enabled=True,
        cpu_ans_planning=False,
        ans_buffer_bytes=2 << 20,
    )
    manager_name = f"cpu-ans-takeover-host-memory-{uuid.uuid4().hex}"
    cpu_input = torch.linspace(-1, 1, 1024).reshape(1, 1024)
    for _cycle in range(2):
        model = _model()
        values_before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
        with torch.no_grad():
            expected_output = model(cpu_input)
        state = _compressed_state(model, loader_type)
        sources.clear()
        sources.update({name: StorageWeakRef(p.untyped_storage()) for name, p in model.named_parameters()})
        live_sources_per_block.clear()
        try:
            proxy = ft.offload_from_state(model, state, config=config, name=manager_name, allow_strategy_replan=False)
            tensor_manager = ft.get_offload_manager(manager_name).get_tensor_manager()
            assert tensor_manager is not None
            ans = tensor_manager.tensor_layer_loader.allocation_controller.ans_transfer
            assert set(ans.blocks) == set(state.load_strategy)

            # Host RAM holds at most the loaded model plus one block: each layer's source is gone
            # before the next layer's block is packed, and none survives setup.
            assert live_sources_per_block == [
                {"0.weight", "1.weight", "2.weight"},
                {"1.weight", "2.weight"},
                {"2.weight"},
            ]
            assert all(storage.expired() for storage in sources.values())
            with torch.no_grad():
                torch.testing.assert_close(proxy(cpu_input.to(device)).cpu(), expected_output, rtol=1e-5, atol=1e-6)
        finally:
            ft.release(name=manager_name)
        for name, parameter in model.named_parameters():
            torch.testing.assert_close(parameter, values_before[name], rtol=0, atol=0)
