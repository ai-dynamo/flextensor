# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch
from torch import nn

from flextensor.config import OffloadConfig
from flextensor.gpu_budget import STATE_ADOPTION_GPU_RESERVE_BYTES, CUDAMemorySnapshot
from flextensor.model_offload_scan import scan_loaded_model
from flextensor.offload_state_builder import build_conservative_state
from flextensor.strategy import StrategyResult


class _KeepResidentStrategy:
    def compute(self, layer_stats, memory_stats=None, max_gpu_mem_bytes=None):
        return StrategyResult(strategy_map={})


def _ring(block_type: type[nn.Module] = nn.Linear) -> nn.ModuleList:
    return nn.ModuleList(block_type(2, 2, bias=False) for _index in range(2))


def test_shared_scan_inventory_supports_nested_ring_units() -> None:
    ring = _ring()
    root = nn.Module()
    root.transformer = nn.Module()
    root.transformer.language_model = nn.Module()
    root.transformer.language_model.layers = ring

    scan = scan_loaded_model(
        root,
        tuple((0, index, block) for index, block in enumerate(ring)),
        torch.device("cuda:0"),
        exclude_patterns=[],
    )

    assert [layer.label for layer in scan.layer_stats] == [
        "transformer.language_model.layers.0",
        "transformer.language_model.layers.1",
    ]
    assert all(layer.duration == 1.0 for layer in scan.layer_stats)


def test_shared_scan_applies_no_default_exclusions() -> None:
    # GateLinear is what the vLLM adapter keeps resident by default; the shared scan must not apply engine policy.
    class GateLinear(nn.Linear):
        pass

    ring = _ring(GateLinear)

    scan = scan_loaded_model(
        ring,
        tuple((0, index, block) for index, block in enumerate(ring)),
        torch.device("cuda:0"),
    )

    assert [tensor.name for layer in scan.layer_stats for tensor in layer.tensors] == ["0.weight", "1.weight"]


def test_shared_builder_constructs_state_without_engine_adapter(monkeypatch) -> None:
    ring = _ring()
    scan = scan_loaded_model(
        ring,
        tuple((0, index, block) for index, block in enumerate(ring)),
        torch.device("cuda:0"),
    )
    monkeypatch.setattr(
        CUDAMemorySnapshot,
        "capture",
        classmethod(
            lambda cls, _device: cls(
                free_bytes=STATE_ADOPTION_GPU_RESERVE_BYTES + 1024,
                total_bytes=STATE_ADOPTION_GPU_RESERVE_BYTES + 2048,
                reserved_bytes=0,
                allocated_bytes=0,
            )
        ),
    )

    state = build_conservative_state(
        scan,
        OffloadConfig(
            load_strategy=_KeepResidentStrategy(),
            transfer_mode="strategy",
            pinned_memory=False,
        ),
        torch.device("cuda:0"),
        memory_stats={16: 1.0},
    )

    assert [layer.label for layer in state.stats] == ["0", "1"]
    assert state.load_strategy == {}
    # The takeover keeps this reserve free, so the budget must not count it.
    assert state.gpu_budget_bytes == 1024
    state.validate_internal()
