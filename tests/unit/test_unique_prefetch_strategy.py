# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unique slots filled by a trap-ahead prefetch instead of a bulk copy."""

from __future__ import annotations

import pytest

from flextensor.collectors import LayerStatistics, TensorStatistics
from flextensor.strategy import UniqueBlockPrefetchStrategy
from flextensor.strategy.protocol import StrategyComputeError

MIB = 1024 * 1024


def _tensor(tensor_id: int, size_bytes: int, load_time_ms: float = 0.0) -> TensorStatistics:
    return TensorStatistics(
        tensor_id=tensor_id,
        name=f"t{tensor_id}",
        size_bytes=size_bytes,
        load_time_ms=load_time_ms,
    )


def _layers(count: int, *, compute_ms: float, load_time_ms: float) -> list[LayerStatistics]:
    return [
        LayerStatistics(
            label=f"layer.{index}",
            tensors=[_tensor(index + 1, 2 * MIB, load_time_ms)],
            duration=compute_ms,
        )
        for index in range(count)
    ]


def test_prefetch_schedules_each_trap_one_trap_early() -> None:
    layers = [
        LayerStatistics(label="layer.0", tensors=[_tensor(1, 64)], duration=1.0),
        LayerStatistics(label="layer.1", tensors=[_tensor(2, 128)], duration=1.0),
        LayerStatistics(label="layer.2", tensors=[_tensor(3, 32)], duration=1.0),
    ]
    result = UniqueBlockPrefetchStrategy(threshold_mb=0.0).compute(layers)

    # layer.0 stays resident, so its trap is free to carry layer.1's H2D.
    assert set(result.strategy_map) == {"layer.0", "layer.1"}
    assert result.strategy_map["layer.0"][0].tensor_id == 2
    assert result.strategy_map["layer.1"][0].tensor_id == 3
    assert result.block_data is not None
    assert result.block_data.transfer_to_compute_map == {
        "layer.0": "layer.1",
        "layer.1": "layer.2",
    }
    assert result.block_data.label_to_block_id == {"layer.0": 0, "layer.1": 1}
    assert result.block_data.block_sizes == {0: 128, 1: 32}


def test_prefetch_uses_previous_trap_even_when_it_holds_no_weights() -> None:
    layers = [
        LayerStatistics(label="layer.0", tensors=[_tensor(1, 64)], duration=1.0),
        LayerStatistics(label="gap", tensors=[], duration=1.0),
        LayerStatistics(label="layer.1", tensors=[_tensor(2, 128)], duration=1.0),
    ]
    result = UniqueBlockPrefetchStrategy(threshold_mb=0.0).compute(layers)

    assert result.block_data is not None
    assert result.block_data.transfer_to_compute_map == {"gap": "layer.1"}
    assert result.block_data.label_to_block_id == {"gap": 0}


def test_prefetch_keeps_sub_threshold_tensors_resident() -> None:
    layers = [
        LayerStatistics(label="layer.0", tensors=[_tensor(1, 2 * MIB)], duration=1.0),
        LayerStatistics(label="layer.1", tensors=[_tensor(2, 10)], duration=1.0),
        LayerStatistics(label="layer.2", tensors=[_tensor(3, 2 * MIB)], duration=1.0),
    ]
    result = UniqueBlockPrefetchStrategy(threshold_mb=0.1).compute(layers)

    assert result.block_data is not None
    assert result.block_data.label_to_block_id == {"layer.1": 0}


def test_prefetch_hard_caps_full_model_bytes() -> None:
    layers = [
        LayerStatistics(label="layer.0", tensors=[_tensor(1, 100)], duration=1.0),
        LayerStatistics(label="layer.1", tensors=[_tensor(2, 100)], duration=1.0),
    ]
    with pytest.raises(StrategyComputeError, match="residency='full_model'"):
        UniqueBlockPrefetchStrategy(threshold_mb=0.0).compute(layers, max_gpu_mem_bytes=150)


@pytest.mark.parametrize("sizes", [(65536, 65536), (65536, 2 << 20), (2 << 20, 65536)])
@pytest.mark.parametrize("max_stall_ms", [None, 0.0])
def test_budget_includes_small_residents_with_or_without_stall_budget(sizes, max_stall_ms):
    layers = [
        LayerStatistics(label=str(i), tensors=[_tensor(i, size, 0.1)], duration=1.0) for i, size in enumerate(sizes)
    ]
    strategy = UniqueBlockPrefetchStrategy(max_stall_ms=max_stall_ms)
    with pytest.raises(StrategyComputeError, match="residency='full_model'"):
        strategy.compute(layers, max_gpu_mem_bytes=sum(sizes) - 1)
    strategy.compute(layers, max_gpu_mem_bytes=sum(sizes))


def test_prefetch_streams_everything_when_no_stall_budget_is_set() -> None:
    # 15 ms of H2D per trap against 10 ms of compute: the fill cannot fully
    # hide, but without a budget the whole model still goes through slots.
    layers = _layers(5, compute_ms=10.0, load_time_ms=15.0)
    result = UniqueBlockPrefetchStrategy(threshold_mb=0.0, max_stall_ms=None).compute(layers)

    assert result.block_data is not None
    assert len(result.block_data.label_to_block_id) == 4


def test_prefetch_drops_the_traps_that_would_stall_under_a_budget() -> None:
    layers = _layers(5, compute_ms=10.0, load_time_ms=15.0)
    result = UniqueBlockPrefetchStrategy(threshold_mb=0.0, max_stall_ms=6.0).compute(layers)

    # Dropping layer.1 (5 ms stall) drains the queue enough that layer.2 and
    # layer.3 arrive in time and only layer.4 is left waiting 5 ms.
    assert result.block_data is not None
    assert result.block_data.transfer_to_compute_map == {
        "layer.1": "layer.2",
        "layer.2": "layer.3",
        "layer.3": "layer.4",
    }


def test_prefetch_with_zero_stall_budget_keeps_slow_traps_resident() -> None:
    layers = _layers(4, compute_ms=1.0, load_time_ms=50.0)
    result = UniqueBlockPrefetchStrategy(threshold_mb=0.0, max_stall_ms=0.0).compute(layers)

    assert result.strategy_map == {}
    assert result.block_data is not None
    assert result.block_data.block_sizes == {}


def test_prefetch_prefers_measured_transfer_curve_over_load_time() -> None:
    # load_time_ms says 0 ms; the curve says ~40 ms per 2 MiB, so the budget
    # must bite on the curve's numbers.
    layers = _layers(4, compute_ms=1.0, load_time_ms=0.0)
    memory_stats = {MIB: 20.0, 8 * MIB: 160.0}
    result = UniqueBlockPrefetchStrategy(threshold_mb=0.0, max_stall_ms=0.0).compute(
        layers,
        memory_stats=memory_stats,
    )

    assert result.strategy_map == {}


@pytest.mark.parametrize("max_stall_ms", [-1.0, float("nan"), float("inf"), float("-inf")])
def test_prefetch_rejects_invalid_stall_budget(max_stall_ms: float) -> None:
    with pytest.raises(ValueError, match="max_stall_ms"):
        UniqueBlockPrefetchStrategy(max_stall_ms=max_stall_ms)


@pytest.mark.parametrize("memory_stats", [None, {}])
@pytest.mark.parametrize("load_time_ms", [0.0, -1.0, float("nan"), float("inf")])
def test_stall_budget_rejects_unmeasured_transfer_in_partially_measured_trap(
    memory_stats: dict[int, float] | None, load_time_ms: float
) -> None:
    layers = _layers(2, compute_ms=1.0, load_time_ms=1.0)
    layers[1].tensors.append(_tensor(3, 2 * MIB, load_time_ms))
    with pytest.raises(StrategyComputeError, match=r"max_stall_ms.*positive.*finite"):
        UniqueBlockPrefetchStrategy(threshold_mb=0.0, max_stall_ms=0.0).compute(layers, memory_stats)


def test_stall_budget_does_not_require_measurements_for_resident_weights() -> None:
    layers = [
        LayerStatistics(label="first", tensors=[_tensor(1, 2 * MIB)], duration=1.0),
        LayerStatistics(label="small", tensors=[_tensor(2, 64)], duration=1.0),
    ]
    result = UniqueBlockPrefetchStrategy(max_stall_ms=0.0).compute(layers)
    assert result.strategy_map == {}
