# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-layer transfer curves: strategies price each layer's tensors on that layer's curve."""

from __future__ import annotations

import pytest

from flextensor.collectors import LayerStatistics, TensorStatistics
from flextensor.memory_transfer_interpolator import (
    LabeledTransferInterpolator,
    MemoryTransferInterpolator,
    as_interpolator,
)
from flextensor.strategy import AdaptiveStrategy, BudgetFillStrategy, GlobalOffloadStrategy, KnapsackBlockStrategy

_MIB = 1 << 20
# 25 GiB/s from 1 MiB to 1 GiB, and a curve twice as fast.
_RAW = {(_MIB << shift): (_MIB << shift) / (25 << 30) * 1000 for shift in range(11)}
_FAST = {size: duration / 2 for size, duration in _RAW.items()}


def _layers() -> list[LayerStatistics]:
    curve = MemoryTransferInterpolator(_RAW)
    return [
        LayerStatistics(
            label=f"L{layer}",
            duration=10.0,
            tensors=[
                TensorStatistics(
                    tensor_id=layer * 10 + index,
                    name=f"L{layer}.t{index}",
                    size_bytes=64 * _MIB,
                    load_time_ms=curve.bytes_to_duration(64 * _MIB),
                )
                for index in range(6)
            ],
        )
        for layer in range(4)
    ]


def _offloaded(strategy_map: dict[str, list[TensorStatistics]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for tensors in strategy_map.values():
        for tensor in tensors:
            owner = tensor.name.split(".")[0]
            counts[owner] = counts.get(owner, 0) + 1
    return counts


def test_each_label_uses_its_own_curve_and_others_the_default() -> None:
    curves = LabeledTransferInterpolator(_RAW, {"L2": _FAST})
    raw = MemoryTransferInterpolator(_RAW)

    assert curves.bytes_to_duration(256 * _MIB, label="L2") == pytest.approx(raw.bytes_to_duration(256 * _MIB) / 2)
    assert curves.duration_to_bytes(5.0, label="L2") == pytest.approx(2 * raw.duration_to_bytes(5.0))
    for label in (None, "L1", "missing"):
        assert curves.bytes_to_duration(256 * _MIB, label=label) == raw.bytes_to_duration(256 * _MIB)
        assert curves.duration_to_bytes(5.0, label=label) == raw.duration_to_bytes(5.0)


def test_as_interpolator_keeps_an_interpolator_and_wraps_a_curve() -> None:
    curves = LabeledTransferInterpolator(_RAW, {"L2": _FAST})

    assert as_interpolator(curves) is curves
    wrapped = as_interpolator(_RAW)
    assert type(wrapped) is MemoryTransferInterpolator
    assert wrapped.bytes_to_duration(3 * _MIB) == MemoryTransferInterpolator(_RAW).bytes_to_duration(3 * _MIB)


@pytest.mark.parametrize(
    "make",
    [
        lambda: GlobalOffloadStrategy(n_blocks=2),
        lambda: KnapsackBlockStrategy(n_blocks=2),
        lambda: BudgetFillStrategy(n_blocks=2, seed=0),
        lambda: AdaptiveStrategy(n_blocks=2, min_blocks=2),
    ],
    ids=["global", "knapsack-block", "budget-fill", "adaptive"],
)
@pytest.mark.parametrize("budget", [None, 1500 * _MIB], ids=["latency", "memory"])
def test_curve_and_equivalent_interpolator_plan_identically(make, budget: int | None) -> None:
    if budget is None and isinstance(make(), BudgetFillStrategy):
        pytest.skip("BudgetFillStrategy requires a memory budget")
    layers = _layers()

    from_curve = make().compute(layers, _RAW, budget)
    from_interpolator = make().compute(layers, LabeledTransferInterpolator(_RAW, {}), budget)

    assert {label: [t.tensor_id for t in tensors] for label, tensors in from_curve.strategy_map.items()} == {
        label: [t.tensor_id for t in tensors] for label, tensors in from_interpolator.strategy_map.items()
    }


def test_layer_on_a_faster_curve_offloads_more_in_the_same_window() -> None:
    layers = _layers()

    uniform = GlobalOffloadStrategy(n_blocks=2).compute(layers, _RAW)
    labeled = GlobalOffloadStrategy(n_blocks=2).compute(layers, LabeledTransferInterpolator(_RAW, {"L2": _FAST}))

    assert _offloaded(labeled.strategy_map)["L2"] > _offloaded(uniform.strategy_map)["L2"]
    assert _offloaded(labeled.strategy_map)["L1"] == _offloaded(uniform.strategy_map)["L1"]
