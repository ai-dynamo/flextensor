# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Planning with CPU-ANS: effective curve for the inner strategy, then ANS or raw per label."""

from __future__ import annotations

import pytest

from flextensor.collectors import LayerStatistics, TensorStatistics
from flextensor.compression.cost_model import AnsCostModel, DecodeModel
from flextensor.compression.ratio_estimator import BlockRatios, RatioEstimate
from flextensor.memory_transfer_interpolator import (
    LabeledTransferInterpolator,
    MemoryTransferInterpolator,
    TransferStats,
)
from flextensor.strategy import BudgetFillStrategy, GlobalOffloadStrategy, NthLayerStrategy, cpu_ans
from flextensor.strategy.cpu_ans import AnsPlannedStrategy, plan_blocks, verify_plan
from flextensor.strategy.protocol import StrategyResult

_MIB = 1 << 20
_DECODE = DecodeModel(floor_ms=0.085, knee_bytes=32 * _MIB, offset_ms=0.108, ms_per_byte=0.000237 / _MIB)
# 25 GiB/s host-to-device copies from 1 MiB to 1 GiB.
_MEMORY_STATS = {(_MIB << shift): 0.005 + (_MIB << shift) / (25 << 30) * 1000 for shift in range(11)}


class _Recording:
    """Offloads every tensor of every layer and keeps what it was given."""

    def __init__(self) -> None:
        self.layer_stats: list[LayerStatistics] = []
        self.memory_stats: TransferStats | None = None

    def compute(
        self,
        layer_stats: list[LayerStatistics],
        memory_stats: TransferStats | None = None,
        max_gpu_mem_bytes: int | None = None,
    ) -> StrategyResult:
        self.layer_stats, self.memory_stats = layer_stats, memory_stats
        return StrategyResult(strategy_map={layer.label: list(layer.tensors) for layer in layer_stats})


class _DictStrategy:
    """A custom strategy written to the documented ``{bytes: ms}`` contract."""

    def __init__(self) -> None:
        self.memory_stats: dict[int, float] | None = None

    def compute(
        self,
        layer_stats: list[LayerStatistics],
        memory_stats: dict[int, float] | None = None,
        max_gpu_mem_bytes: int | None = None,
    ) -> StrategyResult:
        assert memory_stats is not None
        MemoryTransferInterpolator(memory_stats)
        self.memory_stats = dict(memory_stats.items())
        return StrategyResult(strategy_map={layer.label: list(layer.tensors) for layer in layer_stats})


class _OverridingNthLayer(NthLayerStrategy):
    """A user subclass of a built-in strategy that overrides ``compute``."""

    received: object = None

    def compute(
        self,
        layer_stats: list[LayerStatistics],
        memory_stats: dict[int, float] | None = None,
        max_gpu_mem_bytes: int | None = None,
    ) -> StrategyResult:
        type(self).received = memory_stats
        return super().compute(layer_stats, memory_stats, max_gpu_mem_bytes)


class _InheritingNthLayer(NthLayerStrategy):
    """A user subclass that keeps the built-in ``compute``."""


@pytest.fixture(autouse=True)
def _recording_is_builtin(monkeypatch: pytest.MonkeyPatch) -> None:
    """``_Recording`` stands in for a built-in strategy, which receives the per-layer curves."""
    accepts = cpu_ans._accepts_interpolator
    monkeypatch.setattr(
        cpu_ans, "_accepts_interpolator", lambda strategy: isinstance(strategy, _Recording) or accepts(strategy)
    )


def _layers() -> list[LayerStatistics]:
    curve = MemoryTransferInterpolator(_MEMORY_STATS)
    sizes = {"layers.0.a": 192 * _MIB, "layers.0.b": 64 * _MIB, "layers.1.a": 256 * _MIB, "layers.2.a": 4 * _MIB}
    tensors = [
        TensorStatistics(tensor_id=index, name=name, size_bytes=size, load_time_ms=curve.bytes_to_duration(size))
        for index, (name, size) in enumerate(sizes.items())
    ]
    return [
        LayerStatistics(label="L0", tensors=tensors[:2], duration=12.0),
        LayerStatistics(label="L1", tensors=tensors[2:3], duration=12.0),
        LayerStatistics(label="L2", tensors=tensors[3:], duration=12.0),
    ]


def _ratios(layers: list[LayerStatistics], overrides: dict[str, float]) -> RatioEstimate:
    tensors = [tensor for layer in layers for tensor in layer.tensors]
    return RatioEstimate(
        tensor_ratios={tensor.tensor_id: overrides.get(tensor.name, 0.8) for tensor in tensors},
        tensor_bytes={tensor.tensor_id: tensor.size_bytes for tensor in tensors},
        dtype_ratios={},
    )


def test_inner_plans_on_each_layers_effective_curve() -> None:
    layers, inner = _layers(), _Recording()
    ratios = _ratios(layers, {"layers.1.a": 0.995})

    result = AnsPlannedStrategy(inner, decode=_DECODE, ratios=ratios).compute(layers, _MEMORY_STATS, 1 << 30)

    transfer = MemoryTransferInterpolator(_MEMORY_STATS)
    model_ratio = ratios.block_ratio(ratios.tensor_ratios)
    assert result.cost is not None
    assert result.cost.ratio == pytest.approx(model_ratio)
    assert isinstance(inner.memory_stats, LabeledTransferInterpolator)
    curves = inner.memory_stats
    expected = {
        layer.label: AnsCostModel(transfer, _DECODE, ratios.block_ratio(t.tensor_id for t in layer.tensors))
        for layer in layers
    }
    model = AnsCostModel(transfer, _DECODE, model_ratio)
    for size in (8 * _MIB, 64 * _MIB, 256 * _MIB):
        assert curves.bytes_to_duration(size) == pytest.approx(model.duration(size), rel=1e-3)
        for label, cost in expected.items():
            assert curves.bytes_to_duration(size, label=label) == pytest.approx(cost.duration(size), rel=1e-3)
    # The poorly compressing layer keeps its raw curve; the others transfer more per millisecond.
    window_ms = transfer.bytes_to_duration(256 * _MIB)
    assert curves.duration_to_bytes(window_ms, label="L1") == pytest.approx(256 * _MIB, rel=1e-3)
    assert curves.duration_to_bytes(window_ms, label="L0") > 1.1 * 256 * _MIB
    planned = {tensor.name: tensor for layer in inner.layer_stats for tensor in layer.tensors}
    for layer in layers:
        cost = expected[layer.label]
        for tensor in layer.tensors:
            gain = cost.duration(tensor.size_bytes) / cost.raw_ms(tensor.size_bytes)
            assert planned[tensor.name].load_time_ms == pytest.approx(tensor.load_time_ms * gain)
    assert planned["layers.0.a"].load_time_ms < layers[0].tensors[0].load_time_ms
    assert planned["layers.1.a"].load_time_ms == pytest.approx(layers[1].tensors[0].load_time_ms)
    assert planned["layers.2.a"].load_time_ms == pytest.approx(layers[2].tensors[0].load_time_ms)


def test_result_references_measured_tensors() -> None:
    layers = _layers()

    result = AnsPlannedStrategy(_Recording(), decode=_DECODE, ratios=_ratios(layers, {})).compute(layers, _MEMORY_STATS)

    for layer in layers:
        planned = result.strategy_map[layer.label]
        assert all(ours is theirs for ours, theirs in zip(planned, layer.tensors, strict=True))


def test_each_label_is_priced_at_its_own_ratio() -> None:
    layers = _layers()

    result = AnsPlannedStrategy(
        _Recording(), decode=_DECODE, ratios=_ratios(layers, {"layers.0.b": 0.9, "layers.1.a": 0.995})
    ).compute(layers, _MEMORY_STATS)

    assert result.ans_plan["L0"].size_bytes == 256 * _MIB
    assert result.ans_plan["L0"].ratio == pytest.approx((0.8 * 192 + 0.9 * 64) / 256)
    assert result.ans_plan["L0"].use_ans
    assert not result.ans_plan["L1"].use_ans
    assert not result.ans_plan["L2"].use_ans
    assert result.ans_plan["L0"].duration_ms == pytest.approx(result.ans_plan["L0"].ans_ms)


def test_plan_blocks_prices_each_label_and_skips_empty_ones() -> None:
    cost = AnsCostModel(MemoryTransferInterpolator(_MEMORY_STATS), _DECODE, 0.85)

    plans = plan_blocks(cost, {"A": 256 * _MIB, "B": 256 * _MIB, "C": 0}, {"A": 0.8, "B": 0.995, "C": 0.8})

    assert set(plans) == {"A", "B"}
    assert plans["A"].use_ans and plans["A"].ratio == pytest.approx(0.8)
    assert not plans["B"].use_ans and plans["B"].ratio == pytest.approx(0.995)


def test_without_memory_stats_inner_runs_unchanged_and_nothing_uses_ans() -> None:
    layers, inner = _layers(), _Recording()

    result = AnsPlannedStrategy(inner, decode=_DECODE, ratios=_ratios(layers, {})).compute(layers)

    assert inner.memory_stats is None
    assert inner.layer_stats is layers
    assert result.cost is None
    assert result.ans_plan == {}
    assert verify_plan(result, BlockRatios({}, {})) == {}


def test_missing_ratio_is_rejected() -> None:
    layers = _layers()
    ratios = _ratios(layers, {})
    del ratios.tensor_ratios[layers[2].tensors[0].tensor_id]

    with pytest.raises(ValueError, match=r"layers\.2\.a"):
        AnsPlannedStrategy(_Recording(), decode=_DECODE, ratios=ratios).compute(layers, _MEMORY_STATS)


def test_verify_plan_reprices_at_exact_ratios() -> None:
    layers = _layers()
    result = AnsPlannedStrategy(_Recording(), decode=_DECODE, ratios=_ratios(layers, {})).compute(layers, _MEMORY_STATS)

    checks = verify_plan(result, BlockRatios({"L0": 0.84, "L1": 0.999, "L2": 0.8}, {}))

    assert checks["L0"].ratio_error == pytest.approx(0.05)
    assert checks["L0"].exact.ans_ms > checks["L0"].estimated.ans_ms
    assert not checks["L0"].decision_differs
    assert checks["L1"].decision_differs
    assert not checks["L1"].exact.use_ans
    assert checks["L2"].ratio_error == pytest.approx(0.0)


def test_verify_plan_requires_every_planned_label() -> None:
    layers = _layers()
    result = AnsPlannedStrategy(_Recording(), decode=_DECODE, ratios=_ratios(layers, {})).compute(layers, _MEMORY_STATS)

    with pytest.raises(ValueError, match="L2"):
        verify_plan(result, BlockRatios({"L0": 0.8, "L1": 0.8}, {}))


def test_built_in_strategies_take_interpolators_and_custom_ones_keep_the_dict() -> None:
    assert cpu_ans._accepts_interpolator(BudgetFillStrategy(n_blocks=2))
    assert cpu_ans._accepts_interpolator(GlobalOffloadStrategy(n_blocks=2))
    assert cpu_ans._accepts_interpolator(_InheritingNthLayer(1))
    assert not cpu_ans._accepts_interpolator(_OverridingNthLayer(1))
    assert not cpu_ans._accepts_interpolator(_DictStrategy())


def test_custom_strategy_receives_the_model_wide_dict_with_a_deprecation_warning() -> None:
    layers, inner = _layers(), _DictStrategy()
    ratios = _ratios(layers, {"layers.1.a": 0.995})

    with pytest.warns(DeprecationWarning, match="removed in v0.7.0"):
        result = AnsPlannedStrategy(inner, decode=_DECODE, ratios=ratios).compute(layers, _MEMORY_STATS, 1 << 30)

    assert result.cost is not None
    assert inner.memory_stats == result.cost.effective_transfers()
    assert set(result.ans_plan) == {layer.label for layer in layers}
    assert result.ans_plan["L0"].use_ans and not result.ans_plan["L1"].use_ans


def test_subclass_overriding_compute_receives_the_dict() -> None:
    layers = _layers()

    with pytest.warns(DeprecationWarning):
        AnsPlannedStrategy(_OverridingNthLayer(1), decode=_DECODE, ratios=_ratios(layers, {})).compute(
            layers, _MEMORY_STATS
        )

    assert type(_OverridingNthLayer.received) is dict


def test_plan_overhead_prices_each_cpu_ans_label_at_its_own_ratio() -> None:
    """Mixed ratios: only the well-compressing layers are offloaded, through ANS, and fit their windows."""
    from flextensor.strategy.evaluation import estimate_plan_overhead

    size = 256 * _MIB
    layers = [
        LayerStatistics(
            label=f"L{i}",
            tensors=[
                TensorStatistics(tensor_id=i, name=f"t{i}", size_bytes=size, load_time_ms=size / (25 << 30) * 1000)
            ],
            duration=4.0,
        )
        for i in range(8)
    ]
    ratios = {i: 0.2 if i % 2 == 0 else 0.99 for i in range(8)}
    estimate = RatioEstimate(ratios, dict.fromkeys(ratios, size), {})

    result = AnsPlannedStrategy(BudgetFillStrategy(), decode=_DECODE, ratios=estimate).compute(
        layers, _MEMORY_STATS, int(1.5 * (1 << 30))
    )

    offloaded = {label for label, tensors in result.strategy_map.items() if tensors}
    assert offloaded and all(result.ans_plan[label].use_ans for label in offloaded)
    assert all(result.ans_plan[label].duration_ms < 4.0 for label in offloaded)
    assert estimate_plan_overhead(result, layers, _MEMORY_STATS) == 0.0
    raw_priced_overhead = estimate_plan_overhead(
        StrategyResult(strategy_map=result.strategy_map), layers, _MEMORY_STATS
    )
    assert raw_priced_overhead > 0.1
