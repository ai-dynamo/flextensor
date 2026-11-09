# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Strategy wrapper that plans offloading with CPU-ANS retrieval cost and picks ANS or raw per block."""

from __future__ import annotations

import logging
import warnings
from collections.abc import Mapping  # noqa: TC003 - beartype checks runtime annotations.
from dataclasses import dataclass, field
from typing import Any

from flextensor.collectors import LayerStatistics, TensorStatistics  # noqa: TC001
from flextensor.compression.cost_model import AnsCostModel, DecodeModel
from flextensor.compression.ratio_estimator import BlockRatios, RatioEstimate  # noqa: TC001
from flextensor.memory_transfer_interpolator import LabeledTransferInterpolator, TransferStats, as_interpolator

from .protocol import Strategy, StrategyResult

LOGGER = logging.getLogger(__name__)

TRANSFER_DICT_DEPRECATION = (
    "A custom Strategy receiving memory_stats as a {bytes: ms} dict under CPU-ANS planning is deprecated "
    "and will be removed in v0.7.0. Use a MemoryTransferInterpolator instead: accept both with "
    "flextensor.memory_transfer_interpolator.as_interpolator(memory_stats)."
)


def _accepts_interpolator(strategy: Strategy) -> bool:
    """Built-in strategies take an interpolator; others keep the documented ``{bytes: ms}`` dict until v0.7.0."""
    return str(getattr(type(strategy).compute, "__module__", "")).startswith("flextensor.")


@dataclass(frozen=True)
class AnsBlockPlan:
    """Predicted retrieval of one offloaded block, raw and through CPU-ANS."""

    size_bytes: int
    ratio: float
    raw_ms: float
    ans_ms: float

    @property
    def use_ans(self) -> bool:
        """Ties stay raw, matching the runtime's strict-improvement rule."""
        return self.ans_ms < self.raw_ms

    @property
    def duration_ms(self) -> float:
        return min(self.raw_ms, self.ans_ms)


@dataclass
class AnsStrategyResult(StrategyResult):
    """:class:`StrategyResult` with the CPU-ANS decision of every offloaded label."""

    cost: AnsCostModel | None = None
    """Planning cost model at the model-wide ratio; ``None`` when no transfer curve was given."""

    ans_plan: dict[str, AnsBlockPlan] = field(default_factory=dict)
    """Per offloaded label, priced at the block's own estimated ratio."""


def _block_plan(cost: AnsCostModel, size_bytes: int, ratio: float) -> AnsBlockPlan:
    return AnsBlockPlan(size_bytes, ratio, cost.raw_ms(size_bytes), cost.ans_ms(size_bytes, ratio))


def plan_blocks(cost: AnsCostModel, sizes: Mapping[str, int], ratios: Mapping[str, float]) -> dict[str, AnsBlockPlan]:
    """ANS or raw for each label of ``sizes`` bytes, priced at its ratio in ``ratios``; empty labels are skipped."""
    plans = {label: _block_plan(cost, size, ratios[label]) for label, size in sizes.items() if size > 0}
    chosen = [plan for plan in plans.values() if plan.use_ans]
    LOGGER.info(
        "CPU-ANS plan: model ratio=%.4f, %d/%d labels ANS (%.1f/%.1f GiB)",
        cost.ratio,
        len(chosen),
        len(plans),
        sum(plan.size_bytes for plan in chosen) / (1 << 30),
        sum(plan.size_bytes for plan in plans.values()) / (1 << 30),
    )
    return plans


class AnsPlannedStrategy:
    """Run ``inner`` on the effective CPU-ANS transfer curve, then decide ANS or raw per offloaded label.

    Each layer gets its own curve, ``min(raw(s), raw(r*s) + decode(s))`` at the byte-weighted
    ratio ``r`` of its candidate tensors, so a layer that compresses better can offload more
    in the same window; unlabeled queries use the ratio of all candidates. Per-tensor
    ``load_time_ms`` is scaled on copies by its layer curve's gain at the tensor's size. The returned
    ``strategy_map`` references the caller's measured tensors. Each offloaded label is
    then priced at its own estimated ratio, so a block that compresses worse than the
    model can stay raw. Without ``memory_stats`` ``inner`` runs unchanged and nothing
    uses ANS.

    Built-in strategies receive the per-layer curves as a :class:`LabeledTransferInterpolator`.
    A custom ``inner`` receives the model-wide curve as the documented ``{bytes: ms}`` dict.

    .. deprecated:: v0.6.0
        From v0.7.0 a custom ``inner`` receives a :class:`MemoryTransferInterpolator` instead of the dict.

    ``ratios`` is keyed by ``tensor_id`` and must cover every tensor in ``layer_stats``.
    """

    def __init__(self, inner: Strategy, *, decode: DecodeModel, ratios: RatioEstimate) -> None:
        self.inner = inner
        self.decode = decode
        self.ratios = ratios

    def _ratio(self, tensors: list[TensorStatistics]) -> float:
        missing = sorted({tensor.name for tensor in tensors if tensor.tensor_id not in self.ratios.tensor_ratios})
        if missing:
            raise ValueError(f"no CPU-ANS ratio estimate for {len(missing)} tensors, e.g. {missing[:3]}")
        return self.ratios.block_ratio({tensor.tensor_id for tensor in tensors})

    def compute(
        self,
        layer_stats: list[LayerStatistics],
        memory_stats: TransferStats | None = None,
        max_gpu_mem_bytes: int | None = None,
    ) -> AnsStrategyResult:
        """Compute ``inner``'s strategy on effective transfer times and plan CPU-ANS per label."""
        if memory_stats is None:
            result = self.inner.compute(layer_stats, memory_stats, max_gpu_mem_bytes)
            return AnsStrategyResult(strategy_map=result.strategy_map, block_data=result.block_data)
        transfer = as_interpolator(memory_stats)
        cost = AnsCostModel(
            transfer, self.decode, self._ratio([tensor for layer in layer_stats for tensor in layer.tensors])
        )
        layer_costs = {
            layer.label: AnsCostModel(transfer, self.decode, self._ratio(layer.tensors)) for layer in layer_stats
        }
        effective_layers = [
            layer.model_copy(
                update={
                    "tensors": [
                        tensor.model_copy(
                            update={
                                "load_time_ms": tensor.load_time_ms
                                * layer_costs[layer.label].duration(tensor.size_bytes)
                                / cost.raw_ms(tensor.size_bytes)
                            }
                        )
                        if tensor.size_bytes > 0
                        else tensor
                        for tensor in layer.tensors
                    ]
                }
            )
            for layer in layer_stats
        ]
        transfers: Any
        if _accepts_interpolator(self.inner):
            transfers = LabeledTransferInterpolator(
                cost.effective_transfers(),
                {label: layer_cost.effective_transfers() for label, layer_cost in layer_costs.items()},
            )
        else:
            # Custom strategies get the model-wide curve; their load_time_ms still follows each layer's curve.
            warnings.warn(TRANSFER_DICT_DEPRECATION, DeprecationWarning, stacklevel=2)
            transfers = cost.effective_transfers()
        result = self.inner.compute(effective_layers, transfers, max_gpu_mem_bytes)
        measured = {tensor.tensor_id: tensor for layer in layer_stats for tensor in layer.tensors}
        strategy_map = {
            label: [measured.get(tensor.tensor_id, tensor) for tensor in tensors]
            for label, tensors in result.strategy_map.items()
        }
        sizes = {label: sum(tensor.size_bytes for tensor in tensors) for label, tensors in strategy_map.items()}
        ratios = {label: self._ratio(tensors) for label, tensors in strategy_map.items() if sizes[label] > 0}
        ans_plan = plan_blocks(cost, sizes, ratios)
        return AnsStrategyResult(strategy_map=strategy_map, block_data=result.block_data, cost=cost, ans_plan=ans_plan)


@dataclass(frozen=True)
class AnsPlanCheck:
    """One label's plan at its estimated ratio against the same label at its exact ratio."""

    estimated: AnsBlockPlan
    exact: AnsBlockPlan

    @property
    def ratio_error(self) -> float:
        """Relative error of the estimate; positive when the block compresses worse than planned."""
        return self.exact.ratio / self.estimated.ratio - 1.0

    @property
    def decision_differs(self) -> bool:
        return self.estimated.use_ans != self.exact.use_ans


def verify_plan(result: AnsStrategyResult, exact: BlockRatios) -> dict[str, AnsPlanCheck]:
    """Re-price every planned label at its exact ratio, e.g. from :func:`measure_blocks` keyed by label."""
    if result.cost is None:
        return {}
    missing = sorted(result.ans_plan.keys() - exact.block_ratios.keys())
    if missing:
        raise ValueError(f"no exact ratio for {len(missing)} planned labels, e.g. {missing[:3]}")
    checks = {
        label: AnsPlanCheck(plan, _block_plan(result.cost, plan.size_bytes, exact.block_ratios[label]))
        for label, plan in result.ans_plan.items()
    }
    if checks:
        worst = max(checks.items(), key=lambda item: abs(item[1].ratio_error))
        LOGGER.info(
            "CPU-ANS plan check: max ratio error %+.3f%% (%s), %d decisions differ, retrieval %+.3f ms in total",
            worst[1].ratio_error * 100,
            worst[0],
            sum(check.decision_differs for check in checks.values()),
            sum(check.exact.duration_ms - check.estimated.duration_ms for check in checks.values()),
        )
    return checks
