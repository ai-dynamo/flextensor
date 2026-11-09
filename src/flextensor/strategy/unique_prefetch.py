# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unique slots filled asynchronously, with a wait before each consuming trap."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

from flextensor.collectors import LayerStatistics, TensorStatistics  # noqa: TC001
from flextensor.memory_transfer_interpolator import MemoryTransferInterpolator, TransferStats, as_interpolator
from flextensor.strategy.protocol import BlockStrategyData, StrategyComputeError, StrategyResult
from flextensor.strategy.unique_resident import UniqueBlockResidentStrategy
from flextensor.strategy.utils import compute_label_to_size_map, validate_memory_params

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class _StreamedTrap:
    """One trap that gets its own GPU slot, prefetched at ``schedule_label``."""

    index: int
    label: str
    schedule_label: str
    tensors: list[TensorStatistics]
    size_bytes: int
    transfer_ms: float


@dataclass(frozen=True, slots=True)
class FillSimulation:
    """Predicted transfer, compute and stall times for the initial fill."""

    total_stall_ms: float
    stall_by_label: dict[str, float]
    total_transfer_ms: float
    total_compute_ms: float


def _transfer_ms(
    tensors: list[TensorStatistics],
    interpolator: MemoryTransferInterpolator | None,
    label: str,
    *,
    require_positive: bool = False,
) -> float:
    """Predicted H2D time for ``tensors``, from the size→time curve if available."""
    total = 0.0
    for tensor in tensors:
        if tensor.size_bytes <= 0:
            continue
        duration = (
            tensor.load_time_ms
            if interpolator is None
            else float(interpolator.bytes_to_duration(tensor.size_bytes, label=label))
        )
        if require_positive and (not math.isfinite(duration) or duration <= 0):
            raise StrategyComputeError(
                "max_stall_ms requires positive, finite transfer estimates for every prefetched tensor; "
                f"got {duration!r} ms for {tensor.name!r} ({tensor.size_bytes} bytes). "
                "Provide measured memory_stats or load_time_ms, or leave max_stall_ms unset."
            )
        total += max(0.0, duration)
    return total


def _simulate_fill(
    layer_stats: list[LayerStatistics],
    streamed: list[_StreamedTrap],
    scale: float,
) -> FillSimulation:
    """Walk the filling forward and accumulate per-trap stalls."""
    finish_by_index: dict[int, float] = {}
    transfer_clock = 0.0
    for item in streamed:
        transfer_clock += item.transfer_ms
        finish_by_index[item.index] = transfer_clock

    clock = 0.0
    stall_by_label: dict[str, float] = {}
    compute_total = 0.0
    for index, layer in enumerate(layer_stats):
        finish_ms = finish_by_index.get(index)
        if finish_ms is not None and finish_ms > clock:
            stall_by_label[layer.label] = finish_ms - clock
            clock = finish_ms
        window_ms = max(0.0, layer.duration) * scale
        compute_total += window_ms
        clock += window_ms

    return FillSimulation(
        total_stall_ms=float(sum(stall_by_label.values())),
        stall_by_label=stall_by_label,
        total_transfer_ms=transfer_clock,
        total_compute_ms=compute_total,
    )


class UniqueBlockPrefetchStrategy(UniqueBlockResidentStrategy):
    """Keep unique slots and overlap their initial fill with compute.

    The loader enqueues all copies at the first trap and waits per consuming
    trap. Valid slots are reused on subsequent forwards.

    Args:
        threshold_mb: Smaller tensors remain privately resident.
        scale: Scale profiled compute durations for the fill simulation.
        max_stall_ms: Finite, nonnegative fill-stall budget in milliseconds.
            Retain extra weights privately to meet it, or leave unset when all
            selected weights should share slots.
    """

    pipelined_fill = True

    def __init__(
        self,
        threshold_mb: float = 0.1,
        scale: float = 1.0,
        max_stall_ms: float | None = None,
    ) -> None:
        super().__init__(threshold_mb=threshold_mb)
        validate_memory_params(scale)
        if max_stall_ms is not None and (not math.isfinite(max_stall_ms) or max_stall_ms < 0):
            raise ValueError(f"max_stall_ms must be finite and >= 0, or None, got {max_stall_ms}")
        self.scale = scale
        self.max_stall_ms = max_stall_ms

    def compute(
        self,
        layer_stats: list[LayerStatistics],
        memory_stats: TransferStats | None = None,
        max_gpu_mem_bytes: int | None = None,
    ) -> StrategyResult:
        if not layer_stats:
            return StrategyResult(
                strategy_map={},
                block_data=BlockStrategyData(
                    label_to_size_map={},
                    allocation_ordered={},
                    block_sizes={},
                    label_to_block_id={},
                    transfer_to_compute_map={},
                ),
            )

        interpolator = as_interpolator(memory_stats) if memory_stats else None
        threshold_bytes = int(self.threshold_mb * 1024 * 1024)

        resident_bytes = 0
        candidates: list[_StreamedTrap] = []
        for index, layer in enumerate(layer_stats):
            resident_bytes += sum(tensor.size_bytes for tensor in layer.tensors if tensor.size_bytes <= threshold_bytes)
            packed = [tensor for tensor in layer.tensors if tensor.size_bytes > threshold_bytes]
            size_bytes = sum(tensor.size_bytes for tensor in packed)
            # Trap 0 has no earlier compute to prefetch against, so it stays
            # resident and the forward can start without waiting for any H2D.
            if index == 0 or not packed:
                resident_bytes += size_bytes
                continue
            candidates.append(
                _StreamedTrap(
                    index=index,
                    label=layer.label,
                    schedule_label=layer_stats[index - 1].label,
                    tensors=packed,
                    size_bytes=size_bytes,
                    transfer_ms=_transfer_ms(
                        packed, interpolator, layer.label, require_positive=self.max_stall_ms is not None
                    ),
                )
            )

        streamed, simulation = self._fit_stall_budget(layer_stats, candidates)
        streamed_indices = {item.index for item in streamed}
        resident_bytes += sum(item.size_bytes for item in candidates if item.index not in streamed_indices)

        strategy_map: dict[str, list[TensorStatistics]] = {}
        allocation_ordered: dict[int, list[str]] = {}
        label_to_block_id: dict[str, int] = {}
        block_sizes: dict[int, int] = {}
        transfer_to_compute_map: dict[str, str] = {}

        for block_id, item in enumerate(streamed):
            strategy_map[item.schedule_label] = item.tensors
            allocation_ordered[block_id] = [item.schedule_label]
            label_to_block_id[item.schedule_label] = block_id
            block_sizes[block_id] = item.size_bytes
            transfer_to_compute_map[item.schedule_label] = item.label

        packed_bytes = sum(block_sizes.values())
        gpu_weight_bytes = packed_bytes + resident_bytes
        if max_gpu_mem_bytes is not None and gpu_weight_bytes > max_gpu_mem_bytes:
            raise StrategyComputeError(
                "residency='full_model' (prefetch) needs "
                f"{gpu_weight_bytes / (1 << 30):.2f} GiB of GPU weights "
                "(resident traps + one unique block per prefetched trap), but only "
                f"{max_gpu_mem_bytes / (1 << 30):.2f} GiB are available under "
                "max_gpu_mem_fraction. Raise the budget or use streaming offload "
                "(residency='streaming')."
            )

        logger.info(
            "UniqueBlockPrefetchStrategy: %d prefetched slot(s) (%.2f GiB), "
            "%.2f GiB resident; fill transfer %.1f ms vs compute %.1f ms, "
            "predicted stall %.1f ms",
            len(streamed),
            packed_bytes / (1 << 30),
            resident_bytes / (1 << 30),
            simulation.total_transfer_ms,
            simulation.total_compute_ms,
            simulation.total_stall_ms,
        )
        if simulation.total_stall_ms > 0 and self.max_stall_ms is None:
            worst = sorted(simulation.stall_by_label.items(), key=lambda item: -item[1])[:3]
            logger.info(
                "UniqueBlockPrefetchStrategy: fill does not fully hide behind compute; "
                "worst traps %s. The stall is paid once per claim, not per decode step. "
                "Set max_stall_ms to keep those traps resident instead.",
                ", ".join(f"{label} {stall_ms:.1f} ms" for label, stall_ms in worst),
            )

        return StrategyResult(
            strategy_map=strategy_map,
            block_data=BlockStrategyData(
                label_to_size_map=dict(compute_label_to_size_map(layer_stats, strategy_map)),
                allocation_ordered=allocation_ordered,
                block_sizes=block_sizes,
                label_to_block_id=label_to_block_id,
                transfer_to_compute_map=transfer_to_compute_map,
            ),
        )

    def _fit_stall_budget(
        self,
        layer_stats: list[LayerStatistics],
        candidates: list[_StreamedTrap],
    ) -> tuple[list[_StreamedTrap], FillSimulation]:
        """Drop the worst-stalling traps until the fill fits ``max_stall_ms``.

        Dropping a trap removes its bytes from the transfer stream, which gives
        every later trap more slack, so this re-simulates after each removal.
        """
        streamed = list(candidates)
        simulation = _simulate_fill(layer_stats, streamed, self.scale)
        if self.max_stall_ms is None:
            return streamed, simulation

        by_label = {item.label: item for item in streamed}
        while streamed and simulation.total_stall_ms > self.max_stall_ms:
            stalling = [
                (stall_ms, by_label[label])
                for label, stall_ms in simulation.stall_by_label.items()
                if label in by_label
            ]
            if not stalling:
                break
            _, worst = max(stalling, key=lambda entry: entry[0])
            streamed = [item for item in streamed if item.index != worst.index]
            del by_label[worst.label]
            simulation = _simulate_fill(layer_stats, streamed, self.scale)

        return streamed, simulation
