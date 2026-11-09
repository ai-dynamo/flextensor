# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unique GPU slots with a bulk fill, reused until ownership changes."""

from __future__ import annotations

from flextensor.collectors import LayerStatistics, TensorStatistics  # noqa: TC001
from flextensor.memory_transfer_interpolator import TransferStats  # noqa: TC001
from flextensor.strategy.protocol import BlockStrategyData, StrategyComputeError, StrategyResult
from flextensor.strategy.utils import compute_label_to_size_map


class UniqueBlockResidentStrategy:
    """Give each selected trap after the first a unique GPU slot.

    The first trap and tensors below the threshold remain privately resident.
    The memory budget includes resident weights and packed slots; exceeding
    it raises StrategyComputeError."""

    # Slots are bulk-copied and joined before the first trap computes. See
    # UniqueBlockPrefetchStrategy for the trap-ahead variant.
    pipelined_fill = False

    def __init__(self, threshold_mb: float = 0.1) -> None:
        if threshold_mb < 0:
            raise ValueError(f"threshold_mb must be >= 0, got {threshold_mb}")
        self.threshold_mb = threshold_mb

    def compute(
        self,
        layer_stats: list[LayerStatistics],
        memory_stats: TransferStats | None = None,
        max_gpu_mem_bytes: int | None = None,
    ) -> StrategyResult:
        _ = memory_stats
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

        threshold_bytes = int(self.threshold_mb * 1024 * 1024)
        strategy_map: dict[str, list[TensorStatistics]] = {}
        allocation_ordered: dict[int, list[str]] = {}
        label_to_block_id: dict[str, int] = {}
        block_sizes: dict[int, int] = {}

        next_block = 0
        resident_bytes = 0
        for index, layer in enumerate(layer_stats):
            resident_bytes += sum(tensor.size_bytes for tensor in layer.tensors if tensor.size_bytes <= threshold_bytes)
            packed = [tensor for tensor in layer.tensors if tensor.size_bytes > threshold_bytes]
            if index == 0:
                resident_bytes += sum(tensor.size_bytes for tensor in packed)
                continue
            if not packed:
                continue
            strategy_map[layer.label] = packed
            allocation_ordered[next_block] = [layer.label]
            label_to_block_id[layer.label] = next_block
            block_sizes[next_block] = sum(tensor.size_bytes for tensor in packed)
            next_block += 1

        packed_bytes = sum(block_sizes.values())
        gpu_weight_bytes = packed_bytes + resident_bytes
        if max_gpu_mem_bytes is not None and gpu_weight_bytes > max_gpu_mem_bytes:
            raise StrategyComputeError(
                "residency='full_model' needs "
                f"{gpu_weight_bytes / (1 << 30):.2f} GiB of GPU weights "
                f"(resident weights + one unique block per later trap), but only "
                f"{max_gpu_mem_bytes / (1 << 30):.2f} GiB are available under "
                "max_gpu_mem_fraction. Raise the budget or use streaming offload "
                "(residency='streaming')."
            )

        # Identity-mapped bulk transfers must finish before the first compute.
        transfer_to_compute_map = {label: label for label in strategy_map}
        block_data = BlockStrategyData(
            label_to_size_map=dict(compute_label_to_size_map(layer_stats, strategy_map)),
            allocation_ordered=allocation_ordered,
            block_sizes=block_sizes,
            label_to_block_id=label_to_block_id,
            transfer_to_compute_map=transfer_to_compute_map,
        )
        return StrategyResult(strategy_map=strategy_map, block_data=block_data)
