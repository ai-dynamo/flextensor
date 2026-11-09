# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fixed block plans without private residency for strategy-visible weights."""

from __future__ import annotations

from flextensor.collectors import LayerStatistics, TensorStatistics  # noqa: TC001
from flextensor.memory_transfer_interpolator import TransferStats  # noqa: TC001
from flextensor.strategy.protocol import BlockStrategyData, StrategyComputeError, StrategyResult


class AllLayersStrategy:
    """Offload every eligible tensor, including the first trap and small weights.

    Streaming uses round-robin slots and waits for each layer's copy before
    compute. Full-model mode uses unique slots with bulk or pipelined filling.
    """

    def __init__(self, *, n_blocks: int, unique_resident: bool, pipelined_fill: bool = False) -> None:
        if n_blocks < 1:
            raise ValueError("n_blocks must be positive")
        self.n_blocks = n_blocks
        self.unique_resident = unique_resident
        self.pipelined_fill = pipelined_fill

    def compute(
        self,
        layer_stats: list[LayerStatistics],
        memory_stats: TransferStats | None = None,
        max_gpu_mem_bytes: int | None = None,
    ) -> StrategyResult:
        strategy_map: dict[str, list[TensorStatistics]] = {}
        allocation_ordered: dict[int, list[str]] = {}
        label_to_block_id: dict[str, int] = {}
        block_sizes: dict[int, int] = {}
        sizes: dict[str, int] = {}
        for layer in layer_stats:
            tensors = [tensor for tensor in layer.tensors if tensor.size_bytes > 0]
            if not tensors:
                continue
            index = len(strategy_map)
            block_id = index if self.unique_resident else index % self.n_blocks
            strategy_map[layer.label] = tensors
            sizes[layer.label] = sum(tensor.size_bytes for tensor in tensors)
            allocation_ordered.setdefault(block_id, []).append(layer.label)
            label_to_block_id[layer.label] = block_id
            block_sizes[block_id] = max(block_sizes.get(block_id, 0), sizes[layer.label])
        if max_gpu_mem_bytes is not None and sum(block_sizes.values()) > max_gpu_mem_bytes:
            raise StrategyComputeError("All-layer offload exceeds the GPU weight budget; increase the budget")
        return StrategyResult(
            strategy_map=strategy_map,
            block_data=BlockStrategyData(
                label_to_size_map=sizes,
                allocation_ordered=allocation_ordered,
                block_sizes=block_sizes,
                label_to_block_id=label_to_block_id,
                transfer_to_compute_map={label: label for label in strategy_map},
            ),
        )
