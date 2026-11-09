# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Strategy protocols and result types for FlexTensor offloading strategies.

This module provides the base Protocol and data types used by all offloading strategies.
"""

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from flextensor.collectors import LayerStatistics, TensorStatistics
from flextensor.memory_transfer_interpolator import TransferStats

# =============================================================================
# Exceptions
# =============================================================================


class StrategyComputeError(Exception):
    """Raised when a strategy cannot produce a valid result for the given inputs.

    This covers recoverable, expected failures such as insufficient layers for
    pipelining or missing memory-transfer data.  :class:`AdaptiveStrategy`
    catches this exception to skip a failing candidate and try the next one.

    Programming errors (``TypeError``, ``AttributeError``, etc.) should **not**
    be wrapped in this exception — they must propagate so that bugs surface
    during development.
    """


# =============================================================================
# Strategy Result Types
# =============================================================================


@dataclass
class BlockStrategyData:
    """Block allocation data computed by strategies.

    This contains all data needed for block-based loaders to execute
    pipelined CPU→GPU transfers.
    """

    label_to_size_map: dict[str, int]
    """Maps trap label to total size of weights to offload."""

    allocation_ordered: dict[int, list[str]]
    """Maps block_id to ordered list of trap labels assigned to it."""

    block_sizes: dict[int, int] | list[int]
    """Size of each block in bytes (max trap size per block)."""

    label_to_block_id: dict[str, int]
    """Maps trap label to assigned block index."""

    transfer_to_compute_map: dict[str, str]
    """Maps transfer trap label to compute trap label for pipelining."""


@dataclass
class StrategyResult:
    """Result from strategy.compute().

    All strategies return this structure for consistency.
    TensorManager uses the appropriate fields based on loader_type.
    """

    strategy_map: dict[str, list[TensorStatistics]]
    """Maps trap label to list of weights to offload."""

    block_data: BlockStrategyData | None = None
    """Block allocation data. None if n_blocks=0 or not computed."""


# =============================================================================
# Strategy Protocol
# =============================================================================


@runtime_checkable
class Strategy(Protocol):
    """Protocol for offload strategies.

    All offload strategies must implement this protocol to be usable
    with the OffloadConfig and TensorManager.
    """

    def compute(
        self,
        layer_stats: list[LayerStatistics],
        memory_stats: dict[int, float] | None = None,
        max_gpu_mem_bytes: int | None = None,
    ) -> StrategyResult:
        """Compute offload strategy.

        .. deprecated:: v0.6.0
            ``memory_stats`` as a dict is deprecated and will be removed in v0.7.0; strategies will
            receive a ``MemoryTransferInterpolator`` instead. Built-in strategies already accept both;
            custom strategies can do the same with
            ``flextensor.memory_transfer_interpolator.as_interpolator(memory_stats)``.

        Args:
            layer_stats: Per-trap statistics containing tensor info and durations.
            memory_stats: Optional dict mapping tensor size (bytes) to transfer time (ms).
            max_gpu_mem_bytes: Hard GPU memory limit in bytes. When set (memory mode),
                the strategy must respect this constraint. When ``None`` (latency mode),
                only ``scale`` governs offloading.

        Returns:
            StrategyResult containing strategy_map and optional block_data.
        """
        ...


@runtime_checkable
class CurveStrategy(Protocol):
    """A built-in strategy, whose ``memory_stats`` may also be an interpolator such as per-layer CPU-ANS curves."""

    def compute(
        self,
        layer_stats: list[LayerStatistics],
        memory_stats: TransferStats | None = None,
        max_gpu_mem_bytes: int | None = None,
    ) -> StrategyResult: ...
