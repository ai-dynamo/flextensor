# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Memory transfer interpolation utilities for predicting transfer times and sizes."""

from collections.abc import Mapping
from typing import cast

import numpy as np


class MemoryTransferInterpolator:
    """
    Bidirectional interpolator for memory transfer size <-> duration mapping.

    This class provides methods to:
    - Predict transfer duration given a size in bytes
    - Predict transfer size given a duration in milliseconds

    Interpolates linearly in log-log space over durations lifted to never decrease with size. Above the largest measured
    size it extrapolates proportionally (bandwidth-bound); below the smallest it extends a log-log slope clamped to
    [0, 1].
    """

    def __init__(self, memory_transfers: dict[int, float]):
        """
        Initialize the interpolator with measured memory transfer data.

        Args:
            memory_transfers: Dictionary mapping bytes (int) to duration_ms (float)
        """
        if not memory_transfers:
            message = "memory_transfers dictionary cannot be empty"
            raise ValueError(message)

        # Sort by bytes for proper interpolation
        sorted_items = sorted(memory_transfers.items())
        self.bytes_array = np.array([item[0] for item in sorted_items], dtype=np.float64)
        self.duration_array = np.array([item[1] for item in sorted_items], dtype=np.float64)

        # Validate all values are positive
        if np.any(self.bytes_array <= 0):
            message = "All byte values must be positive"
            raise ValueError(message)
        if np.any(self.duration_array <= 0):
            message = "All duration values must be positive"
            raise ValueError(message)

        # Precompute log values for interpolation
        # Using linear interpolation in log-log space for better accuracy
        # (memory transfers typically have near-linear relationship in log space)
        # A transfer never gets faster as it grows: lift timing-noise dips so durations never decrease with size.
        monotonic_duration = np.maximum.accumulate(self.duration_array)
        self.log_bytes = np.log(self.bytes_array)
        self.log_duration = np.log(monotonic_duration)

        # Store bounds for validation
        self.min_bytes = self.bytes_array[0]
        self.max_bytes = self.bytes_array[-1]
        self.min_duration = monotonic_duration[0]
        self.max_duration = monotonic_duration[-1]

        self._low_slope = _low_end_slope(self.bytes_array, self.log_duration)

    def bytes_to_duration(self, size_bytes: int | float, label: str | None = None) -> float:
        """
        Predict transfer duration for a given size.

        Interpolates in log-log space within the measured sizes and extrapolates with the bounded slopes described on
        the class.

        Args:
            size_bytes: Transfer size in bytes (int or float)
            label: Layer owning the transferred tensors; this curve is the same for every layer.

        Returns:
            Predicted duration in milliseconds
        """
        _ = label
        if size_bytes <= 0:
            message = f"size_bytes must be positive, got {size_bytes}"
            raise ValueError(message)

        log_size = np.log(float(size_bytes))

        # Outside the measured sizes, extend a bounded slope instead of np.interp's flat clamp
        if log_size < self.log_bytes[0]:
            log_duration = self.log_duration[0] + self._low_slope * (log_size - self.log_bytes[0])
        elif log_size > self.log_bytes[-1]:
            # Above every measured size the transfer is bandwidth-bound: duration grows proportionally
            log_duration = self.log_duration[-1] + (log_size - self.log_bytes[-1])
        else:
            # Interpolate within range
            log_duration = np.interp(log_size, self.log_bytes, self.log_duration)

        return float(np.exp(log_duration))

    def duration_to_bytes(self, duration_ms: float, label: str | None = None) -> float:
        """
        Predict transfer size for a given duration.

        Inverts ``bytes_to_duration``, including its bounded extrapolation.

        Args:
            duration_ms: Transfer duration in milliseconds
            label: Layer owning the transferred tensors; this curve is the same for every layer.

        Returns:
            Largest size in bytes whose predicted duration fits ``duration_ms``, or 0.0 when none does (latency-bound
            low end)
        """
        _ = label
        if duration_ms <= 0:
            message = f"duration_ms must be positive, got {duration_ms}"
            raise ValueError(message)

        log_dur = np.log(float(duration_ms))

        if log_dur < self.log_duration[0]:
            if self._low_slope == 0.0:
                # Latency-bound: no size transfers faster than the smallest measured one
                return 0.0
            log_bytes = self.log_bytes[0] + (log_dur - self.log_duration[0]) / self._low_slope
        elif log_dur > self.log_duration[-1]:
            # Inverse of the proportional growth in bytes_to_duration
            log_bytes = self.log_bytes[-1] + (log_dur - self.log_duration[-1])
        else:
            # Interpolate within range from the last point that fits; on a plateau of equal durations that is the
            # largest size, and the next point is strictly slower
            upper = int(np.searchsorted(self.log_duration, log_dur, side="right"))
            lower = upper - 1
            if upper == len(self.log_duration):
                log_bytes = self.log_bytes[lower]
            else:
                fraction = (log_dur - self.log_duration[lower]) / (self.log_duration[upper] - self.log_duration[lower])
                log_bytes = self.log_bytes[lower] + fraction * (self.log_bytes[upper] - self.log_bytes[lower])

        return float(np.exp(log_bytes))

    def get_bandwidth_mbps(self) -> float:
        """
        Calculate average bandwidth in MB/s based on the measured data.

        Returns:
            Average bandwidth in megabytes per second
        """
        # Use largest transfer for most accurate bandwidth estimate
        bytes_val = self.max_bytes
        duration_sec = self.max_duration / 1000.0  # Convert ms to seconds
        mb = bytes_val / (1024 * 1024)  # Convert bytes to MB
        return cast("float", mb / duration_sec)

    def __repr__(self) -> str:
        return (
            f"MemoryTransferInterpolator("
            f"bytes_range=[{self.min_bytes:.0f}, {self.max_bytes:.0f}], "
            f"duration_range=[{self.min_duration:.2f}, {self.max_duration:.2f}] ms, "
            f"bandwidth≈{self.get_bandwidth_mbps():.2f} MB/s)"
        )


class LabeledTransferInterpolator(MemoryTransferInterpolator):
    """Transfer curves that differ per layer, e.g. CPU-ANS at each layer's compression ratio.

    ``label`` names the layer owning the transferred tensors. Labels without their own
    curve, and calls without a label, use ``default``.
    """

    def __init__(self, default: dict[int, float], by_label: Mapping[str, dict[int, float]]):
        super().__init__(default)
        self.by_label = {label: MemoryTransferInterpolator(curve) for label, curve in by_label.items()}

    def bytes_to_duration(self, size_bytes: int | float, label: str | None = None) -> float:
        curve = self.by_label.get(label) if label is not None else None
        return curve.bytes_to_duration(size_bytes) if curve is not None else super().bytes_to_duration(size_bytes)

    def duration_to_bytes(self, duration_ms: float, label: str | None = None) -> float:
        curve = self.by_label.get(label) if label is not None else None
        return curve.duration_to_bytes(duration_ms) if curve is not None else super().duration_to_bytes(duration_ms)


TransferStats = dict[int, float] | MemoryTransferInterpolator
"""A measured ``{bytes: ms}`` transfer curve, or an interpolator such as :class:`LabeledTransferInterpolator`."""


def as_interpolator(memory_stats: TransferStats) -> MemoryTransferInterpolator:
    """``memory_stats`` as an interpolator; strategies accept either a measured curve or a prebuilt one."""
    if isinstance(memory_stats, MemoryTransferInterpolator):
        return memory_stats
    return MemoryTransferInterpolator(memory_stats)


def _low_end_slope(bytes_array: np.ndarray, log_duration: np.ndarray) -> float:
    """Log-log slope of duration over bytes below the smallest measured size, clamped to at most 1.

    Measures from the smallest size to the first size at least twice as large: two sizes a few bytes apart turn timing
    noise into any slope, which extrapolation amplifies by orders of magnitude. Durations never decrease with size,
    so the slope is at least 0 (latency-bound); a transfer never takes more than proportionally longer (slope 1).
    """
    if len(bytes_array) < 2:
        return 0.0
    upper = min(int(np.searchsorted(bytes_array, 2 * bytes_array[0])), len(bytes_array) - 1)
    slope = (log_duration[upper] - log_duration[0]) / np.log(bytes_array[upper] / bytes_array[0])
    return float(min(slope, 1.0))


def create_interpolator_from_benchmarks(memory_transfers: dict[int, float]) -> MemoryTransferInterpolator:
    """
    Convenience function to create an interpolator from benchmark results.

    Args:
        memory_transfers: Dictionary mapping bytes to duration_ms

    Returns:
        Configured MemoryTransferInterpolator instance

    Example:
        >>> transfers = {1073741824: 89.67, 536870912: 44.85}
        >>> interp = create_interpolator_from_benchmarks(transfers)
        >>> duration = interp.bytes_to_duration(1000000000)
        >>> size = interp.duration_to_bytes(50.0)
    """
    return MemoryTransferInterpolator(memory_transfers)
