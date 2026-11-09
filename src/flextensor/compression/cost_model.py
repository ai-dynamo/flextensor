# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Predicted CPU-ANS block retrieval cost for planning; loads no native codec."""

from __future__ import annotations

import math
from collections.abc import Mapping  # noqa: TC003 - beartype checks runtime annotations.
from dataclasses import dataclass

import numpy as np

from flextensor.memory_transfer_interpolator import MemoryTransferInterpolator  # noqa: TC001


def _positive_size(size_bytes: int | float) -> float:
    if not (size_bytes > 0 and math.isfinite(size_bytes)):
        raise ValueError(f"size_bytes must be positive and finite, got {size_bytes}")
    return float(size_bytes)


@dataclass(frozen=True)
class DecodeModel:
    """Decode time of one block: ``floor_ms`` up to ``knee_bytes``, then ``max(floor_ms, offset_ms + ms_per_byte*s)``.

    A block up to the knee costs one chunk's decode latency. ``offset_ms`` may exceed
    ``floor_ms``: decode can step up past the knee instead of rising smoothly from
    the floor. ``ms_per_byte`` is zero when decode past the knee is
    hidden behind the payload upload and only the step remains.
    """

    floor_ms: float
    knee_bytes: int
    offset_ms: float
    ms_per_byte: float

    def __post_init__(self) -> None:
        values = (self.floor_ms, self.knee_bytes, self.offset_ms, self.ms_per_byte)
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"DecodeModel parameters must be finite, got {values}")
        if self.floor_ms < 0 or self.knee_bytes < 0 or self.ms_per_byte < 0:
            raise ValueError(f"DecodeModel requires floor_ms >= 0, knee_bytes >= 0, ms_per_byte >= 0, got {values}")

    def duration(self, size_bytes: int | float) -> float:
        size = _positive_size(size_bytes)
        if size <= self.knee_bytes:
            return self.floor_ms
        return max(self.floor_ms, self.offset_ms + self.ms_per_byte * size)


def fit_decode_model(measurements: Mapping[int, float], *, covers_largest_block: bool = False) -> DecodeModel:
    """Fit measured ``{block bytes: decode ms}``.

    The knee ends the leading run within 5% of the floor: the first of two consecutive
    sizes above it, so one noisy block cannot end the run. The search starts after the
    three smallest sizes, which set the floor. The line is fitted
    to the four largest sizes past the knee. A zero duration means decode too small to
    measure. A line that does not rise but stays within 25% is a flat step, priced at
    its slowest size: decode past the knee can overlap the payload upload.
    Decode that never rises above the floor has no knee; with ``covers_largest_block``,
    the sizes reach the largest planned block, so the floor prices every block.
    """
    reference_points, floor_tolerance, line_points, flat_tolerance = 3, 1.05, 4, 1.25
    if len(measurements) < reference_points + 2:
        raise ValueError(f"decode calibration needs at least {reference_points + 2} sizes")
    items = sorted(measurements.items())
    sizes = np.array([size for size, _ in items], dtype=np.float64)
    values = np.array([value for _, value in items], dtype=np.float64)
    if np.any(sizes <= 0) or not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError("decode calibration needs positive sizes and finite non-negative durations")
    reference = float(np.median(values[:reference_points]))
    above = values > floor_tolerance * reference
    rising = np.flatnonzero(above[reference_points:-1] & above[reference_points + 1 :]) + reference_points
    if not len(rising) and covers_largest_block:
        return DecodeModel(reference, int(sizes[-1]), 0.0, 0.0)
    end = int(rising[0]) if len(rising) else len(values)
    if len(values) - end < 2:
        raise ValueError("decode calibration needs at least two sizes past the knee; measure larger blocks")
    bound = np.arange(end, len(values))[-line_points:]
    slope, offset = np.polyfit(sizes[bound], values[bound], 1)
    if slope <= 0:
        if values[bound].max() > flat_tolerance * values[bound].min():
            raise ValueError(f"decode time past the knee must grow with size or stay flat, got slope {slope} ms/byte")
        slope, offset = 0.0, values[bound].max()
    return DecodeModel(float(np.median(values[:end])), int(sizes[end - 1]), float(offset), float(slope))


@dataclass(frozen=True)
class AnsCostModel:
    """Retrieval cost of one block: the cheaper of a raw copy and an ANS upload plus decode.

    The compressed upload costs what the raw transfer curve predicts at the compressed
    size. ``ratio`` is the planning estimate (compressed/raw bytes); a block's own
    estimate can be passed to :meth:`use_ans`.
    """

    transfer: MemoryTransferInterpolator
    decode: DecodeModel
    ratio: float

    def __post_init__(self) -> None:
        if not (self.ratio > 0 and math.isfinite(self.ratio)):
            raise ValueError(f"ratio must be positive and finite, got {self.ratio}")

    def raw_ms(self, size_bytes: int | float) -> float:
        return self.transfer.bytes_to_duration(_positive_size(size_bytes))

    def ans_ms(self, size_bytes: int | float, ratio: float | None = None) -> float:
        size = _positive_size(size_bytes)
        ratio = self.ratio if ratio is None else ratio
        if not (ratio > 0 and math.isfinite(ratio)):
            raise ValueError(f"ratio must be positive and finite, got {ratio}")
        return self.transfer.bytes_to_duration(ratio * size) + self.decode.duration(size)

    def use_ans(self, size_bytes: int | float, ratio: float | None = None) -> bool:
        """Ties stay raw, matching the runtime's strict-improvement rule."""
        return self.ans_ms(size_bytes, ratio) < self.raw_ms(size_bytes)

    def duration(self, size_bytes: int | float) -> float:
        return min(self.raw_ms(size_bytes), self.ans_ms(size_bytes))

    def effective_transfers(self) -> dict[int, float]:
        """The effective curve as ``memory_stats``, so strategies plan with ANS unchanged.

        Covers the measured range at eight points per doubling plus each side of the
        decode knee; the strategies' log-log interpolation fills the rest.
        """
        points_per_doubling = 8
        low, high = float(self.transfer.min_bytes), float(self.transfer.max_bytes)
        count = max(2, math.ceil(math.log2(high / low) * points_per_doubling) + 1) if high > low else 1
        sizes = {round(size) for size in np.geomspace(low, high, count)}
        sizes.update(int(size) for size in self.transfer.bytes_array)
        knee = self.decode.knee_bytes
        if low <= knee < high:
            sizes.update((knee, knee + 1))
        return {size: self.duration(size) for size in sorted(sizes)}
