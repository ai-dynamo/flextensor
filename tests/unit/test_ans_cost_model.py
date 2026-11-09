# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Planning-time CPU-ANS cost model: decode fit and effective transfer curve."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from flextensor.compression.cost_model import AnsCostModel, DecodeModel, fit_decode_model
from flextensor.memory_transfer_interpolator import MemoryTransferInterpolator

_MIB = 1 << 20
_SIZES_MIB = (1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64, 96, 128, 192, 256)
# GB300 graph-mode decode of real FP8 weights, ms.
_GB300_MS = (0.085, 0.084, 0.084, 0.085, 0.085, 0.085, 0.085, 0.094, 0.117, 0.121, 0.124, 0.131, 0.139, 0.150, 0.170)


def _measurements(values: tuple[float, ...]) -> dict[int, float]:
    return {size * _MIB: value for size, value in zip(_SIZES_MIB, values, strict=True)}


def _linear_curve(gib_per_s: float, latency_ms: float = 0.005) -> MemoryTransferInterpolator:
    """Host-to-device copies from 1 MiB to 1 GiB at a fixed bandwidth."""
    sizes = [_MIB << shift for shift in range(11)]
    return MemoryTransferInterpolator({size: latency_ms + size / (gib_per_s * (1 << 30)) * 1000 for size in sizes})


def test_decode_duration_is_flat_to_knee_then_steps_to_line() -> None:
    model = DecodeModel(floor_ms=0.085, knee_bytes=32 * _MIB, offset_ms=0.108, ms_per_byte=0.000237 / _MIB)

    assert model.duration(1) == pytest.approx(0.085)
    assert model.duration(32 * _MIB) == pytest.approx(0.085)
    assert model.duration(32 * _MIB + 1) == pytest.approx(0.108 + 0.000237 * 32)
    assert model.duration(256 * _MIB) == pytest.approx(0.108 + 0.000237 * 256)


def test_decode_duration_never_drops_below_floor() -> None:
    model = DecodeModel(floor_ms=0.082, knee_bytes=8 * _MIB, offset_ms=0.0, ms_per_byte=0.0016 / _MIB)

    assert model.duration(16 * _MIB) == pytest.approx(0.082)
    assert model.duration(128 * _MIB) == pytest.approx(0.0016 * 128)


def test_fit_recovers_gb300_knee_step_and_rate() -> None:
    model = fit_decode_model(_measurements(_GB300_MS))

    assert model.floor_ms == pytest.approx(0.085)
    assert model.knee_bytes == 32 * _MIB
    assert model.offset_ms == pytest.approx(0.108, abs=0.001)
    assert model.ms_per_byte * _MIB == pytest.approx(0.000236, rel=0.01)
    errors = [abs(model.duration(size) - value) for size, value in _measurements(_GB300_MS).items()]
    assert np.median(errors) < 0.002


def test_fit_recovers_exact_synthetic_model() -> None:
    truth = DecodeModel(floor_ms=0.141, knee_bytes=32 * _MIB, offset_ms=0.128, ms_per_byte=0.000582 / _MIB)
    model = fit_decode_model({size * _MIB: truth.duration(size * _MIB) for size in _SIZES_MIB})

    assert model.floor_ms == pytest.approx(truth.floor_ms)
    assert model.knee_bytes == truth.knee_bytes
    assert model.offset_ms == pytest.approx(truth.offset_ms)
    assert model.ms_per_byte == pytest.approx(truth.ms_per_byte)


def test_fit_ignores_one_slow_smallest_block() -> None:
    values = (0.095, *(0.073,) * 6, 0.084, 0.106, 0.128, 0.150, 0.238, 0.326, 0.502, 0.678)

    model = fit_decode_model(_measurements(values))

    assert model.knee_bytes == 32 * _MIB
    assert model.floor_ms == pytest.approx(0.073)


def test_fit_ignores_one_noisy_block_before_the_knee() -> None:
    # The GB300 GLM-5.2 calibration with 8 MiB 7% slower than the floor.
    decode_ms = [0.0988, 0.0964, 0.0954, 0.1032, 0.1007, 0.0946, 0.1269, 0.1363, 0.1218]

    model = fit_decode_model({_MIB << shift: value for shift, value in enumerate(decode_ms)})

    assert model.knee_bytes == 32 * _MIB
    assert model.duration(64 * _MIB) == pytest.approx(0.1363)


def test_fit_accepts_unmeasurable_decode_of_smallest_blocks() -> None:
    # RTX 5880 Ada: the profiled curve exceeds the graph-mode upload of 1-2 MiB payloads.
    values = (0.0, 0.0, 0.090, 0.301, 0.766, 1.779, 3.913, 8.883, 18.534)
    model = fit_decode_model({_MIB << shift: value for shift, value in enumerate(values)})

    assert model.floor_ms == pytest.approx(0.0, abs=0.0)
    assert model.knee_bytes == 4 * _MIB
    assert model.duration(_MIB) == pytest.approx(0.0, abs=0.0)
    assert model.duration(256 * _MIB) == pytest.approx(18.534, rel=0.05)


def test_fit_prices_a_flat_step_past_the_knee_at_its_slowest_size() -> None:
    # GB300 GLM-5.2 vLLM calibration: decode past the knee hides behind the payload upload.
    decode_ms = [0.0988, 0.0964, 0.0954, 0.1000, 0.1007, 0.0946, 0.1269, 0.1363, 0.1218]
    model = fit_decode_model({_MIB << shift: value for shift, value in enumerate(decode_ms)})
    assert model.knee_bytes == 32 * _MIB
    assert not model.ms_per_byte
    assert model.duration(64 * _MIB) == model.duration(1 << 30) == pytest.approx(0.1363)
    assert model.duration(_MIB) == pytest.approx(0.0976)


def test_fit_prices_decode_hidden_up_to_the_largest_block_at_the_floor() -> None:
    # GB300 GLM flash vLLM calibration, 1 MiB to 4 GiB: decode past 32 MiB hides fully behind the upload.
    decode_ms = [0.0879, 0.0900, 0.0803, 0.0700, 0.0472, 0.0035] + [0.0] * 7
    measurements = {_MIB << shift: value for shift, value in enumerate(decode_ms)}

    model = fit_decode_model(measurements, covers_largest_block=True)

    assert model.duration(_MIB) == model.duration(4 << 30) == pytest.approx(0.0879)
    assert not model.ms_per_byte
    with pytest.raises(ValueError, match="past the knee"):
        fit_decode_model(measurements)


@pytest.mark.parametrize(
    "measurements",
    [
        {_MIB: 0.08, 2 * _MIB: 0.08, 4 * _MIB: 0.08, 8 * _MIB: 0.09},
        {size * _MIB: 0.08 for size in _SIZES_MIB},
        {size * _MIB: 0.08 if size < 256 else 0.2 for size in _SIZES_MIB},
        {_MIB: 0.08, 2 * _MIB: 0.08, 4 * _MIB: 0.08, 8 * _MIB: 0.3, 16 * _MIB: 0.2},
        {_MIB: 0.08, 2 * _MIB: -0.01, 4 * _MIB: 0.08, 8 * _MIB: 0.3, 16 * _MIB: 0.4},
    ],
    ids=["too-few-sizes", "never-rises", "one-size-past-knee", "falling-line", "negative-duration"],
)
def test_fit_rejects_calibration_without_a_usable_line(measurements: dict[int, float]) -> None:
    with pytest.raises(ValueError, match="decode"):
        fit_decode_model(measurements)


@pytest.mark.parametrize(
    "parameters",
    [(-0.01, 0, 0.0, 1e-9), (0.08, -1, 0.0, 1e-9), (0.08, 0, 0.0, -1e-9), (float("nan"), 0, 0.0, 1e-9)],
)
def test_decode_model_rejects_invalid_parameters(parameters: tuple[float, int, float, float]) -> None:
    with pytest.raises(ValueError, match="DecodeModel"):
        DecodeModel(*parameters)


def test_ans_cost_is_compressed_upload_plus_decode() -> None:
    transfer = _linear_curve(200.0)
    decode = DecodeModel(floor_ms=0.085, knee_bytes=32 * _MIB, offset_ms=0.108, ms_per_byte=0.000237 / _MIB)
    model = AnsCostModel(transfer, decode, ratio=0.83)
    size = 128 * _MIB

    assert model.raw_ms(size) == transfer.bytes_to_duration(size)
    assert model.ans_ms(size) == pytest.approx(transfer.bytes_to_duration(0.83 * size) + decode.duration(size))
    assert model.ans_ms(size, ratio=0.75) < model.ans_ms(size)
    assert model.duration(size) == min(model.raw_ms(size), model.ans_ms(size))


def test_use_ans_only_past_the_crossover() -> None:
    decode = DecodeModel(floor_ms=0.085, knee_bytes=32 * _MIB, offset_ms=0.108, ms_per_byte=0.000237 / _MIB)
    model = AnsCostModel(_linear_curve(200.0), decode, ratio=0.83)

    assert not model.use_ans(8 * _MIB)
    assert model.use_ans(512 * _MIB)
    assert not model.use_ans(512 * _MIB, ratio=1.0)


@pytest.mark.parametrize("ratio", [0.0, -0.5, float("inf"), float("nan")])
def test_ans_cost_model_rejects_invalid_ratio(ratio: float) -> None:
    decode = DecodeModel(floor_ms=0.085, knee_bytes=0, offset_ms=0.0, ms_per_byte=1e-9)
    with pytest.raises(ValueError, match="ratio"):
        AnsCostModel(_linear_curve(200.0), decode, ratio=ratio)


def test_effective_transfers_match_duration_and_never_decrease() -> None:
    decode = DecodeModel(floor_ms=0.085, knee_bytes=32 * _MIB, offset_ms=0.108, ms_per_byte=0.000237 / _MIB)
    model = AnsCostModel(_linear_curve(200.0), decode, ratio=0.83)

    curve = model.effective_transfers()

    assert set(model.transfer.bytes_array.astype(int)) <= set(curve)
    assert {32 * _MIB, 32 * _MIB + 1} <= set(curve)
    assert min(curve) == _MIB
    assert max(curve) == 1 << 30
    assert all(value == pytest.approx(model.duration(size)) for size, value in curve.items())
    durations = list(curve.values())
    assert all(later >= earlier for earlier, later in itertools.pairwise(durations))


def test_effective_curve_fits_more_bytes_where_ans_wins() -> None:
    decode = DecodeModel(floor_ms=0.085, knee_bytes=32 * _MIB, offset_ms=0.108, ms_per_byte=0.000237 / _MIB)
    model = AnsCostModel(_linear_curve(200.0), decode, ratio=0.83)
    raw = model.transfer
    effective = MemoryTransferInterpolator(model.effective_transfers())

    assert effective.duration_to_bytes(raw.bytes_to_duration(8 * _MIB)) == pytest.approx(8 * _MIB, rel=0.01)
    window = raw.bytes_to_duration(512 * _MIB)
    assert effective.duration_to_bytes(window) > 1.05 * 512 * _MIB
    for size in (3 * _MIB, 48 * _MIB, 300 * _MIB, 700 * _MIB):
        assert effective.bytes_to_duration(size) == pytest.approx(model.duration(size), rel=0.02)
