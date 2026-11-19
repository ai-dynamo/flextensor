# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Decode calibration measures blocks up to the largest planned block, as memory allows."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest
import torch

from flextensor.compression import planning
from flextensor.compression.nvcomp_ans import AnsLibrary
from flextensor.host_pinning import HostPinner, HostPinRegistry
from flextensor.memory_transfer_interpolator import MemoryTransferInterpolator

if TYPE_CHECKING:
    from flextensor.compression.cost_model import DecodeModel

_MIB = 1 << 20
_GIB = 1 << 30
# 187 GiB/s host-to-device copies, as GB300 calibration implies.
_TRANSFER = MemoryTransferInterpolator({(_MIB << shift): (_MIB << shift) / (187 * _GIB) * 1000 for shift in range(14)})


def _gb300_decode_ms(size: int) -> float:
    """A step past 32 MiB that hides behind the upload until 1 GiB, then 0.002 ms per MiB."""
    if size <= 32 * _MIB:
        return 0.1
    return 0.13 + max(0, size - _GIB) / _MIB * 0.002


@pytest.fixture
def gpu(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Synthetic retrievals: the compressed upload on ``_TRANSFER`` plus ``gpu.decode_ms``."""
    gpu = SimpleNamespace(sizes=[], decode_ms=_gb300_decode_ms)

    def retrieval(source: torch.Tensor, *_args: object, **_kwargs: object) -> tuple[float, int]:
        gpu.sizes.append(source.numel())
        payload = int(source.numel() * 0.9)
        return _TRANSFER.bytes_to_duration(payload) + gpu.decode_ms(source.numel()), payload

    monkeypatch.setattr(
        planning, "weight_sample", lambda _weights, size: torch.empty(size, dtype=torch.uint8, device="meta")
    )
    monkeypatch.setattr(planning, "_retrieval", retrieval)
    monkeypatch.setattr(planning, "_fits", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(planning, "_encode_staging_bytes", lambda *_args: 128 * _MIB)
    monkeypatch.setattr(planning, "_trim_pinned_cache", Mock())
    return gpu


def _calibrate(max_bytes: int) -> DecodeModel:
    stream = Mock(spec=torch.cuda.Stream)
    stream.device = torch.device("cuda:0")
    return planning.calibrate_decode(
        [], _TRANSFER, Mock(spec=AnsLibrary), stream, 512 * _MIB, max_bytes, host_pinner=HostPinner(HostPinRegistry())
    )


def test_flat_tail_is_extended_to_the_largest_planned_block(gpu: SimpleNamespace) -> None:
    model = _calibrate(8 * _GIB)

    assert sorted(set(gpu.sizes))[-5:] == [512 * _MIB, _GIB, 2 * _GIB, 4 * _GIB, 8 * _GIB]
    for size in (2 * _GIB, 8 * _GIB):
        assert model.duration(size) == pytest.approx(_gb300_decode_ms(size), rel=0.01)
    planning._trim_pinned_cache.assert_called_once()


def test_extension_stops_at_the_largest_planned_block(gpu: SimpleNamespace) -> None:
    model = _calibrate(_GIB)

    assert max(gpu.sizes) == _GIB
    # Still flat at the cap: the step prices every larger block.
    assert model.duration(_GIB) == model.duration(8 * _GIB) == pytest.approx(0.13, rel=0.01)


def test_extension_stops_without_memory_for_the_next_size(
    gpu: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(planning, "_fits", lambda size, *_args, **_kwargs: size <= 512 * _MIB)

    model = _calibrate(8 * _GIB)

    assert max(gpu.sizes) == 512 * _MIB
    assert model.duration(8 * _GIB) == pytest.approx(0.13, rel=0.01)


@pytest.mark.parametrize("fits", [True, False], ids=["reaches-largest-block", "out-of-memory"])
def test_decode_hidden_behind_the_upload_prices_the_floor_only_up_to_the_largest_block(
    gpu: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, fits: bool
) -> None:
    gpu.decode_ms = lambda size: 0.1 if size <= 32 * _MIB else 0.0
    monkeypatch.setattr(planning, "_fits", lambda size, *_args, **_kwargs: fits or size <= 512 * _MIB)

    if fits:
        assert _calibrate(4 * _GIB).duration(4 * _GIB) == pytest.approx(0.1)
    else:
        with pytest.raises(ValueError, match="past the knee"):
            _calibrate(4 * _GIB)


def test_rising_tail_is_still_measured_up_to_the_largest_planned_block(gpu: SimpleNamespace) -> None:
    gpu.decode_ms = lambda size: 0.1 if size <= 32 * _MIB else 0.1 + size / _MIB * 0.002

    model = _calibrate(8 * _GIB)

    assert max(gpu.sizes) == 8 * _GIB
    assert model.ms_per_byte * _MIB == pytest.approx(0.002, rel=0.01)


def test_sizes_past_the_calibration_list_are_measured_once(gpu: SimpleNamespace) -> None:
    _calibrate(8 * _GIB)

    assert gpu.sizes.count(256 * _MIB) == 2
    assert all(gpu.sizes.count(size) == 1 for size in (512 * _MIB, _GIB, 2 * _GIB, 4 * _GIB, 8 * _GIB))


def test_largest_planned_block_is_measured_at_its_own_size(gpu: SimpleNamespace) -> None:
    _calibrate(6 * _GIB)

    assert sorted(set(gpu.sizes))[-2:] == [4 * _GIB, 6 * _GIB]


def test_calibration_list_reaching_the_largest_block_is_not_extended(gpu: SimpleNamespace) -> None:
    _calibrate(64 * _MIB)

    assert max(gpu.sizes) == 256 * _MIB
    planning._trim_pinned_cache.assert_not_called()


@pytest.mark.parametrize("use_shm", [False, True])
def test_each_retrieval_uses_the_supplied_pinner(
    gpu: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, use_shm: bool
) -> None:
    pinner = HostPinner(HostPinRegistry())
    retrieval = Mock(wraps=planning._retrieval)
    monkeypatch.setattr(planning, "_retrieval", retrieval)
    stream = Mock(spec=torch.cuda.Stream)
    stream.device = torch.device("cuda:0")
    planning.calibrate_decode(
        [], _TRANSFER, Mock(spec=AnsLibrary), stream, 512 * _MIB, _GIB, host_pinner=pinner, use_shm=use_shm
    )
    assert len(gpu.sizes) == retrieval.call_count == 20
    assert all(call.kwargs == {"host_pinner": pinner, "use_shm": use_shm} for call in retrieval.call_args_list)


def test_initial_calibration_admission_precedes_weight_sample(
    gpu: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(planning, "_fits", lambda *_args, **_kwargs: False)
    sample = Mock(side_effect=AssertionError("Sample allocated before admission"))
    monkeypatch.setattr(planning, "weight_sample", sample)
    with pytest.raises(planning.AnsMemoryError, match="sample, two payloads and codec scratch"):
        _calibrate(_GIB)
    assert not gpu.sizes
    sample.assert_not_called()


def test_weight_sample_stays_on_cpu_under_another_default_device() -> None:
    weights = [torch.arange(8, dtype=torch.uint8), torch.arange(8, 16, dtype=torch.uint8)]
    with torch.device("meta"):
        sample = planning.weight_sample(weights, 12)
    assert sample.device.type == "cpu"
    assert torch.equal(sample, torch.arange(12, dtype=torch.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="pinning needs a CUDA host")
def test_shm_calibration_copy_stays_on_cpu_under_another_default_device(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(planning, "admit_host", Mock())
    payload = torch.arange(17, dtype=torch.uint8)
    with torch.device("meta"):
        copy = planning._pinned_copy(payload)
    assert copy.device.type == "cpu" and copy.is_pinned() and torch.equal(copy, payload)
