# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-ANS ratio measurement of weights and packed blocks, with a fake CPU chunk sizer."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

from flextensor.compression.codec import CHUNK_BYTES
from flextensor.compression.ratio_estimator import (
    RatioEstimate,
    layer_of,
    measure_blocks,
    sample_ratios,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from flextensor.compression.binding import ByteRange

_HALF = CHUNK_BYTES // 2


def _tensor(size_bytes: int, percent: int, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Every byte holds ``percent``; the fake sizer compresses a byte ``b`` to ``b/100``."""
    return torch.full((size_bytes,), percent, dtype=torch.uint8).view(dtype)


class _Sizer:
    device = torch.device("cpu")
    stream = None

    def __init__(self, overhead: int = 0) -> None:
        self.overhead = overhead
        self.calls: list[list[torch.Tensor]] = []

    def sizes(self, buffer: torch.Tensor, ranges: Sequence[ByteRange]) -> list[int]:
        chunks = [buffer[span.offset : span.offset + span.size].clone() for span in ranges]
        self.calls.append(chunks)
        return [int(chunk.double().sum() / 100) + self.overhead for chunk in chunks]

    @property
    def chunks(self) -> list[torch.Tensor]:
        return [chunk for call in self.calls for chunk in call]

    @property
    def sizes_seen(self) -> list[int]:
        return [chunk.numel() for chunk in self.chunks]

    @property
    def first_bytes(self) -> list[int]:
        return [int(chunk[0]) for chunk in self.chunks]


def test_layer_of_reads_the_layer_index_of_a_name() -> None:
    assert layer_of("model.layers.12.mlp.experts.7.up_proj.weight") == 12
    assert layer_of("layers.3.attn.weight") == 3
    assert layer_of("model.embed_tokens.weight") is None
    assert layer_of(("layers.1.", 0)) is None


def test_block_ratio_is_byte_weighted() -> None:
    estimate = RatioEstimate({"a": 0.8, "b": 0.6}, {"a": 3 * CHUNK_BYTES, "b": CHUNK_BYTES}, {})

    assert estimate.block_ratio(["a", "b"]) == pytest.approx(0.75)
    assert estimate.block_ratio([]) == pytest.approx(1.0)


def test_measure_blocks_sizes_packed_and_tensor_chunks_from_one_copy() -> None:
    sizer = _Sizer()
    blocks = {
        "layer 0": {"a": _tensor(_HALF + 3, 40, torch.uint8), "b": _tensor(CHUNK_BYTES, 80, torch.uint8)},
        "layer 1": {"c": _tensor(2 * CHUNK_BYTES, 60)},
    }

    ratios = measure_blocks(blocks, sizer)

    assert ratios.tensor_ratios == pytest.approx({"a": 0.40, "b": 0.80, "c": 0.60}, rel=1e-5)
    assert ratios.block_ratios["layer 0"] == pytest.approx(
        (0.40 * (_HALF + 3) + 0.80 * CHUNK_BYTES) / (_HALF + 128 + CHUNK_BYTES), rel=1e-5
    )
    assert ratios.block_ratios["layer 1"] == pytest.approx(0.60)
    assert [chunk.numel() for chunk in sizer.calls[1]] == [_HALF + 3, CHUNK_BYTES]
    assert len(sizer.calls) == 4


def test_measure_blocks_handles_empty_blocks_and_tensors() -> None:
    ratios = measure_blocks({"empty": {}, "zero": {"z": torch.empty(0)}}, _Sizer())

    assert ratios.block_ratios == {"empty": 1.0, "zero": 1.0}
    assert ratios.tensor_ratios == {"z": 1.0}


def test_one_pass_samples_each_layer_in_proportion_to_bytes() -> None:
    tensors = {
        "layers.0.big": _tensor(6 * CHUNK_BYTES, 80),
        "layers.0.small": _tensor(2 * CHUNK_BYTES, 60),
        "layers.0.norm": _tensor(4096, 10, torch.float32),
        "layers.1.big": _tensor(4 * CHUNK_BYTES, 90),
    }
    sizer = _Sizer()

    estimate = sample_ratios(tensors, sizer, chunks_per_group=4)

    assert sizer.first_bytes == [80, 80, 80, 60, 90, 90, 90, 90]
    assert estimate.tensor_ratios["layers.0.big"] == pytest.approx(0.80)
    assert estimate.tensor_ratios["layers.0.small"] == pytest.approx(0.60)
    assert estimate.tensor_ratios["layers.0.norm"] == pytest.approx(1.0)
    assert estimate.tensor_ratios["layers.1.big"] == pytest.approx(0.90)


def test_one_pass_unsampled_tensors_take_their_layer_and_dtype_ratio() -> None:
    tensors = {f"layers.0.{index}": _tensor(CHUNK_BYTES, 70 + 10 * (index % 2)) for index in range(8)}
    tensors["layers.0.fp8"] = _tensor(CHUNK_BYTES, 50, torch.float8_e4m3fn)
    tensors["layers.1.fp8"] = _tensor(CHUNK_BYTES // 100, 99, torch.float8_e4m3fn)
    sizer = _Sizer()

    estimate = sample_ratios(tensors, sizer, chunks_per_group=2)

    assert sizer.first_bytes == [70, 70, 99]
    assert estimate.tensor_ratios["layers.0.1"] == pytest.approx(0.70)
    assert estimate.tensor_ratios["layers.0.fp8"] == pytest.approx(0.99, rel=1e-4)


def test_one_pass_rejects_non_positive_chunks() -> None:
    with pytest.raises(ValueError, match="chunks_per_group"):
        sample_ratios({}, _Sizer(), chunks_per_group=0)


def test_one_pass_reuses_one_staging_block() -> None:
    tensors = {f"layers.0.{index}": _tensor(CHUNK_BYTES, 60 + index) for index in range(5)}
    sizer = _Sizer()

    sample_ratios(tensors, sizer, chunks_per_group=5, staging_bytes=2 * CHUNK_BYTES)

    assert [len(call) for call in sizer.calls] == [2, 2, 1]
    assert sizer.first_bytes == [60, 61, 62, 63, 64]


def test_one_pass_caps_at_raw_and_handles_empty_input() -> None:
    estimate = sample_ratios({"t": _tensor(CHUNK_BYTES, 75)}, _Sizer(overhead=CHUNK_BYTES))

    assert estimate.tensor_ratios["t"] == pytest.approx(1.0)
    assert sample_ratios({}, _Sizer()).tensor_ratios == {}


def test_one_pass_uses_the_logical_bytes_of_non_contiguous_tensors() -> None:
    base = torch.zeros((2, CHUNK_BYTES), dtype=torch.uint8)
    base[0] = 60
    base[1] = 90
    sizer = _Sizer()

    estimate = sample_ratios({"t": base.t()}, sizer, chunks_per_group=1)

    assert [int(value) for value in sizer.chunks[0][:2]] == [60, 90]
    assert estimate.tensor_ratios["t"] == pytest.approx(0.75)


def test_one_pass_without_grouping_spreads_over_all_tensors() -> None:
    tensors = {"layers.0.a": _tensor(CHUNK_BYTES, 80), "layers.1.a": _tensor(CHUNK_BYTES, 60)}
    sizer = _Sizer()

    estimate = sample_ratios(tensors, sizer, chunks_per_group=1, group=None)

    assert sizer.first_bytes == [80]
    assert estimate.tensor_ratios["layers.1.a"] == pytest.approx(0.80)
    assert estimate.dtype_ratios[torch.bfloat16] == pytest.approx(0.80)
