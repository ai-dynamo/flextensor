# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ratios measured from staged chunks agree with encoding whole tensors and blocks."""

from __future__ import annotations

import pytest
import torch

from flextensor.compression.codec import CHUNK_BYTES, DEFAULT_ANS_BUFFER_BYTES, encode_block
from flextensor.compression.nvcomp_ans import AnsLibrary
from flextensor.compression.ratio_estimator import NvcompChunkSizer, measure_blocks, sample_ratios

pytestmark = pytest.mark.gpu_sm_min_80


def _admit(_size: int) -> None:
    pass


def _pin(payload: torch.Tensor) -> torch.Tensor:
    return payload.pin_memory()


def _fp8_weights(size_bytes: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return (torch.randn(size_bytes, generator=generator) * 0.05).to(torch.float8_e4m3fn)


@pytest.fixture(scope="module")
def library() -> AnsLibrary:
    return AnsLibrary()


def _exact(raw: torch.Tensor, library: AnsLibrary, stream: torch.cuda.Stream) -> float:
    block = encode_block(raw, library, stream, DEFAULT_ANS_BUFFER_BYTES, _admit, _admit, pin_payload=_pin)
    assert block is not None
    return block.metadata.payload_bytes / raw.numel()


def test_measure_blocks_matches_encoding_blocks_and_tensors(library: AnsLibrary) -> None:
    stream = torch.cuda.Stream(device="cuda:0")
    sizer = NvcompChunkSizer(library, stream, batch_chunks=4)
    tensors = {
        "a": _fp8_weights(3 * CHUNK_BYTES + 4096, 2),
        "norm": torch.ones(1000, dtype=torch.float32),
        "b": _fp8_weights(5 * CHUNK_BYTES, 3),
    }
    norm_padding = torch.zeros(96, dtype=torch.uint8)
    flat = [tensor.reshape(-1).view(torch.uint8) for tensor in tensors.values()]
    packed = torch.cat([flat[0], flat[1], norm_padding, flat[2]])

    ratios = measure_blocks({"layer": tensors}, sizer)

    assert ratios.block_ratios["layer"] == pytest.approx(_exact(packed, library, stream), rel=1e-4)
    for key in ("a", "b"):
        assert ratios.tensor_ratios[key] == pytest.approx(
            _exact(tensors[key].view(torch.uint8), library, stream), rel=1e-4
        )
    assert ratios.tensor_ratios["a"] < 1.0


def test_one_pass_matches_exact_tensor_ratios(library: AnsLibrary) -> None:
    stream = torch.cuda.Stream(device="cuda:0")
    sizer = NvcompChunkSizer(library, stream)
    tensors = {
        "layers.0.a": _fp8_weights(8 * CHUNK_BYTES, 0),
        "layers.0.norm": torch.ones(4096, dtype=torch.float32),
        "layers.1.b": _fp8_weights(4 * CHUNK_BYTES, 1),
    }
    exact = measure_blocks({"all": tensors}, sizer).tensor_ratios

    every_chunk = sample_ratios(tensors, sizer)
    sampled = sample_ratios(tensors, sizer, chunks_per_group=2, staging_bytes=CHUNK_BYTES)

    for key in ("layers.0.a", "layers.1.b"):
        assert every_chunk.tensor_ratios[key] == pytest.approx(exact[key], rel=1e-6)
        assert sampled.tensor_ratios[key] == pytest.approx(exact[key], rel=0.01)
