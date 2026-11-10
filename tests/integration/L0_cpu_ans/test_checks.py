# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Failure checking without ever giving malformed bytes to native ANS decode."""

from __future__ import annotations

import subprocess  # noqa: S404 - CUDA assertions must run in an isolated process.
import sys

import pytest

pytestmark = pytest.mark.gpu_sm_min_80


@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("failure", ["status", "length"])
def test_result_failure_stops_execution(graph: bool, failure: str) -> None:
    code = f"""
import os
import torch
from flextensor.compression.codec import CHUNK_BYTES, Decoder, encode_block
from flextensor.compression.nvcomp_ans import AnsLibrary
library = AnsLibrary()
stream = torch.cuda.Stream()
source = torch.zeros(CHUNK_BYTES, dtype=torch.uint8, device='cpu', pin_memory=True)
admit = lambda _size: None
candidate = encode_block(source, library, stream, 2 << 20, admit, admit, pin_payload=lambda p: p.pin_memory())
assert candidate is not None
output = torch.empty(CHUNK_BYTES, dtype=torch.uint8, device=stream.device)
decoder = Decoder(library, stream, {{'b': (candidate, output)}}, 2 << 20, admit)
binding = decoder.groups['b'][0][2]
# Start with valid results so checking before decode would miss the injected failure.
with torch.cuda.stream(stream):
    binding.statuses.zero_()
    binding.rows[3].copy_(binding.rows[2])
stream.synchronize()

def complete_decode(*_arguments: object) -> int:
    # Replace only native completion; never pass corrupt input to the native decoder.
    binding.statuses.fill_({1 if failure == "status" else 0})
    binding.rows[3].fill_(CHUNK_BYTES - {1 if failure == "length" else 0})
    return 0

library._decode = complete_decode
try:
    if {graph!r}:
        capture = torch.cuda.CUDAGraph()
        with torch.cuda.graph(capture, stream=stream):
            decoder.enqueue('b')
        capture.replay()
    else:
        with torch.cuda.stream(stream):
            decoder.enqueue('b')
    torch.cuda.synchronize()
except RuntimeError as error:
    if 'device-side assert triggered' not in str(error).lower():
        raise
    # The expected assertion leaves CUDA unusable; bypass tensor destruction during shutdown.
    os._exit(0)
else:
    raise AssertionError('Invalid decode results were silently accepted')
"""
    result = subprocess.run(  # noqa: S603 - fixed child program, no shell.
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "CPU-ANS decode status/length failure" in result.stderr
