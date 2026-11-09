# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One replay-safe native-result reduction; imported only when binding ANS on CUDA."""

from typing import no_type_check

import triton  # type: ignore[import-untyped]
import triton.language as tl  # type: ignore[import-untyped]


@no_type_check
def _check_results(statuses, actual, expected, failed, count, block: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    status = tl.load(statuses + index, mask=index < count, other=0)
    length = tl.load(actual + index, mask=index < count, other=0)
    original = tl.load(expected + index, mask=index < count, other=0)
    invalid = tl.max(((status != 0) | (length != original)).to(tl.int32), 0)
    if invalid != 0:
        tl.atomic_or(failed, 1, sem="relaxed")
    # Inference cannot poll the scalar without synchronizing every retrieval.
    # A device assertion fails closed on eager execution and graph replay;
    # actual native corruption requires process/checkpoint recovery.
    tl.device_assert(invalid == 0, "CPU-ANS decode status/length failure")


check_results = triton.jit(_check_results, do_not_specialize=["count"])
