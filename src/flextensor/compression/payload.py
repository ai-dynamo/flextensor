# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Finalize private ANS payloads with the same allocation policy as raw blocks."""

from __future__ import annotations

import mmap
from collections.abc import Callable  # noqa: TC003 - beartype checks runtime annotations.

import torch  # noqa: TC002 - beartype checks runtime annotations.

from flextensor.compression.codec import aligned
from flextensor.host_pinning import HostPinner  # noqa: TC001 - beartype checks runtime annotations.


def host_allocation_bytes(size: int) -> int:
    """Conservative host-admission estimate, not an exact registered footprint.

    Page-aligned mappings need only page rounding. The extra page covers potentially
    unaligned PyTorch allocations, including fallback buffers and calibration samples.
    """
    return aligned(size, mmap.PAGESIZE) + mmap.PAGESIZE if size else 0


def finalize_payload(
    payload: torch.Tensor,
    host_pinner: HostPinner,
    admit_host: Callable[[int], None],
    own: Callable[[torch.Tensor], None],
) -> torch.Tensor:
    """Copy all encoded bytes, including padding, into exact-length raw-policy backing.

    The caller owns the result before copying, including a partial allocation when registration fails.
    It must quiesce its transfer stream before releasing that ownership through ``release_registered``.
    Huge-page eligibility, alignment and registration belong to ``HostPinner.allocate``, not the codec.
    """
    if host_pinner.registry is None:
        raise ValueError("CPU-ANS requires pinned_memory_mode='host_register' with a host pin registry")
    admit_host(host_allocation_bytes(payload.numel()))
    try:
        result = host_pinner.allocate(payload.numel())
    except BaseException as error:
        if (owner := getattr(error, "_host_allocation_owner", None)) is not None:
            own(owner)
        raise
    own(result)
    result.copy_(payload)
    return result
