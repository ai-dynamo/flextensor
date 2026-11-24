# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned host memory on transparent huge pages.

:func:`map_block` maps host memory, on a huge-page boundary when it spans one, and advises it for huge pages;
:class:`~flextensor.host_pinning.HostPinner` registers it and checks once per process with
:func:`check_huge_page_backing` that it landed on huge pages.
"""

from __future__ import annotations

import ctypes
import logging
import mmap
from pathlib import Path

import torch  # noqa: TC002 - beartype resolves annotations at runtime.

logger = logging.getLogger(__name__)


class ThpHost:
    """The kernel's transparent huge page settings, read from sysfs.

    This module reads host settings only through :data:`THP_HOST`, so tests can substitute it. ``sys_root`` points
    the reads at another directory tree.
    """

    def __init__(self, sys_root: Path = Path("/sys")) -> None:
        self.thp_sysfs = sys_root / "kernel/mm/transparent_hugepage"
        self._huge_page_bytes: int | None = None

    def huge_page_bytes(self) -> int:
        """Return the transparent huge page size, or 0 when the kernel has no THP support (e.g. non-Linux).

        Read once per instance: the size is fixed while the kernel runs.
        """
        if self._huge_page_bytes is None:
            try:
                self._huge_page_bytes = int((self.thp_sysfs / "hpage_pmd_size").read_text())
            except (OSError, ValueError):
                self._huge_page_bytes = 0
        return self._huge_page_bytes


THP_HOST = ThpHost()

# Set once the first huge-page block has been checked, so the check (a /proc/self/smaps scan) runs once per process.
_huge_page_backing_checked = False


def _aligned_mapping(nbytes: int, huge_page_bytes: int) -> tuple[mmap.mmap, int, int]:
    """Map room for ``nbytes``, huge-page aligned if they span a huge page; return it, the offset, the alignment."""
    alignment = huge_page_bytes if 0 < huge_page_bytes <= nbytes else 0
    mapping = mmap.mmap(-1, nbytes + alignment, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    offset = -ctypes.addressof(ctypes.c_char.from_buffer(mapping)) % alignment if alignment else 0
    return mapping, offset, alignment


def map_block(nbytes: int, *, merge: bool = False) -> tuple[mmap.mmap, memoryview]:
    """Map ``nbytes`` of zeroed host memory in a mapping of its own; return the mapping and the view of the bytes.

    No page of a new mapping is resident yet, so ``cudaHostRegister`` on the calling thread touches every page first
    and places it (see :meth:`flextensor._numa.HostPlacement.first_touch`); memory from PyTorch's allocator may
    already be resident, or be zero-filled by its worker threads. Memory of at least one huge page starts on a
    huge-page boundary and is advised for transparent huge pages: DMA from 4 KiB-page host memory runs below PCIe line
    rate on many hosts, most where the IOMMU translates DMA addresses, and huge pages fix it only when the registered
    range also starts on a huge-page boundary. The view starts at the memory's first byte, so pinning a tensor over
    it registers exactly those bytes; the view keeps the mapping alive.

    With ``merge``, as for pinned copies of weights, memory that fills whole huge pages is advised as a whole mapping,
    alignment padding included, so every such mapping has the same flags and the kernel merges neighbouring ones into
    shared kernel mappings rather than splitting each into two, which ``vm.max_map_count`` caps. Any other memory
    keeps a host block's layout: advised as a whole, memory ending inside a huge page would get that page backed in
    full, up to 512 MiB with 64 KiB base pages. Memory smaller than a huge page has no padding, so it merges either
    way. The advice must precede ``cudaHostRegister``, which faults in every page.
    """
    huge_page_bytes = THP_HOST.huge_page_bytes()
    whole_mapping = merge and not (huge_page_bytes and nbytes % huge_page_bytes)
    mapping, offset, alignment = _aligned_mapping(nbytes, huge_page_bytes)
    if whole_mapping:
        if hasattr(mmap, "MADV_DONTDUMP"):
            mapping.madvise(mmap.MADV_DONTDUMP)
        if alignment:
            mapping.madvise(mmap.MADV_HUGEPAGE)
    else:
        if hasattr(mmap, "MADV_DONTDUMP"):
            # Keeps weights out of core dumps, and the block's pages in kernel mappings of their own, apart from the
            # untouched alignment padding and neighbouring memory, so /proc/self/numa_maps counts exactly the block
            # (see HostPinner.host_memory_by_node).
            mapping.madvise(mmap.MADV_DONTDUMP, offset, nbytes)
        if alignment:
            mapping.madvise(mmap.MADV_HUGEPAGE, offset, nbytes // alignment * alignment)
    return mapping, memoryview(mapping)[offset : offset + nbytes]


def anon_huge_page_bytes(start: int, end: int) -> int:
    """Return how many bytes of the mappings overlapping ``[start, end)`` sit on transparent huge pages."""
    total, in_range = 0, False
    with Path("/proc/self/smaps").open() as f:
        for line in f:
            field = line.split(maxsplit=2)
            if ":" not in field[0]:
                lo, hi = (int(x, 16) for x in field[0].split("-"))
                in_range = lo < end and hi > start
            elif in_range and field[0] == "AnonHugePages:":
                total += int(field[1]) * 1024
    return total


def check_huge_page_backing(tensor: torch.Tensor) -> None:
    """Warn once per process when a pinned block of at least one huge page landed on small pages."""
    global _huge_page_backing_checked
    if _huge_page_backing_checked:
        return
    _huge_page_backing_checked = True
    huge_page_bytes = THP_HOST.huge_page_bytes()
    start = tensor.data_ptr()
    expected = tensor.numel() // huge_page_bytes * huge_page_bytes
    try:
        actual = anon_huge_page_bytes(start, start + tensor.numel())
    except OSError:
        return
    if actual * 2 < expected:
        logger.warning(
            "Pinned host blocks are on small pages (%d of %d bytes on huge pages), so host-to-device copies may run "
            "well below PCIe bandwidth. Set %s/enabled to 'madvise' or 'always' to use huge pages.",
            actual,
            expected,
            THP_HOST.thp_sysfs,
        )
