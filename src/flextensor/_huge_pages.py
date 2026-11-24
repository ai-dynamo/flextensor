# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ctypes
import logging
import mmap
import time
from collections.abc import Iterable  # noqa: TC003 (beartype needs runtime symbols for parameter annotations)
from pathlib import Path
from typing import Final

import torch

from flextensor._logging import diagnostics_enabled, get_diagnostics_logger

logger = logging.getLogger(__name__)


_HUGE_PAGE_CHUNK_BYTES: Final[int] = 64 << 20
# A pinner stops requesting huge pages once its huge-page faults have taken this many times as long as small pages
# would, plus _HUGE_PAGE_SLACK_CHUNKS. Exceeding it means faults are compacting fragmented memory, which costs more
# pinning time than huge pages save in copies.
_HUGE_PAGE_COST_FACTOR: Final[float] = 3.0
# Small-page chunks' worth of extra time allowed before the factor applies, so an early burst of slow chunks under page
# cache does not stop huge pages that the rest of the memory still gets.
_HUGE_PAGE_SLACK_CHUNKS: Final[int] = 32
# Largest huge page worth requesting. Kernels with 16 or 64 KiB base pages have 32 or 512 MiB huge pages: free blocks
# that large are rare on a busy host, and the base pages already cut address translations, so those stay unadvised.
_MAX_HUGE_PAGE_BYTES: Final[int] = 2 << 20
_FREE_HUGE_PAGES_HINT: Final[str] = (
    "Free host memory, or compact it with 'echo 1 | sudo tee /proc/sys/vm/compact_memory', before the run. Compaction "
    "cannot move pinned memory: pin other host buffers, e.g. with tensor.pin_memory(), only after the first forward "
    "pass that profiles the model, and stop other processes that pin host memory."
)
# THP defrag modes in which a fault in a MADV_HUGEPAGE range never compacts memory synchronously.
_NON_STALLING_DEFRAG: Final[frozenset[str]] = frozenset({"defer", "never"})


class ThpHost:
    def __init__(self, sys_root: Path = Path("/sys"), proc_root: Path = Path("/proc")) -> None:
        self.thp_sysfs = sys_root / "kernel/mm/transparent_hugepage"
        self._proc = proc_root
        self._huge_page_bytes: int | None = None

    def huge_page_bytes(self) -> int:
        if self._huge_page_bytes is None:
            try:
                self._huge_page_bytes = int((self.thp_sysfs / "hpage_pmd_size").read_text())
            except (OSError, ValueError):
                self._huge_page_bytes = 0
        return self._huge_page_bytes

    def setting(self, name: str) -> str | None:
        try:
            text = (self.thp_sysfs / name).read_text()
        except OSError:
            return None
        start, end = text.find("["), text.find("]")
        return text[start + 1 : end] if 0 <= start < end else None

    def disabled_for_process(self) -> bool:
        try:
            status = (self._proc / "self/status").read_text()
        except OSError:
            return False
        return any(line.split() == ["THP_enabled:", "0"] for line in status.splitlines())


THP_HOST = ThpHost()


class FaultBudget:
    def __init__(self) -> None:
        self.small_chunk_seconds: float | None = None
        self.spent = 0.0
        self.small_pages = 0.0

    def exhausted_after(self, seconds: float, nbytes: int) -> bool:
        if self.small_chunk_seconds is None:
            self.small_chunk_seconds = _small_page_chunk_seconds()
        self.spent += seconds
        self.small_pages += self.small_chunk_seconds * nbytes / _HUGE_PAGE_CHUNK_BYTES
        slack = _HUGE_PAGE_SLACK_CHUNKS * self.small_chunk_seconds
        return self.spent > _HUGE_PAGE_COST_FACTOR * self.small_pages + slack


def _small_page_chunk_seconds() -> float:
    mapping = mmap.mmap(-1, _HUGE_PAGE_CHUNK_BYTES, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    try:
        mapping.madvise(mmap.MADV_NOHUGEPAGE)
        view = torch.frombuffer(mapping, dtype=torch.uint8)
        seconds = _fault_chunk(view, 0, _HUGE_PAGE_CHUNK_BYTES)
        del view
    finally:
        mapping.close()
    return seconds


_thp_off_warned = False


def _thp_enabled_or_warn() -> bool:
    global _thp_off_warned
    host = THP_HOST
    if host.setting("enabled") == "never":
        cause, fix = "they are off for the host", f"Set {host.thp_sysfs / 'enabled'} to 'madvise' or 'always'"
    elif host.disabled_for_process():
        cause, fix = "this process disabled them", "Start it without prctl(PR_SET_THP_DISABLE)"
    else:
        return True
    if not _thp_off_warned:
        _thp_off_warned = True
        logger.warning(
            "Pinned host memory stays on small pages because transparent huge pages are off (%s). Host-to-device "
            "copies may run below PCIe bandwidth. %s to use huge pages.",
            cause,
            fix,
        )
    return False


def _fault_chunk(block: torch.Tensor, start: int, end: int) -> float:
    """
    One write per page of a 64 MiB chunk stays below PyTorch's parallel grain, so ``fill_`` runs on the calling thread
    and the pages land on its NUMA node (see :meth:`flextensor._numa.HostPlacement.first_touch`), not on the nodes of
    PyTorch's intra-op threads. ``_numa._fault_in`` is not used: before Linux 5.14 it reads each page before writing
    it, which maps the shared zero huge page and leaves advised memory on small pages without a counted fallback.
    """
    started = time.perf_counter()
    block[start : end : mmap.PAGESIZE].fill_(0)
    return time.perf_counter() - started


def _advise_until_slow(
    mapping: mmap.mmap,
    offset: int,
    block: torch.Tensor,
    huge_bytes: int,
    *,
    whole_mapping: bool,
    budget: FaultBudget,
) -> tuple[int, str | None]:
    """With ``whole_mapping``, the whole mapping is advised before the first fault: a mapping merges with its neighbours
    only while none of its pages is resident (see :func:`map_block`).
    """
    if whole_mapping:
        mapping.madvise(mmap.MADV_HUGEPAGE)
    advised = 0
    while advised < huge_bytes:
        length = min(_HUGE_PAGE_CHUNK_BYTES, huge_bytes - advised)
        if not whole_mapping:
            mapping.madvise(mmap.MADV_HUGEPAGE, offset + advised, length)
        seconds = _fault_chunk(block, advised, advised + length)
        advised += length
        if budget.exhausted_after(seconds, length):
            return advised, (
                f"faulting {budget.spent:.2f} s onto huge pages cost over {_HUGE_PAGE_COST_FACTOR:g} times the "
                f"{budget.small_pages:.2f} s small pages would, so the kernel was compacting fragmented host memory"
            )
    return advised, None


def _advise_whole_block(
    mapping: mmap.mmap, offset: int, block: torch.Tensor, huge_bytes: int, *, whole_mapping: bool
) -> None:
    if whole_mapping:
        mapping.madvise(mmap.MADV_HUGEPAGE)
    else:
        mapping.madvise(mmap.MADV_HUGEPAGE, offset, huge_bytes)
    for start in range(0, huge_bytes, _HUGE_PAGE_CHUNK_BYTES):
        _fault_chunk(block, start, min(start + _HUGE_PAGE_CHUNK_BYTES, huge_bytes))


def map_block(
    nbytes: int,
    *,
    merge: bool = False,
    advise: bool = True,
    verify: bool = False,
    budget: FaultBudget | None = None,
) -> tuple[mmap.mmap, memoryview, str | None]:
    """No page of a new mapping is resident yet, so the calling thread touches every page first, here or in
    ``cudaHostRegister``, and places it (see :meth:`flextensor._numa.HostPlacement.first_touch`). Memory that spans a
    huge page starts on a huge-page boundary: DMA from 4 KiB-page host memory runs below PCIe line rate on many hosts,
    most where the IOMMU translates DMA addresses, and huge pages fix it only when the registered range also starts on
    a huge-page boundary.

    With ``merge``, memory that fills whole huge pages, or any memory on a kernel without them, gets the same flags
    across its whole mapping, alignment padding included, whenever all of it is on huge pages or none is. The kernel
    then merges neighbouring such mappings into shared kernel mappings rather than splitting each into two, which
    ``vm.max_map_count`` caps.
    """
    host = THP_HOST
    huge_page_bytes = host.huge_page_bytes()
    alignment = huge_page_bytes if 0 < huge_page_bytes <= nbytes else 0
    mapping = mmap.mmap(-1, nbytes + alignment, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    offset = -ctypes.addressof(ctypes.c_char.from_buffer(mapping)) % alignment if alignment else 0
    whole_mapping = merge and not (huge_page_bytes and nbytes % huge_page_bytes)
    if hasattr(mmap, "MADV_DONTDUMP"):
        # Keeps weights out of core dumps. A block's own flags also keep its pages in kernel mappings of their own,
        # apart from the untouched alignment padding and neighbouring memory, so /proc/self/numa_maps counts exactly
        # the block (see HostPinner.host_memory_by_node).
        if whole_mapping:
            mapping.madvise(mmap.MADV_DONTDUMP)
        else:
            mapping.madvise(mmap.MADV_DONTDUMP, offset, nbytes)
    view = memoryview(mapping)[offset : offset + nbytes]
    if not alignment:
        return mapping, view, None
    if huge_page_bytes > _MAX_HUGE_PAGE_BYTES or not advise or not _thp_enabled_or_warn():
        # With enabled=always and defrag=always, unadvised faults would compact synchronously too.
        if whole_mapping:
            mapping.madvise(mmap.MADV_NOHUGEPAGE)
        else:
            mapping.madvise(mmap.MADV_NOHUGEPAGE, offset, len(mapping) - offset)
        return mapping, view, None
    block = torch.frombuffer(view, dtype=torch.uint8)
    huge_bytes = nbytes // huge_page_bytes * huge_page_bytes
    defrag = host.setting("defrag")
    started = time.perf_counter()
    advised, reason = _advise(mapping, offset, block, huge_bytes, defrag, whole_mapping, budget or FaultBudget())
    seconds = time.perf_counter() - started
    if advised and not merge:
        _check_host_block(block.data_ptr(), nbytes, advised, defrag, seconds, reason, verify=verify)
    return mapping, view, reason


def _advise(
    mapping: mmap.mmap,
    offset: int,
    block: torch.Tensor,
    huge_bytes: int,
    defrag: str | None,
    whole_mapping: bool,
    budget: FaultBudget,
) -> tuple[int, str | None]:
    if defrag in _NON_STALLING_DEFRAG:
        _advise_whole_block(mapping, offset, block, huge_bytes, whole_mapping=whole_mapping)
        return huge_bytes, None
    reason: str | None
    if defrag is None:
        advised, reason = 0, f"{THP_HOST.thp_sysfs / 'defrag'} is unreadable, so huge pages were not requested"
    else:
        advised, reason = _advise_until_slow(
            mapping, offset, block, huge_bytes, whole_mapping=whole_mapping, budget=budget
        )
    if whole_mapping and advised == 0:
        mapping.madvise(mmap.MADV_NOHUGEPAGE)
    elif not (whole_mapping and advised == huge_bytes):
        mapping.madvise(mmap.MADV_NOHUGEPAGE, offset + advised, len(mapping) - offset - advised)
    return advised, reason


def _check_host_block(
    start: int, nbytes: int, advised: int, defrag: str | None, seconds: float, reason: str | None, *, verify: bool
) -> None:
    diagnostics = diagnostics_enabled()
    if not (verify or diagnostics):
        return
    on_huge = anon_huge_page_bytes(start, start + nbytes)
    fallback = None
    if reason is None and on_huge < advised:
        fallback = (
            f"only {on_huge >> 20} of the {advised >> 20} MiB advised for huge pages got them, so the kernel fell "
            "back to small pages (fragmented host memory)"
        )
        if verify:
            logger.warning(
                "Pinned host memory: %s. Later host blocks still request huge pages. Host-to-device copies may run "
                "below PCIe bandwidth. %s",
                fallback,
                _FREE_HUGE_PAGES_HINT,
            )
    if diagnostics:
        get_diagnostics_logger().info(
            "Host block at %#x: %d of %d MiB on %d MiB pages (%.0f%%); %d MiB advised, defrag=%s, faulted in %.2f s%s",
            start,
            on_huge >> 20,
            nbytes >> 20,
            THP_HOST.huge_page_bytes() >> 20,
            100 * on_huge / nbytes,
            advised >> 20,
            defrag,
            seconds,
            f"; {reason or fallback}" if reason or fallback else "",
        )


def anon_huge_page_bytes(start: int, end: int) -> int:
    """``/proc/self/smaps`` reports whole kernel mappings, so a range sharing one with other memory, such as a merged
    pinned copy (see :func:`map_block`), also counts that memory's huge pages.
    """
    with Path("/proc/self/smaps").open() as f:
        [total] = _anon_huge_page_bytes_in(f, [(start, end)])
    return total


def _anon_huge_page_bytes_in(smaps: Iterable[str], ranges: list[tuple[int, int]]) -> list[int]:
    totals = [0] * len(ranges)
    overlapping: list[int] = []
    for line in smaps:
        field = line.split(maxsplit=2)
        if ":" not in field[0]:
            lo, hi = (int(x, 16) for x in field[0].split("-"))
            overlapping = [i for i, (start, end) in enumerate(ranges) if lo < end and hi > start]
        elif overlapping and field[0] == "AnonHugePages:":
            for i in overlapping:
                totals[i] += int(field[1]) * 1024
    return totals


def warn_small_pages(reason: str) -> None:
    logger.warning(
        "Pinned host memory stays on small pages from here on because %s. Host-to-device copies may run below PCIe "
        "bandwidth. %s",
        reason,
        _FREE_HUGE_PAGES_HINT,
    )
