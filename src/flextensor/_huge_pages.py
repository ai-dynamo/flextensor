# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host memory on transparent huge pages, used only where the huge-page probe finds that copies from them run faster.

DMA from 4 KiB-page host memory runs below PCIe line rate on some hosts, mostly where the IOMMU translates DMA
addresses, and 2 MiB pages fix it there; on other hosts page size changes nothing, while faulting memory onto huge
pages costs more and stalls on fragmented memory. One probe decides for the whole process: THP and the IOMMU mode are
host-wide, and mappings with different page flags never merge into shared kernel mappings.
"""

from __future__ import annotations

import ctypes
import logging
import mmap
import statistics
import threading
import time
from collections.abc import Iterable, Sequence  # noqa: TC003 (beartype needs runtime symbols for parameter annotations)
from pathlib import Path
from typing import Final

import torch

from flextensor._host_mappings import HostMappings, SmallPageMappings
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
# that large are rare on a busy host, and the base pages already cut address translations, so those read as none.
_MAX_HUGE_PAGE_BYTES: Final[int] = 2 << 20
_FREE_HUGE_PAGES_HINT: Final[str] = (
    "Free host memory, or compact it with 'echo 1 | sudo tee /proc/sys/vm/compact_memory', before the run. Compaction "
    "cannot move pinned memory: pin other host buffers, e.g. with tensor.pin_memory(), only after the first forward "
    "pass that profiles the model, and stop other processes that pin host memory."
)


class ThpHost:
    def __init__(self, sys_root: Path = Path("/sys"), proc_root: Path = Path("/proc")) -> None:
        self.thp_sysfs = sys_root / "kernel/mm/transparent_hugepage"
        self._proc = proc_root
        self._huge_page_bytes: int | None = None

    def huge_page_bytes(self) -> int:
        if self._huge_page_bytes is None:
            try:
                size = int((self.thp_sysfs / "hpage_pmd_size").read_text())
            except (OSError, ValueError):
                size = 0
            self._huge_page_bytes = size if size <= _MAX_HUGE_PAGE_BYTES else 0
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


def map_block(
    nbytes: int,
    *,
    merge: bool = False,
    verify: bool = False,
    report: bool = True,
    budget: FaultBudget | None = None,
) -> tuple[mmap.mmap, memoryview, str | None]:
    """Map ``nbytes`` (at least one huge page) from a huge-page boundary: huge pages speed up DMA only when the
    registered range also starts on one. Returns the mapping, the view of its ``nbytes`` bytes, and why later memory
    should stay on small pages, if it should.

    With ``merge``, memory that fills whole huge pages gets the same flags across its whole mapping, alignment padding
    included, whenever all of it is on huge pages or none is, so the kernel merges it with neighbouring mappings rather
    than splitting it into two (see :meth:`flextensor._host_mappings.HostMappings.map`).
    """
    huge_page_bytes = THP_HOST.huge_page_bytes()
    mapping, offset = _aligned_mapping(nbytes, huge_page_bytes)
    whole_mapping = merge and not nbytes % huge_page_bytes
    if hasattr(mmap, "MADV_DONTDUMP"):
        # Keeps weights out of core dumps. A block's own flags also keep its pages in kernel mappings of their own,
        # apart from the untouched alignment padding and neighbouring memory, so /proc/self/numa_maps counts exactly
        # the block (see HostPinner.host_memory_by_node).
        if whole_mapping:
            mapping.madvise(mmap.MADV_DONTDUMP)
        else:
            mapping.madvise(mmap.MADV_DONTDUMP, offset, nbytes)
    view = memoryview(mapping)[offset : offset + nbytes]
    block = torch.frombuffer(view, dtype=torch.uint8)
    huge_bytes = nbytes // huge_page_bytes * huge_page_bytes
    started = time.perf_counter()
    advised, reason = _advise_until_slow(
        mapping, offset, block, huge_bytes, whole_mapping=whole_mapping, budget=budget or FaultBudget()
    )
    seconds = time.perf_counter() - started
    if not (whole_mapping and advised == huge_bytes):
        mapping.madvise(mmap.MADV_NOHUGEPAGE, offset + advised, len(mapping) - offset - advised)
    if report and not merge:
        _check_host_block(block.data_ptr(), nbytes, advised, seconds, reason, verify=verify)
    return mapping, view, reason


def _aligned_mapping(nbytes: int, alignment: int) -> tuple[mmap.mmap, int]:
    mapping = mmap.mmap(-1, nbytes + alignment, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    return mapping, -ctypes.addressof(ctypes.c_char.from_buffer(mapping)) % alignment


def _check_host_block(
    start: int, nbytes: int, advised: int, seconds: float, reason: str | None, *, verify: bool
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
            THP_HOST.setting("defrag"),
            seconds,
            f"; {reason or fallback}" if reason or fallback else "",
        )


def anon_huge_page_bytes(start: int, end: int) -> int:
    """``/proc/self/smaps`` reports whole kernel mappings, so a range sharing one with other memory, such as a merged
    pinned copy (see :func:`map_block`), also counts that memory's huge pages.
    """
    with Path("/proc/self/smaps").open() as f:
        return _anon_huge_page_bytes_in(f, start, end)


def _anon_huge_page_bytes_in(smaps: Iterable[str], start: int, end: int) -> int:
    total, overlaps = 0, False
    for line in smaps:
        field = line.split(maxsplit=2)
        if ":" not in field[0]:
            lo, hi = (int(x, 16) for x in field[0].split("-"))
            overlaps = lo < end and hi > start
        elif overlaps and field[0] == "AnonHugePages:":
            total += int(field[1]) * 1024
    return total


def warn_small_pages(reason: str) -> None:
    logger.warning(
        "Pinned host memory stays on small pages from here on because %s. Host-to-device copies may run below PCIe "
        "bandwidth. %s",
        reason,
        _FREE_HUGE_PAGES_HINT,
    )


# On some hosts a buffer the CPU has just written copies up to 1.5x slower until other writes evict it from the CPU
# cache, so a 64 MiB probe measured whichever buffer it faulted last as slower. 1 GiB exceeds the L3 of current CPUs.
_PROBE_BYTES: Final[int] = 1 << 30
_PROBE_ROUNDS: Final[int] = 3
_PROBE_COPIES: Final[int] = 3
# Copies from huge pages ran up to 1.5x faster on hosts that gain and 1.0x on the others; 10% sits between, above noise.
_MIN_SPEEDUP: Final[float] = 1.10
# Below this share, a probe without a gain timed mostly small pages, so compacting memory might still reveal one.
_MIN_PROBE_HUGE_SHARE: Final[float] = 0.9

_probe_lock = threading.Lock()
_use_huge_pages: bool | None = None


def huge_pages_copy_faster(small_ms: Sequence[float], huge_ms: Sequence[float]) -> bool:
    """Ratios pair each round's interleaved copies; one round without a gain marks the rest as noise."""
    ratios = [small / huge for small, huge in zip(small_ms, huge_ms, strict=True)]
    return statistics.median(ratios) >= _MIN_SPEEDUP and min(ratios) > 1.0


def use_huge_pages(device: torch.device | None) -> bool:
    """Probe on the first caller's ``device``; every later caller, on any device, gets that decision."""
    global _use_huge_pages
    with _probe_lock:
        if _use_huge_pages is None:
            _use_huge_pages, finding = _probe(device)
            get_diagnostics_logger().info("Huge-page probe: %s", finding)
        return _use_huge_pages


def _probe(device: torch.device | None) -> tuple[bool, str]:
    host = THP_HOST
    if host.setting("enabled") == "never":
        return _small_pages(f"transparent huge pages are off ({host.thp_sysfs / 'enabled'} is 'never')")
    if host.disabled_for_process():
        return _small_pages("this process disabled transparent huge pages with prctl(PR_SET_THP_DISABLE)")
    target = torch.device("cuda") if device is None else device
    if target.type != "cuda" or not torch.cuda.is_available():
        return _small_pages(f"copies to {target} cannot be timed without CUDA")
    try:
        small_ms, huge_ms, huge_share = _measure(target)
    except (RuntimeError, OSError) as error:
        return _small_pages(f"timing copies failed: {error}")
    faster = huge_pages_copy_faster(small_ms, huge_ms)
    if not faster and huge_share < _MIN_PROBE_HUGE_SHARE:
        # Unlike the other reasons, the user can fix this one, and huge pages might have paid off.
        reason = f"only {huge_share:.0%} of the huge-page probe's buffer got huge pages, so host memory is fragmented"
        warn_small_pages(reason)
        return _small_pages(reason)
    ratios = ", ".join(f"{small / huge:.2f}" for small, huge in zip(small_ms, huge_ms, strict=True))
    return faster, (
        f"host memory {'uses huge pages' if faster else 'stays on small pages'}: copies to {target} ran at "
        f"{_gb_per_second(huge_ms):.2f} GB/s from a buffer {huge_share:.0%} on huge pages and "
        f"{_gb_per_second(small_ms):.2f} GB/s from small pages (small/huge time per round: {ratios}; huge pages need "
        f"a median of {_MIN_SPEEDUP:.2f} and every round above 1)"
    )


def _small_pages(reason: str) -> tuple[bool, str]:
    return False, f"host memory stays on small pages because {reason}"


def _gb_per_second(milliseconds: Sequence[float]) -> float:
    return _PROBE_BYTES / statistics.median(milliseconds) / 1e6


def _measure(device: torch.device) -> tuple[list[float], list[float], float]:
    """Per-round copy times in ms from small and huge pages, and the huge buffer's share on huge pages."""
    # Both modules import host_pinning, which imports this one.
    from flextensor.host_pinning import HostPinRegistry
    from flextensor.memory_transfer_benchmark import _time_copy

    # Faulted through a fault budget, like host blocks, so fragmented memory cannot stall the probe.
    # Not a host block, so it is neither checked nor logged as one.
    _huge_mapping, huge_view, _stalled = map_block(_PROBE_BYTES, report=False, budget=FaultBudget())
    huge = torch.frombuffer(huge_view, dtype=torch.uint8)
    huge_share = anon_huge_page_bytes(huge.data_ptr(), huge.data_ptr() + _PROBE_BYTES) / _PROBE_BYTES
    small_ms: list[float] = []
    huge_ms: list[float] = []
    _small_mapping, view = SmallPageMappings().map(_PROBE_BYTES)
    small = torch.frombuffer(view, dtype=torch.uint8)
    registry = HostPinRegistry()
    try:
        registry.pin_in_place(huge)
        registry.pin_in_place(small)
        with torch.cuda.device(device):
            destination = torch.empty(_PROBE_BYTES, dtype=torch.uint8, device=device)
            for _ in range(_PROBE_ROUNDS):
                huge_ms.append(_time_copy(destination, huge, warmup=1, iterations=_PROBE_COPIES))
                small_ms.append(_time_copy(destination, small, warmup=1, iterations=_PROBE_COPIES))
    finally:
        registry.release_all()
    return small_ms, huge_ms, huge_share


class HugePageMappings:
    def __init__(self, small: HostMappings, device: torch.device | None) -> None:
        self._small = small
        self._device = device
        self._budget = FaultBudget()
        self._stopped = False
        self._checked = False

    def map(self, nbytes: int, *, merge: bool = False) -> tuple[mmap.mmap, memoryview]:
        if self._stopped or not 0 < THP_HOST.huge_page_bytes() <= nbytes or not use_huge_pages(self._device):
            return self._small.map(nbytes, merge=merge)
        verify = not (merge or self._checked)
        self._checked |= verify
        mapping, view, reason = map_block(nbytes, merge=merge, verify=verify, budget=self._budget)
        if reason is not None:
            self._stopped = True
            warn_small_pages(reason)
        return mapping, view
