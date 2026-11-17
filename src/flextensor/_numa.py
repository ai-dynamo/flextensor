# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned host memory on the GPU-local NUMA node, and where it landed.

:class:`HostPlacement` places host memory for one GPU: the kernel puts a page on the NUMA node of the CPU that touches
it first, so it runs first touches with the calling thread on the GPU-local NUMA node's CPUs (see
``docs/adr/0002-place-host-memory-by-cpu-affinity.md``), and it reports pinned host memory that landed elsewhere.
:func:`bytes_by_node` measures where address ranges are resident.
"""

from __future__ import annotations

import bisect
import contextlib
import ctypes
import dataclasses
import functools
import logging
import mmap
import os
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping  # noqa: TC003 (beartype needs runtime symbols)
from pathlib import Path
from typing import Final

import torch

logger = logging.getLogger(__name__)

# Linux UAPI value of MADV_POPULATE_WRITE (5.14 and later); Python names it only from 3.13.
_MADV_POPULATE_WRITE: Final[int] = getattr(mmap, "MADV_POPULATE_WRITE", 23)

# Remote host memory above this share of the pinned bytes is reported as a warning; below it, mappings that also hold
# memory other than the pinned blocks can account for it.
_REMOTE_WARN_FRACTION: Final[float] = 0.01


@dataclasses.dataclass(frozen=True)
class _GpuLocalNode:
    """The GPU-local NUMA node of a GPU and the CPUs of that node."""

    node: int
    cpus: frozenset[int]


def _pci_address(device: torch.device, proc_root: Path = Path("/proc")) -> str | None:
    """Return the PCI address of CUDA ``device`` as sysfs names it, such as ``0000:17:00.0``, or ``None``.

    PyTorch reports the address from 2.8 on. Before that, the device's UUID is looked up in the NVIDIA driver's
    ``/proc/driver/nvidia/gpus/<address>/information``.
    """
    try:
        props = torch.cuda.get_device_properties(device)
    except (AssertionError, RuntimeError, ValueError):
        return None
    # Read by name: PyTorch's type stubs lack these fields.
    domain, bus, slot = (getattr(props, f"pci_{field}_id", None) for field in ("domain", "bus", "device"))
    if isinstance(domain, int) and isinstance(bus, int) and isinstance(slot, int):
        return f"{domain:04x}:{bus:02x}:{slot:02x}.0"
    uuid = f"GPU-{props.uuid}"
    try:
        for gpu in (proc_root / "driver/nvidia/gpus").iterdir():
            if any(line.split() == ["GPU", "UUID:", uuid] for line in (gpu / "information").read_text().splitlines()):
                return gpu.name.lower()
    except OSError:
        pass
    return None


def _thread_affinity() -> frozenset[int] | None:
    """Return the calling thread's CPU mask, or ``None`` where the OS has no per-thread affinity."""
    try:
        return frozenset(os.sched_getaffinity(0))  # 0 is the calling thread on Linux
    except (AttributeError, OSError):
        return None


def _set_thread_affinity(cpus: frozenset[int]) -> bool:
    """Set the calling thread's CPU mask; return whether the OS accepted it."""
    try:
        os.sched_setaffinity(0, cpus)
    except (AttributeError, OSError):
        return False
    return True


def _parse_cpulist(text: str) -> frozenset[int]:
    """Parse a kernel CPU list such as ``0-3,8-11``."""
    cpus: set[int] = set()
    for part in text.strip().split(","):
        if part:
            first, _, last = part.partition("-")
            cpus.update(range(int(first), int(last or first) + 1))
    return frozenset(cpus)


class NumaHost:
    """NUMA topology, the calling thread's CPU mask, and page placement of this host.

    This module reads host state and sets thread CPU masks only through :data:`NUMA_HOST`, so tests can substitute it.
    ``sys_root`` and ``proc_root`` point the reads at another directory tree, ``pci_address`` names a CUDA device's PCI
    address, and ``affinity`` and ``set_affinity`` read and set the calling thread's CPU mask.
    """

    def __init__(
        self,
        sys_root: Path = Path("/sys"),
        proc_root: Path = Path("/proc"),
        pci_address: Callable[[torch.device], str | None] = _pci_address,
        affinity: Callable[[], frozenset[int] | None] = _thread_affinity,
        set_affinity: Callable[[frozenset[int]], bool] = _set_thread_affinity,
    ) -> None:
        self._sys = sys_root
        self._proc = proc_root
        self._pci_address = pci_address
        self._affinity = affinity
        self._set_affinity = set_affinity

    def affinity(self) -> frozenset[int] | None:
        """Return the calling thread's CPU mask, or ``None`` where the OS has no per-thread affinity."""
        return self._affinity()

    def set_affinity(self, cpus: frozenset[int]) -> bool:
        """Set the calling thread's CPU mask; return whether the OS accepted it."""
        return self._set_affinity(cpus)

    def node_cpus(self) -> dict[int, frozenset[int]]:
        """Return the CPUs of each NUMA node that has any; nodes of memory only, such as GPU memory, are left out."""
        nodes: dict[int, frozenset[int]] = {}
        for path in (self._sys / "devices/system/node").glob("node[0-9]*"):
            try:
                cpus = _parse_cpulist((path / "cpulist").read_text())
            except (OSError, ValueError):
                continue
            if cpus:
                nodes[int(path.name.removeprefix("node"))] = cpus
        return nodes

    def device_node(self, device: torch.device) -> int | None:
        """Return the NUMA node that CUDA ``device``'s PCI device reports, or ``None`` when it reports none."""
        address = self._pci_address(device)
        if address is None:
            return None
        try:
            node = int((self._sys / "bus/pci/devices" / address / "numa_node").read_text())
        except (OSError, ValueError):
            return None
        return node if node >= 0 else None

    def bytes_by_node(self, *range_groups: Iterable[tuple[int, int]]) -> list[dict[int, int]]:
        """Return, for each group of address ranges ``[start, end)``, how many of its bytes are resident on each node.

        ``/proc/self/numa_maps`` counts pages per mapping, so a mapping that also holds memory outside a group
        contributes the share of its pages that the group covers. All groups come from one read of the files; a group
        is empty when they are unreadable.
        """
        groups = [_disjoint_spans(ranges) for ranges in range_groups]
        totals: list[dict[int, float]] = [{} for _ in groups]
        mappings = self._resident_mappings() if any(starts for starts, _ends in groups) else []
        for start, end, node_bytes in mappings:
            for (starts, ends), group_totals in zip(groups, totals, strict=True):
                share = _covered_bytes(starts, ends, start, end) / (end - start)
                for node, nbytes in node_bytes.items() if share else ():
                    group_totals[node] = group_totals.get(node, 0.0) + nbytes * share
        return [{node: round(total) for node, total in sorted(group.items())} for group in totals]

    def _resident_mappings(self) -> list[tuple[int, int, dict[int, int]]]:
        """Return each mapping's start, end and resident bytes per NUMA node, from procfs; empty when unreadable."""
        try:
            maps = (self._proc / "self/maps").read_text()
            numa_maps = (self._proc / "self/numa_maps").read_text()
        except OSError:
            return []
        try:
            return _parse_mappings(maps, numa_maps)
        except (IndexError, ValueError):
            logger.debug(
                "Unexpected /proc/self/numa_maps format; host memory placement is not reported.", exc_info=True
            )
            return []


def _parse_mappings(maps: str, numa_maps: str) -> list[tuple[int, int, dict[int, int]]]:
    """Return each mapping's start, end and resident bytes per NUMA node from ``/proc/self/maps`` and ``numa_maps``."""
    ends = {}
    for line in maps.splitlines():
        low, _, high = line.split(maxsplit=1)[0].partition("-")
        ends[int(low, 16)] = int(high, 16)
    mappings = []
    for line in numa_maps.splitlines():
        fields = line.split()
        start = int(fields[0], 16)
        end = ends.get(start)
        if end is None:  # the mapping changed between the two reads
            continue
        counts = dict(field.split("=", 1) for field in fields[2:] if "=" in field)
        page_bytes = int(counts.get("kernelpagesize_kB", "4")) * 1024
        node_bytes = {
            int(key[1:]): int(pages) * page_bytes
            for key, pages in counts.items()
            if key[:1] == "N" and key[1:].isdigit()
        }
        if node_bytes:
            mappings.append((start, end, node_bytes))
    return mappings


def _disjoint_spans(ranges: Iterable[tuple[int, int]]) -> tuple[list[int], list[int]]:
    """Sort ``ranges`` and merge overlapping ones; return the span starts and ends as two sorted lists."""
    starts: list[int] = []
    ends: list[int] = []
    for start, end in sorted(span for span in ranges if span[1] > span[0]):
        if ends and start <= ends[-1]:
            ends[-1] = max(ends[-1], end)
        else:
            starts.append(start)
            ends.append(end)
    return starts, ends


def _covered_bytes(starts: list[int], ends: list[int], start: int, end: int) -> int:
    """Return how many bytes of ``[start, end)`` the sorted, disjoint spans cover."""
    covered = 0
    index = bisect.bisect_right(ends, start)  # the first span that ends after ``start``
    while index < len(starts) and starts[index] < end:
        covered += min(end, ends[index]) - max(start, starts[index])
        index += 1
    return covered


NUMA_HOST = NumaHost()


def bytes_by_node(*range_groups: Iterable[tuple[int, int]]) -> list[dict[int, int]]:
    """Return, for each group of address ranges ``[start, end)``, how many of its bytes are resident on each node."""
    return NUMA_HOST.bytes_by_node(*range_groups)


def _gpu_local_node(device: torch.device | None) -> _GpuLocalNode | None:
    """Return the GPU-local NUMA node of ``device``, or ``None`` when host memory placement does not apply.

    Placement applies to a CUDA device whose PCI device reports a NUMA node with CPUs, on a host with more than one
    such node.
    """
    if device is None or device.type != "cuda":
        return None
    host = NUMA_HOST
    nodes = host.node_cpus()
    node = host.device_node(device) if len(nodes) > 1 else None
    if node is None or node not in nodes:
        logger.debug("Host memory for %s stays where first touched: %d NUMA node(s) with CPUs.", device, len(nodes))
        return None
    return _GpuLocalNode(node, nodes[node])


@contextlib.contextmanager
def _first_touch_on(local: _GpuLocalNode | None) -> Iterator[None]:
    """Run the body with the calling thread on the CPUs of ``local``, so pages it touches first land on that node.

    The thread's CPU mask is only narrowed, never widened. When the mask holds none of the node's CPUs, for example
    under ``taskset`` or a cpuset, the body runs unchanged; a memory policy such as ``numactl --membind`` also takes
    precedence. Pages already resident, or first touched by other threads, stay where they are.
    """
    host = NUMA_HOST
    previous = host.affinity() if local is not None else None
    if local is None or previous is None:
        yield
        return
    narrowed = previous & local.cpus
    if not narrowed:
        logger.debug("This thread may not run on NUMA node %d's CPUs; pages stay where first touched.", local.node)
    if not narrowed or narrowed == previous or not host.set_affinity(narrowed):
        yield
        return
    try:
        yield
    finally:
        if not host.set_affinity(previous):
            logger.warning(
                "Could not restore this thread's CPU mask after pinning host memory; it stays on NUMA node %d's CPUs.",
                local.node,
            )


@functools.cache
def _libc_madvise() -> Callable[[int, int, int], int] | None:
    if not sys.platform.startswith("linux"):
        return None
    madvise = ctypes.CDLL(None, use_errno=True).madvise
    madvise.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
    return madvise


def _madvise(start: int, length: int, advice: int) -> bool:
    """Call ``madvise`` on a raw address range; return whether the kernel accepted it."""
    madvise = _libc_madvise()
    return madvise is not None and madvise(start, length, advice) == 0


def _fault_in(start: int, end: int) -> None:
    """Fault in the pages of the address range ``[start, end)`` on the calling thread, keeping their bytes.

    ``MADV_POPULATE_WRITE`` faults the pages in; on kernels before 5.14, each page wholly inside the range is rewritten
    with its own first byte instead.
    """
    first = start - start % mmap.PAGESIZE
    if end <= start or _madvise(first, end - first, _MADV_POPULATE_WRITE):
        return
    for page in range(-(-start // mmap.PAGESIZE) * mmap.PAGESIZE, end - mmap.PAGESIZE + 1, mmap.PAGESIZE):
        byte = ctypes.c_char.from_address(page)
        byte.value = byte.value


def _gib(nbytes: int) -> str:
    return f"{nbytes / (1 << 30):.1f} GiB"


def _format_cpulist(cpus: frozenset[int]) -> str:
    """Format CPUs as a kernel CPU list such as ``0-3,8``."""
    runs: list[list[int]] = []
    for cpu in sorted(cpus):
        if runs and cpu == runs[-1][1] + 1:
            runs[-1][1] = cpu
        else:
            runs.append([cpu, cpu])
    return ",".join(str(first) if first == last else f"{first}-{last}" for first, last in runs)


def _describe(bytes_by_node: Mapping[int, int]) -> str:
    return ", ".join(f"{_gib(nbytes)} on NUMA node {node}" for node, nbytes in sorted(bytes_by_node.items()))


def _log_placed(device: torch.device, local: _GpuLocalNode, bytes_by_node: Mapping[int, int]) -> None:
    """Log where the pinned host memory this process registered for ``device`` sits, warning when much is remote."""
    total = sum(bytes_by_node.values())
    if not total:
        return
    remote = total - bytes_by_node.get(local.node, 0)
    placement = _describe(bytes_by_node)
    if remote <= total * _REMOTE_WARN_FRACTION:
        logger.info("Pinned host memory for %s: %s; its GPU-local NUMA node is %d.", device, placement, local.node)
        return
    logger.warning(
        "Pinned host memory for %s is %.0f%% remote host memory (%s); its GPU-local NUMA node is %d, and copies from "
        "remote host memory run slower. Free memory on NUMA node %d, or run the process on its CPUs: "
        "'vllm serve --numa-bind' (vLLM 0.20 or later), 'numactl --cpunodebind=%d <command>', or "
        "'taskset -c %s <command>'. A memory binding such as 'numactl --membind', or a cpuset, takes precedence over "
        "FlexTensor's placement.",
        device,
        100 * remote / total,
        placement,
        local.node,
        local.node,
        local.node,
        _format_cpulist(local.cpus),
    )


def _log_attached(device: torch.device, local: _GpuLocalNode, bytes_by_node: Mapping[int, int]) -> None:
    """Log where shared host memory that another process created sits; only that process could have placed it."""
    total = sum(bytes_by_node.values())
    if not total:
        return
    remote = total - bytes_by_node.get(local.node, 0)
    logger.info(
        "Shared host memory for %s from segments another process created: %s, %.0f%% remote host memory; its "
        "GPU-local NUMA node is %d. The creating process placed these segments.",
        device,
        _describe(bytes_by_node),
        100 * remote / total,
        local.node,
    )


class HostPlacement:
    """Placement of host memory on the GPU-local NUMA node of one GPU, and the report of where it landed.

    The GPU-local NUMA node is looked up once. Placement applies to a CUDA device whose PCI device reports a NUMA node
    with CPUs, on a host with more than one such node; elsewhere every method does nothing.
    """

    def __init__(self, device: torch.device | None) -> None:
        self.device = device
        self._local = _gpu_local_node(device)

    @property
    def applies(self) -> bool:
        """Whether this host and device place host memory at all."""
        return self._local is not None

    def first_touch(self) -> contextlib.AbstractContextManager[None]:
        """Return a context in which pages that the calling thread touches first land on the GPU-local NUMA node.

        The thread runs on that node's CPUs inside the context. Its CPU mask is only narrowed, never widened: when the
        mask holds none of the node's CPUs, for example under ``taskset`` or a cpuset, nothing changes, and a memory
        policy such as ``numactl --membind`` also takes precedence. Keep parallel work out of the context, because
        threads that start inside it, such as PyTorch's intra-op pool, keep the narrowed mask.
        """
        return _first_touch_on(self._local)

    def fault_in(self, start: int, end: int) -> None:
        """Fault in the pages of the address range ``[start, end)`` on the GPU-local NUMA node, keeping their bytes.

        Use it before a parallel write, such as a large ``copy_``, whose threads would otherwise touch the pages first.
        """
        if self._local is not None:
            with _first_touch_on(self._local):
                _fault_in(start, end)

    def report(
        self,
        placed: Mapping[int, int],
        *,
        created: Iterable[tuple[int, int]] = (),
        attached: Iterable[tuple[int, int]] = (),
    ) -> None:
        """Log where the device's pinned host memory landed, warning when much of it is remote host memory.

        Args:
            placed: Bytes per NUMA node of pinned host memory this process registered, measured already: blocks it
                placed and, in host_register mode, tensors pinned in place, which stay where they were loaded.
            created: Address ranges of SHM segments this process created and so placed.
            attached: Address ranges of SHM segments another process created; reported apart, since only that process
                could have placed them.
        """
        if self._local is None or self.device is None:
            return
        created_by_node, attached_by_node = bytes_by_node(created, attached)
        _log_placed(self.device, self._local, Counter(placed) + Counter(created_by_node))
        _log_attached(self.device, self._local, attached_by_node)
