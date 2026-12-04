# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Memory transfer benchmarking and extraction utilities.

This module provides functions for obtaining memory transfer statistics,
either through live GPU benchmarking or extraction from layer statistics.
"""

import gc
import logging
import statistics
from collections.abc import Callable
from typing import Literal

import torch
import torch.distributed as dist

from ._logging import diagnostics_enabled, get_diagnostics_logger
from .collectors import LayerStatistics, extract_memory_transfers_from_layer_stats  # noqa: F401
from .host_pinning import HostPinner, NoOpHostPinner

logger = logging.getLogger(__name__)

TransferBenchmarkSync = Literal["auto", "all_ranks", "off"]


def _has_cpu_backend(group: dist.ProcessGroup | None) -> bool:
    try:
        (group or dist.group.WORLD)._get_backend(torch.device("cpu"))  # type: ignore[union-attr]  # noqa: SLF001 - no public probe
    except RuntimeError:
        return False
    return True


def resolve_transfer_sync(
    mode: TransferBenchmarkSync | Callable[[], None],
    device_gpu: torch.device,
    group: dist.ProcessGroup | None = None,
    group_name: str = "the group",
) -> Callable[[], None] | None:
    """Return the barrier the transfer benchmark calls before each size and after the last.

    Args:
        mode: ``"auto"`` barriers on ``group`` and does nothing without one; ``"all_ranks"``
            barriers on the default group instead of ``group``; ``"off"`` never
            synchronizes. Either barrier needs ``torch.distributed`` initialized and more
            than one rank in the group. A callable is returned as is.
        device_gpu: GPU of this rank, for a NCCL-only group.
        group: Ranks that ``"auto"`` synchronizes, such as vLLM's tensor-parallel group. A
            group with a CPU (gloo) backend synchronizes on the CPU; a NCCL-only group falls
            back to a NCCL barrier, whose first call creates a NCCL communicator that keeps
            GPU memory.
        group_name: How messages name ``group``.

    Returns:
        The barrier, or ``None`` when there is nothing to synchronize with. On a CPU group,
        a barrier that times out raises ``RuntimeError`` naming ``FT_TRANSFER_BENCHMARK_SYNC``.
    """
    if callable(mode):
        return mode
    if mode == "all_ranks":
        group, group_name = None, "the default process group"
    elif mode == "off" or group is None:
        return None
    if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size(group) < 2:
        return None
    waits = (
        f"Transfer benchmark waits for all {dist.get_world_size(group)} ranks of {group_name}; "
        "set FT_TRANSFER_BENCHMARK_SYNC=off if not every rank runs it"
    )
    if _has_cpu_backend(group):
        logger.info(waits)
        token = torch.zeros(1)

        def cpu_barrier() -> None:
            try:
                dist.all_reduce(token, group=group)
            except RuntimeError as error:
                raise RuntimeError(f"{waits}. The barrier failed: {error}") from error

        return cpu_barrier
    logger.warning("%s; a rank that never runs it hangs the others until the NCCL timeout", waits)
    device_index = device_gpu.index if device_gpu.index is not None else torch.cuda.current_device()
    return lambda: dist.barrier(group=group, device_ids=[device_index])


def _format_human_size(size_bytes: int) -> str:
    """Format byte size in human-readable units (B, KiB, MiB, GiB)."""
    for unit, threshold in [("GiB", 1024**3), ("MiB", 1024**2), ("KiB", 1024)]:
        if size_bytes >= threshold:
            return f"{size_bytes / threshold:.1f} {unit}"
    return f"{size_bytes} B"


def format_memory_transfer_table(memory_stats: dict[int, float]) -> str:
    """Format memory transfer statistics as a diagnostic table.

    Args:
        memory_stats: Dictionary mapping tensor size (bytes) to transfer time (ms).

    Returns:
        Formatted table string matching the diagnostic table style.
    """
    if not memory_stats:
        return "No memory transfer statistics available."

    width = 110
    header = "=" * width
    col_header = f"{'Size (bytes)':>14} {'Size':>10} {'Transfer (ms)':>14} {'Bandwidth (GB/s)':>17}"

    lines = [
        header,
        "Memory Transfer Statistics",
        header,
        col_header,
        "-" * width,
    ]

    for size_bytes, time_ms in sorted(memory_stats.items()):
        human = _format_human_size(size_bytes)
        bandwidth = size_bytes / (time_ms / 1000) / 1e9 if time_ms > 0 else 0.0
        lines.append(f"{size_bytes:>14} {human:>10} {time_ms:>14.3f} {bandwidth:>17.3f}")

    lines.append(header)
    return "\n".join(lines)


def benchmark_memory_transfers(
    layer_stats: list[LayerStatistics],
    device_gpu: torch.device,
    max_depth: int | None = None,
    max_size_bytes: int = 4 * 1024 * 1024 * 1024,
    pin_memory: bool = True,
    min_size_bytes: int = 4 * 1024,
    host_pinner: HostPinner | None = None,
    sync: Callable[[], None] | None = None,
) -> dict[int, float]:
    """
    Benchmark memory transfer speeds for different tensor sizes.

    Performs live memory transfer benchmarks by creating tensors of various sizes
    and measuring actual CPU->GPU transfer times.

    Args:
        layer_stats: List of layer statistics to determine max tensor size.
        device_gpu: Target GPU device for transfers.
        max_depth: Maximum number of sizes halved from the largest layer; ``None``
            (default) halves down to ``min_size_bytes``.
        max_size_bytes: Maximum single tensor size to benchmark (default 4GB).
        pin_memory: Whether to use pinned memory for transfers (default True).
        min_size_bytes: Smallest size to benchmark (default 4 KiB), added as the
            last point. Partial and compressed blocks are often far below the
            largest layer, and interpolation below the smallest point is
            extrapolation. Small copies are latency-bound, up to about 64 KiB to
            0.7 MiB depending on the GPU, so the floor measures them instead of
            extrapolating down from larger sizes. A halved size less than 1.5x
            above it is replaced by it, so the two smallest points are always at
            least 1.5x apart.
        host_pinner: Pinner that allocates the offload blocks. When ``pin_memory`` is set, the source is one of
            its blocks, which can copy faster than PyTorch's pinned memory. Ignored for a no-op pinner.
        sync: Barrier called before each size and after the last, so processes that
            transfer at the same time while serving, such as tensor-parallel ranks on
            GPUs behind one PCIe switch, also share the link while measuring. Each
            process keeps its own curve. Every process that calls it must pass the same
            ``max_depth``, ``max_size_bytes`` and ``min_size_bytes``; the call count does
            not depend on the layers. ``None`` (default) measures each process on its own.

    Returns:
        Dictionary mapping tensor size (bytes) to transfer time (ms).
    """
    # Find max layer size to determine benchmark range
    max_layer_size_bytes = 0
    for layer in layer_stats:
        layer_size = sum(tensor.size_bytes for tensor in layer.tensors)
        max_layer_size_bytes = max(max_layer_size_bytes, layer_size)

    # Determine element size dynamically from dtype
    tensor_dtype = torch.float32
    element_size = torch.ones(1, dtype=tensor_dtype).element_size()

    # Align max_size_bytes to element boundary
    max_size_bytes_aligned = (max_size_bytes // element_size) * element_size

    base_size = min(max_layer_size_bytes, max_size_bytes_aligned)
    tensor_sizes_bytes = _benchmark_sizes(base_size, element_size, max_depth, min_size_bytes)
    # Ranks with different largest layers, such as pipeline stages, measure
    # different numbers of sizes, so each pads to the count of the largest
    # possible layer and every rank calls ``sync`` equally often.
    sync_calls = len(_benchmark_sizes(max_size_bytes_aligned, element_size, max_depth, min_size_bytes)) + 2

    # Every size is a slice of one source and one destination, like offloaded
    # weights and their resident blocks. Fresh buffers per size, allocated after
    # the larger ones were freed, doubled the small-copy times on GB200.
    memory_transfers: dict[int, float] = {}
    if not tensor_sizes_bytes:
        _pad_sync(sync, sync_calls)
        return memory_transfers
    source = _source_buffer(tensor_sizes_bytes[0], tensor_dtype, pin_memory, host_pinner)
    destination: torch.Tensor | None = None
    try:
        destination = torch.empty_like(source, device=device_gpu)
        for tensor_size_bytes in tensor_sizes_bytes:
            num_elements = tensor_size_bytes // element_size
            if sync is not None:
                sync()
            memory_transfers[num_elements * element_size] = _time_copy(
                destination[:num_elements], source[:num_elements]
            )
        _pad_sync(sync, sync_calls - len(tensor_sizes_bytes))
        if diagnostics_enabled():
            largest = tensor_sizes_bytes[0]
            get_diagnostics_logger().info(
                "Host-to-device bandwidth on %s: %.1f GB/s at %s, %s",
                device_gpu,
                largest / memory_transfers[largest] / 1e6,
                _format_human_size(largest),
                "synchronized" if sync is not None else "unsynchronized",
            )
    finally:
        if host_pinner is not None:
            host_pinner.release(source)
        del source, destination
        gc.collect()
        torch._C._host_emptyCache()  # type: ignore[attr-defined, unused-ignore]  # noqa: SLF001  # private API, name varies by torch version

    return memory_transfers


def _benchmark_sizes(base_size: int, element_size: int, max_depth: int | None, min_size_bytes: int) -> list[int]:
    """Sizes to benchmark in bytes, largest first, halved from ``base_size`` and aligned to ``element_size``."""
    base_size_aligned = (base_size // element_size) * element_size
    tensor_sizes_bytes = []
    depth = 0
    while max_depth is None or depth < max_depth:
        size = (int(base_size_aligned / (2**depth)) // element_size) * element_size
        if size <= 0 or (depth > 0 and size < min_size_bytes):
            break
        tensor_sizes_bytes.append(size)
        depth += 1
    floor = (min_size_bytes // element_size) * element_size
    if tensor_sizes_bytes and floor > 0 and tensor_sizes_bytes[-1] > floor:
        # Two points closer than 1.5x make the slope below the floor timing noise.
        if tensor_sizes_bytes[-1] >= 1.5 * floor:
            tensor_sizes_bytes.append(floor)
        elif len(tensor_sizes_bytes) > 1:
            tensor_sizes_bytes[-1] = floor
    return tensor_sizes_bytes


def _pad_sync(sync: Callable[[], None] | None, calls: int) -> None:
    if sync is not None:
        for _ in range(calls):
            sync()


def _source_buffer(nbytes: int, dtype: torch.dtype, pin_memory: bool, host_pinner: HostPinner | None) -> torch.Tensor:
    """Allocate the host source: an offload block from ``host_pinner`` when pinning, else a PyTorch tensor."""
    if pin_memory and host_pinner is not None and not isinstance(host_pinner, NoOpHostPinner):
        block = host_pinner.allocate(nbytes)
        if diagnostics_enabled():
            get_diagnostics_logger().info(
                "Transfer benchmark times copies from the host block at %#x", block.data_ptr()
            )
        return block.view(dtype)
    element_size = torch.empty(0, dtype=dtype).element_size()
    return torch.rand(nbytes // element_size, dtype=dtype, device="cpu", pin_memory=pin_memory)


def _time_copy(destination: torch.Tensor, source: torch.Tensor, warmup: int = 5, iterations: int = 10) -> float:
    """Median host-to-device copy time in ms, timed like ``BenchmarkTensorProcessor``."""
    for _ in range(warmup):
        destination.copy_(source, non_blocking=True)
        torch.cuda.synchronize(destination.device)
    samples = []
    for _ in range(iterations):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        destination.copy_(source, non_blocking=True)
        end.record()
        torch.cuda.synchronize(destination.device)
        samples.append(start.elapsed_time(end))
    return float(statistics.median(samples))
