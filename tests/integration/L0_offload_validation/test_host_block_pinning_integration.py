# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host blocks in both pinning modes: page backing as the huge-page probe decided, correct outputs, and copy speed.

Bandwidth depends on the bus, so the speed check is relative: a host block must copy at least as fast as PyTorch's
pinned memory.
"""

import statistics
import uuid
from pathlib import Path

import pytest
import torch

from flextensor import _huge_pages, get_offload_manager
from flextensor.allocation_block import AllocationBlock
from tests.integration._compile_helpers import (
    make_offload_config,
    make_simple_model,
    run_offload_lifecycle,
    tensor_checksum,
)

pytestmark = pytest.mark.gpu_vram_24g

DISCOVERY_ITERS = 1
PROFILING_ITERS = 3
FEEDBACK_ITERS = 2
MODULE_PATTERNS = ["input_projection", "layers.*", "output_projection"]
SEED = 42
DIM = 1024
HUGE_PAGE = _huge_pages.THP_HOST.huge_page_bytes()
# Medians of repeated copies; the margin absorbs runner noise, not a real slowdown.
COPY_TIME_MARGIN = 1.1


def _model(device: torch.device) -> torch.nn.Module:
    return make_simple_model(
        num_layers=4, dim=DIM, inter_dim=4096, num_experts=2, dtype=torch.bfloat16, device=device, seed=SEED
    )


def _thp_enabled() -> bool:
    try:
        return "[never]" not in Path("/sys/kernel/mm/transparent_hugepage/enabled").read_text()
    except OSError:
        return False


def _thp_fault_fallbacks() -> int:
    for line in Path("/proc/vmstat").read_text().splitlines():
        name, value = line.split()
        if name == "thp_fault_fallback":
            return int(value)
    return 0


def _median_copy_ms(source: torch.Tensor, destination: torch.Tensor) -> float:
    for _ in range(3):
        destination.copy_(source, non_blocking=True)
    torch.cuda.synchronize()
    samples = []
    for _ in range(10):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        destination.copy_(source, non_blocking=True)
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end))
    return statistics.median(samples)


@pytest.mark.skipif(HUGE_PAGE == 0, reason="kernel has no transparent huge page support")
@pytest.mark.parametrize("transfer_mode", ["allocation_block_transfer", "raw_block_transfer"])
@pytest.mark.parametrize("pinned_memory_mode", ["torch", "host_register"])
def test_host_blocks_follow_the_probe_and_copy_at_least_as_fast(transfer_mode: str, pinned_memory_mode: str) -> None:
    x = torch.randn(1, 128, DIM, device="cuda", dtype=torch.bfloat16)
    model_gpu = _model(torch.device("cuda"))
    with torch.no_grad():
        baseline = x
        for _ in range(FEEDBACK_ITERS):
            baseline = model_gpu(baseline)
    del model_gpu

    fallbacks = _thp_fault_fallbacks()
    om = get_offload_manager(f"test_host_blocks_{uuid.uuid4().hex[:8]}")
    config = make_offload_config(
        discovery_iters=DISCOVERY_ITERS,
        profiling_iters=PROFILING_ITERS,
        feedback_iters=FEEDBACK_ITERS,
        module_patterns=MODULE_PATTERNS,
        transfer_mode=transfer_mode,
    ).model_copy(update={"pinned_memory_mode": pinned_memory_mode})
    released = False
    try:
        proxy = om.offload(_model(torch.device("cpu")), config)
        *_, result = run_offload_lifecycle(
            proxy,
            x,
            discovery_iters=DISCOVERY_ITERS,
            profiling_iters=PROFILING_ITERS,
            feedback_iters=FEEDBACK_ITERS,
        )
        assert tensor_checksum(result) == tensor_checksum(baseline)

        tensor_manager = om.get_tensor_manager()
        pinner = tensor_manager.host_pinner
        cpu_blocks = tensor_manager.tensor_layer_loader.allocation_controller.block_map_cpu.values()
        blocks = [b.block if isinstance(b, AllocationBlock) else b for b in cpu_blocks]
        huge_blocks = [b for b in blocks if b is not None and b.numel() * b.element_size() >= HUGE_PAGE]
        assert huge_blocks, "the model must produce host blocks of at least one huge page"
        use_huge_pages = _huge_pages._use_huge_pages  # noqa: SLF001
        assert use_huge_pages is not None, "the first host block of a huge page must run the probe"
        for block in huge_blocks:
            assert pinner.is_pinned(block)
            start, nbytes = block.data_ptr(), block.numel() * block.element_size()
            on_huge_pages = _huge_pages.anon_huge_page_bytes(start, start + nbytes)
            if not use_huge_pages:
                assert on_huge_pages == 0
                continue
            if pinner._mappings._stopped:  # noqa: SLF001
                continue
            assert start % HUGE_PAGE == 0
            if _thp_enabled() and _thp_fault_fallbacks() == fallbacks:
                assert on_huge_pages >= nbytes // HUGE_PAGE * HUGE_PAGE // 2

        largest = max(huge_blocks, key=lambda b: b.numel() * b.element_size()).view(torch.uint8).view(-1)
        torch_pinned = torch.ones(largest.numel(), dtype=torch.uint8, pin_memory=True)
        destination = torch.empty(largest.numel(), dtype=torch.uint8, device="cuda")
        block_ms = _median_copy_ms(largest, destination)
        torch_ms = _median_copy_ms(torch_pinned, destination)
        assert block_ms <= torch_ms * COPY_TIME_MARGIN, (block_ms, torch_ms)
        del largest, torch_pinned, destination, blocks, huge_blocks

        om.release()
        released = True
        if pinner.registry is not None:
            assert len(pinner.registry) == 0
    finally:
        if not released:
            om.release()


@pytest.mark.skipif(not 0 < HUGE_PAGE <= 2 << 20, reason="needs transparent huge pages of at most 2 MiB")
def test_probe_times_copies_from_pinned_small_pages_as_fast_as_pytorchs_pinned_memory() -> None:
    """Pageable memory copies slower than pinned memory, so the probe's small-page buffer must be registered."""
    small_ms, huge_ms, _huge_share = _huge_pages._measure(torch.device("cuda"))  # noqa: SLF001

    assert len(small_ms) == len(huge_ms) == _huge_pages._PROBE_ROUNDS  # noqa: SLF001
    torch_pinned = torch.ones(_huge_pages._PROBE_BYTES, dtype=torch.uint8, pin_memory=True)  # noqa: SLF001
    destination = torch.empty_like(torch_pinned, device="cuda")
    assert statistics.median(small_ms) <= _median_copy_ms(torch_pinned, destination) * COPY_TIME_MARGIN
