# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import mmap
from pathlib import Path

import pytest
import torch

from flextensor._host_mappings import SmallPageMappings

pytestmark = pytest.mark.skipif(not Path("/proc/self/smaps").exists(), reason="needs /proc/self/smaps")


def _vm_flags(addr: int) -> list[str]:
    inside = False
    for line in Path("/proc/self/smaps").read_text().splitlines():
        first = line.split()[0]
        if "-" in first and not first.endswith(":"):
            lo, hi = (int(x, 16) for x in first.split("-"))
            inside = lo <= addr < hi
        elif inside and first == "VmFlags:":
            return line.split()[1:]
    raise AssertionError(f"{addr:#x} is not mapped")


@pytest.mark.parametrize("merge", [False, True])
def test_small_page_mapping_is_zeroed_kept_from_core_dumps_and_never_advised_for_huge_pages(merge):
    nbytes = 3 * (2 << 20) + 17

    mapping, view = SmallPageMappings().map(nbytes, merge=merge)
    block = torch.frombuffer(view, dtype=torch.uint8)

    assert block.numel() == nbytes
    assert block.data_ptr() % mmap.PAGESIZE == 0
    assert int(block.count_nonzero()) == 0
    flags = _vm_flags(block.data_ptr())
    assert "dd" in flags
    assert "hg" not in flags
    if Path("/sys/kernel/mm/transparent_hugepage").exists():
        assert "nh" in flags
    del block, view
    mapping.close()


def _kernel_mapping(addr: int) -> str:
    for line in Path("/proc/self/maps").read_text().splitlines():
        lo, hi = (int(x, 16) for x in line.split()[0].split("-"))
        if lo <= addr < hi:
            return line.split()[0]
    raise AssertionError(f"{addr:#x} is not mapped")


def test_unmerged_mappings_keep_kernel_mappings_of_their_own():
    """Merged copies carry the blocks' flags, so a block padded on one side only would merge with the copy mapped
    next to its other side. Copies may share kernel mappings with each other.
    """
    blocks, copies = [], []
    for _ in range(8):
        blocks.append(SmallPageMappings().map(4 << 20))
        copies.append(SmallPageMappings().map(1 << 20, merge=True))
    block_mappings, copy_mappings = (
        [_kernel_mapping(torch.frombuffer(view, dtype=torch.uint8).data_ptr()) for _mapping, view in group]
        for group in (blocks, copies)
    )

    assert len(set(block_mappings)) == len(blocks)
    assert not set(block_mappings) & set(copy_mappings)
