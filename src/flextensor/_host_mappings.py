# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Anonymous mappings that back host blocks and pinned copies, before ``cudaHostRegister`` pins them."""

from __future__ import annotations

import contextlib
import mmap
from typing import Protocol, runtime_checkable


@runtime_checkable
class HostMappings(Protocol):
    def map(self, nbytes: int, *, merge: bool = False) -> tuple[mmap.mmap, memoryview]:
        """Map ``nbytes`` of zeroed memory; return the mapping and the view of its ``nbytes`` bytes.

        Call it inside :meth:`flextensor._numa.HostPlacement.first_touch`: an implementation may fault the pages in on
        the calling thread. With ``merge``, it may share kernel mappings with its neighbours, which
        ``vm.max_map_count`` caps.
        """
        ...


class SmallPageMappings:
    def map(self, nbytes: int, *, merge: bool = False) -> tuple[mmap.mmap, memoryview]:
        # Without merge, an untouched page with other flags on each side keeps the memory in kernel mappings of its
        # own, so /proc/self/numa_maps counts exactly its pages (see HostPinner.host_memory_by_node).
        padding = 0 if merge else mmap.PAGESIZE
        mapping = mmap.mmap(-1, nbytes + 2 * padding, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        if hasattr(mmap, "MADV_DONTDUMP"):
            mapping.madvise(mmap.MADV_DONTDUMP, padding, nbytes)
        # With THP enabled=always, unadvised memory would get huge pages too, and with defrag=always would compact
        # synchronously. Kernels without THP reject the advice.
        if hasattr(mmap, "MADV_NOHUGEPAGE"):
            with contextlib.suppress(OSError):
                mapping.madvise(mmap.MADV_NOHUGEPAGE, padding, nbytes)
        return mapping, memoryview(mapping)[padding : padding + nbytes]
