# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import mmap
from typing import TYPE_CHECKING

from flextensor import _huge_pages

if TYPE_CHECKING:
    from pathlib import Path


class TestThpHost:
    _HUGE = 512 * mmap.PAGESIZE

    @staticmethod
    def _tree(tmp_path: Path) -> _huge_pages.ThpHost:
        thp = tmp_path / "sys/kernel/mm/transparent_hugepage"
        thp.mkdir(parents=True)
        (thp / "hpage_pmd_size").write_text(f"{TestThpHost._HUGE}\n")
        (thp / "enabled").write_text("always [madvise] never\n")
        (thp / "defrag").write_text("always defer defer+madvise [madvise] never\n")
        (tmp_path / "proc/self").mkdir(parents=True)
        (tmp_path / "proc/self/status").write_text("Name:\tpython\nTHP_enabled:\t1\n")
        return _huge_pages.ThpHost(sys_root=tmp_path / "sys", proc_root=tmp_path / "proc")

    def test_reads_settings_and_huge_page_size(self, tmp_path):
        host = self._tree(tmp_path)

        assert host.huge_page_bytes() == self._HUGE
        assert host.setting("enabled") == "madvise"
        assert host.setting("defrag") == "madvise"
        assert host.disabled_for_process() is False

    def test_missing_or_unbracketed_files_read_as_unknown(self, tmp_path):
        host = self._tree(tmp_path)
        (host.thp_sysfs / "enabled").write_text("madvise\n")
        (host.thp_sysfs / "hpage_pmd_size").unlink()

        assert host.setting("enabled") is None
        assert host.setting("missing") is None
        assert host.huge_page_bytes() == 0

    def test_prctl_disabled_process_is_detected(self, tmp_path):
        host = self._tree(tmp_path)
        (tmp_path / "proc/self/status").write_text("Name:\tpython\nTHP_enabled:\t0\n")

        assert host.disabled_for_process() is True


def test_anon_huge_page_bytes_are_summed_per_range_over_overlapping_mappings():
    smaps = [
        "7f0000000000-7f0000400000 rw-p 00000000 00:00 0",
        "AnonHugePages:      4096 kB",
        "7f0000400000-7f0000800000 rw-p 00000000 00:00 0",
        "AnonHugePages:         0 kB",
        "7f0000800000-7f0000c00000 rw-p 00000000 00:00 0",
        "AnonHugePages:      2048 kB",
    ]
    ranges = [(0x7F0000000000, 0x7F0000600000), (0x7F0000400000, 0x7F0000C00000), (0x7F0001000000, 0x7F0001200000)]

    assert _huge_pages._anon_huge_page_bytes_in(smaps, ranges) == [4 << 20, 2 << 20, 0]  # noqa: SLF001


def test_small_page_chunk_seconds_times_a_fresh_chunk(monkeypatch):
    monkeypatch.setattr(_huge_pages, "_HUGE_PAGE_CHUNK_BYTES", 2 << 20)

    assert 0 < _huge_pages._small_page_chunk_seconds() < 1  # noqa: SLF001
