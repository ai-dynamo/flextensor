# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from flextensor import _huge_pages

if TYPE_CHECKING:
    from pathlib import Path


class TestThpHost:
    _HUGE = 2 << 20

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

    def test_huge_pages_above_2_mib_read_as_none(self, tmp_path):
        """Kernels with 16 or 64 KiB base pages have 32 or 512 MiB huge pages."""
        host = self._tree(tmp_path)
        (host.thp_sysfs / "hpage_pmd_size").write_text(f"{512 << 20}\n")

        assert host.huge_page_bytes() == 0

    def test_prctl_disabled_process_is_detected(self, tmp_path):
        host = self._tree(tmp_path)
        (tmp_path / "proc/self/status").write_text("Name:\tpython\nTHP_enabled:\t0\n")

        assert host.disabled_for_process() is True


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        pytest.param(0x7F0000000000, 0x7F0000600000, 4 << 20, id="first-two-mappings"),
        pytest.param(0x7F0000400000, 0x7F0000C00000, 2 << 20, id="last-two-mappings"),
        pytest.param(0x7F0001000000, 0x7F0001200000, 0, id="unmapped"),
    ],
)
def test_anon_huge_page_bytes_sum_every_overlapping_mapping(start, end, expected):
    smaps = [
        "7f0000000000-7f0000400000 rw-p 00000000 00:00 0",
        "AnonHugePages:      4096 kB",
        "7f0000400000-7f0000800000 rw-p 00000000 00:00 0",
        "AnonHugePages:         0 kB",
        "7f0000800000-7f0000c00000 rw-p 00000000 00:00 0",
        "AnonHugePages:      2048 kB",
    ]

    assert _huge_pages._anon_huge_page_bytes_in(smaps, start, end) == expected  # noqa: SLF001


def test_small_page_chunk_seconds_times_a_fresh_chunk(monkeypatch):
    monkeypatch.setattr(_huge_pages, "_HUGE_PAGE_CHUNK_BYTES", 2 << 20)

    assert 0 < _huge_pages._small_page_chunk_seconds() < 1  # noqa: SLF001


@pytest.mark.parametrize(
    ("small_ms", "huge_ms", "faster"),
    [
        pytest.param([12.3] * 5, [8.1] * 5, True, id="1.5x-every-round"),
        pytest.param([11.0, 11.0, 11.0, 9.0, 9.0], [10.0] * 5, False, id="median-1.10-with-a-slower-round"),
        pytest.param([11.0, 11.0, 11.0, 10.1, 10.1], [10.0] * 5, True, id="median-1.10-every-round-faster"),
        pytest.param([10.9] * 5, [10.0] * 5, False, id="median-below-1.10"),
        pytest.param([10.0] * 5, [10.0] * 5, False, id="no-gain"),
        pytest.param([15.0, 15.0, 15.0, 15.0, 10.0], [10.0] * 5, False, id="one-round-tied"),
    ],
)
def test_huge_pages_count_as_faster_only_beyond_noise(small_ms, huge_ms, faster):
    assert _huge_pages.huge_pages_copy_faster(small_ms, huge_ms) is faster
