# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for format_memory_transfer_table and the benchmarked sizes."""

import itertools
import logging
import math
from types import SimpleNamespace

import pytest
import torch

from flextensor import _huge_pages, host_pinning, memory_transfer_benchmark
from flextensor._logging import ensure_diagnostics_visible, get_diagnostics_logger
from flextensor.collectors import LayerStatistics, TensorStatistics
from flextensor.host_pinning import HostPinner, HostPinRegistry
from flextensor.memory_transfer_benchmark import benchmark_memory_transfers, format_memory_transfer_table

_MIB = 1 << 20


def _benchmark(
    monkeypatch: pytest.MonkeyPatch, layer_bytes: int, **kwargs: int | None
) -> tuple[dict[int, float], list[tuple[torch.Tensor, torch.Tensor]]]:
    copies: list[tuple[torch.Tensor, torch.Tensor]] = []

    def fake_time_copy(destination: torch.Tensor, source: torch.Tensor) -> float:
        copies.append((destination, source))
        return source.numel() * source.element_size() / _MIB

    monkeypatch.setattr(memory_transfer_benchmark, "_time_copy", fake_time_copy)
    layer = LayerStatistics(
        label="l0",
        tensors=[TensorStatistics(tensor_id=0, name="w", size_bytes=layer_bytes, load_time_ms=0.0)],
        duration=1.0,
    )
    stats = benchmark_memory_transfers([layer], torch.device("cpu"), pin_memory=False, **kwargs)
    return stats, copies


def _benchmarked_sizes(monkeypatch: pytest.MonkeyPatch, layer_bytes: int, **kwargs: int | None) -> list[int]:
    return sorted(_benchmark(monkeypatch, layer_bytes, **kwargs)[0], reverse=True)


class TestBenchmarkedSizes:
    """Which sizes benchmark_memory_transfers measures."""

    def test_halves_down_to_4_kib_by_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        assert _benchmarked_sizes(monkeypatch, 32 * 1024) == [s * 1024 for s in (32, 16, 8, 4)]

    def test_halves_down_to_the_floor(self, monkeypatch: pytest.MonkeyPatch) -> None:
        sizes = _benchmarked_sizes(monkeypatch, 32 * _MIB, min_size_bytes=_MIB)
        assert sizes == [s * _MIB for s in (32, 16, 8, 4, 2, 1)]

    def test_floor_is_added_when_halving_skips_it(self, monkeypatch: pytest.MonkeyPatch) -> None:
        assert _benchmarked_sizes(monkeypatch, 3 * _MIB, min_size_bytes=_MIB) == [3 * _MIB, 3 * _MIB // 2, _MIB]

    def test_max_depth_caps_the_halving_and_keeps_the_floor(self, monkeypatch: pytest.MonkeyPatch) -> None:
        sizes = _benchmarked_sizes(monkeypatch, 32 * _MIB, max_depth=4, min_size_bytes=_MIB)
        assert sizes == [s * _MIB for s in (32, 16, 8, 4, 1)]

    def test_halved_size_just_above_the_floor_is_replaced_by_it(self, monkeypatch: pytest.MonkeyPatch) -> None:
        sizes = _benchmarked_sizes(monkeypatch, 16 * _MIB + 8 * 1024, min_size_bytes=_MIB)
        assert sizes[-1] == _MIB
        assert all(larger >= 1.5 * smaller for larger, smaller in itertools.pairwise(sizes))

    def test_layer_below_the_floor_keeps_one_point(self, monkeypatch: pytest.MonkeyPatch) -> None:
        assert _benchmarked_sizes(monkeypatch, _MIB // 2, min_size_bytes=_MIB) == [_MIB // 2]

    def test_every_size_slices_one_source_and_destination(self, monkeypatch: pytest.MonkeyPatch) -> None:
        stats, copies = _benchmark(monkeypatch, 8 * _MIB, max_depth=3, min_size_bytes=_MIB)
        assert len(copies) == len(stats) == 4
        assert len({source.untyped_storage().data_ptr() for _, source in copies}) == 1
        assert len({destination.untyped_storage().data_ptr() for destination, _ in copies}) == 1
        assert stats == {s * _MIB: float(s) for s in (8, 4, 2, 1)}

    @pytest.mark.skipif(
        _huge_pages.THP_HOST.huge_page_bytes() == 0, reason="kernel has no transparent huge page support"
    )
    @pytest.mark.parametrize("registry_kwarg", ["registry", "block_registry"])
    def test_pinned_source_is_an_offload_block_released_afterwards(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, registry_kwarg: str
    ) -> None:
        registered: dict[int, int] = {}
        cudart = SimpleNamespace(
            cudaHostRegister=lambda ptr, size, _flags: registered.__setitem__(ptr, size) or 0,
            cudaHostUnregister=lambda ptr: registered.pop(ptr) and 0,
        )
        monkeypatch.setattr(host_pinning, "_probe_cudart", lambda: cudart)
        registry = HostPinRegistry()
        pinner = HostPinner(**{registry_kwarg: registry})
        sources: list[int] = []

        def fake_time_copy(_destination: torch.Tensor, source: torch.Tensor) -> float:
            sources.append(source.data_ptr())
            assert registered == {source.data_ptr(): 8 * _MIB}
            return 1.0

        monkeypatch.setattr(memory_transfer_benchmark, "_time_copy", fake_time_copy)
        layer = LayerStatistics(
            label="l0",
            tensors=[TensorStatistics(tensor_id=0, name="w", size_bytes=8 * _MIB, load_time_ms=0.0)],
            duration=1.0,
        )

        ensure_diagnostics_visible()
        with caplog.at_level(logging.INFO, logger=get_diagnostics_logger().name):
            benchmark_memory_transfers([layer], torch.device("cpu"), host_pinner=pinner)

        assert sources
        assert sources[0] % _huge_pages.THP_HOST.huge_page_bytes() == 0
        assert registered == {}
        assert len(registry) == 0
        named = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Transfer benchmark")]
        assert named == [f"Transfer benchmark times copies from the host block at {sources[0]:#x}"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA support")
def test_time_copy_copies_pinned_host_to_gpu_and_returns_duration() -> None:
    source = torch.rand(_MIB // 4, pin_memory=True)
    destination = torch.empty_like(source, device=torch.device("cuda"))

    duration = memory_transfer_benchmark._time_copy(destination, source)

    assert torch.equal(destination.cpu(), source)
    assert math.isfinite(duration)
    assert duration > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA support")
def test_source_is_pinned_cpu_under_cuda_default_device(monkeypatch: pytest.MonkeyPatch) -> None:
    sources: list[torch.Tensor] = []
    time_copy = memory_transfer_benchmark._time_copy

    def spy_time_copy(destination: torch.Tensor, source: torch.Tensor) -> float:
        sources.append(source)
        return time_copy(destination, source)

    monkeypatch.setattr(memory_transfer_benchmark, "_time_copy", spy_time_copy)
    layer = LayerStatistics(
        label="l0",
        tensors=[TensorStatistics(tensor_id=0, name="w", size_bytes=2 * _MIB, load_time_ms=0.0)],
        duration=1.0,
    )

    with torch.device("cuda"):
        stats = benchmark_memory_transfers([layer], torch.device("cuda"), pin_memory=True, min_size_bytes=_MIB)

    assert len(stats) == len(sources) == 2
    for source in sources:
        assert source.device.type == "cpu"
        assert source.is_pinned()


class TestFormatMemoryTransferTable:
    """Tests for format_memory_transfer_table()."""

    def test_empty_dict_returns_message(self):
        """Empty stats dict produces a 'no data' message."""
        result = format_memory_transfer_table({})
        assert result == "No memory transfer statistics available."

    def test_single_entry(self):
        """Single entry renders correctly with bandwidth."""
        # 1 MiB in 1.0 ms → bandwidth = 1048576 / (0.001) / 1e9 ≈ 1.049 GB/s
        result = format_memory_transfer_table({1048576: 1.0})
        assert "1048576" in result
        assert "1.0 MiB" in result
        assert "1.000" in result  # transfer time
        assert "1.049" in result  # bandwidth GB/s

    def test_multiple_entries_sorted_by_size(self):
        """Multiple entries are sorted by tensor size ascending."""
        stats = {4096: 0.01, 1024: 0.005, 1048576: 0.5}
        result = format_memory_transfer_table(stats)
        lines = result.split("\n")
        # Find data rows (skip header/separator lines)
        data_rows = [
            line
            for line in lines
            if line.strip()
            and not line.startswith("=")
            and not line.startswith("-")
            and "Size" not in line
            and "Memory" not in line
        ]
        # First data row should be 1024, last should be 1048576
        assert "1024" in data_rows[0]
        assert "1048576" in data_rows[-1]

    def test_table_has_header_and_footer(self):
        """Table has = header/footer lines matching existing diagnostic style."""
        result = format_memory_transfer_table({1024: 0.01})
        lines = result.split("\n")
        assert lines[0].startswith("=")
        assert lines[-1].startswith("=")

    def test_human_readable_sizes(self):
        """Sizes are formatted in human-readable units."""
        stats = {512: 0.01, 1024: 0.01, 1048576: 0.5, 1073741824: 50.0}
        result = format_memory_transfer_table(stats)
        assert "512 B" in result
        assert "1.0 KiB" in result
        assert "1.0 MiB" in result
        assert "1.0 GiB" in result
