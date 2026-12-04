# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for format_memory_transfer_table and the benchmarked sizes."""

import itertools
import logging
import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from flextensor import host_pinning, memory_transfer_benchmark, tensor_manager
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
        assert registered == {}
        assert len(registry) == 0
        named = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Transfer benchmark")]
        assert named == [f"Transfer benchmark times copies from the host block at {sources[0]:#x}"]


class TestBenchmarkSync:
    """How benchmark_memory_transfers calls its barrier."""

    def _events(self, monkeypatch: pytest.MonkeyPatch, layer_bytes: int) -> list[str]:
        events: list[str] = []

        def fake_time_copy(_destination: torch.Tensor, source: torch.Tensor) -> float:
            events.append(f"copy {source.numel() * source.element_size()}")
            return 1.0

        monkeypatch.setattr(memory_transfer_benchmark, "_time_copy", fake_time_copy)
        layer = LayerStatistics(
            label="l0",
            tensors=[TensorStatistics(tensor_id=0, name="w", size_bytes=layer_bytes, load_time_ms=0.0)],
            duration=1.0,
        )
        benchmark_memory_transfers(
            [layer],
            torch.device("cpu"),
            pin_memory=False,
            max_size_bytes=8 * _MIB,
            min_size_bytes=_MIB,
            sync=lambda: events.append("sync"),
        )
        return events

    def test_barrier_precedes_every_size_and_pads_to_the_largest_possible_layer(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        events = self._events(monkeypatch, 2 * _MIB)
        assert events == ["sync", f"copy {2 * _MIB}", "sync", f"copy {_MIB}"] + ["sync"] * 4

    @pytest.mark.parametrize("layer_bytes", [0, 3 * _MIB, 8 * _MIB, 64 * _MIB])
    def test_call_count_does_not_depend_on_the_layers(self, monkeypatch: pytest.MonkeyPatch, layer_bytes: int) -> None:
        events = self._events(monkeypatch, layer_bytes)
        assert events.count("sync") == 6
        assert events[-1] == "sync"

    def test_tensor_manager_benchmarks_with_its_configured_barrier(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def barrier() -> None:
            pass

        calls: list[dict[str, object]] = []
        monkeypatch.setattr(
            tensor_manager, "benchmark_memory_transfers", lambda *_args, **kwargs: calls.append(kwargs) or {}
        )
        manager = object.__new__(tensor_manager.TensorManager)
        manager.tensor_manager_load_strategy = Mock()
        manager.stats = []
        manager.device_gpu = torch.device("cpu")
        manager.host_pinner = None
        manager.transfer_benchmark_sync = barrier

        manager._get_memory_transfer_stats()

        assert [call["sync"] for call in calls] == [barrier]

    def test_off_and_single_process_do_not_synchronize(self) -> None:
        assert memory_transfer_benchmark.resolve_transfer_sync("off", torch.device("cpu")) is None
        assert memory_transfer_benchmark.resolve_transfer_sync("all_ranks", torch.device("cpu")) is None

    def test_callable_is_used_as_is(self) -> None:
        def barrier() -> None:
            pass

        assert memory_transfer_benchmark.resolve_transfer_sync(barrier, torch.device("cpu")) is barrier

    @staticmethod
    def _fake_group(
        monkeypatch: pytest.MonkeyPatch, *, cpu_backend: bool, timeout: bool = False
    ) -> list[tuple[str, dict[str, object]]]:
        calls: list[tuple[str, dict[str, object]]] = []
        dist = memory_transfer_benchmark.dist

        def all_reduce(tensor: torch.Tensor, **kwargs: object) -> None:
            calls.append((f"all_reduce {tensor.device}", kwargs))
            if timeout:
                raise RuntimeError("Timed out waiting 1800000ms for recv operation to complete")

        monkeypatch.setattr(dist, "is_initialized", lambda: True)
        monkeypatch.setattr(dist, "get_world_size", lambda group=None: 4)
        monkeypatch.setattr(memory_transfer_benchmark, "_has_cpu_backend", lambda _group: cpu_backend)
        monkeypatch.setattr(dist, "barrier", lambda **kwargs: calls.append(("barrier", kwargs)))
        monkeypatch.setattr(dist, "all_reduce", all_reduce)
        return calls

    def test_auto_without_a_group_does_not_synchronize(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls = self._fake_group(monkeypatch, cpu_backend=True)

        assert memory_transfer_benchmark.resolve_transfer_sync("auto", torch.device("cuda", 2)) is None
        assert calls == []

    def test_all_ranks_synchronizes_on_the_cpu_backend_of_the_default_group(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = self._fake_group(monkeypatch, cpu_backend=True)
        group = Mock(spec=torch.distributed.ProcessGroup)

        sync = memory_transfer_benchmark.resolve_transfer_sync("all_ranks", torch.device("cuda", 2), group=group)
        assert memory_transfer_benchmark.resolve_transfer_sync("off", torch.device("cuda", 2), group=group) is None
        assert sync is not None
        sync()

        assert calls == [("all_reduce cpu", {"group": None})]

    def test_cpu_barrier_timeout_names_the_setting(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._fake_group(monkeypatch, cpu_backend=True, timeout=True)
        sync = memory_transfer_benchmark.resolve_transfer_sync("all_ranks", torch.device("cuda", 2))
        assert sync is not None

        with pytest.raises(RuntimeError, match="FT_TRANSFER_BENCHMARK_SYNC=off") as raised:
            sync()

        assert "4 ranks of the default process group" in str(raised.value)
        assert "Timed out waiting" in str(raised.value)
        assert isinstance(raised.value.__cause__, RuntimeError)

    def test_nccl_only_group_falls_back_to_a_device_barrier_and_warns(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        calls = self._fake_group(monkeypatch, cpu_backend=False)

        sync = memory_transfer_benchmark.resolve_transfer_sync("all_ranks", torch.device("cuda", 2))
        assert sync is not None
        sync()

        assert calls == [("barrier", {"group": None, "device_ids": [2]})]
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert "FT_TRANSFER_BENCHMARK_SYNC=off" in warnings[0].getMessage()
        assert "NCCL timeout" in warnings[0].getMessage()

    def test_explicit_group_is_synchronized_and_named(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls = self._fake_group(monkeypatch, cpu_backend=True, timeout=True)
        group = Mock(spec=torch.distributed.ProcessGroup)

        sync = memory_transfer_benchmark.resolve_transfer_sync(
            "auto", torch.device("cuda", 0), group=group, group_name="the tensor-parallel group"
        )
        assert sync is not None
        with pytest.raises(RuntimeError, match="4 ranks of the tensor-parallel group"):
            sync()

        assert calls == [("all_reduce cpu", {"group": group})]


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
