# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for placing pinned host memory on the GPU-local NUMA node."""

from __future__ import annotations

import logging
import mmap
import sys
import types
from pathlib import Path

import pytest
import torch

from flextensor import _numa
from flextensor._numa import HostPlacement, NumaHost

_GPU = torch.device("cuda", 0)
_ALL_CPUS = frozenset(range(8))
_NODE_1_CPUS = frozenset(range(4, 8))


def _mask_inside(placement: HostPlacement, fake_numa) -> frozenset[int]:
    with placement.first_touch():
        return fake_numa.mask


class TestWherePlacementApplies:
    def test_places_on_the_node_the_gpu_reports(self, fake_numa):
        placement = HostPlacement(_GPU)

        assert placement.applies
        assert _mask_inside(placement, fake_numa) == _NODE_1_CPUS
        assert fake_numa.mask == _ALL_CPUS

    def test_reads_cpu_lists_with_several_ranges(self, fake_numa, tmp_path):
        (tmp_path / "sys/devices/system/node/node1/cpulist").write_text("4-5,7\n")

        assert _mask_inside(HostPlacement(_GPU), fake_numa) == frozenset({4, 5, 7})

    @pytest.mark.parametrize("device", [None, torch.device("cpu")])
    def test_not_for_non_cuda_devices(self, fake_numa, device):
        assert not HostPlacement(device).applies

    @pytest.mark.parametrize("reported", ["-1", "2", "not a node"])
    def test_not_when_the_gpu_reports_no_node_with_cpus(self, fake_numa, tmp_path, reported):
        (tmp_path / "sys/bus/pci/devices/0000:01:00.0/numa_node").write_text(f"{reported}\n")

        assert not HostPlacement(_GPU).applies

    def test_not_on_a_host_with_one_node_with_cpus(self, fake_numa, tmp_path):
        (tmp_path / "sys/devices/system/node/node0/cpulist").write_text("\n")

        assert not HostPlacement(_GPU).applies

    def test_not_when_the_gpu_has_no_pci_address(self, fake_numa, tmp_path, monkeypatch):
        host = NumaHost(sys_root=tmp_path / "sys", proc_root=tmp_path / "proc", pci_address=lambda _device: None)
        monkeypatch.setattr(_numa, "NUMA_HOST", host)

        assert not HostPlacement(_GPU).applies

    def test_not_without_numa_sysfs(self):
        assert not HostPlacement(_GPU).applies

    def test_does_nothing_where_it_does_not_apply(self, fake_numa, caplog):
        placement = HostPlacement(None)
        fake_numa.map_pages(0x10000, 0x20000, {0: 16})

        with caplog.at_level(logging.DEBUG, logger=_numa.__name__):
            placement.report({0: 1 << 30}, created=[(0x10000, 0x20000)])

        assert _mask_inside(placement, fake_numa) == _ALL_CPUS
        assert not [record for record in caplog.records if record.levelno >= logging.INFO]


class TestPciAddress:
    """Where :func:`_numa._pci_address` finds a GPU's PCI address: PyTorch from 2.8 on, the driver's procfs before."""

    @staticmethod
    def _driver_gpu(proc: Path, address: str, uuid: str) -> None:
        gpu = proc / "driver/nvidia/gpus" / address
        gpu.mkdir(parents=True)
        (gpu / "information").write_text(
            f"Model: \t\t NVIDIA GPU\nGPU UUID: \t GPU-{uuid}\nBus Location: \t {address}\n"
        )

    def test_reads_the_address_pytorch_reports(self, monkeypatch, tmp_path):
        props = types.SimpleNamespace(pci_domain_id=0, pci_bus_id=0x17, pci_device_id=0, uuid="unused")
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _device: props)

        assert _numa._pci_address(_GPU, proc_root=tmp_path) == "0000:17:00.0"

    def test_looks_the_uuid_up_in_the_drivers_procfs_before_pytorch_2_8(self, monkeypatch, tmp_path):
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _device: types.SimpleNamespace(uuid="b-2"))
        self._driver_gpu(tmp_path, "0000:01:00.0", "a-1")
        self._driver_gpu(tmp_path, "0000:9D:00.0", "b-2")

        assert _numa._pci_address(_GPU, proc_root=tmp_path) == "0000:9d:00.0"

    def test_none_when_the_driver_lists_no_such_gpu(self, monkeypatch, tmp_path):
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _device: types.SimpleNamespace(uuid="b-2"))
        self._driver_gpu(tmp_path, "0000:01:00.0", "a-1")

        assert _numa._pci_address(_GPU, proc_root=tmp_path) is None
        assert _numa._pci_address(_GPU, proc_root=tmp_path / "no-procfs") is None


class TestFirstTouch:
    def test_narrows_within_the_current_mask_only(self, fake_numa):
        fake_numa.mask = frozenset({0, 1, 5})

        assert _mask_inside(HostPlacement(_GPU), fake_numa) == frozenset({5})
        assert fake_numa.mask == frozenset({0, 1, 5})

    def test_leaves_a_mask_without_node_cpus_alone(self, fake_numa):
        fake_numa.mask = frozenset({0, 1})

        assert _mask_inside(HostPlacement(_GPU), fake_numa) == frozenset({0, 1})

    def test_restores_the_mask_when_the_body_raises(self, fake_numa):
        with pytest.raises(RuntimeError, match="boom"), HostPlacement(_GPU).first_touch():
            raise RuntimeError("boom")

        assert fake_numa.mask == _ALL_CPUS

    def test_runs_the_body_when_the_os_rejects_the_mask(self, fake_numa):
        fake_numa.accept_affinity = False

        assert _mask_inside(HostPlacement(_GPU), fake_numa) == _ALL_CPUS

    def test_warns_when_the_mask_cannot_be_restored(self, fake_numa, caplog):
        with caplog.at_level(logging.WARNING, logger=_numa.__name__), HostPlacement(_GPU).first_touch():
            fake_numa.accept_affinity = False

        assert fake_numa.mask == _NODE_1_CPUS
        assert "stays on NUMA node 1's CPUs" in caplog.text


class TestBytesByNode:
    def test_counts_pages_of_mappings_inside_the_ranges(self, fake_numa):
        fake_numa.map_pages(0x10000, 0x10000 + (8 << 12), {0: 2, 1: 6})
        fake_numa.map_pages(0x90000, 0x90000 + (4 << 12), {1: 4})

        [by_node] = _numa.bytes_by_node([(0x90000, 0x90000 + (4 << 12)), (0x10000, 0x10000 + (8 << 12))])

        assert by_node == {0: 2 << 12, 1: 10 << 12}

    def test_counts_the_covered_share_of_a_mapping_that_holds_other_memory(self, fake_numa):
        fake_numa.map_pages(0x10000, 0x10000 + (8 << 12), {0: 8})

        assert _numa.bytes_by_node([(0x10000, 0x10000 + (2 << 12))]) == [{0: 2 << 12}]

    def test_scales_by_the_kernel_page_size(self, fake_numa):
        fake_numa.map_pages(0x100000, 0x100000 + (4 << 16), {1: 4}, page_kib=64)

        assert _numa.bytes_by_node([(0x100000, 0x100000 + (4 << 16))]) == [{1: 4 << 16}]

    def test_ignores_mappings_outside_the_ranges(self, fake_numa):
        fake_numa.map_pages(0x10000, 0x20000, {0: 16})

        assert _numa.bytes_by_node([(0x30000, 0x40000)]) == [{}]

    def test_counts_several_spans_in_one_mapping_and_overlapping_ranges_once(self, fake_numa):
        fake_numa.map_pages(0x10000, 0x10000 + (8 << 12), {0: 8})
        spans = [(0x10000 + (5 << 12), 0x10000 + (7 << 12)), (0x10000, 0x10000 + (2 << 12)), (0x10000, 0x11000)]

        assert _numa.bytes_by_node(spans) == [{0: 4 << 12}]

    def test_answers_each_group_from_one_read(self, fake_numa):
        fake_numa.map_pages(0x10000, 0x10000 + (4 << 12), {0: 4})
        fake_numa.map_pages(0x90000, 0x90000 + (2 << 12), {1: 2})

        groups = _numa.bytes_by_node([(0x10000, 0x10000 + (4 << 12))], [], [(0x90000, 0x90000 + (2 << 12))])

        assert groups == [{0: 4 << 12}, {}, {1: 2 << 12}]

    @pytest.mark.parametrize(
        ("name", "line"),
        [("numa_maps", "10000 default N1=many kernelpagesize_kB=4\n"), ("numa_maps", "\n"), ("maps", "\n")],
        ids=["bad count", "blank numa_maps line", "blank maps line"],
    )
    def test_empty_when_procfs_has_an_unexpected_line(self, fake_numa, tmp_path, name, line):
        fake_numa.map_pages(0x10000, 0x20000, {0: 16})
        with (tmp_path / "proc/self" / name).open("a") as procfs:
            procfs.write(line)

        assert _numa.bytes_by_node([(0x10000, 0x20000)]) == [{}]

    def test_empty_without_ranges_or_procfs(self):
        assert _numa.bytes_by_node([]) == [{}]
        assert _numa.bytes_by_node([(0x10000, 0x20000)], []) == [{}, {}]

    @pytest.mark.skipif(not Path("/proc/self/numa_maps").exists(), reason="kernel has no NUMA support")
    def test_counts_real_resident_pages(self):
        nbytes = 64 * mmap.PAGESIZE
        # A shared mapping never merges with a neighbouring private one, so numa_maps counts it on its own.
        mapping = mmap.mmap(-1, nbytes, flags=mmap.MAP_SHARED | mmap.MAP_ANONYMOUS)
        block = torch.frombuffer(memoryview(mapping), dtype=torch.uint8)
        block.fill_(1)

        [by_node] = NumaHost().bytes_by_node([(block.data_ptr(), block.data_ptr() + nbytes)])

        assert sum(by_node.values()) == nbytes


def _fresh_shared_block(pages: int) -> torch.Tensor:
    # A shared mapping stays a mapping of its own, so numa_maps counts exactly it.
    mapping = mmap.mmap(-1, pages * mmap.PAGESIZE, flags=mmap.MAP_SHARED | mmap.MAP_ANONYMOUS)
    return torch.frombuffer(memoryview(mapping), dtype=torch.uint8)


def _resident_bytes(block: torch.Tensor) -> int:
    [by_node] = NumaHost().bytes_by_node([(block.data_ptr(), block.data_ptr() + block.numel())])
    return sum(by_node.values())


@pytest.mark.skipif(not Path("/proc/self/numa_maps").exists(), reason="kernel has no NUMA support")
class TestFaultIn:
    @pytest.mark.parametrize("populate", [True, False], ids=["madvise", "byte-rewrite fallback"])
    def test_faults_every_page_in_and_keeps_bytes(self, fake_numa, monkeypatch, populate):
        if not populate:
            monkeypatch.setattr(_numa, "_MADV_POPULATE_WRITE", -1)  # rejected advice, as on kernels before 5.14
        block = _fresh_shared_block(64)
        block[:3] = torch.tensor([7, 8, 9], dtype=torch.uint8)
        start = block.data_ptr()
        assert _resident_bytes(block) == mmap.PAGESIZE  # only the page just written

        HostPlacement(_GPU).fault_in(start, start + block.numel())

        assert _resident_bytes(block) == block.numel()
        assert block[:3].tolist() == [7, 8, 9] and int(block[3:].count_nonzero()) == 0

    def test_faults_in_on_the_node_cpus(self, fake_numa, monkeypatch):
        masks = []
        fault_in = _numa._fault_in
        monkeypatch.setattr(_numa, "_fault_in", lambda start, end: masks.append(fake_numa.mask) or fault_in(start, end))
        block = _fresh_shared_block(2)

        HostPlacement(_GPU).fault_in(block.data_ptr(), block.data_ptr() + block.numel())

        assert masks == [_NODE_1_CPUS] and fake_numa.mask == _ALL_CPUS

    def test_leaves_pages_to_the_writer_where_placement_does_not_apply(self, fake_numa):
        block = _fresh_shared_block(16)
        start = block.data_ptr()

        HostPlacement(None).fault_in(start, start + block.numel())

        [by_node] = NumaHost().bytes_by_node([(start, start + block.numel())])
        assert not by_node


class TestReport:
    def test_warns_with_the_fix_when_most_memory_is_remote(self, fake_numa, caplog):
        with caplog.at_level(logging.INFO, logger=_numa.__name__):
            HostPlacement(_GPU).report({0: 3 << 30, 1: 1 << 30})

        [record] = caplog.records
        assert record.levelno == logging.WARNING
        message = record.getMessage()
        assert "75% remote host memory" in message
        assert "3.0 GiB on NUMA node 0, 1.0 GiB on NUMA node 1" in message
        assert "'numactl --cpunodebind=1 <command>'" in message
        assert "'vllm serve --numa-bind'" in message
        assert "'taskset -c 4-7 <command>'" in message

    def test_names_every_cpu_range_of_the_node(self, fake_numa, tmp_path, caplog):
        (tmp_path / "sys/devices/system/node/node1/cpulist").write_text("4-6,9,12-13\n")

        with caplog.at_level(logging.WARNING, logger=_numa.__name__):
            HostPlacement(_GPU).report({0: 1 << 30})

        assert "'taskset -c 4-6,9,12-13 <command>'" in caplog.text

    @pytest.mark.parametrize("remote", [0, 1 << 20])
    def test_reports_local_memory_at_info(self, fake_numa, caplog, remote):
        with caplog.at_level(logging.INFO, logger=_numa.__name__):
            HostPlacement(_GPU).report({0: remote, 1: 1 << 30})

        [record] = caplog.records
        assert record.levelno == logging.INFO
        assert "GPU-local NUMA node is 1" in record.getMessage()

    def test_silent_without_pinned_memory(self, fake_numa, caplog):
        with caplog.at_level(logging.DEBUG, logger=_numa.__name__):
            HostPlacement(_GPU).report({})

        assert not [record for record in caplog.records if record.levelno >= logging.INFO]

    def test_counts_created_segments_as_placed_and_reports_attached_ones_apart(self, fake_numa, caplog):
        fake_numa.map_pages(0x10000, 0x10000 + (3 << 12), {0: 3})
        fake_numa.map_pages(0x90000, 0x90000 + (4 << 12), {0: 4})

        with caplog.at_level(logging.INFO, logger=_numa.__name__):
            HostPlacement(_GPU).report(
                {1: 1 << 12}, created=[(0x10000, 0x10000 + (3 << 12))], attached=[(0x90000, 0x90000 + (4 << 12))]
            )

        placed, attached = caplog.records
        assert placed.levelno == logging.WARNING and "75% remote host memory" in placed.getMessage()
        assert attached.levelno == logging.INFO
        assert "100% remote host memory" in attached.getMessage()
        assert "creating process placed these segments" in attached.getMessage()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="per-thread CPU affinity is Linux-only")
def test_first_touch_moves_the_real_thread_and_back(tmp_path, monkeypatch):
    """Two fake NUMA nodes over this machine's CPUs, so the real thread's mask is narrowed and restored."""
    mask = NumaHost().affinity()
    if mask is None or len(mask) < 2:
        pytest.skip("needs at least two CPUs")
    first, rest = min(mask), sorted(mask - {min(mask)})
    for node, cpus in {0: str(first), 1: ",".join(map(str, rest))}.items():
        (tmp_path / f"devices/system/node/node{node}").mkdir(parents=True)
        (tmp_path / f"devices/system/node/node{node}/cpulist").write_text(cpus)
    (tmp_path / "bus/pci/devices/0000:01:00.0").mkdir(parents=True)
    (tmp_path / "bus/pci/devices/0000:01:00.0/numa_node").write_text("0")
    monkeypatch.setattr(_numa, "NUMA_HOST", NumaHost(sys_root=tmp_path, pci_address=lambda _device: "0000:01:00.0"))

    with HostPlacement(_GPU).first_touch():
        inside = _numa.NUMA_HOST.affinity()

    assert inside == frozenset({first})
    assert _numa.NUMA_HOST.affinity() == mask
