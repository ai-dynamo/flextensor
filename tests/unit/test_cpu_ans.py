# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only admission, descriptors and sole-backing lifecycle contracts."""

from __future__ import annotations

import copy
import gc
import hashlib
import json
import os
import subprocess  # noqa: S404 - fresh-interpreter optional-import regression.
import sys
from importlib.metadata import PackageNotFoundError
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest
import torch
from beartype.roar import BeartypeCallHintParamViolation
from pydantic import ValidationError
from torch.multiprocessing.reductions import StorageWeakRef

from flextensor.collectors import LayerStatistics, TensorStatistics
from flextensor.compression import nvcomp_ans, runtime
from flextensor.compression.binding import AnsDecodeBinding, AnsEncodeBinding, ByteRange, validate_ranges
from flextensor.compression.codec import (
    CHUNK_BYTES,
    AnsMetadata,
    Decoder,
    EncodedBlock,
    decode_batches,
    validate_capacity,
)
from flextensor.compression.nvcomp_ans import Alignment, AnsLibrary, AnsRequirements, NvcompError
from flextensor.compression.runtime import AnsMemoryError, CpuAnsTransfer, TensorLayout, is_winner
from flextensor.config import OffloadConfig, load_config_from_env
from flextensor.host_pinning import HostPinner, HostPinRegistry, NoOpHostPinner
from flextensor.loaders import (
    AllocationBlockController,
    PreallocatedBatchTransferTensorLoader,
    PreallocatedBatchTransferTensorLoaderReordered,
    RawBlockController,
)
from flextensor.state_handler import LoaderInputData, TensorManagerState, TensorManagerStateHandler
from flextensor.strategy import NthLayerStrategy
from flextensor.tensor_manager import TensorManager

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("capacity", [-1, 0, CHUNK_BYTES - 1, CHUNK_BYTES, True, float(2 << 20), "2097152"])
def test_capacity_is_strictly_greater_than_mib_and_integer(capacity: object) -> None:
    with pytest.raises(ValidationError):
        OffloadConfig(ans_buffer_bytes=capacity)
    with pytest.raises((ValueError, BeartypeCallHintParamViolation)):
        validate_capacity(Mock(spec=AnsLibrary), capacity, stream=0)


def test_defaults_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    assert OffloadConfig().cpu_ans_enabled is False
    assert OffloadConfig().ans_buffer_bytes == 512 << 20
    assert OffloadConfig().pinned_memory_mode == "host_register"
    monkeypatch.setenv("FT_CPU_ANS_ENABLED", "true")
    monkeypatch.setenv("FT_PINNED_MEMORY_MODE", "host_register")
    monkeypatch.setenv("FT_ANS_BUFFER_BYTES", "2097152")
    config = load_config_from_env()
    assert config.cpu_ans_enabled and config.ans_buffer_bytes == 2 << 20
    assert config.pinned_memory_mode == "host_register"


@pytest.mark.parametrize("kwargs", [{"transfer_mode": "strategy"}, {"pinned_memory": False}])
def test_ans_requires_pinned_block_loader(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValidationError, match="requires pinned_memory"):
        OffloadConfig(cpu_ans_enabled=True, pinned_memory_mode="host_register", **kwargs)


@pytest.mark.parametrize("shm", [False, True])
def test_ans_accepts_default_host_register_in_config_and_copies(shm: bool) -> None:
    options = {"shm_enabled": shm, "shm_namespace": "ans-test" if shm else None}
    config = OffloadConfig(**options)
    for enabled in (
        OffloadConfig(cpu_ans_enabled=True, **options),
        OffloadConfig(**(config.model_dump() | {"cpu_ans_enabled": True})),
        config.model_copy(update={"cpu_ans_enabled": True}),
    ):
        assert enabled.cpu_ans_enabled and enabled.pinned_memory_mode == "host_register"
        assert enabled.shm_enabled is shm and enabled.shm_namespace == config.shm_namespace
    assert config.cpu_ans_enabled is False and config.pinned_memory_mode == "host_register"


@pytest.mark.parametrize("shm", [False, True])
def test_ans_requires_host_register_in_config_and_copies(shm: bool) -> None:
    config = OffloadConfig(pinned_memory_mode="torch", shm_enabled=shm, shm_namespace="ans-test" if shm else None)
    with pytest.raises(ValidationError, match="pinned_memory_mode='host_register'"):
        OffloadConfig(**(config.model_dump() | {"cpu_ans_enabled": True}))
    with pytest.raises(ValidationError, match="pinned_memory_mode='host_register'"):
        config.model_copy(update={"cpu_ans_enabled": True})
    enabled = config.model_copy(update={"cpu_ans_enabled": True, "pinned_memory_mode": "host_register"})
    assert enabled.cpu_ans_enabled and enabled.pinned_memory_mode == "host_register"
    with pytest.raises(ValidationError, match="pinned_memory_mode='host_register'"):
        enabled.model_copy(update={"pinned_memory_mode": "torch"})


@pytest.mark.parametrize("mode", [None, "host_register", "torch"])
def test_ans_env_requires_host_register(mode: str | None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FT_CPU_ANS_ENABLED", "true")
    if mode is None:
        monkeypatch.delenv("FT_PINNED_MEMORY_MODE", raising=False)
    else:
        monkeypatch.setenv("FT_PINNED_MEMORY_MODE", mode)
    if mode == "torch":
        with pytest.raises(ValidationError, match="pinned_memory_mode='host_register'"):
            load_config_from_env()
    else:
        config = load_config_from_env()
        assert config.cpu_ans_enabled and config.pinned_memory_mode == "host_register"


@pytest.mark.parametrize("kind", ["raw_block_transfer", "allocation_block_transfer"])
@pytest.mark.parametrize("failure", ["non_cuda", "missing_codec"])
def test_ans_loader_rejects_before_packing(kind: str, failure: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "flextensor.tensor_manager.make_host_pinner", lambda *_args, **_kwargs: HostPinner(HostPinRegistry())
    )
    monkeypatch.setattr(torch.cuda, "Event", Mock())
    missing_package = Mock(side_effect=PackageNotFoundError)
    monkeypatch.setattr(nvcomp_ans, "distribution", missing_package)
    manager = TensorManager(
        "cuda:0" if failure == "missing_codec" else "cpu",
        NthLayerStrategy(1),
        loader_type=kind,
        cpu_ans_enabled=True,
        pinned_memory_mode="host_register",
        ans_buffer_bytes=2 << 20,
    )
    tensors = {
        1: torch.nn.Parameter(torch.arange(20.0)[2:18].reshape(4, 4).t(), requires_grad=False),
        2: torch.nn.Parameter(torch.empty(0), requires_grad=False),
    }
    manager.tensors_map = tensors.copy()
    storages = {tid: StorageWeakRef(tensor.untyped_storage()) for tid, tensor in tensors.items()}
    values = {tid: tensor.detach().clone() for tid, tensor in tensors.items()}
    offsets = {tid: tensor.storage_offset() for tid, tensor in tensors.items()}
    outgoing = Mock()
    manager.tensor_layer_loader = outgoing
    packing = Mock(side_effect=AssertionError("Packing must not begin before CPU-ANS preflight"))
    monkeypatch.setattr(manager, "_setup_raw_block_loader", packing)
    monkeypatch.setattr(manager, "_setup_allocation_block_loader", packing)
    error_type = NvcompError if failure == "missing_codec" else ValueError
    message = "Install one optional compression dependency" if failure == "missing_codec" else "CUDA output device"
    try:
        with pytest.raises(error_type, match=message):
            manager._create_loader(LoaderInputData())
        assert manager.tensor_layer_loader is outgoing
        outgoing.shutdown.assert_not_called()
        packing.assert_not_called()
        if failure == "non_cuda":
            missing_package.assert_not_called()
        assert manager.tensors_map.keys() == tensors.keys()
        for tid, tensor in tensors.items():
            assert manager.tensors_map[tid] is tensor
            assert StorageWeakRef(tensor.untyped_storage()) == storages[tid]
            assert tensor.storage_offset() == offsets[tid]
            torch.testing.assert_close(tensor, values[tid], rtol=0, atol=0, check_stride=True)
    finally:
        manager.tensor_layer_loader = None
        manager.shutdown()


def test_raw_follower_rejects_ans_configuration_without_mutating_tensors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "Event", Mock())
    manager = TensorManager("cpu", NthLayerStrategy(1), pinned_memory=False, use_shm=True)
    tensor = torch.nn.Parameter(torch.arange(20.0)[2:18].reshape(4, 4).t(), requires_grad=False)
    manager.tensors_map = {id(tensor): tensor}
    manager.load_from_shm = True
    storage = StorageWeakRef(tensor.untyped_storage())
    expected = tensor.detach().clone()
    offset = tensor.storage_offset()
    controller = Mock(spec=AllocationBlockController)
    controller.ans_transfer = None
    data = LoaderInputData(ans_block_descriptors=_state().ans_block_descriptors)
    original_data = copy.deepcopy(data)
    try:
        with pytest.raises(ValueError, match="Compressed SHM requires cpu_ans_enabled=True"):
            manager._configure_cpu_ans(controller, data)
        assert list(manager.tensors_map) == [id(tensor)] and manager.tensors_map[id(tensor)] is tensor
        assert StorageWeakRef(tensor.untyped_storage()) == storage and tensor.storage_offset() == offset
        torch.testing.assert_close(tensor, expected, rtol=0, atol=0, check_stride=True)
        assert data == original_data and controller.ans_transfer is None
        controller.get_tensor_id_to_view_mapping.assert_not_called()
    finally:
        manager.shutdown()


def test_worst_case_capacity() -> None:
    alignment = Alignment(8, 8, 256)
    library = Mock(spec=AnsLibrary)
    library.requirements.return_value = AnsRequirements(CHUNK_BYTES + 9, 100, 200, alignment, alignment)
    assert validate_capacity(library, CHUNK_BYTES + 16, stream=123) == CHUNK_BYTES + 16
    library.requirements.assert_called_with(1, CHUNK_BYTES, stream=123)
    with pytest.raises(ValueError, match="worst-case aligned"):
        validate_capacity(library, CHUNK_BYTES + 15, stream=123)


def _metadata(count: int = 10, chunk_size: int = 700_001, *, tail: int = 257) -> AnsMetadata:
    ranges = tuple(ByteRange(i * 700_008, chunk_size) for i in range(count))
    return AnsMetadata((count - 1) * CHUNK_BYTES + tail, ranges[-1].offset + ranges[-1].size, ranges, 8)


def test_decode_groups_use_actual_spans_and_exact_tail() -> None:
    metadata = _metadata()
    groups = decode_batches(metadata, 3 << 20)
    assert [group.count for group in groups] == [4, 4, 2]
    assert sum(group.count for group in groups) == len(metadata.encoded)
    assert all(group.size <= 3 << 20 for group in groups)
    assert metadata.decoded[-1].size == 257
    assert metadata.decoded[-1].offset == 9 * CHUNK_BYTES
    data = metadata.to_dict()
    assert data["codec"] == "nvcomp-6.0.0.12-fp8_e4m3-32" and data["version"] == 2
    assert AnsMetadata.from_dict(data) == metadata


def test_decode_not_limited_to_encoder_64_mib_geometry() -> None:
    spans = tuple(ByteRange(i * 500_000, 500_000) for i in range(130))
    metadata = AnsMetadata(130 * CHUNK_BYTES, 65_000_000, spans, 8)
    assert [group.count for group in decode_batches(metadata, 512 << 20)] == [130]


@pytest.mark.parametrize(
    "change",
    [
        {"codec": "another-codec"},
        {"codec": "nvcomp-6.0.0.12-byte-32"},
        {"codec": "nvcomp-6.0.0.12-float16-32"},
        {"codec": "nvcomp-6.0.0.12-fp8_e4m3-64"},
        {"codec": "nvcomp-6.0.0.13-fp8_e4m3-32"},
        {"version": 1},
        {"version": 3},
        {"version": True},
        {"chunk_bytes": 512},
        {"chunk_bytes": float(CHUNK_BYTES)},
        {"original_bytes": -1},
        {"payload_bytes": 1},
        {"alignment": 3},
        {"encoded": [[0, 0]]},
        {"encoded": [[True, 1]]},
        {"encoded": [[0, 1], [0, 1]]},
        {"encoded": [[0, 1 << 26]]},
    ],
)
def test_malformed_metadata_rejected_before_cuda(change: dict[str, object]) -> None:
    data = _metadata().to_dict()
    data.update(change)
    with pytest.raises(ValueError):
        AnsMetadata.from_dict(data)


@pytest.mark.parametrize(
    "ranges,capacity,alignment",
    [
        ((ByteRange(0, 9), ByteRange(8, 2)), 10, 1),
        ((ByteRange(1, 8),), 9, 8),
        ((ByteRange(0, 9),), 8, 1),
    ],
)
def test_native_ranges_fail_closed(ranges: tuple[ByteRange, ...], capacity: int, alignment: int) -> None:
    with pytest.raises(ValueError):
        validate_ranges(ranges, capacity, 0, alignment)


@pytest.mark.parametrize("direction", ["encode", "decode"])
def test_bindings_reject_options_before_buffer_validation(direction: str) -> None:
    buffer = torch.empty(1, dtype=torch.uint8)
    ranges = (ByteRange(0, 1),)
    arguments = {
        "library": Mock(spec=AnsLibrary),
        "stream": Mock(spec=torch.cuda.Stream),
        "encoded": buffer,
        "encoded_ranges": ranges,
        "workspace": buffer,
        "tables": torch.empty(4 if direction == "encode" else 5, dtype=torch.int64),
        "statuses": torch.empty(1, dtype=torch.int32),
        "options": nvcomp_ans.native_options()[0 if direction == "encode" else 1],
    }
    if direction == "encode":
        arguments.update(source=buffer, source_ranges=ranges)
    else:
        arguments.update(
            output=buffer, output_ranges=ranges, decoded_sizes=(1,), checks=torch.zeros(1, dtype=torch.int32)
        )
    # Invalid CPU/overlapping buffers must never reach validation when an unsupported option is supplied.
    binding_type = AnsEncodeBinding if direction == "encode" else AnsDecodeBinding
    with pytest.raises(TypeError, match="unexpected keyword argument 'options'"):
        binding_type(**arguments)


@pytest.mark.parametrize("controls", [{"interval": ()}, {"check": False}])
def test_decode_enqueue_rejects_unused_controls(controls: dict[str, object]) -> None:
    binding = AnsDecodeBinding.__new__(AnsDecodeBinding)
    binding.library = Mock(spec=AnsLibrary)
    binding.library._decode = Mock()
    binding.stream = Mock(spec=torch.cuda.Stream)
    binding.stream.cuda_stream = 1
    binding.arguments = ()
    binding.check_arguments = ()
    binding.launch = Mock()
    binding.check_results = Mock()
    with pytest.raises(TypeError):
        binding.enqueue(**controls)
    binding.launch.assert_not_called()
    binding.check_results.assert_not_called()


@pytest.mark.parametrize("size", [50, 100, 101])
@pytest.mark.parametrize("latency", [0.5, 1.0, 1.5, float("nan"), float("inf"), 0.0])
def test_strict_two_metric_decision(size: int, latency: float) -> None:
    assert is_winner(100, size, 1.0, latency) is (size < 100 and 0 < latency < 1.0)


def test_layout_preserves_typed_dense_stride() -> None:
    raw = torch.zeros(256, dtype=torch.uint8)
    layout = TensorLayout(32, torch.float32, (3, 4), (1, 3))
    view = layout.view(raw)
    assert view.shape == (3, 4) and view.stride() == (1, 3) and view.storage_offset() == 8
    assert view.untyped_storage()._cdata == raw.untyped_storage()._cdata


def _raw_controller() -> tuple[RawBlockController, torch.Tensor]:
    tensor = torch.arange(32, dtype=torch.float32).reshape(4, 8).t()
    tid, size = id(tensor), tensor.numel() * tensor.element_size()
    controller = RawBlockController(
        {"a": size},
        {0: size},
        torch.device("cpu"),
        {tid: tensor},
        {"a": [TensorStatistics(tensor_id=tid, name="weight", size_bytes=size, load_time_ms=1.0)]},
        {"a": 0},
        host_pinner=NoOpHostPinner(),
        retain_rollback=True,
    )
    # Packing is CPU-only: attach an empty registry without registering storage.
    # No real registrations are abandoned when replacing the no-op pinner.
    controller.host_pinner = HostPinner(HostPinRegistry())
    return controller, tensor


def test_raw_rollback_handoff_preserves_values_and_layout() -> None:
    controller, tensor = _raw_controller()
    assert tensor.numel() == 0
    controller.shutdown()
    assert tensor.shape == (8, 4) and tensor.stride() == (1, 8)
    assert torch.equal(tensor, torch.arange(32, dtype=torch.float32).reshape(4, 8).t())


def test_no_gpu_headroom_rejects_without_allocating(monkeypatch: pytest.MonkeyPatch) -> None:
    controller, _ = _raw_controller()
    ans = CpuAnsTransfer(controller, 2 << 20, 0)
    ans.stream = SimpleNamespace(device=torch.device("cuda:0"))
    monkeypatch.setattr(
        "flextensor.compression.runtime.CUDAMemorySnapshot.capture",
        lambda _: SimpleNamespace(
            allocated_bytes=0,
            available_bytes=1 << 30,
        ),
    )
    with pytest.raises(AnsMemoryError, match="headroom=0"):
        ans._admit_gpu(1)
    controller.shutdown()


def _write_cgroup(path: Path, files: dict[str, str]) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for name, value in files.items():
        (path / name).write_text(value)


def _memory_cgroup(tmp_path: Path, version: int) -> tuple[Path, Path, Path, tuple[str, str, str]]:
    mount = tmp_path / "cgroup"
    proc = tmp_path / "proc_cgroup"
    if version == 2:
        proc.write_text("0::/job/step\n")
        root = mount
        names = ("memory.max", "memory.current", "inactive_file")
    else:
        proc.write_text("4:memory:/job/step\n")
        root = mount / "memory"
        names = ("memory.limit_in_bytes", "memory.usage_in_bytes", "total_inactive_file")
    return proc, mount, root / "job/step", names


@pytest.mark.parametrize("version", [1, 2])
def test_cgroup_admits_reclaimable_checkpoint_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: int
) -> None:
    proc, mount, group, (limit, used, inactive) = _memory_cgroup(tmp_path, version)
    gib = 1 << 30
    _write_cgroup(
        group,
        {
            limit: str(64 * gib),
            used: str(63 * gib),
            "memory.stat": f"{inactive} {60 * gib}\n",
        },
    )
    available = runtime._cgroup_available(proc, mount)
    assert available == 61 * gib
    monkeypatch.setattr(runtime, "_cgroup_available", lambda: available)
    monkeypatch.setattr(runtime.psutil, "virtual_memory", lambda: SimpleNamespace(available=128 * gib))
    runtime.admit_host(2 * gib)
    runtime.admit_host(61 * gib)
    with pytest.raises(AnsMemoryError):
        runtime.admit_host(61 * gib + 1)


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("parent_cache,expected", [(0, 100), (600, 450)], ids=["parent-limit", "child-limit"])
def test_cgroup_uses_tightest_limit_after_reclaiming_cache(
    tmp_path: Path, version: int, parent_cache: int, expected: int
) -> None:
    proc, mount, group, (limit, used, inactive) = _memory_cgroup(tmp_path, version)
    _write_cgroup(group.parent, {limit: "1000", used: "900", "memory.stat": f"{inactive} {parent_cache}\n"})
    _write_cgroup(group, {limit: "1000", used: "950", "memory.stat": f"{inactive} 400\n"})
    assert runtime._cgroup_available(proc, mount) == expected


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize(
    "usage,cache,expected",
    [(900, 0, 100), (900, 200, 300), (900, -1, 100), (900, 2000, 1000), (1200, 100, 0)],
    ids=["no-cache", "inactive-only", "negative-cache", "cache-above-usage", "exhausted"],
)
def test_cgroup_bounds_reclaimable_bytes(tmp_path: Path, version: int, usage: int, cache: int, expected: int) -> None:
    proc, mount, group, (limit, used, inactive) = _memory_cgroup(tmp_path, version)
    # Other cache/SHM counters are not reclaimable headroom. For v1 the local
    # inactive_file counter must not replace total_inactive_file for descendants.
    stats = f"file 900\ncache 900\nshmem 900\n{inactive} {cache}\n"
    if version == 1:
        stats += "inactive_file 900\n"
    _write_cgroup(group, {limit: "1000", used: str(usage), "memory.stat": stats})
    assert runtime._cgroup_available(proc, mount) == expected


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize(
    "stats",
    [None, "", "file 900\n", "{key}\n", "{key} invalid\n", "{key} 100 200\n", "unreadable"],
    ids=["missing-file", "empty", "missing-key", "missing-value", "invalid-value", "extra-value", "unreadable"],
)
def test_cgroup_keeps_limit_without_usable_cache_statistics(tmp_path: Path, version: int, stats: str | None) -> None:
    proc, mount, group, (limit, used, inactive) = _memory_cgroup(tmp_path, version)
    _write_cgroup(group, {limit: "1000", used: "900"})
    if stats == "unreadable":
        (group / "memory.stat").mkdir()  # A deterministic OSError, even when tests run as root.
    elif stats is not None:
        (group / "memory.stat").write_text(stats.format(key=inactive))
    assert runtime._cgroup_available(proc, mount) == 100


@pytest.mark.parametrize("version", [1, 2])
def test_unlimited_cgroup_cache_does_not_bypass_ancestor_limit(tmp_path: Path, version: int) -> None:
    proc, mount, group, (limit, used, inactive) = _memory_cgroup(tmp_path, version)
    _write_cgroup(group.parent, {limit: "1000", used: "900", "memory.stat": f"{inactive} 200\n"})
    # v1 represents an unlimited limit by a large integer rather than "max".
    _write_cgroup(group, {limit: "max" if version == 2 else str(1 << 63), used: "800"})
    assert runtime._cgroup_available(proc, mount) == 300


def test_cgroup_v2_uses_tightest_limit_on_process_path(tmp_path: Path) -> None:
    mount = tmp_path / "cgroup"
    proc = tmp_path / "proc_cgroup"
    proc.write_text("0::/system.slice/job_7/step_0\n")
    _write_cgroup(mount, {"cgroup.controllers": "memory"})
    _write_cgroup(mount / "system.slice", {"memory.max": "max", "memory.current": "500"})
    _write_cgroup(mount / "system.slice/job_7", {"memory.max": "1000", "memory.current": "400"})
    _write_cgroup(mount / "system.slice/job_7/step_0", {"memory.max": "max", "memory.current": "300"})
    assert runtime._cgroup_available(proc, mount) == 600


def test_cgroup_v1_reads_memory_controller_path(tmp_path: Path) -> None:
    mount = tmp_path / "cgroup"
    proc = tmp_path / "proc_cgroup"
    proc.write_text("5:cpu,cpuacct:/job\n4:memory:/job/step\n")
    _write_cgroup(mount / "memory/job", {"memory.limit_in_bytes": "2000", "memory.usage_in_bytes": "1500"})
    _write_cgroup(mount / "memory/job/step", {"memory.limit_in_bytes": "9000", "memory.usage_in_bytes": "1000"})
    assert runtime._cgroup_available(proc, mount) == 500


def test_cgroup_namespace_root_and_unreadable_proc_fall_back_to_mount(tmp_path: Path) -> None:
    mount = tmp_path / "cgroup"
    _write_cgroup(mount, {"memory.max": "800", "memory.current": "100"})
    namespaced = tmp_path / "proc_cgroup"
    namespaced.write_text("0::/\n")
    assert runtime._cgroup_available(namespaced, mount) == 700
    assert runtime._cgroup_available(tmp_path / "missing", mount) == 700


def test_cgroup_without_limits_is_unbounded(tmp_path: Path) -> None:
    mount = tmp_path / "cgroup"
    proc = tmp_path / "proc_cgroup"
    proc.write_text("0::/user.slice/session.scope\n")
    _write_cgroup(mount / "user.slice/session.scope", {"memory.max": "max", "memory.current": "1"})
    assert runtime._cgroup_available(proc, mount) is None


@pytest.mark.parametrize("host,cgroup,expected", [(4096, 1024, 1024), (512, 1024, 512), (512, None, 512)])
def test_admit_host_keeps_system_and_cgroup_limits(
    monkeypatch: pytest.MonkeyPatch, host: int, cgroup: int | None, expected: int
) -> None:
    monkeypatch.setattr(runtime.psutil, "virtual_memory", lambda: SimpleNamespace(available=host))
    monkeypatch.setattr(runtime, "_cgroup_available", lambda: cgroup)
    runtime.admit_host(expected)
    with pytest.raises(AnsMemoryError, match=f"available={expected}"):
        runtime.admit_host(expected + 1)
    with pytest.raises(AnsMemoryError):
        runtime.admit_host(-1)


def test_retired_raw_backing_has_no_controller_or_registry_owner(monkeypatch: pytest.MonkeyPatch) -> None:
    controller, _ = _raw_controller()
    registry = HostPinRegistry()
    controller.host_pinner = HostPinner(registry)
    raw = controller.block_map_cpu["a"]
    storage = StorageWeakRef(raw.untyped_storage())
    ptr = raw.data_ptr()
    registry._entries[ptr] = (raw.numel(), raw)
    monkeypatch.setattr(
        "flextensor.host_pinning._probe_cudart", lambda: SimpleNamespace(cudaHostUnregister=lambda _: 0)
    )
    ans = CpuAnsTransfer(controller, 2 << 20, None)
    controller.ans_transfer = ans
    ans.blocks["a"] = object()
    del raw
    ans._retire_raw()
    gc.collect()
    assert storage.expired() and not registry.is_registered(ptr) and "a" not in controller.block_map_cpu
    controller.commit_construction()
    ans.blocks.clear()
    controller.shutdown()


def test_release_restored_frees_a_private_payload_and_keeps_shared_ones(monkeypatch: pytest.MonkeyPatch) -> None:
    controller, _ = _raw_controller()
    registry = HostPinRegistry()
    controller.host_pinner = HostPinner(registry)
    monkeypatch.setattr(
        "flextensor.host_pinning._probe_cudart", lambda: SimpleNamespace(cudaHostUnregister=lambda _: 0)
    )
    ans = CpuAnsTransfer(controller, 2 << 20, None)
    payload = torch.arange(64, dtype=torch.uint8)
    storage = StorageWeakRef(payload.untyped_storage())
    registry._entries[payload.data_ptr()] = (payload.numel(), payload)
    ans._private_payloads["a"] = payload
    ans.blocks["a"] = SimpleNamespace(payload=payload)
    shared = SimpleNamespace(payload=torch.zeros(8, dtype=torch.uint8))
    ans.blocks["shared"] = shared
    ans._retired.update({"a", "shared"})
    decoder = Decoder.__new__(Decoder)
    decoder.targets = {"a": (ans.blocks["a"], torch.empty(64, dtype=torch.uint8))}
    decoder.groups = {"a": [(payload[:32], None, None), (payload[32:], None, None)]}
    ans.decoder = decoder
    del payload

    ans.release_restored("a")
    ans.release_restored("shared")  # Without private backing (shared memory) it stays until close().
    gc.collect()

    assert storage.expired() and not registry._entries
    assert ans.blocks == {"shared": shared} and ans._retired == {"shared"}
    assert decoder.targets == {} and decoder.groups == {}
    ans.decoder = None
    ans.blocks.clear()
    controller.shutdown()


@pytest.mark.parametrize("reordered", [False, True])
@pytest.mark.parametrize("shared_ready", [None, True, False], ids=["raw", "allocation-ready", "allocation-deferred"])
def test_loader_passes_explicit_slot_readiness(
    monkeypatch: pytest.MonkeyPatch, reordered: bool, shared_ready: bool | None
) -> None:
    controller = Mock(spec=RawBlockController if shared_ready is None else AllocationBlockController)
    controller.ans_transfer = Mock(spec=CpuAnsTransfer)
    if shared_ready is not None:
        controller.shared_ready = shared_ready
    stream = Mock(spec=torch.cuda.Stream)
    monkeypatch.setattr("flextensor.loaders.CudaTransferRuntime", Mock(return_value=Mock(transfer_stream=stream)))
    loader_type = PreallocatedBatchTransferTensorLoaderReordered if reordered else PreallocatedBatchTransferTensorLoader
    loader = loader_type(
        layer_stats=[],
        device_gpu=torch.device("cuda:0"),
        label_to_block_id={},
        transfer_to_compute_map={},
        allocation_controller=controller,
    )
    controller.ans_transfer.prepare.assert_called_once_with(stream, slots_ready=shared_ready is not False)
    loader.shutdown()


def test_allocation_teardown_preserves_decoder_until_failed_restore_can_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    tensor = torch.ones(32)
    stat = TensorStatistics(tensor_id=1, name="w", size_bytes=128, load_time_ms=1.0)
    controller = AllocationBlockController(
        {0: ["a"]},
        torch.device("cpu"),
        {1: tensor},
        {"a": [stat]},
        {"a": 0},
        host_pinner=NoOpHostPinner(),
    )
    controller.ans_transfer = Mock()
    block = controller.block_map_cpu["a"]
    restore = Mock(return_value=[block])
    monkeypatch.setattr(controller._construction_rollback, "restore", restore)
    with pytest.raises(RuntimeError, match="recovery is incomplete"):
        controller.shutdown()
    controller.ans_transfer.close.assert_not_called()
    assert block.block is not None and controller.gpu_block_view_map
    restore.return_value = []
    controller.shutdown()
    controller.ans_transfer.close.assert_called_once()


def test_replan_availability_without_raw_snapshot() -> None:
    manager = TensorManager.__new__(TensorManager)
    manager.cpu_ans_enabled = True
    manager._first_loader_non_destructive = False
    manager.tensors_map = {1: torch.ones(3)}
    manager._capture_replan_sources()
    assert manager.replan_source_weights_available and manager._replan_source_data == {}
    manager.clear_replan_state()
    assert not manager.replan_source_weights_available


def _state() -> TensorManagerState:
    metadata = _metadata()
    stat = TensorStatistics(tensor_id=1, name="weight", size_bytes=metadata.original_bytes, load_time_ms=1.0)
    return TensorManagerState(
        loader_type="raw_block_transfer",
        tensor_id_to_name_map={1: "weight"},
        allocation_ordered={0: ["a"]},
        label_to_size_map={"a": metadata.original_bytes},
        block_sizes={0: metadata.original_bytes},
        load_strategy={"a": [stat]},
        release_strategy={},
        label_to_block_id={"a": 0},
        stats=[LayerStatistics(label="a", tensors=[stat], duration=1.0)],
        transfer_to_compute_map={"a": "a"},
        view_tensors_ids=[1],
        view_tensors_names=["weight"],
        gpu_tensors_names=[],
        shm_block_name_map=None,
        ans_block_descriptors={"a": {"metadata": metadata.to_dict(), "sha256": "0" * 64, "buffer_bytes": 2 << 20}},
    )


@pytest.mark.parametrize(
    "use_shm,follower",
    [(None, False), (False, False), (True, False), (True, True)],
    ids=["raw-private", "allocation-private", "shm-creator", "shm-follower"],
)
def test_export_descriptors_only_for_shm(use_shm: bool | None, follower: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    controller = SimpleNamespace(
        host_pinner=HostPinner(HostPinRegistry()),
        get_gpu_memory_bytes=lambda: 0,
        label_to_tensor_views_map={},
    )
    # RawBlockController has no use_shm attribute; allocation controllers set it explicitly.
    if use_shm is not None:
        controller.use_shm = use_shm
    ans = CpuAnsTransfer(controller, 2 << 20, None, follower=follower)
    payloads = {"first": b"first compressed block", "second": b"second compressed block"}
    ans.blocks = {
        label: EncodedBlock(
            torch.tensor(list(payload), dtype=torch.uint8),
            AnsMetadata(128, len(payload), (ByteRange(0, len(payload)),), 8),
        )
        for label, payload in payloads.items()
    }
    expected = {
        label: {
            "metadata": block.metadata.to_dict(),
            "sha256": hashlib.sha256(payloads[label]).hexdigest(),
            "buffer_bytes": ans.capacity,
        }
        for label, block in ans.blocks.items()
    }
    if not use_shm:
        hasher = Mock(side_effect=AssertionError("Private export must not hash compressed payloads"))
        monkeypatch.setattr(runtime.hashlib, "sha256", hasher)
        expected = {}
    for _ in range(2):
        assert ans.export() == expected
    assert set(ans.blocks) == set(payloads)
    if not use_shm:
        hasher.assert_not_called()


def test_live_v5_disk_v3_compatibility(tmp_path: Path) -> None:
    state = _state()
    state.validate_internal()
    assert state.to_dict()["version"] == 5
    assert TensorManagerState.from_dict(state.to_dict()).ans_block_descriptors == state.ans_block_descriptors
    file = tmp_path / "raw-plan.json"
    TensorManagerStateHandler.save_to_file(file, state)
    disk = json.loads(file.read_text())
    assert disk["version"] == 3 and disk["ans_block_descriptors"] == {}
    assert state.ans_block_descriptors  # Saving a disk profile never mutates live SHM metadata.
    assert TensorManagerStateHandler.load_from_file(file).ans_block_descriptors == {}
    for version in (3, 4):
        unsupported_schema = copy.deepcopy(state.to_dict())
        unsupported_schema["version"] = version
        with pytest.raises(ValueError, match=r"require schema version 5; rebuild.*fresh SHM namespace"):
            TensorManagerState.from_dict(unsupported_schema)


@pytest.mark.parametrize("change", [{"codec": "unsupported-codec"}, {"version": 1}])
def test_unsupported_ans_representation_rejected_before_state_adoption(change: dict[str, object]) -> None:
    data = _state().to_dict()
    data["ans_block_descriptors"]["a"]["metadata"].update(change)
    with pytest.raises(ValueError, match=r"Unsupported CPU-ANS representation; rebuild.*fresh SHM namespace"):
        TensorManagerState.from_dict(data)


def test_raw_import_does_not_load_native_codec() -> None:
    code = "import sys, flextensor; assert not any(k.startswith('flextensor.compression') for k in sys.modules)"
    result = subprocess.run(  # noqa: S603 - fixed code in the test interpreter.
        [sys.executable, "-c", code],
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_pending_selection_without_decoder_rolls_back_from_raw() -> None:
    controller, tensor = _raw_controller()
    ans = CpuAnsTransfer(controller, 2 << 20, None)
    controller.ans_transfer = ans
    ans.blocks["a"] = object()  # A later block failed calibration before final binding.
    controller.shutdown()
    torch.testing.assert_close(tensor, torch.arange(32, dtype=torch.float32).reshape(4, 8).t(), rtol=0, atol=0)


@pytest.mark.parametrize("mapped", [False, True])
@pytest.mark.parametrize("accounting", [False, True])
def test_gpu_budget_counts_resident_storage_aliases_once(
    monkeypatch: pytest.MonkeyPatch, mapped: bool, accounting: bool
) -> None:
    manager = TensorManager.__new__(TensorManager)
    resident = torch.zeros(1024)
    offloaded = torch.zeros(256)
    model = torch.nn.Module()
    model.register_buffer("first", resident[:2])
    model.register_buffer("second", resident[10:12])
    model.register_buffer("offloaded", offloaded)
    manager.model = model
    manager.tensors_map = {}
    manager.cpu_ans_enabled = True
    manager.ans_buffer_bytes = 2 << 20
    manager.ans_memory_accounting = accounting
    manager._ans_memory_accounting_warned = False
    manager.load_from_shm = False
    manager._max_gpu_mem_fraction = None
    manager.device_gpu = torch.device("cuda:0")
    controller = SimpleNamespace(
        get_tensor_id_to_view_mapping=Mock(return_value={id(offloaded): offloaded} if mapped else {}),
        get_gpu_memory_bytes=lambda: 100,
    )
    factory = Mock()
    monkeypatch.setattr(runtime, "CpuAnsTransfer", factory)
    manager._configure_cpu_ans(controller, LoaderInputData(gpu_budget_bytes=10_000))
    controller.get_tensor_id_to_view_mapping.assert_called_once_with()
    resident_bytes = 4096 + (0 if mapped else 1024)
    factory.assert_called_once_with(
        controller,
        2 << 20,
        10_000 - resident_bytes - 100 if accounting else None,
        follower=False,
        descriptors=None,
        future_resident_bytes=resident_bytes,
        plan=None,
    )


def _restoring_manager(*, computed: bool) -> TensorManager:
    manager = TensorManager.__new__(TensorManager)
    manager.model = None
    manager.tensors_map = {}
    manager.cpu_ans_enabled = True
    manager.cpu_ans_planning = True
    manager.ans_buffer_bytes = 2 << 20
    manager.load_from_shm = False
    manager.use_shm = False
    manager.host_pinner = HostPinner(HostPinRegistry())
    manager._max_gpu_mem_fraction = None
    manager.device_gpu = torch.device("cuda:0")
    manager.memory_transfer_stats = {1 << 20: 0.05, 1 << 30: 40.0}
    manager._ans_plan = None
    manager._ans_strategy_computed = computed
    return manager


def _restored_controller() -> SimpleNamespace:
    blocks = {"a": torch.zeros(8, dtype=torch.uint8), "b": torch.zeros(4, dtype=torch.uint8)}
    return SimpleNamespace(
        host_pinner=HostPinner(HostPinRegistry()),
        use_shm=False,
        tensor_id_to_view_map={},
        get_tensor_id_to_view_mapping=dict,
        get_gpu_memory_bytes=lambda: 0,
        label_to_tensor_views_map={label: [] for label in blocks},
        block_map_cpu=blocks,
    )


def _block_plan(use_ans: bool) -> SimpleNamespace:
    return SimpleNamespace(use_ans=use_ans)


@pytest.mark.parametrize("use_shm", [False, True])
def test_restored_state_is_planned_from_its_packed_blocks(monkeypatch: pytest.MonkeyPatch, use_shm: bool) -> None:
    from flextensor.compression import planning

    manager, controller = _restoring_manager(computed=False), _restored_controller()
    controller.use_shm = use_shm
    plan_blocks = Mock(return_value={"a": _block_plan(True), "b": _block_plan(False)})
    monkeypatch.setattr(planning, "plan_packed_blocks", plan_blocks)
    factory = Mock()
    monkeypatch.setattr(runtime, "CpuAnsTransfer", factory)

    manager._configure_cpu_ans(controller, LoaderInputData())

    assert plan_blocks.call_args.args[0] == controller.block_map_cpu
    assert plan_blocks.call_args.kwargs["host_pinner"] is controller.host_pinner
    assert plan_blocks.call_args.kwargs["use_shm"] is use_shm
    assert factory.call_args.kwargs["plan"] == {"a": True, "b": False}


@pytest.mark.parametrize("plan", [{}, {"a": True, "b": False}], ids=["planning-failed", "planned"])
def test_state_plan_is_followed_without_planning_again(
    plan: dict[str, bool], monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A state that carries a plan, even an empty one from a failed calibration, is not planned again."""
    from flextensor.compression import planning

    manager, controller = _restoring_manager(computed=False), _restored_controller()
    monkeypatch.setattr(planning, "plan_packed_blocks", Mock(side_effect=AssertionError("planned again")))
    factory = Mock()
    monkeypatch.setattr(runtime, "CpuAnsTransfer", factory)

    manager._configure_cpu_ans(controller, LoaderInputData(ans_plan=plan))

    assert factory.call_args.kwargs["plan"] == plan
    assert "planning unavailable" not in caplog.text


@pytest.mark.parametrize("reason", ["computed", "failed"])
def test_restored_blocks_are_timed_after_a_computed_strategy_or_failed_planning(
    reason: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from flextensor.compression import planning

    manager, controller = _restoring_manager(computed=reason == "computed"), _restored_controller()
    plan_blocks = Mock(side_effect=RuntimeError("CUDA out of memory"))
    monkeypatch.setattr(planning, "plan_packed_blocks", plan_blocks)
    factory = Mock()
    monkeypatch.setattr(runtime, "CpuAnsTransfer", factory)

    manager._configure_cpu_ans(controller, LoaderInputData())

    assert factory.call_args.kwargs["plan"] is None
    assert plan_blocks.called == (reason == "failed")
    assert ("timing every block instead" in caplog.text) == (reason == "failed")
    assert ("cpu_ans_planning=False or FT_CPU_ANS_PLANNING=0" in caplog.text) == (reason == "failed")


@pytest.mark.parametrize("error", [RuntimeError("CUDA out of memory"), ValueError("decode fit did not converge")])
def test_failed_planning_computes_the_raw_strategy_and_times_every_block(
    error: Exception, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from flextensor.compression import planning

    monkeypatch.setattr(planning, "measure_planning_inputs", Mock(side_effect=error))
    manager = _restoring_manager(computed=False)
    manager._reset_ans_planning()
    tensor = TensorStatistics(tensor_id=1, name="a.weight", size_bytes=8, load_time_ms=0.1)
    manager.stats = [LayerStatistics(label="a", tensors=[tensor], duration=1.0)]
    manager.tensors_map = {1: torch.zeros(2)}
    inner = Mock()
    inner.compute.return_value = runtime_result = Mock(strategy_map={"a": [tensor]})
    manager.tensor_manager_load_strategy = inner

    strategy = manager._planning_strategy(manager.memory_transfer_stats)
    result = strategy.compute(manager.stats, manager.memory_transfer_stats, None)
    manager._record_ans_plan(result)

    assert strategy is inner and result is runtime_result
    inner.compute.assert_called_once_with(manager.stats, manager.memory_transfer_stats, None)
    assert manager._ans_plan is None and manager._ans_strategy_computed
    assert f"CPU-ANS planning unavailable, timing every block instead: {error}" in caplog.text
    factory = Mock()
    monkeypatch.setattr(runtime, "CpuAnsTransfer", factory)
    manager._configure_cpu_ans(_restored_controller(), LoaderInputData())
    assert factory.call_args.kwargs["plan"] is None


@pytest.mark.parametrize("use_shm", [False, True])
def test_fresh_planning_forwards_raw_pinner_and_reuses_inputs_until_next_cycle(
    monkeypatch: pytest.MonkeyPatch, use_shm: bool
) -> None:
    from flextensor.compression import planning
    from flextensor.compression.cost_model import DecodeModel
    from flextensor.compression.ratio_estimator import RatioEstimate
    from flextensor.strategy import StrategyResult

    manager = _restoring_manager(computed=False)
    manager.use_shm = use_shm
    tensor = TensorStatistics(tensor_id=1, name="a.weight", size_bytes=32, load_time_ms=1.0)
    manager.stats = [LayerStatistics(label="a", tensors=[tensor], duration=1.0)]
    manager.tensors_map = {1: torch.zeros(8)}
    manager.memory_transfer_stats = {16: 1.0, 32: 2.0}
    inner = NthLayerStrategy(1)
    monkeypatch.setattr(inner, "compute", Mock(return_value=StrategyResult(strategy_map={"a": [tensor]})))
    manager.tensor_manager_load_strategy = inner
    inputs = planning.PlanningInputs(DecodeModel(0.0, 0, 0.0, 0.0), RatioEstimate({1: 0.5}, {1: 32}, {}))
    measured = Mock(return_value=inputs)
    monkeypatch.setattr(planning, "measure_planning_inputs", measured)
    for cycle in range(2):
        manager._reset_ans_planning()
        for _replan in range(2):
            strategy = manager._planning_strategy(manager.memory_transfer_stats)
            result = strategy.compute(manager.stats, manager.memory_transfer_stats)
            manager._record_ans_plan(result)
            assert manager._ans_plan == {"a": True}
            assert measured.call_count == cycle + 1
            assert measured.call_args.kwargs == {"host_pinner": manager.host_pinner, "use_shm": use_shm}
    assert not manager.host_pinner.registry


@pytest.mark.parametrize("path", ["fresh", "restored"])
@pytest.mark.parametrize("failure", ["sync", "unregister"])
def test_failed_planning_cleanup_aborts_fallback_and_is_retried_before_manager_release(
    monkeypatch: pytest.MonkeyPatch, registering_cudart: object, path: str, failure: str
) -> None:
    from flextensor.compression import planning
    from flextensor.core.transfer import TransferStreamSynchronizationError

    monkeypatch.setattr(torch.cuda, "Event", Mock())
    pinner = HostPinner(HostPinRegistry())
    monkeypatch.setattr("flextensor.tensor_manager.make_host_pinner", lambda *_args, **_kwargs: pinner)
    manager = TensorManager("cuda:0", NthLayerStrategy(1), cpu_ans_enabled=True)
    manager.memory_transfer_stats = {16: 1.0, 32: 2.0}
    manager.stats = []
    manager.tensors_map = {}
    payload = pinner.allocate(17)
    unrelated = pinner.pin(torch.empty(19, dtype=torch.uint8))
    stream = Mock(spec=torch.cuda.Stream)
    resources = planning._CalibrationResources(pinner, stream, torch.zeros(32, dtype=torch.uint8), [payload])
    pending = planning.CalibrationCleanupError(resources)
    measure = Mock(side_effect=pending)
    monkeypatch.setattr(planning, "measure_planning_inputs" if path == "fresh" else "plan_packed_blocks", measure)
    release_all = Mock(wraps=pinner.release_all)
    monkeypatch.setattr(pinner, "release_all", release_all)
    try:
        with pytest.raises(planning.CalibrationCleanupError) as raised:
            if path == "fresh":
                manager._planning_strategy(manager.memory_transfer_stats)
            else:
                manager._plan_restored_blocks(_restored_controller())
        assert raised.value is pending and manager._ans_planning_cleanup is pending
        assert len(pinner.registry) == 2 and manager._ans_plan is None
        with monkeypatch.context() as patch:
            if failure == "sync":
                stream.synchronize.side_effect = RuntimeError("injected planning sync failure")
            else:
                patch.setattr(registering_cudart, "cudaHostUnregister", lambda _ptr: 1)
            with pytest.raises((RuntimeError, TransferStreamSynchronizationError)):
                manager.shutdown()
            assert manager._ans_planning_cleanup is pending and len(pinner.registry) == 2
            release_all.assert_not_called()
        stream.synchronize.side_effect = None
        manager._close_ans_planning()
        assert manager._ans_planning_cleanup is None and not resources.payloads
        assert len(pinner.registry) == 1 and pinner.registry.is_registered(unrelated.data_ptr())
        manager.shutdown()
        assert not pinner.registry
    finally:
        stream.synchronize.side_effect = None
        manager.shutdown()


@pytest.mark.parametrize("phase", ["PROFILING", "NOT_INITIALIZED"])
def test_offload_manager_release_retries_pending_planner_cleanup_before_inference(
    monkeypatch: pytest.MonkeyPatch, registering_cudart: object, phase: str
) -> None:
    from flextensor.compression import planning
    from flextensor.core.transfer import TransferStreamSynchronizationError
    from flextensor.offload_manager import OffloadManager, OffloadPhase

    monkeypatch.setattr(torch.cuda, "Event", Mock())
    pinner = HostPinner(HostPinRegistry())
    monkeypatch.setattr("flextensor.tensor_manager.make_host_pinner", lambda *_args, **_kwargs: pinner)
    manager = OffloadManager("ans-planner-cleanup")
    tensor_manager = TensorManager("cuda:0", NthLayerStrategy(1), cpu_ans_enabled=True)
    manager._tensor_manager = tensor_manager
    manager._current_phase = getattr(OffloadPhase, phase)
    if phase == "NOT_INITIALIZED":
        parameter = torch.nn.Parameter(torch.ones(2))
        manager._model = torch.nn.Module()
        manager._model.register_parameter("weight", parameter)
        manager._failed_state_takeover_parameter_data = [(parameter, parameter.detach())]
    stream = Mock(spec=torch.cuda.Stream)
    resources = planning._CalibrationResources(pinner, stream, None, [pinner.allocate(17)])
    tensor_manager._ans_planning_cleanup = planning.CalibrationCleanupError(resources)
    stream.synchronize.side_effect = RuntimeError("injected planning cleanup failure")
    try:
        with pytest.raises(TransferStreamSynchronizationError):
            manager.release()
        assert manager._cleanup_blocked and manager._tensor_manager is tensor_manager
        assert pinner.registry and resources.payloads
        stream.synchronize.side_effect = None
        manager.release()
        assert not manager._cleanup_blocked and manager._tensor_manager is None
        assert not pinner.registry and not resources.payloads
        assert not manager._failed_state_takeover_parameter_data
    finally:
        stream.synchronize.side_effect = None
        manager.release()


def test_pending_planner_cleanup_cannot_bypass_failed_takeover_parameter_restoration(
    monkeypatch: pytest.MonkeyPatch, registering_cudart: object
) -> None:
    from flextensor.compression import planning
    from flextensor.offload_manager import OffloadManager

    monkeypatch.setattr(torch.cuda, "Event", Mock())
    pinner = HostPinner(HostPinRegistry())
    monkeypatch.setattr("flextensor.tensor_manager.make_host_pinner", lambda *_args, **_kwargs: pinner)
    manager = OffloadManager("ans-planner-takeover-restore")
    tensor_manager = TensorManager("cuda:0", NthLayerStrategy(1), cpu_ans_enabled=True)
    manager._tensor_manager = tensor_manager
    manager._cleanup_blocked = True
    model = torch.nn.Linear(2, 2, bias=False)
    manager._model = model
    expected = model.weight.detach().clone()
    manager._failed_state_takeover_parameter_data = [(model.weight, model.weight.detach())]
    model.weight.data = torch.empty(0)
    resources = planning._CalibrationResources(pinner, Mock(spec=torch.cuda.Stream), None, [pinner.allocate(17)])
    tensor_manager._ans_planning_cleanup = planning.CalibrationCleanupError(resources)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(
                "flextensor.offload_manager.set_tensor_data", Mock(side_effect=RuntimeError("injected restore failure"))
            )
            with pytest.raises(RuntimeError, match="cleanup is incomplete"):
                manager.release()
            assert manager._tensor_manager is tensor_manager and manager._cleanup_blocked
            assert pinner.registry and resources.payloads and model.weight.numel() == 0
            assert manager._failed_state_takeover_parameter_data
        manager.release()
        assert manager._tensor_manager is None and not manager._cleanup_blocked
        assert not pinner.registry and not resources.payloads
        torch.testing.assert_close(model.weight, expected, rtol=0, atol=0)
    finally:
        manager.release()


def test_model_swap_cannot_drop_previous_model_or_plan_before_pending_cleanup_succeeds() -> None:
    from flextensor.compression import planning
    from flextensor.core.transfer import TransferStreamSynchronizationError

    manager = _restoring_manager(computed=True)
    previous, replacement = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
    manager.model = previous
    manager._non_offloaded_tensors_moved = True
    manager._ans_plan = {"a": True}
    stream = Mock(spec=torch.cuda.Stream)
    resources = planning._CalibrationResources(manager.host_pinner, stream, previous.weight.detach())
    manager._ans_planning_cleanup = pending = planning.CalibrationCleanupError(resources)
    stream.synchronize.side_effect = RuntimeError("injected pending calibration")
    with pytest.raises(TransferStreamSynchronizationError):
        manager.set_model(replacement)
    assert manager.model is previous and manager._non_offloaded_tensors_moved
    assert manager._ans_plan == {"a": True} and manager._ans_planning_cleanup is pending
    stream.synchronize.side_effect = None
    manager.set_model(replacement)
    assert manager.model is replacement and not manager._non_offloaded_tensors_moved
    assert manager._ans_plan is None and manager._ans_planning_cleanup is None
    assert resources.source is None


def test_unplanned_replan_drops_the_previous_plan() -> None:
    manager = _restoring_manager(computed=True)
    manager._ans_plan = {"a": True}
    manager._record_ans_plan(Mock(spec=["strategy_map", "block_data"]))
    assert manager._ans_plan is None and manager._ans_strategy_computed


class _PlanCapturedError(Exception):
    pass


@pytest.mark.parametrize("kind", ["raw_block_transfer", "allocation_block_transfer"])
def test_plan_follows_transfers_moved_into_an_empty_layer(kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Rearranging renames transfers; each block keeps the decision planned for its own tensors."""
    import flextensor.tensor_manager as tensor_manager

    def layer(label: str, *, empty: bool = False) -> LayerStatistics:
        tensor = TensorStatistics(tensor_id=int(label[1]), name=f"{label}.weight", size_bytes=1024, load_time_ms=0.1)
        return LayerStatistics(label=label, duration=1.0, tensors=[] if empty else [tensor])

    stats = [layer("l0"), layer("l1"), layer("l2", empty=True), layer("l3"), layer("l4")]
    by_label = {stat.label: stat.tensors for stat in stats}
    # Each transfer loads the next computing layer's tensors; l2 has none, so l1 has nothing to transfer.
    strategy = {"l0": by_label["l1"], "l2": by_label["l3"], "l3": by_label["l4"]}
    plan = {"l0": True, "l2": False, "l3": True}
    planned = {frozenset(t.tensor_id for t in strategy[label]): use_ans for label, use_ans in plan.items()}
    manager = TensorManager.__new__(TensorManager)
    manager.__dict__.update(
        stats=stats,
        load_strategy=strategy,
        _ans_plan=plan,
        rearrange_transfers=True,
        min_compute_transfer_gap=1,
        tensor_manager_load_strategy=NthLayerStrategy(1),
        tensors_map={},
        device_gpu=torch.device("cuda:0"),
        host_pinner=NoOpHostPinner(),
        cpu_ans_enabled=True,
        load_from_shm=False,
        use_shm=False,
        shm_namespace=None,
        shm_owner=False,
        gpu_blocks=None,
    )
    captured = {}

    def capture(self: TensorManager, controller: object, data: LoaderInputData) -> None:
        captured.update(self._ans_block_plan(controller, data) or {})
        raise _PlanCapturedError

    monkeypatch.setattr(TensorManager, "_configure_cpu_ans", capture)
    monkeypatch.setattr(tensor_manager, "RawBlockController", Mock())
    monkeypatch.setattr(tensor_manager, "AllocationBlockController", Mock())
    data = LoaderInputData(
        allocation_ordered={0: ["l0", "l3"], 1: ["l2"]},
        label_to_block_id={"l0": 0, "l2": 1, "l3": 0},
        transfer_to_compute_map={"l0": "l1", "l2": "l3", "l3": "l4"},
        label_to_size_map=dict.fromkeys(strategy, 1024),
        block_sizes={0: 1024, 1: 1024},
    )
    setup = manager._setup_raw_block_loader if kind == "raw_block_transfer" else manager._setup_allocation_block_loader
    with pytest.raises(_PlanCapturedError):
        setup(data)

    assert set(manager.load_strategy) != set(strategy), "no transfer moved; the test needs a remap"
    loaded = {label: frozenset(t.tensor_id for t in tensors) for label, tensors in manager.load_strategy.items()}
    assert captured == {label: planned[tensors] for label, tensors in loaded.items()}


def test_planning_is_the_default_and_inert_without_cpu_ans() -> None:
    assert OffloadConfig().cpu_ans_planning is True
    assert OffloadConfig(cpu_ans_planning=True).cpu_ans_enabled is False
    manager = TensorManager(
        device_gpu=torch.device("cpu"), pinned_memory=False, tensor_manager_load_strategy=NthLayerStrategy(1)
    )
    assert manager.cpu_ans_planning is False
    with pytest.raises(ValueError, match="cpu_ans_verify_plan requires cpu_ans_planning=True"):
        OffloadConfig(cpu_ans_planning=False, cpu_ans_verify_plan=True)


@pytest.mark.parametrize("cpu_ans", [True, False])
def test_offload_strategy_budget_reserves_the_codec_like_state_planning(
    cpu_ans: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from flextensor import tensor_manager

    manager = _restoring_manager(computed=True)
    manager.cpu_ans_enabled = cpu_ans
    manager.stats = [LayerStatistics(label="0", duration=1.0, tensors=[])]
    reserve = Mock(return_value=1 << 30)
    monkeypatch.setattr(tensor_manager, "ans_codec_reserve_bytes", reserve)

    assert manager._reserve_ans_codec(4 << 30) == (3 << 30 if cpu_ans else 4 << 30)
    assert manager._reserve_ans_codec(None) is None
    if cpu_ans:
        reserve.assert_called_once_with(manager.ans_buffer_bytes, manager.stats, manager.device_gpu)
        with pytest.raises(RuntimeError, match="ans_codec_bytes=1073741824"):
            manager._reserve_ans_codec(1 << 30)
    else:
        reserve.assert_not_called()


@pytest.mark.parametrize(
    "change",
    [
        {"sha256": "bad"},
        {"buffer_bytes": CHUNK_BYTES},
        {"buffer_bytes": True},
        {"metadata": _metadata(count=11).to_dict()},
    ],
)
def test_invalid_live_descriptors_rejected(change: dict[str, object]) -> None:
    state = _state()
    state.ans_block_descriptors["a"].update(change)
    with pytest.raises(ValueError):
        state.validate_internal()


def test_live_descriptor_size_ignores_duplicate_tensor_stats() -> None:
    state = _state()
    stat = state.load_strategy["a"][0]
    state.load_strategy["a"] = [stat, stat]
    state.label_to_size_map = {"a": 2 * stat.size_bytes}
    state.block_sizes = {0: 2 * stat.size_bytes}
    state.validate_internal()


def test_shared_capacity_mismatch_rejected_before_cuda() -> None:
    controller, _ = _raw_controller()
    try:
        with pytest.raises(ValueError, match="creator's ans_buffer_bytes"):
            CpuAnsTransfer(controller, 3 << 20, None, follower=True, descriptors=_state().ans_block_descriptors)
    finally:
        controller.shutdown()
