# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib
import json
import sys
import types
from types import SimpleNamespace

import pytest

from flextensor.config import OffloadConfig
from flextensor.contrib.vllm import _logging


@pytest.fixture()
def snapshot_module(monkeypatch, worker_module):
    monkeypatch.setattr(_logging, "safely_install_flextensor_logging_bridge", lambda: None)
    mem_utils = sys.modules["vllm.utils.mem_utils"]
    monkeypatch.setattr(mem_utils, "MemorySnapshot", type("MemorySnapshot", (), {}), raising=False)
    kv_cache = types.ModuleType("vllm.v1.kv_cache_interface")
    kv_cache.KVCacheConfig = type("KVCacheConfig", (), {})
    monkeypatch.setitem(sys.modules, "vllm.v1.kv_cache_interface", kv_cache)
    monkeypatch.delitem(sys.modules, "flextensor.contrib.vllm.snapshot", raising=False)

    return importlib.import_module("flextensor.contrib.vllm.snapshot"), worker_module


def test_snapshot_worker_extends_v2_worker(snapshot_module) -> None:
    snapshot, worker_module = snapshot_module

    assert issubclass(snapshot.FlexTensorSnapshotWorker, worker_module.FlexTensorOffloadWorker)


_LIFECYCLE_LABELS = [
    "after_init_device",
    "after_load_model",
    "after_determine_available_memory",
    "after_kv_cache_init",
    "after_compile_warmup",
]


class _MemorySnapshot:
    torch_peak = 1_000_000
    free_memory = 80_000_000_000
    total_memory = 85_899_345_920
    cuda_memory = 5_899_345_920
    torch_memory = 5_000_000_000
    non_torch_memory = 899_345_920
    timestamp = 1_708_185_000.0


def _snapshot_worker(monkeypatch, snapshot_module, class_name: str):
    snapshot, worker_module = snapshot_module
    monkeypatch.setattr(worker_module, "load_config", lambda **_kwargs: OffloadConfig(enabled=False))
    monkeypatch.setattr(snapshot, "MemorySnapshot", _MemorySnapshot)
    monkeypatch.setattr(snapshot, "capture_host_resources", dict)
    base = worker_module.Worker
    monkeypatch.setattr(base, "init_device", lambda self: None, raising=False)
    monkeypatch.setattr(base, "determine_available_memory", lambda self: 0, raising=False)
    monkeypatch.setattr(base, "initialize_from_config", lambda self, _kv_cache_config: None, raising=False)
    worker_cls = getattr(snapshot, class_name)
    worker = worker_cls.__new__(worker_cls)
    worker.rank = 0
    worker.local_rank = 0
    worker.device = SimpleNamespace(index=0)
    worker.vllm_config = SimpleNamespace(model_config=SimpleNamespace(model="Qwen/Qwen2.5-7B"))
    worker._events = []
    worker._failure = None
    return worker


@pytest.mark.parametrize("class_name", ["SnapshotWorker", "FlexTensorSnapshotWorker"])
def test_snapshot_worker_forwards_load_model_arguments(monkeypatch, snapshot_module, class_name) -> None:
    worker = _snapshot_worker(monkeypatch, snapshot_module, class_name)

    worker.load_model(load_dummy_weights=True)

    assert worker._load_dummy_weights is True


@pytest.mark.parametrize("class_name", ["SnapshotWorker", "FlexTensorSnapshotWorker"])
def test_snapshot_worker_dumps_once_after_full_lifecycle(monkeypatch, snapshot_module, tmp_path, class_name) -> None:
    worker = _snapshot_worker(monkeypatch, snapshot_module, class_name)
    monkeypatch.setenv("FT_VLLM_SNAPSHOT_OUTPUT_DIR", str(tmp_path))

    worker.init_device()
    worker.load_model()
    worker.determine_available_memory()
    worker.initialize_from_config(sys.modules["vllm.v1.kv_cache_interface"].KVCacheConfig())
    result = worker.compile_or_warm_up_model()

    assert result == "compilation-times"
    dumps = list(tmp_path.glob("gpu_snapshots_*.json"))
    assert len(dumps) == 1
    data = json.loads(dumps[0].read_text())
    assert data["worker_type"] == class_name
    assert [entry["label"] for entry in data["snapshots"]] == _LIFECYCLE_LABELS
