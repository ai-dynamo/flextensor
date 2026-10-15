# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Configuration round trips retain named pool identity without GPU allocation."""

import copy
import gc
import json
import uuid
import weakref
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import pytest
import torch
from pydantic import ValidationError

import flextensor as ft
from flextensor import OffloadConfig, OffloadManager, SharedGpuBlocks, SharedGpuPoolSpec


@pytest.fixture(autouse=True)
def mock_cuda_device_properties():
    """Use real device properties for the CUDA round-trip regression."""
    yield


def spec(**kwargs):
    return SharedGpuPoolSpec(**({"name": uuid.uuid4().hex, "device": "cuda:0"} | kwargs))


def test_json_roundtrip_and_copies_keep_spec_without_allocating():
    config = OffloadConfig(gpu_pool=spec(max_bytes=1024, defer_allocation=True))
    with patch("torch.empty", side_effect=AssertionError("Config must not allocate storage")):
        restored = OffloadConfig.model_validate_json(config.model_dump_json())
        deep = config.model_copy(update={"profiling_iters": 2}, deep=True)
        assert restored.gpu_pool == deep.gpu_pool == config.gpu_pool
        pool = restored.resolve_gpu_blocks()
        assert deep.resolve_gpu_blocks() is config.resolve_gpu_blocks() is pool
        assert pool.storage is None


def test_concurrent_resolution_and_live_conflict():
    description = spec(device="cpu", max_bytes=32)
    with ThreadPoolExecutor(max_workers=8) as executor:
        pools = list(executor.map(lambda _: description.get_or_create(), range(16)))
    assert all(pool is pools[0] for pool in pools)
    for update in ({"max_bytes": 64}, {"defer_allocation": True}, {"device": "cuda:0"}):
        with pytest.raises(ValueError, match="different specification"):
            description.model_copy(update=update).get_or_create()
    assert description.get_or_create() is pools[0]


def test_registry_does_not_keep_unused_pool_alive():
    description = spec(device="cpu", max_bytes=32)
    pool = description.get_or_create()
    reference = weakref.ref(pool)
    del pool
    gc.collect()
    assert reference() is None
    replacement = description.model_copy(update={"max_bytes": 64}).get_or_create()
    assert replacement.max_bytes == 64
    replacement.allocate()
    assert replacement.allocated_bytes == 64


@pytest.mark.parametrize(
    ("gpu_device", "pool_options"),
    [(1, {}), (0, {"device": "cuda:1"}), (1, {"device": "cuda"}), (0, {"device": "cpu"})],
)
def test_device_mismatch_rejected_before_pool_resolution(gpu_device, pool_options):
    description = spec(**pool_options)
    payload = {"gpu_device": gpu_device, "gpu_pool": description.model_dump()}
    with patch.object(SharedGpuPoolSpec, "get_or_create", side_effect=AssertionError("Must not resolve a pool")):
        with pytest.raises(ValidationError, match=r"gpu_pool\.device must match gpu_device"):
            OffloadConfig(gpu_device=gpu_device, gpu_pool=description)
        with pytest.raises(ValidationError, match=r"gpu_pool\.device must match gpu_device"):
            OffloadConfig.model_validate_json(json.dumps(payload))


@pytest.mark.parametrize("deep", [False, True])
def test_device_updates_require_matching_pool_and_preserve_original(deep):
    config = OffloadConfig(gpu_device=1, gpu_pool=spec(device="cuda:1"))
    other_pool = spec(device="cuda:2")
    for update in ({"gpu_device": 2}, {"gpu_pool": other_pool}):
        with pytest.raises(ValidationError, match=r"gpu_pool\.device must match gpu_device"):
            config.model_copy(update=update, deep=deep)
    updated = config.model_copy(update={"gpu_device": 2, "gpu_pool": other_pool}, deep=deep)
    restored = OffloadConfig.model_validate_json(updated.model_dump_json())
    assert restored.gpu_device == 2
    assert restored.gpu_pool.device == "cuda:2"
    assert config.gpu_device == 1
    assert config.gpu_pool.device == "cuda:1"


def test_default_and_normalized_cuda_devices_match_without_cuda_initialization():
    with patch("torch.cuda.init", side_effect=AssertionError("Config must not initialize CUDA")):
        assert OffloadConfig(gpu_pool=spec()).gpu_pool.device == "cuda:0"
        assert OffloadConfig(gpu_pool=spec(device="cuda")).gpu_pool.device == "cuda:0"


@pytest.mark.parametrize("deep", [False, True])
def test_spec_and_runtime_pool_are_mutually_exclusive_even_in_copies(deep):
    description, pool = spec(), SharedGpuBlocks(device="cpu")
    with pytest.raises(ValueError, match="either gpu_pool or gpu_blocks"):
        OffloadConfig(gpu_pool=description, gpu_blocks=pool)
    with pytest.raises(ValueError, match="either gpu_pool or gpu_blocks"):
        OffloadConfig(gpu_pool=description).model_copy(update={"gpu_blocks": pool}, deep=deep)
    with pytest.raises(ValueError, match="either gpu_pool or gpu_blocks"):
        OffloadConfig(gpu_blocks=pool).model_copy(update={"gpu_pool": description}, deep=deep)


@pytest.mark.parametrize(
    "update", [{"transfer_mode": "raw_block_transfer"}, {"shm_enabled": True, "shm_namespace": "x"}]
)
def test_spec_preserves_runtime_validation(update):
    config = OffloadConfig(gpu_pool=spec())
    with pytest.raises(ValueError):
        config.model_copy(update=update)


@pytest.mark.parametrize("values", [{"name": " "}, {"device": "meta"}, {"max_bytes": True}, {"max_bytes": 0}])
def test_invalid_spec(values):
    with pytest.raises((ValueError, ValidationError)):
        SharedGpuPoolSpec(**({"name": "test"} | values))


def test_managers_from_independent_json_configs_share_pool():
    config = OffloadConfig(gpu_pool=spec(max_bytes=32), pinned_memory=False)
    managers = [OffloadManager(uuid.uuid4().hex), OffloadManager(uuid.uuid4().hex)]
    try:
        for manager in managers:
            manager.set_config(OffloadConfig.model_validate_json(config.model_dump_json()))
            manager._initialize_tensor_manager()
            manager._register_shared_parameters(torch.nn.Linear(2, 2))
        pool = managers[0].get_tensor_manager().gpu_blocks
        assert managers[1].get_tensor_manager().gpu_blocks is pool
        assert all(manager._shared_parameter_pool is pool for manager in managers)
        assert copy.deepcopy(config).resolve_gpu_blocks() is pool
        assert pool.storage is None
    finally:
        for manager in managers:
            manager.release()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.no_grad()
def test_json_configs_share_real_cuda_storage_and_switch_models():
    description = SharedGpuPoolSpec(name=uuid.uuid4().hex, device="cuda:0", max_bytes=1024**2, defer_allocation=True)
    config = OffloadConfig(
        gpu_pool=description,
        residency="full_model",
        discovery_iters=1,
        profiling_iters=1,
        include_patterns=["0", "2"],
    )
    names = [uuid.uuid4().hex for _ in range(2)]
    x = torch.ones(2, 256, device="cuda")
    models, references = [], []
    try:
        for name in names:
            model = torch.nn.Sequential(torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Linear(256, 256)).eval()
            references.append(copy.deepcopy(model).cuda())
            proxy = ft.offload(model, config=OffloadConfig.model_validate_json(config.model_dump_json()), name=name)
            for _ in range(ft.get_offload_manager(name).iters_before_inference):
                proxy(x)
            models.append(proxy)
        pool = description.get_or_create()
        assert all(ft.get_offload_manager(name).get_tensor_manager().gpu_blocks is pool for name in names)
        pool.allocate()
        for index in (0, 1, 0):
            torch.testing.assert_close(models[index](x), references[index](x))
            controller = (
                ft.get_offload_manager(names[index]).get_tensor_manager().tensor_layer_loader.allocation_controller
            )
            assert controller.block_map_gpu
            assert all(
                view.untyped_storage().data_ptr() == pool.storage.data_ptr()
                for view in controller.block_map_gpu.values()
            )
    finally:
        for name in names:
            ft.release(name)
