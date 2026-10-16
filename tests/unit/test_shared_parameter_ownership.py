# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reject cross-manager parameter ties before profiling or profile restoration."""

import copy
import gc
import uuid
import weakref

import pytest
import torch
from torch import nn

import flextensor as ft


@pytest.fixture(autouse=True)
def mock_cuda_device_properties():
    """Use actual device capabilities for the GPU regressions."""
    yield


def _model():
    return nn.Sequential(*[nn.Linear(128, 128, bias=False) for _ in range(3)]).eval()


@torch.no_grad()
def _prepare(model, name, inputs):
    for _ in range(ft.get_offload_manager(name).iters_before_inference):
        model(inputs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("prepared", [False, True])
@pytest.mark.parametrize("source", ["fresh", "profile", "state"])
@pytest.mark.parametrize("sharing", ["parameter", "module"])
def test_shared_parameter_rejected_before_candidate_mutation(prepared, source, sharing, tmp_path):
    names = [f"shared_param_{uuid.uuid4().hex}" for _ in range(3)]
    config = ft.OffloadConfig(
        include_patterns=["*"],
        residency="full_model",
        keep_resident_weights=False,
        discovery_iters=1,
        profiling_iters=1,
    )
    a, b = _model(), _model()
    if sharing == "module":
        b[1] = a[1]
    else:
        b[1].weight = a[1].weight
    reference_a, reference_b = copy.deepcopy(a).cuda(), copy.deepcopy(b).cuda()
    inputs = torch.randn(2, 128, device="cuda")
    pool = ft.SharedGpuBlocks(device="cuda:0", defer_allocation=True)
    try:
        if source != "fresh":
            seed = ft.offload(_model(), config=config, name=names[2])
            _prepare(seed, names[2], inputs)
            state = ft.get_offload_manager(names[2]).get_tensor_manager().export_state()
            ft.save_profile(str(tmp_path), name=names[2])
            ft.release(names[2])
        proxy = ft.offload(a, config=config, name=names[0], gpu_blocks=pool)
        if prepared:
            _prepare(proxy, names[0], inputs)
        before = [(p, p.data_ptr(), p.shape) for p in b.parameters()]
        hooks = [dict(module._forward_hooks) for module in a.modules()]
        with pytest.raises(ValueError, match="must not share Parameter objects"):
            if source == "fresh":
                ft.offload(b, config=config, name=names[1], gpu_blocks=pool)
            elif source == "state":
                ft.offload_from_state(b, state, config=config.model_copy(update={"gpu_blocks": pool}), name=names[1])
            else:
                ft.offload_from_profile(
                    b, str(tmp_path), config=config.model_copy(update={"gpu_blocks": pool}), name=names[1]
                )
        assert [(id(p), p.data_ptr(), p.shape) for p in b.parameters()] == [
            (id(p), pointer, shape) for p, pointer, shape in before
        ]
        ft.release(names[1])
        assert [dict(module._forward_hooks) for module in a.modules()] == hooks
        if not prepared:
            _prepare(proxy, names[0], inputs)
        pool.allocate()
        with torch.no_grad():
            torch.testing.assert_close(proxy(inputs), reference_a(inputs))
        ft.release(names[0])
        # Successful teardown must let the former peer acquire the same parameters.
        proxy_b = ft.offload(b, config=config, name=names[1], gpu_blocks=pool)
        _prepare(proxy_b, names[1], inputs)
        pool.allocate()
        with torch.no_grad():
            torch.testing.assert_close(proxy_b(inputs), reference_b(inputs))
    finally:
        for name in names:
            ft.release(name)
    assert pool.allocated_bytes == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("prefetch", [False, True])
def test_failed_copy_releases_lease_and_retry_refills(prefetch, monkeypatch):
    names = [f"copy_retry_{uuid.uuid4().hex}" for _ in range(2)]
    pool = ft.SharedGpuBlocks(device="cuda:0", defer_allocation=True)
    config = ft.OffloadConfig(
        include_patterns=["*"],
        residency="full_model",
        keep_resident_weights=False,
        discovery_iters=1,
        profiling_iters=1,
        load_strategy=ft.UniqueBlockPrefetchStrategy() if prefetch else None,
    )
    models = [_model(), _model()]
    references = [copy.deepcopy(model).cuda() for model in models]
    inputs = torch.randn(2, 128, device="cuda")
    try:
        proxies = [
            ft.offload(model, config=config, name=name, gpu_blocks=pool)
            for model, name in zip(models, names, strict=True)
        ]
        for proxy, name in zip(proxies, names, strict=True):
            _prepare(proxy, name, inputs)
        pool.allocate()
        controller = ft.get_offload_manager(names[0]).get_tensor_manager().tensor_layer_loader.allocation_controller
        original = controller.schedule_transfer
        copies = []

        def fail_second(*args, **kwargs):
            copies.append(args[0])
            if len(copies) == 2:
                raise RuntimeError("injected copy failure")
            return original(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(controller, "schedule_transfer", fail_second)
            with torch.no_grad(), pytest.raises(RuntimeError, match="injected copy failure"):
                proxies[0](inputs)
        assert pool._forward_owner is None
        assert not pool._slots_valid
        with torch.no_grad():
            for index in [0, 0, 1, 1, 0]:
                torch.testing.assert_close(proxies[index](inputs), references[index](inputs))
    finally:
        for name in names:
            ft.release(name)


def test_parameter_registration_preserves_local_ties_and_does_not_retain_models():
    pool = ft.SharedGpuBlocks(device="cpu")
    owner = ft.OffloadManager("parameter_registry")
    model = _model()
    model[2].weight = model[1].weight
    pool._register_model_parameters(owner, model)
    pool._register_model_parameters(owner, model)
    reference = weakref.ref(model[1].weight)
    del model
    gc.collect()
    assert reference() is None
    owner_reference = weakref.ref(owner)
    del owner
    gc.collect()
    assert owner_reference() is None
    assert not pool._model_parameters
