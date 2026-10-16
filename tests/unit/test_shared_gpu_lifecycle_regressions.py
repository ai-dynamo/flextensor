# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared-pool lifecycle regressions using real CUDA streams and model weights."""

import uuid

import pytest
import torch
from torch import nn

import flextensor as ft

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.fixture(autouse=True)
def mock_cuda_device_properties():
    """Use actual CUDA properties instead of the unit-suite mock."""
    yield


class _Model(nn.Module):
    def __init__(self, factor):
        super().__init__()
        self.layer1 = nn.Linear(16, 16, bias=False)
        self.layer2 = nn.Linear(16, 16, bias=False)
        with torch.no_grad():
            self.layer1.weight.copy_(torch.eye(16))
            self.layer2.weight.copy_(torch.eye(16) * factor)
        self.fail = False

    def forward(self, x):
        x = self.layer1(x)
        if self.fail:
            raise ValueError("injected failure")
        return self.layer2(x)


@pytest.fixture
def prepared(request):
    options = getattr(request, "param", {})
    external = options.get("external", False)
    names = [f"shared_regression_{uuid.uuid4().hex}" for _ in range(2)]
    pool = ft.SharedGpuBlocks(device="cuda:0", defer_allocation=True)
    config = ft.OffloadConfig(
        residency="full_model",
        load_strategy=(
            ft.UniqueBlockPrefetchStrategy(threshold_mb=0.0)
            if options.get("prefetch", False)
            else ft.UniqueBlockResidentStrategy(threshold_mb=0.0)
        ),
        discovery_iters=1,
        profiling_iters=1,
        include_patterns=["layer1", "layer2"],
        external_compile=external,
        profile_mode="getter" if external else "view",
        piecewise_prefetch="error" if options.get("strict", False) else "warn",
    )
    x = torch.ones(2, 16, device="cuda")
    models = []
    try:
        for name, factor in zip(names, [2.0, 5.0], strict=True):
            proxy = ft.offload(_Model(factor).eval(), config=config, name=name, gpu_blocks=pool)
            with torch.no_grad():
                for _ in range(ft.get_offload_manager(name).iters_before_inference):
                    proxy(x)
            models.append(proxy)
        pool.allocate()
        yield models, names, pool, x
    finally:
        torch.cuda.synchronize()
        for name in names:
            ft.release(name)


@pytest.mark.parametrize("prepared", [{"external": True}], indirect=True)
@torch.no_grad()
def test_replan_rejection_preserves_shared_models(prepared):
    (a, b), names, pool, x = prepared
    for model in (a, b):
        model.layer1 = torch.compile(model.layer1, backend="eager", fullgraph=True)
        model.layer2 = torch.compile(model.layer2, backend="eager", fullgraph=True)
    manager = ft.get_offload_manager(names[0])
    loader = manager.get_tensor_manager().tensor_layer_loader
    storage = pool.storage
    assert not manager.strategy_replan_status.can_request
    assert manager.request_strategy_replan() == 0
    assert manager.get_tensor_manager().tensor_layer_loader is loader
    assert pool.storage is storage
    for model, factor in ((a, 2), (b, 5), (a, 2)):
        torch.testing.assert_close(model(x), x * factor)


@torch.no_grad()
def test_caught_capture_failure_releases_only_the_nested_claim(prepared):
    (a, b), _, pool, x = prepared
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        a(x)
        stream.synchronize()
        a.fail = True
        with ft.claim_memory(a):
            with pytest.raises(ValueError, match="injected failure"), torch.cuda.graph(graph, stream=stream):
                a(x)
            assert pool._lease_depth == 1
            with pytest.raises(RuntimeError, match="concurrent forwards"):
                b(x)
        assert pool._lease_depth == 0
        torch.testing.assert_close(b(x), x * 5)
        a.fail = False
        torch.testing.assert_close(a(x), x * 2)
    torch.cuda.current_stream().wait_stream(stream)
    del graph


@pytest.mark.parametrize("prepared", [{"prefetch": True, "strict": True}], indirect=True)
@pytest.mark.parametrize("nested", [False, True])
@torch.no_grad()
def test_partial_prefetch_is_joined_and_reused_by_explicit_claim(prepared, nested, monkeypatch):
    (a, b), names, pool, x = prepared
    loader = ft.get_offload_manager(names[0]).get_tensor_manager().tensor_layer_loader
    controller = loader.allocation_controller
    original = controller.schedule_transfer
    transfers = []

    def transfer(label, non_blocking=True):
        transfers.append(label)
        return original(label, non_blocking=non_blocking)

    monkeypatch.setattr(controller, "schedule_transfer", transfer)

    def consume():
        with ft.claim_memory(a):
            torch.testing.assert_close(a.layer2(x), x * 2)

    with ft.claim_memory(a, prepare_weights=False):
        torch.testing.assert_close(a.layer1(x), x)
        assert loader._transfer_runtime.is_active
        if nested:
            consume()
    assert not loader._transfer_runtime.is_active
    assert pool._lease_depth == 0
    if not nested:
        consume()
    assert len(transfers) == 1
    torch.testing.assert_close(b(x), x * 5)
    torch.testing.assert_close(a(x), x * 2)
    assert len(transfers) == 2
