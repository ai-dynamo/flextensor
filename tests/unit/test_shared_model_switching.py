# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Numerical model switching through real shared storage and transfer loaders."""

from contextlib import ExitStack
from itertools import pairwise
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch import nn
from torch.nn import functional

from flextensor.collectors import LayerStatistics, TensorStatistics
from flextensor.host_pinning import NoOpHostPinner
from flextensor.loaders import AllocationBlockController, PreallocatedBatchTransferTensorLoaderReordered
from flextensor.shared_gpu_blocks import SharedGpuBlocks

_PHASES = [(0, 3), (1, 4), (2, 2), (0, 3), (1, 2)]
_SHAPES = [(8, 12, 8), (8, 24, 16, 12, 8), (8, 16, 24, 8)]


class _SharedMLP:
    def __init__(self, shape, resident, pool, seed):
        generator = torch.Generator().manual_seed(seed)
        self.weights = [
            torch.randn(out_features, in_features, generator=generator) / in_features**0.5
            for in_features, out_features in pairwise(shape)
        ]
        self.reference = nn.Sequential(*[nn.Linear(w.shape[1], w.shape[0], bias=False) for w in self.weights]).to(
            pool.device
        )
        with torch.no_grad():
            for layer, weight in zip(self.reference, self.weights, strict=True):
                layer.weight.copy_(weight)
        labels = [f"layer.{i}" for i in range(len(self.weights) + 1)]
        slots = {label: i if resident else i % 2 for i, label in enumerate(labels[:-1])}
        allocation = {}
        for label, slot in slots.items():
            allocation.setdefault(slot, []).append(label)
        self.controller = AllocationBlockController(
            allocation_ordered=allocation,
            device_gpu=pool.device,
            tensors_map=dict(enumerate(self.weights)),
            strategy_map={
                label: [
                    TensorStatistics(tensor_id=i, name=label, size_bytes=w.numel() * w.element_size(), load_time_ms=0)
                ]
                for i, (label, w) in enumerate(zip(labels[:-1], self.weights, strict=True))
            },
            label_to_block_id=slots,
            host_pinner=NoOpHostPinner(),
            release_tensor_memory=False,
            shared_gpu_blocks=pool,
        )
        self.transfers = []
        original = self.controller.schedule_transfer

        def record(label, non_blocking=True):
            self.transfers.append(label)
            original(label, non_blocking=non_blocking)

        self.controller.schedule_transfer = record
        self.loader = PreallocatedBatchTransferTensorLoaderReordered(
            layer_stats=[LayerStatistics(label=label, tensors=[], duration=1.0) for label in labels],
            device_gpu=pool.device,
            label_to_block_id=slots,
            transfer_to_compute_map=dict(pairwise(labels)),
            allocation_controller=self.controller,
            unique_resident=bool(resident),
            gpu_blocks=pool,
            pipelined_fill=resident == "prefetch",
        )
        self.labels = labels
        self.resident = resident

    def __call__(self, x):
        views = self.controller.get_tensor_id_to_view_mapping()
        # The first trap prefetches the first matrix; subsequent traps consume it.
        for i, label in enumerate(self.labels):
            self.loader.enter(label)
            if i:
                x = functional.linear(x, views[i - 1])
            self.loader.exit(label)
        return x


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
@pytest.mark.parametrize(
    "residency",
    [(False, False, False), (True, True, True), ("prefetch", "prefetch", "prefetch"), (False, True, False)],
    ids=["streaming", "full-model", "prefetch", "mixed"],
)
@pytest.mark.parametrize("deferred", [False, True], ids=["immediate", "deferred"])
@pytest.mark.parametrize("pipeline", [False, True], ids=["repeated-switching", "pipeline"])
def test_shared_models_preserve_outputs_and_transfer_counts(device, residency, pipeline, deferred):
    pool = SharedGpuBlocks(device=device, max_bytes=None if deferred else 64 * 1024, defer_allocation=deferred)
    with ExitStack() as stack:
        if device == "cpu":
            # Exercise real packing, copies and loader state on CPU; only CUDA primitives are mocked.
            stack.enter_context(patch("torch.cuda.Stream", return_value=MagicMock()))
            stack.enter_context(patch("torch.cuda.current_stream", return_value=MagicMock()))
            stack.enter_context(patch("torch.cuda.stream", return_value=MagicMock()))
        models = []
        try:
            for i, (shape, resident) in enumerate(zip(_SHAPES, residency, strict=True)):
                models.append(_SharedMLP(shape, resident, pool, seed=100 + i))
            assert all(not model.transfers for model in models)
            if deferred:
                assert pool.storage is None
                with pytest.raises(RuntimeError, match=r"pool\.allocate"):
                    models[0](torch.zeros(3, 8, device=device))
                pool.allocate()
                pool.allocate()  # Idempotent: addresses must remain stable.
            storage_ptr = pool.storage.data_ptr()
            assert all(
                view.untyped_storage().data_ptr() == storage_ptr
                for model in models
                for view in model.controller.get_tensor_id_to_view_mapping().values()
            )
            previous = None
            x = torch.randn(3, 8, generator=torch.Generator().manual_seed(42)).to(device)
            phases = [(0, 1), (1, 1), (2, 1)] if pipeline else _PHASES
            expected_pipeline = x
            with torch.no_grad():
                for owner, count in phases:
                    model = models[owner]
                    for iteration in range(count):
                        value = x if pipeline else x + iteration / 10
                        expected = model.reference(expected_pipeline if pipeline else value)
                        before = len(model.transfers)
                        actual = model(value)
                        torch.testing.assert_close(actual, expected)
                        expected_copies = len(model.weights) if not model.resident or previous != owner else 0
                        assert len(model.transfers) - before == expected_copies
                        assert pool.storage.data_ptr() == storage_ptr
                        if pipeline:
                            x = actual
                            expected_pipeline = expected
                        previous = owner
        finally:
            for model in models:
                model.loader.shutdown()
