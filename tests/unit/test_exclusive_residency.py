# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exclusive full-model residency: unique slots, skip-copy, shared uint8."""

from __future__ import annotations

import copy
import uuid
from contextlib import contextmanager
from itertools import pairwise
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch import nn

import flextensor
from flextensor.collectors import LayerStatistics, TensorStatistics
from flextensor.host_pinning import NoOpHostPinner
from flextensor.loaders import (
    AllocationBlockController,
    PreallocatedBatchTransferTensorLoader,
    PreallocatedBatchTransferTensorLoaderReordered,
    RawBlockController,
)
from flextensor.offload_manager import OffloadPhase
from flextensor.piecewise_prefetch_policy import PiecewisePrefetchPolicy
from flextensor.shared_gpu_blocks import SharedGpuBlocks
from flextensor.strategy import (
    GlobalOffloadStrategy,
    StrictRoundRobinAssignment,
    UniqueBlockPrefetchStrategy,
    UniqueBlockResidentStrategy,
)


def _tensor_stats(tensor_id: int, size_bytes: int) -> TensorStatistics:
    return TensorStatistics(tensor_id=tensor_id, name=f"t{tensor_id}", size_bytes=size_bytes, load_time_ms=0.0)


def _layer_stats(labels: list[str]) -> list[LayerStatistics]:
    return [LayerStatistics(label=label, tensors=[], duration=1.0) for label in labels]


@contextmanager
def _mocked_cuda_loader(
    *,
    labels: list[str],
    unique_resident: bool,
    gpu_blocks: SharedGpuBlocks | None,
    pipelined_fill: bool = False,
    reordered: bool = False,
):
    controller = MagicMock(spec=RawBlockController)
    compute_stream = MagicMock(name="compute")
    transfer_stream = MagicMock(name="transfer")
    compute_stream.record_event.return_value = MagicMock()
    transfer_stream.record_event.return_value = MagicMock()
    layer_stats = _layer_stats(labels)
    loader_class = (
        PreallocatedBatchTransferTensorLoaderReordered if reordered else PreallocatedBatchTransferTensorLoader
    )
    label_to_block_id = {label: index for index, label in enumerate(labels)}
    transfer_to_compute_map = {label: label for label in labels}
    if pipelined_fill:
        # Trap-ahead schedule: the last trap owns no block, the first one
        # carries the second trap's weights.
        loader_class = PreallocatedBatchTransferTensorLoaderReordered
        label_to_block_id = {label: index for index, label in enumerate(labels[:-1])}
        transfer_to_compute_map = dict(pairwise(labels))

    with (
        patch("torch.cuda.Stream", return_value=transfer_stream),
        patch("torch.cuda.current_stream", return_value=compute_stream),
        patch("torch.cuda.stream", return_value=MagicMock(__enter__=MagicMock(), __exit__=MagicMock())),
    ):
        loader = loader_class(
            layer_stats=layer_stats,
            # A real CUDA device (streams are mocked) so the fill takes the
            # async, event-recording path rather than blocking copies.
            device_gpu=torch.device("cuda:0"),
            label_to_block_id=label_to_block_id,
            transfer_to_compute_map=transfer_to_compute_map,
            allocation_controller=controller,
            unique_resident=unique_resident,
            gpu_blocks=gpu_blocks,
            pipelined_fill=pipelined_fill,
        )
        yield loader, controller


def _run_forward(loader: PreallocatedBatchTransferTensorLoader, labels: list[str]) -> None:
    for label in labels:
        loader.enter(label)
        loader.exit(label)


def test_streaming_one_to_one_assignment_still_copies_every_forward() -> None:
    """1:1 slots without unique_resident must not skip H2D (rotating tests use this)."""
    labels = ["L0", "L1"]
    with _mocked_cuda_loader(labels=labels, unique_resident=False, gpu_blocks=None) as (loader, controller):
        controller.schedule_transfer.reset_mock()
        _run_forward(loader, labels)
        first = controller.schedule_transfer.call_count
        _run_forward(loader, labels)
        assert controller.schedule_transfer.call_count == first * 2
        assert first == len(labels)


def test_private_unique_resident_fills_at_prepare_and_skips_later_forwards() -> None:
    labels = ["L0", "L1"]
    with _mocked_cuda_loader(labels=labels, unique_resident=True, gpu_blocks=None) as (loader, controller):
        fill_calls = controller.schedule_transfer.call_count
        assert fill_calls == len(labels)
        controller.schedule_transfer.reset_mock()
        _run_forward(loader, labels)
        assert controller.schedule_transfer.call_count == 0
        _run_forward(loader, labels)
        assert controller.schedule_transfer.call_count == 0


def test_shared_blocks_skip_constructor_preload_then_skip_after_fill() -> None:
    labels = ["L0", "L1"]
    gpu_blocks = SharedGpuBlocks(device="cpu", max_bytes=64)
    gpu_blocks.ensure_storage(8)
    with _mocked_cuda_loader(labels=labels, unique_resident=True, gpu_blocks=gpu_blocks) as (loader, controller):
        assert controller.schedule_transfer.call_count == 0
        loader.enter(labels[0])
        # Fill-and-join at first trap so compute does not race H2D.
        assert controller.schedule_transfer.call_count == len(labels)
        controller.schedule_transfer.reset_mock()
        loader.exit(labels[0])
        loader.enter(labels[1])
        loader.exit(labels[1])
        assert controller.schedule_transfer.call_count == 0
        _run_forward(loader, labels)
        assert controller.schedule_transfer.call_count == 0


def test_shared_blocks_owner_change_copies_again() -> None:
    labels = ["L0"]
    gpu_blocks = SharedGpuBlocks(device="cpu", max_bytes=64)
    gpu_blocks.ensure_storage(8)
    with (
        _mocked_cuda_loader(labels=labels, unique_resident=True, gpu_blocks=gpu_blocks) as (loader_a, controller_a),
        _mocked_cuda_loader(labels=labels, unique_resident=True, gpu_blocks=gpu_blocks) as (loader_b, controller_b),
    ):
        _run_forward(loader_a, labels)
        assert controller_a.schedule_transfer.call_count == 1
        _run_forward(loader_b, labels)
        assert controller_b.schedule_transfer.call_count == 1
        controller_b.schedule_transfer.reset_mock()
        _run_forward(loader_b, labels)
        assert controller_b.schedule_transfer.call_count == 0


def test_pipelined_fill_needs_the_reordered_loader() -> None:
    with pytest.raises(ValueError, match="pipelined_fill"):
        PreallocatedBatchTransferTensorLoader(
            layer_stats=_layer_stats(["L0"]),
            device_gpu=MagicMock(),
            label_to_block_id={},
            transfer_to_compute_map={},
            allocation_controller=MagicMock(spec=RawBlockController),
            unique_resident=True,
            pipelined_fill=True,
        )


def test_private_pipelined_fill_waits_per_trap_on_the_first_forward() -> None:
    labels = ["L0", "L1", "L2"]
    with _mocked_cuda_loader(
        labels=labels,
        unique_resident=True,
        gpu_blocks=None,
        pipelined_fill=True,
    ) as (loader, controller):
        # Nothing at prepare: the fill belongs to the forward it overlaps.
        assert controller.schedule_transfer.call_count == 0

        loader.enter(labels[0])
        # Every slot issued at the first trap, one event per consuming trap,
        # and no join — compute proceeds while later copies are in flight.
        assert controller.schedule_transfer.call_count == 2
        assert set(loader.scheduled_transfers) == {"L1", "L2"}
        assert loader._transfer_runtime.is_active
        controller.schedule_transfer.reset_mock()

        loader.exit(labels[0])
        for label in labels[1:]:
            loader.enter(label)
            loader.exit(label)
        assert controller.schedule_transfer.call_count == 0

        _run_forward(loader, labels)
        assert controller.schedule_transfer.call_count == 0


def test_shared_pipelined_fill_refills_on_owner_change() -> None:
    labels = ["L0", "L1", "L2"]
    gpu_blocks = SharedGpuBlocks(device="cpu", max_bytes=64)
    gpu_blocks.ensure_storage(8)
    with (
        _mocked_cuda_loader(labels=labels, unique_resident=True, gpu_blocks=gpu_blocks, pipelined_fill=True) as (
            loader_a,
            controller_a,
        ),
        _mocked_cuda_loader(labels=labels, unique_resident=True, gpu_blocks=gpu_blocks, pipelined_fill=True) as (
            loader_b,
            controller_b,
        ),
    ):
        assert controller_a.schedule_transfer.call_count == 0
        _run_forward(loader_a, labels)
        assert controller_a.schedule_transfer.call_count == 2
        controller_a.schedule_transfer.reset_mock()

        _run_forward(loader_a, labels)
        assert controller_a.schedule_transfer.call_count == 0

        _run_forward(loader_b, labels)
        assert controller_b.schedule_transfer.call_count == 2

        _run_forward(loader_a, labels)
        assert controller_a.schedule_transfer.call_count == 2


def test_shared_controller_packs_from_offset_zero_and_dedupes_memory() -> None:
    t0 = torch.arange(8, dtype=torch.float32)
    t1 = torch.arange(8, 16, dtype=torch.float32)
    expected0 = t0.clone()
    expected1 = t1.clone()
    gpu_blocks = SharedGpuBlocks(device="cpu")
    label0, label1 = "layer.0", "layer.1"
    controller = AllocationBlockController(
        allocation_ordered={0: [label0], 1: [label1]},
        device_gpu=torch.device("cpu"),
        tensors_map={1: t0, 2: t1},
        strategy_map={
            label0: [_tensor_stats(1, int(t0.numel() * t0.element_size()))],
            label1: [_tensor_stats(2, int(t1.numel() * t1.element_size()))],
        },
        label_to_block_id={label0: 0, label1: 1},
        host_pinner=NoOpHostPinner(),
        release_tensor_memory=False,
        shared_gpu_blocks=gpu_blocks,
    )
    storage = gpu_blocks.storage
    assert storage is not None
    assert controller.get_gpu_memory_bytes() == storage.untyped_storage().nbytes()

    controller.schedule_transfer(label0, non_blocking=False)
    controller.schedule_transfer(label1, non_blocking=False)
    views = controller.get_tensor_id_to_view_mapping()
    assert torch.equal(views[1], expected0)
    assert torch.equal(views[2], expected1)
    assert views[1].untyped_storage().data_ptr() == storage.untyped_storage().data_ptr()
    assert views[2].untyped_storage().data_ptr() == storage.untyped_storage().data_ptr()
    assert views[1].storage_offset() != views[2].storage_offset()

    too_big = SharedGpuBlocks(device="cpu")
    too_big.ensure_storage(8)
    with pytest.raises(ValueError, match="cannot grow"):
        AllocationBlockController(
            allocation_ordered={0: [label0], 1: [label1]},
            device_gpu=torch.device("cpu"),
            tensors_map={3: expected0.clone(), 4: expected1.clone()},
            strategy_map={
                label0: [_tensor_stats(3, int(expected0.numel() * expected0.element_size()))],
                label1: [_tensor_stats(4, int(expected1.numel() * expected1.element_size()))],
            },
            label_to_block_id={label0: 0, label1: 1},
            host_pinner=NoOpHostPinner(),
            release_tensor_memory=False,
            shared_gpu_blocks=too_big,
        )


class _TwoLayerMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer1 = nn.Linear(32, 32)
        self.layer2 = nn.Linear(32, 32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer2(torch.relu(self.layer1(x)))


def _full_model_config(*, prefetch: bool = False) -> flextensor.OffloadConfig:
    # Tiny linears are well under the default 0.1 MiB pack threshold.
    strategy = (
        UniqueBlockPrefetchStrategy(threshold_mb=0.0) if prefetch else UniqueBlockResidentStrategy(threshold_mb=0.0)
    )
    return flextensor.OffloadConfig(
        residency="full_model",
        load_strategy=strategy,
        discovery_iters=1,
        profiling_iters=1,
        include_patterns=["layer1", "layer2"],
    )


def _drive_to_inference(model: nn.Module, name: str, x: torch.Tensor) -> flextensor.OffloadManager:
    manager = flextensor.get_offload_manager(name)
    for _ in range(manager.iters_before_inference):
        with torch.no_grad():
            model(x)
    assert manager._current_phase == OffloadPhase.INFERENCE
    return manager


def _spy_schedule_transfer(manager: flextensor.OffloadManager) -> list[str]:
    controller = manager._tensor_manager.tensor_layer_loader.allocation_controller
    recorded: list[str] = []
    original = controller.schedule_transfer

    def _wrapped(label: str, non_blocking: bool = True) -> None:
        recorded.append(label)
        original(label, non_blocking=non_blocking)

    controller.schedule_transfer = _wrapped
    return recorded


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_private_unique_resident_offload_skips_h2d_after_prepare() -> None:
    name = f"exclusive_private_{uuid.uuid4().hex[:8]}"
    model = _TwoLayerMLP().eval()
    reference = copy.deepcopy(model).to("cuda").eval()
    x = torch.randn(4, 32, device="cuda")
    with torch.no_grad():
        expected = reference(x)

    try:
        proxy = flextensor.offload(model.cpu(), config=_full_model_config(), name=name)
        manager = _drive_to_inference(proxy, name, x)
        transfers = _spy_schedule_transfer(manager)
        with torch.no_grad():
            out1 = proxy(x)
            out2 = proxy(x)
        assert transfers == []
        torch.testing.assert_close(out1, expected)
        torch.testing.assert_close(out2, expected)
    finally:
        flextensor.release(name)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_pipelined_prefetch_fills_on_first_forward_then_skips() -> None:
    name = f"exclusive_prefetch_{uuid.uuid4().hex[:8]}"
    model = _TwoLayerMLP().eval()
    reference = copy.deepcopy(model).to("cuda").eval()
    x = torch.randn(4, 32, device="cuda")
    with torch.no_grad():
        expected = reference(x)

    try:
        proxy = flextensor.offload(model.cpu(), config=_full_model_config(prefetch=True), name=name)
        manager = _drive_to_inference(proxy, name, x)
        loader = manager._tensor_manager.tensor_layer_loader
        assert isinstance(loader, PreallocatedBatchTransferTensorLoaderReordered)
        # layer2's weights ride along with layer1's compute.
        assert loader.transfer_to_compute_map == {"layer1": "layer2"}

        transfers = _spy_schedule_transfer(manager)
        with torch.no_grad():
            out1 = proxy(x)
        assert transfers == ["layer1"]
        transfers.clear()
        with torch.no_grad():
            out2 = proxy(x)
        assert transfers == []
        torch.testing.assert_close(out1, expected)
        torch.testing.assert_close(out2, expected)
    finally:
        flextensor.release(name)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_pipelined_prefetch_refills_shared_blocks_after_swap() -> None:
    name_a = f"prefetch_a_{uuid.uuid4().hex[:8]}"
    name_b = f"prefetch_b_{uuid.uuid4().hex[:8]}"
    model_a = _TwoLayerMLP().eval()
    model_b = _TwoLayerMLP().eval()
    reference_a = copy.deepcopy(model_a).to("cuda").eval()
    reference_b = copy.deepcopy(model_b).to("cuda").eval()
    x = torch.randn(4, 32, device="cuda")
    with torch.no_grad():
        expected_a = reference_a(x)
        expected_b = reference_b(x)

    gpu_blocks = flextensor.SharedGpuBlocks(device="cuda:0")
    cfg = _full_model_config(prefetch=True)
    try:
        proxy_a = flextensor.offload(model_a.cpu(), config=cfg, name=name_a, gpu_blocks=gpu_blocks)
        proxy_b = flextensor.offload(model_b.cpu(), config=cfg, name=name_b, gpu_blocks=gpu_blocks)
        _drive_to_inference(proxy_a, name_a, x)
        _drive_to_inference(proxy_b, name_b, x)

        with torch.no_grad():
            out_a1 = proxy_a(x)
            out_a2 = proxy_a(x)
            out_b1 = proxy_b(x)
            out_a3 = proxy_a(x)
        torch.testing.assert_close(out_a1, expected_a)
        torch.testing.assert_close(out_a2, expected_a)
        torch.testing.assert_close(out_b1, expected_b)
        torch.testing.assert_close(out_a3, expected_a)
    finally:
        flextensor.release(name_a)
        flextensor.release(name_b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_two_tiny_models_share_gpu_blocks_skip_and_swap() -> None:
    name_a = f"exclusive_a_{uuid.uuid4().hex[:8]}"
    name_b = f"exclusive_b_{uuid.uuid4().hex[:8]}"
    model_a = _TwoLayerMLP().eval()
    model_b = _TwoLayerMLP().eval()
    reference_a = copy.deepcopy(model_a).to("cuda").eval()
    reference_b = copy.deepcopy(model_b).to("cuda").eval()
    x = torch.randn(4, 32, device="cuda")
    with torch.no_grad():
        expected_a = reference_a(x)
        expected_b = reference_b(x)

    gpu_blocks = flextensor.SharedGpuBlocks(device="cuda:0")
    cfg = _full_model_config()
    try:
        proxy_a = flextensor.offload(model_a.cpu(), config=cfg, name=name_a, gpu_blocks=gpu_blocks)
        proxy_b = flextensor.offload(model_b.cpu(), config=cfg, name=name_b, gpu_blocks=gpu_blocks)

        manager_a = _drive_to_inference(proxy_a, name_a, x)
        transfers_a = _spy_schedule_transfer(manager_a)
        with torch.no_grad():
            out_a1 = proxy_a(x)
        assert transfers_a
        first_fill = list(transfers_a)
        transfers_a.clear()
        with torch.no_grad():
            out_a2 = proxy_a(x)
        assert transfers_a == []
        torch.testing.assert_close(out_a1, expected_a)
        torch.testing.assert_close(out_a2, expected_a)

        _drive_to_inference(proxy_b, name_b, x)
        # B's inference prepare must not rewrite A's resident weights.
        with torch.no_grad():
            still_a = proxy_a(x)
        assert transfers_a == []
        torch.testing.assert_close(still_a, expected_a)

        manager_b = flextensor.get_offload_manager(name_b)
        transfers_b = _spy_schedule_transfer(manager_b)
        with torch.no_grad():
            out_b1 = proxy_b(x)
        assert transfers_b
        transfers_b.clear()
        with torch.no_grad():
            out_b2 = proxy_b(x)
        assert transfers_b == []
        torch.testing.assert_close(out_b1, expected_b)
        torch.testing.assert_close(out_b2, expected_b)

        transfers_a.clear()
        with torch.no_grad():
            out_a3 = proxy_a(x)
        assert transfers_a == first_fill
        torch.testing.assert_close(out_a3, expected_a)

        controller_a = manager_a._tensor_manager.tensor_layer_loader.allocation_controller
        views_a = controller_a.get_tensor_id_to_view_mapping()
        storage = gpu_blocks.storage
        assert storage is not None
        storage_ptr = storage.untyped_storage().data_ptr()
        assert all(view.untyped_storage().data_ptr() == storage_ptr for view in views_a.values())
        assert manager_a.get_gpu_memory_usage().blocks_bytes == gpu_blocks.allocated_bytes
        assert manager_b.get_gpu_memory_usage().blocks_bytes == gpu_blocks.allocated_bytes
    finally:
        flextensor.release(name_a)
        flextensor.release(name_b)


@pytest.mark.parametrize("resident_b", [False, True])
@pytest.mark.parametrize("reordered", [False, True])
def test_shared_streaming_refills_after_each_forward_and_owner_switch(resident_b: bool, reordered: bool) -> None:
    labels = ["L0", "L1"]
    pool = SharedGpuBlocks(device="cpu", max_bytes=64)
    with (
        _mocked_cuda_loader(labels=labels, unique_resident=False, gpu_blocks=pool, reordered=reordered) as (a, ca),
        _mocked_cuda_loader(labels=labels, unique_resident=resident_b, gpu_blocks=pool) as (b, cb),
    ):
        assert not a._unique_resident
        assert ca.schedule_transfer.call_count == 0
        with patch.object(a, "preload", wraps=a.preload) as preload:
            _run_forward(a, labels)
            first = ca.schedule_transfer.call_count
            assert first == len(labels)
            _run_forward(a, labels)
            assert ca.schedule_transfer.call_count == 2 * first
            _run_forward(b, labels)
            _run_forward(a, labels)
            assert ca.schedule_transfer.call_count == 3 * first
            assert preload.call_count == 3
            assert cb.schedule_transfer.call_count == len(labels)


def test_shared_streaming_layers_reuse_a_slot_sized_for_the_largest_layer() -> None:
    small = torch.arange(8, dtype=torch.float32)
    large = torch.arange(256, dtype=torch.float32) + 100
    pool = SharedGpuBlocks(device="cpu")
    controller = AllocationBlockController(
        allocation_ordered={0: ["small", "large"]},
        device_gpu=torch.device("cpu"),
        tensors_map={1: small, 2: large},
        strategy_map={
            "small": [_tensor_stats(1, small.numel() * small.element_size())],
            "large": [_tensor_stats(2, large.numel() * large.element_size())],
        },
        label_to_block_id={"small": 0, "large": 0},
        host_pinner=NoOpHostPinner(),
        release_tensor_memory=False,
        shared_gpu_blocks=pool,
    )
    assert controller.label_to_gpu_block["small"] is controller.label_to_gpu_block["large"]
    views = controller.get_tensor_id_to_view_mapping()
    assert views[1].data_ptr() == views[2].data_ptr()
    for label, tensor_id, expected in [("small", 1, small), ("large", 2, large), ("small", 1, small)]:
        controller.schedule_transfer(label, non_blocking=False)
        assert torch.equal(views[tensor_id], expected)
    controller.shutdown()


class _AllLayersStreamingStrategy(GlobalOffloadStrategy):
    """Exercise rotating slots independently of tiny-model profiling noise."""

    def compute(self, layer_stats, memory_stats=None, max_gpu_mem_bytes=None):
        layers = self._collect_layer_tensors(layer_stats, latency_priority=False)
        private_bytes = self._calculate_non_offloaded_memory(layer_stats, layers)
        return self._compute_with_assignment_strategy(
            layers, layer_stats, private_bytes, max_gpu_mem_bytes=max_gpu_mem_bytes
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("mode", ["streaming", "full_model", "prefetch", "mixed"])
@pytest.mark.parametrize("deferred", [False, True], ids=["immediate", "deferred"])
@pytest.mark.parametrize("source", ["fresh", "profile", "mixed"])
@pytest.mark.parametrize("keep_resident", [True, False])
def test_public_offload_three_models_repeated_switching(  # noqa: C901
    mode: str, deferred: bool, source: str, keep_resident: bool, tmp_path
) -> None:  # noqa: C901
    shapes = [(8, 12, 8), (8, 24, 16, 12, 8), (8, 16, 24, 8)]
    pool = flextensor.SharedGpuBlocks(
        device="cuda:0", max_bytes=None if deferred else 64 * 1024, defer_allocation=deferred
    )
    names = []
    proxies = []
    references = []
    transfers = []
    residents = []
    x = torch.randn(3, 8, device="cuda")
    try:
        for index, shape in enumerate(shapes):
            with torch.random.fork_rng():
                torch.manual_seed(300 + index)
                model = nn.Sequential(*[nn.Linear(a, b) for a, b in pairwise(shape)]).eval()
            references.append(copy.deepcopy(model).cuda())
            resident = mode in ("full_model", "prefetch") or (mode == "mixed" and index == 1)
            residents.append(resident)
            if mode == "prefetch":
                strategy = UniqueBlockPrefetchStrategy(threshold_mb=0.0)
            elif resident:
                strategy = UniqueBlockResidentStrategy(threshold_mb=0.0)
            else:
                strategy = _AllLayersStreamingStrategy(
                    n_blocks=2, threshold_mb=0.0, assignment_strategy=StrictRoundRobinAssignment()
                )
            config = flextensor.OffloadConfig(
                residency="full_model" if resident else "streaming",
                load_strategy=strategy if keep_resident or resident else None,
                keep_resident_weights=keep_resident,
                num_blocks=2,
                min_blocks=2,
                discovery_iters=1,
                profiling_iters=1,
                include_patterns=[str(i) for i in range(len(model))],
                gpu_blocks=pool,
            )
            name = f"switching_{index}_{uuid.uuid4().hex[:8]}"
            names.append(name)
            proxy = flextensor.offload(model, config=config, name=name, gpu_blocks=pool)
            manager = _drive_to_inference(proxy, name, x)
            if source == "profile" or (source == "mixed" and index % 2 == 0):
                directory = str(tmp_path / str(index))
                flextensor.save_profile(directory, name=name)
                flextensor.release(name)
                with torch.no_grad():
                    torch.testing.assert_close(model.cpu()(x.cpu()), references[-1](x).cpu())
                proxy = flextensor.offload_from_profile(
                    copy.deepcopy(references[-1]).cpu(), directory, config=config, name=name
                )
                manager = flextensor.get_offload_manager(name)
                assert manager._current_phase == OffloadPhase.INFERENCE
            proxies.append(proxy)
            loader = manager._tensor_manager.tensor_layer_loader
            assert loader.label_to_block_id, "The test must exercise offloaded weights"
            if not keep_resident:
                assert len(loader.allocation_controller.get_tensor_id_to_view_mapping()) == len(
                    list(references[-1].parameters())
                )
            transfers.append(_spy_schedule_transfer(manager))
        if deferred:
            assert pool.storage is None
            pool.allocate()
        previous = None
        fill_counts = {}
        with torch.no_grad():
            for owner, count in [(0, 3), (1, 4), (2, 2), (0, 3), (1, 2)]:
                for iteration in range(count):
                    value = x + iteration / 10
                    expected = references[owner](value)
                    before = len(transfers[owner])
                    actual = proxies[owner](value)
                    torch.testing.assert_close(actual, expected)
                    copies = len(transfers[owner]) - before
                    if residents[owner] and previous == owner:
                        assert copies == 0
                    else:
                        assert copies > 0
                        if owner in fill_counts:
                            assert copies == fill_counts[owner]
                        fill_counts[owner] = copies
                    previous = owner
        storage = pool.storage
        flextensor.release(names[0])
        assert pool.storage is storage
        with torch.no_grad():
            for owner in (1, 2, 1):
                torch.testing.assert_close(proxies[owner](x), references[owner](x))
    finally:
        for name in names:
            flextensor.release(name)
    assert pool.storage is None
    assert pool.allocated_bytes == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("mode", ["streaming", "full_model", "prefetch", "mixed"])
@pytest.mark.parametrize("keep_resident", [True, False])
def test_claim_memory_graphs_switch_models_and_streams(mode: str, keep_resident: bool) -> None:  # noqa: C901
    pool = flextensor.SharedGpuBlocks(device="cuda:0", defer_allocation=True)
    names, proxies, references, transfers, residents, slots = [], [], [], [], [], []
    streams, graphs, inputs, outputs = [], [], [], []
    x = torch.randn(3, 8, device="cuda")
    values = [x + i / 10 for i in range(4)]
    try:
        for index, shape in enumerate([(8, 12, 8), (8, 24, 16, 12, 8), (8, 16, 24, 8)]):
            with torch.random.fork_rng():
                torch.manual_seed(700 + index)
                model = nn.Sequential(*[nn.Linear(a, b) for a, b in pairwise(shape)]).eval()
            references.append(copy.deepcopy(model).cuda())
            resident = mode in ("full_model", "prefetch") or (mode == "mixed" and index == 1)
            residents.append(resident)
            if mode == "prefetch":
                strategy = UniqueBlockPrefetchStrategy(threshold_mb=0.0)
            elif resident:
                strategy = UniqueBlockResidentStrategy(threshold_mb=0.0)
            else:
                strategy = _AllLayersStreamingStrategy(
                    n_blocks=2, threshold_mb=0.0, assignment_strategy=StrictRoundRobinAssignment()
                )
            name = f"graphs_{index}_{uuid.uuid4().hex[:8]}"
            names.append(name)
            proxy = flextensor.offload(
                model,
                config=flextensor.OffloadConfig(
                    residency="full_model" if resident else "streaming",
                    load_strategy=strategy if keep_resident or resident else None,
                    keep_resident_weights=keep_resident,
                    num_blocks=2,
                    min_blocks=2,
                    discovery_iters=1,
                    profiling_iters=1,
                    include_patterns=[str(i) for i in range(len(model))],
                    gpu_blocks=pool,
                ),
                name=name,
            )
            manager = _drive_to_inference(proxy, name, x)
            slots.append(len(manager._tensor_manager.tensor_layer_loader.label_to_block_id))
            assert slots[-1] > 0
            transfers.append(_spy_schedule_transfer(manager))
            proxies.append(proxy)
        pool.allocate()
        expected = [[reference(value).detach() for value in values] for reference in references]
        for proxy in proxies:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            streams.append(stream)
            graph = torch.cuda.CUDAGraph()
            graphs.append(graph)
            with torch.cuda.stream(stream), torch.no_grad():
                static_input = x.clone()
                inputs.append(static_input)
                with flextensor.claim_memory(proxy):
                    proxy(static_input)
                stream.synchronize()
                with flextensor.claim_memory(proxy), torch.cuda.graph(graph, stream=stream):
                    outputs.append(proxy(static_input))

        results = []
        previous = 2  # The last capture claimed C.
        for owner, count in [(0, 3), (1, 4), (2, 2), (0, 3), (1, 2)]:
            for iteration in range(count):
                before = len(transfers[owner])
                target = [names[0], flextensor.get_offload_manager(names[1]), proxies[2]][owner]
                # Queue delayed reads, then switch owners without a host synchronization.
                with torch.cuda.stream(streams[owner]), torch.no_grad(), flextensor.claim_memory(target):
                    inputs[owner].copy_(values[iteration])
                    torch.cuda._sleep(2_000_000)
                    graphs[owner].replay()
                    results.append((outputs[owner].clone(), expected[owner][iteration]))
                copies = len(transfers[owner]) - before
                # Streaming H2D is in the graph; replay does not execute Python scheduling.
                assert copies == (slots[owner] if residents[owner] and previous != owner else 0)
                previous = owner
        for stream in streams:
            torch.cuda.current_stream().wait_stream(stream)
        for actual, reference in results:
            torch.testing.assert_close(actual, reference)
    finally:
        for stream in streams:
            stream.synchronize()
        graphs.clear()
        for name in names:
            flextensor.release(name)


@pytest.mark.parametrize("reordered", [False, True])
@pytest.mark.parametrize("prepare_weights", [False, True])
@pytest.mark.parametrize(
    "passes", [["encoder", "decoder", "decoder", "decoder"], ["encoder", "encoder"], ["decoder", "decoder"]]
)
def test_outer_claim_survives_partial_passes(reordered: bool, prepare_weights: bool, passes: list[str]) -> None:
    pool = SharedGpuBlocks(device="cpu")
    with (
        _mocked_cuda_loader(
            labels=["encoder", "decoder"], unique_resident=True, gpu_blocks=pool, reordered=reordered
        ) as (a, controller),
        _mocked_cuda_loader(labels=["encoder", "decoder"], unique_resident=True, gpu_blocks=pool) as (b, _),
    ):

        def claim():
            return a.claim_memory(prepare_weights=prepare_weights)

        for _ in range(2):
            before = controller.schedule_transfer.call_count
            with claim():
                assert controller.schedule_transfer.call_count - before == (2 if prepare_weights else 0)
                for label in passes:
                    _run_forward(a, [label])
                    with pytest.raises(RuntimeError, match="another lease"), b.claim_memory():
                        pytest.fail("A partial pass released the outer claim")
                assert controller.schedule_transfer.call_count - before == 2
            with b.claim_memory():
                _run_forward(b, ["encoder", "decoder"])


def test_caught_nested_failure_keeps_outer_claim_and_refills() -> None:
    pool = SharedGpuBlocks(device="cpu")
    with (
        _mocked_cuda_loader(labels=["encoder", "decoder"], unique_resident=True, gpu_blocks=pool) as (a, controller),
        _mocked_cuda_loader(labels=["encoder", "decoder"], unique_resident=True, gpu_blocks=pool) as (b, _),
    ):
        with a.claim_memory():
            with pytest.raises(ValueError, match="interrupted"), a.forward_memory():
                _run_forward(a, ["encoder"])
                raise ValueError("interrupted")
            with pytest.raises(RuntimeError, match="another lease"), b.claim_memory():
                pytest.fail("A caught nested error released the request claim")
            before = controller.schedule_transfer.call_count
            _run_forward(a, ["decoder"])
            assert controller.schedule_transfer.call_count - before == 2
        with b.claim_memory():
            _run_forward(b, ["encoder", "decoder"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("mode", ["streaming", "full_model", "prefetch"])
@pytest.mark.parametrize("transfer_mode", ["allocation_block_transfer", "raw_block_transfer"])
def test_single_layer_without_private_residency(mode: str, transfer_mode: str, tmp_path) -> None:
    name = f"single_layer_{uuid.uuid4().hex[:8]}"
    model = nn.Sequential(nn.Linear(8, 8)).eval()
    reference = copy.deepcopy(model).cuda()
    x = torch.randn(3, 8, device="cuda")
    config = flextensor.OffloadConfig(
        keep_resident_weights=False,
        residency="streaming" if mode == "streaming" else "full_model",
        load_strategy=UniqueBlockPrefetchStrategy() if mode == "prefetch" else None,
        transfer_mode=transfer_mode,
        discovery_iters=1,
        profiling_iters=1,
        include_patterns=["0"],
    )
    try:
        proxy = flextensor.offload(model, config=config, name=name)
        manager = _drive_to_inference(proxy, name, x)
        assert manager._tensor_manager.tensor_layer_loader.label_to_block_id
        with torch.no_grad():
            for i in range(3):
                torch.testing.assert_close(proxy(x + i), reference(x + i))
        if transfer_mode == "allocation_block_transfer":
            flextensor.save_profile(str(tmp_path), name=name)
            flextensor.release(name)
            proxy = flextensor.offload_from_profile(
                copy.deepcopy(reference).cpu(),
                str(tmp_path),
                config=config.model_copy(update={"keep_resident_weights": True}),
                name=name,
            )
            with torch.no_grad():
                torch.testing.assert_close(proxy(x), reference(x))
    finally:
        flextensor.release(name)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_loading_profile_rejects_private_residency_before_moving_weights(tmp_path) -> None:
    name = f"resident_profile_{uuid.uuid4().hex[:8]}"
    model = _TwoLayerMLP().eval()
    config = _full_model_config()
    x = torch.randn(2, 32, device="cuda")
    try:
        proxy = flextensor.offload(model, config=config, name=name)
        _drive_to_inference(proxy, name, x)
        flextensor.save_profile(str(tmp_path), name=name)
        flextensor.release(name)
        model.cpu()
        before = [tensor.detach().clone() for tensor in model.parameters()]
        with pytest.raises(ValueError, match="keep_resident_weights=False"):
            flextensor.offload_from_profile(
                model,
                str(tmp_path),
                config=config.model_copy(update={"keep_resident_weights": False}),
                name=name,
            )
        for tensor, expected in zip(model.parameters(), before, strict=True):
            assert tensor.device.type == "cpu"
            torch.testing.assert_close(tensor, expected)
    finally:
        flextensor.release(name)


def test_explicit_claim_releases_after_exception() -> None:
    pool = SharedGpuBlocks(device="cpu")
    with (
        _mocked_cuda_loader(labels=["L0"], unique_resident=True, gpu_blocks=pool) as (a, _),
        _mocked_cuda_loader(labels=["L0"], unique_resident=True, gpu_blocks=pool) as (b, _),
    ):
        with pytest.raises(ValueError, match="forward failed"), a.claim_memory():
            a.enter("L0")
            raise ValueError("forward failed")
        with b.claim_memory():
            _run_forward(b, ["L0"])
        with a.claim_memory():
            _run_forward(a, ["L0"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("before_last", [False, True])
@pytest.mark.parametrize("capture", [False, True])
def test_forward_exception_releases_shared_memory(before_last: bool, capture: bool) -> None:
    class FailingModel(_TwoLayerMLP):
        fail = False

        def forward(self, x):
            x = torch.relu(self.layer1(x))
            if self.fail and before_last:
                raise ValueError("forward interrupted")
            x = self.layer2(x)
            if self.fail:
                raise ValueError("forward interrupted")
            return x

    pool = SharedGpuBlocks(device="cuda:0", max_bytes=64 * 1024)
    names = [f"abort_{uuid.uuid4().hex[:8]}" for _ in range(2)]
    x = torch.randn(4, 32, device="cuda")
    try:
        a = flextensor.offload(
            FailingModel().eval(), config=_full_model_config(prefetch=True), name=names[0], gpu_blocks=pool
        )
        model_b = _TwoLayerMLP().eval()
        reference = copy.deepcopy(model_b).cuda()
        b = flextensor.offload(model_b, config=_full_model_config(), name=names[1], gpu_blocks=pool)
        _drive_to_inference(a, names[0], x)
        _drive_to_inference(b, names[1], x)
        with torch.no_grad():
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                a(x)
                stream.synchronize()
                a.fail = True
                with pytest.raises(ValueError, match="forward interrupted"):
                    if capture:
                        graph = torch.cuda.CUDAGraph()
                        with flextensor.claim_memory(a), torch.cuda.graph(graph, stream=stream):
                            a(x)
                    else:
                        a(x)
            torch.testing.assert_close(b(x), reference(x))
    finally:
        for name in names:
            flextensor.release(name)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("prepare_weights", [False, True])
@pytest.mark.parametrize("prefetch", [False, True])
def test_partial_model_calls_keep_request_claim_and_reuse_weights(prepare_weights: bool, prefetch: bool) -> None:
    pool = SharedGpuBlocks(device="cuda:0", defer_allocation=True)
    names = [f"partial_{uuid.uuid4().hex[:8]}" for _ in range(2)]
    models, references, proxies, transfers = [], [], [], []
    x = torch.randn(4, 32, device="cuda")
    try:
        for name in names:
            model = _TwoLayerMLP().eval()
            models.append(model)
            references.append(copy.deepcopy(model).cuda())
            proxy = flextensor.offload(model, config=_full_model_config(prefetch=prefetch), name=name, gpu_blocks=pool)
            proxies.append(proxy)
            manager = _drive_to_inference(proxy, name, x)
            transfers.append(_spy_schedule_transfer(manager))
        pool.allocate()
        with torch.no_grad():
            previous = None
            targets = [proxies[0], names[0], flextensor.get_offload_manager(names[1]), proxies[0]]
            for owner, target in zip((0, 0, 1, 0), targets, strict=True):
                other = 1 - owner
                before = len(transfers[owner])
                with flextensor.claim_memory(target, prepare_weights=prepare_weights):
                    assert (len(transfers[owner]) > before) == (prepare_weights and previous != owner)
                    torch.testing.assert_close(models[owner](x), references[owner](x))
                    filled = len(transfers[owner])
                    assert filled > 0
                    for _ in range(3):
                        torch.testing.assert_close(models[owner].layer2(x), references[owner].layer2(x))
                        with (
                            pytest.raises(RuntimeError, match="another lease"),
                            flextensor.claim_memory(proxies[other]),
                        ):
                            pytest.fail("Decoder-only calls released the request claim")
                    assert len(transfers[owner]) == filled
                    assert (filled > before) == (previous != owner)
                previous = owner
                # Also cover a request that never reaches the last trap.
                with flextensor.claim_memory(proxies[owner]):
                    torch.testing.assert_close(models[owner].layer1(x), references[owner].layer1(x))
    finally:
        for name in names:
            flextensor.release(name)


@pytest.mark.parametrize("prepare_weights", [False, True])
def test_request_claim_preserves_prefetch_and_decoder_reuse(prepare_weights: bool) -> None:
    labels = ["encoder", "decoder1", "decoder2"]
    pool = SharedGpuBlocks(device="cpu")
    with (
        _mocked_cuda_loader(labels=labels, unique_resident=True, gpu_blocks=pool, pipelined_fill=True) as (a, copies),
        a.claim_memory(prepare_weights=prepare_weights),
    ):
        assert copies.schedule_transfer.call_count == (2 if prepare_weights else 0)
        a.enter("encoder")
        assert copies.schedule_transfer.call_count == 2
        assert a._transfer_runtime.is_active is not prepare_weights
        a.exit("encoder")
        _run_forward(a, labels[1:])
        for _ in range(3):
            _run_forward(a, labels[1:])
        assert copies.schedule_transfer.call_count == 2


@pytest.mark.parametrize("abort", [False, True], ids=["partial", "aborted"])
def test_partial_prefetch_claim_allows_strict_owner_handoff(abort: bool) -> None:
    labels = ["encoder", "decoder1", "decoder2"]
    pool = SharedGpuBlocks(device="cpu")
    with (
        _mocked_cuda_loader(labels=labels, unique_resident=True, gpu_blocks=pool, pipelined_fill=True) as (a, copies_a),
        _mocked_cuda_loader(labels=labels, unique_resident=True, gpu_blocks=pool, pipelined_fill=True) as (b, copies_b),
    ):
        a.piecewise_prefetch_policy = PiecewisePrefetchPolicy(enabled=True, strict=True)
        b.piecewise_prefetch_policy = PiecewisePrefetchPolicy(enabled=True, strict=True)

        def partial_request() -> None:
            with a.claim_memory(prepare_weights=False):
                a.enter("encoder")
                a.exit("encoder")
                if abort:
                    raise ValueError("request cancelled")

        if abort:
            with pytest.raises(ValueError, match="request cancelled"):
                partial_request()
        else:
            partial_request()

        with b.claim_memory(prepare_weights=False):
            _run_forward(b, labels)
        with a.claim_memory(prepare_weights=False):
            _run_forward(a, labels)
        assert copies_b.schedule_transfer.call_count == 2
        assert copies_a.schedule_transfer.call_count == 4
