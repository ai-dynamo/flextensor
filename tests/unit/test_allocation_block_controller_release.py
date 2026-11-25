# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``AllocationBlockController`` source-weight release semantics.

The inference loader frees each source weight in ``tensors_map`` right after
copying it into its pinned CPU block (``release_tensor_memory=True``) to keep
peak host memory low. The compiled-offload strategy re-plan path needs the
opposite for its first, profiling-phase build: the source weights must survive so
a corrected, destructive loader can be rebuilt from them. These tests pin both
behaviours.
"""

import weakref
from unittest.mock import Mock

import pytest
import torch

from flextensor.collectors import TensorStatistics
from flextensor.host_pinning import make_host_pinner
from flextensor.loaders import AllocationBlockController
from flextensor.shared_gpu_blocks import SharedGpuBlocks


def _tensor_stats(tensor_id: int, size_bytes: int) -> TensorStatistics:
    return TensorStatistics(tensor_id=tensor_id, name=f"t{tensor_id}", size_bytes=size_bytes, load_time_ms=0.0)


def _build_controller(
    *, release_tensor_memory: bool, pool: SharedGpuBlocks | None = None, nbytes: int = 64
) -> tuple[AllocationBlockController, dict[int, torch.Tensor]]:
    label = "model.layers.0"
    src = torch.arange(nbytes, dtype=torch.uint8)
    tensors_map = {1: src}
    controller = AllocationBlockController(
        allocation_ordered={0: [label]},
        device_gpu=torch.device("cpu"),
        tensors_map=tensors_map,
        strategy_map={label: [_tensor_stats(tensor_id=1, size_bytes=nbytes)]},
        label_to_block_id={label: 0},
        host_pinner=make_host_pinner(False, "torch"),
        release_tensor_memory=release_tensor_memory,
        shared_gpu_blocks=pool,
    )
    return controller, tensors_map


def test_release_tensor_memory_true_empties_source_weight() -> None:
    """Inference default: the source weight is freed after the block copy."""
    _controller, tensors_map = _build_controller(release_tensor_memory=True)
    assert tensors_map[1].numel() == 0


def test_release_tensor_memory_false_preserves_source_weight() -> None:
    """Re-plan path: the source weight survives the (non-destructive) build."""
    _controller, tensors_map = _build_controller(release_tensor_memory=False)
    assert tensors_map[1].numel() == 64
    # Bytes are intact, so a subsequent destructive rebuild reads real weights.
    assert torch.equal(tensors_map[1], torch.arange(64, dtype=torch.uint8))


def test_release_tensor_memory_defaults_to_true() -> None:
    """Default must stay destructive so existing inference behaviour is unchanged."""
    label = "model.layers.0"
    nbytes = 32
    tensors_map = {1: torch.ones(nbytes, dtype=torch.uint8)}
    AllocationBlockController(
        allocation_ordered={0: [label]},
        device_gpu=torch.device("cpu"),
        tensors_map=tensors_map,
        strategy_map={label: [_tensor_stats(tensor_id=1, size_bytes=nbytes)]},
        label_to_block_id={label: 0},
        host_pinner=make_host_pinner(False, "torch"),
    )
    assert tensors_map[1].numel() == 0


def test_release_gpu_blocks_drops_all_gpu_references() -> None:
    """``release_gpu_blocks`` must clear every map that aliases the GPU blocks.

    The re-plan calls this to return the first loader's GPU segments to the
    caching allocator before the rebuild; any surviving reference would defeat
    the ~1x peak-memory guard.
    """
    controller, _tensors_map = _build_controller(release_tensor_memory=False)
    # Sanity: the build populated the GPU view maps.
    assert controller.label_to_gpu_block
    assert controller.block_map_gpu
    assert controller.gpu_block_view_map
    assert controller.label_to_tensor_views_map
    assert controller.tensor_id_to_view_map

    controller.release_gpu_blocks()

    assert controller.label_to_gpu_block == {}
    assert controller.block_map_gpu == {}
    assert controller.gpu_block_view_map == {}
    assert controller.label_to_tensor_views_map == {}
    assert controller.tensor_id_to_view_map == {}


@pytest.mark.parametrize("deferred", [False, True])
def test_last_controller_releases_pool_and_allows_larger_reuse(deferred) -> None:
    pool = SharedGpuBlocks(device="cpu", defer_allocation=deferred)
    a, _ = _build_controller(release_tensor_memory=False, pool=pool)
    b, _ = _build_controller(release_tensor_memory=False, pool=pool)
    if deferred:
        pool.allocate()
    size = pool.allocated_bytes
    storage = pool.storage
    storage_ref = weakref.ref(storage)
    a.shutdown()
    a.shutdown()
    assert pool.storage is storage
    b.schedule_transfer("model.layers.0", non_blocking=False)
    assert torch.equal(b.tensor_id_to_view_map[1], torch.arange(64, dtype=torch.uint8))
    b.shutdown()
    assert pool.storage is None
    assert pool.allocated_bytes == 0
    del storage
    assert storage_ref() is None
    c, _ = _build_controller(release_tensor_memory=False, pool=pool, nbytes=size * 2)
    if deferred:
        pool.allocate()
    assert pool.allocated_bytes >= size * 2
    c.shutdown()
    assert pool.storage is None


def test_failed_controller_does_not_detach_other_clients() -> None:
    pool = SharedGpuBlocks(device="cpu", max_bytes=256)
    a, _ = _build_controller(release_tensor_memory=False, pool=pool)
    with pytest.raises(ValueError, match="cannot grow"):
        _build_controller(release_tensor_memory=False, pool=pool, nbytes=1024)
    assert pool.allocated_bytes == 256
    a.shutdown()
    assert pool.storage is None
    assert pool.max_bytes == 256
    with pytest.raises(ValueError, match="max_bytes"):
        _build_controller(release_tensor_memory=False, pool=pool, nbytes=1024)
    assert pool.storage is None


@pytest.mark.parametrize("ans_enabled", [False, True])
@pytest.mark.parametrize("fail_commit", [False, True])
def test_deferred_readiness_is_published_only_after_commit(
    monkeypatch: pytest.MonkeyPatch, ans_enabled: bool, fail_commit: bool
) -> None:
    pool = SharedGpuBlocks(device="cpu", defer_allocation=True)
    controller, tensors_map = _build_controller(release_tensor_memory=True, pool=pool)
    rollback = controller._construction_rollback
    commit = rollback.commit
    phases: list[str] = []

    def prepare(_stream: object, *, slots_ready: bool) -> None:
        assert slots_ready and not controller.shared_ready
        assert rollback._tensor_rollbacks
        phases.append("prepare")

    if ans_enabled:
        controller.ans_transfer = Mock(stream=Mock(spec=torch.cuda.Stream), prepare=Mock(side_effect=prepare))

    def bind() -> None:
        assert not controller.shared_ready
        assert controller.get_tensor_id_to_view_mapping() is controller.tensor_id_to_view_map
        assert controller.tensor_id_to_view_map and rollback._tensor_rollbacks
        phases.append("bind")

    def checked_commit() -> None:
        assert not controller.shared_ready
        assert controller._shared_model_binding is None
        assert rollback._tensor_rollbacks
        phases.append("commit")
        if fail_commit:
            raise RuntimeError("injected commit failure")
        commit()

    controller.defer_model_binding(bind)
    monkeypatch.setattr(rollback, "commit", checked_commit)
    try:
        if fail_commit:
            with pytest.raises(RuntimeError, match="injected commit failure"):
                pool.allocate()
            assert not controller.shared_ready and rollback._tensor_rollbacks
            controller.shutdown()
            assert torch.equal(tensors_map[1], torch.arange(64, dtype=torch.uint8))
        else:
            pool.allocate()
            assert controller.shared_ready and not rollback._tensor_rollbacks
        assert phases == (["prepare"] if ans_enabled else []) + ["bind", "commit"]
    finally:
        controller.shutdown()
    assert pool.storage is None


def test_failed_deferred_binding_can_be_released_and_reused(monkeypatch) -> None:
    pool = SharedGpuBlocks(device="cpu", defer_allocation=True)
    a, _ = _build_controller(release_tensor_memory=False, pool=pool)

    def fail(*args):
        raise ValueError("projection failed")

    monkeypatch.setattr(a, "_project_gpu_views", fail)
    with pytest.raises(ValueError, match="projection failed"):
        pool.allocate()
    a.shutdown()
    assert pool.storage is None
    b, _ = _build_controller(release_tensor_memory=False, pool=pool)
    pool.allocate()
    b.schedule_transfer("model.layers.0", non_blocking=False)
    assert torch.equal(b.tensor_id_to_view_map[1], torch.arange(64, dtype=torch.uint8))
    b.shutdown()


@pytest.mark.parametrize("deferred", [False, True])
def test_pool_stays_alive_until_failed_cleanup_is_retried(monkeypatch: pytest.MonkeyPatch, deferred: bool) -> None:
    pool = SharedGpuBlocks(device="cpu", defer_allocation=deferred)
    controller, _ = _build_controller(release_tensor_memory=False, pool=pool)
    other, _ = _build_controller(release_tensor_memory=False, pool=pool)
    if deferred:
        pool.allocate()
    block = controller._owned_blocks[-1]
    release = block.release

    def fail():
        raise RuntimeError("release failed")

    monkeypatch.setattr(block, "release", fail)
    try:
        with pytest.raises(RuntimeError, match="cleanup remains incomplete"):
            controller.shutdown()
        assert pool._clients == {controller._shared_layout_key, other._shared_layout_key}
        assert controller._owned_blocks == [block]
        other.schedule_transfer("model.layers.0", non_blocking=False)
        assert torch.equal(other.tensor_id_to_view_map[1], torch.arange(64, dtype=torch.uint8))
        other.shutdown()
        assert pool.storage is not None and pool._clients == {controller._shared_layout_key}
        monkeypatch.setattr(block, "release", release)
        controller.shutdown()
        assert pool.storage is None and pool._clients == set()
    finally:
        monkeypatch.setattr(block, "release", release)
        controller.shutdown()
        other.shutdown()


@pytest.mark.parametrize("mode", ["torch", "host_register"])
def test_shutdown_unregisters_cpu_blocks(registering_cudart, mode: str) -> None:
    """Re-plan and abort_construction() drop the controller through shutdown(); no CPU block may stay registered."""
    nbytes = 2 << 20
    label = "model.layers.0"
    controller = AllocationBlockController(
        allocation_ordered={0: [label]},
        device_gpu=torch.device("cpu"),
        tensors_map={1: torch.ones(nbytes, dtype=torch.uint8)},
        strategy_map={label: [_tensor_stats(tensor_id=1, size_bytes=nbytes)]},
        label_to_block_id={label: 0},
        host_pinner=make_host_pinner(True, mode),
    )
    assert registering_cudart.registered

    controller.shutdown()

    assert registering_cudart.registered == {}


def _bind_to_loader_views(controller: AllocationBlockController, tensors_map: dict[int, torch.Tensor]) -> None:
    for tensor_id, view in controller.get_tensor_id_to_view_mapping().items():
        tensors_map[tensor_id].data = view


def test_restore_tensor_data_keeps_source_values_after_shutdown() -> None:
    controller, tensors_map = _build_controller(release_tensor_memory=True)
    _bind_to_loader_views(controller, tensors_map)
    loader_storage = tensors_map[1].untyped_storage().data_ptr()

    controller.restore_tensor_data(tensors_map)
    restored_storage = tensors_map[1].untyped_storage().data_ptr()
    controller.restore_tensor_data(tensors_map)  # A repeated restore leaves rebound tensors alone.
    controller.shutdown()

    assert tensors_map[1].untyped_storage().data_ptr() == restored_storage != loader_storage
    assert torch.equal(tensors_map[1], torch.arange(64, dtype=torch.uint8))


def test_discard_tensor_data_detaches_tensors_without_copying() -> None:
    controller, tensors_map = _build_controller(release_tensor_memory=True)
    _bind_to_loader_views(controller, tensors_map)

    controller.discard_tensor_data(tensors_map)
    controller.shutdown()

    assert tensors_map[1].numel() == 0
    assert tensors_map[1].dtype == torch.uint8


def test_bind_model_waits_for_deferred_shared_slots() -> None:
    pool = SharedGpuBlocks(device="cpu", defer_allocation=True)
    controller, _tensors_map = _build_controller(release_tensor_memory=False, pool=pool)
    bound: list[int] = []
    try:
        controller.bind_model(lambda: bound.append(len(controller.tensor_id_to_view_map)))
        assert bound == []

        pool.allocate()

        assert bound == [1]
    finally:
        controller.shutdown()
