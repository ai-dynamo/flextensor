# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from flextensor.shared_gpu_blocks import SharedGpuBlocks


class _Owner:
    def __init__(self) -> None:
        self.joined = False

    def join_after_forward(self) -> None:
        self.joined = True


def test_ensure_storage_allocates_max_bytes_and_never_grows() -> None:
    gpu_blocks = SharedGpuBlocks(device="cpu", max_bytes=128)
    storage = gpu_blocks.ensure_storage(64)
    assert storage.numel() == 128
    assert gpu_blocks.ensure_storage(96) is storage
    with pytest.raises(ValueError, match="cannot grow"):
        gpu_blocks.ensure_storage(256)


def test_ensure_storage_without_max_bytes_locks_first_pack_size() -> None:
    gpu_blocks = SharedGpuBlocks(device="cpu")
    gpu_blocks.ensure_storage(32)
    with pytest.raises(ValueError, match="cannot grow"):
        gpu_blocks.ensure_storage(64)


def test_begin_forward_skips_after_fill_and_raises_on_concurrent_owners() -> None:
    gpu_blocks = SharedGpuBlocks(device="cpu", max_bytes=8)
    gpu_blocks.ensure_storage(8)
    owner_a = _Owner()
    owner_b = _Owner()

    assert gpu_blocks.begin_forward(owner_a) is False
    assert gpu_blocks.last_skipped is False
    with pytest.raises(RuntimeError, match="concurrent forwards"):
        gpu_blocks.begin_forward(owner_b)
    gpu_blocks.end_forward(owner_a, filled=True)

    assert gpu_blocks.begin_forward(owner_a) is True
    assert gpu_blocks.last_skipped is True
    gpu_blocks.end_forward(owner_a, filled=True)

    assert gpu_blocks.begin_forward(owner_b) is False
    assert gpu_blocks.last_skipped is False
    previous = gpu_blocks.take_previous_owner()
    assert previous is owner_a
    previous.join_after_forward()
    assert owner_a.joined
    gpu_blocks.end_forward(owner_b, filled=True)
    assert gpu_blocks.begin_forward(owner_b) is True


@pytest.mark.parametrize("sizes", [(64, 256, 128), (256, 128, 64)])
def test_allocate_uses_largest_registered_layout(sizes) -> None:
    pool = SharedGpuBlocks(device="cpu", defer_allocation=True)
    bound = []
    for index, size in enumerate(sizes):
        pool._register_layout(str(index), size, lambda index=index: bound.append(index))
    assert pool.storage is None
    pool.allocate()
    storage = pool.storage
    assert pool.allocated_bytes == 256
    assert bound == [0, 1, 2]
    pool.allocate()
    assert pool.storage is storage
    assert bound == [0, 1, 2]
    with pytest.raises(RuntimeError, match="Register all models"):
        pool._register_layout("late", 32, lambda: None)


def test_allocate_validates_capacity_before_binding() -> None:
    pool = SharedGpuBlocks(device="cpu", max_bytes=64, defer_allocation=True)
    bound = []
    pool._register_layout("large", 128, lambda: bound.append(True))
    with pytest.raises(ValueError, match="max_bytes"):
        pool.allocate()
    assert bound == []
    assert pool.storage is None
    pool._unregister_layout("large")
    pool._register_layout("small", 32, lambda: bound.append(True))
    pool.allocate()
    assert bound == [True]


def test_failed_binding_prevents_inference_and_retry() -> None:
    pool = SharedGpuBlocks(device="cpu", defer_allocation=True)

    def fail():
        raise ValueError("binding failed")

    pool._register_layout("a", 64, fail)
    with pytest.raises(ValueError, match="binding failed"):
        pool.allocate()
    with pytest.raises(RuntimeError, match="not ready"):
        pool.begin_forward(_Owner())
    with pytest.raises(RuntimeError, match="release the models"):
        pool.allocate()


def test_unready_lease_requires_allocated_storage() -> None:
    pool = SharedGpuBlocks(device="cpu", defer_allocation=True)
    with pytest.raises(RuntimeError, match="storage is unavailable"):
        pool._acquire_unready(_Owner())
    assert pool._forward_owner is None and pool._lease_depth == 0


@pytest.mark.parametrize("fail_binding", [False, True], ids=["pending", "failed"])
def test_unready_lease_allows_preparation_and_failed_binding_recovery(fail_binding: bool) -> None:
    pool = SharedGpuBlocks(device="cpu", defer_allocation=True)
    owner = _Owner()

    def bind() -> None:
        with pytest.raises(RuntimeError, match="not ready"):
            pool.begin_forward(owner)
        pool._acquire_unready(owner)
        assert pool._forward_owner is owner
        pool.end_forward(owner, filled=False)
        if fail_binding:
            raise RuntimeError("injected binding failure")

    pool._register_layout("model", 64, bind)
    if fail_binding:
        with pytest.raises(RuntimeError, match="injected binding failure"):
            pool.allocate()
        with pytest.raises(RuntimeError, match="not ready"):
            pool.begin_forward(owner)
        pool._acquire_unready(owner)
        assert pool._forward_owner is owner
        pool.end_forward(owner, filled=False)
    else:
        pool.allocate()
        assert pool.begin_forward(owner) is False
        pool.end_forward(owner, filled=False)
    assert pool._forward_owner is None and pool._lease_depth == 0


def test_unready_lease_excludes_inference_and_requires_explicit_invalidation() -> None:
    pool = SharedGpuBlocks(device="cpu")
    pool.ensure_storage(64)
    inference_owner, preparation_owner = _Owner(), _Owner()
    pool.begin_forward(inference_owner)
    pool.mark_filled(inference_owner)
    with pytest.raises(RuntimeError, match="another lease"):
        pool._acquire_unready(preparation_owner)
    pool.end_forward(inference_owner)

    pool._acquire_unready(preparation_owner)
    assert pool.take_previous_owner() is inference_owner
    with pytest.raises(RuntimeError, match="another lease"):
        pool.begin_forward(inference_owner)
    pool.mark_filled(preparation_owner)
    pool.end_forward(preparation_owner)
    assert pool.begin_forward(preparation_owner) is True
    pool.end_forward(preparation_owner, filled=False)
    assert pool.begin_forward(preparation_owner) is False
    pool.end_forward(preparation_owner, filled=False)


def test_allocate_without_models_requires_explicit_capacity() -> None:
    with pytest.raises(RuntimeError, match="Register models"):
        SharedGpuBlocks(device="cpu", defer_allocation=True).allocate()
    pool = SharedGpuBlocks(device="cpu", max_bytes=64, defer_allocation=True)
    pool.allocate()
    assert pool.allocated_bytes == 64


def test_nested_claim_keeps_other_models_excluded() -> None:
    pool = SharedGpuBlocks(device="cpu")
    a, b = _Owner(), _Owner()
    assert not pool.begin_forward(a)
    pool.mark_filled(a)
    assert pool.begin_forward(a)
    pool.end_forward(a, filled=True)
    with pytest.raises(RuntimeError, match="another lease"):
        pool.begin_forward(b)
    pool.end_forward(a, filled=True)
    assert not pool.begin_forward(b)
    pool.end_forward(b, filled=True)


def test_abort_and_detach_invalidate_cached_weights() -> None:
    pool = SharedGpuBlocks(device="cpu")
    owner = _Owner()
    pool.begin_forward(owner)
    pool.mark_filled(owner)
    pool.begin_forward(owner)
    pool.abort_forward(owner)
    assert not pool.begin_forward(owner)
    pool.end_forward(owner, filled=True)
    pool.detach_owner(owner)
    assert not pool.begin_forward(owner)
    pool.end_forward(owner, filled=False)


def test_same_owner_cannot_enter_from_another_thread() -> None:
    from concurrent.futures import ThreadPoolExecutor

    pool = SharedGpuBlocks(device="cpu")
    owner = _Owner()
    pool.begin_forward(owner)
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(pool.begin_forward, owner)
        with pytest.raises(RuntimeError, match="another lease"):
            future.result()
    pool.end_forward(owner, filled=False)
