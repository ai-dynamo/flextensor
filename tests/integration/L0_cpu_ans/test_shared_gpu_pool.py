# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-ANS decoding into a process-local SharedGpuBlocks pool."""

from __future__ import annotations

import gc
import uuid
from contextlib import ExitStack, nullcontext
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest
import torch
from torch.multiprocessing.reductions import StorageWeakRef

import flextensor as ft
from flextensor import OffloadConfig, SharedGpuBlocks, get_offload_manager
from flextensor.compression import runtime
from flextensor.tensor_manager import TensorManager
from flextensor.utils import set_tensor_data
from tests.integration.L0_cpu_ans.test_model import (
    Model,
    _assert_private_state,
    _assert_restored,
    _drive,
    _force_winners,
    _reference,
)

if TYPE_CHECKING:
    from pathlib import Path

    from flextensor.offload_manager import OffloadManager

pytestmark = pytest.mark.gpu_sm_min_80


def _config() -> OffloadConfig:
    return OffloadConfig(
        include_patterns=["layers.*"],
        skip_discovery=True,
        profiling_iters=3,
        transfer_mode="allocation_block_transfer",
        residency="full_model",
        keep_resident_weights=False,
        cpu_ans_enabled=True,
        cpu_ans_planning=False,  # These tests force timed winners.
        pinned_memory_mode="host_register",
        ans_buffer_bytes=2 << 20,
    )


def _assert_cpu_owned(model: Model, pool: SharedGpuBlocks, storage: torch.Tensor) -> None:
    """Restored weights must not alias the shared pool; the values alone cannot show this."""
    start, end = storage.data_ptr(), storage.data_ptr() + storage.numel()
    for name, parameter in model.named_parameters():
        assert parameter.device.type == "cpu", name
        assert not start <= parameter.untyped_storage().data_ptr() < end, name
    assert pool.storage is None


@pytest.mark.parametrize("deferred", [False, True], ids=["immediate", "deferred"])
def test_shared_pool_compresses_without_corrupting_other_owner(deferred: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    _force_winners(monkeypatch)
    pool = SharedGpuBlocks("cuda:0", max_bytes=None if deferred else 64 << 20, defer_allocation=deferred)
    value = torch.ones(2, 1024, device="cuda")
    models = [Model(), Model()]
    with torch.no_grad():
        for parameter in models[1].parameters():
            parameter.mul_(2)
    references = [_reference(model, value) for model in models]
    managers = [get_offload_manager(f"ans_pool_{index}_{uuid.uuid4().hex}") for index in range(2)]
    try:
        proxies = []
        for index, (model, manager) in enumerate(zip(models, managers, strict=True)):
            proxy = manager.offload(model, config=_config(), gpu_blocks=pool)
            _drive(proxy, value, manager)
            proxies.append(proxy)
            if index == 0 and not deferred:
                # Leave a valid resident pack that the next model's calibration decodes over.
                with torch.no_grad():
                    torch.testing.assert_close(proxy(value), references[0][1], rtol=1e-5, atol=1e-6)
        if deferred:
            pool.allocate()
        for manager in managers:
            assert manager._tensor_manager.tensor_layer_loader.allocation_controller.ans_transfer.blocks
        with torch.no_grad():
            for _ in range(2):
                for proxy, (_, expected) in zip(proxies, references, strict=True):
                    torch.testing.assert_close(proxy(value), expected, rtol=1e-5, atol=1e-6)
            proxies[0](value)
        # Restoration decodes into the shared slots that model 0 still owns.
        managers[1].release()
        _assert_restored(models[1], references[1][0])
        with torch.no_grad():
            torch.testing.assert_close(proxies[0](value), references[0][1], rtol=1e-5, atol=1e-6)
    finally:
        for manager in reversed(managers):
            manager.release()


def _prepare_deferred(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[SharedGpuBlocks, Model, dict[str, torch.Tensor], OffloadManager]:
    _force_winners(monkeypatch)
    pool = SharedGpuBlocks("cuda:0", defer_allocation=True)
    value = torch.ones(2, 1024, device="cuda")
    model = Model()
    weights, _ = _reference(model, value)
    manager = get_offload_manager(f"ans_pool_deferred_{uuid.uuid4().hex}")
    proxy = manager.offload(model, config=_config(), gpu_blocks=pool)
    _drive(proxy, value, manager)
    return pool, model, weights, manager


def test_failed_calibration_in_allocate_keeps_raw_weights_restorable(monkeypatch: pytest.MonkeyPatch) -> None:
    pool, model, weights, manager = _prepare_deferred(monkeypatch)
    try:

        def fail(transfer: runtime.CpuAnsTransfer) -> None:
            assert not transfer.controller.shared_ready
            raise RuntimeError("injected calibration failure")

        monkeypatch.setattr(runtime.CpuAnsTransfer, "_calibrate", fail)
        with pytest.raises(RuntimeError, match="injected calibration failure"):
            pool.allocate()
        controller = manager._tensor_manager.tensor_layer_loader.allocation_controller
        assert not controller.shared_ready
        assert not controller.ans_transfer.prepared
        manager.release()
        _assert_restored(model, weights)
    finally:
        manager.release()


@pytest.mark.parametrize("failure", ["pinned_cache", "second_unpin"])
def test_failed_raw_retirement_keeps_compressed_weights_restorable(
    failure: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool, model, weights, manager = _prepare_deferred(monkeypatch)
    try:
        controller = manager.get_tensor_manager().tensor_layer_loader.allocation_controller
        transfer = controller.ans_transfer
        rollback = controller._construction_rollback
        raw_storages = {
            label: StorageWeakRef(block._require_block().untyped_storage())
            for label, block in controller.block_map_cpu.items()
        }
        raw_ptrs = {label: block._require_block().data_ptr() for label, block in controller.block_map_cpu.items()}
        unpin = transfer._unpin
        unpin_calls = 0

        def fail_second_unpin(raw: torch.Tensor) -> None:
            # Do not retain tensor arguments in a mock or a call-history list.
            nonlocal unpin_calls
            unpin_calls += 1
            if unpin_calls == 2:
                raise RuntimeError("injected retirement failure")
            unpin(raw)

        def fail_trim() -> None:
            raise RuntimeError("injected retirement failure")

        with monkeypatch.context() as injected:
            if failure == "second_unpin":
                injected.setattr(transfer, "_unpin", fail_second_unpin)
            else:
                injected.setattr(runtime, "_trim_pinned_cache", fail_trim)
            with pytest.raises(RuntimeError, match="injected retirement failure"):
                pool.allocate()
        gc.collect()

        assert not controller.shared_ready and not transfer.prepared
        # Winners retire during calibration, before the shared decoder is bound.
        assert (transfer.decoder is not None and transfer.gpu_bytes > 0) == (failure == "pinned_cache")
        selected = list(transfer.blocks)
        assert len(selected) >= 2
        if failure == "second_unpin":
            assert unpin_calls == 2
            retired, recovery = selected[:1], selected[:2]
        else:
            retired = recovery = selected
        assert set(rollback._replacement_sources) == {controller.block_map_cpu[label] for label in recovery}
        assert rollback._tensor_rollbacks
        payload_ptrs = {encoded.payload.data_ptr() for encoded in transfer.blocks.values()}
        for label, block in controller.block_map_cpu.items():
            if label in retired:
                assert block.block is None and not block.views
                assert raw_storages[label].expired()
                # A later payload's mapping can reuse the freed raw address.
                registered = controller.host_pinner.registry.is_registered(raw_ptrs[label])
                assert not registered or raw_ptrs[label] in payload_ptrs
            else:
                assert block.block is not None and block.views
                assert not raw_storages[label].expired()
                assert controller.host_pinner.registry.is_registered(raw_ptrs[label])
        storage = pool.storage
        assert storage is not None and pool._allocation_failed

        manager.release()
        _assert_restored(model, weights)
        _assert_cpu_owned(model, pool, storage)
        _assert_released(pool, transfer)
    finally:
        manager.release()


def test_failed_model_binding_after_calibration_keeps_weights_restorable(monkeypatch: pytest.MonkeyPatch) -> None:
    pool, model, weights, manager = _prepare_deferred(monkeypatch)
    try:
        transfer = manager._tensor_manager.tensor_layer_loader.allocation_controller.ans_transfer

        def fail(*_args: object, **_kwargs: object) -> None:
            assert not transfer.controller.shared_ready
            raise RuntimeError("injected model-binding failure")

        monkeypatch.setattr(TensorManager, "_prepare_view_model_from_id_to_view_map", fail)
        with pytest.raises(RuntimeError, match="injected model-binding failure"):
            pool.allocate()
        # Calibration selected compressed backing before the model binding failed.
        assert transfer.prepared and transfer.blocks
        storage = pool.storage
        assert storage is not None
        manager.release()
        _assert_restored(model, weights)
        _assert_cpu_owned(model, pool, storage)
    finally:
        manager.release()


def test_release_before_allocate_restores_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    pool, model, weights, manager = _prepare_deferred(monkeypatch)
    try:
        assert pool.storage is None
        manager.release()
        _assert_restored(model, weights)
    finally:
        manager.release()


def _assert_released(pool: SharedGpuBlocks, transfer: runtime.CpuAnsTransfer) -> None:
    controller = transfer.controller
    assert not controller._owned_blocks and not controller.block_map_cpu and not controller.block_map_gpu
    assert not controller.tensor_id_to_view_map and not controller._construction_rollback._tensor_rollbacks
    assert not controller._construction_rollback._replacement_sources
    assert not controller.host_pinner.registry
    assert not transfer.blocks and not transfer.layouts and not transfer._private_payloads
    assert transfer.decoder is None and transfer.gpu_bytes == 0
    assert pool.storage is None and not pool._clients and not pool._pending_layouts
    assert not pool._allocation_started and not pool._allocation_failed
    assert pool._owner is None and pool._forward_owner is None


def _assert_discarded(model: Model, pool: SharedGpuBlocks, transfer: runtime.CpuAnsTransfer) -> None:
    assert all(parameter.numel() == 0 for parameter in model.parameters())
    _assert_released(pool, transfer)


def test_discard_before_allocate_skips_source_recovery(monkeypatch: pytest.MonkeyPatch) -> None:
    pool, model, _weights, manager = _prepare_deferred(monkeypatch)
    try:
        controller = manager.get_tensor_manager().tensor_layer_loader.allocation_controller
        transfer = controller.ans_transfer
        assert pool.storage is None and not transfer.prepared
        assert controller._construction_rollback._tensor_rollbacks
        restore = Mock(side_effect=RuntimeError("Discard must not reconstruct source tensors"))
        with monkeypatch.context() as injected:
            injected.setattr(controller._construction_rollback, "_restore_tensor_from_view", restore)
            manager.release(preserve_model=False)
        restore.assert_not_called()
        _assert_discarded(model, pool, transfer)
    finally:
        manager.release()


@pytest.mark.parametrize("partial_binding", [False, True], ids=["before_binding", "partial_binding"])
def test_discard_after_failed_deferred_binding_skips_decode(
    partial_binding: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool, model, _weights, manager = _prepare_deferred(monkeypatch)
    try:
        tensor_manager = manager.get_tensor_manager()
        controller = tensor_manager.tensor_layer_loader.allocation_controller
        transfer = controller.ans_transfer

        def fail_binding(_model: object, views: dict[int, torch.Tensor]) -> None:
            if partial_binding:
                # Simulate failure after the first parameter is rebound to a pool view.
                tid = next(iter(views))
                set_tensor_data(tensor_manager.tensors_map[tid], views[tid])
            raise RuntimeError("injected model-binding failure")

        with monkeypatch.context() as injected:
            injected.setattr(tensor_manager, "_prepare_view_model_from_id_to_view_map", fail_binding)
            with pytest.raises(RuntimeError, match="injected model-binding failure"):
                pool.allocate()
        assert transfer.prepared and transfer.blocks and transfer.decoder is not None
        assert not controller.shared_ready and pool.storage is not None
        assert controller._construction_rollback._replacement_sources
        assert sum(parameter.device.type == "cuda" for parameter in model.parameters()) == int(partial_binding)

        restore = Mock(side_effect=RuntimeError("Discard must not decode"))
        with monkeypatch.context() as injected:
            injected.setattr(transfer.decoder, "restore", restore)
            manager.release(preserve_model=False)
        restore.assert_not_called()
        _assert_discarded(model, pool, transfer)
    finally:
        manager.release()


def test_release_after_deferred_allocate_returns_weights_to_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    _force_winners(monkeypatch)
    pool = SharedGpuBlocks("cuda:0", defer_allocation=True)
    value = torch.ones(2, 1024, device="cuda")
    model = Model()
    weights, expected = _reference(model, value)
    manager = get_offload_manager(f"ans_pool_release_{uuid.uuid4().hex}")
    try:
        proxy = manager.offload(model, config=_config(), gpu_blocks=pool)
        _drive(proxy, value, manager)
        controller = manager._tensor_manager.tensor_layer_loader.allocation_controller
        transfer = controller.ans_transfer
        export = Mock(side_effect=AssertionError("Deferred GPU-pool binding must not export descriptors"))
        with monkeypatch.context() as injected:
            injected.setattr(transfer, "export", export)
            pool.allocate()
        export.assert_not_called()
        assert controller.shared_ready and transfer.blocks
        assert not controller._construction_rollback._tensor_rollbacks
        _assert_private_state(manager)
        with torch.no_grad():
            torch.testing.assert_close(proxy(value), expected, rtol=1e-5, atol=1e-6)
        storage = pool.storage
        assert storage is not None
        manager.release()
        _assert_restored(model, weights)
        _assert_cpu_owned(model, pool, storage)
    finally:
        manager.release()


def _cleanup_config(mode: str) -> OffloadConfig:
    return _config().model_copy(
        update={
            "residency": "streaming" if mode == "streaming" else "full_model",
            "load_strategy": ft.UniqueBlockPrefetchStrategy(threshold_mb=0.0) if mode == "prefetch" else None,
            "piecewise_prefetch": "error",
        }
    )


@pytest.mark.parametrize("mode", ["streaming", "resident", "prefetch"])
@pytest.mark.parametrize("deferred", [False, True], ids=["immediate", "deferred"])
@pytest.mark.parametrize("interruption", ["inside_trap", "between_traps", "partial", "after_later_trap"])
def test_release_after_unclaimed_interruption_restores_and_reuses_pool(
    mode: str, deferred: bool, interruption: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _force_winners(monkeypatch)
    pool = SharedGpuBlocks("cuda:0", max_bytes=16 << 20, defer_allocation=deferred)
    value = torch.ones(2, 1024, device="cuda")
    models = [Model(), _scaled_model(1)]
    references = [_reference(model, value) for model in models]
    managers = [get_offload_manager(f"ans_interrupted_{uuid.uuid4().hex}") for _ in models]
    try:
        proxy = managers[0].offload(models[0], config=_cleanup_config(mode), gpu_blocks=pool)
        _drive(proxy, value, managers[0])
        if deferred:
            pool.allocate()
        loader = managers[0].get_tensor_manager().tensor_layer_loader
        transfer = loader.allocation_controller.ans_transfer
        assert transfer.blocks and transfer.decoder is not None
        hook = None
        try:
            if interruption == "between_traps":
                fail = Mock(side_effect=RuntimeError("injected interrupted forward"))
                hook = models[0].layers[1].register_forward_pre_hook(fail)
            with torch.no_grad():
                for depth in range(1, 4):
                    if interruption == "inside_trap":
                        # Real compute failure after the first trap has claimed the pool.
                        with pytest.raises(RuntimeError, match="mat1 and mat2 shapes"):
                            managers[0].model(value[:, :-1])
                    elif interruption == "between_traps":
                        with pytest.raises(RuntimeError, match="injected interrupted forward"):
                            managers[0].model(value)
                    else:
                        result = models[0].layers[0](value)
                        if interruption == "after_later_trap":
                            models[0].layers[1](result)
                    # Active streaming/prefetch passes replay the first trap without
                    # another claim. Restarting after a later trap still stacks leases.
                    expected_depth = depth if mode == "resident" or interruption == "after_later_trap" else 1
                    assert pool._forward_owner is loader and pool._lease_depth == expected_depth
                    assert loader._memory_claim_depth == 0
        finally:
            if hook is not None:
                hook.remove()
        storage = pool.storage
        assert storage is not None

        managers[0].release()

        _assert_restored(models[0], references[0][0])
        _assert_cpu_owned(models[0], pool, storage)
        _assert_released(pool, transfer)
        assert not loader._transfer_runtime.is_active and not loader.scheduled_transfers
        assert pool._lease_depth == 0 and pool._lease_thread is None and pool._lease_stream is None
        managers[0].release()
        del storage

        # Cleanup, not preparation, retires the abandoned owner. Both immediate
        # and deferred pools must then accept a new compressed model normally.
        proxy = managers[1].offload(models[1], config=_cleanup_config(mode), gpu_blocks=pool)
        _drive(proxy, value, managers[1])
        if deferred:
            pool.allocate()
        transfer = managers[1].get_tensor_manager().tensor_layer_loader.allocation_controller.ans_transfer
        assert transfer.blocks and transfer.prepared
        with torch.no_grad():
            torch.testing.assert_close(proxy(value), references[1][1], rtol=0, atol=0)
        managers[1].release()
        _assert_restored(models[1], references[1][0])
        _assert_released(pool, transfer)
    finally:
        for manager in reversed(managers):
            manager.release()


@pytest.mark.parametrize("deferred", [False, True], ids=["immediate", "deferred"])
def test_releasing_abandoned_owner_unblocks_prepared_model(deferred: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    _force_winners(monkeypatch)
    pool = SharedGpuBlocks("cuda:0", max_bytes=16 << 20, defer_allocation=deferred)
    value = torch.ones(2, 1024, device="cuda")
    models = [_scaled_model(index) for index in range(2)]
    references = [_reference(model, value) for model in models]
    managers = [get_offload_manager(f"ans_abandoned_owner_{uuid.uuid4().hex}") for _ in models]
    proxies = []
    try:
        for manager, model in zip(managers, models, strict=True):
            proxy = manager.offload(model, config=_cleanup_config("prefetch"), gpu_blocks=pool)
            _drive(proxy, value, manager)
            proxies.append(proxy)
        if deferred:
            pool.allocate()
        transfers = [
            manager.get_tensor_manager().tensor_layer_loader.allocation_controller.ans_transfer for manager in managers
        ]
        assert all(transfer.blocks for transfer in transfers)
        with torch.no_grad():
            with pytest.raises(RuntimeError, match="mat1 and mat2 shapes"):
                managers[0].model(value[:, :-1])
            with pytest.raises(RuntimeError, match="another lease"):
                proxies[1](value)
            managers[0].release()
            _assert_restored(models[0], references[0][0])
            assert all(parameter.device.type == "cpu" for parameter in models[0].parameters())
            assert pool.storage is not None and len(pool._clients) == 1
            assert pool._forward_owner is None and pool._lease_depth == 0
            torch.testing.assert_close(proxies[1](value), references[1][1], rtol=0, atol=0)
        managers[1].release()
        _assert_restored(models[1], references[1][0])
        for transfer in transfers:
            _assert_released(pool, transfer)
    finally:
        for manager in managers:
            manager.release()


@pytest.mark.parametrize("claim_depth", [1, 2])
def test_release_preserves_own_explicit_claim(claim_depth: int, monkeypatch: pytest.MonkeyPatch) -> None:
    _force_winners(monkeypatch)
    pool = SharedGpuBlocks("cuda:0", max_bytes=16 << 20)
    value = torch.ones(2, 1024, device="cuda")
    model = Model()
    weights, expected = _reference(model, value)
    manager = get_offload_manager(f"ans_claim_release_{uuid.uuid4().hex}")
    try:
        proxy = manager.offload(model, config=_cleanup_config("prefetch"), gpu_blocks=pool)
        _drive(proxy, value, manager)
        loader = manager.get_tensor_manager().tensor_layer_loader
        transfer = loader.allocation_controller.ans_transfer
        assert transfer.blocks
        with torch.no_grad(), ExitStack() as claims:
            for _ in range(claim_depth):
                claims.enter_context(ft.claim_memory(proxy, prepare_weights=False))
            result = model.layers[0](value)
            pending = dict(loader.scheduled_transfers)
            assert pending and loader._transfer_runtime.is_active
            torch.cuda.synchronize()
            before = pool.storage.clone()

            with pytest.raises(RuntimeError, match="active memory claim"):
                manager.release()

            assert pool._forward_owner is loader and pool._lease_depth == claim_depth
            assert loader._memory_claim_depth == claim_depth
            assert loader._transfer_runtime.is_active and loader.scheduled_transfers == pending
            assert transfer.blocks and transfer.decoder is not None and transfer.controller.host_pinner.registry
            torch.testing.assert_close(pool.storage, before, rtol=0, atol=0)
            # The claim remains usable: finish the interrupted request before retrying release.
            for unit in list(model.layers)[1:]:
                result = unit(result)
            torch.testing.assert_close(result, expected, rtol=0, atol=0)
        manager.release()
        _assert_restored(model, weights)
        _assert_released(pool, transfer)
        assert not manager._cleanup_blocked
    finally:
        manager.release()


@pytest.mark.parametrize("explicit", [False, True], ids=["foreign-forward", "foreign-claim"])
def test_release_preserves_foreign_live_owner(explicit: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    _force_winners(monkeypatch)
    pool = SharedGpuBlocks("cuda:0", max_bytes=16 << 20)
    value = torch.ones(2, 1024, device="cuda")
    models = [_scaled_model(index) for index in range(2)]
    references = [_reference(model, value) for model in models]
    managers = [get_offload_manager(f"ans_foreign_release_{uuid.uuid4().hex}") for _ in models]
    proxies = []
    try:
        for manager, model in zip(managers, models, strict=True):
            proxy = manager.offload(model, config=_cleanup_config("prefetch"), gpu_blocks=pool)
            _drive(proxy, value, manager)
            proxies.append(proxy)
        loader = managers[0].get_tensor_manager().tensor_layer_loader
        other_transfer = managers[1].get_tensor_manager().tensor_layer_loader.allocation_controller.ans_transfer
        assert other_transfer.blocks
        with torch.no_grad(), ft.claim_memory(proxies[0], prepare_weights=False) if explicit else nullcontext():
            result = models[0].layers[0](value)
            pending = dict(loader.scheduled_transfers)
            lease = (pool._lease_depth, pool._lease_thread, pool._lease_stream, pool._slots_valid)
            torch.cuda.synchronize()
            before = pool.storage.clone()
            try:
                with pytest.raises(RuntimeError, match="another lease"):
                    managers[1].release()
                assert pool._forward_owner is loader
                assert (pool._lease_depth, pool._lease_thread, pool._lease_stream, pool._slots_valid) == lease
                assert loader._transfer_runtime.is_active and loader.scheduled_transfers == pending
                assert other_transfer.blocks and other_transfer.decoder is not None
                torch.testing.assert_close(pool.storage, before, rtol=0, atol=0)
            finally:
                for unit in list(models[0].layers)[1:]:
                    result = unit(result)
            torch.testing.assert_close(result, references[0][1], rtol=0, atol=0)
        managers[1].release()
        _assert_restored(models[1], references[1][0])
        # Decoding the released model invalidates, rather than corrupts, the survivor's cache.
        with torch.no_grad():
            torch.testing.assert_close(proxies[0](value), references[0][1], rtol=0, atol=0)
    finally:
        for manager in reversed(managers):
            manager.release()
    _assert_restored(models[0], references[0][0])
    _assert_released(pool, other_transfer)


def _pool_config(pool: SharedGpuBlocks, mode: str) -> OffloadConfig:
    strategy = {
        "streaming": ft.NthLayerStrategy(1, threshold_mb=0.0, n_blocks=2),
        "resident": ft.UniqueBlockResidentStrategy(threshold_mb=0.0),
        "prefetch": ft.UniqueBlockPrefetchStrategy(threshold_mb=0.0),
    }[mode]
    return OffloadConfig(
        include_patterns=["layers.*"],
        skip_discovery=True,
        profiling_iters=2,
        load_strategy=strategy,
        num_blocks=2,
        min_blocks=2,
        gpu_blocks=pool,
        cpu_ans_enabled=True,
        cpu_ans_planning=False,  # These tests force timed winners.
        pinned_memory_mode="host_register",
        ans_buffer_bytes=2 << 20,
        residency="streaming" if mode == "streaming" else "full_model",
    )


def _scaled_model(index: int) -> Model:
    model = Model()
    model.layers[0].weight.data *= index + 1
    return model


def _save_profiles(directory: Path, mode: str, value: torch.Tensor) -> None:
    """Profile each model with its own pool; the test reloads both plans into one shared pool."""
    for index in range(2):
        manager = get_offload_manager(f"ans_pool_profile_{uuid.uuid4().hex}")
        try:
            config = _pool_config(SharedGpuBlocks("cuda:0", max_bytes=16 << 20), mode)
            proxy = manager.offload(_scaled_model(index), config=config)
            _drive(proxy, value, manager)
            manager.save_profile(str(directory / f"profile{index}"))
        finally:
            manager.release()


def _replay_graph(proxy: torch.nn.Module, value: torch.Tensor, expected: torch.Tensor) -> None:
    """Capture and replay one model under its outer shared-memory claim."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(stream), ft.claim_memory(proxy):
            with torch.cuda.graph(graph, stream=stream):
                result = proxy(value)
            graph.replay()
            stream.synchronize()
            torch.testing.assert_close(result, expected, rtol=0, atol=0)
    finally:
        torch.cuda.synchronize()
        graph.reset()


@pytest.mark.parametrize("deferred", [False, True], ids=["immediate", "deferred"])
@pytest.mark.parametrize("mode", ["streaming", "resident", "prefetch"])
@pytest.mark.parametrize("phase", ["profiled", "profile_reload"])
def test_pool_owner_switch_graph_and_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, deferred: bool, mode: str, phase: str
) -> None:
    _force_winners(monkeypatch)
    value = torch.ones(2, 1024, device="cuda")
    expected = [_reference(_scaled_model(index), value) for index in range(2)]
    if phase == "profile_reload":
        _save_profiles(tmp_path, mode, value)
    pool = SharedGpuBlocks("cuda:0", max_bytes=16 << 20, defer_allocation=deferred)
    managers: list[OffloadManager] = []
    models: list[Model] = []
    proxies = []
    transfers = []
    try:
        for index in range(2):
            model = _scaled_model(index)
            manager = get_offload_manager(f"ans_pool_{uuid.uuid4().hex}")
            managers.append(manager)
            models.append(model)
            config = _pool_config(pool, mode)
            if phase == "profiled":
                proxy = manager.offload(model, config=config)
                _drive(proxy, value, manager)
            else:
                profile = str(tmp_path / f"profile{index}")
                proxy = ft.offload_from_profile(model, profile, config=config, name=manager.name)
            proxies.append(proxy)
            transfers.append(manager.get_tensor_manager().tensor_layer_loader.allocation_controller.ans_transfer)
            if not deferred:
                with torch.no_grad():
                    torch.testing.assert_close(proxy(value), expected[index][1], rtol=0, atol=0)
        if deferred:
            assert all(not ans.prepared for ans in transfers)
            pool.allocate()
        assert all(ans.prepared and ans.blocks for ans in transfers)
        for manager in managers:
            _assert_private_state(manager)
        with torch.no_grad():
            for index in (0, 1, 1, 0):
                torch.testing.assert_close(proxies[index](value), expected[index][1], rtol=0, atol=0)
            _replay_graph(proxies[0], value, expected[0][1])
            # Restoring one model writes the common slots; the other must refill.
            managers[0].release()
            torch.testing.assert_close(proxies[1](value), expected[1][1], rtol=0, atol=0)
    finally:
        for manager in reversed(managers):
            manager.release()
    assert pool.storage is None and not pool._clients
    for index, model in enumerate(models):
        _assert_restored(model, expected[index][0])
    assert all(not ans.blocks and not ans.controller.host_pinner.registry for ans in transfers)
