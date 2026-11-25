# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the structural TensorManager contract used by OffloadManager."""

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch.multiprocessing.reductions import StorageWeakRef

from flextensor.allocation_block import AllocationBlock
from flextensor.collectors import LayerStatistics, TensorStatistics
from flextensor.compression.codec import Decoder
from flextensor.compression.runtime import CpuAnsTransfer
from flextensor.core.transfer import TransferStreamSynchronizationError
from flextensor.helpers import NoOpTensorManager
from flextensor.host_pinning import HostPinner, HostPinRegistry
from flextensor.loaders import AllocationBlockController, PreallocatedLoader
from flextensor.offload_manager import TensorManagerProtocol
from flextensor.piecewise_prefetch_policy import PiecewisePrefetchPolicy
from flextensor.shared_gpu_blocks import SharedGpuBlocks
from flextensor.state_handler import TensorManagerState
from flextensor.tensor_manager import TensorManager
from flextensor.utils import set_tensor_data
from tests.unit.test_exclusive_residency import _mocked_cuda_loader


def _make_tensor_manager(*, loader_type: str = "allocation_block_transfer") -> TensorManager:
    """Create a fresh TensorManager without requiring CUDA hardware."""
    with (
        patch("torch.cuda.is_available", return_value=False),
        patch("torch.cuda.Event", return_value=MagicMock()),
    ):
        return TensorManager(
            device_gpu="cpu",
            tensor_manager_load_strategy=MagicMock(),
            pinned_memory=False,
            loader_type=loader_type,
        )


def _make_state_for_model(model: torch.nn.Module, loader_type: str) -> TensorManagerState:
    tensor_stats = [
        TensorStatistics(
            tensor_id=index,
            name=name,
            size_bytes=tensor.nelement() * tensor.element_size(),
            load_time_ms=0.0,
        )
        for index, (name, tensor) in enumerate(model.named_parameters())
    ]
    block_loader = loader_type in {"allocation_block_transfer", "raw_block_transfer"}
    logical_bytes = sum(stat.size_bytes for stat in tensor_stats)
    return TensorManagerState(
        loader_type=loader_type,
        tensor_id_to_name_map={stat.tensor_id: stat.name for stat in tensor_stats},
        allocation_ordered={0: ["layer_0"]} if block_loader else {},
        label_to_size_map={"layer_0": logical_bytes} if loader_type == "raw_block_transfer" else {},
        block_sizes={0: logical_bytes} if block_loader else {},
        load_strategy={"layer_0": tensor_stats},
        release_strategy={} if block_loader else {"layer_0": tensor_stats},
        label_to_block_id={"layer_0": 0} if block_loader else {},
        stats=[LayerStatistics(label="layer_0", tensors=tensor_stats, duration=1.0)],
        transfer_to_compute_map={"layer_0": "layer_0"} if block_loader else {},
        view_tensors_ids=[stat.tensor_id for stat in tensor_stats] if block_loader else [],
        view_tensors_names=[stat.name for stat in tensor_stats] if block_loader else [],
        gpu_tensors_names=[],
        shm_block_name_map=None,
    )


def _stub_restored_phase_setup(manager: TensorManager) -> None:
    manager.prepare_infer_load_mode = MagicMock()
    manager.prepare_final_model = MagicMock(side_effect=lambda model: model)


def test_tensor_manager_satisfies_offload_manager_protocol() -> None:
    """The concrete TensorManager must expose the OffloadManager surface."""
    assert isinstance(_make_tensor_manager(), TensorManagerProtocol)


def test_noop_tensor_manager_satisfies_offload_manager_protocol() -> None:
    """The disabled-offload manager must stay in lockstep with TensorManager."""
    assert isinstance(NoOpTensorManager(device_gpu="cpu"), TensorManagerProtocol)


def test_tensor_manager_profile_restore_paths_associate_model() -> None:
    """Profile restore/load associate the model used by later phase calls."""
    restore_manager = _make_tensor_manager()
    restored_model = torch.nn.Linear(2, 2)
    _stub_restored_phase_setup(restore_manager)

    restore_manager.restore_state(
        restored_model,
        _make_state_for_model(restored_model, loader_type=restore_manager.loader_type),
    )
    assert restore_manager.initialize_warmup() is restored_model
    assert restore_manager.initialize_profile() is restored_model
    assert restore_manager.initialize_inference() is restored_model

    load_manager = _make_tensor_manager()
    loaded_model = torch.nn.Linear(2, 2)
    _stub_restored_phase_setup(load_manager)
    with patch.object(
        load_manager,
        "_load_state_from_file",
        return_value=_make_state_for_model(loaded_model, loader_type=load_manager.loader_type),
    ) as load_state:
        load_manager.load_profile("unused", loaded_model)

    load_state.assert_called_once()
    assert load_manager.initialize_warmup() is loaded_model
    assert load_manager.initialize_profile() is loaded_model
    assert load_manager.initialize_inference() is loaded_model


def test_noop_tensor_manager_profile_restore_paths_associate_model() -> None:
    """Disabled offload preserves the profile-load phase sequence contract."""
    manager = NoOpTensorManager(device_gpu="cpu")
    restored_model = object()
    loaded_model = object()

    manager.restore_state(restored_model, object())
    assert manager.initialize_warmup() is restored_model
    assert manager.initialize_profile() is restored_model
    assert manager.initialize_inference() is restored_model

    manager.load_profile("unused", loaded_model)
    assert manager.initialize_warmup() is loaded_model
    assert manager.initialize_profile() is loaded_model
    assert manager.initialize_inference() is loaded_model


class _SharedModuleModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        shared = torch.nn.Linear(2, 2)
        self.left = shared
        self.right = shared
        self.register_buffer("constant", torch.ones(2))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.right(self.left(inputs))


class _RejectClassRestoreModel(_SharedModuleModel):
    def __init__(self) -> None:
        super().__init__()
        self.reject_class_restore = False

    def __setattr__(self, name, value):
        if name == "__class__" and self.__dict__.get("reject_class_restore", False):
            raise RuntimeError("class restoration failed")
        super().__setattr__(name, value)


def test_prepare_final_model_in_place_preserves_identity_and_shutdown_restores_classes() -> None:
    manager = _make_tensor_manager(loader_type="strategy")
    model = _SharedModuleModel()
    modules_before = {name: id(module) for name, module in model.named_modules()}
    classes_before = {id(module): type(module) for module in model.modules()}
    parameters_before = {name: id(parameter) for name, parameter in model.named_parameters()}

    final_model = manager.prepare_final_model(model, in_place=True)

    assert final_model is model
    assert {name: id(module) for name, module in model.named_modules()} == modules_before
    assert {name: id(parameter) for name, parameter in model.named_parameters()} == parameters_before
    assert model.left is model.right
    assert type(model.left) is not classes_before[id(model.left)]
    assert isinstance(model.left, classes_before[id(model.left)])

    manager.shutdown()
    assert all(type(module) is classes_before[id(module)] for module in model.modules())


def test_old_manager_shutdown_preserves_new_owner_classes() -> None:
    first = _make_tensor_manager(loader_type="strategy")
    second = _make_tensor_manager(loader_type="strategy")
    model = _SharedModuleModel()
    original_classes = {id(module): type(module) for module in model.modules()}
    first.prepare_final_model(model, in_place=True)
    second.prepare_final_model(model, in_place=True)
    new_classes = {id(module): type(module) for module in model.modules()}

    first.shutdown()

    assert all(type(module) is new_classes[id(module)] for module in model.modules())
    second.shutdown()
    assert all(type(module) is original_classes[id(module)] for module in model.modules())


def test_shutdown_after_inherited_extension_handoff_preserves_new_owner() -> None:
    first = _make_tensor_manager(loader_type="strategy")
    second = _make_tensor_manager(loader_type="strategy")
    model = torch.nn.Linear(2, 2)
    first.prepare_final_model(model)
    torch.nn.utils.parametrizations.weight_norm(model)
    parametrized_class = type(model)
    second.prepare_final_model(model)
    second_class = type(model)

    first.shutdown()
    assert type(model) is second_class
    assert type(model).__dict__["_flextensor_manager_ref"]() is second
    second.shutdown()

    assert type(model) is parametrized_class
    assert all("_flextensor_manager_ref" not in cls.__dict__ for cls in type(model).__mro__)
    assert model.bias is model._parameters["bias"]


def test_failed_handoff_cleanup_preserves_previous_owner_classes() -> None:
    first = _make_tensor_manager(loader_type="strategy")
    second = _make_tensor_manager(loader_type="strategy")
    model = _SharedModuleModel()
    first.prepare_final_model(model, in_place=True)
    previous_classes = {id(module): type(module) for module in model.modules()}
    model.bad = _RejectClassRestoreModel()
    model.bad.reject_class_restore = True

    with pytest.raises(RuntimeError, match="class restoration failed"):
        second.prepare_final_model(model, in_place=True)
    second.shutdown()

    assert all(
        type(module) is previous_classes[id(module)] for module in model.modules() if id(module) in previous_classes
    )
    first.shutdown()


def test_shutdown_restores_in_place_classes_even_when_loader_shutdown_fails() -> None:
    manager = _make_tensor_manager(loader_type="strategy")
    model = _SharedModuleModel()
    classes_before = {id(module): type(module) for module in model.modules()}
    manager.prepare_final_model(model, in_place=True)
    manager.tensor_layer_loader = MagicMock()
    manager.tensor_layer_loader.shutdown.side_effect = RuntimeError("loader teardown failed")

    with pytest.raises(RuntimeError, match="loader teardown failed"):
        manager.shutdown()

    assert all(type(module) is classes_before[id(module)] for module in model.modules())


def test_shutdown_restores_classes_before_loader_teardown() -> None:
    manager = _make_tensor_manager(loader_type="strategy")
    model = _SharedModuleModel()
    classes_before = {id(module): type(module) for module in model.modules()}
    manager.prepare_final_model(model, in_place=True)
    manager.tensor_layer_loader = MagicMock()

    def assert_classes_restored():
        assert all(type(module) is classes_before[id(module)] for module in model.modules())

    manager.tensor_layer_loader.shutdown.side_effect = assert_classes_restored

    manager.shutdown()

    manager.tensor_layer_loader.shutdown.assert_called_once()


def test_failed_class_restoration_remains_tracked_and_aborts_loader_teardown() -> None:
    manager = _make_tensor_manager(loader_type="strategy")
    model = _RejectClassRestoreModel()
    original_class = type(model)
    manager.prepare_final_model(model, in_place=True)
    manager.tensor_layer_loader = MagicMock()
    model.reject_class_restore = True

    with pytest.raises(RuntimeError, match="class restoration failed"):
        manager.shutdown()

    manager.tensor_layer_loader.shutdown.assert_not_called()
    assert manager._in_place_original_classes == {model: original_class}

    model.reject_class_restore = False
    manager.shutdown()
    assert manager._in_place_original_classes == {}
    manager.tensor_layer_loader.shutdown.assert_called_once()


def _block_restore_case() -> tuple[
    TensorManager,
    torch.nn.Parameter,
    torch.Tensor,
    AllocationBlock,
    int,
    AllocationBlockController,
]:
    manager = _make_tensor_manager()
    parameter = torch.nn.Parameter(torch.arange(8, dtype=torch.float32), requires_grad=False)
    expected = parameter.detach().clone()
    block = AllocationBlock(
        device="cpu",
        host_pinner=manager.host_pinner,
        release_tensor_memory=True,
    )
    block.add(parameter)
    source_view = block.allocate()[0]
    source_storage = source_view.untyped_storage()._cdata  # noqa: SLF001

    runtime_view = expected.clone()
    set_tensor_data(parameter, runtime_view)
    controller = AllocationBlockController(
        allocation_ordered={},
        device_gpu=torch.device("cpu"),
        tensors_map={},
        strategy_map={},
        label_to_block_id={},
        host_pinner=manager.host_pinner,
    )
    controller.block_map_cpu = {"layer": block}
    controller.label_to_cpu_tensor_id_map = {"layer": [id(parameter)]}
    controller.tensor_id_to_view_map = {id(parameter): runtime_view}
    controller._owned_blocks = [block]  # noqa: SLF001 - construct focused controller fixture
    manager.tensors_map = {id(parameter): parameter}
    manager.tensor_layer_loader = MagicMock(
        spec=PreallocatedLoader,
        allocation_controller=controller,
        shutdown=controller.shutdown,
    )
    return manager, parameter, expected, block, source_storage, controller


def test_shutdown_transfers_regular_cpu_block_storage_back_to_model() -> None:
    manager, parameter, expected, _block, source_storage, controller = _block_restore_case()

    manager.shutdown()

    torch.testing.assert_close(parameter, expected)
    assert parameter.untyped_storage()._cdata == source_storage  # noqa: SLF001
    assert controller.block_map_cpu == {}


def test_reoffload_after_shutdown_accepts_disjoint_weights_in_retained_cpu_block() -> None:
    model = torch.nn.Linear(3, 2).requires_grad_(False)
    inputs = torch.arange(3.0)
    expected = model(inputs).clone()
    for _cycle in range(2):
        manager = _make_tensor_manager()
        manager.tensors_map = {id(tensor): tensor for tensor in model.parameters()}
        strategy = [
            TensorStatistics(
                tensor_id=id(tensor), name=name, size_bytes=tensor.numel() * tensor.element_size(), load_time_ms=0.0
            )
            for name, tensor in model.named_parameters()
        ]
        controller = AllocationBlockController(
            allocation_ordered={0: ["layer"]},
            device_gpu=torch.device("cpu"),
            tensors_map=manager.tensors_map,
            strategy_map={"layer": strategy},
            label_to_block_id={"layer": 0},
            host_pinner=manager.host_pinner,
        )
        cpu_storage_id = controller.block_map_cpu["layer"].block.untyped_storage()._cdata
        for tensor_id, view in controller.tensor_id_to_view_map.items():
            set_tensor_data(manager.tensors_map[tensor_id], view)
        controller.commit_construction()
        controller.schedule_transfer("layer", non_blocking=False)
        torch.testing.assert_close(model(inputs), expected)
        manager.tensor_layer_loader = MagicMock(
            spec=PreallocatedLoader, allocation_controller=controller, shutdown=controller.shutdown
        )

        manager.shutdown()

        torch.testing.assert_close(model(inputs), expected)
        assert model.weight.untyped_storage()._cdata == cpu_storage_id
        assert model.bias.untyped_storage()._cdata == cpu_storage_id


@pytest.mark.parametrize("pool_mode", ["private", "immediate", "deferred"])
@pytest.mark.parametrize("failed_block_kind", ["cpu", "slot"])
@pytest.mark.parametrize("preserve_model", [True, False], ids=["preserve", "discard"])
def test_shutdown_retries_partial_block_release(pool_mode: str, failed_block_kind: str, preserve_model: bool) -> None:
    pool = None if pool_mode == "private" else SharedGpuBlocks("cpu", defer_allocation=pool_mode == "deferred")
    inputs = torch.arange(3.0)
    for cycle in range(2):
        if cycle == 0 or not preserve_model:
            model = torch.nn.Sequential(torch.nn.Linear(3, 2), torch.nn.Linear(2, 2)).requires_grad_(False)
        expected = model(inputs).clone()
        weights = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
        parameter_ids = {name: id(parameter) for name, parameter in model.named_parameters()}
        manager = _make_tensor_manager()
        manager.tensors_map = {id(parameter): parameter for parameter in model.parameters()}
        strategies = {
            label: [
                TensorStatistics(
                    tensor_id=id(parameter),
                    name=f"{label}.{name}",
                    size_bytes=parameter.numel() * parameter.element_size(),
                    load_time_ms=0.0,
                )
                for name, parameter in module.named_parameters()
            ]
            for label, module in model.named_children()
        }
        controller = AllocationBlockController(
            allocation_ordered={index: [label] for index, label in enumerate(strategies)},
            device_gpu=torch.device("cpu"),
            tensors_map=manager.tensors_map,
            strategy_map=strategies,
            label_to_block_id={label: index for index, label in enumerate(strategies)},
            host_pinner=manager.host_pinner,
            shared_gpu_blocks=pool,
        )
        manager.tensor_layer_loader = MagicMock(
            spec=PreallocatedLoader, allocation_controller=controller, shutdown=controller.shutdown
        )
        try:
            if pool is not None and pool.defer_allocation:
                pool.allocate()
            for tensor_id, view in controller.tensor_id_to_view_map.items():
                set_tensor_data(manager.tensors_map[tensor_id], view)
            controller.commit_construction()
            for label in strategies:
                controller.schedule_transfer(label, non_blocking=False)
            torch.testing.assert_close(model(inputs), expected, rtol=0, atol=0)
            failed_block = (
                controller.block_map_cpu["0"] if failed_block_kind == "cpu" else controller.label_to_gpu_block["0"]
            )
            released_cpu_block = controller.block_map_cpu["1"]
            slot_storages = {
                StorageWeakRef(view.untyped_storage()) for view in controller.tensor_id_to_view_map.values()
            }
            pool_storage = pool.storage if pool is not None else None
            with (
                patch.object(failed_block, "release", side_effect=RuntimeError("injected block release failure")),
                pytest.raises(RuntimeError, match="cleanup remains incomplete for 1 block"),
            ):
                manager.shutdown(preserve_model=preserve_model)

            assert controller._owned_blocks == [failed_block]
            assert released_cpu_block.block is None and released_cpu_block.views == []
            if pool is not None:
                assert pool.storage is pool_storage and pool._clients == {controller._shared_layout_key}
            for name, parameter in model.named_parameters():
                assert id(parameter) == parameter_ids[name]
                assert StorageWeakRef(parameter.untyped_storage()) not in slot_storages
                expected_parameter = weights[name] if preserve_model else weights[name].new_empty(0)
                torch.testing.assert_close(parameter, expected_parameter, rtol=0, atol=0)
            maps_cleared = not any((
                controller.block_map_cpu,
                controller.label_to_cpu_tensor_id_map,
                controller.block_map_gpu,
                controller.label_to_gpu_block,
                controller.label_to_tensor_views_map,
                controller.gpu_block_view_map,
                controller.tensor_id_to_view_map,
            ))

            # Retry through the manager: stale maps used to fail in weight restoration
            # before the remaining block's release could be retried.
            manager.shutdown(preserve_model=preserve_model)
            assert maps_cleared
            assert controller._owned_blocks == [] and failed_block.block is None
            if pool is not None:
                assert pool.storage is None and pool.allocated_bytes == 0 and pool._clients == set()
            manager.shutdown(preserve_model=preserve_model)
            if preserve_model:
                torch.testing.assert_close(model(inputs), expected, rtol=0, atol=0)
        finally:
            # Also release retained handles when this regression runs against the old ordering.
            controller.shutdown()


def test_shutdown_copies_shm_block_storage_before_unmapping() -> None:
    manager, parameter, expected, block, source_storage, controller = _block_restore_case()
    runtime_storage = parameter.untyped_storage()._cdata  # noqa: SLF001
    block.shm_block = MagicMock()
    block.shm_block_name = "test"
    block.lock_class = MagicMock(return_value=MagicMock())

    manager.shutdown()

    torch.testing.assert_close(parameter, expected)
    assert parameter.untyped_storage()._cdata not in {source_storage, runtime_storage}  # noqa: SLF001
    assert controller.block_map_cpu == {}


def test_shutdown_can_discard_shm_backed_model_without_copying_weights() -> None:
    manager, parameter, _expected, block, _source_storage, controller = _block_restore_case()
    runtime_storage = parameter.untyped_storage()._cdata  # noqa: SLF001
    shm_block = MagicMock()
    block.shm_block = shm_block
    block.shm_block_name = "test"
    block.lock_class = MagicMock(return_value=MagicMock())

    with patch.object(manager, "_restore_block_loader_tensor_data") as restore_tensor_data:
        manager.shutdown(preserve_model=False)

    restore_tensor_data.assert_not_called()
    assert parameter.numel() == 0
    assert parameter.untyped_storage()._cdata != runtime_storage  # noqa: SLF001
    shm_block.close.assert_called_once_with()
    assert controller.block_map_cpu == {}


@contextmanager
def _ans_shared_restore_case(
    *, reordered: bool = True, prefetch: bool = True, compressed: bool = True
) -> Iterator[tuple[TensorManager, AllocationBlockController, SharedGpuBlocks, dict[int, torch.Tensor]]]:
    """CPU blocks and real lease/transfer bookkeeping with mocked CUDA streams and decoder."""
    manager = _make_tensor_manager()
    labels = ["L0", "L1", "L2"]
    manager.tensors_map = {index: torch.nn.Parameter(torch.arange(8.0) + index) for index in range(3)}
    expected = {tid: tensor.detach().clone() for tid, tensor in manager.tensors_map.items()}
    pool = SharedGpuBlocks("cpu")
    controller = AllocationBlockController(
        allocation_ordered={index: [label] for index, label in enumerate(labels)},
        device_gpu=torch.device("cpu"),
        tensors_map=manager.tensors_map,
        strategy_map={
            label: [TensorStatistics(tensor_id=index, name=label, size_bytes=32, load_time_ms=0.0)]
            for index, label in enumerate(labels)
        },
        label_to_block_id={label: index for index, label in enumerate(labels)},
        host_pinner=manager.host_pinner,
        shared_gpu_blocks=pool,
    )
    # Packing needs no CUDA pins. The real ANS ownership code requires a registry,
    # but the fake decoder uses ordinary CPU bytes and registers no payloads.
    controller.host_pinner = HostPinner(HostPinRegistry())
    ans = CpuAnsTransfer(controller, 2 << 20, None)
    controller.ans_transfer = ans
    decoder = MagicMock(spec=Decoder)
    decoder.gpu_bytes = 0
    backing = {label: block._require_block().clone() for label, block in controller.block_map_cpu.items()}

    def restore(label: str, _admit_host: object) -> torch.Tensor:
        assert pool._forward_owner is ans
        controller.gpu_block_view_map[label].copy_(backing[label])
        return backing[label].clone()

    decoder.restore.side_effect = restore
    ans.decoder = decoder
    ans.prepared = True
    if compressed:
        ans.blocks = dict.fromkeys(labels)
        ans._retire_raw()
    controller.commit_construction()
    for tid, view in controller.tensor_id_to_view_map.items():
        set_tensor_data(manager.tensors_map[tid], view)

    with _mocked_cuda_loader(
        labels=labels, unique_resident=True, gpu_blocks=pool, reordered=reordered, pipelined_fill=prefetch
    ) as (loader, _):
        loader.allocation_controller = controller
        loader.piecewise_prefetch_policy = PiecewisePrefetchPolicy(enabled=True, strict=True)
        ans.stream = loader.transfer_stream
        manager.tensor_layer_loader = loader
        try:
            yield manager, controller, pool, expected
        finally:
            # Cleanup also works when running these regressions against the broken code.
            pool.abort_forward(loader)
            loader.piecewise_prefetch_policy.reset()
            manager.shutdown()


@pytest.mark.parametrize(
    ("reordered", "prefetch"), [(False, False), (True, False), (True, True)], ids=["batch", "reordered", "prefetch"]
)
@pytest.mark.parametrize("lease_depth", [1, 3])
def test_ans_shutdown_retires_all_implicit_lease_levels(reordered: bool, prefetch: bool, lease_depth: int) -> None:
    with _ans_shared_restore_case(reordered=reordered, prefetch=prefetch) as (manager, controller, pool, expected):
        loader = manager.tensor_layer_loader
        decoder = controller.ans_transfer.decoder
        for _ in range(lease_depth):
            # Visit another trap before restarting: replaying only L0 keeps
            # the same active prefetch pass instead of acquiring a new lease.
            for label in ("L0", "L1"):
                loader.enter(label)
                loader.exit(label)
        assert pool._forward_owner is loader and pool._lease_depth == lease_depth
        assert loader._memory_claim_depth == 0

        manager.shutdown()

        for tid, original in expected.items():
            torch.testing.assert_close(manager.tensors_map[tid], original, rtol=0, atol=0)
        assert decoder.restore.call_count == len(expected)
        decoder.close.assert_called_once_with()
        assert not loader._transfer_runtime.is_active and not loader.scheduled_transfers
        assert not controller._owned_blocks and not controller.ans_transfer.blocks
        assert pool._forward_owner is None and pool._lease_depth == 0
        assert pool.storage is None and not pool._clients
        manager.shutdown()  # The transfer runtime is already closed.
        decoder.close.assert_called_once_with()


@pytest.mark.parametrize("claim_depth", [1, 2])
@pytest.mark.parametrize("compressed", [False, True], ids=["raw-fallback", "compressed"])
def test_ans_restore_preserves_explicit_claim(claim_depth: int, compressed: bool) -> None:
    with _ans_shared_restore_case(compressed=compressed) as (manager, controller, pool, _expected):
        loader = manager.tensor_layer_loader
        decoder = controller.ans_transfer.decoder
        with ExitStack() as claims:
            for _ in range(claim_depth):
                claims.enter_context(loader.claim_memory(prepare_weights=False))
            loader.enter("L0")
            pending = dict(loader.scheduled_transfers)
            assert pending and loader._transfer_runtime.is_active

            with pytest.raises(RuntimeError, match=r"claim|lease"):
                manager._restore_block_loader_tensor_data()

            assert pool._forward_owner is loader and pool._lease_depth == claim_depth
            assert loader._memory_claim_depth == claim_depth
            assert loader._transfer_runtime.is_active and loader.scheduled_transfers == pending
            assert controller._owned_blocks and controller.tensor_id_to_view_map
            decoder.restore.assert_not_called()
            decoder.close.assert_not_called()
            loader.exit("L0")


@pytest.mark.parametrize("explicit", [False, True], ids=["foreign-forward", "foreign-claim"])
@pytest.mark.parametrize("compressed", [False, True], ids=["raw-fallback", "compressed"])
def test_ans_restore_preserves_foreign_owner(explicit: bool, compressed: bool) -> None:
    with (
        _ans_shared_restore_case(compressed=compressed) as (manager, controller, pool, _expected),
        _mocked_cuda_loader(labels=["L0", "L1", "L2"], unique_resident=True, gpu_blocks=pool, pipelined_fill=True) as (
            foreign,
            _,
        ),
        foreign.claim_memory(prepare_weights=False) if explicit else nullcontext(),
    ):
        foreign.enter("L0")
        pending = dict(foreign.scheduled_transfers)
        lease = (pool._lease_depth, pool._lease_thread, pool._lease_stream, pool._slots_valid)
        try:
            with pytest.raises(RuntimeError, match="another lease"):
                manager._restore_block_loader_tensor_data()
            assert pool._forward_owner is foreign
            assert (pool._lease_depth, pool._lease_thread, pool._lease_stream, pool._slots_valid) == lease
            assert foreign._transfer_runtime.is_active and foreign.scheduled_transfers == pending
            controller.ans_transfer.decoder.restore.assert_not_called()
            controller.ans_transfer.decoder.close.assert_not_called()
        finally:
            foreign.exit("L0")
            for label in ("L1", "L2"):
                foreign.enter(label)
                foreign.exit(label)


def test_ans_restore_preserves_own_lease_on_another_thread() -> None:
    with _ans_shared_restore_case() as (manager, controller, pool, _expected), ThreadPoolExecutor(1) as worker:
        loader = manager.tensor_layer_loader
        worker.submit(loader.enter, "L0").result(timeout=10)
        pending = dict(loader.scheduled_transfers)
        lease = (pool._lease_depth, pool._lease_thread, pool._lease_stream, pool._slots_valid)
        try:
            with pytest.raises(RuntimeError, match="another lease"):
                manager._restore_block_loader_tensor_data()
            assert pool._forward_owner is loader
            assert (pool._lease_depth, pool._lease_thread, pool._lease_stream, pool._slots_valid) == lease
            assert loader._transfer_runtime.is_active and loader.scheduled_transfers == pending
            controller.ans_transfer.decoder.restore.assert_not_called()
            controller.ans_transfer.decoder.close.assert_not_called()
        finally:
            worker.submit(loader.exit, "L0").result(timeout=10)
            for label in ("L1", "L2"):
                worker.submit(loader.enter, label).result(timeout=10)
                worker.submit(loader.exit, label).result(timeout=10)


@pytest.mark.parametrize("failure", ["device_sync", "transfer_join"])
def test_ans_restore_sync_failure_retains_lease_and_backing_for_retry(failure: str) -> None:
    with _ans_shared_restore_case() as (manager, controller, pool, expected):
        loader = manager.tensor_layer_loader
        decoder = controller.ans_transfer.decoder
        loader.enter("L0")
        pending = dict(loader.scheduled_transfers)
        with ExitStack() as injected:
            if failure == "device_sync":
                injected.enter_context(patch.object(manager, "device_gpu", torch.device("cuda:0")))
                injected.enter_context(
                    patch("torch.cuda.synchronize", side_effect=RuntimeError("injected sync failure"))
                )
            else:
                injected.enter_context(
                    patch.object(
                        loader._transfer_runtime,
                        "join",
                        side_effect=TransferStreamSynchronizationError("injected sync failure"),
                    )
                )
            with pytest.raises(RuntimeError, match="injected sync failure"):
                manager.shutdown()
        assert pool._forward_owner is loader and pool._lease_depth == 1
        assert loader._transfer_runtime.is_active and loader.scheduled_transfers == pending
        assert controller._owned_blocks and controller.ans_transfer.blocks
        decoder.restore.assert_not_called()
        decoder.close.assert_not_called()

        manager.shutdown()
        for tid, original in expected.items():
            torch.testing.assert_close(manager.tensors_map[tid], original, rtol=0, atol=0)
        assert pool.storage is None and pool._forward_owner is None


def test_ans_restore_quiesces_before_releasing_output_lease() -> None:
    with _ans_shared_restore_case() as (manager, controller, pool, _expected):
        loader = manager.tensor_layer_loader
        loader.enter("L0")
        calls = MagicMock()
        with (
            patch.object(manager, "device_gpu", torch.device("cuda:0")),
            patch("torch.cuda.synchronize") as synchronize,
            patch.object(loader._transfer_runtime, "join", wraps=loader._transfer_runtime.join) as join,
            patch.object(pool, "abort_forward", wraps=pool.abort_forward) as abort,
        ):
            calls.attach_mock(synchronize, "synchronize")
            calls.attach_mock(join, "join")
            calls.attach_mock(abort, "abort")
            calls.attach_mock(controller.ans_transfer.decoder.restore, "decode")
            manager._restore_block_loader_tensor_data()
        operations = [entry[0] for entry in calls.mock_calls]
        assert operations[:3] == ["synchronize", "join", "abort"]
        assert operations.index("abort") < operations.index("decode")
        assert not loader.scheduled_transfers and not loader._transfer_runtime.is_active
        assert pool._forward_owner is None and pool._lease_depth == 0


def test_ans_restore_retries_its_decoder_lease_after_failed_sync() -> None:
    with _ans_shared_restore_case() as (manager, controller, pool, expected):
        ans = controller.ans_transfer
        manager.tensor_layer_loader.enter("L0")
        try:
            with (
                patch.object(
                    ans, "synchronize", side_effect=TransferStreamSynchronizationError("injected decode sync")
                ),
                pytest.raises(TransferStreamSynchronizationError, match="injected decode sync"),
            ):
                manager.shutdown()
            assert pool._forward_owner is ans and pool._lease_depth == 1
            assert controller._owned_blocks and ans.blocks and ans.decoder is not None
            ans.decoder.close.assert_not_called()

            manager.shutdown()

            for tid, original in expected.items():
                torch.testing.assert_close(manager.tensors_map[tid], original, rtol=0, atol=0)
            assert pool._forward_owner is None and pool.storage is None
        finally:
            pool.abort_forward(ans)


def test_ans_shutdown_retry_after_transfer_runtime_closed() -> None:
    with _ans_shared_restore_case() as (manager, controller, pool, expected):
        decoder = controller.ans_transfer.decoder
        decoder.close.side_effect = [RuntimeError("injected decoder close failure"), None]
        with pytest.raises(RuntimeError, match="injected decoder close failure"):
            manager.shutdown()
        assert not manager.tensor_layer_loader._transfer_runtime.is_active
        assert controller._owned_blocks and controller.ans_transfer.decoder is decoder
        assert pool._forward_owner is None and pool.storage is not None

        manager.shutdown()
        for tid, original in expected.items():
            torch.testing.assert_close(manager.tensors_map[tid], original, rtol=0, atol=0)
        assert pool.storage is None and not controller._owned_blocks


def _deferred_ans_shutdown_case(
    *, partial_binding: bool = False
) -> tuple[TensorManager, AllocationBlockController, SharedGpuBlocks, dict[int, torch.Tensor]]:
    """Use real CPU blocks/recovery with a mock codec; no CUDA work is needed."""
    manager = _make_tensor_manager()
    model = torch.nn.Linear(3, 2, device="cpu").requires_grad_(False)
    manager.model = model
    manager.tensors_map = {id(parameter): parameter for parameter in model.parameters()}
    expected = {tid: parameter.detach().clone() for tid, parameter in manager.tensors_map.items()}
    strategy = [
        TensorStatistics(
            tensor_id=id(parameter),
            name=name,
            size_bytes=parameter.numel() * parameter.element_size(),
            load_time_ms=0.0,
        )
        for name, parameter in model.named_parameters()
    ]
    pool = SharedGpuBlocks("cpu", defer_allocation=True)
    controller = AllocationBlockController(
        allocation_ordered={0: ["layer"]},
        device_gpu=torch.device("cpu"),
        tensors_map=manager.tensors_map,
        strategy_map={"layer": strategy},
        label_to_block_id={"layer": 0},
        host_pinner=manager.host_pinner,
        shared_gpu_blocks=pool,
    )
    controller.ans_transfer = MagicMock()
    controller.commit_construction()
    assert controller._construction_rollback._tensor_rollbacks
    manager.tensor_layer_loader = MagicMock(
        spec=PreallocatedLoader, allocation_controller=controller, shutdown=controller.shutdown
    )
    if partial_binding:

        def fail_binding() -> None:
            tid = next(iter(controller.tensor_id_to_view_map))
            set_tensor_data(manager.tensors_map[tid], controller.tensor_id_to_view_map[tid])
            raise RuntimeError("injected partial binding failure")

        controller.defer_model_binding(fail_binding)
        with pytest.raises(RuntimeError, match="injected partial binding failure"):
            pool.allocate()
        assert not controller.shared_ready
    return manager, controller, pool, expected


@pytest.mark.parametrize("preserve_model", [True, False])
def test_deferred_ans_shutdown_restores_only_when_preserving_model(preserve_model: bool) -> None:
    manager, controller, pool, expected = _deferred_ans_shutdown_case()
    block = controller.block_map_cpu["layer"]
    restore_source = MagicMock(return_value=block.views)
    controller._construction_rollback.replace_source(block, restore_source)

    manager.shutdown(preserve_model=preserve_model)

    if preserve_model:
        restore_source.assert_called_once_with()
        for tid, original in expected.items():
            torch.testing.assert_close(manager.tensors_map[tid], original, rtol=0, atol=0)
    else:
        restore_source.assert_not_called()
        assert all(parameter.numel() == 0 for parameter in manager.tensors_map.values())
    assert not controller._construction_rollback._tensor_rollbacks
    assert not controller._construction_rollback._replacement_sources
    assert not controller._owned_blocks and not controller.block_map_cpu
    assert pool.storage is None and not pool._clients and not pool._pending_layouts
    controller.ans_transfer.close.assert_called_once_with()


@pytest.mark.parametrize("failed_binding", [False, True], ids=["before_allocate", "failed_binding"])
def test_deferred_ans_restore_exhaustion_keeps_owners_for_retry(failed_binding: bool) -> None:
    manager, controller, pool, expected = _deferred_ans_shutdown_case()
    if failed_binding:
        controller.defer_model_binding(MagicMock(side_effect=RuntimeError("injected binding failure")))
        with pytest.raises(RuntimeError, match="injected binding failure"):
            pool.allocate()
    rollback = controller._construction_rollback
    blocks = list(controller._owned_blocks)
    storage = pool.storage
    try:
        with (
            patch.object(rollback, "restore", wraps=rollback.restore) as restore,
            patch.object(
                rollback, "_restore_tensor_from_view", side_effect=RuntimeError("injected restore failure")
            ) as restore_tensor,
            patch.object(manager.host_pinner, "release_all") as release_pins,
            patch.object(manager.tensor_layer_loader, "shutdown", wraps=controller.shutdown) as shutdown_loader,
        ):
            with pytest.raises(RuntimeError, match="Deferred CPU-ANS source recovery is incomplete"):
                manager.shutdown()

            restore.assert_called_once_with(attempts=2)
            assert restore_tensor.call_count == 2 * len(expected)
            assert rollback._tensor_rollbacks
            assert controller._owned_blocks == blocks and controller.block_map_cpu
            assert pool.storage is storage and pool._clients
            controller.ans_transfer.close.assert_not_called()
            shutdown_loader.assert_not_called()
            release_pins.assert_not_called()

        manager.shutdown()
        for tid, original in expected.items():
            torch.testing.assert_close(manager.tensors_map[tid], original, rtol=0, atol=0)
        assert not rollback._tensor_rollbacks and not rollback._replacement_sources
        assert not controller._owned_blocks and not controller.block_map_cpu
        assert pool.storage is None and not pool._clients
        controller.ans_transfer.close.assert_called_once_with()
    finally:
        manager.shutdown()


def test_deferred_ans_discard_retains_recovery_until_all_views_detach() -> None:
    manager, controller, pool, _expected = _deferred_ans_shutdown_case(partial_binding=True)
    rollback = controller._construction_rollback
    with patch.object(rollback, "commit", wraps=rollback.commit) as commit:
        with (
            patch("flextensor.loaders.set_tensor_data", side_effect=RuntimeError("injected detach failure")),
            pytest.raises(RuntimeError, match="injected detach failure"),
        ):
            manager.shutdown(preserve_model=False)

        commit.assert_not_called()
        assert rollback._tensor_rollbacks
        assert pool.storage is not None and controller._owned_blocks
        controller.ans_transfer.synchronize.assert_not_called()
        controller.ans_transfer.close.assert_not_called()

        manager.shutdown(preserve_model=False)
        commit.assert_called_once_with()

    assert all(parameter.numel() == 0 for parameter in manager.tensors_map.values())
    assert not controller._owned_blocks and not controller.block_map_cpu
    assert pool.storage is None and not pool._clients


def test_deferred_ans_discard_retains_buffers_when_synchronization_fails() -> None:
    manager, controller, pool, _expected = _deferred_ans_shutdown_case(partial_binding=True)
    controller.ans_transfer.synchronize.side_effect = TransferStreamSynchronizationError("injected sync failure")
    with patch.object(manager.host_pinner, "release_all") as release_pins:
        with pytest.raises(TransferStreamSynchronizationError, match="injected sync failure"):
            manager.shutdown(preserve_model=False)

        assert all(parameter.numel() == 0 for parameter in manager.tensors_map.values())
        assert not controller._construction_rollback._tensor_rollbacks
        assert controller.block_map_cpu["layer"].block is not None
        assert controller._owned_blocks and pool.storage is not None and pool._clients
        controller.ans_transfer.close.assert_not_called()
        release_pins.assert_not_called()

        controller.ans_transfer.synchronize.side_effect = None
        manager.shutdown(preserve_model=False)
        release_pins.assert_called_once_with()

    assert all(parameter.numel() == 0 for parameter in manager.tensors_map.values())
    assert not controller._owned_blocks and not controller.block_map_cpu
    assert pool.storage is None and not pool._clients
    controller.ans_transfer.close.assert_called_once_with()


def test_noop_prepare_final_model_accepts_in_place() -> None:
    model = _SharedModuleModel()
    assert NoOpTensorManager(device_gpu="cpu").prepare_final_model(model, in_place=True) is model
