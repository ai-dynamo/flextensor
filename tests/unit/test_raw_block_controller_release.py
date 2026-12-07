# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``RawBlockController`` source-weight release and GPU teardown for compiled re-plan."""

from unittest.mock import patch

import pytest
import torch

from flextensor.collectors import TensorStatistics
from flextensor.construction_rollback import ConstructionRollback
from flextensor.host_pinning import make_host_pinner
from flextensor.loaders import RawBlockController


def _tensor_stats(tensor_id: int, size_bytes: int) -> TensorStatistics:
    return TensorStatistics(tensor_id=tensor_id, name=f"t{tensor_id}", size_bytes=size_bytes, load_time_ms=0.0)


def _build_controller(*, release_tensor_memory: bool) -> tuple[RawBlockController, dict[int, torch.Tensor]]:
    label = "model.layers.0"
    nbytes = 64
    src = torch.arange(nbytes, dtype=torch.uint8)
    tensors_map = {1: src}
    controller = RawBlockController(
        label_to_size_map={label: nbytes},
        block_sizes={0: nbytes},
        device_gpu=torch.device("cpu"),
        tensors_map=tensors_map,
        strategy_map={label: [_tensor_stats(tensor_id=1, size_bytes=nbytes)]},
        label_to_block_id={label: 0},
        host_pinner=make_host_pinner(False, "torch"),
        release_tensor_memory=release_tensor_memory,
    )
    return controller, tensors_map


def test_release_tensor_memory_true_empties_source_weight() -> None:
    _controller, tensors_map = _build_controller(release_tensor_memory=True)
    assert tensors_map[1].numel() == 0


def test_release_tensor_memory_false_preserves_source_weight() -> None:
    _controller, tensors_map = _build_controller(release_tensor_memory=False)
    assert tensors_map[1].numel() == 64
    assert torch.equal(tensors_map[1], torch.arange(64, dtype=torch.uint8))


def test_release_tensor_memory_defaults_to_true() -> None:
    label = "model.layers.0"
    nbytes = 32
    tensors_map = {1: torch.ones(nbytes, dtype=torch.uint8)}
    RawBlockController(
        label_to_size_map={label: nbytes},
        block_sizes={0: nbytes},
        device_gpu=torch.device("cpu"),
        tensors_map=tensors_map,
        strategy_map={label: [_tensor_stats(tensor_id=1, size_bytes=nbytes)]},
        label_to_block_id={label: 0},
        host_pinner=make_host_pinner(False, "torch"),
    )
    assert tensors_map[1].numel() == 0


def test_release_gpu_blocks_drops_all_gpu_references() -> None:
    controller, _tensors_map = _build_controller(release_tensor_memory=False)
    assert controller.block_map_gpu
    assert controller.gpu_block_view_map
    assert controller.label_to_tensor_views_map
    assert controller.tensor_id_to_view_map

    controller.release_gpu_blocks()

    assert controller.block_map_gpu == {}
    assert controller.gpu_block_view_map == {}
    assert controller.label_to_tensor_views_map == {}
    assert controller.tensor_id_to_view_map == {}


@pytest.mark.parametrize("mode", ["torch", "host_register"])
def test_shutdown_unregisters_cpu_blocks(registering_cudart, mode: str) -> None:
    """Re-plan drops a loader through shutdown(); its pinned CPU blocks must not stay registered."""
    nbytes = 2 << 20
    label = "model.layers.0"
    controller = RawBlockController(
        label_to_size_map={label: nbytes},
        block_sizes={0: nbytes},
        device_gpu=torch.device("cpu"),
        tensors_map={1: torch.ones(nbytes, dtype=torch.uint8)},
        strategy_map={label: [_tensor_stats(tensor_id=1, size_bytes=nbytes)]},
        label_to_block_id={label: 0},
        host_pinner=make_host_pinner(True, mode),
    )
    assert len(registering_cudart.registered) == 1

    controller.shutdown()

    assert registering_cudart.registered == {}


def _bind_to_loader_views(controller: RawBlockController, tensors_map: dict[int, torch.Tensor]) -> None:
    for tensor_id, view in controller.get_tensor_id_to_view_mapping().items():
        tensors_map[tensor_id].data = view


def test_restore_tensor_data_keeps_source_values_after_shutdown() -> None:
    controller, tensors_map = _build_controller(release_tensor_memory=True)
    _bind_to_loader_views(controller, tensors_map)
    loader_storage = tensors_map[1].untyped_storage().data_ptr()

    controller.restore_tensor_data(tensors_map)
    restored = tensors_map[1]
    controller.restore_tensor_data(tensors_map)  # A repeated restore leaves rebound tensors alone.
    controller.shutdown()

    assert tensors_map[1] is restored
    assert tensors_map[1].untyped_storage().data_ptr() != loader_storage
    assert torch.equal(tensors_map[1], torch.arange(64, dtype=torch.uint8))


def test_discard_tensor_data_detaches_tensors_without_copying() -> None:
    controller, tensors_map = _build_controller(release_tensor_memory=True)
    _bind_to_loader_views(controller, tensors_map)

    controller.discard_tensor_data(tensors_map)
    controller.shutdown()

    assert tensors_map[1].numel() == 0
    assert tensors_map[1].dtype == torch.uint8


def test_export_block_descriptors_is_empty_without_encoded_payloads() -> None:
    controller, _tensors_map = _build_controller(release_tensor_memory=False)

    assert controller.export_block_descriptors() == {}
    controller.shutdown()


class _SetupError(RuntimeError):
    pass


@pytest.mark.parametrize("failure", ["constructor", "handoff"])
def test_failed_setup_frees_each_label_before_restoring_the_next(monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    """Recovery holds at most the label being restored next to its restored copy, never every raw block."""
    tensors = {tid: torch.arange(64, dtype=torch.uint8) + tid for tid in (1, 2, 3)}
    expected = {tid: tensor.clone() for tid, tensor in tensors.items()}
    strategy = {f"layer{tid}": [_tensor_stats(tensor_id=tid, size_bytes=64)] for tid in tensors}
    sizes = dict.fromkeys(strategy, 64)
    controller = RawBlockController.__new__(RawBlockController)
    live_at_restore: list[int] = []
    restore_tensor = ConstructionRollback._restore_tensor_from_view

    def record_restore(_cls: type, snapshot: object, view: torch.Tensor) -> None:
        live_at_restore.append(len(controller.block_map_cpu))
        restore_tensor(snapshot, view)

    monkeypatch.setattr(ConstructionRollback, "_restore_tensor_from_view", classmethod(record_restore))
    for _cycle in range(2):
        live_at_restore.clear()
        arguments = (sizes, {0: 64}, torch.device("cpu"), tensors, strategy, dict.fromkeys(strategy, 0))
        options = {"host_pinner": make_host_pinner(False, "torch"), "retain_rollback": True}
        if failure == "constructor":
            with (
                patch.object(RawBlockController, "prepare_tensor_id_to_view_mapping", side_effect=_SetupError()),
                pytest.raises(_SetupError),
            ):
                controller.__init__(*arguments, **options)
        else:
            controller.__init__(*arguments, **options)
            assert all(tensor.numel() == 0 for tensor in tensors.values())
            controller.abort_construction(_SetupError())

        assert live_at_restore == [3, 2, 1]
        assert controller.block_map_cpu == {}
        for tid, tensor in tensors.items():
            assert torch.equal(tensor, expected[tid])
