# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unique storage, not only registered logical tensor bytes, constrains raw planning."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode

from flextensor import offload_state_builder
from flextensor.config import OffloadConfig
from flextensor.host_pinning import HostPinner, HostPinRegistry
from flextensor.model_state_capture import capture_model_state
from flextensor.strategy import BlockStrategyData, StrategyResult

from ._v2_test_utils import _assert_value_only, _set_cuda_snapshot

if TYPE_CHECKING:
    from flextensor.collectors import LayerStatistics


class FixedPlan:
    """Three 64-byte payloads share two slots; the first 64-byte weight stays resident."""

    def __init__(self, loader_type: str = "raw_block_transfer") -> None:
        self.loader_type = loader_type
        self.budgets: list[int | None] = []

    def compute(
        self,
        layer_stats: list[LayerStatistics],
        memory_stats: dict[int, float] | None = None,
        max_gpu_mem_bytes: int | None = None,
    ) -> StrategyResult:
        self.budgets.append(max_gpu_mem_bytes)
        labels = [layer.label for layer in layer_stats]
        strategy = {labels[index]: list(layer_stats[index + 1].tensors) for index in range(3)}
        blocks = None
        if self.loader_type != "strategy":
            blocks = BlockStrategyData(
                allocation_ordered={0: [labels[0], labels[2]], 1: [labels[1]]},
                label_to_size_map=dict.fromkeys(labels[:3], 64),
                block_sizes={0: 64, 1: 64},
                label_to_block_id={label: index % 2 for index, label in enumerate(labels[:3])},
                transfer_to_compute_map={labels[index]: labels[index + 1] for index in range(3)},
            )
        return StrategyResult(strategy_map=strategy, block_data=blocks)


class StorageModel(nn.Module):
    """Typed fixture with flexible sidecars, intentionally not registered as buffers."""

    sidecar: Any
    nested: Any

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(4, 4, bias=False) for _ in range(4)])


@pytest.fixture
def model() -> StorageModel:
    return StorageModel()


def scan_model(bootstrap_module: Any, model: StorageModel) -> Any:
    return bootstrap_module.model_scan.scan_loaded_model(
        model, tuple((0, index, layer) for index, layer in enumerate(model.layers)), torch.device("cuda:0")
    )


def build(
    bootstrap_module: Any,
    model: StorageModel,
    strategy: FixedPlan,
    fraction: float | None = None,
) -> Any:
    return bootstrap_module.state_builder.build_conservative_state(
        scan_model(bootstrap_module, model),
        OffloadConfig(
            transfer_mode=strategy.loader_type,
            load_strategy=strategy,
            num_blocks=2,
            min_blocks=2,
            max_gpu_mem_fraction=fraction,
            pinned_memory=False,
        ),
        torch.device("cuda:0"),
        memory_stats={64: 0.1},
    )


def test_scan_includes_nested_unnamed_storage_without_inventing_profile_names(
    bootstrap_module: Any, model: StorageModel
) -> None:
    model.sidecar = {"views": [torch.empty(16)[2:6]]}
    scale = torch.empty(8)
    vars(model.layers[0].weight)["scale"] = scale
    scan = scan_model(bootstrap_module, model)
    captured = capture_model_state(model)
    storages = {item.key: item.nbytes for item in scan.storage_by_tensor_id.values()}
    assert sum(storages.values()) == sum(item.nbytes for item in captured.storages) == 256 + 64 + 32
    assert len(scan.name_by_tensor_id) == 4
    assert {item.name for layer in scan.layer_stats for item in layer.tensors} == {
        f"layers.{index}.weight" for index in range(4)
    }
    assert id(scale) in scan.storage_by_tensor_id
    _assert_value_only(scan)


@pytest.mark.parametrize("registered", [False, True])
def test_hidden_storage_rejects_the_previously_accepted_192_byte_raw_plan(
    bootstrap_module: Any, monkeypatch: pytest.MonkeyPatch, model: StorageModel, registered: bool
) -> None:
    if registered:
        model.register_buffer("sidecar", torch.empty(8))
    else:
        model.sidecar = torch.empty(8)
    strategy = FixedPlan()
    _set_cuda_snapshot(monkeypatch, bootstrap_module, available=192, total=1024)
    with pytest.raises(bootstrap_module.VllmFlexTensorV2Error, match="peak=192 budget=160"):
        build(bootstrap_module, model, strategy)
    assert strategy.budgets == [160]

    _set_cuda_snapshot(monkeypatch, bootstrap_module, available=224, total=1024)
    state = build(bootstrap_module, model, strategy)
    assert state.gpu_budget_bytes == 224
    assert strategy.budgets == [160, 192]
    assert sum(state.block_sizes.values()) == 128
    assert sum(item.size_bytes for row in state.load_strategy.values() for item in row) == 192
    assert ("sidecar" in state.gpu_tensors_names) is registered
    assert state.ans_plan is None
    state.validate_internal()
    _assert_value_only(state)


def test_budget_excludes_gpu_memory_kept_by_ans_planning(
    bootstrap_module: Any, monkeypatch: pytest.MonkeyPatch, model: StorageModel
) -> None:
    strategy = FixedPlan()
    _set_cuda_snapshot(monkeypatch, bootstrap_module, available=256, total=1024)

    def plan(inner: FixedPlan, *_args: object) -> FixedPlan:
        # The codec and calibration keep GPU memory past planning.
        _set_cuda_snapshot(monkeypatch, bootstrap_module, available=224, total=1024)
        return inner

    monkeypatch.setattr(offload_state_builder, "_ans_planning_strategy", plan)
    reserve = Mock(return_value=32)
    monkeypatch.setattr(offload_state_builder, "ans_codec_reserve_bytes", reserve)
    state = bootstrap_module.state_builder.build_conservative_state(
        scan_model(bootstrap_module, model),
        OffloadConfig(
            transfer_mode=strategy.loader_type,
            load_strategy=strategy,
            num_blocks=2,
            min_blocks=2,
            cpu_ans_enabled=True,
            cpu_ans_planning=True,
            pinned_memory_mode="host_register",
        ),
        torch.device("cuda:1"),
        memory_stats={64: 0.1},
        tensors={},
        host_pinner=HostPinner(HostPinRegistry()),
    )
    assert reserve.call_count == 1 and reserve.call_args.args[2] == torch.device("cuda:1")
    # The strategy leaves the codec's footprint free; the stored budget keeps it as runtime CPU-ANS headroom.
    assert state.gpu_budget_bytes == 224
    assert strategy.budgets == [192]
    # Planning ran but produced no plan, as when calibration fails: the worker times every block.
    assert state.ans_plan == {}


@pytest.mark.parametrize("error", [RuntimeError("CUDA out of memory"), ValueError("decode fit did not converge")])
def test_failed_ans_planning_builds_the_raw_strategy_and_times_every_block(
    bootstrap_module: Any,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    model: StorageModel,
    error: Exception,
) -> None:
    from flextensor.compression import planning

    monkeypatch.setattr(planning, "measure_planning_inputs", Mock(side_effect=error))
    monkeypatch.setattr(offload_state_builder, "_ans_codec_reserve", lambda *_args: 32)
    _set_cuda_snapshot(monkeypatch, bootstrap_module, available=256, total=1024)
    strategy = FixedPlan()
    compute = Mock(wraps=strategy.compute)
    monkeypatch.setattr(strategy, "compute", compute)
    state = bootstrap_module.state_builder.build_conservative_state(
        scan_model(bootstrap_module, model),
        OffloadConfig(
            transfer_mode=strategy.loader_type,
            load_strategy=strategy,
            num_blocks=2,
            min_blocks=2,
            cpu_ans_enabled=True,
            cpu_ans_planning=True,
            pinned_memory_mode="host_register",
        ),
        torch.device("cuda:0"),
        memory_stats={64: 0.1},
        tensors={id(parameter): parameter for parameter in model.parameters()},
        host_pinner=HostPinner(HostPinRegistry()),
    )
    # The configured strategy itself ran, on the raw transfer table rather than the ANS cost.
    assert compute.call_count == 1 and compute.call_args.args[1] == {64: 0.1}
    assert f"CPU-ANS planning unavailable, timing every block instead: {error}" in caplog.text
    assert "Set cpu_ans_planning=False or FT_CPU_ANS_PLANNING=0" in caplog.text
    assert state.ans_plan == {}


@pytest.mark.parametrize("host_pinner", [None, HostPinner()], ids=["missing", "torch"])
def test_planning_enabled_builder_requires_raw_host_pinner_before_measurement(
    bootstrap_module: Any, monkeypatch: pytest.MonkeyPatch, model: StorageModel, host_pinner: HostPinner | None
) -> None:
    from flextensor.compression import planning

    measured = Mock(side_effect=AssertionError("Calibration started without the raw pinner"))
    monkeypatch.setattr(planning, "measure_planning_inputs", measured)
    with pytest.raises(bootstrap_module.VllmFlexTensorV2Error, match="supply it or set cpu_ans_planning=False"):
        bootstrap_module.state_builder.build_conservative_state(
            scan_model(bootstrap_module, model),
            OffloadConfig(cpu_ans_enabled=True),
            torch.device("cuda:0"),
            memory_stats={64: 0.1},
            tensors={id(parameter): parameter for parameter in model.parameters()},
            host_pinner=host_pinner,
        )
    measured.assert_not_called()


def test_vllm_builder_does_not_swallow_or_translate_calibration_cleanup_error(
    bootstrap_module: Any, monkeypatch: pytest.MonkeyPatch, model: StorageModel
) -> None:
    from flextensor.compression import planning

    pinner = HostPinner(HostPinRegistry())
    resources = planning._CalibrationResources(pinner, Mock(spec=torch.cuda.Stream), None)
    error = planning.CalibrationCleanupError(resources)
    measured = Mock(side_effect=error)
    monkeypatch.setattr(planning, "measure_planning_inputs", measured)
    with pytest.raises(planning.CalibrationCleanupError) as raised:
        bootstrap_module.state_builder.build_conservative_state(
            scan_model(bootstrap_module, model),
            OffloadConfig(cpu_ans_enabled=True),
            torch.device("cuda:0"),
            memory_stats={64: 0.1},
            tensors={id(parameter): parameter for parameter in model.parameters()},
            host_pinner=pinner,
        )
    assert raised.value is error
    assert measured.call_args.kwargs == {"host_pinner": pinner, "use_shm": False}
    error.close()


@pytest.mark.parametrize("loader_type", ["strategy", "allocation_block_transfer", "raw_block_transfer"])
def test_aliases_and_padded_constants_reserve_one_full_allocation(
    bootstrap_module: Any,
    monkeypatch: pytest.MonkeyPatch,
    model: StorageModel,
    loader_type: str,
) -> None:
    model.sidecar = torch.empty(16)[3:7]  # 16 logical bytes, 64 allocated bytes.
    model.nested = [model.sidecar, {"another_view": model.sidecar[1:]}]
    model.register_buffer("buffer_alias", model.sidecar)
    model.resident_alias = nn.Parameter(model.sidecar, requires_grad=False)
    strategy = FixedPlan(loader_type)
    _set_cuda_snapshot(monkeypatch, bootstrap_module, available=256, total=1024)
    before = capture_model_state(model)
    state = build(bootstrap_module, model, strategy)
    assert strategy.budgets == [192]  # Subtract 64, not each alias and not logical size 16.
    assert capture_model_state(model) == before
    assert "resident_alias" in state.gpu_tensors_names
    assert all(item.name != "resident_alias" for layer in state.stats for item in layer.tensors)
    state.validate_internal()


@pytest.mark.parametrize("padded_index", [0, 1], ids=["resident-candidate", "offloaded-candidate"])
def test_candidate_padding_is_reserved_without_changing_logical_payloads_or_slots(
    bootstrap_module: Any,
    monkeypatch: pytest.MonkeyPatch,
    model: StorageModel,
    padded_index: int,
) -> None:
    parameter = nn.Parameter(torch.empty(32)[5:21].view(4, 4), requires_grad=False)
    model.layers[padded_index].weight = parameter
    strategy = FixedPlan()
    _set_cuda_snapshot(monkeypatch, bootstrap_module, available=256, total=1024)
    state = build(bootstrap_module, model, strategy)
    assert strategy.budgets == [192]  # Reserve the 64-byte excess even if later selected.
    assert sum(item.size_bytes for layer in state.stats for item in layer.tensors) == 256
    assert sum(state.block_sizes.values()) == 128
    assert parameter.untyped_storage().nbytes() == 128 and parameter.storage_offset() == 5
    state.validate_internal()

    _set_cuda_snapshot(monkeypatch, bootstrap_module, available=255, total=1024)
    with pytest.raises(bootstrap_module.VllmFlexTensorV2Error, match="peak=192 budget=191"):
        build(bootstrap_module, model, strategy)


@pytest.mark.parametrize("kind", ["permanent", "padding"])
def test_reservation_larger_than_budget_fails_before_strategy(
    bootstrap_module: Any, monkeypatch: pytest.MonkeyPatch, model: StorageModel, kind: str
) -> None:
    if kind == "permanent":
        model.sidecar = torch.empty(65, dtype=torch.uint8)
    else:
        model.layers[0].weight = nn.Parameter(torch.empty(33)[:16].view(4, 4))  # 68 bytes padding.
    strategy = FixedPlan()
    _set_cuda_snapshot(monkeypatch, bootstrap_module, available=64, total=1024)
    with pytest.raises(bootstrap_module.VllmFlexTensorV2Error, match="resident tensors exceed GPU budget") as error:
        build(bootstrap_module, model, strategy)
    assert "permanent_resident_bytes=" in str(error.value) and "candidate_padding_bytes=" in str(error.value)
    assert strategy.budgets == []


@pytest.mark.parametrize("on_gpu", [False, True])
@pytest.mark.parametrize("fraction", [None, 0.5])
def test_existing_gpu_attributes_are_reclaimed_once_but_still_obey_fraction_cap(
    bootstrap_module: Any,
    monkeypatch: pytest.MonkeyPatch,
    model: StorageModel,
    on_gpu: bool,
    fraction: float | None,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    if on_gpu:
        with FakeTensorMode():
            model.sidecar = torch.empty(8, device="cuda:0")
    else:
        model.sidecar = torch.empty(8)
    strategy = FixedPlan()
    _set_cuda_snapshot(monkeypatch, bootstrap_module, available=192, total=384)
    if on_gpu and fraction is None:
        state = build(bootstrap_module, model, strategy, fraction)
        assert state.gpu_budget_bytes == 224
        assert strategy.budgets == [192]
    else:
        with pytest.raises(bootstrap_module.VllmFlexTensorV2Error, match="peak=192 budget=160"):
            build(bootstrap_module, model, strategy, fraction)
        assert strategy.budgets == [160]


def test_unnamed_cross_device_storage_is_rejected_by_scan(
    bootstrap_module: Any, monkeypatch: pytest.MonkeyPatch, model: StorageModel
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with FakeTensorMode():
        model.sidecar = torch.empty(8, device="cuda:1")
    with pytest.raises(bootstrap_module.VllmFlexTensorV2Error, match=r"reachable.*device=cuda:1 target=cuda:0"):
        scan_model(bootstrap_module, model)


def test_final_raw_storage_guard_does_not_trust_a_false_positive_strategy_evaluation(
    bootstrap_module: Any, monkeypatch: pytest.MonkeyPatch, model: StorageModel
) -> None:
    _set_cuda_snapshot(monkeypatch, bootstrap_module, available=191, total=1024)
    monkeypatch.setattr(
        offload_state_builder,
        "evaluate_strategy_result",
        lambda *_args, **_kwargs: SimpleNamespace(is_valid=True),
    )
    with pytest.raises(
        bootstrap_module.VllmFlexTensorV2Error,
        match="resident_bytes=64 slot_bytes=128 ans_codec_bytes=0 budget_bytes=191",
    ):
        build(bootstrap_module, model, FixedPlan())
