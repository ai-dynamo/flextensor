# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""End-to-end raw-plan parity, profiles, compiled replan and model restoration."""

from __future__ import annotations

import copy
import itertools
import uuid
from typing import TYPE_CHECKING, Any

import pytest
import torch
from torch import nn
from torch.multiprocessing.reductions import StorageWeakRef

from flextensor import OffloadConfig, get_offload_manager, offload_from_profile
from flextensor.compression import runtime
from flextensor.offload_manager import OffloadPhase
from flextensor.strategy import NthLayerStrategy

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from flextensor.offload_manager import OffloadManager

pytestmark = pytest.mark.gpu_sm_min_80


class Dense(nn.Module):
    def __init__(self, index: int) -> None:
        super().__init__()
        weight = torch.eye(1024) * (0.5 + index / 16)
        weight += torch.eye(1024).roll(1, dims=1) / 8
        self.weight = nn.Parameter(weight, requires_grad=False)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return torch.relu(torch.nn.functional.linear(value, self.weight) + 0.01)


class Scale(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.linspace(0.5, 1.0, 1024), requires_grad=False)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value * self.weight


class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(Dense(0), Dense(1), Dense(2), Scale())

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.layers(value)


def _config(kind: str, **kwargs: Any) -> OffloadConfig:
    return OffloadConfig(
        include_patterns=["layers.*"],
        skip_discovery=True,
        profiling_iters=3,
        load_strategy=NthLayerStrategy(1, threshold_mb=0.0, n_blocks=2),
        num_blocks=2,
        min_blocks=2,
        transfer_mode=kind,
        cpu_ans_enabled=True,
        ans_buffer_bytes=2 << 20,
        **kwargs,
    )


def _drive(proxy: nn.Module, value: torch.Tensor, manager: OffloadManager) -> None:
    with torch.no_grad():
        for _ in range(20):
            proxy(value)
            if manager._current_phase == OffloadPhase.INFERENCE:
                return
    pytest.fail("Model never entered inference")


def _force_winners(monkeypatch: pytest.MonkeyPatch) -> None:
    # Test lifecycle deterministically; test_measured_raw_plan_parity uses real times.
    times = itertools.cycle([2.0, 1.0])
    monkeypatch.setattr(runtime, "measure", lambda *_args, **_kwargs: next(times))


def _reference(model: nn.Module, value: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    weights = {name: tensor.detach().clone() for name, tensor in model.named_parameters()}
    reference = copy.deepcopy(model).cuda()
    with torch.no_grad():
        output = reference(value).detach().clone()
    return weights, output


def _assert_restored(model: nn.Module, weights: dict[str, torch.Tensor]) -> None:
    for name, tensor in model.named_parameters():
        torch.testing.assert_close(tensor.cpu(), weights[name], rtol=0, atol=0)


def _assert_private_state(manager: OffloadManager) -> None:
    tm = manager.get_tensor_manager()
    state = tm.tensor_manager_state
    assert state.ans_block_descriptors == {} and state.to_dict()["version"] == 3
    # Explicit state export is supported only by allocation-block loaders.
    if tm.loader_type == "allocation_block_transfer":
        exported = tm.export_state()
        assert exported.ans_block_descriptors == {} and exported.to_dict()["version"] == 3


def _capture_pieces(model: Model, manager: OffloadManager, value: torch.Tensor, expected: torch.Tensor) -> None:
    """End a capture after every unit, including non-final transfer-stream joins."""
    graphs = []
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    output = value
    try:
        for unit in model.layers:
            graph = torch.cuda.CUDAGraph()
            graphs.append(graph)
            with torch.no_grad(), torch.cuda.graph(graph, stream=stream):
                output = unit(output)
                manager.join_after_forward()
            graph.replay()
            torch.cuda.synchronize()
        for _ in range(4):
            for graph in graphs:
                graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-6)
    finally:
        torch.cuda.synchronize()
        for graph in reversed(graphs):
            graph.reset()


def _capture(proxy: nn.Module, value: torch.Tensor, expected: torch.Tensor) -> None:
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    try:
        with torch.no_grad(), torch.cuda.stream(stream):
            for _ in range(3):
                proxy(value)
        torch.cuda.current_stream().wait_stream(stream)
        with torch.no_grad(), torch.cuda.graph(graph, stream=stream):
            output = proxy(value)
        for _ in range(4):
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-6)
    finally:
        torch.cuda.synchronize()
        graph.reset()


@pytest.mark.parametrize("kind", ["raw_block_transfer", "allocation_block_transfer"])
def test_offload_and_release_with_cuda_default_device(kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    _force_winners(monkeypatch)
    model = Model()
    value = torch.ones(2, 1024, device="cuda")
    weights, expected = _reference(model, value)
    manager = get_offload_manager(f"ans_cuda_default_{uuid.uuid4().hex}")
    previous = torch.get_default_device()
    try:
        torch.set_default_device("cuda")
        proxy = manager.offload(model, config=_config(kind))
        _drive(proxy, value, manager)
        tm = manager._tensor_manager
        controller = tm.tensor_layer_loader.allocation_controller
        assert controller.ans_transfer.blocks
        offloaded = [tm.tensors_map[tid] for tid in controller.tensor_id_to_view_map]
        with torch.no_grad():
            torch.testing.assert_close(proxy(value), expected, rtol=1e-5, atol=1e-6)
        manager.release()
        # Resident parameters intentionally stay on GPU; only loader-backed
        # parameters are handed back as CPU tensors by release().
        assert offloaded and all(tensor.device.type == "cpu" for tensor in offloaded)
        _assert_restored(model, weights)
    finally:
        try:
            manager.release()
        finally:
            torch.set_default_device(previous)


@pytest.mark.parametrize("kind", ["raw_block_transfer", "allocation_block_transfer"])
def test_eager_profile_reload_and_restore(kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _force_winners(monkeypatch)
    model = Model()
    value = torch.linspace(-1, 1, 2 * 1024, device="cuda").reshape(2, 1024)
    weights, expected = _reference(model, value)
    manager = get_offload_manager(f"ans_model_{uuid.uuid4().hex}")
    config = _config(kind)
    try:
        proxy = manager.offload(model, config=config)
        _drive(proxy, value, manager)
        controller = manager._tensor_manager.tensor_layer_loader.allocation_controller
        assert controller.ans_transfer.blocks
        _assert_private_state(manager)
        assert not manager._tensor_manager._replan_source_data
        with torch.no_grad():
            for _ in range(4):
                torch.testing.assert_close(proxy(value), expected, rtol=1e-5, atol=1e-6)
        _capture(proxy, value, expected)
        manager.save_profile(str(tmp_path))
    finally:
        manager.release()
    _assert_restored(model, weights)

    # Raw consumers can load the same disk plan; ANS consumers recalibrate from
    # fresh checkpoint weights. Neither depends on a previous live payload.
    for enabled in (False, True):
        fresh = Model()
        name = f"ans_reload_{uuid.uuid4().hex}"
        restored_manager = get_offload_manager(name)
        restored_config = config.model_copy(update={"cpu_ans_enabled": enabled})
        try:
            restored = offload_from_profile(fresh, str(tmp_path), config=restored_config, name=name)
            transfer = restored_manager.get_tensor_manager().tensor_layer_loader.allocation_controller.ans_transfer
            if enabled:
                assert transfer is not None and transfer.prepared and transfer.blocks
            else:
                assert transfer is None
            _assert_private_state(restored_manager)
            with torch.no_grad():
                torch.testing.assert_close(restored(value), expected, rtol=1e-5, atol=1e-6)
        finally:
            restored_manager.release()
        _assert_restored(fresh, weights)


@pytest.mark.parametrize("kind", ["raw_block_transfer", "allocation_block_transfer"])
@pytest.mark.parametrize("fail_release", [False, True], ids=["normal", "retry-release"])
def test_same_model_reoffload_uses_ans_in_both_cycles(
    kind: str, fail_release: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    _force_winners(monkeypatch)
    model = Model()
    for index in range(3):
        layer = nn.Linear(1024, 1024).requires_grad_(False)
        # Two parameters per compressed block, including a non-contiguous weight.
        layer.weight = nn.Parameter(model.layers[index].weight.detach().t(), requires_grad=False)
        layer.bias.fill_(0.01 * (index + 1))
        model.layers[index] = layer
    parameters = dict(model.named_parameters())
    pairs = [tuple(parameters[f"layers.{index}.{name}"] for name in ("weight", "bias")) for index in (1, 2)]
    value = torch.linspace(-1, 1, 2 * 1024, device="cuda").reshape(2, 1024)
    weights, expected = _reference(model, value)
    manager = get_offload_manager(f"ans_same_model_{uuid.uuid4().hex}")
    # Keep every managed weight eligible in both cycles, including the first trap.
    config = _config(kind).model_copy(update={"keep_resident_weights": False, "load_strategy": None})
    try:
        for cycle in range(2):
            proxy = manager.offload(model, config=config)
            _drive(proxy, value, manager)
            controller = manager.get_tensor_manager().tensor_layer_loader.allocation_controller
            ans = controller.ans_transfer
            assert ans is not None and ans.prepared and ans.blocks and ans.decoder is not None
            _assert_private_state(manager)
            compressed_groups = {frozenset(controller.label_to_cpu_tensor_id_map[label]) for label in ans.blocks}
            assert all(frozenset(map(id, pair)) in compressed_groups for pair in pairs)
            offloaded_ids = set(controller.tensor_id_to_view_map)
            with torch.no_grad():
                for _ in range(3):
                    torch.testing.assert_close(proxy(value), expected, rtol=1e-5, atol=1e-6)
            if cycle == 0 and fail_release:
                calls = 0

                def fail_second_restore(
                    label: str,
                    admit_host: Callable[[int], None],
                    *,
                    restore: Callable[[str, Callable[[int], None]], torch.Tensor] = ans.decoder.restore,
                ) -> torch.Tensor:
                    nonlocal calls
                    calls += 1
                    if calls == 2:
                        raise RuntimeError("injected second-block restore failure")
                    return restore(label, admit_host)

                with monkeypatch.context() as injected:
                    injected.setattr(ans.decoder, "restore", fail_second_restore)
                    with pytest.raises(RuntimeError, match="injected second-block restore failure"):
                        manager.release()
                assert calls == 2 and manager._cleanup_blocked
                assert ans.blocks and ans.decoder is not None and controller.host_pinner.registry
            manager.release()
            assert manager._current_phase == OffloadPhase.NOT_INITIALIZED and not manager._cleanup_blocked
            assert manager._tensor_manager is None
            assert not ans.blocks and not ans.layouts and not ans._private_payloads and not ans.segments
            assert ans.decoder is None and ans.gpu_bytes == 0 and not controller.host_pinner.registry
            assert dict(model.named_parameters()).keys() == parameters.keys()
            for name, tensor in model.named_parameters():
                assert tensor is parameters[name]
                assert id(tensor) not in offloaded_ids or tensor.device.type == "cpu"
                torch.testing.assert_close(tensor.cpu(), weights[name], rtol=0, atol=0, check_stride=True)
            for weight, bias in pairs:
                # Re-offload the decoded shared storage as-is, without a checkpoint reload or clone.
                assert StorageWeakRef(weight.untyped_storage()) == StorageWeakRef(bias.untyped_storage())
                assert weight.storage_offset() != bias.storage_offset()
    finally:
        manager.release()


@pytest.mark.parametrize("kind", ["raw_block_transfer", "allocation_block_transfer"])
def test_compiled_replan_uses_canonical_bytes_and_replays(kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    _force_winners(monkeypatch)
    model = Model()
    value = torch.linspace(-1, 1, 2 * 1024, device="cuda").reshape(2, 1024)
    weights, expected = _reference(model, value)
    manager = get_offload_manager(f"ans_replan_{uuid.uuid4().hex}")
    try:
        proxy = manager.offload(model, config=_config(kind, external_compile=True))
        _drive(proxy, value, manager)
        tm = manager._tensor_manager
        old_loader = tm.tensor_layer_loader
        assert old_loader.allocation_controller.ans_transfer.blocks
        _assert_private_state(manager)
        assert tm.replan_source_weights_available and not tm._replan_source_data
        for _, unit in manager.offload_units():
            unit.compile(backend="inductor", fullgraph=True)
        iterations = manager.request_strategy_replan()
        assert iterations > 0
        with torch.no_grad():
            for _ in range(iterations):
                proxy(value)
            for _ in range(4):
                torch.testing.assert_close(proxy(value), expected, rtol=1e-5, atol=1e-6)
        assert tm.tensor_layer_loader is not old_loader
        assert not old_loader.allocation_controller.ans_transfer.blocks
        assert not tm.replan_source_weights_available and not tm._replan_source_data
        assert manager.strategy_replan_status.applied is True
        assert tm.tensor_layer_loader.allocation_controller.ans_transfer.blocks
        _assert_private_state(manager)
        _capture(proxy, value, expected)
        _capture_pieces(model, manager, value, expected)
    finally:
        manager.release()
        torch._dynamo.reset()
    _assert_restored(model, weights)


@pytest.mark.parametrize("profile_mode", ["getter", "view"])
def test_compile_fn_profile(profile_mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    _force_winners(monkeypatch)
    model = Model()
    value = torch.ones(2, 1024, device="cuda")
    weights, expected = _reference(model, value)
    manager = get_offload_manager(f"ans_compile_fn_{uuid.uuid4().hex}")
    try:
        proxy = manager.offload(
            model,
            config=_config("allocation_block_transfer", profile_mode=profile_mode),
            compile_fn=lambda unit: torch.compile(unit, backend="inductor", fullgraph=True),
        )
        _drive(proxy, value, manager)
        if profile_mode == "getter":
            assert manager.strategy_replan_status.can_request
            iterations = manager.request_strategy_replan()
            assert iterations > 0
            with torch.no_grad():
                for _ in range(iterations):
                    proxy(value)
        with torch.no_grad():
            torch.testing.assert_close(proxy(value), expected, rtol=1e-5, atol=1e-6)
        assert manager._tensor_manager.tensor_layer_loader.allocation_controller.ans_transfer.blocks
    finally:
        manager.release()
        torch._dynamo.reset()
    _assert_restored(model, weights)


def test_measured_raw_plan_parity() -> None:
    """No timing patch: selection may stay raw, but placement and values cannot change."""
    value = torch.ones(2, 1024, device="cuda")
    plans = []
    outputs = []
    for enabled in (False, True):
        model = Model()
        manager = get_offload_manager(f"ans_measured_{uuid.uuid4().hex}")
        try:
            config = _config("allocation_block_transfer").model_copy(update={"cpu_ans_enabled": enabled})
            proxy = manager.offload(model, config=config)
            _drive(proxy, value, manager)
            state = manager._tensor_manager.tensor_manager_state
            plans.append((
                {label: [stat.name for stat in stats] for label, stats in state.load_strategy.items()},
                state.allocation_ordered,
                state.label_to_block_id,
                state.transfer_to_compute_map,
                state.view_tensors_names,
                state.gpu_tensors_names,
            ))
            with torch.no_grad():
                outputs.append(proxy(value).detach().clone())
        finally:
            manager.release()
    assert plans[0] == plans[1]
    torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)


def test_discard_skips_decode_and_releases_owners(monkeypatch: pytest.MonkeyPatch) -> None:
    _force_winners(monkeypatch)
    manager = get_offload_manager(f"ans_discard_{uuid.uuid4().hex}")
    proxy = manager.offload(Model(), config=_config("allocation_block_transfer"))
    _drive(proxy, torch.ones(2, 1024, device="cuda"), manager)
    ans = manager._tensor_manager.tensor_layer_loader.allocation_controller.ans_transfer
    assert ans.blocks
    monkeypatch.setattr(ans.decoder, "restore", lambda *_args: pytest.fail("Discard must not decode"))
    manager.release(preserve_model=False)
    assert not ans.blocks and not ans.layouts and ans.gpu_bytes == 0


def test_release_failed_decode_is_retryable(monkeypatch: pytest.MonkeyPatch) -> None:
    _force_winners(monkeypatch)
    model = Model()
    value = torch.ones(2, 1024, device="cuda")
    weights, _ = _reference(model, value)
    manager = get_offload_manager(f"ans_retry_release_{uuid.uuid4().hex}")
    proxy = manager.offload(model, config=_config("allocation_block_transfer"))
    _drive(proxy, value, manager)
    ans = manager._tensor_manager.tensor_layer_loader.allocation_controller.ans_transfer
    assert ans.blocks

    def fail_restore(*_args: object) -> None:
        raise RuntimeError("injected decode failure")

    with monkeypatch.context() as injected:
        injected.setattr(ans.decoder, "restore", fail_restore)
        with pytest.raises(RuntimeError, match="injected decode failure"):
            manager.release()
    assert ans.blocks and ans.decoder is not None and manager._cleanup_blocked
    manager.release()
    _assert_restored(model, weights)
    assert not ans.blocks and ans.decoder is None and not manager._cleanup_blocked
