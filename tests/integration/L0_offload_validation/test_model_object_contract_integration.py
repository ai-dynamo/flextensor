# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify in-place extension, release/re-offload, pickling, and manager collection."""

from __future__ import annotations

import copy
import gc
import io
import logging
import pickle  # noqa: S403 — round-tripping our own test objects
import uuid
import weakref
from typing import TYPE_CHECKING

import pytest
import torch
from torch import nn

from flextensor import OffloadConfig, get_offload_manager, offload_from_profile
from flextensor.collectors import LayerStatistics, TensorStatistics
from flextensor.offload_manager import OffloadManager, OffloadPhase
from flextensor.state_handler import TensorManagerState, TensorManagerStateHandler
from flextensor.strategy import NthLayerStrategy

if TYPE_CHECKING:
    from pathlib import Path

# CI runner gating per ``tests/integration/AGENTS.md``. The model is a 3-layer 64-wide MLP, so any
# CUDA runner suffices; ``min_24g`` is the smallest documented bracket.
pytestmark = pytest.mark.gpu_vram_min_24g

HIDDEN = 64
NUM_LAYERS = 3
SEED = 42


class _Block(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.fc = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.fc(x))


class _Net(nn.Module):
    """Module-level classes (not closures) so the model is picklable to begin with."""

    def __init__(self, hidden: int = HIDDEN, num_layers: int = NUM_LAYERS) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_Block(hidden) for _ in range(num_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class _ScaledBlock(_Block):
    def __init__(self, hidden: int) -> None:
        super().__init__(hidden)
        self.scale = torch.rand(hidden) + 0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x) * self.scale


class _NetWithResidents(_Net):
    def __init__(self) -> None:
        super().__init__(num_layers=8)
        self.embedding = nn.Embedding(16, HIDDEN)
        self.norm = nn.LayerNorm(HIDDEN)
        self.head = nn.Linear(HIDDEN, 16, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.norm(super().forward(self.embedding(x))))


@pytest.fixture
def device_gpu() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return torch.device("cuda:0")


def _make_config(transfer_mode: str = "strategy") -> OffloadConfig:
    return OffloadConfig(
        gpu_device=0,
        discovery_iters=1,
        profiling_iters=3,
        include_patterns=["layers.*"],
        # Default to property getters; view-specific cases override this mode.
        profile_mode="getter",
        transfer_mode=transfer_mode,
    )


def _run_lifecycle(om: OffloadManager, proxy: nn.Module, x: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        for _ in range(om.iters_before_inference):
            proxy(x)
        assert om.phase is OffloadPhase.INFERENCE
        return proxy(x)


def _original_classes(model: nn.Module) -> dict[int, type]:
    return {id(m): type(m) for m in model.modules()}


@pytest.mark.parametrize("transfer_mode", ["allocation_block_transfer", "raw_block_transfer"])
@pytest.mark.parametrize("interruption", [None, "profile", "setup"])
def test_view_profile_restores_plain_tensor_attributes(
    device_gpu: torch.device, transfer_mode: str, interruption: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.manual_seed(SEED)
    model = _Net()
    model.layers = nn.ModuleList([_ScaledBlock(HIDDEN) for _ in range(NUM_LAYERS)])
    scales = [layer.scale.clone() for layer in model.layers]
    x = torch.randn(2, HIDDEN, device=device_gpu)
    with torch.no_grad():
        expected = model(x.cpu()).to(device_gpu)
    config = _make_config(transfer_mode)
    config.profile_mode = "view"
    om = get_offload_manager(f"view_attrs_{uuid.uuid4().hex[:8]}")

    def assert_scales() -> None:
        for layer, original in zip(model.layers, scales, strict=True):
            torch.testing.assert_close(layer.scale.cpu(), original, rtol=0, atol=0)

    if interruption is not None:
        proxy = om.offload(model, config)
        try:
            if interruption == "setup":
                tm = om._tensor_manager
                build = tm.prepare_profile_direct_mode

                def fail_after_patching() -> None:
                    build()
                    raise RuntimeError("injected view setup failure")

                with monkeypatch.context() as patch:
                    patch.setattr(tm, "prepare_profile_direct_mode", fail_after_patching)
                    with pytest.raises(RuntimeError, match="injected view setup failure"):
                        _run_lifecycle(om, proxy, x)
                assert_scales()
            else:
                with torch.no_grad():
                    while om.phase is not OffloadPhase.PROFILING:
                        proxy(x)
                    proxy(x)
                assert om.phase is OffloadPhase.PROFILING
        finally:
            om.release()
        assert_scales()

    for _ in range(2):
        proxy = om.offload(model, config)
        try:
            torch.testing.assert_close(_run_lifecycle(om, proxy, x), expected, rtol=1e-3, atol=1e-3)
            assert_scales()
        finally:
            om.release()
        assert_scales()


@pytest.mark.parametrize("profile_mode", ["getter", "view"])
@pytest.mark.parametrize("timed", [False, True])
def test_restore_strategy_resident_weights(
    device_gpu: torch.device, tmp_path: Path, profile_mode: str, timed: bool, caplog: pytest.LogCaptureFixture
):
    """In-pattern residents use loader preloads and return to CPU on release."""
    torch.manual_seed(SEED)
    model = _Net()
    reference = _Net().to(device_gpu)
    reference.load_state_dict(model.state_dict())
    x = torch.randn(2, HIDDEN, device=device_gpu)
    with torch.no_grad():
        expected = reference(x)
    parameters = dict(model.named_parameters())
    stats = (
        [
            LayerStatistics(
                label=name.rsplit(".", 1)[0],
                duration=1.0,
                tensors=[
                    TensorStatistics(
                        tensor_id=id(tensor),
                        name=name,
                        size_bytes=tensor.numel() * tensor.element_size(),
                        load_time_ms=0.1,
                    )
                ],
            )
            for name, tensor in parameters.items()
        ]
        if timed
        else []
    )
    state = TensorManagerState(
        loader_type="strategy",
        tensor_id_to_name_map={id(tensor): name for name, tensor in parameters.items()},
        allocation_ordered={},
        label_to_size_map={},
        block_sizes={},
        load_strategy={},
        release_strategy={},
        label_to_block_id={},
        stats=stats,
        transfer_to_compute_map={},
        view_tensors_ids=[],
        view_tensors_names=[],
        gpu_tensors_names=list(parameters),
        shm_block_name_map=None,
    )
    TensorManagerStateHandler.save_to_file(tmp_path / "profile.json", state)
    # A new instance exercises ID rebinding as well as initial placement.
    restored = _Net()
    restored.load_state_dict(model.state_dict())
    original_classes = _original_classes(restored)
    config = _make_config()
    config.profile_mode = profile_mode
    manager_name = f"resident_restore_{uuid.uuid4().hex[:8]}"
    om = get_offload_manager(manager_name)
    try:
        with caplog.at_level(logging.WARNING):
            offload_from_profile(restored, str(tmp_path), config, name=manager_name)
        assert om.phase.name == "INFERENCE"
        with torch.no_grad():
            for _ in range(3):
                torch.testing.assert_close(restored(x), expected, rtol=1e-4, atol=1e-4)
        assert all(layer.fc.weight.device == device_gpu for layer in restored.layers)
        assert all(parameter.device.type == "cpu" for parameter in restored.parameters())
        parameter_ids = {id(parameter) for parameter in restored.parameters()}
        assert set(om._tensor_manager.tensors_map) == parameter_ids
        loader = om._tensor_manager.tensor_layer_loader
        assert set(loader.cpu_to_gpu_map) == parameter_ids
        if timed:
            assert "Untimed-trap rescue activated" not in caplog.text
    finally:
        om.release()
    assert all(type(module) is original_classes[id(module)] for module in restored.modules())
    assert all(parameter.device.type == "cpu" for parameter in restored.parameters())
    assert not loader.cpu_to_gpu_map


@pytest.mark.parametrize("profile_mode", ["getter", "view"])
@pytest.mark.parametrize("pin_mode", ["torch", "host_register"])
def test_restore_mixed_strategy_keeps_only_out_of_pattern_residents_out_of_host_pins(
    device_gpu: torch.device, tmp_path: Path, caplog: pytest.LogCaptureFixture, profile_mode: str, pin_mode: str
) -> None:
    torch.manual_seed(SEED)
    model = _NetWithResidents()
    weights = copy.deepcopy(model.state_dict())
    x = torch.randint(0, 16, (2, 4), device=device_gpu)
    reference = copy.deepcopy(model).to(device_gpu)
    with torch.no_grad():
        baseline = reference(x)
    config = _make_config()
    config.profile_mode = profile_mode
    config.pinned_memory_mode = pin_mode
    config.load_strategy = NthLayerStrategy(nth_layer=2, threshold_mb=0.0)
    fresh = get_offload_manager(f"mixed_fresh_{uuid.uuid4().hex[:8]}")
    proxy = fresh.offload(model, config)
    try:
        torch.testing.assert_close(_run_lifecycle(fresh, proxy, x), baseline, rtol=1e-4, atol=1e-4)
        state = copy.deepcopy(fresh._tensor_manager.tensor_manager_state)
        assert any(state.load_strategy.values()), "exercise streaming as well as residency"
        permanent_names = {"embedding.weight", "norm.weight", "norm.bias", "head.weight"}
        assert permanent_names <= set(state.gpu_tensors_names)
        preloaded_names = set(state.gpu_tensors_names) - permanent_names
        assert preloaded_names, "exercise in-pattern residents as well as streaming"
        TensorManagerStateHandler.save_to_file(tmp_path / "profile.json", state)
    finally:
        fresh.release()

    restored = _NetWithResidents()
    restored.load_state_dict(weights)
    parameters = dict(restored.named_parameters())
    fresh_devices = {name: parameter.device for name, parameter in model.named_parameters()}
    assert all(device.type == "cpu" for name, device in fresh_devices.items() if name.startswith("layers."))
    residents = {name: parameters[name] for name in permanent_names}
    original_ptrs = [parameter.data_ptr() for parameter in residents.values()]
    om = get_offload_manager(f"mixed_restore_{uuid.uuid4().hex[:8]}")
    try:
        with caplog.at_level(logging.WARNING):
            offload_from_profile(restored, str(tmp_path), config, name=om.name)
        assert om.phase is OffloadPhase.INFERENCE
        tm = om._tensor_manager
        for parameter in residents.values():
            assert parameter.device == device_gpu
            assert id(parameter) not in tm.tensors_map
            assert id(parameter) not in tm.traced_tensors
            assert id(parameter) not in tm.tensor_layer_loader.cpu_to_gpu_map
        loader = tm.tensor_layer_loader
        for name in preloaded_names:
            parameter = parameters[name]
            assert parameter.device.type == "cpu"
            assert id(parameter) in tm.tensors_map
            assert id(parameter) in loader.cpu_to_gpu_map
        if pin_mode == "host_register":
            assert tm.host_pin_registry is not None
            assert not any(tm.host_pin_registry.is_registered(ptr) for ptr in original_ptrs)
        assert "Untimed-trap rescue activated" not in caplog.text
        with torch.no_grad():
            for _ in range(3):
                torch.testing.assert_close(restored(x), baseline, rtol=1e-4, atol=1e-4)
    finally:
        om.release()
    assert {name: parameter.device for name, parameter in restored.named_parameters()} == fresh_devices
    assert not loader.cpu_to_gpu_map
    with torch.no_grad():
        torch.testing.assert_close(restored.to(device_gpu)(x), baseline, rtol=1e-4, atol=1e-4)


class TestModelObjectRestoredOnRelease:
    """``release()`` must hand the caller back the object they passed in."""

    def test_release_restores_classes_and_model_stays_usable(self, device_gpu: torch.device) -> None:
        torch.manual_seed(SEED)
        model = _Net()
        x = torch.randn(2, HIDDEN, device=device_gpu)

        before = _original_classes(model)
        with torch.no_grad():
            baseline = model.to(device_gpu)(x).clone()
        model = model.cpu()

        # ``strategy`` keeps the getters through INFERENCE, so extension is observable here.
        om = get_offload_manager(f"contract_{uuid.uuid4().hex[:8]}")
        proxy = om.offload(model, _make_config())
        try:
            _run_lifecycle(om, proxy, x)
            # Precondition: the assertions below must not be able to pass vacuously.
            assert any(type(m) is not before[id(m)] for m in model.modules()), (
                "getter-mode offload must have swapped at least one __class__"
            )
        finally:
            om.release()

        for module in model.modules():
            assert type(module) is before[id(module)], f"{module} was not restored"

        # A restored model runs standalone...
        with torch.no_grad():
            after = model.to(device_gpu)(x)
        torch.testing.assert_close(after, baseline, rtol=1e-4, atol=1e-4)

        # ...and pickles, which the in-place swap breaks — so a skipped module fails here.
        reloaded = pickle.loads(pickle.dumps(model.cpu()))  # noqa: S301 — our own object
        assert type(reloaded) is _Net

    def test_restore_lets_the_tensor_manager_be_collected(self, device_gpu: torch.device) -> None:
        """Release must drop strong manager references, including getter closures."""
        torch.manual_seed(SEED)
        model = _Net()
        x = torch.randn(2, HIDDEN, device=device_gpu)

        om = get_offload_manager(f"contract_gc_{uuid.uuid4().hex[:8]}")
        proxy = om.offload(model, _make_config())
        try:
            _run_lifecycle(om, proxy, x)
            manager_ref = weakref.ref(om._tensor_manager)
        finally:
            om.release()

        del proxy, om
        gc.collect()

        assert manager_ref() is None, "TensorManager remains strongly referenced after release()"


class TestReleaseThenOffloadAgain:
    """A second ``offload()`` must rebind the getters to the new manager."""

    def test_second_offload_produces_matching_output(self, device_gpu: torch.device) -> None:
        torch.manual_seed(SEED)
        model = _Net()
        x = torch.randn(2, HIDDEN, device=device_gpu)

        with torch.no_grad():
            baseline = model(x.cpu()).to(device_gpu)

        first = get_offload_manager(f"contract_a_{uuid.uuid4().hex[:8]}")
        proxy = first.offload(model, _make_config())
        try:
            out_first = _run_lifecycle(first, proxy, x).clone()
            torch.testing.assert_close(out_first, baseline, rtol=1e-4, atol=1e-4)
        finally:
            first.release()

        # Getters left bound to the released manager would raise or serve stale weights.
        second = get_offload_manager(f"contract_b_{uuid.uuid4().hex[:8]}")
        proxy = second.offload(model, _make_config())
        try:
            out_second = _run_lifecycle(second, proxy, x)
            torch.testing.assert_close(out_second, baseline, rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(out_second, out_first, rtol=1e-4, atol=1e-4)
        finally:
            second.release()

        assert type(model) is _Net


class TestGetterStrippedBeforeBlockViewInference:
    """Block loaders have no get(); inference must strip profiling getters."""

    @pytest.mark.parametrize("transfer_mode", ["allocation_block_transfer", "raw_block_transfer"])
    def test_block_transfer_inference_runs_and_leaves_no_getters(
        self, device_gpu: torch.device, transfer_mode: str
    ) -> None:
        torch.manual_seed(SEED)
        model = _Net()
        x = torch.randn(2, HIDDEN, device=device_gpu)

        before = _original_classes(model)
        with torch.no_grad():
            baseline = model.to(device_gpu)(x).clone()
        model = model.cpu()

        om = get_offload_manager(f"contract_block_{uuid.uuid4().hex[:8]}")
        proxy = om.offload(model, _make_config(transfer_mode=transfer_mode))
        try:
            out = _run_lifecycle(om, proxy, x)

            # The forward above is the actual regression check: it used to raise.
            torch.testing.assert_close(out, baseline, rtol=1e-3, atol=1e-3)
            for module in model.modules():
                assert type(module) is before[id(module)], (
                    f"{module} still carries profile-phase getters during block-transfer inference"
                )
        finally:
            om.release()


@pytest.mark.parametrize("transfer_mode", ["allocation_block_transfer", "raw_block_transfer"])
@pytest.mark.parametrize("failure_phase", ["profile", "inference"])
def test_failed_loader_build_restores_modules_and_allows_reoffload(
    device_gpu: torch.device, transfer_mode: str, failure_phase: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.manual_seed(SEED)
    model = _Net()
    original_classes = _original_classes(model)
    x = torch.randn(2, HIDDEN, device=device_gpu)
    with torch.no_grad():
        expected = model(x.cpu()).to(device_gpu)
    om = get_offload_manager(f"failed_build_{uuid.uuid4().hex[:8]}")
    config = _make_config(transfer_mode)
    proxy = om.offload(model, config)
    tm = om._tensor_manager
    method = "prepare_profile_direct_mode" if failure_phase == "profile" else "prepare_infer_mode"
    build = getattr(tm, method)

    def fail_after_build() -> None:
        build()
        raise RuntimeError("injected loader build failure")

    try:
        with monkeypatch.context() as patch:
            patch.setattr(tm, method, fail_after_build)
            with pytest.raises(RuntimeError, match="injected loader build failure"):
                _run_lifecycle(om, proxy, x)
        for module in model.modules():
            assert type(module) is original_classes[id(module)]
            for name, tensor in module._parameters.items():
                assert getattr(module, name) is tensor
        if failure_phase == "profile":
            torch.testing.assert_close(_run_lifecycle(om, proxy, x), expected, rtol=1e-3, atol=1e-3)
    finally:
        om.release()
    assert all(type(module) is original_classes[id(module)] for module in model.modules())

    for _ in range(2):
        proxy = om.offload(model, config)
        try:
            torch.testing.assert_close(_run_lifecycle(om, proxy, x), expected, rtol=1e-3, atol=1e-3)
        finally:
            om.release()
        assert all(type(module) is original_classes[id(module)] for module in model.modules())


@pytest.mark.parametrize("profile_mode", ["getter", "view"])
@pytest.mark.parametrize("transformation", ["weight_norm", "identity"])
def test_release_after_weight_norm_drops_inherited_getters(
    device_gpu: torch.device, profile_mode: str, transformation: str
) -> None:
    torch.manual_seed(SEED)
    model = _Net()
    model.layers[0].fc = nn.Linear(HIDDEN, HIDDEN)
    x = torch.randn(2, HIDDEN, device=device_gpu)
    reference = copy.deepcopy(model).to(device_gpu)
    with torch.no_grad():
        baseline = reference(x)

    config = _make_config()
    config.profile_mode = profile_mode
    om = get_offload_manager(f"parametrized_release_{uuid.uuid4().hex[:8]}")
    proxy = om.offload(model, config)
    try:
        torch.testing.assert_close(_run_lifecycle(om, proxy, x), baseline, rtol=1e-4, atol=1e-4)
        fc = model.layers[0].fc
        assert not isinstance(fc.weight, nn.Parameter), "exercise a real preloaded tensor"
        if transformation == "weight_norm":
            nn.utils.parametrizations.weight_norm(fc)
        else:
            nn.utils.parametrize.register_parametrization(fc, "weight", nn.Identity())
        parametrized_class = type(fc)
        with torch.no_grad():
            torch.testing.assert_close(proxy(x), baseline, rtol=1e-4, atol=1e-4)
        manager_ref = weakref.ref(om._tensor_manager)
    finally:
        om.release()

    del proxy, om
    gc.collect()
    assert manager_ref() is None
    assert type(fc) is parametrized_class
    raw_bias = fc._parameters["bias"]
    assert raw_bias.device.type == "cpu"
    assert fc.bias is raw_bias
    assert fc.bias.device.type == "cpu", "released getters must not promote weights"
    mro_after_release = type(fc).__mro__

    assert all(cls.__module__ != "flextensor.model_extension" for cls in mro_after_release)
    # The remaining parametrization must survive another lifecycle.
    second = get_offload_manager(f"parametrized_reoffload_{uuid.uuid4().hex[:8]}")
    proxy = second.offload(model, config)
    try:
        torch.testing.assert_close(_run_lifecycle(second, proxy, x), baseline, rtol=1e-4, atol=1e-4)
        second_ref = weakref.ref(second._tensor_manager)
    finally:
        second.release()
    del proxy, second
    gc.collect()
    assert second_ref() is None
    assert type(fc).__mro__ == mro_after_release
    nn.utils.parametrize.remove_parametrizations(fc, "weight")
    assert type(fc) is nn.Linear
    if transformation == "identity":
        # weight_norm carries PyTorch's own non-picklable compatibility hook.
        stream = io.BytesIO()
        torch.save(fc, stream)
        stream.seek(0)
        reloaded = torch.load(stream, weights_only=False)  # Our own serialized module.
        fc.to(device_gpu)
        reloaded.to(device_gpu)
        with torch.no_grad():
            torch.testing.assert_close(reloaded(x), fc(x))


@pytest.mark.parametrize("transformation", ["prune", "weight_norm"])
def test_weight_transformation_before_offload_preserves_output(device_gpu: torch.device, transformation: str) -> None:
    from torch.nn.utils import prune

    torch.manual_seed(SEED)
    model = _Net()
    fc = model.layers[0].fc
    if transformation == "prune":
        prune.l1_unstructured(fc, "weight", 0.5)
        prune.remove(fc, "weight")
    else:
        nn.utils.parametrizations.weight_norm(fc)
    x = torch.randn(2, HIDDEN, device=device_gpu)
    reference = copy.deepcopy(model).to(device_gpu)
    with torch.no_grad():
        baseline = reference(x)

    om = get_offload_manager(f"transformed_{uuid.uuid4().hex[:8]}")
    proxy = om.offload(model, _make_config())
    try:
        torch.testing.assert_close(_run_lifecycle(om, proxy, x), baseline, rtol=1e-4, atol=1e-4)
        manager_ref = weakref.ref(om._tensor_manager)
    finally:
        om.release()
    del proxy, om
    gc.collect()
    assert manager_ref() is None
    if transformation == "weight_norm":
        nn.utils.parametrize.remove_parametrizations(fc, "weight")
        assert type(fc) is nn.Linear
    with torch.no_grad():
        torch.testing.assert_close(model.to(device_gpu)(x), baseline, rtol=1e-4, atol=1e-4)
