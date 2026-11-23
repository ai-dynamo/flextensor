# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for FlexTensor's vLLM SHM model loader."""

from __future__ import annotations

import importlib
import logging
import sys
import types
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from ._v2_test_utils import _empty_state


@pytest.fixture()
def v2_loader_module(monkeypatch):
    """Import ``flextensor.contrib.vllm.v2.loader`` with minimal vLLM stubs."""

    def _stub(name: str, **attrs) -> None:
        mod = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(mod, key, value)
        monkeypatch.setitem(sys.modules, name, mod)

    class _DefaultModelLoader:
        pass

    def _register_model_loader(_name: str):
        def _decorator(cls):
            return cls

        return _decorator

    @contextmanager
    def _set_default_torch_dtype(dtype):
        old_dtype = torch.get_default_dtype()
        torch.set_default_dtype(dtype)
        try:
            yield
        finally:
            torch.set_default_dtype(old_dtype)

    _stub("vllm")
    _stub("vllm.config", ModelConfig=object, VllmConfig=object)
    _stub("vllm.logger", init_logger=logging.getLogger)
    _stub("vllm.model_executor")
    _stub("vllm.model_executor.layers")
    _stub("vllm.model_executor.layers.attention_layer_base", AttentionLayerBase=type("AttentionLayerBase", (), {}))
    _stub(
        "vllm.model_executor.model_loader",
        get_model_loader=lambda _config: pytest.fail("test must patch get_model_loader"),
        register_model_loader=_register_model_loader,
    )
    _stub("vllm.model_executor.model_loader.default_loader", DefaultModelLoader=_DefaultModelLoader)
    _stub("vllm.model_executor.model_loader.utils", initialize_model=lambda **_kwargs: None)
    _stub("vllm.utils")
    _stub("vllm.utils.torch_utils", set_default_torch_dtype=_set_default_torch_dtype)

    module_name = "flextensor.contrib.vllm.v2.loader"
    monkeypatch.delitem(sys.modules, module_name, raising=False)
    try:
        yield importlib.import_module(module_name)
    finally:
        sys.modules.pop(module_name, None)


def _shm_context(v2_loader_module, session):
    from flextensor.config import OffloadConfig
    from flextensor.contrib.vllm.v2.profile_identity import resolve_profile_identity

    return v2_loader_module.VllmShmLoadContext(
        session=session,
        offload_config=OffloadConfig(
            transfer_mode="allocation_block_transfer",
            profile_storage_dir="/profiles",
            profile_read_only=True,
            shm_enabled=True,
            shm_namespace="test-run",
            shm_wait_timeout=30,
            pinned_memory=False,
        ),
        profile_directory="/profiles",
        profile_identity=resolve_profile_identity(
            SimpleNamespace(parallel_config=SimpleNamespace(), model_config=SimpleNamespace())
        ),
        materialize_device=torch.device("cpu"),
        underlying_load_format="auto",
    )


_VLLM_PROFILE_NOTE = (
    "The vLLM worker takes its session namespace from `FT_SHM_NAMESPACE`. See how vLLM workers share a profile: "
    "https://github.com/ai-dynamo/flextensor/blob/main/"
    "examples/vllm/README.md#share-weights-across-local-data-parallel-workers"
)
_REGENERATE_NOTE = (
    "Regenerate it in a run with `shm_enabled=False` and `profile_read_only=False` (`FT_SHM_ENABLED=0` and "
    "`FT_PROFILE_READ_ONLY=0`)."
)


def _session_role_loader(v2_loader_module, load_role):
    """A real session whose election is replaced by one role's load path."""
    from flextensor.offload_manager import OffloadManager
    from flextensor.shared_offload import _LoadResources
    from flextensor.shm.coordinator import ShmCoordinator

    class Coordinator(ShmCoordinator):
        def __init__(self, ready_error: BaseException | None) -> None:
            self.namespace = "test-run.model"
            self.ready_error = ready_error

        def wait_for_ready(self, timeout=None):
            if self.ready_error is not None:
                raise self.ready_error

        def read_profile(self):
            return _empty_state()

    class Session(v2_loader_module.SharedOffloadSession):
        def offload_from_profile(self, profile_directory, **kwargs):
            return load_role(self, _LoadResources(), object.__new__(OffloadManager), Coordinator, kwargs)

    return Session("test-run")


class TestFlexTensorShmModelLoader:
    def test_creator_delegates_checkpoint_load_and_returns_concrete_model(
        self,
        v2_loader_module,
        monkeypatch,
    ) -> None:
        model = nn.Linear(2, 2)
        proxy = SimpleNamespace(_get_model=lambda: model)
        calls: list[str] = []
        logs: list[str] = []

        class Session(v2_loader_module.SharedOffloadSession):
            def __init__(self) -> None:
                super().__init__("test-run", wait_timeout=30)

            def offload_from_profile(self, profile_directory, **kwargs):
                assert profile_directory == "/profiles"
                assert kwargs["materialize_device"] == torch.device("cpu")
                assert kwargs["profile_validator"](context.profile_identity.stamp(_empty_state())) is None
                calls.append("creator-factory")
                assert kwargs["creator_model_factory"]() is model
                return proxy

        class NativeLoader:
            def load_model(self, *, vllm_config, model_config, **kwargs):
                assert vllm_config is config
                assert model_config is model_config_arg
                assert kwargs == {"prefix": "model"}
                calls.append("checkpoint-load")
                return model

        loader = v2_loader_module.FlexTensorShmModelLoader.__new__(v2_loader_module.FlexTensorShmModelLoader)
        loader.load_config = SimpleNamespace(load_format=v2_loader_module._SHM_LOAD_FORMAT)
        context = _shm_context(v2_loader_module, Session())
        config = SimpleNamespace()
        model_config_arg = SimpleNamespace(dtype=torch.float32, quantization=None)
        monkeypatch.setattr(v2_loader_module, "get_model_loader", lambda load_config: NativeLoader())
        monkeypatch.setattr(v2_loader_module.logger, "info", lambda message, *args: logs.append(message % args))

        with v2_loader_module.use_vllm_shm_load(context):
            loaded = loader.load_model(config, model_config_arg, prefix="model")

        assert loaded is model
        assert context.proxy is proxy
        assert context.role == "creator"
        assert loader.load_config.load_format == v2_loader_module._SHM_LOAD_FORMAT
        assert calls == ["creator-factory", "checkpoint-load"]
        assert any("checkpoint_load=loaded" in message for message in logs)

    def test_foreign_profile_rejected_before_model_construction(self, v2_loader_module, monkeypatch):
        class Session(v2_loader_module.SharedOffloadSession):
            def offload_from_profile(self, profile_directory, **kwargs):
                reason = kwargs["profile_validator"](_empty_state())
                raise v2_loader_module.ProfileMismatchError(reason, published=True)

        loader = v2_loader_module.FlexTensorShmModelLoader.__new__(v2_loader_module.FlexTensorShmModelLoader)
        context = _shm_context(v2_loader_module, Session("test-run"))
        monkeypatch.setattr(loader, "_load_checkpoint_model", lambda *a, **kw: pytest.fail("Checkpoint loaded"))
        monkeypatch.setattr(loader, "_build_meta_model", lambda *a, **kw: pytest.fail("Skeleton built"))
        with (
            v2_loader_module.use_vllm_shm_load(context),
            pytest.raises(ValueError, match="parallel identity") as caught,
        ):
            loader.load_model(SimpleNamespace(), SimpleNamespace())
        assert caught.value.__notes__ == [_VLLM_PROFILE_NOTE]
        assert context.proxy is None
        assert context.role is None

    @pytest.mark.parametrize("materialize_device", [torch.device("cpu"), torch.device("meta")])
    def test_follower_preserves_shm_storage_while_finalizing_attention(
        self,
        v2_loader_module,
        monkeypatch,
        materialize_device,
    ) -> None:
        calls: list[str] = []
        logs: list[str] = []
        proxy = SimpleNamespace(_get_model=lambda: session.model)

        class Attention(nn.Module, v2_loader_module.AttentionLayerBase):
            def __init__(self) -> None:
                super().__init__()
                self.weight = nn.Parameter(torch.empty(2))
                self.register_buffer("scale", torch.empty(1))

            def process_weights_after_loading(self, dtype):
                assert dtype == torch.float32
                assert torch.get_default_device() == materialize_device
                self.scale.fill_(1)
                calls.append("post-load")

        class Topology(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.attention = Attention()

        class Session(v2_loader_module.SharedOffloadSession):
            model: nn.Module

            def __init__(self) -> None:
                super().__init__("test-run", wait_timeout=30)

            def offload_from_profile(self, _profile_directory, **kwargs):
                assert kwargs["materialize_device"] == materialize_device
                calls.append("follower-factory")
                topology = kwargs["follower_model_factory"]()
                assert all(parameter.is_meta for parameter in topology.parameters())
                assert all(buffer.is_meta for buffer in topology.buffers())
                self.model = topology.to_empty(device=kwargs["materialize_device"])
                self.weight_storage = self.model.attention.weight.untyped_storage()
                self.scale_storage = self.model.attention.scale.untyped_storage()
                return proxy

        session = Session()
        loader = v2_loader_module.FlexTensorShmModelLoader.__new__(v2_loader_module.FlexTensorShmModelLoader)
        loader.load_config = SimpleNamespace(load_format=v2_loader_module._SHM_LOAD_FORMAT)
        context = _shm_context(v2_loader_module, session)
        context.materialize_device = materialize_device
        config = SimpleNamespace()
        model_config = SimpleNamespace(dtype=torch.float32, quantization=None)

        def initialize_model(**kwargs):
            assert kwargs == {"vllm_config": config, "model_config": model_config, "prefix": "model"}
            calls.append("meta-init")
            return Topology()

        monkeypatch.setattr(v2_loader_module, "initialize_model", initialize_model)
        monkeypatch.setattr(
            v2_loader_module,
            "get_model_loader",
            lambda _config: pytest.fail("follower must not construct a checkpoint loader"),
        )
        monkeypatch.setattr(v2_loader_module.logger, "info", lambda message, *args: logs.append(message % args))

        with v2_loader_module.use_vllm_shm_load(context):
            loaded = loader.load_model(config, model_config, prefix="model")

        assert loaded is session.model
        assert context.proxy is proxy
        assert context.role == "follower"
        assert calls == ["follower-factory", "meta-init", "post-load"]
        assert loaded.attention.weight.untyped_storage() is session.weight_storage
        assert loaded.attention.scale.untyped_storage() is session.scale_storage
        assert any("checkpoint_load=skipped" in message for message in logs)
        assert any("post-load storage identity verified tensors=2" in message for message in logs)

    def test_follower_rejects_post_load_storage_replacement(
        self,
        v2_loader_module,
        monkeypatch,
    ) -> None:
        class Attention(nn.Module, v2_loader_module.AttentionLayerBase):
            def __init__(self) -> None:
                super().__init__()
                self.weight = nn.Parameter(torch.ones(1))

            def process_weights_after_loading(self, _dtype):
                self.weight.data = self.weight.data.clone()

        model = Attention()
        original_storage = model.weight.untyped_storage()
        proxy = SimpleNamespace(_get_model=lambda: model)

        class Session(v2_loader_module.SharedOffloadSession):
            def __init__(self) -> None:
                super().__init__("test-run", wait_timeout=30)

            def offload_from_profile(self, _profile_directory, **_kwargs):
                context.role = "follower"
                return proxy

        loader = v2_loader_module.FlexTensorShmModelLoader.__new__(v2_loader_module.FlexTensorShmModelLoader)
        loader.load_config = SimpleNamespace(load_format=v2_loader_module._SHM_LOAD_FORMAT)
        context = _shm_context(v2_loader_module, Session())
        context.materialize_device = torch.device("cuda:0")
        model_config = SimpleNamespace(dtype=torch.float32, quantization=None)

        with (
            pytest.raises(
                RuntimeError,
                match=r"must preserve registered tensor storage.*parameter 'weight' changed storage",
            ),
            v2_loader_module.use_vllm_shm_load(context),
        ):
            loader.load_model(SimpleNamespace(), model_config)

        assert model.weight.untyped_storage() is not original_storage
        assert context.proxy is None

    def test_creator_failure_restores_wrapped_format_and_context(
        self,
        v2_loader_module,
        monkeypatch,
    ) -> None:
        class Session(v2_loader_module.SharedOffloadSession):
            def __init__(self) -> None:
                super().__init__("test-run", wait_timeout=30)

            def offload_from_profile(self, _profile_directory, **kwargs):
                return kwargs["creator_model_factory"]()

        class FailingLoader:
            def load_model(self, **_kwargs):
                raise RuntimeError("checkpoint failed")

        loader = v2_loader_module.FlexTensorShmModelLoader.__new__(v2_loader_module.FlexTensorShmModelLoader)
        loader.load_config = SimpleNamespace(load_format=v2_loader_module._SHM_LOAD_FORMAT)
        context = _shm_context(v2_loader_module, Session())
        monkeypatch.setattr(v2_loader_module, "get_model_loader", lambda _config: FailingLoader())

        with pytest.raises(RuntimeError, match="checkpoint failed"), v2_loader_module.use_vllm_shm_load(context):
            loader.load_model(SimpleNamespace(), SimpleNamespace(dtype=torch.float32))

        assert loader.load_config.load_format == v2_loader_module._SHM_LOAD_FORMAT
        with pytest.raises(RuntimeError, match="active worker load context"):
            loader.load_model(SimpleNamespace(), SimpleNamespace(dtype=torch.float32))


class TestShmStartupFailureNotes:
    """Each startup failure carries only the remedy that fits its cause and role."""

    def _load(self, v2_loader_module, session):
        loader = v2_loader_module.FlexTensorShmModelLoader.__new__(v2_loader_module.FlexTensorShmModelLoader)
        context = _shm_context(v2_loader_module, session)
        with v2_loader_module.use_vllm_shm_load(context), pytest.raises(Exception) as caught:
            loader.load_model(SimpleNamespace(), SimpleNamespace())
        assert context.proxy is None
        return loader, caught.value

    def test_creator_rejects_foreign_profile_file(self, v2_loader_module, monkeypatch, tmp_path):
        from flextensor.state_handler import TensorManagerStateHandler

        TensorManagerStateHandler.save_to_file(tmp_path / "profile.json", _empty_state())

        def creator(session, resources, manager, coordinator, kwargs):
            return session._load_creator(
                resources,
                manager,
                coordinator(None),
                name="model",
                profile_directory=tmp_path,
                model_factory=kwargs["creator_model_factory"],
                compile_fn=None,
                profile_validator=kwargs["profile_validator"],
            )

        monkeypatch.setattr(
            v2_loader_module.FlexTensorShmModelLoader,
            "_load_checkpoint_model",
            lambda *a, **kw: pytest.fail("Checkpoint loaded"),
        )
        _, error = self._load(v2_loader_module, _session_role_loader(v2_loader_module, creator))

        # A rejected profile file needs regenerating; the namespace remedy applies only to published state.
        assert isinstance(error, v2_loader_module.ProfileMismatchError)
        assert error.__notes__ == [
            f"The profile at {tmp_path / 'profile.json'} does not match this worker. {_REGENERATE_NOTE}",
        ]

    def test_follower_rejects_published_profile(self, v2_loader_module, monkeypatch):
        def follower(session, resources, manager, coordinator, kwargs):
            return session._load_follower(
                resources,
                manager,
                coordinator(None),
                model_factory=kwargs["follower_model_factory"],
                materialize_device=None,
                config=kwargs["config"],
                compile_fn=None,
                profile_validator=kwargs["profile_validator"],
            )

        monkeypatch.setattr(
            v2_loader_module.FlexTensorShmModelLoader,
            "_build_meta_model",
            lambda *a, **kw: pytest.fail("Skeleton built"),
        )
        _, error = self._load(v2_loader_module, _session_role_loader(v2_loader_module, follower))

        assert isinstance(error, v2_loader_module.ProfileMismatchError)
        assert error.__notes__ == [
            "The creator published this profile in namespace 'test-run.model'; it does not match this worker. "
            "Give each launch its own `SharedOffloadSession` namespace.",
            _VLLM_PROFILE_NOTE,
        ]

    def test_follower_sees_published_creator_failure(self, v2_loader_module):
        from flextensor.shm.coordinator import ShmCreatorFailedError

        def follower(session, resources, manager, coordinator, kwargs):
            return session._load_follower(
                resources,
                manager,
                coordinator(ShmCreatorFailedError("test-run.model", "RuntimeError: creator crashed")),
                model_factory=kwargs["follower_model_factory"],
                materialize_device=None,
                config=kwargs["config"],
                compile_fn=None,
                profile_validator=kwargs["profile_validator"],
            )

        _, error = self._load(v2_loader_module, _session_role_loader(v2_loader_module, follower))

        assert isinstance(error, ShmCreatorFailedError)
        assert error.__notes__ == ["The creator worker's log names the cause and the fix."]

    def test_checkpoint_failure_gets_no_profile_note(self, v2_loader_module, monkeypatch):
        failure = RuntimeError("CUDA out of memory while loading checkpoint")

        def fail(*_args, **_kwargs):
            raise failure

        class Session(v2_loader_module.SharedOffloadSession):
            def offload_from_profile(self, profile_directory, **kwargs):
                return kwargs["creator_model_factory"]()

        monkeypatch.setattr(v2_loader_module.FlexTensorShmModelLoader, "_load_checkpoint_model", fail)
        _, error = self._load(v2_loader_module, Session("test-run"))

        assert error is failure
        assert not hasattr(error, "__notes__")
