# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Codec cap policy does not disable physical-memory admission or change placement."""

from __future__ import annotations

import warnings
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from flextensor.compression import runtime
from flextensor.compression.runtime import AnsMemoryError
from flextensor.config import OffloadConfig, load_config_from_env
from flextensor.host_pinning import HostPinner, HostPinRegistry
from flextensor.offload_manager import OffloadManager
from flextensor.state_handler import LoaderInputData
from flextensor.strategy import NthLayerStrategy
from flextensor.tensor_manager import TensorManager


def _manager(
    monkeypatch: pytest.MonkeyPatch, *, accounting: bool, enabled: bool = True, fraction: float | None = 0.35
) -> TensorManager:
    monkeypatch.setattr(torch.cuda, "Event", Mock())
    monkeypatch.setattr("flextensor.tensor_manager.make_host_pinner", lambda *_, **__: HostPinner(HostPinRegistry()))
    return TensorManager(
        "cuda:0",
        NthLayerStrategy(1),
        pinned_memory_mode="host_register",
        cpu_ans_enabled=enabled,
        ans_memory_accounting=accounting,
        max_gpu_mem_fraction=fraction,
    )


def _controller(manager: TensorManager) -> SimpleNamespace:
    return SimpleNamespace(
        host_pinner=manager.host_pinner,
        label_to_tensor_views_map={},
        gpu_block_view_map={},
        block_map_cpu={},
        get_tensor_id_to_view_mapping=dict,
        get_gpu_memory_bytes=lambda: 0,
    )


@pytest.mark.parametrize("value,expected", [("on", True), ("off", False)])
def test_config_default_environment_and_copy(monkeypatch: pytest.MonkeyPatch, value: str, expected: bool) -> None:
    assert OffloadConfig().ans_memory_accounting is False
    monkeypatch.setenv("FT_ANS_MEMORY_ACCOUNTING", value)
    config = load_config_from_env()
    assert config.ans_memory_accounting is expected
    assert config.model_copy(deep=True).ans_memory_accounting is expected
    assert OffloadConfig.model_validate_json(config.model_dump_json()).ans_memory_accounting is expected


@pytest.mark.parametrize("accounting", [False, True])
@pytest.mark.parametrize("origin_budget", [None, 4 << 20], ids=["disk-profile", "fresh-or-vllm"])
def test_policy_preserves_physical_and_pending_resident_checks(
    monkeypatch: pytest.MonkeyPatch, accounting: bool, origin_budget: int | None
) -> None:
    manager = _manager(monkeypatch, accounting=accounting)
    resident = torch.zeros(1024, dtype=torch.uint8)
    manager.tensors_map = {id(resident): resident}
    controller = _controller(manager)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(total_memory=16 << 20))
    manager._configure_cpu_ans(controller, LoaderInputData(gpu_budget_bytes=origin_budget))
    ans = controller.ans_transfer
    # No actual CUDA submission: inspect admission independently of native codec availability.
    ans.stream = SimpleNamespace(device=torch.device("cuda:0"))
    available = 64 << 20
    monkeypatch.setattr(
        runtime.CUDAMemorySnapshot,
        "capture",
        lambda _: SimpleNamespace(allocated_bytes=0, available_bytes=available),
    )
    try:
        assert ans.future_resident_bytes == 1024
        expected_cap = min(origin_budget or (16 << 20), int((16 << 20) * 0.35)) - 1024
        assert ans.gpu_headroom == (expected_cap if accounting else None)
        if accounting:
            with pytest.raises(AnsMemoryError):
                ans._admit_gpu(8 << 20)
        else:
            ans._admit_gpu(8 << 20)
        assert ans.gpu_bytes == 0  # Admission itself does not allocate memory.
        # Even accounting-off leaves room for pending resident storage and safety slack.
        available = (2 << 20) + 1024
        ans._admit_gpu(0)
        with pytest.raises(AnsMemoryError):
            ans._admit_gpu(1)
        torch.testing.assert_close(resident, torch.zeros_like(resident), rtol=0, atol=0)
    finally:
        ans.stream = None
        ans.close()
        manager.shutdown()


@pytest.mark.parametrize("accounting", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
def test_warning_once_and_disabled_cpu_ans_noop(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, accounting: bool, enabled: bool
) -> None:
    manager = _manager(monkeypatch, accounting=accounting, enabled=enabled)
    controller = _controller(manager)
    caplog.set_level("WARNING", logger="flextensor.tensor_manager")
    try:
        for _ in range(2):
            manager._configure_cpu_ans(controller, LoaderInputData(gpu_budget_bytes=0))
            if enabled:
                assert controller.ans_transfer.gpu_headroom == (0 if accounting else None)
                controller.ans_transfer.close()
            else:
                assert not hasattr(controller, "ans_transfer")
        messages = [message for message in caplog.messages if "ans_memory_accounting=False" in message]
        assert len(messages) == (1 if enabled and not accounting else 0)
        if messages:
            assert "max_gpu_mem_fraction" in messages[0]
    finally:
        manager.shutdown()


@pytest.mark.parametrize("accounting", [False, True])
def test_no_budget_is_silent_and_does_not_consume_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, accounting: bool
) -> None:
    manager = _manager(monkeypatch, accounting=accounting, fraction=None)
    controller = _controller(manager)
    caplog.set_level("WARNING", logger="flextensor.tensor_manager")
    try:
        for _ in range(2):
            manager._configure_cpu_ans(controller, LoaderInputData())
            assert controller.ans_transfer.gpu_headroom is None
            controller.ans_transfer.close()
        assert not caplog.records
        assert not manager._ans_memory_accounting_warned
        for _ in range(2):
            manager._configure_cpu_ans(controller, LoaderInputData(gpu_budget_bytes=0))
            assert controller.ans_transfer.gpu_headroom == (0 if accounting else None)
            controller.ans_transfer.close()
        messages = [message for message in caplog.messages if "ans_memory_accounting=False" in message]
        assert len(messages) == (0 if accounting else 1)
    finally:
        manager.shutdown()


@pytest.mark.parametrize("accounting", [False, True])
def test_noop_manager_allows_accounting_changes(accounting: bool) -> None:
    config = OffloadConfig(
        enabled=False, cpu_ans_enabled=True, pinned_memory_mode="host_register", ans_memory_accounting=accounting
    )
    manager = OffloadManager(f"noop-ans-accounting-{accounting}")
    manager.set_config(config)
    manager._initialize_tensor_manager()
    tensor_manager = manager._tensor_manager
    assert not isinstance(tensor_manager, TensorManager)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for value in (not accounting, accounting):
                manager.set_config(config.model_copy(update={"ans_memory_accounting": value}))
                assert manager.config.ans_memory_accounting is value
                assert manager._tensor_manager is tensor_manager
    finally:
        manager.release()


@pytest.mark.parametrize("accounting", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
def test_manager_forwards_policy_and_rejects_live_changes(
    monkeypatch: pytest.MonkeyPatch, accounting: bool, enabled: bool
) -> None:
    monkeypatch.setattr(torch.cuda, "Event", Mock())
    monkeypatch.setattr("flextensor.tensor_manager.make_host_pinner", lambda *_, **__: HostPinner(HostPinRegistry()))
    config = OffloadConfig(
        cpu_ans_enabled=enabled, pinned_memory_mode="host_register", ans_memory_accounting=accounting
    )
    manager = OffloadManager(f"ans-accounting-{enabled}-{accounting}")
    manager.set_config(config)
    manager._initialize_tensor_manager()
    tensor_manager = manager._tensor_manager
    assert isinstance(tensor_manager, TensorManager)
    try:
        assert tensor_manager.ans_memory_accounting is accounting
        updated = config.model_copy(update={"ans_memory_accounting": not accounting})
        if enabled:
            for _ in range(2):
                with pytest.raises(RuntimeError, match=r"ans_memory_accounting.*release\(\)"):
                    manager.set_config(updated)
                assert manager.config.ans_memory_accounting is accounting
                assert tensor_manager.ans_memory_accounting is accounting
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                manager.set_config(updated)
            assert manager.config.ans_memory_accounting is not accounting
    finally:
        manager.release()
