# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared pytest fixtures for unit tests."""

import gc
import logging
from unittest.mock import MagicMock, patch

import pytest

from flextensor import host_pinning
from flextensor._logging import (
    _BRIDGE_MARKER,
    _DEGRADED_NOTIFIED_MARKER,
    _DIAGNOSTICS_MARKER,
    DIAGNOSTICS_LOGGER_NAME,
)

_LOGGER_MARKERS = (_BRIDGE_MARKER, _DEGRADED_NOTIFIED_MARKER, _DIAGNOSTICS_MARKER)


@pytest.fixture(autouse=True)
def restore_logging_state():
    """Prevent logging mutations from leaking between unit tests."""
    logger_names = ("", "flextensor", DIAGNOSTICS_LOGGER_NAME, "vllm", "vllm.flextensor")
    snapshots = {}
    for name in logger_names:
        logger = logging.getLogger(name)
        snapshots[name] = {
            "handlers": list(logger.handlers),
            "level": logger.level,
            "propagate": logger.propagate,
            "disabled": logger.disabled,
            "markers": {marker: getattr(logger, marker, None) for marker in _LOGGER_MARKERS},
        }

    yield

    for name, snapshot in snapshots.items():
        logger = logging.getLogger(name)
        logger.handlers[:] = snapshot["handlers"]
        logger.setLevel(snapshot["level"])
        logger.propagate = snapshot["propagate"]
        logger.disabled = snapshot["disabled"]
        for marker, value in snapshot["markers"].items():
            if value is None:
                if hasattr(logger, marker):
                    delattr(logger, marker)
            else:
                setattr(logger, marker, value)


@pytest.fixture(autouse=True)
def release_host_pin_registries_while_cudart_is_patched(monkeypatch):
    """Finalize leaked ``HostPinRegistry`` objects before ``_probe_cudart`` patches are undone.

    ``HostPinRegistry.__del__`` unregisters its pointers. Tests that pin through a fake
    cudart would otherwise have their leaked registries collected later against the real
    CUDA runtime, which rejects the never-registered pointers and poisons the next CUDA
    call. Requesting ``monkeypatch`` makes this teardown run before its undo.

    ``gc.collect()`` is slow on a torch-sized heap, so it only runs for tests that
    actually replaced ``_probe_cudart``.
    """
    original_probe = host_pinning._probe_cudart
    yield
    if host_pinning._probe_cudart is not original_probe:
        gc.collect()


@pytest.fixture(autouse=True)
def mock_cuda_device_properties():
    """Mock torch.cuda.get_device_properties to avoid requiring a real GPU.

    Tests that need to assert specific get_device_properties behaviour (e.g.
    TestMaxGpuMemResolution) override this fixture locally via their own patch context.
    """
    fake_props = MagicMock()
    fake_props.total_memory = 40 * 1024**3  # 40 GB
    fake_props.major = 8  # Ampere compute capability — prevents DeferredCudaCallError from
    fake_props.minor = 0  # _check_capability comparing (props.major, props.minor) < (3, 5)
    fake_props.name = "Mock GPU"
    with patch("flextensor.utils.torch.cuda.get_device_properties", return_value=fake_props):
        yield


class _RegisteringCudart:
    """Stand-in for torch.cuda.cudart() that records live host registrations."""

    def __init__(self) -> None:
        self.registered: dict[int, int] = {}

    def cudaHostRegister(self, ptr, size, flags):  # noqa: N802 — mirrors the CUDA API name
        self.registered[int(ptr)] = int(size)
        return 0

    def cudaHostUnregister(self, ptr):  # noqa: N802 — mirrors the CUDA API name
        self.registered.pop(int(ptr))
        return 0


@pytest.fixture
def registering_cudart(monkeypatch):
    """Install a fake cudart on a pretend CUDA host; ``.registered`` maps live registrations to their sizes."""
    import torch

    from flextensor import host_pinning

    fake = _RegisteringCudart()
    monkeypatch.setattr(host_pinning, "_probe_cudart", lambda: fake)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    return fake
