# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared pytest fixtures for unit tests."""

import gc
import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from flextensor import _huge_pages, _numa, host_pinning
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
    """Finalize leaked host registrations before ``_probe_cudart`` patches are undone.

    ``HostPinRegistry.__del__`` and the finalizers of torch-mode copies unregister their
    pointers. Tests that pin through a fake cudart would otherwise have their leaked objects
    collected later against the real CUDA runtime, which rejects the never-registered
    pointers and poisons the next CUDA call. Requesting ``monkeypatch`` makes this teardown
    run before its undo.

    ``gc.collect()`` is slow on a torch-sized heap, so it only runs for tests that
    replaced ``_probe_cudart`` and registered host memory through it.
    """
    registrations = 0
    original_register = host_pinning._host_register

    def counting_register(ptr, nbytes):
        nonlocal registrations
        registrations += 1
        original_register(ptr, nbytes)

    monkeypatch.setattr(host_pinning, "_host_register", counting_register)
    original_probe = host_pinning._probe_cudart
    yield
    if registrations and host_pinning._probe_cudart is not original_probe:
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


@pytest.fixture(autouse=True)
def huge_page_probe_found_no_gain():
    """Unit tests never time real copies. Not through monkeypatch: autouse fixtures set up in name order, and a
    monkeypatch made before mock_cuda_device_properties would restore that mock for the rest of the session once a
    test monkeypatches the same attribute."""
    decision, _huge_pages._use_huge_pages = _huge_pages._use_huge_pages, False  # noqa: SLF001
    yield
    _huge_pages._use_huge_pages = decision  # noqa: SLF001


@pytest.fixture(autouse=True)
def no_numa_topology(monkeypatch):
    """Hide the runner's NUMA topology, so no unit test places host memory unless it installs ``fake_numa``."""
    missing = Path("/nonexistent-numa-root")
    monkeypatch.setattr(_numa, "NUMA_HOST", _numa.NumaHost(sys_root=missing, proc_root=missing))


class FakeNuma:
    """A host with NUMA nodes 0 (CPUs 0-3) and 1 (CPUs 4-7), node 2 of GPU memory only, and every GPU on node 1.

    The calling thread starts on all eight CPUs; :attr:`mask` follows every accepted ``set_affinity`` call.
    :meth:`map_pages` adds a mapping to the fake ``/proc/self/maps`` and ``/proc/self/numa_maps``.
    """

    def __init__(self, root: Path) -> None:
        self.mask: frozenset[int] = frozenset(range(8))
        self.accept_affinity = True
        sys_root, self._proc = root / "sys", root / "proc"
        for node, cpulist in {0: "0-3", 1: "4-7", 2: ""}.items():
            (sys_root / f"devices/system/node/node{node}").mkdir(parents=True)
            (sys_root / f"devices/system/node/node{node}/cpulist").write_text(f"{cpulist}\n")
        (sys_root / "bus/pci/devices/0000:01:00.0").mkdir(parents=True)
        (sys_root / "bus/pci/devices/0000:01:00.0/numa_node").write_text("1\n")
        (self._proc / "self").mkdir(parents=True)
        (self._proc / "self/maps").write_text("")
        (self._proc / "self/numa_maps").write_text("")
        self.host = _numa.NumaHost(
            sys_root=sys_root,
            proc_root=self._proc,
            pci_address=lambda _device: "0000:01:00.0",
            affinity=lambda: self.mask,
            set_affinity=self._set_affinity,
        )

    def _set_affinity(self, cpus: frozenset[int]) -> bool:
        if self.accept_affinity:
            self.mask = cpus
        return self.accept_affinity

    def map_pages(self, start: int, end: int, pages_by_node: dict[int, int], *, page_kib: int = 4) -> None:
        counts = " ".join(f"N{node}={pages}" for node, pages in pages_by_node.items())
        with (self._proc / "self/maps").open("a") as maps:
            maps.write(f"{start:x}-{end:x} rw-p 00000000 00:00 0\n")
        with (self._proc / "self/numa_maps").open("a") as numa_maps:
            numa_maps.write(
                f"{start:x} default anon={sum(pages_by_node.values())} {counts} kernelpagesize_kB={page_kib}\n"
            )


@pytest.fixture
def fake_numa(monkeypatch, tmp_path) -> FakeNuma:
    """Install :class:`FakeNuma` as the host NUMA topology."""
    fake = FakeNuma(tmp_path)
    monkeypatch.setattr(_numa, "NUMA_HOST", fake.host)
    return fake


@pytest.fixture
def fake_pinned_allocations(monkeypatch) -> list:
    """Serve PyTorch pinned allocations (``pin_memory=True``) from ordinary memory and record each one.

    Torch-mode pinning allocates its pinned copy with ``torch.empty_strided``; this lets tests of it run without CUDA.
    """
    import torch

    made: list[torch.Tensor] = []
    empty_strided = torch.empty_strided

    def fake_empty_strided(*args, pin_memory: bool = False, **kwargs):
        tensor = empty_strided(*args, **kwargs)
        if pin_memory:
            made.append(tensor)
        return tensor

    monkeypatch.setattr(torch, "empty_strided", fake_empty_strided)
    return made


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
