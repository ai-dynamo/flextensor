# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the manual cudaHostRegister pinning path."""

from __future__ import annotations

import logging
import mmap
import re
from dataclasses import dataclass, field
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch
from torch.testing._internal.two_tensor import TwoTensor

from flextensor import _huge_pages, _numa, host_pinning
from flextensor._logging import ensure_diagnostics_visible, get_diagnostics_logger
from flextensor.host_pinning import HostPinner, HostPinRegistry, NoOpHostPinner, make_host_pinner


@dataclass
class _FakeCudaError:
    """Stand-in for the ``cudaError`` enum returned by torch.cuda.cudart()."""

    value: int


class _FakeCudart:
    """In-memory stand-in for torch.cuda.cudart() exposing the two calls we use."""

    def __init__(self, fail_on_register: bool = False, fail_on_unregister: bool = False):
        self.fail_on_register = fail_on_register
        self.fail_on_unregister = fail_on_unregister
        self.registered: set[int] = set()
        self.register_calls: list[tuple[int, int, int]] = []
        self.unregister_calls: list[int] = []

    def cudaHostRegister(self, ptr, size, flags):  # noqa: N802 — mirrors the CUDA API name
        self.register_calls.append((int(ptr), int(size), int(flags)))
        if self.fail_on_register:
            return _FakeCudaError(1)
        self.registered.add(int(ptr))
        return _FakeCudaError(0)

    def cudaHostUnregister(self, ptr):  # noqa: N802 — mirrors the CUDA API name
        self.unregister_calls.append(int(ptr))
        if self.fail_on_unregister:
            return _FakeCudaError(1)
        self.registered.discard(int(ptr))
        return _FakeCudaError(0)


@pytest.fixture
def fake_cudart(monkeypatch):
    """Install a fake cudart stub so tests don't need a real CUDA runtime.

    Also pretends ``torch.cuda.is_available()`` is True — the fixture's
    semantic intent is "CUDA host with usable cudart", and ``make_host_pinner``
    now gates ``pinned_memory=True`` on ``is_available()``.
    """
    fake = _FakeCudart()
    monkeypatch.setattr(host_pinning, "_probe_cudart", lambda: fake)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    return fake


class TestHostPinRegistry:
    """Behavior of :class:`HostPinRegistry`."""

    def test_pin_in_place_registers_ptr_and_size(self, fake_cudart):
        registry = HostPinRegistry()
        tensor = torch.zeros(64, dtype=torch.uint8)

        registry.pin_in_place(tensor)

        assert len(registry) == 1
        assert len(fake_cudart.register_calls) == 1
        ptr, size, flags = fake_cudart.register_calls[0]
        assert ptr == tensor.untyped_storage().data_ptr()
        assert size == tensor.untyped_storage().nbytes()
        # cudaHostRegisterPortable=1 — registration must be visible across
        # CUDA contexts (multi-context inference, vLLM workers). A future
        # refactor to cudaHostRegisterDefault=0 would silently break those
        # deployments; pin the documented invariant from
        # ``host_pinning.py``'s ``_CUDA_HOST_REGISTER_PORTABLE`` comment.
        assert flags == host_pinning._CUDA_HOST_REGISTER_PORTABLE == 1
        assert registry.is_registered(ptr)

    def test_pin_in_place_is_idempotent_for_same_storage(self, fake_cudart):
        registry = HostPinRegistry()
        tensor = torch.zeros(32, dtype=torch.uint8)

        registry.pin_in_place(tensor)
        registry.pin_in_place(tensor)

        assert len(fake_cudart.register_calls) == 1
        assert len(registry) == 1

    def test_pin_in_place_dedups_views_of_same_storage(self, fake_cudart):
        """Dedup contract: the registry is keyed on ``storage.data_ptr()``,
        not on ``id(tensor)``. A tensor and a narrower view of the same
        storage must collapse to a single ``cudaHostRegister`` call, and
        the first pin's ``nbytes`` (the full storage size) must stay
        registered — re-pinning a view does not re-register with the
        view's smaller byte range."""
        registry = HostPinRegistry()
        base = torch.zeros(64, dtype=torch.uint8)
        view = base[:16]

        assert id(base) != id(view)
        assert base.untyped_storage().data_ptr() == view.untyped_storage().data_ptr()

        registry.pin_in_place(base)
        first_nbytes = base.untyped_storage().nbytes()

        registry.pin_in_place(view)

        ptr = base.untyped_storage().data_ptr()
        assert len(fake_cudart.register_calls) == 1, (
            "view sharing storage with an already-pinned tensor must not re-register"
        )
        assert fake_cudart.register_calls[0][0] == ptr
        assert fake_cudart.register_calls[0][1] == first_nbytes
        assert len(registry) == 1
        assert registry.is_registered(ptr)

    def test_pin_in_place_skips_non_cpu_tensor(self, fake_cudart):
        registry = HostPinRegistry()
        cuda_tensor = MagicMock(spec=torch.Tensor)
        cuda_tensor.device = torch.device("cuda:0")

        registry.pin_in_place(cuda_tensor)

        assert fake_cudart.register_calls == []
        assert len(registry) == 0

    def test_pin_in_place_skips_empty_tensor(self, fake_cudart):
        registry = HostPinRegistry()
        empty = torch.empty(0, dtype=torch.uint8)

        registry.pin_in_place(empty)

        assert fake_cudart.register_calls == []

    def test_pin_in_place_skips_null_storage_pointer(self, fake_cudart):
        """Tensors with a null storage pointer (``data_ptr() == 0``) must
        skip ``cudaHostRegister`` — calling it with a NULL pointer surfaces
        as ``cudaErrorInvalidValue`` and would crash the loader.

        Reachable in production via :meth:`RawBlockController.combine_tensors`
        (``loaders.py:561``), which deliberately replaces consumed tensors'
        storage with ``torch.empty(0, device='cpu', ...)`` — those tensors
        then flow back into the pinning path. The skip-on-null guard at
        ``host_pinning.py``'s :meth:`HostPinRegistry.pin_in_place` is
        load-bearing for that interaction; this test pins it.
        """
        registry = HostPinRegistry()
        # torch.empty(0) is the canonical zero-storage tensor: numel()==0
        # is caught by the empty-tensor guard, but the storage pointer is
        # also 0. Force-test the null-ptr branch independently by using a
        # mock with non-zero numel but zero data_ptr.
        null_ptr_tensor = MagicMock(spec=torch.Tensor)
        null_ptr_tensor.device = torch.device("cpu")
        null_ptr_tensor.is_meta = False
        null_ptr_tensor.numel.return_value = 64
        null_ptr_tensor.element_size.return_value = 1
        null_ptr_tensor.is_pinned.return_value = False
        storage = MagicMock()
        storage.data_ptr.return_value = 0
        storage.nbytes.return_value = 64
        null_ptr_tensor.untyped_storage.return_value = storage

        registry.pin_in_place(null_ptr_tensor)

        # Critical: cudaHostRegister(0, ...) must NOT have been issued.
        assert fake_cudart.register_calls == [], (
            "cudaHostRegister was called with a null storage pointer — the pin_in_place null-ptr guard regressed"
        )
        # And no entry should have been recorded under ptr=0.
        assert len(registry) == 0

    def test_pin_in_place_raises_when_cudart_unavailable(self, monkeypatch):
        """When the probe fails, ``pin_in_place`` raises a ``RuntimeError``
        that names the actionable remediation (``pinned_memory_mode='torch'``).
        The exact reason text is appended via
        :func:`_host_register_unavailability_reason` and varies by host
        (CPU-only vs broken-cudart), so we anchor on stable substrings.
        """
        monkeypatch.setattr(host_pinning, "_probe_cudart", lambda: None)
        registry = HostPinRegistry()
        tensor = torch.zeros(8, dtype=torch.uint8)

        with pytest.raises(RuntimeError, match=r"CUDA runtime is not usable"):
            registry.pin_in_place(tensor)

    def test_pin_in_place_chains_underlying_cudart_exception(self, monkeypatch):
        """When ``torch.cuda.cudart()`` itself raises, the ``RuntimeError``
        from :meth:`pin_in_place` must be **chained** (``raise ... from
        exc``) so the operator sees the original traceback in the
        triage log, not just our re-stringified message. This is the
        diagnostic upgrade that motivated dropping the negative cache.
        """
        monkeypatch.setattr(host_pinning, "_probe_cudart", lambda: None)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

        original = OSError("simulated libcudart.so load failure")

        def boom():
            raise original

        monkeypatch.setattr(torch.cuda, "cudart", boom)

        registry = HostPinRegistry()
        tensor = torch.zeros(8, dtype=torch.uint8)

        with pytest.raises(RuntimeError) as excinfo:
            registry.pin_in_place(tensor)

        # The reason string must surface the captured exception's repr,
        # AND ``__cause__`` must be the original exception object so
        # downstream loggers / debuggers can walk the chain.
        assert "torch.cuda.cudart() raised" in str(excinfo.value)
        assert "simulated libcudart.so load failure" in str(excinfo.value)
        assert excinfo.value.__cause__ is not None, (
            "pin_in_place must chain the cudart exception via 'raise ... "
            "from cause' so the original traceback survives in tracebacks"
        )
        assert isinstance(excinfo.value.__cause__, OSError)
        assert "libcudart" in str(excinfo.value.__cause__)

    def test_pin_in_place_raises_on_register_failure(self, monkeypatch):
        fake = _FakeCudart(fail_on_register=True)
        monkeypatch.setattr(host_pinning, "_probe_cudart", lambda: fake)
        registry = HostPinRegistry()
        tensor = torch.zeros(8, dtype=torch.uint8)

        with pytest.raises(RuntimeError, match="cudaHostRegister"):
            registry.pin_in_place(tensor)

        # A failed registration must not leave a tracking entry behind.
        assert len(registry) == 0

    def test_pin_in_place_propagates_when_binding_raises(self, monkeypatch):
        """``cudaHostRegister`` *raising* (vs. returning non-zero rc) must
        propagate cleanly with no half-state. ``pin_in_place`` has no
        try/except around the binding call, so a binding-level exception
        (e.g. PyTorch surfacing a driver error as ``RuntimeError`` instead
        of an rc) reaches the caller. This is the right behaviour — but
        the registry must not have already added the entry under the lock,
        which would silently retain a backing tensor for a never-pinned
        storage and confuse ``release_all`` later.
        """

        class _RaisingCudart:
            def __init__(self) -> None:
                self.register_calls: list[int] = []

            def cudaHostRegister(self, ptr, _size, _flags):  # noqa: N802
                self.register_calls.append(int(ptr))
                raise RuntimeError("simulated driver error from cudaHostRegister binding")

            def cudaHostUnregister(self, ptr):  # noqa: N802
                return _FakeCudaError(0)

        raising = _RaisingCudart()
        monkeypatch.setattr(host_pinning, "_probe_cudart", lambda: raising)
        registry = HostPinRegistry()
        tensor = torch.zeros(8, dtype=torch.uint8)

        with pytest.raises(RuntimeError, match="simulated driver error"):
            registry.pin_in_place(tensor)

        assert len(raising.register_calls) == 1, "test precondition: binding was called once"
        assert len(registry) == 0, (
            "pin_in_place must not record an entry when the binding raised — "
            "a stale entry would retain the backing tensor for an unpinned "
            "storage and confuse release_all"
        )
        assert not registry.is_registered(tensor.untyped_storage().data_ptr())

    def test_dropping_registry_unregisters_tracked_pointers(self, fake_cudart):
        """A registry that is garbage-collected without an explicit
        ``release_all`` (e.g. its TensorManager went out of scope) must still
        ``cudaHostUnregister`` its pointers. Otherwise the freed storage stays
        registered and a later allocation reusing the address range fails
        ``cudaHostRegister`` with rc=712."""
        import gc

        registry = HostPinRegistry()
        tensors = [torch.zeros(n, dtype=torch.uint8) for n in (16, 32)]
        expected_ptrs = []
        for t in tensors:
            registry.pin_in_place(t)
            expected_ptrs.append(t.untyped_storage().data_ptr())
        del tensors, t

        del registry
        gc.collect()

        assert sorted(fake_cudart.unregister_calls) == sorted(expected_ptrs)

    def test_release_all_unregisters_every_tracked_pointer(self, fake_cudart):
        registry = HostPinRegistry()
        tensors = [torch.zeros(n, dtype=torch.uint8) for n in (16, 32, 48)]
        expected_ptrs = []
        for t in tensors:
            registry.pin_in_place(t)
            expected_ptrs.append(t.untyped_storage().data_ptr())

        registry.release_all()

        assert len(registry) == 0
        assert sorted(fake_cudart.unregister_calls) == sorted(expected_ptrs)
        # release_all should be idempotent.
        fake_cudart.unregister_calls.clear()
        registry.release_all()
        assert fake_cudart.unregister_calls == []

    def test_release_single_ptr(self, fake_cudart):
        registry = HostPinRegistry()
        tensor = torch.zeros(16, dtype=torch.uint8)
        registry.pin_in_place(tensor)
        ptr = tensor.untyped_storage().data_ptr()

        assert registry.release(ptr) is True
        assert registry.release(ptr) is False
        assert ptr in fake_cudart.unregister_calls

    def test_release_logs_debug_when_pointer_not_tracked(self, fake_cudart, caplog):
        """The ``release()`` API collapses three outcomes (untracked /
        cudart-gone / rc≠0) into a single ``False`` return. The cudart-gone
        and rc≠0 branches log at WARNING; the untracked branch logged
        nothing, leaving operators chasing "why didn't release fire?" with
        no diagnostic. Log at DEBUG so it's discoverable when the level is
        raised but doesn't spam release-on-best-effort callers."""
        import logging

        registry = HostPinRegistry()
        unknown_ptr = 0xDEADBEEF

        with caplog.at_level(logging.DEBUG, logger=host_pinning.__name__):
            assert registry.release(unknown_ptr) is False

        # The untracked branch must have produced a DEBUG record naming the ptr,
        # and must NOT have called cudaHostUnregister.
        debug_records = [r for r in caplog.records if r.levelno == logging.DEBUG]
        assert any("not tracked" in r.message for r in debug_records), (
            "release() with an untracked pointer must produce a DEBUG diagnostic"
        )
        assert fake_cudart.unregister_calls == [], "release() must short-circuit before cudart for untracked pointers"

    def test_does_not_swallow_reference_to_backing_tensor(self, fake_cudart):
        """The registry must hold a strong reference to the tensor so the
        storage it registered can't be freed before we unregister it."""
        registry = HostPinRegistry()
        tensor = torch.zeros(16, dtype=torch.uint8)
        ptr = tensor.untyped_storage().data_ptr()
        registry.pin_in_place(tensor)

        del tensor

        assert registry.is_registered(ptr)
        registry.release_all()
        assert ptr in fake_cudart.unregister_calls

    def test_release_returns_false_and_warns_when_cudart_disappears(self, monkeypatch, caplog):
        """If cudart becomes unreachable between pin_in_place and release, the
        method must report failure (False), log a WARNING, and **retain** the
        registry entry — dropping it would let PyTorch's allocator recycle a
        still-page-locked storage."""
        import logging

        fake = _FakeCudart()
        monkeypatch.setattr(host_pinning, "_probe_cudart", lambda: fake)
        registry = HostPinRegistry()
        tensor = torch.zeros(16, dtype=torch.uint8)
        registry.pin_in_place(tensor)
        ptr = tensor.untyped_storage().data_ptr()

        monkeypatch.setattr(host_pinning, "_probe_cudart", lambda: None)
        with caplog.at_level(logging.WARNING, logger=host_pinning.__name__):
            result = registry.release(ptr)

        assert result is False
        assert fake.unregister_calls == []  # cudart was None — call must be skipped
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert warnings, "expected a WARNING when cudart disappears mid-process"
        assert f"{ptr:#x}" in warnings[0].message
        assert "cudaHostUnregister" in warnings[0].message or "cudart" in warnings[0].message
        # Entry must be retained so the backing tensor's storage stays alive.
        assert registry.is_registered(ptr)

    def test_release_returns_false_and_warns_on_unregister_failure(self, monkeypatch, caplog):
        """A non-zero ``cudaHostUnregister`` rc must surface as a WARNING (not
        DEBUG) and the function must report failure. The entry must be
        retained so the still-page-locked storage isn't recycled."""
        import logging

        register_only = _FakeCudart()
        monkeypatch.setattr(host_pinning, "_probe_cudart", lambda: register_only)
        registry = HostPinRegistry()
        tensor = torch.zeros(16, dtype=torch.uint8)
        registry.pin_in_place(tensor)
        ptr = tensor.untyped_storage().data_ptr()

        failing = _FakeCudart(fail_on_unregister=True)
        monkeypatch.setattr(host_pinning, "_probe_cudart", lambda: failing)
        with caplog.at_level(logging.WARNING, logger=host_pinning.__name__):
            result = registry.release(ptr)

        assert result is False
        assert failing.unregister_calls == [ptr]
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert warnings, "expected a WARNING when cudaHostUnregister returns non-zero"
        assert f"{ptr:#x}" in warnings[0].message
        assert "cudaHostUnregister" in warnings[0].message
        # Entry must be retained so the kernel-pinned storage stays alive.
        assert registry.is_registered(ptr)

    def test_release_all_warns_when_cudart_disappears(self, monkeypatch, caplog):
        """release_all must log at WARNING when cudart is gone and **retain**
        every entry — dropping them would let PyTorch's allocator recycle
        still-page-locked storages."""
        import logging

        fake = _FakeCudart()
        monkeypatch.setattr(host_pinning, "_probe_cudart", lambda: fake)
        registry = HostPinRegistry()
        tensors = [torch.zeros(n, dtype=torch.uint8) for n in (16, 32, 48)]
        for t in tensors:
            registry.pin_in_place(t)
        expected_ptrs = [t.untyped_storage().data_ptr() for t in tensors]

        monkeypatch.setattr(host_pinning, "_probe_cudart", lambda: None)
        with caplog.at_level(logging.WARNING, logger=host_pinning.__name__):
            registry.release_all()

        # All entries must be retained so the kernel-pinned storages stay alive.
        assert len(registry) == 3
        for ptr in expected_ptrs:
            assert registry.is_registered(ptr)
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert warnings, "expected a WARNING when cudart is unavailable at release_all"
        # Mention the retained count so operators know the scale of the leak.
        assert "3" in warnings[0].message

    def test_release_all_warns_on_unregister_failure(self, monkeypatch, caplog):
        """Per-pointer unregister failures during release_all must log at
        WARNING and retain the failing entries; successful entries are
        removed from the registry."""
        import logging

        ok = _FakeCudart()
        monkeypatch.setattr(host_pinning, "_probe_cudart", lambda: ok)
        registry = HostPinRegistry()
        tensors = [torch.zeros(n, dtype=torch.uint8) for n in (16, 32)]
        for t in tensors:
            registry.pin_in_place(t)
        expected_ptrs = [t.untyped_storage().data_ptr() for t in tensors]

        failing = _FakeCudart(fail_on_unregister=True)
        monkeypatch.setattr(host_pinning, "_probe_cudart", lambda: failing)
        with caplog.at_level(logging.WARNING, logger=host_pinning.__name__):
            registry.release_all()

        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == len(expected_ptrs), f"expected one WARNING per failing unregister; got {len(warnings)}"
        warning_text = " ".join(r.message for r in warnings)
        for ptr in expected_ptrs:
            assert f"{ptr:#x}" in warning_text
        # All failing entries must be retained.
        assert len(registry) == len(expected_ptrs)
        for ptr in expected_ptrs:
            assert registry.is_registered(ptr)

    def test_release_returns_false_and_warns_when_unregister_raises(self, monkeypatch, caplog):
        """If ``cudart.cudaHostUnregister`` itself raises (RuntimeError /
        OSError / AttributeError — the last is the typical shape when a
        test rig swaps cudart out partway through teardown), :meth:`release`
        must catch the exception, log a WARNING with ``exc_info`` so the
        operator can identify the cause, retain the entry so the still-
        page-locked storage isn't recycled, and return ``False``."""
        import logging

        ok = _FakeCudart()
        monkeypatch.setattr(host_pinning, "_probe_cudart", lambda: ok)
        registry = HostPinRegistry()
        tensor = torch.zeros(16, dtype=torch.uint8)
        registry.pin_in_place(tensor)
        ptr = tensor.untyped_storage().data_ptr()

        class _RaisingCudart:
            def cudaHostUnregister(self, ptr):  # noqa: N802
                raise OSError("simulated cudart shared-library teardown")

        monkeypatch.setattr(host_pinning, "_probe_cudart", lambda: _RaisingCudart())
        with caplog.at_level(logging.WARNING, logger=host_pinning.__name__):
            result = registry.release(ptr)

        assert result is False
        assert registry.is_registered(ptr), "entry must be retained when unregister raises"
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert warnings, "expected a WARNING when cudaHostUnregister raises"
        assert "raised" in warnings[0].message
        assert "OSError" in warnings[0].message
        assert f"{ptr:#x}" in warnings[0].message
        assert warnings[0].exc_info is not None, "exc_info must be attached for triage"

    def test_release_all_continues_past_raising_entries(self, monkeypatch, caplog):
        """If one ``cudaHostUnregister`` call raises mid-loop, :meth:`release_all`
        must catch it per-entry, retain that entry, and keep going so
        subsequent pointers are still attempted. Without this, a single
        flaky cudart call would silently leak every remaining pin and —
        combined with ``TensorManager.shutdown()`` — mask the loader-
        teardown exception that triggered the cleanup in the first place.
        """
        import logging

        ok = _FakeCudart()
        monkeypatch.setattr(host_pinning, "_probe_cudart", lambda: ok)
        registry = HostPinRegistry()
        tensors = [torch.zeros(n, dtype=torch.uint8) for n in (16, 32, 48)]
        for t in tensors:
            registry.pin_in_place(t)
        ptr_a, ptr_b, ptr_c = (t.untyped_storage().data_ptr() for t in tensors)

        class _RaiseOnMiddle:
            def __init__(self) -> None:
                self.calls: list[int] = []

            def cudaHostUnregister(self, ptr):  # noqa: N802
                self.calls.append(int(ptr))
                if int(ptr) == ptr_b:
                    raise RuntimeError("simulated transient cudart failure")
                return _FakeCudaError(0)

        flaky = _RaiseOnMiddle()
        monkeypatch.setattr(host_pinning, "_probe_cudart", lambda: flaky)
        with caplog.at_level(logging.WARNING, logger=host_pinning.__name__):
            registry.release_all()

        # The raising call must not have aborted the loop — every ptr must
        # have been attempted exactly once.
        assert sorted(flaky.calls) == sorted([ptr_a, ptr_b, ptr_c])
        # The two non-raising entries must be released; only the raising
        # one must be retained.
        assert not registry.is_registered(ptr_a)
        assert registry.is_registered(ptr_b)
        assert not registry.is_registered(ptr_c)
        assert len(registry) == 1

        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert warnings, "expected a WARNING for the raising entry"
        assert any("RuntimeError" in r.message for r in warnings)
        assert any(f"{ptr_b:#x}" in r.message for r in warnings)

    def test_release_all_retains_only_failed_entries(self, monkeypatch, caplog):
        """Mixed success/failure at release_all: succeeding entries must be
        dropped and failing ones retained, so kernel-pinned storages stay
        alive but cleanly-released ones don't waste host memory.

        Internal-contract test: writes directly to ``registry._entries``
        because the public API (``pin_in_place``) keys on the allocator's
        actual storage pointers, which can't be controlled to make the
        fake cudart selectively fail by pointer. The deliberate access to
        the private dict is the cheapest way to drive the
        succeed-one / fail-one branch without coupling to allocation
        addresses; it does mean a future rename of ``_entries`` would
        require touching this test.
        """
        import logging

        good_ptr = 0xAAA0
        bad_ptr = 0xBBB0
        good_backing = torch.zeros(8, dtype=torch.uint8)
        bad_backing = torch.zeros(8, dtype=torch.uint8)

        registry = HostPinRegistry()
        registry._entries[good_ptr] = (8, good_backing)
        registry._entries[bad_ptr] = (8, bad_backing)

        class _SelectiveFail:
            def __init__(self) -> None:
                self.calls: list[int] = []

            def cudaHostUnregister(self, ptr):  # noqa: N802
                self.calls.append(int(ptr))
                return _FakeCudaError(1 if int(ptr) == bad_ptr else 0)

        selective = _SelectiveFail()
        monkeypatch.setattr(host_pinning, "_probe_cudart", lambda: selective)
        with caplog.at_level(logging.WARNING, logger=host_pinning.__name__):
            registry.release_all()

        assert sorted(selective.calls) == sorted([good_ptr, bad_ptr])
        assert not registry.is_registered(good_ptr)
        assert registry.is_registered(bad_ptr)
        assert len(registry) == 1
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert f"{bad_ptr:#x}" in warnings[0].message

    def test_pin_in_place_skips_already_pinned_tensor(self, fake_cudart):
        """A tensor already pinned by PyTorch's caching pinned allocator
        must short-circuit pin_in_place — passing one to cudaHostRegister
        would fail with cudaErrorHostMemoryAlreadyRegistered (712) and
        surface as a confusing RuntimeError."""
        registry = HostPinRegistry()
        tensor = MagicMock(spec=torch.Tensor)
        tensor.device = torch.device("cpu")
        tensor.is_meta = False
        tensor.numel.return_value = 16
        tensor.is_pinned.return_value = True

        result = registry.pin_in_place(tensor)

        assert result is tensor
        assert fake_cudart.register_calls == []
        assert len(registry) == 0

    def test_release_serializes_concurrent_calls_for_same_pointer(self, monkeypatch):
        """Two threads racing on ``release(same_ptr)`` must not both invoke
        ``cudaHostUnregister`` — the loser must see the membership check
        fail and return ``False`` cleanly. Without the lock held across the
        syscall, both threads would pass the membership check and the loser
        would call cudart with a pointer the kernel no longer tracks,
        producing a spurious ``cudaErrorHostMemoryNotRegistered`` warning.
        """
        import threading
        import time

        in_unregister = threading.Event()
        proceed_unregister = threading.Event()

        class _BlockingCudart:
            def __init__(self) -> None:
                self.calls: list[int] = []

            def cudaHostRegister(self, ptr, _size, _flags):  # noqa: N802
                return _FakeCudaError(0)

            def cudaHostUnregister(self, ptr):  # noqa: N802
                self.calls.append(int(ptr))
                in_unregister.set()
                # Block inside the syscall so the test can confirm thread B
                # cannot enter cudaHostUnregister while thread A is here.
                proceed_unregister.wait(timeout=2.0)
                return _FakeCudaError(0)

        cudart = _BlockingCudart()
        monkeypatch.setattr(host_pinning, "_probe_cudart", lambda: cudart)
        registry = HostPinRegistry()
        # Inject a single entry so both threads target the same pointer.
        ptr = 0xDEADBEEF
        registry._entries[ptr] = (16, torch.zeros(16, dtype=torch.uint8))

        results: dict[str, bool] = {}

        def _release(name: str) -> None:
            results[name] = registry.release(ptr)

        thread_a = threading.Thread(target=_release, args=("a",))
        thread_b = threading.Thread(target=_release, args=("b",))

        thread_a.start()
        assert in_unregister.wait(timeout=2.0), "thread A must reach cudaHostUnregister"

        thread_b.start()
        # Give thread B a chance to attempt — it must be blocked on the lock,
        # not progressing into cudaHostUnregister.
        time.sleep(0.05)
        assert len(cudart.calls) == 1, (
            "thread B must not have entered cudaHostUnregister while A still holds the registry lock"
        )

        proceed_unregister.set()
        thread_a.join(timeout=2.0)
        thread_b.join(timeout=2.0)

        # Exactly one cudaHostUnregister call total — A's. B saw the entry
        # already removed and returned False without calling the kernel.
        assert len(cudart.calls) == 1
        assert sum(1 for ok in results.values() if ok) == 1, "exactly one thread must report success"
        assert sum(1 for ok in results.values() if not ok) == 1, (
            "exactly one thread must report False (lost the race cleanly)"
        )
        assert not registry.is_registered(ptr)

    def test_pin_in_place_serializes_concurrent_calls_for_same_pointer(self, monkeypatch):
        """Symmetric to ``test_release_serializes_concurrent_calls_for_same_pointer``
        for the register side. Two threads racing on
        ``pin_in_place(tensors_with_same_storage)`` must result in exactly
        one ``cudaHostRegister`` call — without the lock held across the
        membership check + kernel call, both threads would pass the
        ``ptr not in self._entries`` check and double-register the same
        storage, producing a spurious ``cudaErrorHostMemoryAlreadyRegistered``.

        We have a guard test for the release side (the riskier op because
        double-unregister can free pages still in use by the kernel), but
        the symmetric register-side guard was missing — pinning the lock
        contract here prevents a future "narrow the lock to just the dict
        write" refactor from regressing it.
        """
        import threading
        import time

        in_register = threading.Event()
        proceed_register = threading.Event()

        class _BlockingCudart:
            def __init__(self) -> None:
                self.register_calls: list[int] = []

            def cudaHostRegister(self, ptr, _size, _flags):  # noqa: N802
                self.register_calls.append(int(ptr))
                in_register.set()
                # Block inside the syscall so the test can confirm thread B
                # cannot enter cudaHostRegister while thread A is here.
                proceed_register.wait(timeout=2.0)
                return _FakeCudaError(0)

            def cudaHostUnregister(self, ptr):  # noqa: N802
                return _FakeCudaError(0)

        cudart = _BlockingCudart()
        monkeypatch.setattr(host_pinning, "_probe_cudart", lambda: cudart)
        registry = HostPinRegistry()

        # Both threads pin the same underlying storage (a tensor + a view of it).
        # The dedup-by-data_ptr() contract means exactly one register call
        # should happen even if both threads pass the membership check
        # concurrently — but only if the lock is held across the syscall.
        base = torch.zeros(64, dtype=torch.uint8)
        view = base[16:48]  # shares storage with `base`
        assert base.untyped_storage().data_ptr() == view.untyped_storage().data_ptr(), (
            "test precondition: the view must share storage with base"
        )

        def _pin(t: torch.Tensor) -> None:
            registry.pin_in_place(t)

        thread_a = threading.Thread(target=_pin, args=(base,))
        thread_b = threading.Thread(target=_pin, args=(view,))

        thread_a.start()
        assert in_register.wait(timeout=2.0), "thread A must reach cudaHostRegister"

        thread_b.start()
        # Give thread B a chance to attempt — it must be blocked on the lock,
        # not progressing into cudaHostRegister.
        time.sleep(0.05)
        assert len(cudart.register_calls) == 1, (
            "thread B must not have entered cudaHostRegister while A still holds the registry lock"
        )

        proceed_register.set()
        thread_a.join(timeout=2.0)
        thread_b.join(timeout=2.0)

        # Exactly one cudaHostRegister call total — A's. B saw the entry
        # already present and skipped the kernel call.
        assert len(cudart.register_calls) == 1, (
            "double-register: lock did not serialize concurrent pin_in_place "
            "for the same storage pointer — both threads called cudaHostRegister"
        )
        assert len(registry) == 1
        assert registry.is_registered(base.untyped_storage().data_ptr())


class TestIsAvailable:
    def test_returns_false_when_cudart_missing(self, monkeypatch):
        monkeypatch.setattr(host_pinning, "_probe_cudart", lambda: None)
        assert host_pinning.is_available() is False

    def test_returns_true_when_cudart_present(self, monkeypatch):
        monkeypatch.setattr(host_pinning, "_probe_cudart", lambda: _FakeCudart())
        assert host_pinning.is_available() is True


class TestHostPinner:
    """Behavior of the unified :class:`HostPinner` dispatch."""

    def test_default_construction_has_no_registry(self):
        # Bare HostPinner() = torch dispatch path: no registry attached, so
        # pin() will fall through to tensor.pin_memory().
        pinner = HostPinner()
        assert pinner.registry is None

    def test_construction_with_registry_attaches_it(self):
        # HostPinner(registry) = host_register dispatch path: pin() routes
        # through the supplied registry's cudaHostRegister call.
        registry = HostPinRegistry()
        pinner = HostPinner(registry)
        assert pinner.registry is registry

    def test_pin_torch_mode_copies_into_pinned_memory(self, monkeypatch):
        # No real CUDA needed: the pinned allocation is recorded and served from pageable memory.
        requested = []
        empty_strided = torch.empty_strided

        def recording_empty_strided(*args, pin_memory=False, **kwargs):
            requested.append(pin_memory)
            return empty_strided(*args, **kwargs)

        monkeypatch.setattr(torch, "empty_strided", recording_empty_strided)
        tensor = torch.arange(16.0)

        result = HostPinner().pin(tensor)

        assert requested == [True]
        assert result is not tensor and torch.equal(result, tensor)

    def test_pin_torch_mode_raises_on_pinned_allocation_failure(self, monkeypatch):
        """torch-mode :meth:`pin` must raise when the pinned allocation
        fails (e.g. RLIMIT_MEMLOCK exhaustion) so callers that need
        strict semantics — like :class:`BenchmarkReplace`, which would
        otherwise record pageable transfer times into
        ``TensorStatistics.load_time_ms`` — can abort instead of
        contaminating downstream strategy data. Best-effort callers
        should use :meth:`try_pin`."""

        def failing_empty_strided(*args, **kwargs):
            raise RuntimeError("CUDA error: out of memory")

        monkeypatch.setattr(torch, "empty_strided", failing_empty_strided)

        with pytest.raises(RuntimeError, match="out of memory"):
            HostPinner().pin(torch.arange(16.0))

    def test_pin_host_register_mode_uses_registry_in_place(self, fake_cudart):
        registry = HostPinRegistry()
        pinner = HostPinner(registry)
        tensor = torch.zeros(32, dtype=torch.uint8)

        result = pinner.pin(tensor)

        assert result is tensor  # same object — pinned in place
        assert len(fake_cudart.register_calls) == 1
        assert len(registry) == 1

    def test_pin_skips_non_cpu_tensor(self, fake_cudart):
        pinner = HostPinner(HostPinRegistry())
        cuda_tensor = MagicMock(spec=torch.Tensor)
        cuda_tensor.device = torch.device("cuda:0")
        cuda_tensor.is_meta = False
        cuda_tensor.numel.return_value = 16

        result = pinner.pin(cuda_tensor)

        assert result is cuda_tensor
        assert fake_cudart.register_calls == []

    def test_pin_skips_meta_tensor(self, fake_cudart):
        pinner = HostPinner(HostPinRegistry())
        meta = torch.empty(8, dtype=torch.uint8, device="meta")

        result = pinner.pin(meta)

        assert result is meta
        assert fake_cudart.register_calls == []

    def test_pin_skips_already_pinned_tensor(self):
        # Use a mock so we don't depend on a real pinning path being available.
        pinner = HostPinner()
        tensor = MagicMock(spec=torch.Tensor)
        tensor.device = torch.device("cpu")
        tensor.is_meta = False
        tensor.numel.return_value = 16
        tensor.is_pinned.return_value = True

        result = pinner.pin(tensor)

        tensor.pin_memory.assert_not_called()
        assert result is tensor

    def test_release_all_releases_registry(self, fake_cudart):
        registry = HostPinRegistry()
        pinner = HostPinner(registry)
        tensors = [torch.zeros(n, dtype=torch.uint8) for n in (16, 32)]
        for t in tensors:
            pinner.pin(t)
        assert len(registry) == 2

        pinner.release_all()

        assert len(registry) == 0

    def test_release_all_torch_mode_is_noop(self):
        pinner = HostPinner()
        # Should not raise even though there's no registry to release.
        pinner.release_all()

    def test_is_pinned_torch_mode_delegates_to_tensor(self):
        """In torch mode, ``is_pinned`` reflects PyTorch's allocator state."""
        pinner = HostPinner()
        unpinned = MagicMock(spec=torch.Tensor)
        unpinned.is_pinned.return_value = False
        pinned = MagicMock(spec=torch.Tensor)
        pinned.is_pinned.return_value = True

        assert pinner.is_pinned(unpinned) is False
        assert pinner.is_pinned(pinned) is True

    def test_is_pinned_host_register_mode_consults_registry(self, fake_cudart):
        """In host_register mode, ``is_pinned`` returns True for tensors whose
        storage pointer the registry tracks — even though
        ``tensor.is_pinned()`` reports False (cudaHostRegister doesn't update
        PyTorch's pinned-allocator flag)."""
        registry = HostPinRegistry()
        pinner = HostPinner(registry)
        registered = torch.zeros(16, dtype=torch.uint8)
        unregistered = torch.zeros(16, dtype=torch.uint8)
        pinner.pin(registered)

        assert pinner.is_pinned(registered) is True
        assert pinner.is_pinned(unregistered) is False
        assert not registered.is_pinned()  # sanity: torch's flag was never set

    def test_is_pinned_returns_false_when_storage_ptr_unavailable(self):
        """``is_pinned`` must not raise on tensors whose storage can't yield a
        data_ptr (e.g. partially-constructed mocks)."""
        registry = HostPinRegistry()
        pinner = HostPinner(registry)
        broken = MagicMock(spec=torch.Tensor)
        broken.is_pinned.return_value = False
        broken.untyped_storage.side_effect = RuntimeError("no storage")

        assert pinner.is_pinned(broken) is False


def _is_mapped(addr: int) -> bool:
    with Path("/proc/self/maps").open() as f:
        return any(int(lo, 16) <= addr < int(hi, 16) for lo, hi in (line.split()[0].split("-") for line in f))


def _thp_mode() -> str:
    try:
        return Path("/sys/kernel/mm/transparent_hugepage/enabled").read_text().split("[")[1].split("]")[0]
    except (OSError, IndexError):
        return "never"


def _thp_fault_fallbacks() -> int:
    for line in Path("/proc/vmstat").read_text().splitlines():
        name, value = line.split()
        if name == "thp_fault_fallback":
            return int(value)
    return 0


_HUGE_PAGE = _huge_pages.THP_HOST.huge_page_bytes()
_needs_thp = pytest.mark.skipif(_HUGE_PAGE == 0, reason="kernel has no transparent huge page support")
_needs_small_thp = pytest.mark.skipif(
    _HUGE_PAGE == 0 or not hasattr(mmap, "MADV_HUGEPAGE"), reason="needs madvise and transparent huge pages"
)


def _vm_flags(addr: int) -> list[str]:
    """Return the ``VmFlags`` of the kernel mapping holding ``addr``, from ``/proc/self/smaps``."""
    inside = False
    for line in Path("/proc/self/smaps").read_text().splitlines():
        first = line.split()[0]
        if "-" in first and not first.endswith(":"):
            lo, hi = (int(x, 16) for x in first.split("-"))
            inside = lo <= addr < hi
        elif inside and first == "VmFlags:":
            return line.split()[1:]
    raise AssertionError(f"{addr:#x} is not mapped")


def test_thp_host_reads_the_huge_page_size_once_and_zero_without_thp(tmp_path):
    thp = tmp_path / "kernel/mm/transparent_hugepage"
    thp.mkdir(parents=True)
    (thp / "hpage_pmd_size").write_text("2097152\n")
    host = _huge_pages.ThpHost(sys_root=tmp_path)

    assert host.huge_page_bytes() == 2 << 20
    (thp / "hpage_pmd_size").write_text("4096\n")
    assert host.huge_page_bytes() == 2 << 20
    assert _huge_pages.ThpHost(sys_root=tmp_path / "missing").huge_page_bytes() == 0


def _advised_bytes(block: torch.Tensor, flag: str) -> int:
    """Bytes of ``block`` whose mapping carries ``flag`` in smaps ``VmFlags`` (``hg``: MADV_HUGEPAGE, ``nh``: NO)."""
    start, end = block.data_ptr(), block.data_ptr() + block.numel()
    total, lo, hi = 0, 0, 0
    with Path("/proc/self/smaps").open() as f:
        for line in f:
            field = line.split(maxsplit=1)[0]
            if ":" not in field:
                lo, hi = (int(x, 16) for x in field.split("-"))
            elif field == "VmFlags:" and flag in line.split()[1:]:
                total += max(0, min(hi, end) - max(lo, start))
    return total


_FAKE_HUGE_PAGE = 2 << 20
# Elements below which PyTorch runs an elementwise op on the calling thread (at::internal::GRAIN_SIZE).
_TORCH_PARALLEL_GRAIN = 32768


def _free_huge_pages() -> int:
    order = (_HUGE_PAGE // mmap.PAGESIZE).bit_length() - 1 if _HUGE_PAGE else 0
    blocks = 0
    for line in Path("/proc/buddyinfo").read_text().splitlines():
        for block_order, count in enumerate(line.split()[4:]):
            if block_order >= order:
                blocks += int(count) << (block_order - order)
    return blocks


@pytest.fixture
def huge_page_probe_found_gain(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_huge_pages, "_use_huge_pages", True)


class TestHostPinnerAllocate:
    """Pinned block allocation through :meth:`HostPinner.allocate`."""

    @_needs_thp
    @pytest.mark.usefixtures("huge_page_probe_found_gain")
    def test_host_register_registers_huge_page_aligned_zeroed_block(self, fake_cudart):
        nbytes = 3 * _HUGE_PAGE + 4096 + 7
        pinner = HostPinner(HostPinRegistry())

        block = pinner.allocate(nbytes)

        assert block.dtype == torch.uint8
        assert block.numel() == nbytes
        assert block.data_ptr() % _HUGE_PAGE == 0
        assert fake_cudart.register_calls == [(block.data_ptr(), nbytes, 1)]
        assert pinner.is_pinned(block)
        assert int(block.count_nonzero()) == 0

    @_needs_thp
    @pytest.mark.skipif(_thp_mode() == "never", reason="transparent huge pages disabled on this host")
    @pytest.mark.usefixtures("huge_page_probe_found_gain")
    def test_host_register_block_lands_on_huge_pages(self, fake_cudart):
        if _free_huge_pages() < 4:
            pytest.skip("too few free huge pages on this host")
        fallbacks = _thp_fault_fallbacks()
        block = HostPinner(HostPinRegistry()).allocate(4 * _HUGE_PAGE)
        block.fill_(1)  # the fake cudart does not fault pages in as cudaHostRegister does

        start = block.data_ptr()
        if _thp_fault_fallbacks() > fallbacks:
            pytest.skip("kernel fell back to small pages, e.g. on fragmented memory")
        assert _huge_pages.anon_huge_page_bytes(start, start + block.numel()) >= 2 * _HUGE_PAGE

    @_needs_thp
    def test_release_unmaps_huge_page_block(self, fake_cudart):
        pinner = HostPinner(HostPinRegistry())
        block = pinner.allocate(2 * _HUGE_PAGE)
        start = block.data_ptr()
        del block

        assert _is_mapped(start)  # the registry keeps the block alive until release
        pinner.release_all()
        assert not _is_mapped(start)

    @pytest.mark.parametrize("zeroed", [True, False])
    def test_host_register_block_below_huge_page_is_pinned_in_place(self, fake_cudart, zeroed):
        pinner = HostPinner(HostPinRegistry())

        block = pinner.allocate(4096, zeroed=zeroed)

        assert block.numel() == 4096
        assert fake_cudart.register_calls == [(block.untyped_storage().data_ptr(), 4096, 1)]
        if zeroed:
            assert int(block.count_nonzero()) == 0

    @pytest.mark.parametrize("mode", ["torch", "host_register", "disabled"])
    @pytest.mark.parametrize("zeroed", [False, True])
    def test_small_block_ignores_non_cpu_default_device(
        self, fake_cudart: _FakeCudart, fake_pinned_allocations: list[torch.Tensor], mode: str, zeroed: bool
    ) -> None:
        pinner = {
            "torch": HostPinner(),
            "host_register": HostPinner(HostPinRegistry()),
            "disabled": NoOpHostPinner(),
        }[mode]
        copied = fake_pinned_allocations
        try:
            with torch.device("meta"):
                block = pinner.allocate(4096, zeroed=zeroed)
            assert block.device.type == "cpu"
            assert block.dtype == torch.uint8 and block.numel() == 4096
            if zeroed:
                assert int(block.count_nonzero()) == 0
            if mode == "host_register":
                assert fake_cudart.register_calls == [(block.untyped_storage().data_ptr(), 4096, 1)]
            else:
                assert not fake_cudart.register_calls
            assert len(copied) == (1 if mode == "torch" else 0)
        finally:
            pinner.release_all()
        assert not fake_cudart.registered

    def test_torch_mode_pins_a_zeroed_copy(self, fake_pinned_allocations):
        nbytes = _HUGE_PAGE or 4096

        block = HostPinner().allocate(nbytes, zeroed=True)

        assert fake_pinned_allocations == [block]
        assert block.numel() == nbytes and int(block.count_nonzero()) == 0

    @_needs_thp
    def test_torch_mode_registers_blocks_and_copies_weights(self, fake_cudart, fake_pinned_allocations):
        pinner = make_host_pinner(True, "torch")

        block = pinner.allocate(2 * _HUGE_PAGE)
        weight = torch.ones(16)
        pinned_weight = pinner.pin(weight)

        assert pinner.registry is None  # weights are still pinned by copy, not in place
        assert fake_cudart.register_calls == [(block.data_ptr(), 2 * _HUGE_PAGE, 1), (pinned_weight.data_ptr(), 64, 1)]
        assert pinner.is_pinned(block)
        assert fake_pinned_allocations == []
        assert pinned_weight is not weight
        assert torch.equal(pinned_weight, weight)
        pinner.release_all()
        assert fake_cudart.unregister_calls == [block.data_ptr()]

    @_needs_thp
    @pytest.mark.parametrize("mode", ["torch", "host_register"])
    def test_release_unregisters_one_block(self, fake_cudart, mode):
        pinner = make_host_pinner(True, mode)
        kept, dropped = pinner.allocate(_HUGE_PAGE), pinner.allocate(_HUGE_PAGE)

        pinner.release(dropped)

        assert fake_cudart.registered == {kept.data_ptr()}
        assert not pinner.is_pinned(dropped)

    def test_torch_mode_without_cudart_pins_blocks_by_copy(self, monkeypatch, fake_pinned_allocations):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(host_pinning, "_probe_cudart", lambda: None)

        block = make_host_pinner(True, "torch").allocate(_HUGE_PAGE or 4096)

        assert fake_pinned_allocations == [block]

    def test_noop_pinner_returns_unpinned_zeroed_block(self, fake_cudart):
        block = NoOpHostPinner().allocate(4096, zeroed=True)

        assert block.numel() == 4096
        assert int(block.count_nonzero()) == 0
        assert fake_cudart.register_calls == []

    @pytest.mark.parametrize("mode", ["torch", "host_register"])
    def test_small_block_gets_its_own_zeroed_mapping(self, fake_cudart, mode):
        pinner = make_host_pinner(True, mode)
        nbytes = 3 * mmap.PAGESIZE + 7

        block = pinner.allocate(nbytes)
        start = block.data_ptr()

        assert start % mmap.PAGESIZE == 0
        assert fake_cudart.register_calls == [(start, nbytes, 1)]
        assert int(block.count_nonzero()) == 0
        del block
        pinner.release_all()
        assert not _is_mapped(start)


_GPU = torch.device("cuda", 0)
_ALL_CPUS = frozenset(range(8))
_GPU_LOCAL_CPUS = frozenset(range(4, 8))


class _WeightParameter(torch.nn.Parameter):
    """A ``Parameter`` subclass such as vLLM's ``ModelWeightParameter``."""


class _Marked(torch.Tensor):
    """A tensor subclass that keeps PyTorch's default ``__torch_function__`` and dispatch."""


class TestTorchModeRegisteredCopies:
    """With usable cudart, torch-mode :meth:`HostPinner.pin` copies into mappings of their own registered in place."""

    def test_copy_is_registered_at_its_exact_size(self, fake_cudart, fake_pinned_allocations):
        weight = torch.arange(300_003, dtype=torch.float32)

        pinned = make_host_pinner(True, "torch").pin(weight)

        assert fake_cudart.register_calls == [(pinned.data_ptr(), weight.numel() * 4, 1)]
        assert pinned.data_ptr() % mmap.PAGESIZE == 0
        assert fake_pinned_allocations == []
        assert torch.equal(pinned, weight)

    @_needs_small_thp
    def test_neighbouring_copies_of_whole_huge_pages_share_kernel_mappings(self, fake_cudart, thp_host):
        pinner = make_host_pinner(True, "torch")
        weight = torch.ones(2 * _FAKE_HUGE_PAGE, dtype=torch.uint8)
        maps = Path("/proc/self/maps")
        before = len(maps.read_text().splitlines())

        copies = [pinner.pin(weight) for _ in range(16)]

        assert len(maps.read_text().splitlines()) - before < len(copies)

    @_needs_small_thp
    def test_copy_ending_inside_a_huge_page_leaves_its_tail_to_base_pages(self, fake_cudart, thp_host):
        weight = torch.ones(_FAKE_HUGE_PAGE + _FAKE_HUGE_PAGE // 2, dtype=torch.uint8)

        pinned = make_host_pinner(True, "torch").pin(weight)

        assert "hg" in _vm_flags(pinned.data_ptr())
        assert "hg" not in _vm_flags(pinned.data_ptr() + weight.numel() - 1)

    def test_copy_keeps_strides(self, fake_cudart):
        weight = torch.arange(64.0).reshape(8, 8).t()

        pinned = make_host_pinner(True, "torch").pin(weight)

        assert torch.equal(pinned, weight) and pinned.stride() == weight.stride()

    @pytest.mark.parametrize(
        ("make", "pinned_type"),
        [
            (lambda: _WeightParameter(torch.ones(4), requires_grad=False), torch.Tensor),
            (lambda: torch.ones(4).as_subclass(_Marked), _Marked),
        ],
        ids=["parameter subclass", "plain subclass"],
    )
    def test_copy_has_the_type_pin_memory_would_return(self, fake_cudart, make, pinned_type):
        weight = make()

        pinned = make_host_pinner(True, "torch").pin(weight)

        assert type(pinned) is pinned_type and torch.equal(pinned, weight)

    def test_copy_is_unregistered_and_unmapped_when_its_last_tensor_dies(self, fake_cudart):
        pinner = make_host_pinner(True, "torch")
        pinned = pinner.pin(torch.ones(4096, dtype=torch.uint8))
        start = pinned.data_ptr()
        view = pinned[4:]

        del pinned
        pinner.release_all()
        assert fake_cudart.unregister_calls == []
        del view
        assert fake_cudart.unregister_calls == [start]
        assert not _is_mapped(start)

    def test_copy_is_not_unregistered_at_interpreter_exit(self, fake_cudart, monkeypatch):
        finalizers = []
        finalize = host_pinning.weakref.finalize

        def recording_finalize(*args):
            finalizers.append(finalize(*args))
            return finalizers[-1]

        monkeypatch.setattr(host_pinning.weakref, "finalize", recording_finalize)

        pinned = make_host_pinner(True, "torch").pin(torch.ones(16))

        assert [f.atexit for f in finalizers] == [False]
        del pinned

    def test_failed_unregister_keeps_the_mapping(self, fake_cudart, monkeypatch):
        monkeypatch.setattr(host_pinning, "_unregister_failed_mappings", [])
        fake_cudart.fail_on_unregister = True
        pinned = make_host_pinner(True, "torch").pin(torch.ones(4096, dtype=torch.uint8))
        start = pinned.data_ptr()

        del pinned

        assert fake_cudart.unregister_calls == [start]
        assert _is_mapped(start)

    def test_failed_register_raises(self, fake_cudart):
        fake_cudart.fail_on_register = True

        with pytest.raises(RuntimeError, match="cudaHostRegister"):
            make_host_pinner(True, "torch").pin(torch.ones(16))

    def test_copies_fall_back_to_pytorchs_pinned_memory_once_cudart_is_unusable(
        self, fake_cudart, fake_pinned_allocations, monkeypatch, caplog
    ):
        import logging

        host_pinning._warn_copies_use_pytorch_pinned_memory.cache_clear()
        pinner = make_host_pinner(True, "torch")
        monkeypatch.setattr(host_pinning, "_probe_cudart", lambda: None)

        with caplog.at_level(logging.WARNING, logger=host_pinning.__name__):
            copies = [pinner.pin(torch.ones(16)) for _ in range(2)]

        assert fake_cudart.register_calls == [] and len(fake_pinned_allocations) == 2
        assert all(torch.equal(c, torch.ones(16)) for c in copies)
        assert len([r for r in caplog.records if "copies now come from PyTorch's pinned memory" in r.message]) == 1

    def test_pinner_without_block_registry_copies_into_pytorchs_pinned_memory(
        self, fake_cudart, fake_pinned_allocations
    ):
        HostPinner().pin(torch.ones(16))

        assert fake_cudart.register_calls == []
        assert len(fake_pinned_allocations) == 1


class TestHostPinnerPlacement:
    """Host memory that a :class:`HostPinner` touches first lands on the GPU-local NUMA node of its device."""

    @pytest.fixture
    def masks_at_register(self, fake_cudart, fake_numa, monkeypatch) -> list[frozenset[int]]:
        """The calling thread's CPU mask at each ``cudaHostRegister``, which touches every page first."""
        masks: list[frozenset[int]] = []
        register = fake_cudart.cudaHostRegister

        def recording_register(ptr, size, flags):
            masks.append(fake_numa.mask)
            return register(ptr, size, flags)

        monkeypatch.setattr(fake_cudart, "cudaHostRegister", recording_register)
        return masks

    @pytest.mark.parametrize("mode", ["torch", "host_register"])
    @pytest.mark.parametrize("nbytes", [4096, _HUGE_PAGE or 8192])
    def test_allocate_registers_blocks_on_gpu_local_cpus(self, masks_at_register, fake_numa, mode, nbytes):
        pinner = make_host_pinner(True, mode, device=_GPU)

        pinner.allocate(nbytes)

        assert masks_at_register == [_GPU_LOCAL_CPUS]
        assert fake_numa.mask == _ALL_CPUS

    def test_pin_in_place_leaves_the_mask_alone(self, masks_at_register):
        """Pinning in place registers pages that are already resident, so there is nothing to place."""
        HostPinner(HostPinRegistry(), device=_GPU).pin(torch.zeros(64))

        assert masks_at_register == [_ALL_CPUS]

    def test_torch_mode_pin_allocates_on_gpu_local_cpus_and_copies_outside(self, fake_numa, monkeypatch):
        """Only the pinned allocation runs on the node's CPUs; threads that the copy starts keep the full mask."""
        events = []
        empty_strided, copy = torch.empty_strided, torch.Tensor.copy_

        def recording_empty_strided(*args, pin_memory=False, **kwargs):
            events.append(("alloc", fake_numa.mask))
            return empty_strided(*args, **kwargs)

        def recording_copy(dst, src, *args):
            events.append(("copy", fake_numa.mask))
            return copy(dst, src, *args)

        monkeypatch.setattr(torch, "empty_strided", recording_empty_strided)
        monkeypatch.setattr(torch.Tensor, "copy_", recording_copy)
        weight = torch.arange(64.0).reshape(8, 8).t()  # non-contiguous, so the copy must keep its strides

        pinned = HostPinner(device=_GPU).pin(weight)

        assert events == [("alloc", _GPU_LOCAL_CPUS), ("copy", _ALL_CPUS)]
        assert torch.equal(pinned, weight) and pinned.stride() == weight.stride()

    @pytest.mark.parametrize(
        ("make", "pinned_type"),
        [
            (lambda: _WeightParameter(torch.ones(4), requires_grad=False), torch.Tensor),
            (lambda: torch.ones(4).as_subclass(_Marked), _Marked),
        ],
        ids=["parameter subclass", "plain subclass"],
    )
    def test_torch_mode_places_subclasses_without_their_own_dispatch(self, fake_numa, monkeypatch, make, pinned_type):
        """Such subclasses hold plain strided bytes, so they take the placed copy and get ``pin_memory()``'s type."""
        masks = []
        empty_strided = torch.empty_strided

        def recording_empty_strided(*args, pin_memory=False, **kwargs):
            masks.append(fake_numa.mask)
            return empty_strided(*args, **kwargs)

        monkeypatch.setattr(torch, "empty_strided", recording_empty_strided)
        weight = make()

        pinned = HostPinner(device=_GPU).pin(weight)

        assert masks == [_GPU_LOCAL_CPUS]
        assert type(pinned) is pinned_type and torch.equal(pinned, weight)

    def test_torch_mode_registered_copy_registers_on_gpu_local_cpus_and_copies_outside(
        self, masks_at_register, fake_numa, monkeypatch
    ):
        copy_masks = []
        copy = torch.Tensor.copy_
        monkeypatch.setattr(torch.Tensor, "copy_", lambda dst, src: copy_masks.append(fake_numa.mask) or copy(dst, src))

        make_host_pinner(True, "torch", device=_GPU).pin(torch.ones(64))

        assert masks_at_register == [_GPU_LOCAL_CPUS]
        assert copy_masks == [_ALL_CPUS]

    @pytest.mark.parametrize(
        ("make", "kind"),
        [
            (
                lambda: TwoTensor(torch.ones(4), torch.ones(4)),
                "TwoTensor, a tensor subclass with its own __torch_dispatch__",
            ),
            (lambda: torch.eye(4).to_sparse(), "a torch.sparse_coo tensor"),
            (lambda: torch.quantize_per_tensor(torch.ones(4), 0.1, 0, torch.quint8), "a quantized tensor"),
        ],
        ids=["wrapper subclass", "sparse", "quantized"],
    )
    def test_torch_mode_rejects_tensors_a_strided_copy_cannot_hold(self, fake_numa, make, kind):
        with pytest.raises(
            TypeError, match=re.escape(f"pinned_memory_mode='torch' pins strided tensors only, not {kind}")
        ):
            HostPinner(device=_GPU).pin(make())

    def test_pinner_without_device_leaves_the_mask_alone(self, masks_at_register):
        HostPinner(HostPinRegistry()).allocate(4096)

        assert masks_at_register == [_ALL_CPUS]

    def test_make_host_pinner_keeps_the_device(self, fake_cudart):
        assert make_host_pinner(True, "host_register", device=_GPU).device == _GPU
        assert make_host_pinner(True, "torch", device=_GPU).device == _GPU
        assert make_host_pinner(False, "host_register", device=_GPU).device is None

    def test_host_memory_by_node_counts_registered_blocks(self, fake_cudart, fake_numa):
        pinner = HostPinner(HostPinRegistry(), device=_GPU)
        block = pinner.allocate(4 * mmap.PAGESIZE)
        start = block.data_ptr()
        fake_numa.map_pages(start, start + 4 * mmap.PAGESIZE, {0: 1, 1: 3}, page_kib=mmap.PAGESIZE // 1024)

        assert pinner.host_memory_by_node() == {0: mmap.PAGESIZE, 1: 3 * mmap.PAGESIZE}

    def test_host_memory_by_node_is_empty_without_a_registry(self, fake_numa):
        assert HostPinner(device=_GPU).host_memory_by_node() == {}

    @_needs_thp
    @pytest.mark.skipif(not Path("/proc/self/numa_maps").exists(), reason="kernel has no NUMA support")
    def test_host_memory_by_node_counts_a_partial_huge_page_tail(self, fake_cudart, monkeypatch):
        """The tail past the last whole huge page counts in full, apart from the block's untouched padding."""
        monkeypatch.setattr(_numa, "NUMA_HOST", _numa.NumaHost())
        pinner = HostPinner(HostPinRegistry())
        nbytes = _HUGE_PAGE + 5 * mmap.PAGESIZE + 3
        block = pinner.allocate(nbytes)
        block.fill_(1)  # the fake cudart does not fault pages in as cudaHostRegister does

        assert sum(pinner.host_memory_by_node().values()) == nbytes


_SMALL_CHUNK_SECONDS = 0.01


class _FakeThpHost:
    thp_sysfs = Path("/sys/kernel/mm/transparent_hugepage")

    def __init__(self) -> None:
        self.huge_page = _FAKE_HUGE_PAGE
        self.enabled: str | None = "madvise"
        self.defrag: str | None = "madvise"
        self.disabled = False

    def huge_page_bytes(self) -> int:
        return self.huge_page

    def setting(self, name: str) -> str | None:
        return {"enabled": self.enabled, "defrag": self.defrag}[name]

    def disabled_for_process(self) -> bool:
        return self.disabled


@pytest.fixture
def thp_host(huge_page_probe_found_gain: None, monkeypatch: pytest.MonkeyPatch) -> _FakeThpHost:
    host = _FakeThpHost()
    monkeypatch.setattr(_huge_pages, "THP_HOST", host)
    monkeypatch.setattr(_huge_pages, "_HUGE_PAGE_CHUNK_BYTES", _FAKE_HUGE_PAGE)
    monkeypatch.setattr(_huge_pages, "_small_page_chunk_seconds", lambda: _SMALL_CHUNK_SECONDS)
    monkeypatch.setattr(_huge_pages, "anon_huge_page_bytes", lambda start, end: end - start)
    return host


def _slow_after(monkeypatch: pytest.MonkeyPatch, fast_chunks: int) -> None:
    fault_chunk, calls = _huge_pages._fault_chunk, [0]  # noqa: SLF001

    def timed(block: torch.Tensor, start: int, end: int) -> float:
        fault_chunk(block, start, end)
        calls[0] += 1
        return 1.0 if calls[0] > fast_chunks else 0.0

    monkeypatch.setattr(_huge_pages, "_fault_chunk", timed)


def _chunks_take(monkeypatch: pytest.MonkeyPatch, *seconds: float) -> None:
    fault_chunk, calls = _huge_pages._fault_chunk, [0]  # noqa: SLF001

    def timed(block: torch.Tensor, start: int, end: int) -> float:
        fault_chunk(block, start, end)
        calls[0] += 1
        return seconds[(calls[0] - 1) % len(seconds)]

    monkeypatch.setattr(_huge_pages, "_fault_chunk", timed)


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


@_needs_thp
class TestHugePageGuard:
    def test_advises_whole_block_while_chunks_fault_fast(self, fake_cudart, thp_host, caplog):
        with caplog.at_level(logging.WARNING, logger=_huge_pages.__name__):
            block = HostPinner(HostPinRegistry()).allocate(4 * _FAKE_HUGE_PAGE)

        assert _advised_bytes(block, "hg") == 4 * _FAKE_HUGE_PAGE
        assert _advised_bytes(block, "nh") == 0
        assert _warnings(caplog) == []

    def test_slow_chunk_stops_huge_pages_for_the_rest_of_the_block_and_later_ones(
        self, fake_cudart, thp_host, monkeypatch, caplog
    ):
        _slow_after(monkeypatch, 1)
        pinner = HostPinner(HostPinRegistry())

        with caplog.at_level(logging.WARNING, logger=_huge_pages.__name__):
            block = pinner.allocate(6 * _FAKE_HUGE_PAGE)
            later = pinner.allocate(2 * _FAKE_HUGE_PAGE)

        assert _advised_bytes(block, "hg") == 2 * _FAKE_HUGE_PAGE
        assert _advised_bytes(block, "nh") == 4 * _FAKE_HUGE_PAGE
        assert int(block.count_nonzero()) == 0
        assert _advised_bytes(later, "nh") == 2 * _FAKE_HUGE_PAGE
        [warning] = _warnings(caplog)
        assert "cost over 3 times" in warning
        assert "compact_memory" in warning

    def test_chunks_costing_more_than_three_times_small_pages_stop_once_the_slack_is_spent(
        self, fake_cudart, thp_host, monkeypatch, caplog
    ):
        _chunks_take(monkeypatch, 6 * _SMALL_CHUNK_SECONDS)
        pinner = HostPinner(HostPinRegistry())

        with caplog.at_level(logging.WARNING, logger=_huge_pages.__name__):
            first = pinner.allocate(8 * _FAKE_HUGE_PAGE)
            second = pinner.allocate(8 * _FAKE_HUGE_PAGE)

        assert _advised_bytes(first, "hg") == 8 * _FAKE_HUGE_PAGE
        assert _advised_bytes(second, "hg") == 3 * _FAKE_HUGE_PAGE
        assert _advised_bytes(second, "nh") == 5 * _FAKE_HUGE_PAGE
        assert len(_warnings(caplog)) == 1

    def test_bursts_within_three_times_small_pages_keep_huge_pages(self, fake_cudart, thp_host, monkeypatch, caplog):
        _chunks_take(monkeypatch, 0.0, 3 * _SMALL_CHUNK_SECONDS, 0.0, 0.0)
        monkeypatch.setattr(_huge_pages, "anon_huge_page_bytes", lambda start, end: end - start)
        pinner = HostPinner(HostPinRegistry())

        with caplog.at_level(logging.WARNING, logger=_huge_pages.__name__):
            blocks = [pinner.allocate(8 * _FAKE_HUGE_PAGE) for _ in range(4)]

        assert all(_advised_bytes(block, "hg") == 8 * _FAKE_HUGE_PAGE for block in blocks)
        assert _warnings(caplog) == []

    def test_measures_the_small_page_baseline_once_per_pinner(self, fake_cudart, thp_host, monkeypatch):
        calls: list[None] = []
        monkeypatch.setattr(
            _huge_pages, "_small_page_chunk_seconds", lambda: calls.append(None) or _SMALL_CHUNK_SECONDS
        )
        pinner, other = HostPinner(HostPinRegistry()), make_host_pinner(True, "torch")

        pinner.allocate(2 * _FAKE_HUGE_PAGE)
        pinner.allocate(2 * _FAKE_HUGE_PAGE)
        other.pin(torch.ones(2 * _FAKE_HUGE_PAGE, dtype=torch.uint8))

        assert len(calls) == 2

    def test_slow_one_chunk_copy_stops_later_copies(self, fake_cudart, thp_host, monkeypatch, caplog):
        _slow_after(monkeypatch, 0)
        pinner = make_host_pinner(True, "torch")
        weight = torch.ones(_FAKE_HUGE_PAGE, dtype=torch.uint8)

        with caplog.at_level(logging.WARNING, logger=_huge_pages.__name__):
            first, second = pinner.pin(weight), pinner.pin(weight)

        assert _advised_bytes(first, "hg") == _FAKE_HUGE_PAGE
        assert _advised_bytes(second, "nh") == _FAKE_HUGE_PAGE
        [warning] = _warnings(caplog)
        assert "faulting 1.00 s onto huge pages cost over 3 times" in warning

    def test_torch_mode_copy_stops_at_a_slow_chunk(self, fake_cudart, thp_host, monkeypatch, caplog):
        _slow_after(monkeypatch, 1)
        weight = torch.ones(6 * _FAKE_HUGE_PAGE, dtype=torch.uint8)

        with caplog.at_level(logging.WARNING, logger=_huge_pages.__name__):
            copy = make_host_pinner(True, "torch").pin(weight)

        assert _advised_bytes(copy, "hg") == 2 * _FAKE_HUGE_PAGE
        assert _advised_bytes(copy, "nh") == 4 * _FAKE_HUGE_PAGE
        assert torch.equal(copy, weight)
        [warning] = _warnings(caplog)
        assert "compact_memory" in warning

    def test_diagnostics_log_each_host_block_with_its_huge_page_share(self, fake_cudart, thp_host, monkeypatch, caplog):
        ensure_diagnostics_visible()
        monkeypatch.setattr(_huge_pages, "anon_huge_page_bytes", lambda start, end: (end - start) // 2)
        _slow_after(monkeypatch, 5)
        nbytes = 8 * _FAKE_HUGE_PAGE

        with caplog.at_level(logging.INFO, logger=get_diagnostics_logger().name):
            block = HostPinner(HostPinRegistry()).allocate(nbytes)

        [line] = [message for message in caplog.messages if message.startswith("Host block")]
        assert line.startswith(
            f"Host block at {block.data_ptr():#x}: 8 of 16 MiB on 2 MiB pages (50%); 12 MiB advised, defrag=madvise"
        )
        assert line.endswith(
            "cost over 3 times the 0.06 s small pages would, so the kernel was compacting fragmented host memory"
        )

    def test_diagnostics_skip_mappings_that_are_not_host_blocks(self, fake_cudart, thp_host, caplog):
        ensure_diagnostics_visible()

        with caplog.at_level(logging.INFO, logger=get_diagnostics_logger().name):
            _mapping, view, _reason = _huge_pages.map_block(4 * _FAKE_HUGE_PAGE, report=False)

        assert len(view) == 4 * _FAKE_HUGE_PAGE
        assert [message for message in caplog.messages if message.startswith("Host block")] == []

    def test_diagnostics_off_log_nothing_at_info_and_read_smaps_for_the_first_block_only(
        self, fake_cudart, thp_host, monkeypatch, caplog
    ):
        scans: list[int] = []
        monkeypatch.setattr(_huge_pages, "anon_huge_page_bytes", lambda start, end: scans.append(start) or end - start)
        pinner = HostPinner(HostPinRegistry())

        with caplog.at_level(logging.INFO, logger="flextensor"):
            make_host_pinner(True, "torch").pin(torch.ones(2 * _FAKE_HUGE_PAGE, dtype=torch.uint8))
            first = pinner.allocate(2 * _FAKE_HUGE_PAGE)
            pinner.allocate(2 * _FAKE_HUGE_PAGE)

        assert [message for message in caplog.messages if message.startswith("Host block")] == []
        assert scans == [first.data_ptr()]

    def test_huge_page_faults_run_on_gpu_local_cpus(self, fake_cudart, thp_host, fake_numa, monkeypatch):
        masks: list[frozenset[int]] = []
        fault_chunk = _huge_pages._fault_chunk  # noqa: SLF001

        def recording_fault(block, start, end):
            masks.append(fake_numa.mask)
            return fault_chunk(block, start, end)

        monkeypatch.setattr(_huge_pages, "_fault_chunk", recording_fault)

        block = HostPinner(HostPinRegistry(), device=_GPU).allocate(4 * _FAKE_HUGE_PAGE)

        assert _advised_bytes(block, "hg") == 4 * _FAKE_HUGE_PAGE
        assert masks and set(masks) == {_GPU_LOCAL_CPUS}
        assert fake_numa.mask == _ALL_CPUS

    def test_whole_block_faults_stay_below_the_parallel_grain(self, fake_cudart, thp_host, monkeypatch):
        chunk = 64 << 20
        monkeypatch.setattr(_huge_pages, "_HUGE_PAGE_CHUNK_BYTES", chunk)
        nbytes = 2 * chunk + _FAKE_HUGE_PAGE
        filled: list[int] = []
        fill = torch.Tensor.fill_

        def recording_fill(tensor, value):
            filled.append(tensor.numel())
            return fill(tensor, value)

        monkeypatch.setattr(torch.Tensor, "fill_", recording_fill)

        block = HostPinner(HostPinRegistry()).allocate(nbytes)

        assert _advised_bytes(block, "hg") == nbytes
        assert sum(filled) == nbytes // mmap.PAGESIZE
        assert max(filled) <= chunk // mmap.PAGESIZE < _TORCH_PARALLEL_GRAIN

    def test_first_block_found_on_huge_pages_does_not_warn(self, fake_cudart, thp_host, monkeypatch, caplog):
        monkeypatch.setattr(_huge_pages, "anon_huge_page_bytes", lambda start, end: end - start)

        with caplog.at_level(logging.WARNING, logger=_huge_pages.__name__):
            HostPinner(HostPinRegistry()).allocate(2 * _FAKE_HUGE_PAGE)

        assert _warnings(caplog) == []

    def test_fast_fallback_to_small_pages_warns_and_keeps_advising_later_blocks(
        self, fake_cudart, thp_host, monkeypatch, caplog
    ):
        monkeypatch.setattr(_huge_pages, "anon_huge_page_bytes", lambda _start, _end: 0)
        pinner = HostPinner(HostPinRegistry())

        with caplog.at_level(logging.WARNING, logger=_huge_pages.__name__):
            pinner.allocate(4 * _FAKE_HUGE_PAGE)
            later = pinner.allocate(2 * _FAKE_HUGE_PAGE)

        assert _advised_bytes(later, "hg") == 2 * _FAKE_HUGE_PAGE
        [warning] = _warnings(caplog)
        assert "only 0 of the 8 MiB advised for huge pages got them" in warning
        assert "stays on small pages from here on" not in warning

    def test_slow_chunk_after_a_fast_fallback_still_stops_huge_pages(self, fake_cudart, thp_host, monkeypatch, caplog):
        monkeypatch.setattr(_huge_pages, "anon_huge_page_bytes", lambda _start, _end: 0)
        _slow_after(monkeypatch, 2)
        pinner = HostPinner(HostPinRegistry())

        with caplog.at_level(logging.WARNING, logger=_huge_pages.__name__):
            pinner.allocate(2 * _FAKE_HUGE_PAGE)
            slow = pinner.allocate(2 * _FAKE_HUGE_PAGE)
            later = pinner.allocate(2 * _FAKE_HUGE_PAGE)

        assert _advised_bytes(slow, "hg") == _FAKE_HUGE_PAGE
        assert _advised_bytes(later, "nh") == 2 * _FAKE_HUGE_PAGE
        fallback, stop = _warnings(caplog)
        assert "fell back to small pages" in fallback
        assert "stays on small pages from here on" in stop

    def test_checks_huge_page_backing_once_per_pinner(self, fake_cudart, thp_host, monkeypatch):
        scans: list[int] = []
        monkeypatch.setattr(_huge_pages, "anon_huge_page_bytes", lambda start, end: scans.append(start) or end - start)
        pinner = HostPinner(HostPinRegistry())

        for _ in range(5):
            pinner.allocate(2 * _FAKE_HUGE_PAGE)
        HostPinner(HostPinRegistry()).allocate(2 * _FAKE_HUGE_PAGE)

        assert len(scans) == 2

    def test_warns_once_per_pinner(self, fake_cudart, thp_host, monkeypatch, caplog):
        _slow_after(monkeypatch, 0)
        first, second = HostPinner(HostPinRegistry()), HostPinner(HostPinRegistry())

        with caplog.at_level(logging.WARNING, logger=_huge_pages.__name__):
            first.allocate(2 * _FAKE_HUGE_PAGE)
            first.allocate(2 * _FAKE_HUGE_PAGE)
            second.allocate(2 * _FAKE_HUGE_PAGE)

        assert len(_warnings(caplog)) == 2


_SMALL_PAGE_MS = 128.0  # a 1 GiB probe copy at 8.4 GB/s


@dataclass
class _FakeProbe:
    huge_ms: list[float]
    huge_share: float = 1.0
    error: Exception | None = None
    timed: list[torch.device] = field(default_factory=list)

    def measure(self, device: torch.device) -> tuple[list[float], list[float], float]:
        self.timed.append(device)
        if self.error is not None:
            raise self.error
        return [_SMALL_PAGE_MS] * len(self.huge_ms), self.huge_ms, self.huge_share


@pytest.fixture
def probe(thp_host: _FakeThpHost, monkeypatch: pytest.MonkeyPatch) -> _FakeProbe:
    """Undo conftest's decision so the probe runs, on fake copy times."""
    monkeypatch.setattr(_huge_pages, "_use_huge_pages", None)
    fake = _FakeProbe(huge_ms=[_SMALL_PAGE_MS] * 5)
    monkeypatch.setattr(_huge_pages, "_measure", fake.measure)
    return fake


def _probe_finding(caplog: pytest.LogCaptureFixture) -> str:
    [finding] = [m for m in caplog.messages if m.startswith("Huge-page probe: ")]
    return finding


def _map_block_and_copy(device: torch.device | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    block = HostPinner(HostPinRegistry(), device=device).allocate(4 * _FAKE_HUGE_PAGE)
    copy = make_host_pinner(True, "torch").pin(torch.ones(4 * _FAKE_HUGE_PAGE, dtype=torch.uint8))
    return block, copy


@_needs_thp
class TestHugePageProbe:
    def test_gain_puts_blocks_and_copies_on_huge_pages(self, fake_cudart, probe, caplog):
        probe.huge_ms = [_SMALL_PAGE_MS / 1.5] * 5
        ensure_diagnostics_visible()

        with caplog.at_level(logging.INFO, logger="flextensor"):
            block, copy = _map_block_and_copy(_GPU)

        assert block.data_ptr() % _FAKE_HUGE_PAGE == 0
        assert _advised_bytes(block, "hg") == _advised_bytes(copy, "hg") == 4 * _FAKE_HUGE_PAGE
        assert probe.timed == [_GPU]
        assert _probe_finding(caplog).startswith(
            f"Huge-page probe: host memory uses huge pages: copies to {_GPU} ran at 12.58 GB/s from a buffer 100% on "
            "huge pages and 8.39 GB/s from small pages"
        )

    @pytest.mark.parametrize(
        ("huge_ms", "huge_share"),
        [
            pytest.param([_SMALL_PAGE_MS] * 5, 1.0, id="no-gain"),
            pytest.param([_SMALL_PAGE_MS / 1.08] * 5, 1.0, id="gain-within-noise"),
            pytest.param([_SMALL_PAGE_MS / 1.5] * 4 + [_SMALL_PAGE_MS * 1.01], 1.0, id="one-round-without-gain"),
        ],
    )
    def test_no_gain_beyond_noise_keeps_blocks_and_copies_on_small_pages(
        self, fake_cudart, probe, caplog, huge_ms, huge_share
    ):
        probe.huge_ms, probe.huge_share = huge_ms, huge_share

        with caplog.at_level(logging.WARNING, logger="flextensor"):
            block, copy = _map_block_and_copy(_GPU)

        assert _advised_bytes(block, "hg") == _advised_bytes(copy, "hg") == 0
        assert _advised_bytes(block, "nh") == _advised_bytes(copy, "nh") == 4 * _FAKE_HUGE_PAGE
        assert int(block.count_nonzero()) == 0
        assert _warnings(caplog) == []

    def test_gain_from_a_partly_fragmented_probe_buffer_still_uses_huge_pages(self, fake_cudart, probe, caplog):
        probe.huge_ms, probe.huge_share = [_SMALL_PAGE_MS / 1.3] * 5, 0.5

        with caplog.at_level(logging.WARNING, logger="flextensor"):
            block, copy = _map_block_and_copy(_GPU)

        assert _advised_bytes(block, "hg") == _advised_bytes(copy, "hg") == 4 * _FAKE_HUGE_PAGE
        assert _warnings(caplog) == []

    def test_no_gain_from_a_fragmented_probe_buffer_keeps_small_pages_and_warns_with_the_fix(
        self, fake_cudart, probe, caplog
    ):
        probe.huge_share = 0.5

        with caplog.at_level(logging.WARNING, logger="flextensor"):
            block, copy = _map_block_and_copy(_GPU)

        assert _advised_bytes(block, "hg") == _advised_bytes(copy, "hg") == 0
        [warning] = _warnings(caplog)
        assert "only 50% of the huge-page probe's buffer got huge pages" in warning
        assert "compact_memory" in warning

    def test_one_probe_decides_for_every_pinner_and_gpu(self, fake_cudart, probe):
        probe.huge_ms = [_SMALL_PAGE_MS / 1.5] * 5
        other_gpu = torch.device("cuda", 1)

        first, _ = _map_block_and_copy(_GPU)
        second, _ = _map_block_and_copy(other_gpu)

        assert probe.timed == [_GPU]
        assert _advised_bytes(first, "hg") == _advised_bytes(second, "hg") == 4 * _FAKE_HUGE_PAGE

    def test_mappings_below_a_huge_page_do_not_probe(self, fake_cudart, probe):
        HostPinner(HostPinRegistry()).allocate(_FAKE_HUGE_PAGE - 1)

        assert probe.timed == []
        assert _huge_pages._use_huge_pages is None  # noqa: SLF001

    @pytest.mark.parametrize(
        "error",
        [RuntimeError("CUDA out of memory"), OSError(12, "Cannot allocate memory")],
        ids=["cuda-out-of-memory", "mmap-out-of-memory"],
    )
    def test_failed_timing_keeps_small_pages_and_names_the_error(self, fake_cudart, probe, caplog, error):
        probe.error = error
        ensure_diagnostics_visible()

        with caplog.at_level(logging.INFO, logger="flextensor"):
            block, _ = _map_block_and_copy(_GPU)

        assert _advised_bytes(block, "hg") == 0
        assert _probe_finding(caplog) == (
            f"Huge-page probe: host memory stays on small pages because timing copies failed: {error}"
        )

    @pytest.mark.parametrize(
        ("host", "reason"),
        [
            pytest.param({"enabled": "never"}, "transparent_hugepage/enabled is 'never'", id="thp-off"),
            pytest.param({"disabled": True}, "prctl(PR_SET_THP_DISABLE)", id="thp-off-for-process"),
            pytest.param({"cuda": False}, "without CUDA", id="no-cuda"),
        ],
    )
    def test_host_that_cannot_gain_keeps_small_pages_without_timing_or_warning(
        self, fake_cudart, probe, thp_host, monkeypatch, caplog, host, reason
    ):
        if host.get("cuda") is False:
            monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        for name, value in host.items():
            if name != "cuda":
                setattr(thp_host, name, value)
        nbytes = max(4 * _FAKE_HUGE_PAGE, thp_host.huge_page)
        ensure_diagnostics_visible()

        with caplog.at_level(logging.INFO, logger="flextensor"):
            block = HostPinner(HostPinRegistry(), device=_GPU).allocate(nbytes)

        assert _advised_bytes(block, "hg") == 0
        assert _advised_bytes(block, "nh") == nbytes
        assert fake_cudart.register_calls == [(block.data_ptr(), nbytes, 1)]
        assert probe.timed == []
        assert _warnings(caplog) == []
        assert reason in _probe_finding(caplog)


class TestMakeHostPinner:
    """Behavior of the :func:`make_host_pinner` factory."""

    def test_pinned_memory_false_returns_noop(self, fake_cudart):
        # pinned_memory=False short-circuits to NoOpHostPinner regardless of
        # the requested mode.
        pinner = make_host_pinner(pinned_memory=False, mode="host_register")
        assert isinstance(pinner, NoOpHostPinner)
        assert pinner.registry is None

    def test_pinned_memory_false_returns_noop_pinner(self):
        """``pinned_memory=False`` must return a pinner whose ``pin`` is a
        no-op. The previous behavior returned a torch-mode
        :class:`HostPinner` whose ``pin`` still called
        :meth:`torch.Tensor.pin_memory`, silently violating the user's
        opt-out at every call site (e.g. RawBlockController)."""
        pinner = make_host_pinner(pinned_memory=False, mode="torch")
        tensor = MagicMock(spec=torch.Tensor)
        tensor.device = torch.device("cpu")
        tensor.is_meta = False
        tensor.numel.return_value = 16
        tensor.is_pinned.return_value = False

        assert pinner.pin(tensor) is tensor
        tensor.pin_memory.assert_not_called()

    @pytest.mark.parametrize("mode", ["torch", "host_register"])
    def test_pinned_memory_false_does_not_warn(self, fake_cudart, caplog, mode):
        """``pinned_memory=False`` is the master switch and ``mode`` is ignored.
        Since ``host_register`` is the default mode, the factory can't tell it
        from an explicit override, so it must not log at INFO or above for
        either mode (only a DEBUG record is emitted)."""
        import logging

        with caplog.at_level(logging.INFO, logger=host_pinning.__name__):
            make_host_pinner(pinned_memory=False, mode=mode)

        assert not any(r.levelno >= logging.INFO for r in caplog.records)

    def test_torch_mode_returns_bare_host_pinner(self, monkeypatch):
        # Patch cuda.is_available so we don't trip the no-CUDA WARNING on
        # CPU-only CI; this test only cares about the returned pinner.
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        pinner = make_host_pinner(pinned_memory=True, mode="torch")
        # No registry → dispatches via tensor.pin_memory() (the torch path).
        assert pinner.registry is None
        assert not isinstance(pinner, NoOpHostPinner)

    def test_host_register_returns_fresh_registry_per_call(self, fake_cudart):
        """``make_host_pinner`` must construct an independent
        :class:`HostPinRegistry` on every call. Sharing a registry across
        managers would allow a child / second manager's ``release_all`` to
        free pointers the first manager still owns — a kernel-level
        use-after-unregister hazard described in the module docstring's
        fork/multiprocessing contract."""
        p1 = make_host_pinner(pinned_memory=True, mode="host_register")
        p2 = make_host_pinner(pinned_memory=True, mode="host_register")

        assert p1.registry is not None and p2.registry is not None
        assert p1.registry is not p2.registry, (
            "make_host_pinner must not return a shared registry — each call owns its own pin lifecycle"
        )

    def test_torch_mode_raises_when_cuda_unavailable(self, monkeypatch):
        """``pinned_memory=True`` on a host without CUDA is a misconfiguration:
        offloading has no purpose without a GPU, and silently degrading to
        pageable transfers would mask the misconfiguration as a perf
        regression. The factory raises so the operator must explicitly opt
        out via ``pinned_memory=False``."""
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

        with pytest.raises(RuntimeError, match="pinned_memory=True requires a CUDA host"):
            make_host_pinner(pinned_memory=True, mode="torch")

    def test_torch_mode_does_not_warn_when_cuda_available(self, monkeypatch, caplog):
        """The no-CUDA WARNING must not fire on a CUDA-enabled host —
        otherwise every production startup would emit a spurious warning."""
        import logging

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

        with caplog.at_level(logging.WARNING, logger=host_pinning.__name__):
            make_host_pinner(pinned_memory=True, mode="torch")

        assert not any(r.levelno >= logging.WARNING for r in caplog.records)

    def test_host_register_mode_when_available(self, fake_cudart):
        # cudart usable → host_register path: HostPinner with a fresh registry.
        pinner = make_host_pinner(pinned_memory=True, mode="host_register")
        assert isinstance(pinner.registry, HostPinRegistry)
        assert not isinstance(pinner, NoOpHostPinner)

    def test_host_register_on_cpu_only_host_raises(self, monkeypatch):
        """``mode='host_register'`` on a CPU-only host hits the same no-CUDA
        gate as ``mode='torch'`` — neither can pin without a GPU. The factory
        raises rather than silently degrading."""
        monkeypatch.setattr(host_pinning, "_probe_cudart", lambda: None)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

        with pytest.raises(RuntimeError, match="pinned_memory=True requires a CUDA host"):
            make_host_pinner(pinned_memory=True, mode="host_register")

    def test_host_register_fallback_reports_cudart_raised(self, monkeypatch, caplog):
        """When ``torch.cuda.cudart()`` raises (e.g. broken CUDA build), the
        fallback warning must surface the concrete exception **and attach the
        traceback via ``exc_info``**, not just a generic "libcudart could not
        be loaded" message.

        Drives the real :func:`_probe_cudart` / :func:`_host_register_unavailability_reason`
        path end-to-end so the test exercises the actual probe-failure capture
        ``make_host_pinner`` consumes.
        """
        import logging

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

        def boom():
            raise RuntimeError("simulated cudart import failure")

        monkeypatch.setattr(torch.cuda, "cudart", boom)

        with caplog.at_level(logging.WARNING, logger=host_pinning.__name__):
            pinner = make_host_pinner(pinned_memory=True, mode="host_register")

        # Fell back to torch path: bare HostPinner, no registry, not no-op.
        assert pinner.registry is None
        assert not isinstance(pinner, NoOpHostPinner)
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert warnings
        msg = warnings[0].message
        assert "torch.cuda.cudart() raised" in msg
        assert "simulated cudart import failure" in msg
        # The reviewer's ask: the underlying traceback must be attached so
        # operators see *which* call raised, not just our re-stringified
        # repr. exc_info is a (type, value, tb) tuple when set; bool checks
        # via ``warnings[0].exc_info is not None`` were ambiguous because
        # the formatter coerces it.
        assert warnings[0].exc_info is not None, (
            "make_host_pinner must attach exc_info=cause so the cudart traceback reaches the operator"
        )
        exc_type, exc_val, _tb = warnings[0].exc_info
        assert exc_type is RuntimeError
        assert "simulated cudart import failure" in str(exc_val)

    def test_host_register_fallback_reports_missing_symbols(self, monkeypatch, caplog):
        """When ``torch.cuda.cudart()`` returns an object lacking the required
        symbols (older PyTorch build), the fallback warning must say so —
        not blame "libcudart could not be loaded". This branch has no
        underlying exception, so ``exc_info`` must be falsy.
        """
        import logging

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "cudart", lambda: object())  # no register/unregister

        with caplog.at_level(logging.WARNING, logger=host_pinning.__name__):
            pinner = make_host_pinner(pinned_memory=True, mode="host_register")

        # Fell back to torch path: bare HostPinner, no registry, not no-op.
        assert pinner.registry is None
        assert not isinstance(pinner, NoOpHostPinner)
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert warnings
        assert "lacks cudaHostRegister/cudaHostUnregister" in warnings[0].message
        # No underlying exception in the missing-symbols branch — exc_info
        # must NOT be attached, otherwise the formatter would print a stale
        # / misleading traceback for an unrelated frame.
        assert warnings[0].exc_info is None, (
            "missing-symbols branch has no underlying exception; exc_info must not be attached"
        )

    def test_invalid_mode_raises(self):
        """An invalid ``mode`` is rejected at the function boundary by
        @beartype's runtime Literal check; the violation message must name
        the offending value and the allowed members so the caller can fix
        their config without reading the source."""
        from beartype.roar import BeartypeCallHintParamViolation

        with pytest.raises(BeartypeCallHintParamViolation) as excinfo:
            make_host_pinner(pinned_memory=True, mode="not_a_mode")  # type: ignore[arg-type]
        msg = str(excinfo.value)
        assert "not_a_mode" in msg
        assert "torch" in msg and "host_register" in msg


class TestProbeCudart:
    """Behaviour of :func:`_probe_cudart`.

    The probe is intentionally **stateless** — there is no module-level
    cache. The previous design memoized negative results for the lifetime
    of the process, which silently disabled host_register pinning forever
    on a transient init-order or driver hiccup. ``test_reprobes_each_call``
    pins the no-cache contract so a future "let's just memoize this" PR
    can't quietly reintroduce that foot-gun.
    """

    def test_returns_none_when_cuda_unavailable(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        assert host_pinning._probe_cudart() is None

    def test_returns_none_when_cudart_raises(self, monkeypatch):
        """Each documented exception class from ``torch.cuda.cudart()`` must
        be swallowed silently so callers can fall back without a try/except.
        Anything outside the documented set must propagate.
        """
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        for exc_cls in (RuntimeError, OSError, AttributeError, ImportError):

            def boom(_e=exc_cls):
                raise _e("simulated probe failure")

            monkeypatch.setattr(torch.cuda, "cudart", boom)
            assert host_pinning._probe_cudart() is None, (
                f"_probe_cudart must swallow {exc_cls.__name__} from torch.cuda.cudart()"
            )

    def test_returns_none_when_cudart_missing_symbols(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "cudart", lambda: object())
        assert host_pinning._probe_cudart() is None

    def test_unexpected_exception_propagates(self, monkeypatch):
        """The narrowed ``except`` lets unexpected exception classes escape.

        Catching ``Exception`` previously masked programmer-error exceptions
        (e.g. a ``TypeError`` from a refactor) as a silent torch-mode
        fallback. Pin the narrow catch contract so a future "let's catch
        Exception again, just in case" change is rejected.
        """
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

        def boom():
            raise TypeError("unexpected — should propagate, not be swallowed")

        monkeypatch.setattr(torch.cuda, "cudart", boom)
        with pytest.raises(TypeError, match="should propagate"):
            host_pinning._probe_cudart()

    def test_reprobes_each_call(self, monkeypatch):
        """``_probe_cudart`` must hit ``torch.cuda.cudart()`` on every call —
        no module-level negative cache. A previous design cached failures
        for the process lifetime, so a transient init-order glitch
        permanently disabled host_register pinning. PyTorch already
        memoizes ``cudart()`` itself, so re-probing is cheap; this test
        guards the "no own cache" contract.
        """
        call_count = 0

        def counting_cudart():
            nonlocal call_count
            call_count += 1
            raise RuntimeError("simulated transient cudart failure")

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "cudart", counting_cudart)

        assert host_pinning._probe_cudart() is None
        assert host_pinning._probe_cudart() is None
        assert host_pinning._probe_cudart() is None
        assert call_count == 3, (
            "expected three probes (one per call); a value <3 means a negative-result cache crept back in"
        )

    def test_reprobing_recovers_from_transient_failure(self, monkeypatch):
        """Concretizes the *reason* re-probing matters: an early-call
        ``RuntimeError`` (e.g. CUDA still initialising) followed by a
        successful probe must resolve to host_register pinning, not the
        previous "permanently torch-mode" trap.
        """
        attempts: list[int] = []

        class _OkCudart:
            def cudaHostRegister(self, ptr, size, flags):  # noqa: N802
                pass

            def cudaHostUnregister(self, ptr):  # noqa: N802
                pass

        def flaky_cudart():
            attempts.append(1)
            if len(attempts) == 1:
                raise RuntimeError("CUDA not ready yet")
            return _OkCudart()

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "cudart", flaky_cudart)

        assert host_pinning._probe_cudart() is None  # transient failure
        result = host_pinning._probe_cudart()  # next probe succeeds
        assert isinstance(result, _OkCudart), (
            "after a transient cudart failure, the next probe must be "
            "able to succeed — caching a negative result would have made "
            "this branch unreachable"
        )


class TestHostRegisterRealCuda:
    """Smoke-test the real ``cudaHostRegister`` / ``cudaHostUnregister`` round-trip.

    Every other test in this file mocks :func:`torch.cuda.cudart` via the
    ``fake_cudart`` fixture. Mocks validate our return-code handling but
    not the wiring to the real driver — they cannot catch
    :func:`torch.cuda.cudart` API drift between PyTorch versions, the
    returned ``cudaError`` enum's ``.value`` semantics changing, or
    real-driver edge cases like ``cudaErrorHostMemoryAlreadyRegistered``.

    These tests run the same registry path against the real cudart binding
    when CUDA is available, providing a canary for those gaps. Skipped on
    CPU-only hosts (the common CI path) so the cost is zero when the test
    cannot meaningfully run.
    """

    @pytest.mark.skipif(
        not torch.cuda.is_available(),
        reason="needs a real CUDA host to call cudaHostRegister",
    )
    def test_pinner_round_trip_register_and_release_all(self):
        """``HostPinner.pin`` followed by ``release_all`` round-trips against real cudart."""
        assert host_pinning.is_available(), (
            "CUDA is available but torch.cuda.cudart() is not exposing "
            "cudaHostRegister/cudaHostUnregister — pinned_memory_mode="
            "'host_register' wiring is broken on this PyTorch build"
        )

        registry = HostPinRegistry()
        pinner = HostPinner(registry)
        tensor = torch.zeros(1024, dtype=torch.uint8)

        assert not tensor.is_pinned(), "test precondition: starts unpinned"

        returned = pinner.pin(tensor)

        assert returned is tensor, "host_register mode must return the same tensor object — no copy"
        assert pinner.is_pinned(tensor), (
            "after pin(), HostPinner.is_pinned must report True via the "
            "registry — tensor.is_pinned() returns False for "
            "cudaHostRegister-pinned storage because PyTorch's caching "
            "allocator did not allocate it"
        )
        assert len(registry) == 1
        assert registry.is_registered(tensor.untyped_storage().data_ptr())

        registry.release_all()

        assert len(registry) == 0
        assert not registry.is_registered(tensor.untyped_storage().data_ptr())

    @pytest.mark.skipif(
        not torch.cuda.is_available() or not Path("/proc/self/numa_maps").exists(),
        reason="needs a real CUDA host to call cudaHostRegister, on a kernel with NUMA support",
    )
    def test_host_memory_by_node_counts_every_registered_byte(self, monkeypatch):
        """``cudaHostRegister`` makes every page resident, and ``numa_maps`` counts each block on its own."""
        monkeypatch.setattr(_numa, "NUMA_HOST", _numa.NumaHost())
        pinner = HostPinner(HostPinRegistry(), device=torch.device("cuda", 0))
        try:
            sizes = [3 * mmap.PAGESIZE + 5, 17 * mmap.PAGESIZE]
            for nbytes in sizes:
                pinner.allocate(nbytes)
            by_node = pinner.host_memory_by_node()
        finally:
            pinner.release_all()

        assert sum(by_node.values()) == sum(sizes)
        assert set(by_node) <= set(_numa.NumaHost().node_cpus()) | {0}

    @pytest.mark.skipif(
        not torch.cuda.is_available(),
        reason="needs a real CUDA host to call cudaHostRegister",
    )
    def test_release_unregisters_individual_entry(self):
        """``release(ptr)`` removes one entry without disturbing others."""
        registry = HostPinRegistry()
        pinner = HostPinner(registry)
        t1 = torch.zeros(64, dtype=torch.uint8)
        t2 = torch.zeros(64, dtype=torch.uint8)

        pinner.pin(t1)
        pinner.pin(t2)
        assert len(registry) == 2

        ptr1 = t1.untyped_storage().data_ptr()
        ptr2 = t2.untyped_storage().data_ptr()

        try:
            assert registry.release(ptr1) is True
            assert not registry.is_registered(ptr1)
            assert registry.is_registered(ptr2), "releasing one ptr must not disturb others"
            assert len(registry) == 1
        finally:
            registry.release_all()
        assert len(registry) == 0

    @pytest.mark.skipif(
        not torch.cuda.is_available(),
        reason="needs a real CUDA host to call cudaHostRegister",
    )
    def test_make_host_pinner_returns_registry_backed_pinner(self):
        """The factory-built pinner uses the real registry path on a CUDA host.

        Locks in the contract that ``pinned_memory=True`` +
        ``mode="host_register"`` returns a registry-backed
        :class:`HostPinner` rather than silently falling back to torch
        mode (which would happen if :func:`is_available` returned False).
        """
        pinner = make_host_pinner(pinned_memory=True, mode="host_register")
        try:
            assert pinner.registry is not None, (
                "host_register mode on a real CUDA host must return a "
                "registry-backed pinner; a None registry means the cudart "
                "probe failed and we silently fell back to torch mode"
            )
            tensor = torch.zeros(64, dtype=torch.uint8)
            pinner.pin(tensor)
            assert len(pinner.registry) == 1
        finally:
            pinner.release_all()
        assert len(pinner.registry) == 0
