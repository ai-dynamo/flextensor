# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared exclusive GPU weight storage for two (or more) FlexTensor managers.

One ``uint8`` allocation holds each manager's layout from offset zero.
Only one model may run at a time; changing owners invalidates its contents.
"""

from __future__ import annotations

import threading
import weakref
from collections.abc import Callable  # noqa: TC003 - runtime type checking
from typing import Any, Protocol, runtime_checkable

import torch


@runtime_checkable
class _JoinableOwner(Protocol):
    def join_after_forward(self) -> None: ...


class SharedGpuBlocks:
    """Process-local exclusive GPU weight buffer.

    Pass the same instance to named managers via ``gpu_blocks=``.
    With ``defer_allocation=True``, profile or restore every model, then call
    ``allocate()`` to size storage for the largest pack and bind all views.
    The default preserves immediate allocation using max_bytes or the first pack.
    Storage cannot grow while models are attached. Releasing the last manager
    frees it and resets the pool for another set of models.
    """

    last_skipped: bool | None
    """Whether the most recent ``begin_forward`` skipped H2D (same owner, valid slots)."""

    def __init__(
        self,
        device: str | torch.device = "cuda:0",
        *,
        max_bytes: int | None = None,
        defer_allocation: bool = False,
    ) -> None:
        if max_bytes is not None and max_bytes <= 0:
            raise ValueError(f"max_bytes must be a positive int, got {max_bytes!r}")
        self.defer_allocation = defer_allocation
        self._clients: set[str] = set()
        self._model_parameters: weakref.WeakKeyDictionary[Any, dict[int, weakref.ReferenceType[torch.nn.Parameter]]] = (
            weakref.WeakKeyDictionary()
        )
        self._capacity_limit = max_bytes
        self._pending_layouts: dict[str, tuple[int, Callable[[], None]]] = {}
        self._allocation_started = False
        self._allocation_failed = False
        self.device = torch.device(device)
        self.max_bytes = max_bytes
        self._storage: torch.Tensor | None = None
        self._lock = threading.Lock()
        self._owner: Any | None = None
        self._forward_owner: Any | None = None
        self._lease_depth = 0
        self._lease_thread: int | None = None
        self._lease_stream: torch.cuda.Stream | None = None
        self._release_event: torch.cuda.Event | None = None
        self._slots_valid: bool = False
        self._previous_owner: Any | None = None
        self.last_skipped = None

    def __deepcopy__(self, memo: dict[int, Any]) -> SharedGpuBlocks:
        # The pool is process-wide shared state; config copies must keep referring to it.
        return self

    def _register_model_parameters(self, owner: Any, model: torch.nn.Module) -> None:
        """Reject parameter objects owned by another model before weights move."""
        parameters = dict(model.named_parameters())
        with self._lock:
            for other, registered in self._model_parameters.items():
                if other is owner:
                    continue
                for name, parameter in parameters.items():
                    reference = registered.get(id(parameter))
                    if reference is not None and reference() is parameter:
                        raise ValueError(
                            f"SharedGpuBlocks models must not share Parameter objects ({name!r}). "
                            "Use independent parameters or release the other manager first."
                        )
            self._model_parameters[owner] = {id(parameter): weakref.ref(parameter) for parameter in parameters.values()}

    def _unregister_model_parameters(self, owner: Any) -> None:
        with self._lock:
            self._model_parameters.pop(owner, None)

    def _attach_client(self, key: str) -> None:
        """Register a controller before it acquires resources."""
        with self._lock:
            if self.defer_allocation and self._allocation_started:
                raise RuntimeError("Register all models before pool.allocate(); release all models to reuse the pool")
            self._clients.add(key)

    def _detach_client(self, key: str) -> None:
        """Release storage after the last controller has released its views."""
        with self._lock:
            if key not in self._clients:
                return
            if len(self._clients) > 1:
                self._clients.remove(key)
                return
            if self._forward_owner is not None:
                raise RuntimeError("Cannot release the last shared model during an active claim")
            if self._release_event is not None:
                self._release_event.synchronize()
            self._clients.remove(key)
            self._storage = None
            self.max_bytes = self._capacity_limit
            self._pending_layouts.clear()
            self._allocation_started = False
            self._allocation_failed = False
            self._owner = None
            self._previous_owner = None
            self._release_event = None
            self._slots_valid = False
            self.last_skipped = None

    def _register_layout(self, key: str, needed_bytes: int, bind: Callable[[], None]) -> None:
        """Register a process-local binding before allocation."""
        if self._allocation_started:
            raise RuntimeError("Register all models before pool.allocate(); release all models to reuse the pool")
        self._pending_layouts[key] = (needed_bytes, bind)

    def _unregister_layout(self, key: str) -> None:
        self._pending_layouts.pop(key, None)

    def allocate(self) -> None:
        """Allocate for the largest registered pack and bind every model.

        With defer_allocation=True, profile or restore all models first, then
        call this method before inference or compilation. Preparation is
        single-threaded; layouts cannot be added after allocation begins.
        """
        if self._allocation_failed:
            raise RuntimeError("Shared allocation failed; release the models before reusing the pool")
        if self._allocation_started and not self._pending_layouts:
            return
        needed_bytes = max((size for size, _ in self._pending_layouts.values()), default=0)
        if not self._pending_layouts and self.max_bytes is None:
            raise RuntimeError("Register models before pool.allocate() or provide max_bytes")
        # Capacity/OOM errors before binding leave registration available for retry.
        self.ensure_storage(needed_bytes)
        self._allocation_started = True
        try:
            for key, (_, bind) in list(self._pending_layouts.items()):
                bind()
                del self._pending_layouts[key]
        except BaseException:
            self._allocation_failed = True
            raise

    @property
    def storage(self) -> torch.Tensor | None:
        return self._storage

    @property
    def allocated_bytes(self) -> int:
        if self._storage is None:
            return 0
        return int(self._storage.untyped_storage().nbytes())

    def ensure_storage(self, needed_bytes: int) -> torch.Tensor:
        """Return the shared ``uint8`` buffer, allocating on first use.

        Raises:
            ValueError: If ``needed_bytes`` exceeds ``max_bytes`` or an
                already-allocated buffer (views are already bound).
        """
        if needed_bytes < 0:
            raise ValueError(f"needed_bytes must be >= 0, got {needed_bytes}")
        with self._lock:
            if self._storage is None:
                size = self.max_bytes if self.max_bytes is not None else needed_bytes
                if needed_bytes > size:
                    raise ValueError(
                        f"SharedGpuBlocks: pack needs {needed_bytes} bytes but max_bytes={size}. "
                        "Pass a larger max_bytes before the first inference prepare."
                    )
                if size == 0:
                    self._storage = torch.empty(0, dtype=torch.uint8, device=self.device)
                else:
                    self._storage = torch.empty(size, dtype=torch.uint8, device=self.device)
                self.max_bytes = size
                return self._storage
            allocated = int(self._storage.numel())
            if needed_bytes > allocated:
                raise ValueError(
                    f"SharedGpuBlocks: pack needs {needed_bytes} bytes but the buffer "
                    f"is already allocated at {allocated} bytes and cannot grow "
                    "(views are bound). Recreate with max_bytes covering both models, "
                    "or attach the larger pack first."
                )
            return self._storage

    def begin_forward(self, owner: Any) -> bool:
        """Acquire an exclusive lease, reentrant on the same thread and stream.

        The return value reports whether this owner's complete pack is valid.
        A future backend may block here; this process-local backend rejects
        overlapping owners. During CUDA capture, acquire an outer claim first.
        """
        if self.defer_allocation and (not self._allocation_started or self._pending_layouts or self._allocation_failed):
            raise RuntimeError("Shared models are not ready; call pool.allocate() after preparing all models")
        return self._acquire(owner)

    def _acquire_unready(self, owner: Any) -> None:
        """Lease allocated slots without requiring completed model bindings.

        CPU-ANS uses this during calibration and recovery after failed binding.
        Normal owner, thread, and stream exclusion still applies. The caller must
        synchronize its work and release with ``end_forward(filled=False)``;
        this acquisition does not itself invalidate cached weights on release.
        """
        if self._storage is None:
            raise RuntimeError("Shared GPU storage is unavailable for preparation")
        self._acquire(owner)

    def _acquire(self, owner: Any) -> bool:
        stream = torch.cuda.current_stream(self.device) if self.device.type == "cuda" else None
        thread = threading.get_ident()
        with self._lock:
            if self._forward_owner is not None:
                if self._forward_owner is not owner or self._lease_thread != thread:
                    raise RuntimeError("SharedGpuBlocks: concurrent forwards; another lease is active")
                if stream != self._lease_stream:
                    raise RuntimeError("Use one CUDA stream throughout a shared-memory claim")
            else:
                if stream is not None:
                    with torch.cuda.device(self.device):
                        if torch.cuda.is_current_stream_capturing():
                            raise RuntimeError("Acquire claim_memory() outside CUDA graph capture")
                    if self._release_event is not None:
                        stream.wait_event(self._release_event)
                self._lease_thread = thread
                self._lease_stream = stream
            if self._owner is not owner:
                self._slots_valid = False
                self._previous_owner = self._owner
            self._owner = owner
            self._forward_owner = owner
            self._lease_depth += 1
            self.last_skipped = self._slots_valid
            return self._slots_valid

    def mark_filled(self, owner: Any) -> None:
        """Publish a complete pack after its copies are ordered before compute."""
        with self._lock:
            if self._forward_owner is not owner or self._lease_thread != threading.get_ident():
                raise RuntimeError("Only the active lease can mark shared weights valid")
            self._slots_valid = True

    def take_previous_owner(self) -> _JoinableOwner | None:
        """Return the previous owner so the caller can ``join_after_forward``."""
        with self._lock:
            previous = self._previous_owner
            self._previous_owner = None
            return previous

    def end_forward(self, owner: Any, *, filled: bool | None = None) -> None:
        """Release one lease level; order later users after its GPU reads."""
        with self._lock:
            if self._forward_owner is not owner:
                return
            if self._lease_thread != threading.get_ident():
                raise RuntimeError("Release a shared-memory claim on the thread that acquired it")
            stream = self._lease_stream
            if stream is not None and torch.cuda.current_stream(self.device) != stream:
                raise RuntimeError("Use one CUDA stream throughout a shared-memory claim")
            if self._lease_depth == 1 and stream is not None:
                event = torch.cuda.Event()
                event.record(stream)
                self._release_event = event
            if filled is not None:
                self._slots_valid = filled
            self._lease_depth -= 1
            if self._lease_depth == 0:
                self._forward_owner = None
                self._lease_thread = None
                self._lease_stream = None

    def _check_restore_owner(self, loader: Any, *, restore_owner: Any) -> None:
        """Allow restoration only alongside this loader/decoder on the current thread.

        Device synchronization cannot stop a live forward on another thread from
        submitting more work. Check before the loader changes transfer bookkeeping.
        The decoder may retain its own lease after a failed synchronization; it must
        still acquire/reenter that lease before writing slots on a restoration retry.
        """
        with self._lock:
            if self._forward_owner is not None and (
                (self._forward_owner is not loader and self._forward_owner is not restore_owner)
                or self._lease_thread != threading.get_ident()
            ):
                raise RuntimeError("SharedGpuBlocks: concurrent forwards; another lease is active")

    def abort_forward(self, owner: Any, *, release_all: bool = True) -> None:
        """Quiesce an aborted lease before making storage available again."""
        with self._lock:
            if self._forward_owner is not owner:
                return
            if self._lease_stream is not None:
                with torch.cuda.device(self.device):
                    if torch.cuda.is_current_stream_capturing():
                        # Retire this nested context without synchronizing during
                        # capture. The outer claim still owns the stream and will
                        # record its completion after the graph context exits.
                        self._slots_valid = False
                        if not release_all and self._lease_depth > 1:
                            self._lease_depth -= 1
                        return
                self._lease_stream.synchronize()
            self._slots_valid = False
            self._lease_depth = 0 if release_all else self._lease_depth - 1
            if self._lease_depth == 0:
                self._forward_owner = None
                self._lease_thread = None
                self._lease_stream = None

    def detach_owner(self, owner: Any) -> None:
        """Drop cached ownership when a loader is shut down."""
        self.abort_forward(owner)
        with self._lock:
            # Later leases depend on this event too; it covers retired owners.
            if self._release_event is not None:
                self._release_event.synchronize()
            if self._owner is owner:
                self._owner = None
                self._slots_valid = False
                self._release_event = None
            if self._previous_owner is owner:
                self._previous_owner = None
