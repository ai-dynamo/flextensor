# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Serializable descriptions of process-local shared GPU pools."""

from __future__ import annotations

import os
import threading
import weakref

import torch
from pydantic import BaseModel, ConfigDict, Field, field_validator

from flextensor.shared_gpu_blocks import SharedGpuBlocks


class SharedGpuPoolSpec(BaseModel):
    """Resolve a named pool without allocating storage until runtime preparation.

    Names are process-local, not CUDA IPC broker names. A name can be reused
    with another specification once its last runtime pool reference is gone.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    device: str = "cuda:0"
    max_bytes: int | None = Field(default=None, gt=0, strict=True)
    defer_allocation: bool = False

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        if not value.strip() or value != value.strip():
            raise ValueError("Pool names must be non-empty and have no surrounding whitespace")
        return value

    @field_validator("device")
    @classmethod
    def _validate_device(cls, value: str) -> str:
        try:
            device = torch.device(value)
        except (RuntimeError, ValueError) as error:
            raise ValueError(f"Invalid pool device: {value!r}") from error
        if device.type not in {"cpu", "cuda"}:
            raise ValueError("Shared GPU pools support cpu or cuda devices")
        if str(device) == "cuda":
            return "cuda:0"
        return "cpu" if device.type == "cpu" else str(device)

    def get_or_create(self) -> SharedGpuBlocks:
        """Return this process's matching pool; reject conflicting live specs."""
        with _REGISTRY_LOCK:
            pool = _POOLS.get(self.name)
            if pool is not None:
                if _SPECS[pool] != self:
                    raise ValueError(f"Shared GPU pool {self.name!r} already exists with a different specification")
                return pool
            pool = SharedGpuBlocks(device=self.device, max_bytes=self.max_bytes, defer_allocation=self.defer_allocation)
            _POOLS[self.name] = pool
            _SPECS[pool] = self
            return pool


_REGISTRY_LOCK = threading.RLock()
_POOLS: weakref.WeakValueDictionary[str, SharedGpuBlocks] = weakref.WeakValueDictionary()
_SPECS: weakref.WeakKeyDictionary[SharedGpuBlocks, SharedGpuPoolSpec] = weakref.WeakKeyDictionary()


def _reset_registry() -> None:
    # Never resolve a child's name to an inherited parent pool or lock.
    global _REGISTRY_LOCK, _POOLS, _SPECS
    _REGISTRY_LOCK = threading.RLock()
    _POOLS = weakref.WeakValueDictionary()
    _SPECS = weakref.WeakKeyDictionary()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_registry)
