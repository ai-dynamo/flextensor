# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Adapt engine-independent model scanning to classic vLLM policy and errors."""

from __future__ import annotations

from collections.abc import Set as AbstractSet  # noqa: TC003 - beartype resolves annotations at runtime.

import torch  # noqa: TC002 - beartype resolves annotations at runtime.
from torch import nn  # noqa: TC002 - beartype resolves annotations at runtime.

from flextensor.contrib.vllm._patterns import VLLM_DEFAULT_EXCLUDE_PATTERNS
from flextensor.contrib.vllm.v2.errors import VllmFlexTensorV2Error
from flextensor.model_offload_scan import (
    CapturedTensor,
    LiveStorageInfo,
    LiveUnit,
    LoadedModelScan,
    ModelOffloadScanError,
    ResolvedUnit,
    TensorKind,
)
from flextensor.model_offload_scan import _resolve_units as _shared_resolve_units
from flextensor.model_offload_scan import scan_loaded_model as _shared_scan_loaded_model
from flextensor.model_state_capture import LiveStorageKey  # noqa: TC001 - beartype resolves annotations at runtime.

__all__ = [
    "CapturedTensor",
    "LiveStorageInfo",
    "LiveUnit",
    "LoadedModelScan",
    "ResolvedUnit",
    "TensorKind",
    "scan_loaded_model",
]


def _translate_scan_error(error: ModelOffloadScanError) -> VllmFlexTensorV2Error:
    return VllmFlexTensorV2Error(str(error).replace("runtime-observed units", "vLLM-wrapped units"))


def _resolve_units(root: nn.Module, live_units: tuple[LiveUnit, ...]) -> list[ResolvedUnit]:
    try:
        return _shared_resolve_units(root, live_units)
    except ModelOffloadScanError as error:
        raise _translate_scan_error(error) from error


def scan_loaded_model(
    root: nn.Module,
    live_units: tuple[LiveUnit, ...],
    device_gpu: torch.device,
    *,
    include_patterns: list[str] | None = None,
    exclude_patterns: list[str] | None = None,
    resident_storage_keys: AbstractSet[LiveStorageKey] = frozenset(),
) -> LoadedModelScan:
    """Scan using classic vLLM's default resident-sidecar policy."""
    try:
        return _shared_scan_loaded_model(
            root,
            live_units,
            device_gpu,
            include_patterns=include_patterns,
            exclude_patterns=VLLM_DEFAULT_EXCLUDE_PATTERNS if exclude_patterns is None else exclude_patterns,
            resident_storage_keys=resident_storage_keys,
        )
    except ModelOffloadScanError as error:
        raise _translate_scan_error(error) from error
