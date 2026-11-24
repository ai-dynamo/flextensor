# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Adapt engine-independent state construction to classic vLLM logging and errors."""

from __future__ import annotations

from collections.abc import Mapping  # noqa: TC003 - beartype resolves annotations at runtime.

import torch  # noqa: TC002 - beartype resolves annotations at runtime.
from vllm.logger import init_logger

from flextensor.collectors import LayerStatistics, TensorStatistics  # noqa: TC001
from flextensor.config import OffloadConfig  # noqa: TC001
from flextensor.contrib.vllm.v2.errors import VllmFlexTensorV2Error
from flextensor.host_pinning import HostPinner  # noqa: TC001 - beartype resolves annotations at runtime.
from flextensor.model_offload_scan import LoadedModelScan  # noqa: TC001
from flextensor.offload_state_builder import OffloadStateBuildError
from flextensor.offload_state_builder import _compute_strategy_result as _shared_compute_strategy_result
from flextensor.offload_state_builder import _validated_block_data as _shared_validated_block_data
from flextensor.offload_state_builder import build_conservative_state as _shared_build_conservative_state
from flextensor.offload_state_builder import merge_profile_statistics as _shared_merge_profile_statistics
from flextensor.offload_state_builder import resolve_cuda_device as _shared_resolve_cuda_device
from flextensor.state_handler import TensorManagerState  # noqa: TC001
from flextensor.strategy import BlockStrategyData, Strategy, StrategyResult  # noqa: TC001

LOGGER = init_logger("vllm.flextensor.v2.state_builder")


def _translate_build_error(error: OffloadStateBuildError) -> VllmFlexTensorV2Error:
    return VllmFlexTensorV2Error(str(error))


def resolve_cuda_device(device_gpu: torch.device | str | int) -> torch.device:
    try:
        return _shared_resolve_cuda_device(device_gpu)
    except OffloadStateBuildError as error:
        raise _translate_build_error(error) from error


def _validated_block_data(
    block_data: BlockStrategyData,
    strategy_map: dict[str, list[TensorStatistics]],
    layer_stats: list[LayerStatistics],
    *,
    loader_type: str,
    strategy_name: str,
) -> BlockStrategyData:
    try:
        return _shared_validated_block_data(
            block_data,
            strategy_map,
            layer_stats,
            loader_type=loader_type,
            strategy_name=strategy_name,
        )
    except OffloadStateBuildError as error:
        raise _translate_build_error(error) from error


def merge_profile_statistics(
    scan_result: LoadedModelScan,
    profile: TensorManagerState,
) -> LoadedModelScan:
    try:
        return _shared_merge_profile_statistics(scan_result, profile)
    except OffloadStateBuildError as error:
        raise _translate_build_error(error) from error


def _compute_strategy_result(
    strategy: Strategy,
    layer_stats: list[LayerStatistics],
    memory_stats: dict[int, float],
    strategy_budget: int,
    *,
    loader_type: str,
    canonical_by_id: dict[int, TensorStatistics],
) -> tuple[StrategyResult, set[int]]:
    try:
        return _shared_compute_strategy_result(
            strategy,
            layer_stats,
            memory_stats,
            strategy_budget,
            loader_type=loader_type,
            canonical_by_id=canonical_by_id,
        )
    except OffloadStateBuildError as error:
        raise _translate_build_error(error) from error


def build_conservative_state(
    scan_result: LoadedModelScan,
    config: OffloadConfig,
    device_gpu: torch.device,
    *,
    memory_stats: dict[int, float],
    external_gpu_resident_bytes: int = 0,
    tensors: Mapping[int, torch.Tensor] | None = None,
    host_pinner: HostPinner | None = None,
    slowdown_unit: str | None = None,
) -> TensorManagerState:
    try:
        return _shared_build_conservative_state(
            scan_result,
            config,
            device_gpu,
            memory_stats=memory_stats,
            logger=LOGGER,
            external_gpu_resident_bytes=external_gpu_resident_bytes,
            tensors=tensors,
            host_pinner=host_pinner,
            slowdown_unit=slowdown_unit,
        )
    except OffloadStateBuildError as error:
        raise _translate_build_error(error) from error
