# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared storage is reusable capacity, but cannot pay for private allocations."""

from unittest.mock import PropertyMock, patch

import pytest
import torch

from flextensor.collectors import LayerStatistics, TensorStatistics
from flextensor.shared_gpu_blocks import SharedGpuBlocks
from flextensor.strategy import UniqueBlockResidentStrategy
from flextensor.strategy.protocol import StrategyComputeError
from flextensor.tensor_manager import TensorManager

GIB = 1 << 30


@pytest.mark.parametrize(
    "private_gib, shared_gib, fraction, fits",
    [(0, 30, 0.9, True), (10, 30, 0.9, True), (20, 1, 0.9, False), (0, 30, 0.5, False)],
)
def test_existing_pool_only_credits_bytes_the_new_model_reuses(private_gib, shared_gib, fraction, fits):
    # GPU: 48 GiB total, 30 GiB already held by the pool, 18 GiB free.
    tm = TensorManager(
        device_gpu=torch.device("cpu"),
        pinned_memory=False,
        tensor_manager_load_strategy=UniqueBlockResidentStrategy(threshold_mb=0.0),
        gpu_blocks=SharedGpuBlocks(device="cpu"),
        loader_type="allocation_block_transfer",
        max_gpu_mem_fraction=fraction,
    )
    tm.stats = [
        LayerStatistics(
            label=str(i),
            duration=1.0,
            tensors=[TensorStatistics(tensor_id=i, name=str(i), size_bytes=size * GIB, load_time_ms=1.0)],
        )
        for i, size in enumerate([private_gib, shared_gib])
    ]
    tm.memory_transfer_stats = {}
    with (
        patch.object(SharedGpuBlocks, "allocated_bytes", new_callable=PropertyMock, return_value=30 * GIB),
        patch("torch.cuda.mem_get_info", return_value=(18 * GIB, 48 * GIB)),
        patch("torch.cuda.memory_reserved", return_value=30 * GIB),
        patch("torch.cuda.memory_allocated", return_value=30 * GIB),
        patch.object(tm, "_create_loader") as create,
    ):
        if fits:
            tm._compute_strategy_and_build_loader()
            create.assert_called_once()
        else:
            with pytest.raises(StrategyComputeError):
                tm._compute_strategy_and_build_loader()
            create.assert_not_called()
