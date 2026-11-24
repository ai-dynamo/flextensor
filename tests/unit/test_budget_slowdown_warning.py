# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A GPU memory budget that leaves transfers exposed is reported once, for the plan that runs."""

import logging
from unittest.mock import patch

import pytest
import torch

from flextensor.collectors import LayerStatistics, TensorStatistics
from flextensor.strategy import AdaptiveStrategy
from flextensor.tensor_manager import TensorManager

MIB = 1 << 20
GIB = 1 << 30


@pytest.mark.parametrize("replan_armed", [False, True])
@pytest.mark.parametrize(("fraction", "warnings_expected"), [(100 * MIB / GIB, 1), (None, 0)])
def test_tensor_manager_warns_once_for_the_chosen_plan(caplog, fraction, warnings_expected, replan_armed):
    tm = TensorManager(
        device_gpu=torch.device("cpu"),
        pinned_memory=False,
        tensor_manager_load_strategy=AdaptiveStrategy(),
        loader_type="allocation_block_transfer",
        max_gpu_mem_fraction=fraction,
    )
    tm.stats = [
        LayerStatistics(
            label=f"layer_{i}",
            duration=2.0,
            tensors=[
                TensorStatistics(
                    tensor_id=i,
                    name=f"t{i}",
                    size_bytes=15 * MIB if i % 2 == 0 else 40 * MIB,
                    load_time_ms=1.5 if i % 2 == 0 else 4.0,
                )
            ],
        )
        for i in range(8)
    ]
    tm.memory_transfer_stats = {15 * MIB: 1.5, 40 * MIB: 4.0}
    # An eager plan built before a compiled re-plan says the re-plan may replace it.
    tm._first_loader_non_destructive = replan_armed
    with (
        patch("torch.cuda.mem_get_info", return_value=(GIB, GIB)),
        patch("torch.cuda.memory_reserved", return_value=0),
        patch("torch.cuda.memory_allocated", return_value=0),
        patch.object(tm, "_create_loader"),
        caplog.at_level(logging.WARNING, logger="flextensor.strategy.utils"),
    ):
        tm._compute_strategy_and_build_loader()

    messages = [r.getMessage() for r in caplog.records if "GPU memory budget of" in r.getMessage()]
    assert len(messages) == warnings_expected
    assert all("budget of 0.10 GiB" in message for message in messages)
    assert all(("A compiled re-plan may replace this plan." in message) is replan_armed for message in messages)
    assert all("raise max_gpu_mem_fraction" in message for message in messages)
