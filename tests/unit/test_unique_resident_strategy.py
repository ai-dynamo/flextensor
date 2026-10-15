# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from flextensor.collectors import LayerStatistics, TensorStatistics
from flextensor.strategy import UniqueBlockResidentStrategy
from flextensor.strategy.protocol import StrategyComputeError


def _tensor(tensor_id: int, size_bytes: int) -> TensorStatistics:
    return TensorStatistics(
        tensor_id=tensor_id,
        name=f"t{tensor_id}",
        size_bytes=size_bytes,
        load_time_ms=0.0,
    )


def test_unique_resident_keeps_first_trap_on_gpu() -> None:
    layers = [
        LayerStatistics(label="layer.0", tensors=[_tensor(1, 64)], duration=1.0),
        LayerStatistics(label="layer.1", tensors=[_tensor(2, 128)], duration=1.0),
        LayerStatistics(label="layer.2", tensors=[_tensor(3, 32)], duration=1.0),
    ]
    result = UniqueBlockResidentStrategy(threshold_mb=0.0).compute(layers)

    assert set(result.strategy_map) == {"layer.1", "layer.2"}
    assert result.block_data is not None
    assert result.block_data.label_to_block_id == {"layer.1": 0, "layer.2": 1}
    assert result.block_data.transfer_to_compute_map == {
        "layer.1": "layer.1",
        "layer.2": "layer.2",
    }
    assert len(result.block_data.label_to_block_id) == len(set(result.block_data.label_to_block_id.values()))
    assert result.block_data.block_sizes[0] == 128
    assert result.block_data.block_sizes[1] == 32


def test_unique_resident_skips_tensors_below_threshold() -> None:
    layers = [
        LayerStatistics(label="layer.0", tensors=[_tensor(1, 2 * 1024 * 1024)], duration=1.0),
        LayerStatistics(label="layer.1", tensors=[_tensor(2, 10)], duration=1.0),
        LayerStatistics(label="layer.2", tensors=[_tensor(3, 2 * 1024 * 1024)], duration=1.0),
    ]
    result = UniqueBlockResidentStrategy(threshold_mb=0.1).compute(layers)

    assert "layer.0" not in result.strategy_map
    assert "layer.1" not in result.strategy_map
    assert list(result.strategy_map) == ["layer.2"]
    assert result.block_data is not None
    assert result.block_data.label_to_block_id == {"layer.2": 0}


def test_unique_resident_hard_caps_full_model_bytes() -> None:
    layers = [
        LayerStatistics(label="layer.0", tensors=[_tensor(1, 100)], duration=1.0),
        LayerStatistics(label="layer.1", tensors=[_tensor(2, 100)], duration=1.0),
    ]
    with pytest.raises(StrategyComputeError, match="residency='full_model'"):
        UniqueBlockResidentStrategy(threshold_mb=0.0).compute(layers, max_gpu_mem_bytes=150)


@pytest.mark.parametrize("sizes", [(65536, 65536), (65536, 2 << 20), (2 << 20, 65536)])
def test_budget_includes_subthreshold_weights_in_every_trap(sizes) -> None:
    layers = [LayerStatistics(label=str(i), tensors=[_tensor(i, size)], duration=1.0) for i, size in enumerate(sizes)]
    strategy = UniqueBlockResidentStrategy()
    with pytest.raises(StrategyComputeError, match="residency='full_model'"):
        strategy.compute(layers, max_gpu_mem_bytes=sum(sizes) - 1)
    strategy.compute(layers, max_gpu_mem_bytes=sum(sizes))
