# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from flextensor.collectors import LayerStatistics, TensorStatistics
from flextensor.config import OffloadConfig, resolve_load_strategy
from flextensor.state_handler import TensorManagerState
from flextensor.strategy import AdaptiveStrategy, UniqueBlockPrefetchStrategy, UniqueBlockResidentStrategy
from flextensor.strategy.all_layers import AllLayersStrategy
from flextensor.strategy.protocol import StrategyComputeError
from flextensor.tensor_manager import TensorManager


def _layers():
    return [
        LayerStatistics(
            label=str(i),
            tensors=[TensorStatistics(tensor_id=i, name=f"{i}.weight", size_bytes=size, load_time_ms=1.0)],
            duration=1.0,
        )
        for i, size in enumerate([16, 1, 256, 64, 32])
    ]


@pytest.mark.parametrize("mode", ["streaming", "full_model", "prefetch"])
def test_all_layer_policy_covers_first_and_small_weights(mode):
    config = OffloadConfig(
        keep_resident_weights=False,
        residency="streaming" if mode == "streaming" else "full_model",
        load_strategy=UniqueBlockPrefetchStrategy() if mode == "prefetch" else None,
        num_blocks=2,
        min_blocks=2,
    )
    strategy = resolve_load_strategy(config)
    assert isinstance(strategy, AllLayersStrategy)
    result = strategy.compute(_layers())
    assert [tensor.tensor_id for tensors in result.strategy_map.values() for tensor in tensors] == list(range(5))
    assert result.block_data is not None
    assert result.block_data.block_sizes == (
        {0: 256, 1: 64} if mode == "streaming" else dict(enumerate([16, 1, 256, 64, 32]))
    )
    assert strategy.pipelined_fill == (mode == "prefetch")
    with pytest.raises(StrategyComputeError, match="GPU weight budget"):
        strategy.compute(_layers(), max_gpu_mem_bytes=100)
    one = strategy.compute(_layers()[:1])
    assert list(one.strategy_map) == ["0"]
    assert strategy.compute([]).strategy_map == {}


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"transfer_mode": "strategy"}, "block transfer_mode"),
        ({"load_strategy": AdaptiveStrategy()}, "load_strategy=None"),
        ({"load_strategy": UniqueBlockPrefetchStrategy(max_stall_ms=0.0)}, "max_stall_ms"),
    ],
)
def test_all_layer_policy_rejects_conflicting_options(kwargs, message):
    with pytest.raises(ValueError, match=message):
        OffloadConfig(keep_resident_weights=False, **kwargs)


def _state():
    layers = _layers()
    result = AllLayersStrategy(n_blocks=2, unique_resident=False).compute(layers)
    blocks = result.block_data
    assert blocks is not None
    return TensorManagerState(
        loader_type="allocation_block_transfer",
        tensor_id_to_name_map={tensor.tensor_id: tensor.name for layer in layers for tensor in layer.tensors},
        allocation_ordered=blocks.allocation_ordered,
        label_to_size_map=blocks.label_to_size_map,
        block_sizes=blocks.block_sizes,
        load_strategy=result.strategy_map,
        release_strategy={},
        label_to_block_id=blocks.label_to_block_id,
        stats=layers,
        transfer_to_compute_map=blocks.transfer_to_compute_map,
        view_tensors_ids=list(range(5)),
        view_tensors_names=[f"{i}.weight" for i in range(5)],
        gpu_tensors_names=[],
        shm_block_name_map=None,
    )


def test_saved_plan_cannot_silently_keep_managed_weights_resident():
    manager = TensorManager.__new__(TensorManager)
    manager.tensor_manager_load_strategy = AllLayersStrategy(n_blocks=2, unique_resident=False)
    state = _state()
    manager._validate_state_residency(state)
    del state.load_strategy["0"]
    before = state.to_dict()
    with pytest.raises(ValueError, match="keep_resident_weights=False"):
        manager._validate_state_residency(state)
    assert state.to_dict() == before


@pytest.mark.parametrize("keep_resident", [False, True])
def test_saved_rotating_slots_cannot_be_used_as_full_model(keep_resident):
    manager = TensorManager.__new__(TensorManager)
    manager.tensor_manager_load_strategy = (
        UniqueBlockResidentStrategy() if keep_resident else AllLayersStrategy(n_blocks=2, unique_resident=True)
    )
    state = _state()
    with pytest.raises(ValueError, match="requires unique slots"):
        manager._validate_state_residency(state)
