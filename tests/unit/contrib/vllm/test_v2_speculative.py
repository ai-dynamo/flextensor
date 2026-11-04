# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest
from torch import nn

from flextensor.contrib.vllm.v2 import speculative
from flextensor.contrib.vllm.v2.errors import VllmFlexTensorV2Error


def _config(method: str) -> SimpleNamespace:
    return SimpleNamespace(speculative_config=SimpleNamespace(method=method, num_speculative_tokens=3))


@pytest.mark.parametrize("owner", ["drafter", "speculator"], ids=["v1-runner", "v2-runner"])
@pytest.mark.parametrize("method", ["mtp", "eagle", "eagle3"])
def test_resident_draft_model_unwraps_cuda_graph_wrappers(owner, method) -> None:
    draft = nn.Linear(4, 4)
    wrapped = SimpleNamespace(runnable=SimpleNamespace(runnable=draft))
    model_runner = SimpleNamespace(**{owner: SimpleNamespace(model=wrapped)})

    assert speculative.resident_draft_model(_config(method), model_runner) is draft


@pytest.mark.parametrize(
    "vllm_config",
    [
        pytest.param(SimpleNamespace(speculative_config=None), id="speculation-off"),
        pytest.param(_config("ngram"), id="model-free-method"),
    ],
)
def test_resident_draft_model_is_none_without_a_draft_method(vllm_config) -> None:
    model_runner = SimpleNamespace(drafter=SimpleNamespace(model=nn.Linear(4, 4)))

    assert speculative.resident_draft_model(vllm_config, model_runner) is None


@pytest.mark.parametrize(
    "model_runner",
    [
        pytest.param(SimpleNamespace(), id="no-drafter"),
        pytest.param(SimpleNamespace(drafter=None), id="drafter-none"),
        pytest.param(SimpleNamespace(drafter=SimpleNamespace()), id="drafter-without-model"),
    ],
)
def test_resident_draft_model_rejects_a_draft_method_without_a_draft_model(model_runner) -> None:
    with pytest.raises(VllmFlexTensorV2Error, match=r"method='mtp' is enabled, but .* exposes no draft model"):
        speculative.resident_draft_model(_config("mtp"), model_runner)


@pytest.mark.parametrize("is_last_rank", [False, True], ids=["earlier-pp-rank", "last-pp-rank"])
def test_resident_draft_model_exists_only_on_the_last_pipeline_rank(monkeypatch, is_last_rank) -> None:
    parallel_state = ModuleType("vllm.distributed.parallel_state")
    parallel_state.get_pp_group = lambda: SimpleNamespace(is_last_rank=is_last_rank)
    distributed = ModuleType("vllm.distributed")
    distributed.parallel_state = parallel_state
    monkeypatch.setitem(sys.modules, "vllm", ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.distributed", distributed)
    monkeypatch.setitem(sys.modules, "vllm.distributed.parallel_state", parallel_state)
    config = _config("mtp")
    config.parallel_config = SimpleNamespace(pipeline_parallel_size=2)
    draft = nn.Linear(4, 4)
    # vLLM creates the drafter only on the last pipeline rank.
    model_runner = SimpleNamespace(drafter=SimpleNamespace(model=draft)) if is_last_rank else SimpleNamespace()

    assert speculative.resident_draft_model(config, model_runner) is (draft if is_last_rank else None)


def test_resident_draft_model_rejects_unknown_wrapper() -> None:
    model_runner = SimpleNamespace(drafter=SimpleNamespace(model=object()))

    with pytest.raises(VllmFlexTensorV2Error, match=r"model_runner\.drafter\.model is not an nn\.Module"):
        speculative.resident_draft_model(_config("mtp"), model_runner)


def test_speculative_identity_records_method_and_token_count() -> None:
    config = SimpleNamespace(speculative_config=SimpleNamespace(method="mtp", num_speculative_tokens=3))

    assert speculative.speculative_identity(config) == {"method": "mtp", "num_speculative_tokens": 3}
    assert speculative.speculative_identity(SimpleNamespace(speculative_config=None)) is None
    assert speculative.speculative_identity(SimpleNamespace()) is None
