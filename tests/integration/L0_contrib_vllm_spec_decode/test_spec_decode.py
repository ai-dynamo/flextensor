# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Speculative decoding with a draft model under FlexTensor offloading."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from huggingface_hub import snapshot_download

from tests.integration._vllm_server import VllmOffloadSmokeCase
from tests.integration._vllm_spec_decode import (
    assert_offload_preserves_spec_decode,
    offload_fraction_for_budget,
    run_spec_decode_server,
    speculative_config_arg,
)
from tests.integration._vllm_utils import sanitize_test_name

_NO_THINKING = {"enable_thinking": False}
# This host-independent setting avoids FlashInfer's JIT sampler, which needs nvcc at runtime.
_COMMON_ENV = (("VLLM_USE_FLASHINFER_SAMPLER", "0"),)


@dataclass(frozen=True)
class SpecDecodeCase:
    """A target model, its speculative config, and the FlexTensor GPU budget that forces offloading."""

    model_name: str
    speculative_config: dict[str, Any]
    flextensor_budget_gib: float
    cli_args: tuple[str, ...]
    draft_repo: str | None = None

    def vllm_case(self, mode_args: tuple[str, ...]) -> VllmOffloadSmokeCase:
        return VllmOffloadSmokeCase(
            model_name=self.model_name,
            output_dir_name=sanitize_test_name(self.model_name),
            cli_args=(*self.cli_args, *mode_args, *speculative_config_arg(self.speculative_config)),
            extra_env_vars=_COMMON_ENV,
        )


# One MTP layer ships in the checkpoint and shares the target's embedding and LM head.
QWEN3_5_MTP = SpecDecodeCase(
    model_name="Qwen/Qwen3.5-4B",
    speculative_config={"method": "mtp", "num_speculative_tokens": 3},
    flextensor_budget_gib=4.5,
    cli_args=("--language-model-only", "--max-model-len", "2048", "--max-num-seqs", "4"),
)
# A separate EAGLE3 checkpoint; vLLM's own spec-decode tests use this pair.
QWEN3_EAGLE3 = SpecDecodeCase(
    model_name="Qwen/Qwen3-8B",
    speculative_config={
        "method": "eagle3",
        "model": "AngelSlim/Qwen3-8B_eagle3",
        "num_speculative_tokens": 3,
    },
    flextensor_budget_gib=6.0,
    cli_args=("--max-model-len", "2048", "--max-num-seqs", "4"),
    draft_repo="AngelSlim/Qwen3-8B_eagle3",
)


@pytest.fixture
def output_dir(request) -> Path:
    path = Path(__file__).parent / "test_results" / sanitize_test_name(request.node.name)
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True)
    return path


@pytest.mark.gpu_vram_min_24g
@pytest.mark.parametrize("mode_args", [("--enforce-eager",), ()], ids=["eager", "cuda-graph"])
@pytest.mark.parametrize("spec_case", [QWEN3_5_MTP, QWEN3_EAGLE3], ids=["qwen3_5-mtp", "qwen3-eagle3"])
def test_offloaded_target_keeps_greedy_output_and_draft_acceptance(spec_case, mode_args, output_dir) -> None:
    if spec_case.draft_repo is not None:
        # The server goes offline when the target model is cached, so fetch the separate draft model first.
        snapshot_download(spec_case.draft_repo)
    case = spec_case.vllm_case(mode_args)

    baseline = run_spec_decode_server(case, output_dir / "baseline", chat_template_kwargs=_NO_THINKING)
    offloaded_case = case.with_flextensor_offload().with_env_vars((
        "FT_MAX_GPU_MEM_FRACTION",
        offload_fraction_for_budget(spec_case.flextensor_budget_gib),
    ))
    offloaded = run_spec_decode_server(offloaded_case, output_dir / "flextensor", chat_template_kwargs=_NO_THINKING)

    assert_offload_preserves_spec_decode(baseline, offloaded, require_identical_output="--enforce-eager" in mode_args)
