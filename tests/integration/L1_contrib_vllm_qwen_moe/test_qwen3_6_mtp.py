# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qwen 3.6 MoE with MTP speculative decoding under FlexTensor offloading."""

from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from tests.integration._vllm_server import VllmBenchmarkConfig
from tests.integration._vllm_spec_decode import run_spec_decode_server, speculative_config_arg
from tests.integration._vllm_utils import sanitize_test_name
from tests.integration.L1_contrib_vllm_qwen_moe.test_qwen3_6_bf16 import (
    QWEN3_6_35B_A3B_BF16_SMOKE_CASE,
    QWEN3_6_SERVER_READY_TIMEOUT,
)

# Offloaded decode is bound by host-to-GPU transfers, which MTP amortizes over the accepted draft tokens.
# The floor catches a lost speedup, such as acceptance collapsing to zero, not small regressions.
MIN_TPOT_SPEEDUP = 1.2
MIN_MEAN_ACCEPTANCE_LENGTH = 1.5
# Offloaded decode runs at about 0.5 tok/s on the 40 GB A100, so keep the benchmark to 128 generated tokens.
_BENCHMARK = VllmBenchmarkConfig(request_count=2, input_tokens=128, output_tokens=64, timeout=1800)
_NO_THINKING = {"enable_thinking": False}


@pytest.fixture
def output_dir(request) -> Path:
    path = Path(__file__).parent / "test_results" / sanitize_test_name(request.node.name)
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True)
    return path


@pytest.mark.gpu_vram_40g
@pytest.mark.gpu_sm_80
def test_qwen3_6_mtp_speeds_up_offloaded_decode(output_dir) -> None:
    # MTP verifies up to 1 + k tokens per step; the smoke case's 512-token context still fits the benchmark.
    offloaded = QWEN3_6_35B_A3B_BF16_SMOKE_CASE
    with_mtp = replace(
        offloaded,
        cli_args=(*offloaded.cli_args, *speculative_config_arg({"method": "mtp", "num_speculative_tokens": 3})),
    )

    plain = run_spec_decode_server(
        offloaded,
        output_dir / "flextensor",
        chat_template_kwargs=_NO_THINKING,
        benchmark_config=_BENCHMARK,
        server_ready_timeout=QWEN3_6_SERVER_READY_TIMEOUT,
    )
    speculative = run_spec_decode_server(
        with_mtp,
        output_dir / "flextensor_mtp",
        chat_template_kwargs=_NO_THINKING,
        benchmark_config=_BENCHMARK,
        server_ready_timeout=QWEN3_6_SERVER_READY_TIMEOUT,
    )

    assert speculative.mean_acceptance_length >= MIN_MEAN_ACCEPTANCE_LENGTH
    speedup = plain.benchmark["mean_tpot_ms"] / speculative.benchmark["mean_tpot_ms"]
    print(
        f"mean TPOT: flextensor={plain.benchmark['mean_tpot_ms']:.2f} ms "
        f"flextensor+mtp={speculative.benchmark['mean_tpot_ms']:.2f} ms speedup={speedup:.2f}x "
        f"mean acceptance length={speculative.mean_acceptance_length:.2f}"
    )
    assert speedup >= MIN_TPOT_SPEEDUP
