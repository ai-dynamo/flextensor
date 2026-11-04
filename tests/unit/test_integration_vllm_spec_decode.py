# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit-style coverage for vLLM speculative decoding integration helpers."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.integration import _vllm_spec_decode as spec
from tests.integration._vllm_server import MemoryProfilingMetrics

_METRICS_TEXT = """\
# HELP vllm:spec_decode_num_drafts_total Number of spec decoding drafts.
vllm:spec_decode_num_drafts_total{engine="0",model_name="m"} 100.0
vllm:spec_decode_num_draft_tokens_total{engine="0",model_name="m"} 300.0
vllm:spec_decode_num_accepted_tokens_total{engine="0",model_name="m"} 223.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="m",position="0"} 90.0
vllm:spec_decode_num_drafts_total{engine="1",model_name="m"} 20.0
"""


def _run(*, token_ids=((1, 2, 3),), drafts=100.0, accepted=200.0, kv_gib=10.0) -> spec.SpecDecodeRun:
    memory = MemoryProfilingMetrics()
    memory.available_kv_cache_memory_gib = kv_gib
    return spec.SpecDecodeRun(
        token_ids=token_ids,
        texts=("text",) * len(token_ids),
        drafts=drafts,
        draft_tokens=drafts * 3,
        accepted_tokens=accepted,
        memory=memory,
        log_lines=(),
    )


@pytest.fixture
def one_prompt(monkeypatch):
    monkeypatch.setattr(spec, "SPEC_DECODE_PROMPTS", ("prompt",))


def test_speculative_counters_sum_engines_and_skip_per_position_counters(monkeypatch) -> None:
    monkeypatch.setattr(
        spec.requests,
        "get",
        lambda _url, timeout: SimpleNamespace(text=_METRICS_TEXT, raise_for_status=lambda: None),
    )

    assert spec._speculative_counters(8000) == {"drafts": 120.0, "draft_tokens": 300.0, "accepted_tokens": 223.0}


def test_mean_acceptance_length_counts_the_bonus_token() -> None:
    assert _run(drafts=100.0, accepted=223.0).mean_acceptance_length == pytest.approx(3.23)


def test_mean_acceptance_length_rejects_runs_without_drafts() -> None:
    with pytest.raises(AssertionError, match="no speculative drafts"):
        _ = _run(drafts=0.0).mean_acceptance_length


def test_speculative_config_arg_is_compact_json() -> None:
    assert spec.speculative_config_arg({"method": "mtp", "num_speculative_tokens": 3}) == (
        "--speculative-config",
        '{"method":"mtp","num_speculative_tokens":3}',
    )


@pytest.mark.usefixtures("one_prompt")
def test_offload_check_accepts_matching_output_and_acceptance() -> None:
    spec.assert_offload_preserves_spec_decode(
        _run(accepted=200.0), _run(accepted=185.0, kv_gib=20.0), require_identical_output=True
    )


@pytest.mark.usefixtures("one_prompt")
def test_offload_check_ignores_output_flips_when_identity_is_not_required() -> None:
    spec.assert_offload_preserves_spec_decode(
        _run(), _run(token_ids=((1, 2, 4),), kv_gib=20.0), require_identical_output=False
    )


@pytest.mark.usefixtures("one_prompt")
@pytest.mark.parametrize(
    ("offloaded", "message"),
    [
        (_run(token_ids=((1, 2, 4),), kv_gib=20.0), "greedy output changed"),
        (_run(accepted=0.0, kv_gib=20.0), "mean acceptance length"),
        (_run(kv_gib=10.0), "freed no GPU memory"),
    ],
    ids=["output-changed", "acceptance-collapsed", "nothing-offloaded"],
)
def test_offload_check_rejects_each_regression(offloaded, message) -> None:
    with pytest.raises(AssertionError, match=message):
        spec.assert_offload_preserves_spec_decode(_run(), offloaded, require_identical_output=True)


@pytest.mark.usefixtures("one_prompt")
def test_offload_check_requires_logged_kv_cache_memory() -> None:
    offloaded = replace(_run(), memory=MemoryProfilingMetrics())

    with pytest.raises(AssertionError, match="did not log available KV cache memory"):
        spec.assert_offload_preserves_spec_decode(_run(), offloaded, require_identical_output=True)
