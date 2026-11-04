# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Speculative decoding helpers for vLLM integration tests."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import requests
import torch

from tests.integration._vllm_server import (
    FLEXTENSOR_TAKEOVER_LOG,
    MemoryProfilingMetrics,
    VllmBenchmarkConfig,
    VllmOffloadSmokeCase,
    case_port,
    case_uses_flextensor_offload,
    make_chat_request,
    parse_memory_profiling_logs,
    run_vllm_benchmark,
    start_vllm_server,
    stop_vllm_server,
    wait_for_server,
)
from tests.integration._vllm_utils import assert_vllm_cuda_platform_logged

if TYPE_CHECKING:
    from pathlib import Path

SPEC_DECODE_PROMPTS = (
    "Write a Python function that returns the n-th Fibonacci number.",
    "Explain what a hash table is in three sentences.",
)
_SPEC_METRIC_PATTERN = re.compile(
    r"^vllm:spec_decode_num_(drafts|draft_tokens|accepted_tokens)_total\{[^}]*\}\s+([0-9.eE+-]+)$",
    re.MULTILINE,
)
# A wrong target or draft model drops acceptance toward one token per step, a ratio near 1 / baseline, far below this.
MIN_ACCEPTANCE_LENGTH_RATIO = 0.9


@dataclass(frozen=True)
class SpecDecodeRun:
    """Outputs and speculative decoding counters from one vLLM server run."""

    token_ids: tuple[tuple[int, ...], ...]
    texts: tuple[str, ...]
    drafts: float
    draft_tokens: float
    accepted_tokens: float
    memory: MemoryProfilingMetrics
    log_lines: tuple[str, ...]
    benchmark: dict[str, Any] | None = None

    @property
    def mean_acceptance_length(self) -> float:
        """Return tokens produced per target forward: the bonus token plus accepted draft tokens."""
        assert self.drafts > 0, "vLLM recorded no speculative drafts; speculative decoding did not run"
        return 1.0 + self.accepted_tokens / self.drafts


def speculative_config_arg(config: dict[str, Any]) -> tuple[str, str]:
    """Return the vLLM CLI arguments for a speculative config."""
    return ("--speculative-config", json.dumps(config, separators=(",", ":")))


def offload_fraction_for_budget(budget_gib: float) -> str:
    """Return the ``FT_MAX_GPU_MEM_FRACTION`` that gives FlexTensor about ``budget_gib`` on GPU 0."""
    total_bytes = torch.cuda.get_device_properties(0).total_memory
    return f"{budget_gib * 2**30 / total_bytes:.4f}"


def _speculative_counters(port: int) -> dict[str, float]:
    response = requests.get(f"http://localhost:{port}/metrics", timeout=10)
    response.raise_for_status()
    counters = {"drafts": 0.0, "draft_tokens": 0.0, "accepted_tokens": 0.0}
    for name, value in _SPEC_METRIC_PATTERN.findall(response.text):
        counters[name] += float(value)
    return counters


def run_spec_decode_server(
    case: VllmOffloadSmokeCase,
    output_dir: Path,
    *,
    max_tokens: int = 64,
    chat_template_kwargs: dict[str, Any] | None = None,
    benchmark_config: VllmBenchmarkConfig | None = None,
    server_ready_timeout: int = 1800,
) -> SpecDecodeRun:
    """Serve ``case``, send each prompt once with greedy decoding, and collect speculative counters."""
    output_dir.mkdir(parents=True, exist_ok=True)
    server_case = case.with_env_vars(("VLLM_NO_USAGE_STATS", "1"))
    port = case_port(server_case)
    process, log_lines = start_vllm_server(server_case)
    try:
        if not wait_for_server(port=port, timeout=server_ready_timeout, process=process):
            raise AssertionError(f"vLLM server for {case.model_name} failed to start; see the server log above")
        token_ids = []
        texts = []
        for prompt in SPEC_DECODE_PROMPTS:
            response = make_chat_request(
                [{"role": "user", "content": prompt}],
                model=case.model_name,
                port=port,
                max_tokens=max_tokens,
                timeout=600,
                temperature=0.0,
                seed=0,
                chat_template_kwargs=chat_template_kwargs,
            )
            choice = response["choices"][0]
            token_ids.append(tuple(choice["token_ids"]))
            texts.append(choice["message"]["content"])
        counters = _speculative_counters(port)
        benchmark = None
        if benchmark_config is not None:
            benchmark = run_vllm_benchmark(
                model=case.model_name,
                port=port,
                output_dir=output_dir / "benchmark",
                config=benchmark_config,
            )
    finally:
        stop_vllm_server(process)
        (output_dir / "server.log").write_text("\n".join(log_lines), encoding="utf-8")
    assert_vllm_cuda_platform_logged(log_lines)
    took_over = any(FLEXTENSOR_TAKEOVER_LOG in line for line in log_lines)
    assert took_over == case_uses_flextensor_offload(server_case), (
        f"FlexTensor takeover logged={took_over}, but the case enables FlexTensor="
        f"{case_uses_flextensor_offload(server_case)}"
    )
    responses = [{"text": text, "token_ids": list(ids)} for text, ids in zip(texts, token_ids, strict=True)]
    (output_dir / "responses.json").write_text(json.dumps({"responses": responses, **counters}, indent=2))
    return SpecDecodeRun(
        token_ids=tuple(token_ids),
        texts=tuple(texts),
        memory=parse_memory_profiling_logs(log_lines),
        log_lines=tuple(log_lines),
        benchmark=benchmark,
        **counters,
    )


def assert_offload_preserves_spec_decode(
    baseline: SpecDecodeRun,
    offloaded: SpecDecodeRun,
    *,
    require_identical_output: bool,
) -> None:
    """Assert comparable draft acceptance and freed GPU memory under FlexTensor, and identical output if required.

    Compiled CUDA-graph decoding is not bitwise reproducible across server starts: freshly compiled and cached
    graphs can flip near-tie greedy tokens with or without FlexTensor. Eager decoding is reproducible.
    """
    if require_identical_output:
        for prompt, expected, actual in zip(SPEC_DECODE_PROMPTS, baseline.token_ids, offloaded.token_ids, strict=True):
            assert actual == expected, f"greedy output changed under FlexTensor for prompt {prompt!r}"
    ratio = offloaded.mean_acceptance_length / baseline.mean_acceptance_length
    print(
        "mean acceptance length: "
        f"baseline={baseline.mean_acceptance_length:.3f} flextensor={offloaded.mean_acceptance_length:.3f} "
        f"ratio={ratio:.3f}"
    )
    assert ratio >= MIN_ACCEPTANCE_LENGTH_RATIO, (
        f"FlexTensor mean acceptance length {offloaded.mean_acceptance_length:.3f} is below "
        f"{MIN_ACCEPTANCE_LENGTH_RATIO}x the baseline {baseline.mean_acceptance_length:.3f}"
    )
    baseline_kv = baseline.memory.available_kv_cache_memory_gib
    offloaded_kv = offloaded.memory.available_kv_cache_memory_gib
    assert baseline_kv is not None and offloaded_kv is not None, "vLLM did not log available KV cache memory"
    assert offloaded_kv > baseline_kv, (
        f"FlexTensor freed no GPU memory for the KV cache: baseline={baseline_kv} GiB flextensor={offloaded_kv} GiB"
    )
