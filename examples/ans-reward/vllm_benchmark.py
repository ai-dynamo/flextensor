# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Score two responses with BF16 Nemotron and CPU-ANS on one A100 80GB."""

from __future__ import annotations

import argparse
import math
import os
import statistics
import time
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

MODEL = "nvidia/Llama-3.3-Nemotron-70B-Reward-Principle"
MODEL_REVISION = "ac3e237fedc68b1e142b138902a1050dc05bb8df"  # Hugging Face checkpoint
INPUT_TOKENS = 2560
YES_TOKEN_ID = 9642
NO_TOKEN_ID = 2822


def prompts(tokenizer: Any) -> list[dict[str, list[int]]]:
    """Insert synthetic background inside the user turn, preserving the scoring template."""
    filler = tokenizer.encode("Background context. A triangle has three sides.\n", add_special_tokens=False)
    result = []
    for answer in ("1+1=2", "1+1=3"):
        text = tokenizer.apply_chat_template(
            [
                {"role": "user", "content": "What is 1+1?"},
                {"role": "assistant", "content": answer},
                {
                    "role": "user",
                    "content": "Evaluate the response to the previous prompt in terms of whether it "
                    "satisfies this principle: correctness. Only answer Yes or No.",
                },
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        header = tokenizer.encode(text.split("What is 1+1?", 1)[0], add_special_tokens=False)
        ids = tokenizer.encode(text, add_special_tokens=False)
        if ids[: len(header)] != header or len(ids) > INPUT_TOKENS:
            raise ValueError("Unexpected chat header or input length shorter than the scoring template")
        count = INPUT_TOKENS - len(ids)
        background = (filler * (count // len(filler) + 1))[:count]
        result.append({"prompt_token_ids": header + background + ids[len(header) :]})
    return result


class MemoryCounters:
    """Named vLLM worker RPCs keep allocator queries in the model process."""

    def reward_benchmark_memory(self, reset: bool = False) -> dict[str, int]:
        import torch

        torch.cuda.synchronize()
        if reset:
            torch.cuda.reset_peak_memory_stats()
        return {
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        }


def timed_scores(llm: Any, score: Callable[[], list[float]]) -> list[float]:
    """Time 20 complete batches after warmup and report worker-local peak GPU memory."""
    for _ in range(5):
        score()
    llm.collective_rpc("reward_benchmark_memory", kwargs={"reset": True})
    seconds = []
    for _ in range(20):
        start = time.perf_counter()
        rewards = score()
        seconds.append(time.perf_counter() - start)
    memory = llm.collective_rpc("reward_benchmark_memory")[0]
    print(f"Median batch latency: {statistics.median(seconds):.3f} s")
    print(f"Peak GPU memory allocated by PyTorch: {memory['peak_allocated_bytes'] / 1024**3:.2f} GiB")
    return rewards


def run(profile_dir: Path, *, ans: bool, collect: bool, benchmark: bool = False) -> None:
    """Start vLLM in either profile collection or inference mode."""
    os.environ.update(
        FT_ENABLED="1",
        FT_CPU_ANS_ENABLED=str(int(ans)),
        FT_PROFILE_STORAGE_DIR=str(profile_dir),
        FT_PROFILE_READ_ONLY=str(int(not collect)),
        FT_KEEP_RESIDENT_WEIGHTS=str(int(not collect)),
        FT_VLLM_TIMING_BATCH="prefill",
        FT_PROFILING_ITERS="5",
        FT_MIN_BLOCKS="2",
        FT_NUM_BLOCKS="2",
        VLLM_ENABLE_V1_MULTIPROCESSING="0",  # Queue both prompts before the scheduler steps.
    )

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION)
    inputs = prompts(tokenizer)
    yes, no = (tokenizer.encode(word, add_special_tokens=False) for word in ("Yes", "No"))
    if yes != [YES_TOKEN_ID] or no != [NO_TOKEN_ID]:
        raise ValueError("Unexpected Yes/No tokens for the reward model")
    sampling = SamplingParams(temperature=0, max_tokens=1, logprobs=2, logprob_token_ids=[YES_TOKEN_ID, NO_TOKEN_ID])
    llm = LLM(
        model=MODEL,
        revision=MODEL_REVISION,
        dtype="bfloat16",
        tensor_parallel_size=1,
        max_model_len=8193,
        max_num_seqs=2,
        max_num_batched_tokens=16384,
        enable_prefix_caching=False,
        enable_chunked_prefill=True,
        kv_cache_memory_bytes=6 * 1024**3,
        gpu_memory_utilization=0.95,
        seed=0,
        worker_cls="flextensor.contrib.vllm.worker.FlexTensorOffloadWorker",
        worker_extension_cls="vllm_benchmark.MemoryCounters",
    )

    def score() -> list[float]:
        rewards = []
        for output in llm.generate(inputs, sampling, use_tqdm=False):
            probabilities = output.outputs[0].logprobs[0]
            rewards.append(probabilities[YES_TOKEN_ID].logprob - probabilities[NO_TOKEN_ID].logprob)
        if len(rewards) != 2 or not all(math.isfinite(value) for value in rewards):
            raise RuntimeError(f"Expected two finite reward scores, got {rewards}")
        return rewards

    try:
        if collect:
            for _ in range(5):
                score()
                if (profile_dir / "profile.json").is_file():
                    return
            raise RuntimeError("vLLM did not save the five-iteration prefill profile")

        rewards = timed_scores(llm, score) if benchmark else score()
        for answer, reward in zip(("1+1=2", "1+1=3"), rewards, strict=True):
            print(f"{answer}: {reward:.3f}")
    finally:
        llm.llm_engine.engine_core.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=("ans", "raw"), help="time 20 batches with or without CPU-ANS")
    args = parser.parse_args()
    if os.environ.get("FT_MAX_GPU_MEM_FRACTION"):
        parser.error("Unset FT_MAX_GPU_MEM_FRACTION to use latency mode")

    ans = args.benchmark != "raw"
    with TemporaryDirectory(prefix="nemotron-prefill-") as directory:
        profile_dir = Path(directory).resolve()
        # Release the collection engine and its CUDA allocations before installing the profiled plan.
        collector = get_context("spawn").Process(target=run, args=(profile_dir,), kwargs={"ans": ans, "collect": True})
        print("Collecting the prefill profile...", flush=True)
        collector.start()
        collector.join()
        if collector.exitcode != 0:
            raise SystemExit(f"Prefill profile collection failed (exit {collector.exitcode})")
        print("Applying the profile and scoring both inputs...", flush=True)
        run(profile_dir, ans=ans, collect=False, benchmark=args.benchmark is not None)


if __name__ == "__main__":
    main()
