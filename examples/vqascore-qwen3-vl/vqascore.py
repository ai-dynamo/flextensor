# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""VQAScore with Qwen3-VL-32B-Instruct on a GPU smaller than the model, with FlexTensor weight streaming.

VQAScore asks a vision-language model 'Does this figure show "{prompt}"? Please answer yes or no.' and reads P("Yes")
from the next-token distribution of one forward pass. FlexTensor keeps the BF16 model in host RAM and streams the
language model's decoder layers to the GPU; --cpu-ans streams them losslessly compressed.
"""

import argparse
import hashlib
import logging
import resource
import statistics
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

# [FlexTensor] Import FlexTensor modules
import flextensor
from flextensor import OffloadConfig

MODEL_ID = "Qwen/Qwen3-VL-32B-Instruct"
REVISION = "0cfaf48183f594c314753d30a4c4974bc75f3ccb"
MANAGER = "vqascore"
# VQAScore's default question; the score is the probability of the answer "Yes".
QUESTION = 'Does this figure show "{}"? Please answer yes or no.'
GIB = 1 << 30


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path, help="images to score against the prompt")
    parser.add_argument("--prompt", required=True, help="text the images should show")
    parser.add_argument(
        "--gpu-budget-gib", type=float, default=30.0, help="GPU memory FlexTensor may use, in GiB (default: 30)"
    )
    parser.add_argument("--cpu-ans", action="store_true", help="stream the layers with lossless CPU-ANS compression")
    parser.add_argument(
        "--repeats", type=int, default=5, help="timed scores per image after one warm-up; the median is reported"
    )
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    return args


def offload_config(budget_gib: float, cpu_ans: bool) -> OffloadConfig:
    # [FlexTensor] Stream the language model's decoder layers; the vision encoder and the embeddings stay on the GPU.
    # The budget is a fraction of the GPU's memory; activations and inputs come on top of it.
    fraction = min(1.0, budget_gib * GIB / torch.cuda.get_device_properties(0).total_memory)
    return OffloadConfig(
        include_patterns=["class:Qwen3VLTextDecoderLayer"],
        max_gpu_mem_fraction=fraction,
        # CPU-ANS uses FlexTensor's defaults: host-registered pinned memory and block transfers.
        cpu_ans_enabled=cpu_ans,
        profiling_iters=3,  # default 10; fewer profiling forwards shorten the setup
        min_blocks=2,  # default 4; lowered to reduce GPU memory usage
    )


def chat_inputs(processor: AutoProcessor, image_path: Path, prompt: str) -> dict[str, torch.Tensor]:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": Image.open(image_path).convert("RGB")},
                {"type": "text", "text": QUESTION.format(prompt)},
            ],
        }
    ]
    return processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
    ).to("cuda")


@torch.inference_mode()
def next_token_logits(model: torch.nn.Module, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
    return model(**inputs).logits[0, -1].float()


def timed_logits(
    model: torch.nn.Module, inputs: dict[str, torch.Tensor], repeats: int
) -> tuple[torch.Tensor, list[float]]:
    """Next-token logits and the times of `repeats` forward passes in ms, after one untimed warm-up pass."""
    logits = next_token_logits(model, inputs)
    times: list[float] = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        logits = next_token_logits(model, inputs)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1e3)
    return logits, times


def current_rss_gib() -> float:
    """Resident set size of this process now, from /proc/self/status (Linux), in GiB."""
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / (1 << 20)  # the value is in KiB
    return float("nan")


def main() -> None:
    args = parse_args()
    logging.basicConfig(format="%(levelname)s %(name)s: %(message)s")
    if args.cpu_ans:
        # Prints the CPU-ANS plan and the "CPU-ANS ready" line with the raw and compressed byte totals.
        logging.getLogger("flextensor.compression").setLevel(logging.INFO)

    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=REVISION)
    # [FlexTensor] Load the BF16 weights to host RAM instead of model.to("cuda").
    model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, revision=REVISION, dtype=torch.bfloat16).eval()
    yes_id = processor.tokenizer.convert_tokens_to_ids("Yes")

    # [FlexTensor] Enable offloading. The first forwards run discovery and profiling (and CPU-ANS calibration).
    model = flextensor.offload(model, config=offload_config(args.gpu_budget_gib, args.cpu_ans), name=MANAGER)
    start = time.perf_counter()
    first = chat_inputs(processor, args.images[0], args.prompt)
    for _ in range(flextensor.get_offload_manager(MANAGER).iters_before_inference):
        next_token_logits(model, first)
    torch.cuda.synchronize()
    print(f"FlexTensor ready in {time.perf_counter() - start:.1f} s")
    setup_peak_gib = torch.cuda.max_memory_allocated() / GIB
    setup_rss_gib = current_rss_gib()

    torch.cuda.reset_peak_memory_stats()
    for path in args.images:
        logits, times = timed_logits(model, chat_inputs(processor, path, args.prompt), args.repeats)
        p_yes = torch.softmax(logits, dim=-1)[yes_id].item()
        digest = hashlib.sha256(logits.cpu().numpy().tobytes()).hexdigest()[:16]
        print(
            f"{path.name}: VQAScore {p_yes:.4f}, {statistics.median(times):.1f} ms per score "
            f"(range {min(times):.1f}-{max(times):.1f}), logits sha256 {digest}"
        )
    timed_peak_gib = torch.cuda.max_memory_allocated() / GIB
    print(f"GPU peak allocated: setup {setup_peak_gib:.1f} GiB, timed {timed_peak_gib:.1f} GiB")
    # ru_maxrss is the lifetime peak, including the model load, in KiB on Linux.
    peak_rss_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << 20)
    print(f"Host RSS: peak {peak_rss_gib:.1f} GiB, after setup {setup_rss_gib:.1f} GiB")

    # [FlexTensor] Release the offload resources; a one-shot script does not need the weights restored.
    flextensor.release(MANAGER, preserve_model=False)


if __name__ == "__main__":
    main()
