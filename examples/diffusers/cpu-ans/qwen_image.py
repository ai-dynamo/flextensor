# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Qwen-Image-2512 text-to-image on a GPU smaller than the model, with FlexTensor weight streaming.

The text encoder encodes the prompts on the GPU and is then freed; --stream-text-encoder streams its layers instead of
moving it whole. The 41 GB BF16 transformer stays in host RAM and FlexTensor streams its blocks to the GPU in every
denoising step; --cpu-ans streams them losslessly compressed.
"""

import argparse
import gc
import hashlib
import logging
import resource
import statistics
import time
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from diffusers import QwenImagePipeline, QwenImageTransformer2DModel

# [FlexTensor] Import FlexTensor modules
import flextensor
from flextensor import OffloadConfig

MODEL_ID = "Qwen/Qwen-Image-2512"
REVISION = "25468b98e3276ca6700de15c6628e51b7de54a26"
MANAGER = "transformer"
TEXT_ENCODER_MANAGER = "text_encoder"
PROMPT = "A red fox reading a newspaper on a park bench in autumn, photorealistic."
# The negative prompt of the model card, in English.
NEGATIVE_PROMPT = (
    "low resolution, low quality, deformed limbs, deformed fingers, oversaturated, waxy look, faces without detail, "
    "overly smooth, artificial look, messy composition, blurry or distorted text"
)
GIB = 1 << 30


class GpuQwenImagePipeline(QwenImagePipeline):
    """`QwenImagePipeline` that runs on the GPU while the transformer's weights stay in host RAM."""

    # [FlexTensor] Diffusers takes the execution device from the first component with weights. Once the text encoder
    # is freed, that is the transformer, whose streamed weights stay in host RAM, so name the GPU explicitly.
    @property
    def _execution_device(self) -> torch.device:
        return torch.device("cuda")


class StepTimer:
    """Records the end of every denoising step through the pipeline's step-end callback."""

    def __init__(self) -> None:
        self.marks: list[float] = []

    def __call__(self, _pipe: QwenImagePipeline, _step: int, _timestep: torch.Tensor, tensors: dict) -> dict:
        torch.cuda.synchronize()
        self.marks.append(time.perf_counter())
        return tensors


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--gpu-budget-gib", type=float, default=14.0, help="GPU memory FlexTensor may use, in GiB (default: 14)"
    )
    parser.add_argument("--cpu-ans", action="store_true", help="stream the blocks with lossless CPU-ANS compression")
    parser.add_argument(
        "--stream-text-encoder",
        action="store_true",
        help="stream the text encoder's layers too, under the same budget, for GPUs smaller than 24 GB",
    )
    parser.add_argument("--repeats", type=int, default=1, help="timed images, all with the same seed (default: 1)")
    parser.add_argument("--output", type=Path, default=Path("qwen_image.png"))
    args = parser.parse_args()
    if args.steps < 1 or args.repeats < 1:
        parser.error("--steps and --repeats must be at least 1")
    return args


def offload_config(budget_gib: float, cpu_ans: bool, layer_class: str) -> OffloadConfig:
    # [FlexTensor] Stream the given layers; the model's other layers stay on the GPU.
    # The budget is a fraction of the GPU's memory; activations and the VAE decode come on top of it.
    fraction = min(1.0, budget_gib * GIB / torch.cuda.get_device_properties(0).total_memory)
    return OffloadConfig(
        include_patterns=[f"class:{layer_class}"],
        max_gpu_mem_fraction=fraction,
        # CPU-ANS uses FlexTensor's defaults: host-registered pinned memory and block transfers.
        cpu_ans_enabled=cpu_ans,
        profiling_iters=3,  # default 10; fewer profiling forwards shorten the setup
        min_blocks=2,  # default 4; lowered to reduce GPU memory usage
    )


def encode_prompts(pipe: QwenImagePipeline, prompt: str, config: OffloadConfig | None) -> dict[str, torch.Tensor]:
    """Encode the prompt and the negative prompt on the GPU, then free the text encoder.

    Without a config, the whole text encoder moves to the GPU. With one, FlexTensor streams its decoder layers instead.
    """
    cuda = torch.device("cuda")
    if config is None:
        pipe.text_encoder.to(cuda)
    else:
        # [FlexTensor] Stream the text encoder's decoder layers. The first calls run discovery and profiling.
        pipe.text_encoder = flextensor.offload(pipe.text_encoder, config=config, name=TEXT_ENCODER_MANAGER)
    with torch.inference_mode():
        if config is not None:
            for _ in range(flextensor.get_offload_manager(TEXT_ENCODER_MANAGER).iters_before_inference):
                pipe.encode_prompt(prompt, device=cuda)
        embeds, mask = pipe.encode_prompt(prompt, device=cuda)
        negative_embeds, negative_mask = pipe.encode_prompt(NEGATIVE_PROMPT, device=cuda)
    if config is None:
        pipe.text_encoder.to("cpu")
    else:
        # [FlexTensor] Release the text encoder's offload resources before the transformer loads.
        flextensor.release(TEXT_ENCODER_MANAGER, preserve_model=False)
    pipe.text_encoder = None
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "prompt_embeds": embeds,
        "prompt_embeds_mask": mask,
        "negative_prompt_embeds": negative_embeds,
        "negative_prompt_embeds_mask": negative_mask,
    }


def generate(
    pipe: QwenImagePipeline, embeddings: dict, args: argparse.Namespace, steps: int, timer: StepTimer | None = None
) -> np.ndarray:
    with torch.inference_mode():
        return pipe(
            **embeddings,
            true_cfg_scale=4.0,
            width=args.width,
            height=args.height,
            num_inference_steps=steps,
            generator=torch.Generator(device="cuda").manual_seed(args.seed),
            output_type="np",
            callback_on_step_end=timer,
        ).images


def timed_image(
    pipe: QwenImagePipeline, embeddings: dict, args: argparse.Namespace
) -> tuple[np.ndarray, list[float], float]:
    """One image of --steps steps, the time of each denoising step in ms, and the time of the whole image in s."""
    timer = StepTimer()
    torch.cuda.synchronize()
    timer.marks.append(time.perf_counter())
    image = generate(pipe, embeddings, args, args.steps, timer)
    torch.cuda.synchronize()
    steps_ms = [(end - start) * 1e3 for start, end in pairwise(timer.marks)]
    return image, steps_ms, time.perf_counter() - timer.marks[0]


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

    # [FlexTensor] Load everything except the transformer, encode the prompts, then load the transformer to host RAM.
    pipe = GpuQwenImagePipeline.from_pretrained(
        MODEL_ID, revision=REVISION, transformer=None, torch_dtype=torch.bfloat16
    )
    pipe.vae.to("cuda")
    start = time.perf_counter()
    # The text encoder runs without CPU-ANS: it encodes a few prompts, so calibration would cost more than it saves.
    encoder_config = (
        offload_config(args.gpu_budget_gib, False, "Qwen2_5_VLDecoderLayer") if args.stream_text_encoder else None
    )
    embeddings = encode_prompts(pipe, args.prompt, encoder_config)
    torch.cuda.synchronize()
    print(f"Prompts encoded in {time.perf_counter() - start:.1f} s")
    transformer = QwenImageTransformer2DModel.from_pretrained(
        MODEL_ID, subfolder="transformer", revision=REVISION, torch_dtype=torch.bfloat16
    ).eval()

    # [FlexTensor] Enable offloading. A short first image runs discovery and profiling (and CPU-ANS calibration).
    pipe.transformer = flextensor.offload(
        transformer,
        config=offload_config(args.gpu_budget_gib, args.cpu_ans, "QwenImageTransformerBlock"),
        name=MANAGER,
    )
    start = time.perf_counter()
    generate(pipe, embeddings, args, flextensor.get_offload_manager(MANAGER).iters_before_inference + 2)
    torch.cuda.synchronize()
    print(f"FlexTensor ready in {time.perf_counter() - start:.1f} s")
    setup_peak_gib = torch.cuda.max_memory_allocated() / GIB
    setup_rss_gib = current_rss_gib()

    torch.cuda.reset_peak_memory_stats()
    for index in range(args.repeats):
        image, steps_ms, image_s = timed_image(pipe, embeddings, args)
        digest = hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest()[:16]
        print(
            f"image {index + 1}: {args.steps} steps of {args.width}x{args.height}, "
            f"{statistics.median(steps_ms):.1f} ms per step (range {min(steps_ms):.1f}-{max(steps_ms):.1f}), "
            f"{image_s:.1f} s per image, image sha256 {digest}"
        )
    timed_peak_gib = torch.cuda.max_memory_allocated() / GIB
    print(f"GPU peak allocated: setup {setup_peak_gib:.1f} GiB, timed {timed_peak_gib:.1f} GiB")
    # ru_maxrss is the lifetime peak, including the model load, in KiB on Linux.
    peak_rss_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << 20)
    print(f"Host RSS: peak {peak_rss_gib:.1f} GiB, after setup {setup_rss_gib:.1f} GiB")
    pipe.numpy_to_pil(image)[0].save(args.output)
    print(f"Saved {args.output}")

    # [FlexTensor] Release the offload resources; a one-shot script does not need the weights restored.
    flextensor.release(MANAGER, preserve_model=False)


if __name__ == "__main__":
    main()
