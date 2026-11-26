# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cosmos3-Nano FP8 text-to-video on a 12 GB GPU with FlexTensor weight streaming.

The first run profiles the transformer and saves the offload plan to --profile-dir; later runs reuse it.
"""

import argparse
import json
import time
from pathlib import Path

import modelopt.torch.quantization.backends.fp8_per_tensor_gemm  # noqa: F401 - registers the FP8 GEMM
import torch
from diffusers import Cosmos3OmniPipeline
from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler
from diffusers.utils import export_to_video
from huggingface_hub import hf_hub_download
from modelopt.torch.opt import enable_huggingface_checkpointing

# [FlexTensor] Import FlexTensor modules
import flextensor
from flextensor import OffloadConfig

MODEL_ID = "nvidia/Cosmos3-Nano-FP8"
REVISION = "9d45b0910219989a76c56aae82a08007bc1b597e"

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--profile-dir", type=Path, default=Path("cosmos3_profile"))
parser.add_argument("--output", type=Path, default=Path("cosmos3_t2v.mp4"))
args = parser.parse_args()


def load_asset(name: str) -> str:
    return json.dumps(json.loads(Path(hf_hub_download(MODEL_ID, f"assets/{name}", revision=REVISION)).read_text()))


# Restore the ModelOpt FP8 quantizers while loading; every component stays on CPU.
enable_huggingface_checkpointing()
pipe = Cosmos3OmniPipeline.from_pretrained(MODEL_ID, revision=REVISION, dtype=torch.bfloat16)
pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=10.0, use_karras_sigmas=False)
pipe.vae.to("cuda")
pipe.vae.enable_tiling()  # the 189-frame decode does not fit next to the streamed transformer otherwise

# [FlexTensor] Stream the decoder layers instead of pipe.to("cuda"); reuse the plan after the first run.
config = OffloadConfig(include_patterns=["class:Cosmos3VLTextMoTDecoderLayer", "embed_tokens", "lm_head"])
# [FlexTensor] Offloading manages pipe.transformer in place. Keep the original object in the pipeline rather than
# the returned proxy, so Diffusers still sees the Cosmos3 class and applies the checkpoint's FP8 W8A16/W8A8 schedule.
profiled = (args.profile_dir / "profile.json").is_file()
if profiled:
    flextensor.offload_from_profile(pipe.transformer, str(args.profile_dir), config=config, name="cosmos3")
else:
    flextensor.offload(pipe.transformer, config=config, name="cosmos3")

start = time.perf_counter()
video = pipe(
    prompt=load_asset("example_t2v_prompt.json"),
    negative_prompt=load_asset("negative_prompt.json"),
    num_frames=189,
    height=480,
    width=848,
    fps=24.0,
    num_inference_steps=35,
    guidance_scale=6.0,
    add_resolution_template=False,
    add_duration_template=False,
    generator=torch.Generator(device="cuda").manual_seed(123),
).video
print(f"Generated {len(video)} frames in {time.perf_counter() - start:.1f} s")

# [FlexTensor] Save the plan from the first run, then release the offload resources.
if not profiled:
    flextensor.save_profile(str(args.profile_dir), name="cosmos3")
export_to_video(video, str(args.output), fps=24, macro_block_size=1)
flextensor.release("cosmos3")
