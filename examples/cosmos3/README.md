<!--
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
-->
# Cosmos3-Nano FP8 Text-to-Video on a 12 GB GPU

Run [Cosmos3-Nano-FP8](https://huggingface.co/nvidia/Cosmos3-Nano-FP8) text-to-video with the stock Diffusers
`Cosmos3OmniPipeline` on a 12–16 GB GPU. The FP8 transformer alone is about 15 GiB, so `pipe.to("cuda")` runs out of
memory even on a 16 GB card. FlexTensor keeps the transformer in host RAM and streams its decoder layers to the GPU
during each step: one short script, no patch to Cosmos or Diffusers.

## Quick Start

Install PyTorch with CUDA. The model downloads without a Hugging Face login, but the safety checker
(`cosmos-guardrail`) needs the gated `nvidia/Cosmos-1.0-Guardrail`: accept its license on the Hugging Face Hub and log
in (`hf auth login`). Then:

```bash
cd examples/cosmos3
pip install -r requirements.txt
python t2v.py   # first run: profiles the transformer and saves the plan to cosmos3_profile/
python t2v.py   # later runs: reuse the saved plan
```

Each run writes `cosmos3_t2v.mp4` (189 frames, 848×480, 24 fps) and prints the generation time.

## How It Works

- **FP8 restore.** `enable_huggingface_checkpointing()` and the ModelOpt FP8 GEMM import restore the checkpoint's FP8
  layers while loading. All components load on CPU; only the VAE moves to the GPU, with tiled decode, so the 189-frame
  decode fits next to the streamed transformer.
- **What is offloaded.** `include_patterns=["class:Cosmos3VLTextMoTDecoderLayer", "embed_tokens", "lm_head"]` traps each
  decoder layer. The layers sit in a `ModuleList` whose own `forward` never runs, so the default `"*"` would leave them
  on CPU.
- **Keep the original module.** The script calls `flextensor.offload(pipe.transformer, ...)` and keeps
  `pipe.transformer` as it is. Diffusers reads the checkpoint's FP8 schedule (W8A16 on the first and last 3 steps, W8A8
  in between) through the transformer's class; assigning the returned wrapper to `pipe.transformer` would hide it.
- **Profile reuse.** The first run profiles the transformer and saves the offload plan with `flextensor.save_profile()`.
  Later runs load it with `flextensor.offload_from_profile()` and start in inference mode. The plan depends on the free
  GPU memory, so profile again on a different card.

## Troubleshooting

- **`libxcb.so.1` on import (headless servers):** `cosmos-guardrail` installs GUI `opencv-python`; replace it with
  `opencv-python-headless`.
- **`cannot import name 'FqnToConfig'` in an NVIDIA PyTorch container:** the bundled `torchao` is older than
  Diffusers 0.41 expects; `pip uninstall torchao`.
- **Out of memory in the VAE decode:** keep `pipe.vae.enable_tiling()`; FlexTensor keeps its streaming buffers on the
  GPU while the VAE decodes.
- **Different video than expected:** the sample depends on library versions (for example `transformers` and
  `imageio-ffmpeg`), not only on the seed.
