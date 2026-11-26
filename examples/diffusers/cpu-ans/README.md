<!--
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
-->
# Qwen-Image-2512 with Lossless CPU-ANS Streaming

Generate images with [Qwen-Image-2512](https://huggingface.co/Qwen/Qwen-Image-2512) on a GPU that cannot hold its
transformer. The transformer takes 41 GB in BF16, so it does not fit a 24, 32 or 40 GB GPU, let alone with room for
activations. FlexTensor keeps it in host RAM and streams its 60 blocks to the GPU in every denoising step, so the
images are those of the original BF16 model.

With `--cpu-ans`, FlexTensor streams the blocks losslessly compressed (about 25 % fewer bytes) and decodes them on the
GPU. The images are bit for bit the same as without compression. Each step is faster when the PCIe link limits it,
as for 1024×1024 images on a PCIe Gen4 x16 link; where the computation hides the stream, CPU-ANS only adds decoding
work.

## Quick Start

Install PyTorch with CUDA, then FlexTensor with CPU-ANS, and generate an image.

```bash
# FlexTensor with CPU-ANS: pick the line for your CUDA major.
pip install 'flextensor[compression]>=0.6.0'        # CUDA 13
pip install 'flextensor[compression-cu12]>=0.6.0'   # CUDA 12
cd examples/diffusers/cpu-ans
pip install -r requirements.txt
python qwen_image.py             # stream the blocks as they are
python qwen_image.py --cpu-ans   # stream them with lossless CPU-ANS compression
# On a 16 GB GPU, add --stream-text-encoder --gpu-budget-gib 9 to both commands; on a 12 GB GPU, --gpu-budget-gib 5.
```

The script generates one 1024×1024 image with the model card's other settings (50 steps, true classifier-free
guidance 4.0, seed 42) and saves it to `qwen_image.png`. It prints the median and range of the denoising-step times,
the time per image, a SHA-256 prefix of the image (equal with and without `--cpu-ans`), the GPU memory peak during
setup and during the timed image, and the host RSS at its peak and after setup. Use `--prompt`, `--width`, `--height`
and `--steps` to change the image.

The script first encodes the prompts with the text encoder on the GPU and frees it. A short first image then runs
FlexTensor's discovery and profiling; with `--cpu-ans` it also calibrates and compresses the streamed blocks. That
one-time setup is printed as `FlexTensor ready in ... s` and is not part of the timed image.

## Requirements

- **GPU:** an NVIDIA GPU with 24 GB or more, or 12 GB or more with `--stream-text-encoder`. By default the 16.6 GB
  text encoder runs on the GPU before the transformer. The default `--gpu-budget-gib 14` covers FlexTensor's blocks;
  activations and the VAE decode come on top of it (measured peak 18.5 GiB at 1024×1024 and 20.4 GiB at 1664×928).
  With `--stream-text-encoder`, FlexTensor also streams the text encoder's decoder layers under the same budget; its
  embeddings, vision tower and output head (about 3.3 GiB) stay on the GPU on top of the budget. On a larger GPU with
  only 16 GB left free, a 1024×1024 image finished with `--gpu-budget-gib 9` (peak 13.5 GiB allocated), and with
  12 GB free with `--gpu-budget-gib 5` (peak 9.5 GiB), with and without `--cpu-ans` and with the same image as at the
  default budget; without the flag, the text encoder did not fit at either level.
- **Host RAM:** 96 GB or more; the measured peak was 65–76 GiB RSS, because the transformer loads to host RAM before
  streaming.
- **Disk:** about 58 GB for the checkpoint.
- **CPU-ANS:** Linux with CUDA 12 or 13 and FlexTensor 0.6.0 or later with the `compression` extra
  (`compression-cu12` on CUDA 12). See the [CPU-ANS guide](../../../docs/how-to/lossless-compression.md) for the
  requirements and its validation limits.

## Checkpoints

| Checkpoint | License | Gated | Download |
| --- | --- | --- | --- |
| [Qwen/Qwen-Image-2512](https://huggingface.co/Qwen/Qwen-Image-2512) (transformer, text encoder, VAE) | Apache 2.0 | No | about 58 GB |

The checkpoint downloads from the Hugging Face Hub on the first run, without a login.

## When CPU-ANS Pays Off

CPU-ANS shortens a step only when streaming the blocks takes longer than the computation that hides it. The
computation grows with the image size, so fewer pixels leave more of the step waiting for the link. At 1024×1024 and
a 14 GiB budget on a PCIe Gen4 x16 link (about 26 GB/s), streaming limits the step and CPU-ANS shortens it by 11 %. A
larger image, such as the model card's 1664×928, carries enough computation to hide the stream: CPU-ANS then made the
step about 7 % slower on that link and about 6 % slower on a PCIe Gen5 x16 link (about 48 GB/s), while it lowered the
GPU memory peak (by 2.7 GiB and 6.5 GiB in the runs below). Compare both modes on your machine before you choose.

## Measured

**Note:** The results in this README are provided for information only and are not official NVIDIA performance
results. They were measured on development machines without controlled temperature, power supply or GPU clock
settings, and performance varies with hardware, configuration, temperature and load. They should not be used for
performance claims or hardware comparisons.

| GPU, link | Budget | Image, steps | Runs | Raw step | CPU-ANS step | Change | Image |
| --- | --- | --- | --- | --- | --- | --- | --- |
| L40 48 GB, Gen4 x16 | 14 GiB | 1024×1024, 20 | 3 | 2061.5 ms | 1835.2 ms | −11.0 % | bit-identical |
| L40 48 GB, Gen4 x16 | 14 GiB | 1664×928, 50 | 1 | 2662.2 ms | 2842.5 ms | +6.8 % | bit-identical |
| RTX 5090 32 GB, Gen5 x16 | 22 GiB | 1664×928, 10 | 3 | 1318.0 ms | 1399.6 ms | +6.2 % | bit-identical |

Each run is a fresh process with its own discovery and profiling and one timed image. Step times are the median step
of that image, then the median over runs, which differed by at most 0.5 %. CPU-ANS compressed all 59 streamed blocks,
27.2 GB to 20.6 GB per transformer call at 1024×1024 on the L40. GPU peak allocated during the timed image: on the
L40 18.4–20.4 GiB without CPU-ANS and 17.7–18.3 GiB with it; on the RTX 5090 18.2–18.6 GiB and 12.0–13.1 GiB.
Software: NGC PyTorch 25.12 container (PyTorch 2.10, CUDA 13.1), diffusers 0.43.0, transformers 5.23.0, nvCOMP
6.0.0.12.

## How It Works

- **Two phases.** The pipeline loads without its transformer, encodes the prompt and the negative prompt with the
  text encoder on the GPU, and frees the text encoder. The transformer then loads to host RAM.
- **Text encoder.** By default the whole 16.6 GB text encoder moves to the GPU. With `--stream-text-encoder`,
  `include_patterns=["class:Qwen2_5_VLDecoderLayer"]` lets a second FlexTensor manager stream its decoder layers under
  the same budget, without CPU-ANS; the script releases that manager before the transformer loads. The timed steps
  use the same prompt embeddings either way. At the default budget, the flag made prompt encoding a few seconds longer
  and left the denoising steps unchanged.
- **What streams.** `include_patterns=["class:QwenImageTransformerBlock"]` lets FlexTensor manage each of the 60
  transformer blocks. The transformer's input and output layers and the VAE stay on the GPU.
- **Execution device.** Diffusers takes the device to run on from the first component with weights; once the text
  encoder is freed, that is the transformer, whose streamed weights stay in host RAM. The script's pipeline subclass
  names the GPU instead.
- **Budget.** `--gpu-budget-gib` sets `max_gpu_mem_fraction`, the share of the GPU's memory that FlexTensor may use.
  FlexTensor keeps as many blocks resident as fit and streams the rest.
- **Compression.** `--cpu-ans` sets `cpu_ans_enabled=True`. CPU-ANS needs host-registered pinned memory and a block
  transfer mode, both FlexTensor defaults. FlexTensor checks every compressed block byte for byte against the original.
- **Cleanup.** `flextensor.release(..., preserve_model=False)` frees the offload resources without restoring the
  weights, which a one-shot script does not need.

## Troubleshooting

- **Out of memory in the VAE decode:** lower `--gpu-budget-gib` or the image size; FlexTensor keeps its streaming
  buffers on the GPU while the VAE decodes.
- **`OfflineModeIsEnabled` with `HF_HUB_OFFLINE=1`:** Diffusers 0.43 queries the Hub about sharded checkpoints even
  when every file is cached, so run with the Hub reachable.
- **CPU-ANS fails to initialize:** install exactly one nvCOMP variant through the `compression` or `compression-cu12`
  extra; see the [CPU-ANS guide](../../../docs/how-to/lossless-compression.md).
- For general tips, see the [Troubleshooting Guide](../../../docs/how-to/troubleshooting.md).
