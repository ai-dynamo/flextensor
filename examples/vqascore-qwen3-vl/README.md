<!--
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
-->
# VQAScore with Qwen3-VL-32B on a 40 GB GPU

[VQAScore](https://arxiv.org/abs/2404.01291) (Lin et al., ECCV 2024) measures how well an image matches a text prompt.
It asks a vision-language model `Does this figure show "{prompt}"? Please answer yes or no.` and takes the probability
of the answer `Yes`, the same question and answer as the `t2v_metrics` library's VQAScore. Each score is one forward
pass over the image and the question; nothing is generated.

[Qwen3-VL-32B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct) takes 67 GB in BF16, so it does not fit a
40 GB GPU. FlexTensor keeps the weights in host RAM and streams the language model's decoder layers to the GPU during
each pass, so the scores are those of the original BF16 model, not of a quantized copy. With `--cpu-ans`, FlexTensor
streams the layers losslessly compressed (about 25 % fewer bytes) and decodes them on the GPU: the logits are bit for
bit the same as without compression, and each score is faster when the PCIe link limits the pass.

## Quick Start

Install PyTorch and torchvision with CUDA, then FlexTensor with CPU-ANS, and score an image (here `fox.png`) against the
prompt it was made from.

```bash
# FlexTensor with CPU-ANS: pick the line for your CUDA major.
pip install 'flextensor[compression]>=0.6.0'        # CUDA 13
pip install 'flextensor[compression-cu12]>=0.6.0'   # CUDA 12
cd examples/vqascore-qwen3-vl
pip install -r requirements.txt
python vqascore.py --prompt "A red fox reading a newspaper on a park bench in autumn" fox.png
python vqascore.py --prompt "A red fox reading a newspaper on a park bench in autumn" --cpu-ans fox.png
```

Pass several images to score each against the same prompt, for example to rank candidates from an image generator.
The script prints, per image, the VQAScore, the median and range of `--repeats` timed scores after one warm-up score,
and a SHA-256 prefix of the logits (equal with and without `--cpu-ans`). It then prints the GPU memory peak during
setup and during the timed scores, and the host RSS at its peak and after setup.

The first forward passes run FlexTensor's discovery and profiling; with `--cpu-ans` they also calibrate and compress
the streamed layers. That one-time setup is printed as `FlexTensor ready in ... s` and is not part of the scores.
Two warnings during setup are expected at the default budget: that weight transfers make each pass slower, because
the example streams most layers on purpose, and, with `--cpu-ans`, that `ans_memory_accounting=False`, because the
plan already reserves the codec's GPU memory.

## Requirements

This example targets a workstation: a GPU with 40 GB or more and 64 GB of host RAM.

- **GPU:** an NVIDIA GPU with 40 GB or more at the default `--gpu-budget-gib 30`. The budget covers FlexTensor's
  weights; activations come on top of it (about 5 GiB for a 1664×928 image), so on another card set the budget
  about 6 GiB below its memory.
- **Host RAM:** 64 GB, which leaves room for the system and the page cache. With transformers 5.24.1, the weights stay
  in the memory-mapped checkpoint files until FlexTensor copies the streamed layers into pinned host memory. Under hard
  memory limits without swap, the example ran with 32 GiB; `--cpu-ans` needed 40 GiB to compress the layers (at
  32 GiB it keeps them uncompressed and logs a warning). After setup the process holds about 31 GiB, or 25 GiB with
  `--cpu-ans`. The host RSS peak that the script prints, up to about 95 GiB, also counts the mapped checkpoint pages,
  which the kernel can drop.
- **Disk:** about 67 GB for the checkpoint.
- **CPU-ANS:** Linux with CUDA 12 or 13 and FlexTensor 0.6.0 or later with the `compression` extra
  (`compression-cu12` on CUDA 12). See the [CPU-ANS guide](../../docs/how-to/lossless-compression.md) for the
  requirements and its validation limits.

## Checkpoints

| Checkpoint | License | Gated | Download |
| --- | --- | --- | --- |
| [Qwen/Qwen3-VL-32B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct) | Apache 2.0 | No | about 67 GB |

The checkpoint downloads from the Hugging Face Hub on the first run, without a login.

## When CPU-ANS Pays Off

CPU-ANS shortens a pass only when streaming the weights takes longer than the computation that hides it. Per score,
FlexTensor streams the layers that do not fit the budget: at 30 GiB on a 40 GB A100, about 32 GB, which takes about
1.2 s on a PCIe Gen4 x16 link, while the computation takes about 0.5–0.7 s. Compression moves about 25 % fewer bytes,
and the A100 decodes them fast enough to keep most of that gain.

The gain shrinks when the link is faster (PCIe Gen5) or the budget is larger, because less of the pass waits for
weights. When the computation already hides the stream, decoding only adds work and CPU-ANS can be a few percent
slower: run without `--cpu-ans` there. Compare both modes on your card with `--repeats` before you choose.

## Measured

**Note:** The results in this README are provided for information only and are not official NVIDIA performance
results. They were measured on development machines without controlled temperature, power supply or GPU clock
settings, and performance varies with hardware, configuration, temperature and load. They should not be used for
performance claims or hardware comparisons.

| GPU, link | Budget | Image | Runs × scores | Raw | CPU-ANS | Change | Logits | GPU peak setup / timed | Host RSS peak / after setup |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A100 40 GB PCIe, Gen4 x16 | 30 GiB | 1664×928 | 3 × 5 | 1335.8 ms | 1103.5 ms | −17.4 % | bit-identical | 34.5 / 34.6 GiB raw, 34.5 / 34.5 GiB CPU-ANS | 90.3 / 31.1 GiB raw, 94.5 / 24.3 GiB CPU-ANS |
| A100 40 GB PCIe, Gen4 x16 | 30 GiB | 1024×1024 | 3 × 5 | 1287.1 ms | 1052.5 ms | −18.2 % | bit-identical | (same processes) | (same processes) |

Each run is a fresh process with its own discovery and profiling; raw and CPU-ANS runs alternate. Times are the median
over runs of each run's median score (one warm-up, then 5 timed scores per image), after FlexTensor's setup; runs
differed by at most 0.6 %. GPU peaks are allocated memory during setup and during the timed scores. Setup took about
44 s without CPU-ANS and 69 s with it. CPU-ANS compressed all 63 streamed layers, about 32.1 GB to 24.2 GB per pass.
Host RSS peaked at 90–95 GiB during setup and held 31 GiB after it without CPU-ANS, 24 GiB with it. Software: NGC
PyTorch 25.12 container (PyTorch 2.10, CUDA 13.1), transformers 5.23.0, nvCOMP 6.0.0.12.

## How It Works

- **What streams.** `include_patterns=["class:Qwen3VLTextDecoderLayer"]` lets FlexTensor manage each decoder layer of
  the language model. The vision encoder, the embeddings and the output head stay on the GPU.
- **Budget.** `--gpu-budget-gib` sets `max_gpu_mem_fraction`, the share of the GPU's memory that FlexTensor may use.
  FlexTensor keeps as many layers resident as fit and streams the rest.
- **Compression.** `--cpu-ans` sets `cpu_ans_enabled=True`. CPU-ANS needs host-registered pinned memory and a block
  transfer mode, both FlexTensor defaults. FlexTensor checks every compressed block byte for byte against the original.
- **Cleanup.** `flextensor.release(..., preserve_model=False)` frees the offload resources without restoring the
  weights, which a one-shot script does not need.

## Troubleshooting

- **Out of memory:** lower `--gpu-budget-gib`, or score smaller images: the image size sets the number of vision
  tokens and with it the activations.
- **CPU-ANS fails to initialize:** install exactly one nvCOMP variant through the `compression` or `compression-cu12`
  extra; see the [CPU-ANS guide](../../docs/how-to/lossless-compression.md).
- For general tips, see the [Troubleshooting Guide](../../docs/how-to/troubleshooting.md).
