<!--
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
-->
# Fit a BF16 70B reward model on one A100 80GB with ANS

On one A100-SXM4-80GB, FlexTensor in latency mode scored **two 2,560-token inputs** with
[nvidia/Llama-3.3-Nemotron-70B-Reward-Principle][model] in BF16 using lossless CPU-ANS. With CPU-ANS disabled and
the same engine settings, vLLM ran out of GPU memory during its 16,384-token startup profiling pass, before it scored
either input. Each input contains a question, a candidate answer, and a correctness principle. vLLM performs the prefill
and generates one token per input.

[model]: https://huggingface.co/nvidia/Llama-3.3-Nemotron-70B-Reward-Principle

**Note:** The results in this README are provided for information only and are not official NVIDIA performance
results. They were measured on development machines without controlled temperature, power supply or GPU clock
settings, and performance varies with hardware, configuration, temperature and load. They should not be used for
performance claims or hardware comparisons.

| FlexTensor on one GPU (TP=1, latency mode) | Outcome in two independent attempts | Estimated GPU memory for the plan | Median time per batch |
| --- | --- | ---: | ---: |
| ANS disabled | CUDA OOM at startup both times | 72.16 GiB | — |
| ANS enabled | Scored both inputs both times | 60.13 GiB | 3.045 s |

**Why ANS made the model fit.** In latency mode, FlexTensor keeps weights in CPU memory when it expects to fetch
them while the GPU computes an earlier layer. Each mode built its own plan from a separate five-iteration prefill
profile. With ANS, the planner estimated that transferring compressed weights and restoring them
to BF16 on the GPU would take less time than transferring the original weights. That let it offload more weights
while earlier layers were computing, reducing the GPU memory needed for resident weights.

The scoring batch contained 5,120 input tokens (two prompts of 2,560 tokens each). Before scoring, vLLM ran a
synthetic memory-profiling pass at the engine's configured batch limit (`max_num_batched_tokens=16384`), which the
benchmark held fixed across input sizes. With ANS disabled, vLLM ran out of memory during that pass, before
allocating the KV cache or scoring either prompt. The ANS latency in the table is the median of 20 batches
after five warmups.

## Run the example

Use one A100 80GB and allow about 150 GB of disk space for the checkpoint cache. Staging the BF16 decoder weights
alone used about 129 GiB of host RAM. Allow additional memory for packing and compression. The minimum host RAM
required to complete the example has not been measured.

The benchmark used the CUDA 13 `vllm/vllm-openai:v0.20.2` image with `--ipc=host --ulimit memlock=-1`.
Inside that container, install FlexTensor 0.6.x with the CUDA 13 compression extra.

```bash
python3 -m pip install 'flextensor[compression]~=0.6.0'
python3 -m pip check
```

For a compatible CUDA 12 environment, use `'flextensor[compression-cu12]~=0.6.0'` in the install command.
For installation from a source checkout, see the [compression guide](../../docs/how-to/lossless-compression.md#requirements).

From the repository root, run the example to score both answers with ANS enabled:

```bash
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8
unset FT_MAX_GPU_MEM_FRACTION
python3 examples/ans-reward/vllm_benchmark.py
```

The script collects a fresh prefill profile in a temporary directory, then loads the model again, applies the
latency plan, and prints a score for each answer. The model revision, two 2,560-token prompts, and 6 GiB KV cache
are fixed to the settings used for the table.

To reproduce the comparison, use the single optional flag. Each command collects its own profile. Run them one at a
time and avoid other heavy CPU-to-GPU transfers on the same host during profiling. Competing transfers can lower the
measured bandwidth and cause FlexTensor to keep more weights on the GPU. A successful benchmark prints the median
batch latency after five warmups and 20 timed batches, the peak GPU memory allocated by PyTorch during those batches,
and the two scores.

```bash
python3 examples/ans-reward/vllm_benchmark.py --benchmark ans
python3 examples/ans-reward/vllm_benchmark.py --benchmark raw
```

At the measured settings the raw command runs out of GPU memory during inference engine startup after profile
collection. The worker logs report `refreshed profile saved` with `samples=5` on collection and
`saved profile statistics accepted` when applying the profile. The ANS run also reports `CPU-ANS ready` with
nonzero compressed blocks.
