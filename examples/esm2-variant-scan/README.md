<!--
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
-->
# ESM-2 15B Variant-Effect Scan on a 16 GB GPU

ESM-2 protein language models predict the effect of amino-acid substitutions without training on labeled variants.
The masked-marginal method of Meier et al.
([NeurIPS 2021](https://proceedings.neurips.cc/paper/2021/hash/f51338d736f95dd42427296047067694-Abstract.html)),
used in the ESM repository's variant-prediction example, masks one residue at a time and scores each substitution as
`log p(mutant) - log p(wild type)` at the masked position. This example scores all 19 substitutions at every residue
of TEM-1 β-lactamase, the protein in that example.

[ESM-2 15B](https://huggingface.co/biohub/esm2_t48_15B_UR50D), the largest ESM-2 model, takes 30 GB in BF16, so it
does not fit a 16 GB or 24 GB GPU. FlexTensor keeps the weights in host RAM, keeps as many of them on the GPU as the
budget allows, and streams the rest during each forward pass, so the scores are those of the original model. With
`--cpu-ans`, FlexTensor streams those weights losslessly compressed (about 25 % fewer bytes) and decodes them on the
GPU: the scores are bit for bit the same as without compression, and each pass is faster when the PCIe link limits it.

## Quick Start

Install PyTorch with CUDA, then FlexTensor with CPU-ANS, and run the scan.

```bash
# FlexTensor with CPU-ANS: pick the line for your CUDA major.
pip install 'flextensor[compression]>=0.6.0'        # CUDA 13
pip install 'flextensor[compression-cu12]>=0.6.0'   # CUDA 12
cd examples/esm2-variant-scan
pip install -r requirements.txt
python variant_scan.py             # stream the weights as they are
python variant_scan.py --cpu-ans   # stream them with lossless CPU-ANS compression
# On a 16 GB GPU, add --gpu-budget-gib 10 to both commands.
```

Each run writes `variant_scores.csv` with one score per substitution, such as `M1A` (methionine 1 to alanine). The
script prints the median and range of the forward-pass times and the time of each scan, a SHA-256 prefix of the
log-probabilities (equal with and without `--cpu-ans`), the GPU memory peak during setup and during the scans, and the
host RSS at its peak and after setup. Use `--sequence` to scan another protein and `--copies` to set how many masked
copies share one forward pass.

The first forward passes run FlexTensor's discovery and profiling; with `--cpu-ans` they also calibrate and compress
the streamed weights. That one-time setup is printed as `FlexTensor ready in ... s` and is not part of the scan times.

## Requirements

- **GPU:** an NVIDIA GPU with 16 GB or more. The default `--gpu-budget-gib 15` covers FlexTensor's weights on a 24 GB
  or larger card; on a 16 GB card, use `--gpu-budget-gib 10`, which leaves room for activations and for CPU-ANS
  calibration while FlexTensor builds its plan. On a larger GPU with only 16 GB left free, `--gpu-budget-gib 10` with
  the default 4 masked copies per pass peaked at 10.3 GiB of allocated GPU memory without CPU-ANS and 10.1 GiB with
  it (10.1 and 9.9 GiB with `--copies 1`), with bit-identical scores. The table below ran on a 48 GB card.
- **Host RAM:** about 85 GiB at peak while loading: the checkpoint stores FP32 weights, which load as BF16.
- **Disk:** about 61 GB for the checkpoint.
- **CPU-ANS:** Linux with CUDA 12 or 13 and FlexTensor 0.6.0 or later with the `compression` extra
  (`compression-cu12` on CUDA 12). See the [CPU-ANS guide](../../docs/how-to/lossless-compression.md) for the
  requirements and its validation limits.

## Checkpoints and Data

| Resource | License | Gated | Download |
| --- | --- | --- | --- |
| [biohub/esm2_t48_15B_UR50D](https://huggingface.co/biohub/esm2_t48_15B_UR50D) | MIT | No | about 61 GB |
| TEM-1 β-lactamase sequence, [UniProtKB P62593](https://www.uniprot.org/uniprotkb/P62593/entry) | CC BY 4.0 | No | in the script |

The checkpoint downloads from the Hugging Face Hub on the first run, without a login.

## When CPU-ANS Pays Off

Every forward pass streams the same weights, but its computation grows with the number of masked copies it carries
(`--copies`). CPU-ANS shortens a pass only while streaming takes longer than that computation. At a 15 GiB budget,
each pass streams about 15.4 GB (11.6 GB compressed), which takes about 0.57 s on a PCIe Gen4 x16 link: with 1–4
copies per pass the link limits the pass and CPU-ANS shortens it by about 10 %; with 8 copies the computation hides
the stream, decoding only adds work, and CPU-ANS is 5 % slower.

Fewer copies per pass also mean more passes per scan. On the L40 below, the fastest full scan of TEM-1 is 8 copies per
pass without CPU-ANS (31.9 s, against 37.0 s for 4 copies with CPU-ANS). CPU-ANS pays off when each request stays a
small pass, for example when you score the substitutions at a few positions rather than the whole sequence. Compare
both modes for your sequence length and `--copies` before you choose.

## Measured

**Note:** The results in this README are provided for information only and are not official NVIDIA performance
results. They were measured on development machines without controlled temperature, power supply or GPU clock
settings, and performance varies with hardware, configuration, temperature and load. They should not be used for
performance claims or hardware comparisons.

| GPU, link | Budget | Copies per pass | Runs × scans | Raw pass | CPU-ANS pass | Change | Scan, raw → CPU-ANS | Scores | GPU peak setup / timed | Host RSS peak / after setup |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L40 48 GB, Gen4 x16 | 15 GiB | 1 | 3 × 1 | 562.5 ms | 508.3 ms | −9.6 % | 160.9 s → 145.4 s | bit-identical | 15.1 / 15.1 GiB raw, 14.7 / 14.8 GiB CPU-ANS | 85.3 / 23.9 GiB raw, 85.3 / 21.2 GiB CPU-ANS |
| L40 48 GB, Gen4 x16 | 15 GiB | 2 | 3 × 1 | 564.0 ms | 505.7 ms | −10.3 % | 80.7 s → 72.3 s | bit-identical | 15.1 / 15.2 GiB raw, 14.8 / 14.9 GiB CPU-ANS | 85.3 / 24.0 GiB raw, 85.3 / 21.1 GiB CPU-ANS |
| L40 48 GB, Gen4 x16 | 15 GiB | 4 | 3 × 1 | 567.8 ms | 513.5 ms | −9.6 % | 40.9 s → 37.0 s | bit-identical | 15.1 / 15.3 GiB raw, 14.7 / 15.0 GiB CPU-ANS | 85.3 / 24.0 GiB raw, 85.3 / 21.1 GiB CPU-ANS |
| L40 48 GB, Gen4 x16 | 15 GiB | 8 | 3 × 1 | 889.6 ms | 935.5 ms | +5.2 % | 31.9 s → 33.5 s | bit-identical | 15.0 / 15.4 GiB raw, 13.1 / 13.5 GiB CPU-ANS | 85.3 / 24.0 GiB raw, 85.3 / 22.4 GiB CPU-ANS |

Each run is a fresh process with its own discovery and profiling and one full scan (286 residues); raw and CPU-ANS runs
alternate. Times are the median over runs of each scan's median pass; runs differed by at most 1.0 % with 1–4 copies
and 2.1 % with 8. GPU peaks are allocated memory during setup and during the scan. Setup took 21–30 s without CPU-ANS
(71 s in the first run, which read the checkpoint from disk) and 34–44 s with it. CPU-ANS compressed all 47 streamed
blocks, 15.4 GB to 11.6 GB per pass (17.2 GB to 13.0 GB with 8 copies). Host RSS peaked at 85.3 GiB while loading and
held 24 GiB after setup without CPU-ANS, 21–22 GiB with it. Software: NGC PyTorch 25.12 container (PyTorch 2.10, CUDA
13.1), transformers 5.23.0, nvCOMP 6.0.0.12.

## How It Works

- **What streams.** `include_patterns=["class:EsmLayer"]` lets FlexTensor manage each transformer layer. The
  embeddings and the language-model head stay on the GPU.
- **Budget.** `--gpu-budget-gib` sets `max_gpu_mem_fraction`, the share of the GPU's memory that FlexTensor may use.
  FlexTensor keeps as many weights on the GPU as fit and streams the rest.
- **Batches.** Each forward pass carries `--copies` copies of the sequence, each with a different residue masked. The
  last pass wraps around to the first residues so that every pass has the same shape, and scores only new residues.
- **Compression.** `--cpu-ans` sets `cpu_ans_enabled=True`. CPU-ANS needs host-registered pinned memory and a block
  transfer mode, both FlexTensor defaults. FlexTensor checks every compressed block byte for byte against the original.
- **Cleanup.** `flextensor.release(..., preserve_model=False)` frees the offload resources without restoring the
  weights, which a one-shot script does not need.

## Troubleshooting

- **Out of memory:** lower `--gpu-budget-gib` or `--copies`.
- **CPU-ANS fails to initialize:** install exactly one nvCOMP variant through the `compression` or `compression-cu12`
  extra; see the [CPU-ANS guide](../../docs/how-to/lossless-compression.md).
- For general tips, see the [Troubleshooting Guide](../../docs/how-to/troubleshooting.md).
