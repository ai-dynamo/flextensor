<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->
# LTX shared-stage L1 validation

Run the real LipDub and Outpaint service classes with private and shared GPU
buffers. This suite validates the FlexTensor/LTX integration; HTTP routing and
queueing are covered separately by the serving tests. It uses the public CLI
parser, profile builder, service constructor and generation methods, including
Outpaint's coordinated per-rank generation path.

Small-model tests cannot catch an upstream pipeline exposing one `stage` object
(LipDub) instead of separate `stage_1` and `stage_2` objects (Outpaint). This is
why L1 uses the full checkpoints, with a short synthetic video and stereo audio.
No external video dataset is required.

## What passes and what fails

Each case runs profiling, private serving and shared serving in separate
processes. Both serving modes restore the same profiles and use the same local
checkpoint paths. After warmup, requests use seeds 123, 456 and 123. A failure is
injected inside stage 1's claim before the last request, which must recover.

Both modes warm up twice: once to populate lazy caches, then with both stages
resident. Private mode loads stage 2 only after the first stage-1 invocation;
shared mode restores both stages before generation. Comparing only their first
invocations would therefore compare different cache states. Startup memory is
the maximum across construction and both warmups, with each phase also recorded
separately. The memory tolerance stays 64 MiB.

The test fails on:

- Missing/different stage latents, nonfinite values, or numerical mismatch
  (`rtol=atol=1e-3`) in video or audio latents on any rank.
- Different decoded video shapes/frame counts, or any frame below 40 dB PSNR
  against the private-buffer result. The repeated seed must reproduce its latents.
- Missing stage execution, separate GPU allocations in shared mode, or no reduction
  in managed GPU storage compared with private mode.
- Changed pool addresses across requests, a pool retained after cleanup, a shared startup or inference
  peak more than 64 MiB above private mode, or idle GPU memory varying by more
  than 64 MiB across measured requests and recovery.

Thresholds are fixed gates, not values learned from the candidate; do not loosen
them merely to make a failing run green. Timing and memory are recorded on each rank.
Diagnostic latent copies add synchronization, so times are not a throughput benchmark.

## Measured GPU memory

Full-checkpoint L1 passed for LipDub CP1 and Outpaint CP1/CP2/CP4 with
PyTorch/TorchAudio 2.8.0, CUDA 12.8, text offloading and 49-frame 256×256 inputs.
Each private/shared pair used the same profiles, two warmups and seeds 123, 456, 123.
Values below are GiB **per GPU**, with identical measurements across ranks in each multi-GPU run.

| Case | GPU | Stage buffers: private → shared | Peak allocated: private → shared | Peak saved |
| --- | --- | --- | --- | --- |
| LipDub CP1 | A100 80 GB | 2.083 → 1.042 | 41.635 → 40.579 | 1.056 |
| Outpaint CP1 | A100 80 GB | 2.145 → 1.088 | 41.661 → 40.591 | 1.070 |
| Outpaint CP2 | H100 80 GB | 2.497 → 1.252 | 41.672 → 40.414 | 1.259 |
| Outpaint CP4 | RTX PRO 6000 Blackwell Server Edition 96 GB | 2.732 → 1.440 | 40.301 → 38.995 | 1.306 |

Stage-buffer sizes come from the private layout allocations and the shared pool.
Peak values are the maximum of the three request `peak_bytes` measurements
(`torch.cuda.max_memory_allocated()`); startup peaks matched those maxima in these runs.
This is allocated tensor memory, not allocator-reserved memory or total device usage.
Results depend on the profiles, hardware and request size; they do not establish
production-resolution memory requirements or throughput. CP8 remains outside the CI matrix.

## Setup and run

Use the listed PyTorch image, at least 80 GiB VRAM per GPU, and enough host
RAM/disk for two 22B stage copies, pinned weights, Gemma and checkpoints. Budget
at least 192 GiB host RAM for CP1 and more for multiple ranks; memory is not
shared between ranks in this suite. The first run must establish actual resource
requirements for the selected runner. Set `HF_HOME` to reuse a model cache.
The suite uses system `ffmpeg` when available, otherwise the executable bundled
with its `imageio-ffmpeg` dependency. No system package installation is needed
to generate the synthetic input video and audio.

CI uses `pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime` with PyTorch and
TorchAudio pinned to 2.8.0, within LTX's supported `torch~=2.7` range.
The image supplies matching CUDA wheels. Mixing a release TorchAudio wheel
with an NGC alpha PyTorch build can pass dependency resolution but fail to
import with an undefined symbol. See the
[TorchAudio compatibility matrix](https://docs.pytorch.org/audio/stable/installation.html#compatibility-matrix).
PyTorch 2.8 also supplies NCCL 2.27.3 instead of 2.26.2, avoiding the
[multi-GPU Blackwell illegal-memory-access issue](https://github.com/pytorch/pytorch/issues/152780)
seen during context-parallel collectives with the older stack.
The launcher imports both LTX pipelines before downloading models, so binary
dependency failures are reported before profiling or starting multiple ranks.

The requirements pin upstream LTX before the LipDub-to-Dub-It rename, using a
source archive so the runtime image does not need Git. This also keeps both
example APIs reproducible; testing a newer API is a separate change.
The LipDub LoRA is downloaded from `Lightricks/LTX-2.3-22b-IC-LoRA-DubIt` as
`ltx-2.3-22b-ic-lora-dubit-0.9.safetensors`, pinned to the upstream
[file-rename revision](https://huggingface.co/Lightricks/LTX-2.3-22b-IC-LoRA-DubIt/commit/1456334c3d69924de5083e553733b108ed1147f2).
The `lipdub_lora` manifest key and the pinned `LipDubPipeline` API stay the same.

From the repository root, in a dedicated Python environment:

```bash
uv pip install --group test -e . -r tests/integration/L1_example_ltx_shared/requirements.txt
export LTX_TEST_ASSETS=/path/to/local-models.json
export LTX_TEST_RESULTS_DIR=/path/to/results
PYTEST_MARKER=gpu_count_1 tests/integration/L1_example_ltx_shared/test.sh
```

The manifest contains existing absolute paths:

```json
{
  "distilled_checkpoint_path": "/models/ltx-2.3-22b-distilled-1.1.safetensors",
  "spatial_upsampler_path": "/models/ltx-2.3-spatial-upscaler-x2-1.1.safetensors",
  "gemma_root": "/models/gemma",
  "lipdub_lora": "/models/ltx-2.3-22b-ic-lora-lipdub-0.9.safetensors",
  "outpaint_lora": "/models/ltx-2.3-22b-ic-lora-outpaint.safetensors"
}
```

Alternatively, explicitly set `LTX_ACCEPT_EXTERNAL_LICENSES=1` after reviewing
the upstream model terms and configure Hugging Face access to the gated Gemma
repository. The fixture resolves/downloads all assets once. Missing assets or
access fail the test; they are not reported as a passing skip.

The CI matrix is LipDub CP1 and Outpaint CP1/CP2/CP4. Select the corresponding
`gpu_count_1`, `gpu_count_2` or `gpu_count_4` marker and provide that
many visible GPUs. CI uses at least 80 GiB/GPU for CP1, 80 GiB/GPU for CP2
and 96 GiB/GPU for CP4, matching available runner classes. `CUDA_VISIBLE_DEVICES` is never overridden. Unavailable GPU
counts are skipped; a CP1 pass does not validate the other rows.

For `CI=true`, the launcher defaults `NCCL_P2P_DISABLE=1`, matching the vLLM
tensor-parallel acceptance tests: direct GPU peer transfers can stall on PCIe
test runners. NCCL collectives still execute through its non-P2P transports;
the parity and memory gates are unchanged. An explicit `NCCL_P2P_DISABLE=0`
enables P2P on a validated runner. Local runs leave this setting untouched.
This suite checks correctness, not interconnect throughput.

The current CI runner matrix has no eight-GPU runner. Run the same Outpaint
checks on eight GPUs separately (the work directory must not already exist):

```bash
python -m tests.integration.L1_example_ltx_shared.test_shared_stages --work-dir /path/to/cp8-results
```

For automated runs (`CI=true`), the launcher defaults
`LTX_ACCEPT_EXTERNAL_LICENSES` to `1`, allowing nightly tests to download the
external models without an extra CI variable. An explicit value such as `0` is
preserved, and `LTX_TEST_ASSETS` still takes precedence when provided. CI must
provide Hugging Face credentials with access to the gated Gemma repository;
the flag does not grant that access. Local runs still require the manifest or
explicit acknowledgement described above.
CI also defaults `HF_HUB_DISABLE_XET=1` before any Hugging Face imports, using
the Hub's regular HTTP downloader rather than the optional Xet client. This
avoids depending on Xet for unattended checkpoint downloads; see the upstream
[large-checkpoint download stall report](https://github.com/huggingface/xet-core/issues/869).
The same model files, authentication, cache and revision pins are used. Set
`HF_HUB_DISABLE_XET=0` explicitly to opt back into Xet on a validated runner.
Local runs leave this setting untouched.
The launcher publishes reports, logs and videos to its standard `test_results/`
artifact directory in CI. Large profiles and latent dumps stay in the work
directory; they are not uploaded.

`LTX_TEST_TIMEOUT` bounds each subprocess (default 7200 seconds); `TIMEOUT`
bounds the launcher (default 43200 seconds). Logs, commands, per-rank JSON
reports, latents, profiles and MP4s are stored under the results directory.
Use a dedicated directory: pytest resets its `pytest/` subdirectory on each run.
The default results directory is a temporary directory outside the checkout.

A green matrix provides automated numerical, lifecycle and memory evidence.
Watching the videos remains useful before a customer demo, but is not a substitute
for these gates. Adding this suite alone does not establish a passing L1 result.
