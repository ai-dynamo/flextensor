<!--
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
-->
# Use lossless CPU-ANS offloading

CPU-ANS stores selected offloaded weight blocks as compressed CPU bytes, transfers
those bytes to GPU, and reconstructs the original block before computation.
ANS means **Asymmetric Numeral Systems**, the lossless codec provided by nvCOMP.
This path does **not** quantize, cast, or change model weights.

It is an opt-in extension to the existing `OffloadManager` block loaders, not a
separate worker. By default (`cpu_ans_planning=True`), the configured strategy plans
on the predicted CPU-ANS retrieval cost, so which weights stay on GPU, their block
assignments, and the transfer schedule can differ from raw-only offloading; see
[Plan with the ANS cost](#plan-with-the-ans-cost). With `cpu_ans_planning=False`,
the ordinary raw strategy decides placement and CPU-ANS replaces only the retrieval
of an already-selected raw block.

**Experimental:** CPU-ANS is an opt-in feature. Validation covers a limited set of
hardware and software configurations; multi-GPU and full vLLM serving are not fully
qualified. Validate correctness, memory usage, and end-to-end performance for your
workload before production use. See [Validation limits](#validation-limits).

Runnable example: [Score inputs with a BF16 70B reward model on one A100 80GB using vLLM and CPU-ANS](https://github.com/ai-dynamo/flextensor/blob/main/examples/ans-reward/README.md).

## Requirements

- A compatible Linux CUDA 12 or CUDA 13 environment, and an immutable inference model.
- Exactly one of `nvidia-libnvcomp-cu12==6.0.0.12` or
  `nvidia-libnvcomp-cu13==6.0.0.12`. The optional `compression-cu12` and `compression`
  extras supply the CUDA 12 and CUDA 13 variants, respectively.
  Initialization checks the exact wheel version, native ABI (the library's binary
  interface), and that the native CUDA major matches the wheel. It does not search
  for another system nvCOMP or silently fall back to another variant.
- Triton compatible with your CUDA-enabled PyTorch build, provided by that PyTorch
  installation or container. The extras do not install Triton separately. Do not
  install or upgrade it independently: a second provider can overwrite the same
  `triton` module and break `torch.compile`. For custom PyTorch builds, provide a
  compatible Triton build.
- `pinned_memory=True`, `pinned_memory_mode="host_register"`, usable CUDA host
  registration, and either `allocation_block_transfer` or `raw_block_transfer`.
  CPU-ANS rejects other pinning modes and does not fall back to PyTorch pinning.
  This requirement also applies to SHM creators and followers. Existing restrictions
  on block loaders, shared tensors, compilation, and supported worker topologies still apply.

Install the extra in a new environment with an appropriate CUDA-enabled PyTorch
build, rather than changing an existing serving environment without checking its
dependencies:

```bash
# Choose one, not both:
pip install 'flextensor[compression-cu12]'  # CUDA 12
# OR
pip install 'flextensor[compression]'       # CUDA 13
```

For a source checkout, use `'.[compression-cu12]'` or `'.[compression]'` instead.
The loader detects the installed nvCOMP variant, rather than inferring it from
PyTorch's CUDA version. **Do not install both wheels in one environment:** they
share `nvidia/libnvcomp/` paths and can overwrite each other. Initialization rejects
that ambiguity; use a clean environment with one variant when switching stacks.
The extras do not pin PyTorch or vLLM, switch PyTorch's CUDA build, or guarantee
compatibility with an arbitrary driver or mixed CUDA stack. Raw offloading remains
the default and does not import or load the optional codec.

## Enable CPU-ANS

Enable CPU-ANS and retain the default host registration in your existing offloading
configuration; optionally adjust the staging limit:

```python
import flextensor as ft

config = ft.OffloadConfig(
    include_patterns=["layers.*"],  # Match the modules in your model.
    transfer_mode="allocation_block_transfer",
    pinned_memory=True,
    pinned_memory_mode="host_register",
    cpu_ans_enabled=True,
    ans_buffer_bytes=512 << 20,     # 512 MiB maximum compressed GPU staging.
    ans_memory_accounting=False,   # Default: no runtime check; the budget already reserves the codec.
)
model = ft.offload(model, config=config)
```

Continue driving discovery and profiling as usual. Calibration runs when building
the inference loader, before it is published or captured in a CUDA graph. No
calibration or resource query is performed on each inference call.

For integrations that load `FT_*` configuration, including the existing vLLM worker:

```bash
export FT_ENABLED=1
export FT_CPU_ANS_ENABLED=true
export FT_PINNED_MEMORY_MODE=host_register
export FT_ANS_BUFFER_BYTES=536870912
export FT_ANS_MEMORY_ACCOUNTING=off  # Default; use on for the remaining-budget check.
export FT_CPU_ANS_PLANNING=1         # Default; 0 times every block (testing only, may be removed).
```

Environment variables are read by `load_config_from_env()` / `load_config()`;
constructing `OffloadConfig()` directly does not read them. These settings are
fixed for a loader's lifetime. Release and rebuild to change them; do not change
resources behind a live graph.

CPU-ANS requires the default `pinned_memory_mode="host_register"` (or
`FT_PINNED_MEMORY_MODE=host_register`). An explicit `"torch"` override raises a
configuration error when CPU-ANS is enabled. If the CUDA runtime cannot provide
host registration, initialization fails rather than using PyTorch-pinned payloads.
Raw-only offloading can still fall back to PyTorch pinning with a warning.

## Understand selection

For **each exact offloaded block**, CPU-ANS must pass all of these gates (with
planning, the plan replaces the timing gate in step 3):

1. Encoding and decoding reproduce every original packed byte, including padding.
2. The compressed payload is **strictly smaller**, including native headers and
   retained alignment padding.
3. The complete compressed transfer **plus all decode batches and native-result
   checks** is strictly faster than the exact raw transfer. Calibration warms both
   paths and compares the median of seven CUDA-event samples of eager execution;
   it does not time graph replay separately. Calibration does not capture CUDA
   graphs, so separate managers on other threads can run setup or inference at
   the same time, as with raw offloading.
4. Additional host and GPU resources pass admission checks, including free memory
   and pending resident allocations. With `ans_memory_accounting=True`, codec
   allocations must also fit the configured budget left after residents and output
   slots. Admission never changes the offload plan to make compression fit.

Ties, invalid timings, non-smaller payloads, and resource-rejected candidates stay
raw. Codec errors or mismatched decoded bytes are errors, not performance fallback
signals. A plan may contain both raw and compressed blocks, or no compressed blocks.

Enable INFO logging for `flextensor.compression` to see block progress, actual
compressed bytes, batch counts, eager timings, and selection reasons.
`CPU-ANS ready` reports the final compressed-block count, `raw_bytes`,
`compressed_bytes`, and `codec_gpu_bytes`. All sizes are bytes. `raw_bytes` is the
original packed size, including padding, of only the final compressed blocks;
`compressed_bytes` is their retained payload size, including codec headers and
alignment padding. Neither is the whole-model total. Both selected byte counts
are zero when no blocks remain compressed.

If a non-follower loader evaluates a nonempty plan but retains no compressed
blocks, it also emits one WARNING: `CPU-ANS selected no compressed blocks`. The
warning reports the local device, `compressed_blocks=0/N`, and one final rejection
reason per block:

- `not-smaller`: the encoded payload is not strictly smaller than the raw block.
- `not-faster`: valid compressed retrieval timing is slower than or tied with raw.
- `invalid-timing`: either retrieval timing is non-finite, zero, or negative.
- `memory`: resource admission rejects the candidate, including a calibration
  winner dropped by the final combined-memory check.
- `plan`: the CPU-ANS plan keeps the block raw.

Raw offloading continues unchanged. The counts sum to `N`; blocks with invalid
timings are not counted as measured slowdowns. Empty plans and SHM followers that
reuse the creator's selection do not emit this calibration warning. Deferred
loaders report only after their output slots exist and preparation succeeds.

Calibration can add significant startup time for a large model. If all-raw
selection persists for your workload, set `cpu_ans_enabled=False` or
`FT_CPU_ANS_ENABLED=false` to skip calibration on **future loader builds**. Release
and rebuild the loader to apply the change; it does not recover startup time
already spent. Increasing `ans_buffer_bytes` is not a universal remedy: it can
reduce decode batches but increases staging-memory pressure.

### Plan with the ANS cost

By default (`cpu_ans_planning=True`), startup calibrates decode speed once on the
model's weights and samples each weight's compression ratio. The strategy plans
each trap on the cheaper of a raw copy and an ANS upload plus decode, so it can
offload more where compression pays off, and each offloaded block is set to ANS or
raw from that plan instead of the timing comparison in step 3 above. Correctness
checks are unchanged: every compressed block is still verified byte-exact, and a
block that fails admission stays raw. If planning cannot run and cleanup succeeds,
for example after a fit or admission failure, every block is timed instead.

Planning measures two inputs on the GPU before the strategy runs, once per model;
replans reuse them:

1. **Decode calibration.** Blocks of the model's largest weights, from 1 MiB up to
   the largest layer, are compressed and decoded eagerly (no CUDA graph capture).
   Each staging batch of the payload is uploaded untimed, then only its decode is
   timed, so host memory placement and PCIe contention between ranks do not affect it.
   Sizes up to 256 MiB keep the fastest of two passes; larger sizes, which
   double up to the largest layer as GPU and host memory allow, are measured once.
   The fit is a floor up to a knee (one chunk's decode latency), then a line or a
   flat step. For private
   offloading, calibration and execution use the same final host-allocation policy
   as raw blocks, including huge-page eligibility; see [Pinned-memory footprint](#pinned-memory-footprint).
2. **Ratio sampling.** 1024 chunks of 1 MiB, the codec's chunk size, are spread over
   each layer's bytes and compressed; only their compressed lengths are kept. Each
   weight gets the ratio of its own chunks, so any subset of a layer can be priced.
   Use `cpu_ans_verify_plan` to compare the sampled ratios with exact ones.

The strategy then runs on a per-layer effective transfer curve,
`min(raw(s), raw(ratio * s) + decode(s))`, at that layer's ratio. Each offloaded
block is priced at its own ratio and uses ANS only if that is strictly cheaper
than a raw copy. Blocks restored from a saved profile carry no plan; they are
planned from their packed bytes in the same way. An in-memory state built with
planning keeps its plan, even an empty one after failed calibration, and is not
planned again.

Enable INFO logging to follow the steps: `CPU-ANS decode calibration size=...`
lists every measured size, `CPU-ANS planning inputs` reports the fitted decode
model and the time each input took, `CPU-ANS plan` shows how many blocks and GiB
use ANS, and each block logs `decision=ans reason=plan` or `decision=raw
reason=plan`. `CPU-ANS planning unavailable, timing every block instead` means
planning fell back to timing every block. Failed transfer synchronization or payload
cleanup aborts setup instead of falling back with resources still in use; `release()`
retries manager-owned cleanup. A vLLM worker retries its pre-runtime planning cleanup
in `shutdown()` and blocks loading another model until that cleanup succeeds. If the
retry fails, the worker keeps the calibration buffers alive but still attempts vLLM's
independent teardown, then re-raises the planning cleanup error. Any later shutdown
failure is attached to that error. A persistent CUDA device fault may require a process
restart; attempting teardown does not guarantee device recovery.

`cpu_ans_planning=False` (`FT_CPU_ANS_PLANNING=0`) plans raw transfers and times
every selected block. It is a testing switch for comparison and may be removed in a
future release. `cpu_ans_verify_plan=True` (`FT_CPU_ANS_VERIFY_PLAN=1`)
also compresses every planned block exactly, including blocks planned from a saved
profile, and logs `CPU-ANS plan check` with the
largest ratio error, how many decisions differ, and the total retrieval-time
difference; use it for diagnosis only, since it adds startup time.

## When CPU-ANS helps

CPU-ANS can reduce inference latency when computation waits for offloaded weights:
weight retrieval is on the critical path, rather than fully hidden by earlier
computation. Small-batch language model decoding can be such a workload. Compare
retrieval time with the computation available to hide each transfer, not only total
transfer and compute times per forward. In the
[VQAScore example](https://github.com/ai-dynamo/flextensor/tree/main/examples/vqascore-qwen3-vl),
each score is one forward pass that waits for streamed weights on a PCIe Gen4 link.

Calibration measures isolated block retrieval, not a model forward. All blocks
can pass the gate without improving end-to-end latency. When computation already
hides weight transfers, as can happen in compute-heavy video diffusion, the main
benefit may be lower steady-state pinned host memory. GPU decoding also uses
execution resources and can contend with model computation. The
[Qwen-Image example](https://github.com/ai-dynamo/flextensor/tree/main/examples/diffusers/cpu-ans)
compares both modes for image diffusion, where the image size and the PCIe link
decide which case applies.

If any blocks remain compressed, their payload-size ratio is
`compressed_bytes / raw_bytes` from the ready log; a ratio of 0.84 means about 16%
fewer payload bytes, not 84% savings. This is not a whole-model or process-memory
ratio. See [Pinned-memory footprint](#pinned-memory-footprint) for page rounding,
allocator caches, and external aliases.

Account for the costs: one GPU staging allocation per loader, shared across decode
batches and sized to the largest required batch, up to `ans_buffer_bytes`, plus
workspace and descriptors; calibration when building each non-follower CPU-ANS
loader, including profile reloads; and a potentially higher host-memory peak during
calibration. With a GPU budget, the codec's worst-case GPU memory is reserved from it.
Shared-memory (SHM) followers reuse the creator's selection rather than calibrating
again.

Measure repeated, representative end-to-end inference in your deployment. The
[ESM-2 variant-scan example](https://github.com/ai-dynamo/flextensor/tree/main/examples/esm2-variant-scan)
shows both cases on one model: CPU-ANS shortens passes that wait for streamed weights
and lengthens passes whose computation already hides the stream.

## Choose codec budget enforcement

When a GPU budget applies (`max_gpu_mem_fraction` or a vLLM-derived budget), the
strategy budget first reserves the codec's worst-case GPU footprint, bounded as if
every layer were one compressed block. This holds for `ft.offload()` and the vLLM
worker alike, in both modes below. The weight and output-slot plan is smaller by
that reserve, so the codec fits the budget the plan leaves. The reserve covers
temporary encoding allocations as well as decoding staging, workspace,
descriptors, and a safety allowance.

`ans_memory_accounting=False` is the default: codec allocations are not checked
against the remaining budget at runtime, and FlexTensor warns once per tensor
manager that the check is off. Without a fraction or an originating GPU budget,
there is nothing to check and no warning is emitted.

Set `ans_memory_accounting=True` or `FT_ANS_MEMORY_ACCOUNTING=on` to check each
codec allocation against the budget the plan left. With the reserve this normally
passes; if it ever does not, the candidate stays raw instead of exceeding the budget.
The setting is temporary and will be removed in a future release.

Physical-memory checks, pending-resident reservations, host admission, byte-exact
verification, and actual codec-memory reporting remain enabled in both modes.

The policy applies when constructing ordinary, vLLM, and restored-profile loaders.
Release and rebuild to change it on an active CPU-ANS manager; `set_config` rejects
live changes. Saved raw placements and profile formats are unchanged. When CPU-ANS
is disabled, this setting has no effect.

## Tune staging without changing chunk size

`ans_buffer_bytes` limits **one shared compressed GPU staging allocation per
loader**, not the logical block size. The default is 512 MiB; allocation is sized
only to the largest required batch, up to that limit. No staging is retained when
all candidates stay raw.

- The value must be an integer **strictly greater than 1 MiB** and must fit one
  aligned worst-case native compressed chunk. `1 MiB + 1` is not sufficient just
  because it passes the public lower bound; setup rejects insufficient capacity.
- Native uncompressed chunks remain **1 MiB**, with an exact short final chunk and
  at most **32 subchunks**. FP8 E4M3 is a byte-symbol hint, **not FP8 quantization**.
  Matching hints are supplied to native resource queries and launches. The pinned
  nvCOMP 6 defaults use two encode states per lane and an exact histogram; decode
  infers the state count and retains per-chunk validation. These are fixed internal
  options, not additional user settings.
- Decode packs as many consecutive encoded chunks as fit, then submits **one
  batched nvCOMP call per staging batch**. Blocks larger than staging use multiple
  batches into the same existing raw-sized GPU output slot.
- Encoding processes at most 64 MiB of raw input per batch, further limited by the
  staging capacity and native worst-case output size. This startup bound does not
  impose a 64 MiB decode limit.
- Native workspace, descriptors, status checks, and raw-sized GPU output slots are
  **additional** memory, not part of the compressed staging limit.

For example, `ans_buffer_bytes=2 << 20` is useful for testing multi-batch operation.
A smaller limit can reduce staging memory but increase decode launches and change
which candidates pass the latency gate. It does not increase the available GPU
budget. With planning, decode calibration runs at this staging limit, so changing it
can also change placement.

## Memory ownership and restoration

Every active offloaded block has one canonical CPU payload:

| Selected path | Persistent backing | Retrieval |
| --- | --- | --- |
| Raw | Pinned raw CPU block | Raw CPU-to-GPU copy |
| CPU-ANS | Pinned compressed CPU block; no raw backup | Compressed copy and GPU decode |

For an ANS winner, FlexTensor retires its raw block, CPU views, manual pin
registration, and internal source snapshots before inference. Compressed payloads
are not an extra cache beside raw weights. Application-held external tensor aliases
or allocator caches can still affect process memory; live backing ownership is not
the same as reported resident-set size (RSS).

### Pinned-memory footprint

Pinned memory is host RAM locked for asynchronous GPU transfers. PyTorch's caching
pinned allocator can round allocations up to a power of two and retain freed blocks.
For example, a 4 MiB raw block compressed to just over 2 MiB can still occupy a
4 MiB pinned allocation, before counting cached raw and scratch blocks.

Private CPU-ANS payloads use the same allocator as raw host blocks in both planning
and execution. Once encoding determines the compressed length, FlexTensor allocates
exactly that many bytes and copies the encoded bytes, including padding, into the
final buffer. On Linux, every nonempty private payload gets its own page-aligned,
zero-initialized anonymous mapping, just like raw host blocks. Registration first
touches the pages with best-effort placement on the
[GPU-local NUMA node](../glossary.md#gpu-local-numa-node), the host NUMA node nearest
the GPU.

On hosts where copies from them run faster, allocations of at least one huge page
also use [huge pages](../glossary.md#huge-pages); other allocations use the same
page-aligned mapping on small pages.

CPU-ANS requires `"host_register"` for both retained raw blocks and compressed payloads.
Payloads are not rounded to a PyTorch pinned-allocation bucket or to the raw block's
size. On Linux, a private payload's registered page footprint is its compressed
length rounded up to a system page. Large winners' pinned-memory savings approach
their byte compression ratio. Shared payloads and SHM calibration retain their
existing policies; this private allocation change does not add huge-page backing
to SHM.
Rejected, replaced, and closed private payloads are unregistered after transfers
finish; failed synchronization or cleanup retains ownership for retry.

After creator calibration and raw retirement, FlexTensor releases **inactive**
PyTorch pinned-cache blocks once, before inference. This is a process-wide cache
trim, not a change to allocator configuration: live allocations are untouched, but
other users of that cache may need to reallocate their next pinned buffers.
Registration and cache trimming never run in the inference path. Calibration uses
the actual registered payload for its eager speed gate.

Host-registration failures abort setup; there is no PyTorch-payload fallback.
Temporary codec scratch may still use PyTorch's pinned allocator. If the PyTorch
build lacks the host-cache release API, FlexTensor warns that retired cache blocks
may remain locked.
External live aliases, retained raw blocks, and unrelated application allocations
can also prevent the whole process's pinned-memory reduction from matching the
compression ratio. RSS includes pageable memory too; PyTorch's host allocator
statistics do **not** include manually registered private or shared mappings.

Encoding still runs in bounded GPU batches through one reused pinned staging buffer
into a temporary CPU mapping. Finalizing a private payload adds one CPU copy and,
for the active block only, a second compressed buffer. Near that copy, a block with
raw size R and compressed size C contributes roughly R + 2C host bytes, plus scratch
and page alignment; this is not a whole-process memory estimate. The temporary mapping
is dropped before retrieval timing. Once the candidate is verified, accepted and
admitted, its raw copy is freed **before the next block encodes**. Rejected candidates
keep their raw backing. Verification compares on GPU without a decoded host copy.

Planning checks room for the sample, both compressed buffers and bounded codec scratch.
Runtime admits temporary pages as they are written and the final allocation before
copying. Admission accounts for page rounding and PyTorch's pinned-scratch rounding
against available system/container memory. The host-allocation estimate includes a
conservative extra-page allowance for potentially unaligned PyTorch allocations,
including calibration samples and, where anonymous mappings are unavailable, fallback
buffers. This allowance does not enlarge the final buffer or its registered range.
Shared publication additionally checks `/dev/shm`. There is no extra inference-time copy or
new GPU buffer for a fixed plan. Fresh calibration can change ANS selection or placement,
so the existing decoder and resident GPU memory requirements can change with the plan.
For each finite cgroup limit, including ancestor limits, admission subtracts inactive
file cache from usage: `inactive_file` on cgroup v2 or `total_inactive_file` on v1,
bounded by reported usage. This estimates reclaimable checkpoint page cache; it does
not count all cache or shared memory as free. Missing or invalid statistics retain
the conservative limit-minus-usage check. The tightest adjusted cgroup limit and
system-available memory both constrain admission. Reclamation is an estimate, not an
allocation guarantee or protection against out-of-memory failures. These checks are
not a hard allocator quota or a promise that startup peak memory equals raw-only startup.

### Restore or discard weights

`release()` reconstructs ANS blocks through the GPU decoder while its resources
are still valid and restores supported model dtype, shape, stride, and values to
CPU tensors. Codec host allocations explicitly target CPU, including restoration,
even under `torch.set_default_device("cuda")`. GPU-resident weights that were not
offloaded are not moved by this restoration. Restoration decodes every compressed
block into new CPU tensors before it frees the payloads, so host memory must hold
the decoded weights and all payloads together until `release()` finishes, and
decoding adds time to `release()`. If you don't need the model afterward, for
example at the end of a one-shot script, skip restoration:
`release(preserve_model=False)` discards the model without decoding, including
before deferred pool allocation or after failed model binding. Pending construction
recovery is cancelled only after loader-backed tensor views are detached. A failed
restoration or synchronization retains owners for retry; do not force-free them.
Actual native decode-status/length failures also trigger a GPU assertion during
eager execution or graph replay. A poisoned or lost CUDA device may require
restarting the process and reloading a checkpoint: **there is no persistent raw
recovery copy**.

Weights and internal payloads must remain immutable. This is not a decoder for
untrusted external compressed data and does not add training or live weight-update
support.

## Profiles, shared memory, compilation, and ranks

**Disk profiles:** Existing schema-v3 profiles still describe the offload plan
(planned with the ANS cost when planning is on) and do not contain weights. Saving a CPU-ANS run writes that compatible plan without live
compressed descriptors. Reloading with fresh checkpoint weights recalibrates when
ANS is enabled; the same disk profile also works with ANS disabled.
Private (non-SHM) loaders also export descriptor-free schema-v3 live state, so
state creation, profile reload, and state export do not hash compressed payloads.

**Shared memory (SHM):** Use `SharedOffloadSession` with
`allocation_block_transfer`, as in the
[shared-memory guide](../explanation/configuration.md#shared-memory-cross-process-weight-sharing).
The creator chooses and publishes one raw or compressed shared payload per block.
Followers attach those same bytes and allocate only their own device-local codec
resources. They do not retain a private compressed cache or a raw backup.

Live SHM state containing compressed blocks uses **state schema v5** and the
**SHM coordination protocol v5**. Compressed descriptors use representation version
2 and identify nvCOMP `6.0.0.12`. Unsupported representations are rejected with
instructions to rebuild. Descriptors validate codec identity, original size,
encoded ranges, staging capacity, and payload checksum. A follower
must enable CPU-ANS with `pinned_memory_mode="host_register"`, use the creator's
staging capacity, and admit its device-local resources. Raw-only consumers must
not interpret compressed SHM as raw. All sharing workers in one namespace must
use the same FlexTensor version; do not mix binaries within a live generation.
Creator timings are not evidence of a speedup on a
follower with different hardware or load. Shared sessions still disallow replanning
of published blocks.

**Shared GPU pools:** CPU-ANS works with a process-local
[`SharedGpuBlocks` pool](shared-gpu-blocks.md) in streaming, full-model resident and
prefetch modes, with immediate or deferred allocation. For deferred pools, prepare
every model and call `pool.allocate()` before inference or graph capture.
Calibration and restoration hold exclusive pool ownership, just as inference does.
SHM and a process-local GPU pool cannot be combined.

A direct call to the original model or an individual module, outside the proxy or
`claim_memory()`, can leave an implicit pool reservation if it fails or stops before
the last trap. Once that call has ended, `release()` on the same host thread drains
pending transfers and clears only that loader's abandoned reservation before
restoring weights. Repeated partial calls do not require repeated releases. This
is cleanup recovery, not automatic end-of-call cleanup: release the owning manager
before preparing or running another model. For partial requests, use
[`claim_memory()`](shared-gpu-blocks.md#hold-shared-storage-across-a-request).

Restoration rejects an open explicit claim or a reservation held by another model
or host thread; it does not revoke them, overwrite shared slots, or free retained
backing. Finish those operations and exit their claims before retrying `release()`.
Do not release a model while its forward is still running or its graphs are in use.

If `pool.allocate()` fails during calibration or model binding, do not run inference
or retry allocation on that model set. Release **every attached manager** first:
normal `release()` restores supported source weights from retained raw or compressed
backing, including when raw retirement was only partially completed. Allocation
failure itself does not restore the model. Use `release(preserve_model=False)` only
if you intend to discard that model without decoding. If release fails, resolve the
cause and retry it; do not force-free decoder or pool buffers.

Releasing the last manager frees the pool storage and resets its failure state.
You can then prepare models again using the **same pool or a new one**. Capacity or
out-of-memory errors **before binding starts** do not mark the pool failed; allocation
can be retried after resolving the capacity or memory issue.

**Compiled execution and graphs:** Continue using the existing
[per-unit compilation and replan lifecycle](torch-compile.md). Prebound decode
batches run on the existing transfer stream, with its existing slot-reuse and
forward/piece-boundary joins. ANS-enabled replans reconstruct true source weights
from canonical backing at the existing safe transition, rather than retaining a
raw snapshot alongside compressed blocks. Recapture graphs after a successful
rebuild, as for raw offloading.

**Tensor parallelism (TP):** No new worker or distributed planner is introduced.
Non-SHM ranks calibrate their own already-selected blocks and can make different
local choices. Rank-scoped SHM keeps different shards separate. Existing topology
restrictions still apply.

### Validation limits

nvCOMP 6 validation is limited to the following single-GPU configurations. Compute
capability (SM) identifies the GPU architecture, not every GPU in that family.

| GPU | PyTorch / Triton | nvCOMP wheel / native CUDA build | Validation scope |
| --- | --- | --- | --- |
| RTX PRO 6000 Blackwell (SM 12.0) | 2.13.0+cu130 / 3.7.1 | `nvidia-libnvcomp-cu13==6.0.0.12` / 13.4 | 133 CPU-ANS GPU tests: codec, ownership, restoration, profiles, SHM, compiled replan, graphs, host registration, and immediate/deferred shared pools. |
| RTX PRO 6000 Blackwell (SM 12.0) | 2.13.0+cu130 / 3.7.1 | `nvidia-libnvcomp-cu12==6.0.0.12` / 12.9 | The same 133 CPU-ANS GPU tests, with the CUDA 12 nvCOMP library alongside the CUDA 13 PyTorch build. |

Core lifecycle checks cover mixed raw/ANS backing, byte-exact restoration, short
chunk tails, and repeated graph replay. They also cover same-model release and
re-offload with actual compressed blocks, retry after interrupted restoration,
CUDA-default-device allocations, page-rounded payload accounting, in-place registration
of private payloads, and rejection of PyTorch-mode CPU-ANS. Shared-pool checks
include deferred discard, output-slot readiness, restoration after partial raw
retirement, and cleanup after failed or repeated partial direct forwards without
revoking live claims.

Both runs used NVIDIA driver 595.99.02 and PyTorch's CUDA 13.0 build. They do not
qualify CUDA-12 PyTorch stacks, other GPU architectures, or older drivers.
Synthetic lifecycle tests use deterministic timing decisions; separate tests use
real retrieval timings. Neither is a broad performance qualification.

**Real TP=2, non-default multi-GPU devices, and full vLLM serving/graph combinations
remain pending qualification on suitable runners.** The single-GPU checks do not
establish their correctness or performance. Validate your model, frontend versions,
execution mode, memory ceilings, and workload before production use.
