<!--
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
-->
# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/2.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
Before 1.0, minor releases may include breaking changes; such entries are marked **Breaking:**.

## [Unreleased]

### Changed

- Run the vLLM worker's startup transfer benchmark in step across tensor-parallel ranks, so GPUs behind one PCIe
  switch plan with the bandwidth they share while serving. Set the new `transfer_benchmark_sync`
  (`FT_TRANSFER_BENCHMARK_SYNC`) to `"off"` for per-rank timing, or to `"all_ranks"` for lockstep jobs outside vLLM.

### Fixed

- Fix two host-RAM copies of every offloaded weight: during `offload_from_state` with raw blocks, which kept every
  source until setup finished and now frees each one as its block is packed, and during vLLM worker shutdown, which no
  longer rebuilds the weights of the discarded model. A failed setup still restores the source weights.
- Fix a failed setup that held the offloaded weights twice in host RAM while restoring them, so a container memory
  limit could kill the process and hide the error: each host block and CPU-ANS payload is now freed once its weights
  are restored, except with `shm_enabled=True`. The error is now logged with its traceback before the restore starts.

## [0.6.0] — 2026-12-16

This release includes breaking changes to pinning, model lifecycle, and vLLM integration and profiles.
Follow the migration steps in Changed, Removed, and Fixed before upgrading; regenerate saved profiles to use
the corrected transfer estimates.

### Added

- Add experimental, opt-in [lossless CPU-ANS](docs/how-to/lossless-compression.md) (`cpu_ans_enabled`,
  `ans_buffer_bytes`) with nvCOMP `6.0.0.12`, predicted-cost planning, byte totals and all-raw warnings.
  Use PyTorch's Triton and hash only SHM payloads; `ans_memory_accounting=True` enforces codec budgets (default: warn).
  Release accepted blocks' raw sources during setup; private payloads use huge-page-eligible memory in planning and
  execution, with one extra compressed host buffer and CPU copy for the active block. SHM backing is unchanged.
  The [vLLM reward-model example](examples/ans-reward/README.md) compares raw and CPU-ANS offloading in latency mode
  on one A100 80GB.
  The [Qwen-Image example](examples/diffusers/cpu-ans/README.md) streams the 41 GB BF16 Qwen-Image-2512 transformer.
  The [VQAScore example](examples/vqascore-qwen3-vl/README.md) runs the 67 GB Qwen3-VL-32B-Instruct on a 40 GB GPU.
  The [ESM-2 variant-scan example](examples/esm2-variant-scan/README.md) runs the 30 GB ESM-2 15B on a 16 GB GPU.
- Add a Cosmos3-Nano FP8 text-to-video example (`examples/cosmos3/`) that streams the transformer with the stock
  Diffusers pipeline on 12–16 GB GPUs and reuses the saved offload plan.
- Add speculative decoding with a draft model (`mtp`, `eagle`, `eagle3`) to the vLLM worker. The draft model stays on
  the GPU and counts against `FT_MAX_GPU_MEM_FRACTION`. Other draft-model methods, such as `draft_model` and `medusa`,
  stop the server before loading with `does not support speculative decoding method=...`.
- Add optional shared GPU stage buffers to LTX LipDub and Outpaint profile-backed serving.
- Add `SharedGpuBlocks` for process-local GPU-pool sharing, deferred allocation, exclusive claims, streaming/full-model
  residency, profile reuse and CUDA graph replay; reject parameters shared between managers before moving weights.
  Use `SharedGpuPoolSpec` for JSON configuration and `claim_memory(..., prepare_weights=False)` to defer trap loading.
- Add `keep_resident_weights=False` to include eligible first-trap and small weights in the managed block plan.
- Add full-model prefetch with per-layer waits and an optional fill-stall budget, `max_stall_ms`. The budget must be
  finite and needs valid transfer estimates; use `None` to leave it unset.
- Add `profile_validator` to `SharedOffloadSession.offload_from_profile` to check the profile each worker will
  restore before its model is built. Return a reason to reject the profile: the session cleans up and raises
  `ProfileMismatchError`.
- Add a [GLM-5.2 example](examples/vllm-glm5/README.md) that serves `zai-org/GLM-5.2-FP8` with vLLM on four 96 GB
  PCIe GPUs and compares FlexTensor with CPU-ANS to vLLM's native offloader.
### Changed

- **Breaking:** `pinned_memory_mode` now defaults to `"host_register"` (in-place pinning). Set it to `"torch"` or use
  `FT_PINNED_MEMORY_MODE=torch` for the previous behavior with raw-only offloading. Raw-only offloading warns and falls
  back if CUDA host registration is unusable; CPU-ANS requires working registration.
- **Breaking:** With `pinned_memory_mode="torch"`, `HostPinner.pin()` now raises `TypeError: pinned_memory_mode='torch'
  pins strided tensors only` for sparse tensors and subclasses with their own `__torch_dispatch__`. Pin such weights
  with `pin_memory()` before offloading. Quantized tensors, which never pinned, raise it too.
- **Breaking:** Extend modules in place during `offload()`. Until `release()`, use managed forwards and avoid exact-type
  checks and whole-model pickling. Apply or remove pruning and parametrizations before offload or after release;
  see [the lifecycle contract](docs/explanation/phases.md).
- **Breaking:** vLLM profiles recorded with `--speculative-config`, including `ngram`, now live under a topology
  directory with a `spec=<method>-<k>` suffix, such as `tp2-spec=mtp-3/tp1`, and are used only by runs with the same
  method and token count. Regenerate profiles for speculative runs; profiles for runs without speculative decoding are
  unchanged.
- With `pinned_memory_mode="torch"` and a usable `cudart`, weights are copied into memory of their own, registered
  with `cudaHostRegister`, instead of PyTorch's pinned allocator. The copies are rounded up to a page, no longer to a
  power of two, neighbouring copies can share kernel memory mappings, and they land on the GPU-local NUMA node even
  where PyTorch would have reused a cached pinned block. Each copy is unregistered when it is freed, not by
  `release_all()`.
- Place host blocks, SHM segments and CPU-ANS payloads on the GPU-local NUMA node on hosts with several NUMA nodes.
  Select the GPU with `device=` on `make_host_pinner`, `HostPinner` or `FlexibleSharedMemory`; inspect placement with
  `HostPinner.host_memory_by_node()`. Explicit CPU/memory bindings win; warn above 1% remote pinned memory.
  Existing profiles still load; regenerate them to measure the new placement.
- Pin Pillow for VQAScore, Accelerate for Diffusers CPU-ANS, and ImageIO and imageio-ffmpeg for Cosmos3 so license
  scanners can identify the package releases.
- Drop "v2" from vLLM worker logs and errors, since it is the only worker: for example,
  `FlexTensor vLLM integration v2 state takeover complete` is now `FlexTensor vLLM state takeover complete`. Update
  scripts that match the old text.
- Host blocks of one huge page or more now use transparent huge pages on hosts where a check of 1 GiB copies, once
  per process and up to a few seconds, finds them faster; there, host-to-device copies ran up to 1.5x faster. On
  fragmented memory they fall back to small pages with a warning instead of stalling.
- Reduce host time per block transfer when beartype is enabled (the default).
- Warn that inference runs slower when a GPU memory budget makes weight transfers outlast compute, and link a guide.
  Replaces the `Original scale (...) is insufficient to meet GPU memory target` `UserWarning`.

### Deprecated

- `memory_stats` as a `{bytes: ms}` dict in `Strategy.compute`. From v0.7.0 strategies receive a
  `MemoryTransferInterpolator`; built-in strategies already accept both, and custom strategies can with
  `as_interpolator(memory_stats)`. Under CPU-ANS planning, custom strategies still receive the dict, with a
  `DeprecationWarning`. Will be removed in v0.7.0.

### Removed

- **Breaking:** Remove the legacy vLLM worker. `FlexTensorOffloadWorker` and `FlexTensorSnapshotWorker` now always run
  the current worker, which does not support `FT_TRANSFER_MODE=strategy` (use the default
  `allocation_block_transfer`) or `STOCK_TORCH_COMPILE`.
- **Breaking:** Remove `flextensor.contrib.vllm.FlexTensorModelLoader`. The vLLM worker loads weights with vLLM's own
  loader.
- **Breaking:** Remove `FT_VLLM_USE_V2_WORKER`; unset it. Any value, including `1`, now stops the server at model load
  with `Unrecognized environment variable with FT_ prefix`.

### Fixed

- **Breaking:** Fix TP/PP vLLM workers overwriting each other's profiles: each topology and worker shard now has its own
  profile path, and reuse requires parallel metadata. Regenerate profiles with SHM disabled and profile writes enabled
  before reuse or SHM startup.
- Fix CPU-ANS planning choosing different blocks on identical GPUs when ranks calibrate at once. Decode calibration
  now times only the decode, so upload contention no longer skews it; the `CPU-ANS decode calibration size=...` log
  line drops `ans_ms=`.
- Exclude previous CUDA-graph warmups from selected inference profiling windows, so vLLM prefill profiles use
  the requested batches' timings and decode profiles include breakable CUDA graph replays.
- Fix vLLM state planning to leave the same 1 GiB of GPU memory free as state takeover, which could reject a planned
  budget. Plans now keep up to 1 GiB fewer weights on the GPU.
- Reclaim shared CPU weights when a local vLLM server exits after forcibly stopping its workers.
  Payload reclamation no longer requires a shutdown-timeout override. Retain recovery metadata so
  explicit cleanup can reclaim remaining resources if the resource tracker is interrupted.
  For container PID 1, automatic reclamation requires Python to wait for its tracker at exit (fixed in CPython 3.12.10);
  otherwise use private SHM (`--shm-size`) or allow graceful shutdown with `--shutdown-timeout`.
- Require `spawn` for vLLM shared-memory workers to prevent a forked worker's resource tracker from removing weights
  still used by peers. Set `VLLM_WORKER_MULTIPROC_METHOD=spawn` before launching the server.
  Set `--distributed-executor-backend` to `mp` or `uni`; other executors are rejected for SHM.
- Preserve scalar and size-one-dimension strides in `raw_block_transfer`, including vLLM's packed integer FP8 scales.
  Reject misaligned mixed-dtype layouts before packing releases source weights instead of silently corrupting values;
  use `allocation_block_transfer` for padded alignment.
- Reserve unique reachable tensor backing storage, including unregistered
  attributes and conservative candidate padding, before vLLM raw planning.
  Preserve alias safety, logical payload sizes and strict memory-budget checks.
- Free the previous loader's pinned host blocks during a compiled strategy replan. With
  `pinned_memory_mode="host_register"`, they stayed pinned until shutdown, so host memory held two copies of the
  offloaded weights.
- Fix PyPI description links by pointing to the matching release tag, while repository README links follow the
  branch or tag being viewed. Add project navigation links to PyPI.
- Compiling offload units one by one (`unit.compile(...)` or `torch.compile(unit)`) no longer captures one graph per
  unit: compiled forwards pass the unit to `pre_compute`/`post_compute` as an index tensor, so equal units share a graph
  and no longer hit Torch's default recompile limit.
- Fix wrong output from the vLLM worker after a start without FlexTensor used the same vLLM cache. After upgrading, the
  first FlexTensor start per cache compiles again; with a non-dict `additional_config`, every FlexTensor start compiles.
- Restore core `flextensor.*` INFO logs in the vLLM worker when SHM is disabled.
- Fix `TransferTicket ... is still in use` when a layer runs more than once before the next layer, for example when
  a tool runs one offload unit at a time. The next layer's weights are already being loaded, so they are not loaded
  again.
- Report clear validation errors for malformed saved profiles during shared-memory loading, matching file loading.
- Reject profiles for the wrong vLLM parallel or speculative configuration before shared-memory workers build models.
  Each worker checks the profile it actually uses.
- Ship the `py.typed` marker in the wheel so type checkers such as mypy and pyright use FlexTensor's type hints.
- `FT_ENABLED=0` now ignores the config file and all other `FT_*` variables, so a stale or mistyped variable no longer
  stops vLLM from starting with FlexTensor off. Explicit keyword arguments still apply.
- Preserve custom dataclass and Pydantic strategy instances when copying `OffloadConfig` with updated settings.
- Fix strategy replan under CUDA graphs: it no longer counts the wait at a piecewise graph boundary inside a trap
  as compute time. The compute column of the offload-timing table now ends at that boundary, so it can be lower than
  before for such traps.
- Fix wrong host-to-device transfer times in offload plans: profiling overstated them for small and medium tensors,
  tensors under 1 MiB were estimated far faster than they copy, and other estimates outside the measured sizes could
  be off by orders of magnitude. Regenerate profiles saved before upgrading to use the corrected times.
- Drop retained source-weight snapshots after a failed first inference-loader build, so a later compiled replan
  cannot rebuild weights from a stale snapshot.
- Retry incomplete loader cleanup during `release()` and release independent memory pools even if profile teardown
  fails. Report missing release hooks as unreleased resources; retain pinned storage still in use after transfer
  synchronization failures. Failed CPU-ANS planning still attempts vLLM shutdown and reports the original error.
- Report the underlying compiled-replan failure during parameter access and `get_gpu_memory_usage()`, instead of
  an `AttributeError` or "before inference mode is initialized". Include the original exception and traceback in logs.
- Fix strategy-profile restore failing with `Expected all tensors to be on the same device`
  when weights outside `include_patterns` stay on GPU.
- Fix `save_profile` to write `profile.json` with mode `0o666` masked by the umask (typically `0o644`), not `0o600`,
  so another user can load it; saving over an existing profile fixes its mode. Sync the file and directory entries
  before returning, skipping unsupported directory sync. Raise on directory access/sync failures; after replacement,
  raise `ProfileNotDurableError` (`OSError`) because the new profile may not survive a power loss.


## [0.5.0] — 2026-10-12

### Added

- Add shared-memory weight sharing across workers in the LTX 2.3 Outpaint
  NGINX example, with automatic namespace setup and cleanup. Direct serving
  supports SHM via `--shm-namespace` and defaults to private weights.
- Add `SharedOffloadSession` for coordinated loading from profiles. The elected
  creator loads checkpoints; followers build model skeletons and attach shared
  weights. Existing schema-v3 disk profiles remain supported.
  `cleanup_namespace()` reclaims abandoned shared resources after workers stop.
- Add `TensorManager.export_state()` to publish live tensor metadata and
  `SharedTensorStore` to share resident parameters and registered buffers with
  followers while preserving aliases.
- Add `OffloadManager.offload_units()` / `resident_units()` (and matching
  package-level helpers) to list outermost offloaded and GPU-resident modules
  as `(name, module)` pairs for external per-unit compile.
- Add `OffloadManager.external_compile_active` and
  `OffloadManager.strategy_replan_status` to check whether a
  [strategy replan](docs/glossary.md#strategy-replan) is available and
  whether it succeeded, without affecting the run. See
  [torch.compile](docs/how-to/torch-compile.md#preflight-and-verify-the-replan).
- Add profile-backed POSIX-SHM bootstrap to vLLM worker v2 for single-node
  local `mp` data parallelism (`DP >= 2`, vLLM 0.17.0 or later). One elected
  worker loads checkpoints while followers attach to shared host weights; see the
  [vLLM example](examples/vllm/README.md#share-weights-across-local-data-parallel-workers).
- Add `preserve_model=False` to `release()` for disposable models that should
  release loader-backed weights without rebuilding private model storage.
  The default continues to preserve the released model.

### Changed

- **Breaking:** `OffloadConfig(shm_enabled=True)` requires an explicit, non-empty
  `shm_namespace`. Use `SharedOffloadSession` to manage creator/follower election,
  per-manager namespaces, publication, and cleanup.
- **Breaking:** Upgrade the SHM protocol from v3 to v4. All participants sharing
  a namespace must use the same version and restart together.
- Remove the CuPy requirement for SHM by registering pinned mappings through
  PyTorch's CUDA runtime.

### Deprecated

- Legacy/v1 FlexTensor vLLM worker — use worker v2 by unsetting
  `FT_VLLM_USE_V2_WORKER` or setting it to `1`. Will be removed in v0.6.0.

### Fixed

- Preserve hidden model modules during offloading; avoid missing-attribute crashes.
- Support installation and use on Windows without SHM by skipping `posix-ipc`
  and POSIX-only imports.
- Prevent SHM followers from hanging after creator failures or losing shared
  blocks while still attached. Support bounded initialization waits and retrying
  failed cleanup.
- Allocation-block construction failures now restore released source tensors
  and clean up partially created CPU, GPU, and SHM blocks without masking the
  original error, including failures while constructing the transfer loader.
  Rollback preserves storage offsets and reconnects surviving backing storage;
  overlapping source views are rejected before source release. Disjoint views
  in retained CPU blocks can be offloaded again and keep shared storage on rollback.
- Materialize mapped meta tensors while preserving parameter subclasses and
  aliases, with a parameter factory for custom constructors and track the
  replacement tensors for model teardown.
- Fix diffusion output differences caused by compiled offload on affected
  PyTorch builds. Warn when the compatibility fix cannot recognize the build.
- Prevent duplicate hook calls and broken hook removal across offload model
  swaps. Keep late-registered backward hooks active.
- Prevent an invalid `request_strategy_replan()` from discarding the progress or
  the recorded failure of an earlier replan. Requests that cannot run now warn
  and return `0` instead of restarting measurement.
- Support offloading models that cache tensor views in nested objects.
- Support offloading models with broadcast or expanded tensor weights.
- Fix `RecursionError` when scanning a model for reachable tensors whose
  attributes reference a Python module (such as `torch.cuda`) or a dict or list
  that contains itself. Python modules are no longer scanned.

## [0.4.0] — 2026-08-17

### Added

- Add vLLM worker v2 with compiled and CUDA graph weight offloading and profile
  refresh from serving traffic. See the [vLLM example](examples/vllm/README.md).
- Add `BudgetFillStrategy`, which combines greedy placement with optional layer-
  and tensor-level differential evolution (DE). Both DE solvers are enabled by
  default and are not skipped solely because the peak is close to the budget.
  `AdaptiveStrategy` uses it for a GPU budget with `enable_tensor_de=False`;
  `extra_optimization` adds `GlobalTensorSelectionStrategy` instead.
- Add per-trap transfer, compute, and wait timings during inference through
  `OffloadConfig.offload_timing` (`"off"` / `"eager"` / `"cuda_graph"`) and
  `collect_offload_timing()`; see
  [configure-for-common-scenarios](docs/how-to/configure-for-common-scenarios.md#measure-transfer-overlap-during-inference).
- Add `OffloadConfig.piecewise_prefetch` to detect when PIECEWISE CUDA graph
  joins break host-to-device overlap (`"off"` / `"warn"` / `"error"`; default
  `"warn"`).
- Add `request_strategy_replan()` for timing-based strategy rebuilds after
  compilation or CUDA graph capture. For manual replay, use
  `manual_update_state=True` with `graph.replay()` and `update_state()`; see
  [torch.compile](docs/how-to/torch-compile.md).
- Add `TensorManager.plan_state_adoption()` for read-only, capacity-safe
  saved-state adoption planning.
- Add `offload_from_state()` to adopt a matching in-memory state and enter
  inference without discovery or profiling.

### Changed

- **Breaking:** Select vLLM worker v2 by default and require vLLM 0.17.0 or
  later. Set `FT_VLLM_USE_V2_WORKER=0` to use the legacy worker.

### Removed

- Remove the deprecated `OffloadState`, `OffloadPhase.WARMUP`, and
  `OffloadPhase.PROFILE` aliases. Use `OffloadPhase`,
  `OffloadPhase.DISCOVERY`, and `OffloadPhase.PROFILING`.
- Remove the deprecated `warmup_iters` / `FT_WARMUP_ITERS` and
  `profile_iters` / `FT_PROFILE_ITERS` configuration names. Use
  `discovery_iters` / `FT_DISCOVERY_ITERS` and
  `profiling_iters` / `FT_PROFILING_ITERS`.
- Remove `OffloadConfig.all_warmup_iters` and
  `OffloadConfig.pre_inference_iters`. Use the path-aware
  `OffloadManager.iters_before_inference`.
- Remove `TensorManager.run_profile_suite()`. Use `OffloadManager` or
  `offload()` to drive the lifecycle.

## [0.3.0] — 2026-07-29

### Added

- Support compiled offload with ``pre_compute/post_compute`` custom ops so ``torch.compile``
  can include offloaded layer compute in the compiled graph without a graph break
  at each trap boundary (``compile_fn`` on :func:`~flextensor.offload` or
  ``OffloadConfig.external_compile=True``). See
  [docs/how-to/torch-compile.md](docs/how-to/torch-compile.md).
- `OffloadManager.iters_before_inference` — path-aware count of forwards before the
  model serves in INFERENCE. Unlike the static `OffloadConfig.pre_inference_iters`,
  it reflects the active options (the external-compile replan path uses a fixed
  eager seed rather than the full `profiling_iters`; `compile_fn` + view-profile
  keeps the full profile budget under compile).
- View-mode profile phase: patches a copy of the model with views into a
  rotating GPU block, removing property-getter indirection from the timed
  region. Yields more accurate per-layer durations than the previous direct
  path. Now the default; see [Profile mode](docs/explanation/configuration.md#profile-phase-mode)
  for the GPU-memory trade-off.
- `profile_mode` config option (with `FT_PROFILE_MODE` env var and
  `TensorManager` constructor argument) selecting the profile-phase
  mechanism. One of `"view"` (default, see above), `"getter"` (the previous
  property-getter path; lower profile-phase GPU footprint at the cost of
  attribute-getter overhead in per-trap durations), or `"torch_function"`
  (fallback for models that reject in-place patching; only valid with
  `transfer_mode="strategy"`). See
  [Profile mode](docs/explanation/configuration.md#profile-phase-mode).
- LTX 2.3 LipDub and Outpaint examples.
- `OffloadConfig.skip_discovery` (default `False`) — when set to `True`,
  builds tensor-to-layer mappings statically from forward-patched modules
  instead of running discovery iterations, cutting startup time. Leave at
  `False` (discovery runs) for manual `offload_block()` blocks;
  `offload_block()` raises `RuntimeError` when `skip_discovery=True`.
  `OffloadManager.skip_discovery_honored` reports whether the skip actually
  fired: `None` until the first `offload()` determines it, `False` when the
  manager fell back to discovery. Prefer
  `OffloadManager.iters_before_inference` over summing
  `discovery_iters + profiling_iters` by hand.

### Changed

- **Breaking (memory):** standalone `OffloadConfig.max_gpu_mem_fraction` now
  defaults to `None`, selecting latency mode without an explicit GPU-memory
  cap. Set a numeric fraction to opt into memory mode. The vLLM worker
  preserves its existing `0.9` fallback when the setting is omitted; set
  `FT_MAX_GPU_MEM_FRACTION=none` to select latency mode explicitly under vLLM.
- **Breaking:** saved-profile schema v3 includes registered buffers in the tensor inventory;
  v2 profiles must be regenerated before loading.
- **Breaking (memory):** the default `profile_mode` changed to `"view"`, which
  uses more GPU memory during the profile phase than the previous default. If you
  set `max_gpu_mem_fraction`, FlexTensor now checks this up front and raises a
  clear error (instead of running out of GPU memory) when it won't fit. To keep
  the old, lower memory usage, set `profile_mode="getter"`.
- The private `_direct_mode` `TensorManager` parameter is superseded by the new
  public `profile_mode` selector. It remains as an internal flag and is forced to
  `False` when `profile_mode="torch_function"`.
- Live changes to one-shot configuration now raise or warn instead of being
  silently ignored. `OffloadManager.set_config` raises for `skip_discovery` and
  warns for the other fields baked into the active `TensorManager` at the first
  `offload()`; call `release()` and re-`offload()` to apply them.

### Deprecated

- `TensorManager.run_profile_suite()` — superseded by `OffloadManager` /
  `offload()`. Will be removed in v0.4.0.
- `OffloadConfig.pre_inference_iters` is documented as plain-offload only; it
  cannot account for the compile path (`offload(model, compile_fn=...)`). Prefer
  the path-aware `OffloadManager.iters_before_inference`.

### Removed

- Removed the expired `OffloadConfig` aliases `knapsack_scale`,
  `module_patterns`, `max_gpu_mem_bytes`, and `use_shared_memory`. Use
  `transfer_budget_scale`, `include_patterns`, `max_gpu_mem_fraction`, and
  `shm_enabled`, respectively. The corresponding deprecated `FT_*` environment
  variables are no longer mapped to their replacements. To migrate
  `max_gpu_mem_bytes=N`, set `max_gpu_mem_fraction=N / total_gpu_bytes`, or set
  `max_gpu_mem_fraction=None` to use latency mode without a memory constraint.

### Fixed

- Restore `FlexTensorOffloadWorker` compatibility with vLLM 0.11.1–0.26.0 by
  defaulting to vLLM's V1 model runner.
- Avoid raw CUDA OOM during inference setup by budgeting for available GPU
  memory and permanent GPU tensors before finalizing offloaded models.
- Better direct-offload support for custom kernels and cross-layer parameter getters.
- Tensors missed by profiling coverage gaps, and tensors read outside their
  owning layer, are promoted to GPU instead of causing device-mismatch crashes.
  Each promotion is reported so the reduced offload coverage stays visible, and
  an out-of-memory promotion names the tensor and its size.
- Zero iteration counts and repeated `offload()` no longer serve from stale
  state. Iteration budgets account for the forward each phase always consumes,
  and a second `offload()` runs a fresh cycle instead of replaying the previous
  model's plan or skipping its include/exclude placement.
- Cleanup no longer strands GPU tensors or corrupts weights. A trap that fails
  partway through exit still releases the tensors it holds, and releasing a
  preloaded tensor no longer frees storage shared with the model.

## [0.2.1] — 2026-05-19

### Added

- `pinned_memory_mode` option (`"torch"` default, `"host_register"` opt-in) to
  pin existing allocations in place via `cudaHostRegister` and avoid PyTorch's
  peak-memory doubling on power-of-two boundaries
  ([pytorch#150517](https://github.com/pytorch/pytorch/issues/150517)).
  See [Switch to in-place pinning](docs/how-to/troubleshooting.md#step-3-switch-to-in-place-pinning).
- Profiling data control API (`clear_profiling_durations()`,
  `suspend_profiling()` / `resume_profiling()`, `pause_profiling()` context
  manager) so backends can bracket mixed-batch warmup without polluting the
  PROFILING input or consuming the `profiling_iters` budget. See
  [Profiling Data Control](docs/explanation/phases.md#profiling-data-control).
- `torch.compile` support for offloaded models (profile and inference;
  discovery must stay eager). See [docs/how-to/torch-compile.md](docs/how-to/torch-compile.md).
- `class:<glob>` prefix on `include_patterns` / `exclude_patterns` that matches
  on the module's class (short and fully-qualified) instead of its path.
  A `name:<glob>` prefix is accepted for symmetry; bare patterns remain
  name-based. See [Pattern Matching](docs/explanation/pattern-matching.md).

### Changed

- `pinned_memory=True` on a CPU-only host now raises `RuntimeError` at
  `TensorManager` construction (was a silent no-op).
- `UntimedTrapsReport` is emitted at `WARNING` whenever a trap has tensor IDs
  but no duration samples, regardless of `enable_diagnostics`.
- User-registered forward hooks on the top-level offloaded model now always
  observe the **post-transition** phase (previously order-dependent on whether
  the hook was registered before or after `offload()`). Sub-module hooks are
  unchanged.
- `OffloadConfig.include_patterns` / `exclude_patterns` now reject non-string,
  empty, and typo-prefixed entries (`clas:`, `Class:`, …) at construction
  with `ValueError`; whitespace is stripped.
- Internal: `WarmupTrap` no longer records per-iteration durations, and the
  DISCOVERY-only recorder is `TensorManager.record_tensors(label, tensor_ids)`.
  `BenchmarkReplace.__init__` now requires a keyword-only `host_pinner`.
  Affects plugin authors who subclassed `WarmupTrap` or called the recorders
  directly.

### Fixed

- Include pattern derivation now skips unmatched sibling module patterns
  instead of truncating them to broad ancestors, preserving per-layer traps on
  wrapper models.
- `FlexTensorOffloadWorker` pushes the speculative-decoding drafter (MTP /
  Eagle) to GPU before `offload()` runs, fixing the Dynamo `cpu/cuda` device
  mismatch in vLLM's `@torch.compile` layernorm helper on MTP + FT.
- `dump_instrumentation()` now degrades gracefully on frozen maps (e.g.
  `MappingProxyType`) and non-JSON values instead of aborting.
- Model discovery no longer crashes on modules / tensor subclasses whose
  attribute access raises non-`AttributeError` (e.g. vLLM 0.18.x
  `StageMissingLayer` raising `KeyError`); probes fail closed and log at
  `DEBUG`.
- Diagnostic tables (block assignment, memory transfer) now appear under vLLM
  and standalone when `FT_ENABLE_DIAGNOSTICS=1`, regardless of host log level.
- vLLM online quantization loading now works with FlexTensor's CPU-first
  loader for BF16 checkpoints larger than target GPU memory, by deferring
  vLLM's CUDA-only weight processing until the layer-by-layer GPU phase.

## [0.2.0] — 2026-04-16

### Added

- `offload_from_profile()` convenience API that combines `init`, `load_profile`, and `offload`
  into a single call for loading a saved profile and going straight to inference.
- Diffusers examples (`examples/diffusers/quickstart/` and `examples/diffusers/profile-reuse/`)
  demonstrating FlexTensor offloading with the Wan2.2 text-to-video model, including profile
  save/load workflow.

- `scale` parameter on `GreedyStrategy` for parity with `KnapsackStrategy` and
  `AdaptiveStrategy`. Multiplies the cumulative compute budget (< 1 adds safety
  margin, > 1 allows more transfers). Defaults to `1.0` (no change in behaviour).
- `exclude_patterns` config option for keeping specific modules or parameters on GPU
  (e.g., `lm_head`, `*.norm`, `*.scale`). Applied after `include_patterns`.
- `include_patterns` now accepts parameter-level patterns such as `*.weight` or
  `layers.*.attn.q_proj.weight`, allowing users to offload specific parameters
  while keeping others (e.g., biases, norms) on GPU for faster inference.
  Module-level patterns (e.g., `layers.*`) continue to include all parameters
  of the matched module.

### Deprecated

- `OffloadState` class — use `OffloadPhase` instead. Will be removed in v0.4.0.
- `OffloadPhase.WARMUP` member — use `OffloadPhase.DISCOVERY` instead. Will be removed in v0.4.0.
- `OffloadPhase.PROFILE` member — use `OffloadPhase.PROFILING` instead. Will be removed in v0.4.0.
- `warmup_iters` config field — use `discovery_iters` instead. Will be removed in v0.4.0.
- `profile_iters` config field — use `profiling_iters` instead. Will be removed in v0.4.0.
- `all_warmup_iters` property — use `pre_inference_iters` instead. Will be removed in v0.4.0.
- `knapsack_scale` config option — use `transfer_budget_scale` instead. Will be removed in v0.3.
- `module_patterns` config option — use `include_patterns` instead. Will be removed in v0.3.
- `max_gpu_mem_bytes` config option — use `max_gpu_mem_fraction` instead. Will be removed in v0.3.
- `use_shared_memory` config option — use `shm_enabled` instead. Will be removed in v0.3.

### Removed

- **BREAKING**: Removed internal-only `OffloadConfig` fields that should not have been
  user-facing: `release_tensors`, `enable_direct_mode`, `enable_tracing`,
  `rearrange_transfers`, `compute_transfer_gap`, `enable_untraced_tensor_discovery`,
  and `enable_module_tracker`.
  `release_tensors` is now hardcoded to `True`. `rearrange_transfers` is hardcoded to
  `False` (auto-enabled when gap layers are detected). `enable_module_tracker` is
  hardcoded to `True`. The corresponding environment variables are no longer recognised.
  `compute_transfer_gap` and `enable_untraced_tensor_discovery` remain available as
  private debug parameters on `TensorManager` (`_compute_transfer_gap`,
  `_enable_untraced_tensor_discovery`).

### Changed

- **BREAKING**: Renamed `OffloadState` enum to `OffloadPhase` with members
  `DISCOVERY` (was `WARMUP`) and `PROFILING` (was `PROFILE`). Config fields
  `warmup_iters`/`profile_iters` renamed to `discovery_iters`/`profiling_iters`.
  `all_warmup_iters` property renamed to `pre_inference_iters`. Old names
  are deprecated aliases with `DeprecationWarning` — removal in v0.4.0.
- `knapsack_scale` renamed to `transfer_budget_scale`. The environment
  variable `FT_KNAPSACK_SCALE` is now `FT_TRANSFER_BUDGET_SCALE`. The old field name
  and env var still work but emit a deprecation warning (removed in v0.3).
- `module_patterns` renamed to `include_patterns`. The environment variable
  `FT_MODULE_PATTERNS` is now `FT_INCLUDE_PATTERNS`. The old names still work but
  emit a deprecation warning.

- vLLM example updated to v0.19.0 with shell scripts replacing the Dockerfile.

- **BREAKING**: `SHM_PROTOCOL_VERSION` bumped to 2. Existing shared-memory profiles are
  invalidated due to namespace hash key changes (`module_patterns` → `include_patterns`,
  added `exclude_patterns`). Multi-process deployments will re-profile on first run after
  upgrade.

- **BREAKING**: Profile `SCHEMA_VERSION` bumped to 2. Offload block labels now use the
  module path (e.g., `layers.0.attn`) instead of `ParentClassName.module_name`
  (e.g., `TransformerLayer.attn`). The old format was incompatible with the new
  parameter-level `include_patterns`. Saved profiles must be re-generated.

### Fixed

- vLLM integration now supports v0.11.2 through v0.19.0. Previously broke on
  v0.16+ due to `vllm.attention` module being moved to
  `vllm.model_executor.layers.attention`, and on v0.18+ due to a new
  `subfolder` parameter added to the model loader's weight preparation method.
- FlexTensor log messages (offloading config, loader phases) now visible on
  vLLM v0.18+ where spawn-mode child processes don't inherit parent logging
  state. Loggers use the `vllm.*` namespace to flow through vLLM's handler.
- vLLM snapshot dumps now serialize module parameters as metadata instead of raw
  tensor values, which produced megabytes of unbounded output.
- Profiling traps now use CUDA events instead of `time.time_ns()` for timing. Host-side
  wall-clock time included kernel-launch overhead and scheduler jitter; CUDA events record
  timestamps on the GPU timeline, giving accurate device-side compute duration for strategy
  decisions.
- GPU memory budget (`max_gpu_mem_fraction`) is now capped by actual available GPU memory
  at strategy compute time. Previously, `total * fraction` could exceed available memory
  when CUDA context, KV cache, or framework buffers had already consumed GPU memory,
  causing OOM.

## [0.1.0] — 2026-03-16

<!-- Initial public release. This entry is a release summary (declaration of state), not an
     incremental changelog. Keep a Changelog format applies from the next version onward. -->

FlexTensor 0.1.0 is the initial public release of a PyTorch tensor-offloading library for
running large models on limited GPU memory by dynamically moving tensors between GPU and CPU.

**Core offloading** — `OffloadManager` / `offload()` high-level API with five built-in
strategies (Knapsack, Greedy, NthLayer, Adaptive, Global). GPU memory budget controlled via
`max_gpu_mem_fraction` (default `0.9`); module-level granularity via wildcard
`module_patterns`. Forward methods are patched directly — no proxy wrappers — preserving model
hierarchy, `isinstance` checks, and serialization.

**Profile persistence** — `save_profile()` / `load_profile()` to skip warmup and profiling on
subsequent runs. `load_model_from_profile()` for memory-efficient model loading from saved
profiles (meta-device parameters, selective safetensors weight loading).

**Cross-process shared memory** — `ShmCoordinator` for creator/follower orchestration: the
first process profiles and writes results to shared memory; followers read the shared profile
and jump straight to inference. Opt-in via `shm_enabled=True`. Version-gated to prevent
mismatched FlexTensor versions from sharing state.

**vLLM integration** — `FlexTensorOffloadWorker` with per-layer module patterns for
transformer models. `SnapshotWorker` / `FlexTensorSnapshotWorker` for opt-in GPU and host
memory snapshot collection during worker lifecycle.

**Known limitations** — inference only (no training or backward pass); no data parallelism;
no MoE support; not thread-safe (one thread per manager instance).

[Unreleased]: https://github.com/ai-dynamo/flextensor/compare/v0.6.0...HEAD
[0.6.0]: https://github.com/ai-dynamo/flextensor/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/ai-dynamo/flextensor/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/ai-dynamo/flextensor/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/ai-dynamo/flextensor/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/ai-dynamo/flextensor/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/ai-dynamo/flextensor/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/ai-dynamo/flextensor/releases/tag/v0.1.0
