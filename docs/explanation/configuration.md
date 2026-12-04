<!--
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
-->
# Understanding FlexTensor Configuration

This document explains the configuration system in FlexTensor—how it works, what each option controls, and how to make informed decisions about configuring tensor offloading for your workload.

## Overview

FlexTensor uses `OffloadConfig` to control all aspects of tensor offloading behavior. The configuration system is designed around three principles:

1. **Sensible defaults**: Works out-of-the-box for most use cases
2. **Progressive disclosure**: Simple cases need few options; advanced tuning is available when needed
3. **Multiple sources**: Configure via Python code, files, or environment variables

```python
from flextensor import OffloadConfig, offload

# Minimal configuration - uses sensible defaults
config = OffloadConfig()

# Tuned configuration for specific requirements
config = OffloadConfig(
    gpu_device=0,
    profiling_iters=10,
)

model = offload(model, config=config)
```

!!! warning "Single-thread only"
    FlexTensor is **not thread-safe**. The entire offloading lifecycle — setup, discovery, profiling, and inference — must run on one thread. Do not call `offload()`, run forward passes on a patched model, or access the same offload manager from multiple threads concurrently. If you need per-thread offloading, use a separate named manager and model per thread (see [Troubleshooting](../how-to/troubleshooting.md#fix-cross-thread-manager-access-errors)).

## Configuration Loading

FlexTensor supports three ways to load configuration, with clear precedence rules.

### Precedence Order

When multiple sources provide the same option, higher precedence wins:

1. **Explicit kwargs** (highest) — `OffloadConfig(gpu_device=1)`
2. **Environment variables** — `FT_GPU_DEVICE=1`
3. **Configuration file** — `gpu_device = 1` in file
4. **Default values** (lowest) — Built-in defaults

### Loading from Environment Variables

Environment variables use the `FT_` prefix by default:

```bash
export FT_ENABLED=1
export FT_GPU_DEVICE=0
export FT_DISCOVERY_ITERS=2
```

```python
from flextensor import load_config_from_env

config = load_config_from_env()  # Reads FT_* variables
```

!!! note "Environment-only Loading"
    When loading from environment variables without a config file, `enabled` defaults to `False`. You must explicitly set `FT_ENABLED=1` to enable offloading. This prevents accidental offloading when environment variables are partially set.

!!! note "Disabling and Unknown Variables"
    - `FT_ENABLED=0` turns FlexTensor off completely: `load_config()` ignores the config file and every other `FT_*` variable, so a stale or mistyped variable cannot stop the host application from starting.
    - A config file that does not set `enabled` enables offloading, because `enabled` defaults to `True` in `OffloadConfig`.
    - Otherwise, an unknown `FT_*` variable raises `ValueError` and suggests the closest known name (for example, `FT_ENABLE` → `FT_ENABLED`).

### Loading from Files

FlexTensor supports INI, JSON, and YAML formats:

=== "INI Format"

    ```ini
    ; flextensor.conf
    [flextensor]
    enabled = true
    gpu_device = 0
    discovery_iters = 1
    profiling_iters = 10
    ```

=== "YAML Format"

    ```yaml
    # flextensor.yaml
    enabled: true
    gpu_device: 0
    discovery_iters: 1
    profiling_iters: 10
    ```

=== "JSON Format"

    ```json
    {
      "enabled": true,
      "gpu_device": 0,
      "discovery_iters": 1,
      "profiling_iters": 10
    }
    ```

```python
from flextensor import load_config, load_config_from_file

# Auto-detect format from extension
config = load_config("flextensor.yaml")

# Or use the file-only loader (no env override)
config = load_config_from_file("flextensor.conf")
```

### Combined Loading

The `load_config()` function combines all sources with proper precedence:

```python
from flextensor import load_config

# File + env vars + kwargs (precedence: kwargs > env > file > defaults)
config = load_config(
    config_path="flextensor.yaml",  # Base configuration
    use_env=True,                     # Override with FT_* env vars
    gpu_device=1,                     # Override with explicit value
)
```

## Core Configuration Options

### Enabling Offloading

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `enabled` | bool | `True` | Master switch for offloading |
| `gpu_device` | int | `0` | GPU device index to use |
| `include_patterns` | list[str] | `["*"]` | Patterns to include for offloading. Each entry is a `<glob>` (module / parameter path), an explicit `name:<glob>`, or a `class:<glob>` matching on the module's class. Default `["*"]` works for quick experimentation; use specific patterns (e.g., `class:*DecoderLayer` or `model.layers.*`) for transformer pipelining. |
| `exclude_patterns` | list[str] | `[]` | Patterns to exclude from offloading (same three forms as `include_patterns`). Applied after `include_patterns`. |

#### Include / Exclude Patterns

The `include_patterns` option specifies which modules in the model to offload. Each entry has one of three forms:

| Form | Selects on | Example |
|------|-----------|---------|
| `<glob>` | Module / parameter path (default) | `layers.*`, `*.weight` |
| `name:<glob>` | Module / parameter path (explicit) | `name:layers.*` |
| `class:<glob>` | Module's class (short name or FQCN) | `class:SharedExpertMLP`, `class:torch.nn.*.Linear` |

Bare patterns behave like `name:`. Globs support `*` (match any sequence) and `?` (match a single character).

```python
config = OffloadConfig(
    include_patterns=["layers.*", "embed", "head"],
)
model = offload(model, config=config)
```

Name patterns can also target individual parameters instead of entire modules. This is useful when you want to offload only specific weight tensors (e.g., large linear weights) while keeping others (e.g., small biases or normalization scales) on GPU:

```python
config = OffloadConfig(
    include_patterns=["*.weight"],
)

# Or target specific parameters within a module subtree
config = OffloadConfig(
    include_patterns=["layers.*.weight"],
)
```

The `class:` form matches on the module's Python class, so it is robust against path renames across upstream model revisions. Each pattern is tested against both `type(module).__name__` and the fully-qualified class name (`f"{cls.__module__}.{cls.__qualname__}"`); a match on either wins. Class patterns are module-level only — a `class:` match cascades to every parameter of the matched module.

```python
# Offload every SharedExpertMLP module regardless of where it sits in the tree
config = OffloadConfig(
    include_patterns=["class:SharedExpertMLP"],
)

# Disambiguate when multiple packages define a class with the same short name
config = OffloadConfig(
    include_patterns=["class:torch.nn.*.Linear"],
)
```

To exclude specific modules or parameters, use `exclude_patterns`. Exclude entries accept the same three forms:

```python
config = OffloadConfig(
    include_patterns=["layers.*", "embed", "head"],
    exclude_patterns=["head", "*.norm", "class:MoELayer"],
)
```

Patterns can also be set via environment variables as comma-separated lists. The `class:` / `name:` prefixes work in env vars too:

```bash
FT_INCLUDE_PATTERNS="layers.*,embed,head" FT_EXCLUDE_PATTERNS="class:MoELayer,*.norm" python my_script.py
```

See [Pattern Matching](pattern-matching.md) for the full matching semantics, including parameter-level vs. module-level matching, FQCN globs, and the dict-model caveats for `class:` patterns.

!!! tip "vLLM worker default patterns"
    When no custom `FT_INCLUDE_PATTERNS` / `FT_EXCLUDE_PATTERNS` are set, `FlexTensorOffloadWorker` installs vLLM-oriented defaults: decoder-layer class includes, common embedding/norm/head paths, and excludes for known MoE sidecars and tiny router/gating tensors that should stay GPU-resident.

    The class patterns give each transformer layer/block its own offload trap, enabling FlexTensor to overlap CPU→GPU transfers with GPU computation without depending on a specific `model.layers.*` path. The exact lists live in `VLLM_DEFAULT_INCLUDE_PATTERNS` and `VLLM_DEFAULT_EXCLUDE_PATTERNS` in `src/flextensor/contrib/vllm/_patterns.py`. For models with a different layout, inspect module names and classes with `model.named_modules()` and set `FT_INCLUDE_PATTERNS` / `FT_EXCLUDE_PATTERNS` accordingly.

The default `["*"]` matches all top-level child modules. It is a reasonable starting point for quick experimentation, but for transformer models in production, prefer specific patterns such as `class:*DecoderLayer` or `model.layers.*`. With `["*"]`, every top-level child is wrapped in a single coarse trap, which prevents per-trap pipelining. With layer-level class or name patterns, each matched module gets its own trap, and FlexTensor can overlap CPU→GPU transfers for trap N+1 while the GPU computes trap N.

When `enabled=False`, FlexTensor passes through to normal PyTorch execution with no overhead. This is useful for:

- Toggling offloading in production without code changes
- A/B testing offloading vs. baseline
- Disabling offloading on machines with sufficient GPU memory

### Memory Management

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `pinned_memory` | bool | `True` | Use pinned memory for CPU-resident weights |
| `pinned_memory_mode` | `"torch" \| "host_register"` | `"host_register"` | How to pin: `"host_register"` (`cudaHostRegister`, pins existing storage in place — lower peak host RAM) or `"torch"` (copies into a fresh pinned buffer). Any other value is rejected at config-construction time. |
| `shm_enabled` | bool | `False` | Select SHM-backed allocation; applications must also coordinate creator/follower roles |
| `shm_namespace` | str \| None | `None` | Stable base namespace for SHM blocks; required when SHM is enabled |
| `shm_wait_timeout` | float | `0.0` | Timeout (seconds) for followers waiting on creator; `0.0` waits indefinitely |
| `max_gpu_mem_fraction` | float \| None | `None` | GPU memory budget as a fraction of total device memory (e.g. `0.9` = 90%). `None` = latency mode (no constraint). |

#### Pinned Memory

Pinned (page-locked) memory is required for non-blocking CPU→GPU transfers on a separate CUDA stream. This lets FlexTensor overlap weight transfers with GPU computation, hiding offloading latency. The trade-off is higher host memory pressure (pinned pages cannot be swapped). Disable when host memory is scarce:

```python
config = OffloadConfig(pinned_memory=False)
```

`pinned_memory_mode` controls *how* the pinning is done:

- `"host_register"` (default) — `cudaHostRegister`. Pins the existing allocation in place; no copy, no power-of-two rounding. Requires CUDA; on a CUDA host with a broken `cudart` binding, raw-only offloading falls back to `"torch"` with a warning, but CPU-ANS raises `RuntimeError`. On a CPU-only host, `pinned_memory=True` raises `RuntimeError` at `OffloadManager`/`TensorManager` construction — set `pinned_memory=False` for CPU-only deployments.
- `"torch"` — copies the tensor into fresh pinned memory: a mapping of its own, rounded up to a page and pinned with `cudaHostRegister` and released when the copy is freed. On a host without a usable `cudart`, the copy comes from PyTorch's caching pinned allocator instead, which rounds the allocation up to the next power of two and can substantially inflate host memory usage.

In both modes, FlexTensor allocates each [host block](../glossary.md#host-block) itself and pins it in place with `cudaHostRegister`, so host blocks are not rounded up to a power of two. Host blocks of one huge page or more use [huge pages](../glossary.md#huge-pages) on hosts where copies from them run faster. In `"torch"` mode on a host without a usable `cudart`, blocks are pinned with `tensor.pin_memory()` instead.

```python
config = OffloadConfig(pinned_memory=True, pinned_memory_mode="torch")
```

This option can also be set via the `FT_PINNED_MEMORY_MODE` environment variable:

```bash
FT_PINNED_MEMORY_MODE=host_register   # cudaHostRegister, lower peak host RAM (default)
FT_PINNED_MEMORY_MODE=torch            # PyTorch's pinned allocator
```

!!! note "Scope of `pinned_memory_mode`"
    `pinned_memory_mode` controls how the **ordinary non-SHM weight and raw-block paths** pin host memory. When `shm_enabled=True` and `pinned_memory=True`, the SHM segment itself is registered in place via `cudaHostRegister` regardless of the mode you choose — POSIX shared-memory buffers can't be re-allocated through PyTorch's pinned allocator. This is why `OffloadConfig(shm_enabled=True, pinned_memory=True, pinned_memory_mode="torch")` already gives you in-place pinning for the SHM segment.

    [CPU-ANS compressed payloads](../how-to/lossless-compression.md#pinned-memory-footprint)
    require `pinned_memory_mode="host_register"` and use page-aligned, in-place
    registrations to avoid power-of-two rounding. This requirement also applies to
    SHM creators and followers. CPU-ANS fails if registration is unavailable; it does
    not fall back to PyTorch pinning.

    SHM mappings, CPU-ANS payloads, and the non-SHM `"host_register"` path use `cudaHostRegisterPortable` through
    `torch.cuda.cudart()`. The ordinary non-SHM `"torch"` path copies weights outside blocks
    into mappings of their own that it registers the same way. CUDA host registration is process-local, so every
    process that attaches to an SHM segment registers its own mapping and unregisters it during
    teardown. CuPy is not required.

!!! note "Resolved mode vs. requested mode"
    `OffloadConfig.pinned_memory_mode` always reports the value you set; it never mutates. Two construction-time outcomes can differ from a naive read of the field:

    - **CUDA available, cudart binding broken/missing** — for raw-only offloading, `TensorManager` falls back from `"host_register"` to `"torch"` and emits a `WARNING` log naming the cause; pinning still happens via `torch.Tensor.pin_memory()`. CPU-ANS rejects this fallback and raises `RuntimeError` before allocating offload buffers.
    - **CUDA unavailable** — `pinned_memory=True` raises `RuntimeError` at `OffloadManager`/`TensorManager` construction. Offloading without a GPU has no purpose, and silently degrading to pageable transfers would mask the misconfiguration as a perf regression. Set `pinned_memory=False` on intentional CPU-only deployments.

#### GPU Memory Limit

`max_gpu_mem_fraction` controls how much of the GPU's total memory FlexTensor may use. It accepts `None` or a `float` in the range `(0.0, 1.0]`, where `0.9` means "use at most 90% of total device memory."

The default is `None`: *latency mode*. FlexTensor applies no explicit GPU-memory
cap and chooses the strategy for minimum offloading latency based on
`transfer_budget_scale`:

```python
config = OffloadConfig()  # Latency-first default: no explicit memory cap
```

Set a fraction to opt into *memory mode*. The fraction is resolved to an
absolute byte count at runtime and then **capped by actual available GPU
memory**. If other consumers (CUDA context, KV cache, framework buffers) have
already used some GPU memory, the effective budget will be lower than
`total * fraction`. This ensures the strategy never targets more memory than is
actually free. The same config works portably across GPU SKUs with different
memory capacities.

```python
config = OffloadConfig(
    max_gpu_mem_fraction=0.9,  # Memory mode: cap FlexTensor at 90%
)
```

!!! note "Budget capping and minimum memory"
    If the budget is capped, a warning is logged with the adjusted value. If available
    GPU memory drops below 256 MiB, a `RuntimeError` is raised — see
    [Troubleshooting](../how-to/troubleshooting.md#step-4-check-for-insufficient-free-gpu-memory-error).

This option can also be set via the `FT_MAX_GPU_MEM_FRACTION` environment variable:

```bash
FT_MAX_GPU_MEM_FRACTION=0.8   # Use 80% of GPU memory (memory mode)
FT_MAX_GPU_MEM_FRACTION=none  # Use latency mode explicitly (also accepts "null" or "")
```

#### Shared Memory (Cross-Process Weight Sharing)

Shared memory requires POSIX and is not supported on Windows, including
`shm_enabled=True` and `SharedOffloadSession`.

`shm_enabled=True` selects POSIX-SHM allocation but does not elect a creator or
construct followers. For workers sharing a profiled model, use
[`SharedOffloadSession`][flextensor.shared_offload.SharedOffloadSession]. It owns
per-manager election, publication, failure propagation, and cleanup while the
application supplies checkpoint-loading and lightweight follower model factories.

```python
import flextensor as ft

config = ft.OffloadConfig(transfer_mode="allocation_block_transfer")

with ft.SharedOffloadSession("my_run", wait_timeout=3600) as session:
    model = session.offload_from_profile(
        "profiles/model",
        config=config,
        name="model",
        creator_model_factory=load_checkpoint_model,
        follower_model_factory=build_meta_model,
    )
    run_inference(model)
```

The application provides the two factories and `run_inference` in this example.
Both factories must construct matching registered parameter and buffer names.
Only the creator reads the disk profile and invokes the checkpoint factory.
Followers wait for publication, build their model topology (normally on `meta`),
copy resident parameters and buffers to their target device, and attach managed
tensors to the shared CPU blocks.

Create one session in each worker after spawning and use it from its creating
thread. Workers in the same sharing group use the same base namespace; each
manager `name` gets an independent, compact namespace and creator election. Use
a different base namespace for independent launches. The session copies the
configuration and supplies its SHM namespace without changing the caller's object.
[`validate_options(...)`][flextensor.shared_offload.SharedOffloadSession.validate_options]
checks namespace and timeout input without opening resources.

Each manager uses one coordinator heartbeat to retain its profile and tensor
blocks until the last participant leaves. A follower that has joined can finish
building its model and attach the blocks after the creator closes. Sessions
reserve their named managers until cleanup succeeds; close the session before
reconfiguring or reusing those managers. Context exit discards disposable models
without copying managed weights into private storage. Call
[`close(preserve_models=True)`][flextensor.shared_offload.SharedOffloadSession.close]
when the underlying models need to retain those values after release.

Generic sessions manage their own SHM lifetime so unrelated Python process families
can share a namespace without one family's resource tracker removing another's names.
Local vLLM SHM workers must start with `spawn` so they share a resource tracker. Set
`VLLM_WORKER_MULTIPROC_METHOD=spawn` before launching the server; other worker start methods are rejected.
The local vLLM integration uses the workers' common Python resource tracker as a fallback: remaining tensor and
profile payloads are removed when the server's process family exits, even if worker cleanup was skipped,
provided the resource tracker survives shutdown. The coordinator, ownership journal, and heartbeat metadata stay
available so explicit cleanup can recover any payloads left if the tracker is interrupted. Run
`cleanup_namespace(...)` as shown below to
remove this metadata and any remaining payloads. Normal coordinated shutdown removes both.
Killing the entire process group or container with `SIGKILL` does not guarantee automatic SHM reclamation.

Compiled forwards are supported, but strategy replanning is disabled for shared
sessions because published blocks must remain fixed. Failed initialization
publishes the creator error before cleanup when possible. Failed cleanup retains
the remaining resources so `close()` can be retried. To keep the underlying
models usable, preserve their weights on close:

```python
session.close(preserve_models=True)
```

If block cleanup fails partway through, resolve the reported cause and retry the
same call on the same session. Already restored weights remain intact, and cleanup
retries the remaining resource handles rather than reading released blocks. Do not
switch to discarding models as a workaround when you still need their weights.

If workers were killed before closing, reclaim their resources explicitly with
[`cleanup_namespace(...)`][flextensor.shared_offload.SharedOffloadSession.cleanup_namespace]:

```python
ft.SharedOffloadSession.cleanup_namespace(
    "my_run", manager_names=["model"], timeout=60
)
```

Pass the exact base namespace and manager names used by that run. Stop all its
workers and prevent new joins first. The caller must share their IPC namespace
and lock-directory view (`TMPDIR`). Cleanup uses the ownership journal and
heartbeat leases, without creating a coordinator, loading models, or probing
PIDs across containers. Killed participants' leases expire after 30 seconds.
`timeout` bounds waiting across all requested managers; zero attempts cleanup
immediately. Missing generations are a no-op. Cleanup also retires generations
left by FlexTensor 0.5 (SHM protocol v4). Other protocols or malformed metadata
raise an error without guessing resource ownership. Earlier managers
may already be removed if a later one fails; retrying is safe. Stable setup-lock
files remain to preserve synchronization. A supervisor or operator must run
cleanup if the entire serving launcher is killed.

Joining requires an existing, unexpired participant lease. When none remains,
admission fails before the new worker registers its heartbeat. After workers
are killed, their leases may remain valid for up to 30 seconds from their last
heartbeat. During that interval, a new worker can attach to a previously ready
generation, reuse its weights, and keep it alive beyond the original leases'
expiry. Stop workers, prevent new joins, and complete cleanup before reusing
the namespace for a fresh run. A surviving follower can retain a generation
after its creator exits.

The lower-level `OffloadManager` path requires both `shm_enabled=True` and an
explicit non-empty `shm_namespace`; its caller owns coordination and lifecycle.
A stable model identity can first be converted with
`flextensor.shm.compute_shm_namespace(...)`.

When `shm_wait_timeout` is `0.0` (the default), the lower-level path has no overall
wait limit. `SharedOffloadSession` defaults to 300 seconds and also accepts
`wait_timeout=0.0` for no overall limit. The FlexTensor vLLM worker passes through
`shm_wait_timeout`, including its zero default. Both paths check the creator heartbeat
while initialization is in progress. Positive timeouts also bound coordination-lock
acquisition; scheduler delays can make measured elapsed time slightly longer
than the configured value.

These options can also be set via `FT_SHM_ENABLED`, `FT_SHM_NAMESPACE`, and
`FT_SHM_WAIT_TIMEOUT` environment variables.

##### Profile restoration and publication

Restoration uses an explicit creator or follower role. Creators discard saved
SHM block names and allocate fresh blocks in the current namespace. Followers
require the published block-name map and managed-tensor dtype, shape, and stride
metadata; incompatible or incomplete metadata is rejected before attachment.
Meta placeholders take their dtype and packed stride from the published state.

[`TensorManager.export_state()`][flextensor.tensor_manager.TensorManager.export_state]
rebuilds a snapshot from live allocation views and block names after restoration.
The session publishes that snapshot rather than reusing names or tensor IDs from
the original disk profile. Existing schema-v3 profiles may omit the additive
dtype/layout fields: creators load them and rebuild the metadata before sharing
with followers. Published profiles are copied during restoration so the caller's
state object remains unchanged.

##### Low-level SHM protocol and ownership

SHM protocol v5 stores `INITIALIZING`, `READY`, or `FAILED` in the coordination
header. The creator calls
[`ShmCoordinator.notify_ready()`][flextensor.shm.coordinator.ShmCoordinator.notify_ready]
after publication, or [`mark_failed(error)`][flextensor.shm.coordinator.ShmCoordinator.mark_failed]
if initialization fails. Followers call
[`wait_for_ready(timeout=...)`][flextensor.shm.coordinator.ShmCoordinator.wait_for_ready]:
a published failure raises [`ShmCreatorFailedError`][flextensor.shm.coordinator.ShmCreatorFailedError],
and an expired creator heartbeat during initialization raises
[`ShmCreatorDiedError`][flextensor.shm.coordinator.ShmCreatorDiedError].
The timeout includes coordination-lock acquisition; `None` has no overall wait limit.
All participants must use the same FlexTensor and protocol versions. Do not mix
binaries within a live generation.

Heartbeat identities distinguish individual participants, including separate handles
in the same process. [`ShmCoordinator.memory_owner`][flextensor.shm.coordinator.ShmCoordinator.memory_owner]
lets profiles and tensor blocks share one heartbeat and lifetime. Pass it as `shm_owner` to
[`AllocationManager`][flextensor.allocation_block.AllocationManager],
[`SharedTensorStore.create_from_model()`][flextensor.shm.tensor_store.SharedTensorStore.create_from_model],
or [`SharedTensorStore.attach()`][flextensor.shm.tensor_store.SharedTensorStore.attach]. Blocks
remain attachable after the creator closes while another participant remains.
Failed cleanup retains the resources needed to retry
[`close()`][flextensor.shm.coordinator.ShmCoordinator.close].

Owned blocks support the built-in file and semaphore lock backends. The ownership
registry records their lock names as well as their SHM names, and the last participant
unlinks both. Each block initializes under its own lock; the coordinator lock only
protects registration and resource opening. Closing waits for local child setup to
finish and rejects new setup. The coordinator's own lock remains stable across namespace reuse.

[`SharedTensorStore`][flextensor.shm.tensor_store.SharedTensorStore] publishes resident parameters and
registered buffers separately from offloaded allocation blocks. Followers validate
the manifest's dtype, shape, stride, and byte ranges before copying tensors to
their target device. Tied registrations and buffer persistence are preserved.

!!! note "vLLM local data parallelism"
    For its supported single-node local `mp` topology, the FlexTensor vLLM worker owns the
    `SharedOffloadSession` lifecycle. The SHM path requires vLLM 0.17.0 or
    later and a compatible read-only profile. It uses the same compilation and
    CUDA-graph checks as the non-SHM path. See the
    [vLLM example](https://github.com/ai-dynamo/flextensor/blob/main/examples/vllm/README.md#share-weights-across-local-data-parallel-workers)
    for the DP=2 workflow and complete support envelope.

### Profiling Configuration

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `skip_discovery` | bool | `False` | Skip DISCOVERY and derive tensor-to-layer mappings statically from patched modules. Leave at `False` when the model uses manual `offload_block()` blocks — `offload_block()` raises when this is `True`. |
| `discovery_iters` | int | `1` | Iterations to discover parameter-to-trap mappings. Only consulted when `skip_discovery=False`. |
| `profiling_iters` | int | `10` | Iterations to measure execution timing |

FlexTensor learns your model's behavior during initial iterations:

```
Under skip_discovery=False (default): DISCOVERY (discovery_iters) → PROFILING (profiling_iters) → INFERENCE
Under skip_discovery=True:            PROFILING (profiling_iters) → INFERENCE
Remaining iterations in both cases:  Optimized execution with learned strategy
```

Use `OffloadManager.iters_before_inference` for the exact path-aware
count (accounts for `skip_discovery`, compiled offload, and replan paths)
instead of summing the config fields by hand.

#### Tuning Iteration Counts

**`skip_discovery`**: Leave at `False` (default) so DISCOVERY runs —
required for manual `offload_block()` blocks. Set `True` for the
auto-trap path (offloading via `include_patterns`) to cut startup time.
When keeping discovery, tune `discovery_iters`:

- Dynamic control flow affecting parameter access patterns → 2-3 iterations
- Variable-length inputs that change which parameters are used → 2-3 iterations
- Static shapes → 1 iteration

**`profiling_iters`**: More iterations = more accurate timing estimates. Consider:

- **Noisy environments**: Increase to 20-50 for shared/cloud GPUs
- **Deterministic workloads**: 5-10 is often sufficient
- **Quick experimentation**: Reduce to 3-5 for faster iteration

```python
# Production deployment (accurate profiling)
config = OffloadConfig(profiling_iters=20)

# Development/debugging (fast iteration)
config = OffloadConfig(profiling_iters=3)
```

### Transfer Modes

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `transfer_mode` | str | `"allocation_block_transfer"` | Weight transfer strategy |
| `num_blocks` | int | `4` | Number of memory blocks for block transfer |
| `min_blocks` | int | `4` | Minimum blocks for assignment optimization |

FlexTensor supports different transfer strategies:

| Mode | Description | Best For |
|------|-------------|----------|
| `strategy` | Basic strategy-based loading | Simple models, debugging |
| `allocation_block_transfer` | Pre-allocated GPU blocks | Most production workloads |
| `raw_block_transfer` | Direct memory management | Maximum efficiency |

Both block loaders pre-allocate GPU buffers and reuse them across transfers. The default
`allocation_block_transfer` adds padding to align tensor starts to 128-byte boundaries.
`raw_block_transfer` packs tensor bytes consecutively without padding, so each tensor's start
must already be a multiple of its element size. For example, a three-byte `uint8` tensor followed
by a float32 scalar is not valid raw packing: the scalar would start at byte 3 rather than a
multiple of 4. The raw loader rejects such layouts before packing changes any source weights;
aligned scalars still work. This requirement applies with or without CPU-ANS.

For mixed-dtype layouts that need padding, select `allocation_block_transfer` explicitly. See
[raw-loader alignment errors](../how-to/troubleshooting.md#raw-loader-alignment-errors) for an example.

#### Lossless CPU-ANS

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `cpu_ans_enabled` | bool | `False` | Experimental, opt-in compressed CPU backing only for exact offloaded blocks that are byte-exact, resource-admitted, strictly smaller, and faster to transfer plus decode. Requires pinned block transfers, `pinned_memory_mode="host_register"`, usable CUDA host registration, and the optional compression extra matching the CUDA stack. See [validation limits](../how-to/lossless-compression.md#validation-limits). |
| `ans_buffer_bytes` | int | `536870912` (512 MiB) | Maximum shared compressed GPU staging per loader, not the block size or total codec memory. Must exceed 1 MiB and fit a worst-case native chunk; larger blocks use multiple batches. |
| `ans_memory_accounting` | bool | `False` | Check each codec allocation against the GPU budget the plan left, keeping the block raw if it does not fit. When a GPU budget applies (`max_gpu_mem_fraction` or a vLLM-derived budget), the strategy budget always reserves the worst-case codec footprint, so this is a safety check; `False` warns once that it is off. Physical-memory checks and actual reporting always remain active. Inert without CPU-ANS. Temporary: it will be removed in a future release. |
| `cpu_ans_planning` | bool | `True` | Plan offloading with the predicted CPU-ANS retrieval cost. Startup calibrates decode and samples each weight's compression ratio; the strategy plans on the cheaper of a raw copy and an ANS upload plus decode, and each offloaded block follows that decision instead of being timed. Inert without CPU-ANS. Testing switch: `False` times every block for comparison; it may be removed in a future release. |
| `cpu_ans_verify_plan` | bool | `False` | Also compress every planned block exactly, including blocks restored from a saved profile, and log how its ratio and decision differ from the sampled plan. Diagnostic; adds startup time. Requires `cpu_ans_planning`. |

With `cpu_ans_planning=True` (the default), the strategy plans on the ANS cost, so GPU
residency, block assignment, and the transfer schedule can differ from raw-only
offloading. With `cpu_ans_planning=False`, the raw strategy, GPU residency, block
assignment, and transfer schedule remain unchanged. An ANS winner retains compressed backing **without a raw backup**;
rejected candidates stay raw. Startup calibration can temporarily require more
memory than raw-only setup. Native workspace and descriptors are additional to
the staging limit and are included in actual codec GPU-memory reporting in both modes.
Release and rebuild an active CPU-ANS manager before changing `ans_memory_accounting`.

Set these through Python configuration or `FT_CPU_ANS_ENABLED`,
`FT_ANS_BUFFER_BYTES`, `FT_ANS_MEMORY_ACCOUNTING=on/off`, `FT_CPU_ANS_PLANNING`, and
`FT_CPU_ANS_VERIFY_PLAN` when using an environment-based configuration loader. CPU-ANS
also requires the default `pinned_memory_mode="host_register"` / `FT_PINNED_MEMORY_MODE=host_register`;
an explicit `"torch"` override is rejected when CPU-ANS is enabled. See
[Use lossless CPU-ANS offloading](../how-to/lossless-compression.md) for installation,
selection measurements, SHM/profile compatibility, restoration, and qualification
limits. These options are fixed after manager initialization; release and rebuild
to change them.

#### Minimum Blocks

`min_blocks` sets the lower bound of the block-count search range used by the assignment optimizer. Lower values give the optimizer more freedom and reduce GPU memory consumed by FlexTensor's memory blocks, but may hurt pipelining throughput. The value must be at least 2 (pipelined execution requires two blocks).

```python
config = OffloadConfig(
    num_blocks=4,
    min_blocks=2,  # Let optimizer try fewer blocks to save GPU memory
)
```

This option can also be set via the `FT_MIN_BLOCKS` environment variable.

#### Gap Traps and Transfer Windows

Gap traps are traps whose modules contain no offloadable weights. When a model has sequential gap traps between offloadable traps, the effective transfer window — the time available to pre-fetch the next trap's weights — is larger than a single module's execution time.

`GapAwareWindow` exploits this by computing transfer windows that span gap layers, allowing FlexTensor to start pre-fetching earlier. `strategy_has_transfer_gaps()` detects whether a computed strategy contains such gaps. When gap layers are detected during inference setup, transfer rearrangement is automatically enabled to take advantage of the extended windows.

### Strategy Configuration

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `transfer_budget_scale` | float | `1.0` | Multiplier on the time budget for weight transfers |
| `transfer_benchmark_sync` | `"auto" \| "all_ranks" \| "off"` | `"auto"` | Whether ranks run the startup transfer benchmark at the same time |
| `load_strategy` | Strategy | `None` | Override automatic strategy selection |

#### Transfer Benchmark on Multi-GPU Hosts

At startup, each process times host-to-device copies to build the transfer curve the strategy
plans with. GPUs behind one PCIe switch share its uplink, so two of them copying at once each
get about half the bandwidth. Tensor-parallel ranks load the same layer at the same time while
serving, so they share the link then too.

With `transfer_benchmark_sync="auto"` (the default), FlexTensor synchronizes only where it
knows that is safe. vLLM's tensor-parallel ranks barrier on the tensor-parallel group before each benchmarked size and after the last. Those ranks load
the same layer at the same time while serving, while pipeline stages and data-parallel
replicas do not. They then share the link while measuring as well, instead of overlapping
only when they happen to start within a second of each other. Outside vLLM, `"auto"` does
not synchronize: there the benchmark runs inside the forward hook after the last profiling
forward, and ranks whose forwards depend on each other or run independently would wait on
each other forever.

`transfer_benchmark_sync="all_ranks"` (or `FT_TRANSFER_BENCHMARK_SYNC=all_ranks`) barriers on the
default process group instead, for jobs whose ranks run their forwards in lockstep, such as
DDP, FSDP or tensor-parallel inference with `torchrun`. Every rank of the group must reach
the benchmark at the same point, so do not use it when only some ranks offload, when some
ranks restore a saved profile and others don't, when ranks are configured with different
load strategies, for pipeline-parallel stages (a stage waits at the barrier before sending
activations the next stage needs to finish its own forward), or for data-parallel ranks
that serve independent request streams and so finish profiling at different times. Under
vLLM, every tensor-parallel rank runs the benchmark when it builds its offload state, also
when it accepts a saved profile, so every rank reaches the barrier.

Either barrier runs on the group's CPU (gloo) backend when it has one, so it takes no GPU
memory. A NCCL-only group, such as `torch.distributed.init_process_group()` creates by default
on a GPU, uses a NCCL barrier, which creates a NCCL communicator on its first call if the
group has none yet. Each rank still keeps and plans with its own curve, so GPUs with different
links to host memory keep different curves. On a CPU group, a rank whose barrier times out
raises an error naming `FT_TRANSFER_BENCHMARK_SYNC=off`. A NCCL barrier timeout cannot be
caught, so on a NCCL-only group each rank logs that hint as a warning before the first
barrier.

`TensorManager(transfer_benchmark_sync=...)` also accepts a callable, which is called before
each benchmarked size and after the last. Use it to synchronize ranks that no built-in mode
covers: a subgroup such as one data-parallel replica's tensor-parallel ranks, or processes on
GPUs behind one PCIe switch that share no `torch.distributed` group, through a barrier of your
own. The benchmark calls it, and FlexTensor skips the benchmark when a saved profile is
restored or when the strategy plans from the layer statistics' transfer times instead:
`KnapsackStrategy`, `GreedyStrategy`, `NthLayerStrategy`, `UniqueBlockResidentStrategy`
(including `UniqueBlockPrefetchStrategy`) and `AllLayersStrategy`.

#### Understanding Strategies

FlexTensor includes several offloading strategies. The table below is a conceptual comparison of the most commonly used strategies; it is not a complete list. See the [Strategies reference page](../api/strategies.md) for the full API.

| Strategy | Algorithm | Best For |
|----------|-----------|----------|
| `KnapsackStrategy` | Dynamic programming optimization | General use |
| `GreedyStrategy` | Cumulative compute-budget heuristic | Quick approximation |
| `NthLayerStrategy` | Offload every Nth layer | Predictable patterns |
| `AdaptiveKnapsackStrategy` | Knapsack with runtime adaptation | Variable workloads |
| `AdaptiveStrategy` | Evaluates multiple candidates, selects best | Default automatic selection |
| `BudgetFillStrategy` | Facade: greedy + layer/tensor DE (keeps best min-offload plan) | Hard GPU budget with minimal offload |
| `BudgetFillGreedyStrategy` | Ranked-prefix scan under a hard peak budget | Same budget goal; fastest deterministic solver |
| `BudgetFillLayerDEStrategy` | DE over per-layer offload fractions (~n_layers vars) | Same budget goal; may find better layer mixes |
| `BudgetFillTensorDEStrategy` | DE over per-tensor binary selection | Fallback when best set is not a layer prefix |
| `GlobalOffloadStrategy` | Global optimizer across all layers | Maximizing overall memory reduction |
| `GlobalTensorSelectionStrategy` | Metaheuristic search (`"DE"` or `"SA"`) | Highest-quality solution when runtime allows |

When `load_strategy=None` (the default), FlexTensor runs `AdaptiveStrategy` internally. `AdaptiveStrategy` evaluates multiple candidate strategies and selects the one with the lowest estimated overhead that satisfies the memory constraint. When `max_gpu_mem_bytes` is set, `BudgetFillStrategy` is included with layer DE on and tensor DE off (Adaptive uses `GlobalTensorSelectionStrategy` under `extra_optimization` for expensive tensor search). Direct `BudgetFillStrategy()` defaults both DE solvers on and does not skip them solely because the peak already pinches the budget (a tight peak does not prove minimum offload):

```python
from flextensor import OffloadConfig, AdaptiveStrategy, BudgetFillStrategy

# Default Adaptive (includes BudgetFill when a GPU budget is set)
config = OffloadConfig(load_strategy=AdaptiveStrategy())

# Add GlobalTensorSelection
config = OffloadConfig(
    load_strategy=AdaptiveStrategy(extra_optimization=True)
)

# BudgetFill alone (layer + tensor DE on by default)
config = OffloadConfig(load_strategy=BudgetFillStrategy(n_blocks=4))
```

Override `load_strategy` only when you have specific requirements:

```python
from flextensor import OffloadConfig, GreedyStrategy

# Force greedy strategy for faster startup (less optimal offloading)
config = OffloadConfig(load_strategy=GreedyStrategy())
```

### Profile Phase Mode

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `profile_mode` | str | `"view"` | How the profile-phase model is wired to the per-trap loader |

`profile_mode` selects the mechanism used during the **profiling** phase. For `view` and `getter` — both variants of the model-patching runtime — the choice affects only the profile phase and has no effect on discovery or inference. `torch_function` additionally selects the indirect runtime (it forces `_direct_mode=False`), which also changes the warmup and inference trap classes.

| Mode | Description | Compatibility |
|------|-------------|---------------|
| `view` | Default. Profile model is patched with views into a single rotating GPU block (sized to the largest per-label exclusive footprint) plus a fixed prefix for tensors shared across labels. The timed region contains no property-getter indirection, so per-trap timings are cleaner than `getter`'s; for block-transfer loaders this also matches the access pattern used at inference. Both modes do the H2D copy before the timing window opens, so neither includes transfer cost in the per-trap duration. | All `transfer_mode` values |
| `getter` | Profile model uses Python property getters that route every parameter access through the per-trap loader. Lower GPU memory footprint during profile than `view`, at the cost of attribute-getter overhead in per-trap durations. | All `transfer_mode` values |
| `torch_function` | `TorchFunctionMode` traps that rewrite tensor arguments per call, without patching the model. Fallback for models that don't tolerate the patching used by `getter` or `view`. Significant per-op overhead; not torch.compile-compatible. | `transfer_mode='strategy'` only (block transfers also require patching the model) |

```python
config = OffloadConfig(profile_mode="view")
```

This option can also be set via the `FT_PROFILE_MODE` environment variable. Invalid combinations are rejected at config construction.

!!! note "Memory cost of `view`"
    `view` pre-allocates roughly *(bytes of the largest label's exclusive tensors) + (total bytes of tensors shared across labels)* of GPU memory for the duration of the profile phase (released before the inference loader is built). An equally-sized host-memory staging block is allocated alongside it. On models that already run close to the GPU memory ceiling, switch to `profile_mode="getter"` to keep the profile-phase footprint to one layer's tensors at a time.

!!! note "When to switch from `view`"
    Picking `getter` instead of the default is appropriate when (a) the profile phase OOMs under `view`, or (b) your model rejects `.data` reassignment on its parameters (for example, custom parameter classes with overridden ``__setattr__``). Picking `torch_function` is appropriate only when the model also rejects the synthetic-subclass + property-descriptor patching used by `getter`.

### Profile Storage

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `profile_storage_dir` | str | `None` | Directory for profile persistence |
| `profile_read_only` | bool | `False` | Only load profiles, don't save |

Profile storage enables skipping the discovery/profiling phases on subsequent runs by saving and loading offload profiles. Profiles are stored as JSON files in the specified directory.

```python
config = OffloadConfig(
    profile_storage_dir="/tmp/flextensor_profiles",
    profile_read_only=False,  # Allow saving profiles (default)
)

# First run: (discovery →) profiling → save → inference
om = flextensor.get_offload_manager()
model = om.offload(model, config=config)
for _ in range(om.iters_before_inference):
    model(sample_input)
om.save_profile()  # Saves to profile_storage_dir

# Subsequent runs: load profile → inference (faster startup)
om = flextensor.get_offload_manager()
om.set_config(config)
om.load_profile(model=model)  # Loads from profile_storage_dir
```

Set `profile_read_only=True` to prevent accidental profile overwrites in production deployments.

### Debugging Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `enable_instrumentation` | bool | `False` | Capture component initialization args |
| `instrumentation_output_dir` | str | `".flextensor/instrumentation"` | Instrumentation output directory |
| `enable_diagnostics` | bool | `False` | Log memory transfer statistics, per-trap duration statistics, and block assignment table after strategy computation |
| `offload_timing` | `"off"` / `"eager"` / `"cuda_graph"` | `"off"` | Inference transfer / compute / wait timing; `"cuda_graph"` uses external CUDA events for replay readback (PyTorch ≥ 2.8). Requires a block `transfer_mode` (not `strategy`). |
| `piecewise_prefetch` | `"off"` / `"warn"` / `"error"` | `"warn"` | Policy when a PIECEWISE join forces outstanding H2D onto the critical path. Integrations must call loader `join_after_forward()` before each piece's `capture_end`; otherwise only the last-trap join runs and mid-piece boundaries are neither joined nor checked. |

These options help diagnose offloading behavior:

- **`enable_instrumentation`**: Captures the arguments passed to FlexTensor components at initialization time and writes them to `instrumentation_output_dir`. Useful for reproducing configuration state.
- **`enable_diagnostics`**: Logs three tables after strategy computation: a Memory Transfer Statistics table (tensor size → transfer time and bandwidth), a Trap Duration Statistics table (per-trap timing: min, max, median, avg, std, coefficient of variation), and the block assignment table (at NOTICE level 25). The Trap Duration Statistics table lists every offload trap created during profiling — it is the authoritative way to confirm which include patterns were applied as traps. Useful for diagnosing per-trap pipelining setup and inspecting why specific weights were assigned to specific pipeline blocks.
- **`offload_timing`**: Measures H2D overlap during inference (not just profiling). See [Measure transfer overlap during inference](../how-to/configure-for-common-scenarios.md#measure-transfer-overlap-during-inference).
- **`piecewise_prefetch`**: Warns (default) or errors when a PIECEWISE join breaks async H2D overlap. FlexTensor does not discover piece boundaries itself — the integration must call the block loader's `join_after_forward()` before each piece's `capture_end`. Without that, only the last-trap join runs, so mid-piece boundaries are neither joined nor checked by this policy.

The distinction between `enable_diagnostics` and `enable_instrumentation` is scope: `enable_diagnostics` reports strategy decisions (which tensors landed in which block and why); `enable_instrumentation` captures component initialization arguments (how each component was configured).

Enabled diagnostics use INFO records even when the root or `flextensor` logger is set to WARNING. FlexTensor uses reachable application handlers and adds a stderr fallback when their thresholds would drop diagnostic INFO. The fallback stops emitting records when an application handler can accept their level, including when that handler is added after diagnostics setup. Custom handler filters remain authoritative. Ordinary FlexTensor INFO records still follow the application's logger levels; vLLM integration routes them through vLLM's configured handlers.

```python
# Enable instrumentation for debugging
config = OffloadConfig(enable_instrumentation=True)

# Inspect strategy decisions
config = OffloadConfig(enable_diagnostics=True)

# Measure transfer/compute/wait overlap during inference
config = OffloadConfig(offload_timing="eager")
```

!!! warning "Performance Impact"
    Instrumentation and offload timing add overhead. Use for measurement and debugging, not as a default production setting.

### Tensor Discovery

Tensor discovery ensures that all tensors are properly tracked, even those accessed by custom kernels that bypass PyTorch's dispatch system (such as Triton kernels used in FP8 inference). Both untraced tensor discovery and ModuleTracker are always enabled.

See [Tensor Discovery](tensor-discovery.md) for a detailed explanation of how the discovery mechanism works.

## Configuration Recipes

For ready-to-use starting configurations covering memory-constrained systems, performance-focused deployments, quick experimentation, and production, see [How to Configure FlexTensor for Common Scenarios](../how-to/configure-for-common-scenarios.md).

## Summary

| Category | Key Options | Typical Tuning |
|----------|-------------|----------------|
| **Core** | `enabled`, `gpu_device` | Set based on deployment |
| **Memory** | `pinned_memory`, `max_gpu_mem_fraction`, `shm_enabled` | Balance memory vs. performance |
| **Profiling** | `discovery_iters` (only when `skip_discovery=False`), `profiling_iters` | More iters = more accurate |
| **Transfer** | `transfer_mode`, `num_blocks`, `min_blocks`, `cpu_ans_enabled`, `ans_buffer_bytes`, `ans_memory_accounting` | Raw by default; CPU-ANS is opt-in |
| **Debug** | `enable_diagnostics`, `enable_instrumentation`, `offload_timing` | Only when troubleshooting / measuring |

Start with defaults, measure performance, and tune based on your specific workload characteristics. The profiling system will adapt to your model's actual behavior, so explicit strategy configuration is rarely needed.
