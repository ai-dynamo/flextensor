<!--
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
-->
# Glossary

Canonical definitions for terms used throughout the FlexTensor documentation.
Terms marked with a dashed underline elsewhere in the docs show a tooltip
with their short definition on hover.

---

## Core Concepts

### Tensor

A PyTorch tensor — usually a model **parameter** (learnable weight) or **buffer**
(non-learnable state such as running statistics).

The documentation uses three related terms at different levels of specificity:

- **"weight"** or **"model weight"** — used in prose when describing what gets
  offloaded, transferred, loaded, or released. This is the most common term in
  user-facing text.
- **"parameter"** — used when the `torch.nn.Parameter` type matters (e.g.,
  parameter discovery, parameter-to-trap mapping).
- **"tensor"** — used in code identifiers (`TensorManager`, `tensor_ids`), named
  features (tensor discovery), and anywhere the referent could include buffers or
  other non-parameter tensors in the future.

### Inner Tensor Field

A tensor attached as a custom attribute to another tensor — for example,
`weight.scale` used for FP8 dequantization. Inner tensor fields are not standard
PyTorch parameters, so they require [tensor discovery](explanation/tensor-discovery.md)
to be found and offloaded together with their parent tensor.

### Module

A `torch.nn.Module` instance in the model graph. Modules are the unit that
[include patterns](#include-pattern) select and [traps](#trap) wrap. In
documentation prose, "module" refers to what gets executed (the `forward`
call), while "trap" refers to the FlexTensor wrapper around that execution
(loading weights, timing, releasing memory).

### Plain Tensor Attribute

A tensor stored directly on a module, such as `module.scale`, without registration
as a parameter or buffer. It differs from an [inner tensor field](#inner-tensor-field),
which belongs to another tensor. View profiling can replace either kind of attribute
with a block view, so teardown must restore these bindings as well as parameter data.

### In-place Module Extension

Preparing the caller's existing modules for offload without copying their structure.
Getter paths temporarily assign generated subclasses with properties for parameter
and buffer slots; module identity stays the same, but the exact Python class changes.
This is separate from [forward patching](#forward-patching-auto-trap), which wraps
module execution in traps.

See: [Model ownership](explanation/phases.md#model-ownership)

### Tensor Getter

A property installed on an extended module that reads the current parameter or
buffer slot and asks the active loader for a materialized tensor when that tensor
is traced. It follows slot replacements instead of retaining the initial parameter.
A getter needs a compatible loader; profile getters must be removed before switching
to block-transfer inference, which accesses tensor views directly.

### Module Class Restoration

Removing FlexTensor's generated getters and restoring the module's class behavior.
Manager cleanup removes only extensions it owns and preserves subclasses
added by third parties. This does not restore tensor storage or device placement;
that is a separate [tensor data restoration](#tensor-data-restoration) step.

### Tensor Data Restoration

Restoring tensor values and bindings before releasing loader-owned storage.
For view profiling, this includes parameter `.data`, buffers, plain tensor attributes,
and container entries that refer to profile views. Normal `release()` preserves
managed tensor values, but does not promise their original storage identity or device.

### Layer

A layer in the model architecture — for example, a transformer layer
(`model.layers.0`). In documentation prose, "layer" is reserved for this
model-architecture meaning. FlexTensor-specific concepts use "trap" (the
wrapper) or "module" (the `nn.Module`).

!!! warning "\"Layer\" in code identifiers"
    Internal code uses "layer" in identifiers like `LayerStatistics` and
    `layer_stats` where "trap" is the precise meaning. See the
    [Trap vs layer note](#trap) for details. Issue #116 tracks renaming
    these identifiers.

### Include Pattern

A glob-style string in `OffloadConfig.include_patterns` that selects which modules
or parameters to include for offloading. Supports `*` (match any sequence) and
`?` (match a single character). Patterns are matched against both module paths
(from `named_modules()`) and parameter paths (from `named_parameters()`).

**Module-level patterns** (e.g., `"layers.*"`) patch matching modules and offload
all their parameters. **Parameter-level patterns** (e.g., `"layers.*.weight"`)
automatically derive the parent module pattern for patching, but only offload
parameters that match the full pattern.

See: [Configuration — Include Patterns](explanation/configuration.md#include-exclude-patterns)

### Root Model

The `nn.Module` that FlexTensor offloads: the model passed to `offload()`, or the
model the vLLM worker takes over. FlexTensor plans traps only for modules inside
the root model.

In vLLM speculative decoding, the root model is the *target model*, the model
whose output is served.

### External Caller

Code outside the [root model](#root-model)'s forward pass that runs modules of the
root model. An external caller is not part of the root model's trap plan.

In vLLM speculative decoding, the *draft model* is an external caller: an MTP
(multi-token prediction) module or EAGLE head that proposes tokens for the target
model to check, and runs the target model's embedding and LM head itself.

### Shared Module

A module of the [root model](#root-model) that an
[external caller](#external-caller) also runs. A shared module must hold its
weights on the GPU whenever the external caller runs it, not only inside the root
model's forward pass. A root-model tensor that an external caller also holds stays
on the GPU too, even when its module is not shared.

In vLLM speculative decoding, the target model's embedding and LM head are shared
modules of the draft model.

---

## Trap System

### Trap

A context manager that wraps a module's `forward` method to manage weight loading,
timing measurement, and memory release for that module. Each matched module gets its
own trap instance.

Internal trap classes by phase:

| Phase | Indirect mode | Direct mode |
|-------|---------------|-------------|
| Discovery | `WarmupTrap` | `WarmupTrapDirect` |
| Profiling | `Trap` | `TrapDirect` |
| Inference | `TrapInfer` | `TrapInferDirect` |

!!! note "Trap vs layer in code identifiers"
    Internal code uses "layer" in names like `LayerStatistics`, `layer_stats`,
    and `layer.label` — these all represent per-trap data, not model layers.
    A future refactor (see backlog) will rename these to `TrapStatistics`,
    `trap_stats`, etc. Until then, read "layer" in code identifiers as "trap."
    In documentation prose, "layer" is reserved for model architecture (e.g.,
    "transformer layer", `model.layers.*`).

### Forward Patching (Auto Trap)

The mechanism used by `flextensor.offload()` to automatically replace each matched
module's `forward` method with a trap wrapper. The patched module is marked with
`_ft_original_forward_func` and `_ft_offload_name` attributes.

"Forward patching" and "auto trap" are synonyms. Contrast with [manual trap](#manual-trap).

### Manual Trap

An `offload_block()` context manager that the user places explicitly around model
code. Used when forward patching is not feasible — for example, when custom logic
sits between module calls.

Requires `skip_discovery=False` on the `OffloadConfig` (the default);
`skip_discovery=True` short-circuits DISCOVERY and never captures
tensor mappings that only manual blocks can enumerate, so
`offload_block()` raises a `RuntimeError`.

```python
config = OffloadConfig(...)  # skip_discovery=False by default
model = flextensor.offload(model, config=config)
manager = flextensor.get_offload_manager()
with manager.offload_block("layer_0"):
    x = model.layer_0(x)
```

### Gap Trap

A trap whose module contains no offloadable weights. Gap traps extend the
[transfer window](#transfer-window) for neighboring traps, allowing earlier
pre-fetching. Sometimes called "gap layer" in code identifiers — see the
[Trap vs layer note](#trap) above.

### Direct Mode

Trap implementation that routes parameter access through materialized tensors
without per-operation dispatch interception. During discovery and profiling, raw
parameter storage can be temporarily rebound to the active materialized tensor;
during inference, the prepared model uses direct getters or block-backed tensor
views. Lower overhead than indirect mode.

### Indirect Mode

Trap implementation that intercepts PyTorch operations via `__torch_function__` to
replace CPU tensor references with GPU copies on the fly. More flexible than direct
mode (handles varying access patterns) but adds dispatch overhead.

---

## States

FlexTensor uses an internal state machine that progresses automatically:

```text
NOT_INITIALIZED → DISCOVERY → PROFILING → INFERENCE
```

See: [Internal Phases](explanation/phases.md)

### Discovery Phase

First active phase. It is driven when `skip_discovery=False`, and also when
`skip_discovery=True` was requested but no patched modules were reachable —
the manager then falls back to a real discovery phase and
`OffloadManager.skip_discovery_honored` reads `False`. When the skip does
fire, no discovery *forwards* are consumed: `offload()` still enters
`DISCOVERY` briefly before transitioning to `PROFILING`, so a diagnostic dump
sampled between the two can legitimately observe that phase. When driven, runs
for `discovery_iters` iterations and
discovers which parameters belong to which traps via direct module
ownership, direct getter access, or `WarmupTrap` operation interception
depending on mode. Also referred to as the "parameter discovery phase."

### Profiling Phase

Second active phase. Runs for `profiling_iters` iterations. Measures per-trap
execution timing using CUDA events. The collected statistics feed into strategy
computation. "Profiling" is the process; the [offload profile](#offload-profile)
is the artifact it produces.

### View Profiling

The `profile_mode="view"` profiling path. Module tensors reference views into a GPU
block with a shared prefix and a rotating region loaded for each trap. A view in the
rotating region is valid for its active trap, not a permanent copy of that tensor's
values. Teardown restores the model's tensor bindings before discarding the profile
block. This profiling mode is distinct from the inference [transfer mode](#transfer-mode).

### Inference Phase

Third active phase (steady-state). Applies the computed offloading and release
strategies for production execution. No timing collection overhead.

---

## Strategies

### Offloading Strategy

An algorithm that decides which weights to keep on GPU and which to move to CPU,
based on profiling data. Configured via `OffloadConfig.load_strategy`.

Built-in strategies: `KnapsackStrategy`, `GreedyStrategy`, `NthLayerStrategy`,
`AdaptiveKnapsackStrategy`, `AdaptiveStrategy`, `GlobalOffloadStrategy`,
`GlobalTensorSelectionStrategy`.

See: [Strategies reference](api/strategies.md)

### Release Strategy

An algorithm that decides when to free GPU memory after a trap finishes executing
its module. Complementary to the offloading strategy — the offloading strategy
decides *what* to load; the release strategy decides *when* to unload.

### Assignment Strategy

An algorithm that maps weights to [memory blocks](#memory-block) for pipelined
transfer. Controls how weights are distributed across pre-allocated GPU blocks.

Built-in: `StrictRoundRobinAssignment`, `OptimizedRoundRobinAssignment`.

### Memory Mode

Strategy operating mode activated by setting `max_gpu_mem_fraction` to a float
in the range `(0.0, 1.0]`. The strategy keeps peak GPU usage within the
specified budget.

### Latency Mode

The default standalone strategy mode, activated by
`max_gpu_mem_fraction=None`. The strategy optimises for minimum offloading
latency based on `transfer_budget_scale`, with no explicit memory cap.

### Strategy Replan

Rebuilding the [offloading strategy](#offloading-strategy) after INFERENCE from
timings measured under the real runtime — `torch.compile`d units or captured
CUDA graphs — instead of the eager timings collected during the
[profiling phase](#profiling-phase). Requested with `request_strategy_replan()`,
which returns the number of forwards (or graph replays) to drive; FlexTensor
measures across them, then rebuilds the strategy and its loader.

A replan can only rebuild while FlexTensor still has access to the **source
weights**: the original values, not stale rolling GPU-slot contents. Raw offloading
retains CPU copies before the first inference loader is built; CPU-ANS reconstructs
those values from canonical raw/compressed backing without a duplicate raw snapshot.
A successful rebuild consumes this one-shot availability, so it cannot be repeated.
`OffloadManager.strategy_replan_status` reports whether a replan is available
and whether it applied.

See: [torch.compile](how-to/torch-compile.md)

---

## Transfer System

### Transfer Mode

The mechanism for physically moving weights between CPU and GPU. Configured via
`OffloadConfig.transfer_mode`.

| Value | Description |
|-------|-------------|
| `"strategy"` | Basic strategy-based loading |
| `"allocation_block_transfer"` | Pre-allocated GPU memory blocks with shared memory support (default) |
| `"raw_block_transfer"` | Pre-allocated GPU memory blocks, legacy — no shared memory support |

### Memory Block

A pre-allocated GPU memory region used by block-based transfer modes
(`allocation_block_transfer`, `raw_block_transfer`). The number of blocks is
controlled by `OffloadConfig.num_blocks` and `min_blocks`.

!!! note "Block vs offload_block()"
    "Block" alone in the transfer context means a GPU memory region; its CPU
    counterpart is a [host block](#host-block). `offload_block()` is an unrelated
    API — it is a context manager for [manual traps](#manual-trap).

### Host Block

A pinned CPU memory region that packs offloaded weights for block-based transfer
modes, so they reach a [memory block](#memory-block) in large contiguous copies.
In both pinning modes, a host block is registered in place with `cudaHostRegister`,
on [huge pages](#huge-pages) where they copy faster. With SHM, host blocks live in the
shared segment instead. Host blocks land on the
[GPU-local NUMA node](#gpu-local-numa-node) of the GPU they are copied to,
unless the process binds its memory or CPUs elsewhere; a shared SHM segment
lands on the GPU-local NUMA node of the process that creates it.

### Memory-Block Controller

The part of a block-transfer loader that owns its [host blocks](#host-block) and
[memory blocks](#memory-block), copies host blocks into memory blocks, and
performs [tensor data restoration](#tensor-data-restoration) for the tensors bound
to its views. When it holds the only copy of the source weights, as with
[CPU-ANS](#cpu-ans), restoration decodes them and its release failures stop teardown.

### CPU-ANS

An optional block retrieval path using nvCOMP's lossless **Asymmetric Numeral
Systems (ANS)** codec. The canonical compressed payload resides on CPU; retrieval
transfers compressed bytes to GPU and decodes the original raw block into its
existing output slot. It never changes model dtype. By default (`cpu_ans_planning`)
the strategy plans placement on the ANS retrieval cost; with planning off, the raw
planner's placement is unchanged. A winner must be byte-exact, resource-admitted, strictly smaller, and
strictly faster to retrieve, and retains no persistent raw backup.

See: [Use lossless CPU-ANS offloading](how-to/lossless-compression.md)

### Transfer Window

The time available to pre-fetch the next trap's weights while the current trap's
module executes on GPU. [Gap traps](#gap-trap) extend transfer windows.

### Pinned Memory

Page-locked CPU memory that enables asynchronous, non-blocking CPU-to-GPU
transfers via DMA (Direct Memory Access). Controlled by
`OffloadConfig.pinned_memory`; `OffloadConfig.pinned_memory_mode` chooses how
the memory is pinned.

### Huge Pages

Transparent huge pages of 2 MiB, which [host blocks](#host-block) use instead of
small pages only where copies from them run faster. The **huge-page probe**
measures this once per process, for all GPUs: huge pages must copy at least 10%
faster in the median round and faster in every round. Huge pages also stop once
getting them costs over three times what small pages would.

### GPU-Local NUMA Node

The host NUMA node nearest a GPU, as the GPU's PCI device reports it. Copies
between the GPU and [pinned memory](#pinned-memory) on this node run fastest.
On hosts that expose GPU memory as NUMA nodes, such as Grace-based systems,
those nodes are never a GPU-local NUMA node. Write "NUMA node", not "node",
which also means a machine in multi-node serving.

### Remote Host Memory

[Pinned memory](#pinned-memory) on any NUMA node other than the
[GPU-local NUMA node](#gpu-local-numa-node) of the GPU that copies it. Copies
to and from remote host memory cross the link between NUMA nodes and run
slower.

---

## Profiles and Persistence

### Offload Profile

The serialized artifact produced by discovery and profiling: parameter-to-trap maps,
timing statistics, and the computed strategy. Saved via `save_profile()` and
reloaded via `load_profile()` or `offload_from_profile()` to skip those phases on
subsequent runs.

Not to be confused with the [profiling phase](#profiling-phase), which is the
phase that *produces* the profile.

---

## Debugging and Diagnostics

### Instrumentation

The `enable_instrumentation` feature that captures component initialization
arguments and writes them to disk. Answers "how was each component configured?"

### Diagnostics

The `enable_diagnostics` feature that logs strategy decisions after computation:
memory transfer statistics, per-trap duration statistics, and the block assignment
table. Answers "which weights landed in which block and why?"

### Tensor Discovery

The mechanism that finds tensors not traced through normal `__torch_function__`
interception — typically tensors accessed by custom CUDA/Triton kernels.
Uses three strategies in sequence: auto trap discovery, module tracker discovery,
and prefix matching.

See: [Tensor Discovery](explanation/tensor-discovery.md)
