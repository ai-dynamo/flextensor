<!--
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
-->
# Understanding FlexTensor's Internal Phases

This document explains the internal state machine that FlexTensor uses to manage tensor offloading. These phases are implementation details that users don't need to interact with directly—FlexTensor handles phase transitions automatically. However, understanding them helps explain what happens during model execution and aids in debugging.

## Overview

FlexTensor uses an internal state machine with four phases: **Not Initialized**, **Discovery**, **Profiling**, and **Inference**. After initialization, the system automatically progresses through three active phases (Discovery, Profiling, Inference) during the first few model iterations.

### Why Phases?

Tensor offloading presents a fundamental challenge: to efficiently move model weights between CPU and GPU, we need to know *which* parameters to offload and *when* to transfer them. Making poor decisions leads to either memory exhaustion (offloading too little) or performance degradation (offloading too much or at the wrong time).

FlexTensor solves this by learning about your model's tensor usage patterns before optimizing:

1. **Discovers** which parameters belong to which traps (Discovery phase)
2. **Measures** per-trap execution timing with weight loading (Profiling phase)
3. **Applies** an optimized offloading strategy (Inference phase)

This learning process happens transparently during the first few iterations of model execution.

## State Progression

```
skip_discovery=False (default):
    NOT_INITIALIZED → DISCOVERY → PROFILING → INFERENCE
                            ↓           ↓
                      (discovery_iters) (profiling_iters)

skip_discovery=True, skip honored:
    NOT_INITIALIZED → (DISCOVERY) → PROFILING → INFERENCE
                                          ↓
                                   (profiling_iters)
    DISCOVERY is entered and left inside offload() without consuming any
    forwards; no discovery iterations are driven.
```

The `OffloadManager` tracks the current phase internally and transitions
automatically based on iteration counts configured via `OffloadConfig`.
Under the default `skip_discovery=False` the DISCOVERY phase runs for
`discovery_iters` forwards before profiling. Set `skip_discovery=True`
to derive layer statistics statically from patched modules inside
`offload()` and skip discovery forwards. Use
`OffloadManager.iters_before_inference` for the runtime-actual count.

```python
# Default (run DISCOVERY, then profile)
config = OffloadConfig(discovery_iters=1, profiling_iters=10)

# Skip DISCOVERY via static layer stats (auto-trap / include_patterns path)
config = OffloadConfig(skip_discovery=True, profiling_iters=10)
```

## Discovery Phase

### Purpose

The discovery phase identifies the relationship between modules and their parameters. It answers the question: "Which parameters does each module use?"

### What Happens Internally

1. **Model Preprocessing**: Parameters are moved to CPU and optionally pinned in memory for faster transfers
2. **Tensor Tracking**: FlexTensor records which tensor IDs are associated with each trap
3. **Temporary Materialization**: When a trap needs a weight, it's copied to GPU, used, then released
4. **Statistics Collection**: The system records which tensor IDs are accessed by each trap

### Internal Mechanics

During discovery, FlexTensor uses one of two warmup traps:

- `WarmupTrapDirect` is the default path for normal `nn.Module` offload with forward-patched modules. It starts from the tensors owned by the active trap, materializes them for the duration of the trap, and records direct getter access plus any tensor IDs seen through `__torch_function__`.
- `WarmupTrap` is the indirect fallback for trace/debug/manual paths. It intercepts PyTorch operations via `__torch_function__`, copies traced CPU tensors to GPU on demand, and records tensor IDs used in each operation.

Direct discovery also temporarily rebinds raw parameter storage to the active materialized tensor. This covers custom kernels or Python call sites that read `self.weight` directly instead of entering `__torch_function__`; original storage is restored when the trap exits.

```python
# Internal flow during discovery (simplified)
with WarmupTrapDirect(tensor_manager, layer_name, device_gpu):
    # Known trap tensors are materialized for this block
    # Raw parameter access sees active storage while the block runs
    # Tensor IDs are recorded
    # (No per-iteration timing — durations are measured in the Profiling phase)
    output = layer(input)
```

### Why It Matters

Without discovery, we wouldn't know which weights to preload for each trap. This mapping is essential for the profiling phase to measure realistic transfer overhead.

### Outputs and Model State

At the end of the discovery phase, FlexTensor has collected:

| Output | Description |
|--------|-------------|
| `tensors_map` | Dictionary mapping tensor IDs to CPU tensor references |
| `layer_statistics_collector` | Contains parameter-to-trap mappings (durations are populated in the Profiling phase) |
| `model_ids` | Set of all tensor IDs belonging to the model |

**Model state after discovery**:
- All model tensors reside on **CPU memory**
- For the strategy loader, tensors are **pinned** (if `pinned_memory=True`) at this stage; for block transfer loaders, pinned buffers are allocated later during inference setup
- The model structure is unchanged—only tensor locations have moved
- No GPU memory is permanently allocated yet (weights were copied on-demand and released)

This CPU-resident model with collected statistics is the foundation for the profiling phase.

## Profiling Phase

### Purpose

The profiling phase measures how long each trap takes to execute *with* weight loading overhead included. It answers: "How much time does each module need, including weight transfers?"

### What Happens Internally

1. **Statistics Initialization**: Per-trap statistics from discovery are processed
2. **Weight Loader Setup**: A loader is configured with the parameter-to-trap mapping
3. **Detailed Timing**: Each trap's execution time is measured using CUDA events (`start_event.record()` / `end_event.record()`)
4. **Duration Collection**: Statistics are accumulated across multiple iterations for accuracy

### Internal Mechanics

The profiling phase uses either `Trap` (indirect mode) or `TrapDirect` (direct mode):

**Indirect Mode (`Trap`)**:
- Uses PyTorch's `TorchFunctionMode` to intercept operations
- Replaces CPU tensor references with GPU copies on-the-fly
- Suitable for models where tensor access patterns vary

**Direct Mode (`TrapDirect`)**:
- Uses regular context managers without function interception
- Model is pre-patched to route parameter access through direct getters
- Raw parameter storage is temporarily rebound to the active materialized tensor while the trap runs
- Lower overhead, suitable for most transformer architectures

```python
# Internal flow during profiling (simplified)
with Trap(tensor_manager, layer_name, device_gpu):
    # trap_nesting_guard.acquire() - prevent nested traps
    # tensor_layer_loader.enter() - preload tensors
    start_event.record()

    output = layer(input)

    end_event.record()
    end_event.synchronize()
    duration_ms = start_event.elapsed_time(end_event)
    # tensor_layer_loader.exit() - cleanup
    # Duration recorded for layer
    # trap_nesting_guard.release()
```

### Why It Matters

Profile data enables the offloading strategy (e.g., Knapsack, Greedy, Adaptive, Global) to make informed decisions about:

- Which parameters to keep on GPU vs. offload to CPU
- When to initiate transfers to hide latency
- How to batch transfers for efficiency

### Outputs and Model State

At the end of the profiling phase, FlexTensor has collected:

| Output | Description |
|--------|-------------|
| `layer_stats` | Filtered per-trap statistics with tensor IDs and accumulated timing data |
| `tensor_statistics_map` | Per-tensor statistics (size, transfer time estimates) |
| `tensor_layer_loader` | Configured loader with parameter-to-trap mapping |

**Model state after profiling**:
- Offloaded source weights remain in **CPU memory**; active forwards use temporary GPU
  materializations or views
- With `profile_mode="getter"`: your model's modules have been extended **in place** —
  each module's `__class__` is a FlexTensor-generated subclass whose properties intercept
  parameter and buffer reads. No copy of the model is made
- With the default `profile_mode="view"`: the model is patched in place too, onto
  profile-block views (a `dict` model is shallow-copied). With `transfer_mode="strategy"`,
  its modules are class-swapped at the transition to inference; block transfer modes
  install inference block views directly and never class-swap this path
- See [Model ownership](#model-ownership) below for the exact per-mode lifecycle
- `layer_statistics_collector` contains averaged per-trap timing across all profiling iterations
- System is ready to compute the optimal offloading strategy

The collected timing data is the input for strategy computation in the inference phase.

## Inference Phase

### Purpose

The inference phase applies the computed offloading strategy for production execution. It answers: "How do we execute optimally based on what we learned?"

### What Happens Internally

1. **Strategy Computation**: The load strategy (e.g., Knapsack) determines which weights to load at each trap
2. **Release Strategy**: Complementary strategy determines when to release GPU memory
3. **Tensor Loader Selection**: The appropriate loader is configured based on `transfer_mode`
4. **Model Finalization**: The model is patched with optimized tensor access patterns

### Internal Mechanics

The inference phase uses `TrapInfer` or `TrapInferDirect`:

**Key Differences from Profile**:
- No timing collection (removes measurement overhead)
- Weight loading follows the precomputed schedule
- Memory is released according to the release strategy
- Optimized for throughput rather than data collection

### Transfer Modes

FlexTensor supports different transfer strategies internally:

| Mode | Description |
|------|-------------|
| `strategy` | Basic strategy-based loading and releasing |
| `allocation_block_transfer` | Pre-allocated GPU blocks with batch transfers |
| `raw_block_transfer` | Direct memory management for maximum efficiency |

### Why It Matters

The inference phase is where the performance gains are realized. By using the learned statistics and optimized strategies, FlexTensor achieves:

- Minimal GPU memory usage (weights offloaded to CPU when not needed)
- Low latency overhead (transfers scheduled to overlap with computation)
- Consistent performance (deterministic based on learned patterns)

### Outputs and Model State

At the end of phase transition to inference, FlexTensor has computed:

| Output | Description |
|--------|-------------|
| `load_strategy` | Per-trap decisions on which weights to load to GPU |
| `release_strategy` | Per-trap decisions on which weights to release from GPU |
| `tensor_layer_loader` | Production-optimized loader (e.g., `TensorStrategyLoader` or block-based) |
| `stats` | Computed per-trap statistics with sizes and timing |

**Model state in inference**:
- Model is **finalized** via `prepare_final_model()` with optimized tensor access
- Weights are loaded to GPU **on-demand** per the computed schedule
- GPU memory is **dynamically allocated and released** according to the release strategy
- The model reference in tensor manager is cleared (`self.model = None`) as it's no longer needed for profiling

**Runtime behavior**:
- Weights are preloaded to GPU before each module executes (`tensor_layer_loader.enter()`)
- After module execution, weights may be released based on the release strategy (`tensor_layer_loader.exit()`)
- No timing collection overhead—optimized for production throughput

This is the steady-state for all subsequent model executions.

## State Transitions

The `OffloadManager` handles phase transitions automatically and internally. Conceptually, `update_state()` does the following (the real implementation lives in `offload_manager.py`; the inline comments below are illustrative, not verbatim):

```python
def update_state(self):
    if self._current_phase in {OffloadPhase.NOT_INITIALIZED, OffloadPhase.INFERENCE}:
        return

    # When profiling is suspended during PROFILING, freeze the counter so
    # suppressed passes don't consume the profiling_iters budget.
    if self._tensor_manager.is_profiling_suspended() and self._current_phase == OffloadPhase.PROFILING:
        return

    self._iteration_count += 1

    if self._current_phase == OffloadPhase.DISCOVERY and self._iteration_count >= self.config.discovery_iters:
        self._transition_to_profile()
    elif self._current_phase == OffloadPhase.PROFILING and self._iteration_count >= self.config.profiling_iters:
        self._transition_to_inference()
```

Each transition:
1. Prepares the tensor manager for the new phase
2. Updates the model with appropriate hooks
3. Resets the iteration counter

Users don't need to call this method—it's invoked automatically when using `offload_block` or patched modules.

## Configuration

While users don't interact with phases directly, they can influence phase behavior through configuration:

### Discovery Iterations (`discovery_iters`)

- **Default**: 1
- **Purpose**: How many iterations to run in discovery phase
- **Guidance**: Usually 1 is sufficient unless your model has dynamic tensor access patterns

### Profiling Iterations (`profiling_iters`)

- **Default**: 10
- **Purpose**: How many iterations to collect timing data
- **Guidance**: More iterations = more accurate statistics, but longer startup time

### Example

```python
import flextensor
from flextensor import OffloadConfig, offload

# Configuration affects internal phase duration.
# Under the default `skip_discovery=False`, `discovery_iters` and
# `profiling_iters` both fire.
config = OffloadConfig(
    profiling_iters=5,
    include_patterns=["layers.*"],
)

model = offload(model, config=config)

# First `iters_before_inference` iterations: internal learning
# Subsequent iterations: optimized inference
om = flextensor.get_offload_manager()
for i, batch in enumerate(dataloader):
    output = model(batch)
    if i + 1 == om.iters_before_inference:
        print(f"FlexTensor now serving from {om.phase.value}")
```

## Profiling Data Control

Backend integrations (e.g., vLLM) often run warmup forward passes at mixed batch sizes before profiling begins. These passes fire FlexTensor traps and record junk duration measurements that would pollute the offloading strategy. The profiling data control API lets backends prevent or remove this pollution without reaching into FlexTensor internals.

The suspension state lives in `TensorManager`, the single source of truth. `OffloadManager` reads this state (e.g., in `update_state()`) but does not maintain its own copy.

### API Overview

| Function | Purpose |
|----------|---------|
| `flextensor.clear_profiling_durations()` | Wipe all accumulated duration data. Tensor mappings (discovery) are unaffected. |
| `flextensor.suspend_profiling()` | Suppress duration recording until `resume_profiling()`. |
| `flextensor.resume_profiling()` | Release one outstanding `suspend_profiling()`. Recording resumes once every outstanding suspension has been released. |
| `flextensor.pause_profiling()` | Context-manager form of `suspend_profiling()` / `resume_profiling()`. Guarantees `resume` on exception and shares the refcount with the raw calls, so it nests freely with them. Preferred over the raw calls when the suspended section is lexically scoped. |

### Phase-Dependent Behaviour

When profiling is suspended, the effect on the iteration counter depends on the current phase:

| Phase | Recording | Iteration counter | Rationale |
|-------|-----------|-------------------|-----------|
| Discovery | N/A | **Still advances** | DISCOVERY uses warmup traps → `record_tensors()`, which never consults suspension — the tensor-to-layer mapping is a hard prerequisite for every later phase. The counter advances because each pass contributes valid tensor mapping. |
| Profiling | Fully suppressed | **Paused** | Core protection — `TensorManager.record_all()` is a complete no-op while suspended (skips both tensor IDs and durations), so paused passes contribute nothing to per-layer statistics. The counter is paused so suppressed passes don't consume `profiling_iters` budget. |
| Inference | N/A | N/A | `update_state()` already returns early. No recording or counting. |

> **Note:** When `OffloadConfig(enabled=False)`, FlexTensor uses `NoOpTensorManager`. The phase state machine still advances (`offload()` enters DISCOVERY, and `update_state()` progresses through PROFILING to INFERENCE per `discovery_iters` / `profiling_iters`), but the profiling-control API cannot influence it: `is_profiling_suspended()` always returns `False`, so the "Paused" iteration-counter row above never triggers, and `suspend_profiling()` / `resume_profiling()` / `pause_profiling()` / `clear_profiling_durations()` are all no-ops. There are also no durations being recorded to suppress or clear.

### Usage Patterns

**Proactive suppression (recommended):**

```python
model = flextensor.offload(model, config=config)

flextensor.suspend_profiling()
model(warmup_batch)           # profiling fully suppressed; tensor mapping in DISCOVERY still recorded
flextensor.resume_profiling()

for batch in dataloader:      # durations are now collected for the real workload
    output = model(batch)
```

**Variable batch-size warmup:**

```python
model = flextensor.offload(model, config=config)

# Backends like vLLM run warmup passes at varying batch sizes to
# pre-allocate KV cache and memory pools.  These durations are
# unrepresentative of the real workload and must not enter profiling.
flextensor.suspend_profiling()
for size in [1, 8, 32, 128]:
    model(make_dummy_input(size))   # profiling fully suppressed; tensor mapping in DISCOVERY still recorded
flextensor.resume_profiling()

for batch in dataloader:            # durations are now collected for the real workload
    output = model(batch)
```

**Retroactive cleanup:**

```python
model(warmup_batch)                        # junk recorded
flextensor.clear_profiling_durations()     # wipe it

for batch in dataloader:                   # profiling starts clean
    output = model(batch)
```

> **Caveat:** `clear_profiling_durations()` wipes accumulated duration samples but does **not** reset `OffloadManager._iteration_count`. If the warmup passes already advanced the counter in the PROFILING phase, those iterations are still counted against the `profiling_iters` budget, leaving fewer remaining iterations to collect clean samples. For a fully clean budget, prefer proactive suppression with `suspend_profiling()` / `resume_profiling()` around warmup (which pauses the counter in PROFILING), or combine both as shown below.

**Combined (junk already recorded + noisy section ahead):**

```python
flextensor.clear_profiling_durations()     # wipe existing junk
flextensor.suspend_profiling()
model(warmup_batch)                        # suppressed
flextensor.resume_profiling()
```

## Design Consequences

Understanding the state machine explains some behaviors that might otherwise seem surprising.

**Profiling iteration count affects strategy quality.** The profiling phase accumulates timing statistics across `profiling_iters` iterations. Too few iterations can produce inaccurate estimates, especially on systems with thermal throttling or when sharing the GPU with other processes. If you observe variable inference performance, increasing `profiling_iters` gives the strategy more data to work with.

**Parameter-to-trap mapping is fixed after discovery.** The discovery phase builds a complete map of which parameters belong to which traps. Any module added to the model after `offload()` is called will not be part of this map and will not be offloaded. The system does not re-run discovery when the model changes.

**Phase transitions are irreversible within a run.** Once FlexTensor enters inference phase, it does not return to discovery or profiling. To re-profile (for example, after changing the model), call `release()` and then `offload()` again.

### Model ownership

**`offload()` takes exclusive ownership of the model you hand it, for the whole offload lifecycle.** FlexTensor mutates that object in place rather than working on a copy. While offload is active:

- Do not treat the passed-in model as an independent, pristine copy of your weights. It is not a backup — offloaded weights live in FlexTensor's loader, and block transfer modes consume the original CPU weights outright.
- Do not run the model outside FlexTensor-managed forwards, and do not use it concurrently from another thread or component that assumes unmanaged PyTorch semantics.

When direct mode needs property getters, modules' exact types change because extension swaps each `__class__` for a generated subclass. How long those subclasses last depends on the combination:

| `transfer_mode` | `profile_mode` | Generated subclasses present | Source weights after inference starts |
|---|---|---|---|
| `strategy` | `getter` | From profiling until `release()` | Preserved |
| `strategy` | `view` (default) | From the transition to inference until `release()` | Preserved |
| `allocation_block_transfer` (default), `raw_block_transfer` | `getter` | Profiling only — stripped before block views are installed | Consumed by the destructive loader |
| `allocation_block_transfer` (default), `raw_block_transfer` | `view` | Never — profiling and inference both use data views | Consumed by the destructive loader |

The indirect `profile_mode="torch_function"` path never installs generated subclasses.

The subclasses are never present during discovery. Getter mode installs them at the
transition to profiling; view mode with the strategy loader waits until inference.

While the generated subclasses are installed, `type(module)` no longer matches the original class and the model as a whole is not picklable (`torch.save(model)` on the module itself). `isinstance` checks and `state_dict()` are unaffected.

`OffloadManager.release()` restores the original classes and returns block-backed tensor data to CPU storage before tearing down the loader. Regular CPU block storage is handed to the model without an additional full copy; shared-memory blocks are copied before unmapping. This does not restore the original storage identity or device placement. Cleanup failures retain manager ownership and raise; failed transfer synchronization prevents releasing pins that outstanding transfers may still use.

`TensorManager.shutdown()` also restores classes installed through that manager. Callers of the standalone `prepare_model()` / `extend_nn_module()` helpers should call `restore_model()` themselves; until restoration, the extended model keeps its manager alive.

If a third-party operation has subclassed an extended module, release preserves that
subclass and removes the generated base from its inheritance chain. Removing a PyTorch
parametrization afterwards restores the original module type. If Python rejects the
base change, or a third party has modified the generated base, release instead removes
FlexTensor's descriptors and manager references in place. In that fallback, an inert
base remains in the MRO, so exact-type checks and whole-model pickling can still fail.

Apply **and remove** pruning and weight parametrizations before `offload()` or after
`release()`. This includes `remove_parametrizations()` and `remove_weight_norm()`;
removing a parametrization during offload is unsupported even if it was installed
before `offload()`.
Live-slot getters support replacement and deregistration, but this is not a general
guarantee for transforming weights during offload. Preloaded getters return Tensors,
so pruning can fail when it needs a Parameter, and `parametrizations.weight_norm` can
register untraced GPU buffers instead of parameters. Reading a streamed weight outside
its trap can permanently move it to GPU, reducing offload coverage.

When restoring a strategy profile, only weights outside the offload patterns are
moved in place to GPU before CPU sources are pinned. They bypass loader tracking
and the untimed-tensor rescue path. In-pattern weights kept resident by the strategy
remain loader preloads with CPU sources; `release()` frees their GPU copies.

**Profile persistence can skip discovery and profiling.** By saving the offloading profile after the first run (using `save_profile()`), subsequent runs can load the saved state (using `load_profile()`) and skip the discovery and profiling phases entirely. The loaded state contains the parameter-to-trap mappings, timing statistics, and computed strategy, allowing the system to proceed directly to inference-ready configuration. See `OffloadConfig.profile_storage_dir` for configuration.

For practical guidance on avoiding mistakes related to these behaviors, see [Troubleshooting](../how-to/troubleshooting.md).

## Summary

| Phase | Purpose | Internal Trap Class | Key Output |
|-------|---------|---------------------|------------|
| Discovery | Discover parameter-to-trap relationships | `WarmupTrapDirect` / `WarmupTrap` | Parameter ID mapping |
| Profiling | Measure per-trap execution timing | `Trap` / `TrapDirect` | Per-trap statistics |
| Inference | Apply optimized strategy | `TrapInfer` / `TrapInferDirect` | Production execution |

This state machine approach enables FlexTensor to intelligently offload model weights without requiring manual configuration. By learning from your model's actual behavior, it achieves near-optimal memory efficiency with minimal performance overhead -- all transparently managed as an internal implementation detail.
