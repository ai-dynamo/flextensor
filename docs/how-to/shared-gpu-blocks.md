<!--
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
-->

# Share GPU weight buffers across models

Use one `SharedGpuBlocks` pool for sequential model calls. Streaming refills
weights on each forward; full-model residency reuses weights until another model
claims the pool. Weights must remain immutable while models are attached.

## Allocate after preparing all models

Use deferred allocation when the models have different pack sizes:

```python
pool = flextensor.SharedGpuBlocks(device="cuda:0", defer_allocation=True)
proxies = []
for name, model, example_input, config in models:
    proxy = flextensor.offload(model, name=name, config=config, gpu_blocks=pool)
    manager = flextensor.get_offload_manager(name)
    for _ in range(manager.iters_before_inference):
        with torch.no_grad():
            proxy(example_input)
    proxies.append(proxy)

pool.allocate()
# All proxies can now run, one at a time.
```

Discovery and profiling use private storage. At the inference transition,
each manager packs CPU weights and registers its aligned layout. `allocate()`
uses the largest complete layout, independent of model preparation order,
and binds the models to one allocation. Call it before inference or compilation.
Models in one pool must use independent parameter objects; sharing the same
`nn.Parameter` between managers is rejected before preparation or profile restore.
Tied parameters within one model remain supported by the existing loader rules.
Prepare all models before allocating. To register another set, release every
manager first, or use a new pool.

Saved profiles use the same path: pass
`config.model_copy(update={"gpu_blocks": pool})` to `offload_from_profile()`,
then call `pool.allocate()` after loading every model. Fresh profiling and
profile loading can be mixed. Profiles contain layouts, not pool objects.

The default `defer_allocation=False` keeps the original immediate behavior:
provide `max_bytes` covering all models, or prepare the largest pack first.

Each manager holds a reference to the pool. Releasing one leaves other models
usable; releasing the last drops shared storage and resets the pool for reuse.
The next allocation is sized from the new layouts, keeping an explicit
`max_bytes` limit. Retire CUDA graphs before releasing their managers.
If block cleanup fails partway through, the manager stays attached until its
remaining blocks are released. Other managers can finish releasing without
freeing the pool storage that the failed cleanup still needs.

Strategy replan is not supported while using a shared pool. Requests are rejected
before changing the active loader, so the existing models remain usable. Prepare
a new pool to change layouts; compiled view profiling can measure compiled timings
before the initial allocation without a replan.

## Save a shared-pool configuration

Use a serializable `gpu_pool` specification when configurations must survive a
JSON round trip:

```python
config = flextensor.OffloadConfig(
    gpu_pool=flextensor.SharedGpuPoolSpec(
        name="video-models", device="cuda:0", max_bytes=4 * 1024**3,
        defer_allocation=True,
    ),
)
restored = flextensor.OffloadConfig.model_validate_json(config.model_dump_json())
pool = restored.resolve_gpu_blocks()
```

Managers initialized from matching specifications resolve the same pool in the
current process. Configuration loading, copying, and pool resolution allocate
no GPU storage. With deferred allocation, prepare every model and then call
`pool.allocate()` as above. Keep a reference to the pool if resolving it before
creating managers: the registry holds weak references and releases unused pools.
Conflicting specifications for a live name raise an error.

`gpu_pool.device` must match `cuda:{gpu_device}`. For example, selecting
`gpu_device=1` requires `SharedGpuPoolSpec(..., device="cuda:1")`; the spec
defaults to `cuda:0`. Mismatches are rejected during config validation,
including JSON loading and `model_copy()` updates, before resolving a pool.

`gpu_pool` and the existing runtime-only `gpu_blocks` field are mutually
exclusive. Explicit `gpu_blocks` objects remain excluded from serialized configs.
Pool names here are process-local; they do not connect to CUDA IPC brokers.

## Hold shared storage across a request

Use an explicit claim around the complete generation loop:

```python
with flextensor.claim_memory(model, prepare_weights=False):
    result = model.generate(**inputs)
```

`prepare_weights=True` (the default) fills missing full-model weights before
entering the context. `False` leaves loading to the configured strategy at the
first executed trap. It does not change the strategy or enable prefetch.
Both modes retain weights for reuse until another model claims the pool.
Streaming mode continues transferring weights during inference.

The claim remains exclusive across partial forwards and repeated decoder steps.
Keep the entire operation on the acquiring thread and CUDA stream. Competing
claims currently raise an error; queue concurrent requests in the application.

Always wrap direct partial-model calls, including individual offload units, in a
claim. Calls that bypass both the proxy and a claim do not establish a complete
request boundary: a non-first unit can read stale shared weights, while a call
that misses the last trap can leave the pool reserved. After a failed or abandoned
direct call has ended, release its manager on the same host thread before handing
the pool to another model. [CPU-ANS restoration](lossless-compression.md#profiles-shared-memory-compilation-and-ranks)
drains that loader's pending transfers and clears its abandoned reservation; it
does not revoke an explicit claim or another model's or thread's reservation.


## Disable private resident weights

To include the first trap and small weights in the offloaded pack, we recommend
`OffloadConfig(residency="full_model", keep_resident_weights=False)`. With a
shared pool, these weights share its storage and remain available for repeated
inference until another model takes ownership. The default for
`keep_resident_weights` remains `True`.

This selects a fixed all-layer plan. Streaming uses `num_blocks` round-robin
slots and copies each layer on demand, waiting before compute; this basic path
does not overlap those copies with compute. Full-model mode uses unique slots
and retains bulk or prefetched filling and reuse across repeated inference. Streaming with
`keep_resident_weights=False` pays the full managed-weight copy cost on every
forward, in addition to compute, and can be much slower than the default.
Choose it only when minimizing GPU memory matters more than inference speed.
Use `load_strategy=None`, or a unique-slot strategy to select the full-model
fill policy. Latency budgets that keep weights resident are incompatible.

The option applies to eligible managed tensors. Untraced weights and tensors
pinned for cross-module reference safety retain their existing placement.
Profiling still uses private memory.

Saved layouts are checked before moving weights. A profile retaining eligible
weights privately cannot satisfy `keep_resident_weights=False`; re-profile it.
A rotating-slot profile likewise cannot be loaded as full-model residency.
Compatible layouts remain reusable without profiling.

## CUDA graphs and explicit claims

Normal calls through the offload proxy hold shared memory for the entire
forward. For CUDA graphs, claim explicitly around both capture and replay:

```python
# After profiling/loading every model and pool.allocate():
capture_stream = torch.cuda.Stream()
capture_stream.wait_stream(torch.cuda.current_stream())
graph = torch.cuda.CUDAGraph()
with torch.cuda.stream(capture_stream), torch.no_grad():
    with flextensor.claim_memory(model):
        model(static_input)  # warm up on the capture stream
    capture_stream.synchronize()
    with flextensor.claim_memory(model), torch.cuda.graph(graph, stream=capture_stream):
        static_output = model(static_input)

with torch.cuda.stream(capture_stream), flextensor.claim_memory(model):
    graph.replay()
```

`model` is the proxy returned by `offload()`; a manager or manager name is
also accepted. Keep all work within one claim on the same CUDA stream.
Successive claims may use different streams: release records a GPU event,
and the next claim waits for it before accessing shared storage. Other owners
cannot enter while a claim is active. This process-local backend rejects
overlapping claims; future backends may block.

For `full_model`, the default `prepare_weights=True` loads a missing pack before
capture/replay, including when using the prefetch strategy. The captured graph contains compute only
for managed weights. Repeated claims for the same valid model skip loading.

For streaming, capture the normal forward so the graph contains its weight
transfers. Claim provides exclusivity; replay performs the captured transfers.
CPU packs and GPU addresses must remain alive and unchanged until the graphs
are no longer used. Release managers only after their graphs are retired.

## Prefetched full-model filling

`UniqueBlockPrefetchStrategy` uses the same unique slots as bulk residency.
It enqueues the pack at the first trap, then waits for each layer's copy before
compute. Subsequent forwards reuse the valid pack without copying.

The strategy simulates fill stalls from transfer and compute timings.
`max_stall_ms` can leave more weights privately resident to meet a latency
budget; it is incompatible with `keep_resident_weights=False`.
An active budget requires positive, finite transfer estimates for each
prefetched tensor, from `memory_stats` or its measured `load_time_ms`.
Missing or invalid estimates raise `StrategyComputeError`; collect transfer
measurements or leave `max_stall_ms` unset.

To preserve prefetched filling inside a request-wide claim, use
`claim_memory(model, prepare_weights=False)`. The first executed trap schedules
the fill; subsequent decoder steps reuse the completed pack without transfers.
