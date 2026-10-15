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

Strategy replan is not supported while using a shared pool. Requests are rejected
before changing the active loader, so the existing models remain usable. Prepare
a new pool to change layouts; compiled view profiling can measure compiled timings
before the initial allocation without a replan.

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

For `full_model`, claim loads a missing pack before capture/replay. The captured graph contains compute only
for managed weights. Repeated claims for the same valid model skip loading.

For streaming, capture the normal forward so the graph contains its weight
transfers. Claim provides exclusivity; replay performs the captured transfers.
CPU packs and GPU addresses must remain alive and unchanged until the graphs
are no longer used. Release managers only after their graphs are retired.
