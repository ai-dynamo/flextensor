<!--
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
-->
# Serve a vLLM model with FlexTensor

This tutorial serves `Qwen/Qwen2.5-72B-Instruct` on one NVIDIA H100 with the
FlexTensor vLLM worker. It takes over the model state after vLLM loads the
model, places model weights according to a FlexTensor offloading strategy, and
can refresh an offload profile from serving traffic.

`serve.sh` forwards every argument after the model name to `vllm serve`. This
tutorial leaves model-specific vLLM settings at their defaults.

## Requirements

- An NVIDIA GPU supported by vLLM, with enough host RAM for offloaded weights.
- Docker with NVIDIA Container Toolkit, or an equivalent environment with FlexTensor and vLLM installed.
- vLLM 0.17.0 or later. This tutorial uses the `vllm/vllm-openai:v0.25.1` image.
- Run the commands from the FlexTensor repository root.

## Tutorial: build and reuse a decode profile

The first run uses conservative timing statistics because its profile directory
is empty. It then measures pure decode batches and writes an offload profile.
The second run loads those measured timings and computes a new strategy for the
current model, configuration, transfer benchmark, and GPU memory budget.

### 1. Create an empty profile directory

Use a different directory when changing the model, GPU topology, or the batch
type being measured.

```bash
mkdir -p "$PWD/.flextensor-profiles/qwen2.5-72b-h100-decode"
```

Make sure the directory is empty for this first run. Profiles without parallel
metadata are not reused. For a default single-GPU run, a new profile write
replaces an existing root `profile.json`. Read-only runs leave it unchanged.

### 2. Start with conservative statistics and collect timings

```bash
docker run --rm --gpus all --ipc=host -p 8000:8000 --entrypoint bash \
  -e FT_MAX_GPU_MEM_FRACTION=0.7 \
  -e FT_PROFILING_ITERS=10 \
  -e FT_PROFILE_STORAGE_DIR=/profiles \
  -v "$PWD/.flextensor-profiles/qwen2.5-72b-h100-decode:/profiles" \
  -v "$PWD/examples/vllm:/workspace" \
  vllm/vllm-openai:v0.25.1 \
  -c '/workspace/install.sh && exec /workspace/serve.sh Qwen/Qwen2.5-72B-Instruct'
```

`FT_MAX_GPU_MEM_FRACTION` is the FlexTensor budget for model weights. It is
separate from vLLM's `--gpu-memory-utilization`, which also accounts for KV
cache and runtime allocations.

In another terminal, send requests until the server has collected ten pure
decode batches. The collector stops after the tenth matching iteration, so
extra requests are not sampled:

```bash
for _ in {1..10}; do
  bash examples/vllm/client.sh Qwen/Qwen2.5-72B-Instruct
done
```

Wait for this log message before stopping the server:

```text
refreshed profile saved path=/profiles/<topology>/<shard>/profile.json samples=10
```

The file on the host is
under `.flextensor-profiles/qwen2.5-72b-h100-decode/`; the log gives its exact path.
`<topology>/<shard>` above stands for the resolved parallel configuration and
worker coordinates. TP, PP, PCP, DCP, and EP settings isolate profiles.
The topology directory uses a fixed field order and omits default values:
TP2×PP2 uses `tp2-pp2`, without `dp1`, `pcp1`, `dcp1`, or disabled EP.
The rank directory lists active worker axes, including rank zero. TP2×PP2
uses names such as `tp0-pp0` and `tp1-pp0`; it does not add inactive DP or CP axes.
With no separate worker axes, there is no rank directory. With all topology
defaults, the path is `<storage>/profile.json`. Nondefault EP settings are included
in the topology directory name. Saved metadata keeps all topology and rank fields explicit.
Dense-model DP replicas share profiles across replica counts; vLLM normalizes
these independent workers to DP=1. The preserved replica index selects DP rank 0
as the sole writer. MoE profiles retain DP-size isolation, and EP workers keep
separate expert-shard profiles. Use separate `FT_PROFILE_STORAGE_DIR` roots for
deployments that need different timing profiles.

`FT_VLLM_TIMING_BATCH` defaults to `decode`, which accepts only pure decode
scheduler iterations. Set it to `prefill` to measure only pure prefill
iterations. Mixed prefill/decode iterations are ignored in both cases.

### 3. Restart with the measured profile

Stop the first server, then run:

```bash
docker run --rm --gpus all --ipc=host -p 8000:8000 --entrypoint bash \
  -e FT_MAX_GPU_MEM_FRACTION=0.7 \
  -e FT_PROFILE_STORAGE_DIR=/profiles \
  -e FT_PROFILE_READ_ONLY=1 \
  -v "$PWD/.flextensor-profiles/qwen2.5-72b-h100-decode:/profiles" \
  -v "$PWD/examples/vllm:/workspace" \
  vllm/vllm-openai:v0.25.1 \
  -c '/workspace/install.sh && exec /workspace/serve.sh Qwen/Qwen2.5-72B-Instruct'
```

Confirm both messages appear:

```text
saved profile loaded path=/profiles/<topology>/<shard>/profile.json
saved profile statistics accepted; profile verdict=accepted path=/profiles/<topology>/<shard>/profile.json identity=...
```

The FlexTensor worker adopts compatible timing statistics from the saved offload profile,
but does not reuse its old strategy. It scans the current model and recomputes
the strategy from the current configuration, GPU budget, and transfer
benchmark. An active server does not replan or recapture CUDA graphs when the
profile is written; the restart is what applies the refreshed timings.

## Share weights across local data-parallel workers

The FlexTensor worker can bootstrap single-node local `mp` data-parallel workers from a
compatible profile through POSIX shared memory. One elected worker invokes
checkpoint loading. Followers build the same model topology on `meta`,
materialize their GPU-resident tensors, and attach to the restored FlexTensor
runtime and shared host backing. This does not share GPU memory between ranks.

Supported weight sharing requires the native `mp` or `uni` worker executor
(`--distributed-executor-backend`) and is limited to DP workers within one `vllm serve`
launch. All workers in that launch must use the same `FT_SHM_NAMESPACE`;
each independent server launch must use a fresh, distinct namespace, even when
using the same model and profile. Sharing a namespace across independent
servers is unsupported. Creator election is namespace-based and does not
enforce a server-launch boundary, so reusing a namespace can cause separate
launches to join the same shared session.

Workers must start with `spawn` so they share one Python resource tracker. Set
`VLLM_WORKER_MULTIPROC_METHOD=spawn` before launching the server. With `fork`, each worker can start its own tracker,
allowing an exiting worker to remove shared weights still used by peers.

Normal worker shutdown releases shared weights through FlexTensor's coordinated cleanup.
If vLLM forcibly stops workers, Python's shared resource tracker removes remaining tensor
and profile payloads after the server's process family exits, provided the tracker survives shutdown.
When `vllm serve` is the container's main process (PID 1), Python must wait for the tracker
before exiting. CPython 3.12 added this wait in
[3.12.10](https://docs.python.org/3.12/whatsnew/changelog.html#python-3-12-10-final).
With interpreters without that fix, such as Python 3.11 or Python 3.12.3, PID 1 can exit
before cleanup finishes. Linux then kills the tracker, so even `docker stop` can leave
payloads in the host's `/dev/shm`. Killing the process group or container with `SIGKILL`
can interrupt reclamation on any Python version.

Give each server its own `/dev/shm` so leftovers are freed with its container. The Docker
examples below use `--shm-size=32g` instead of `--ipc=host`. In Kubernetes, mount an
[`emptyDir` volume](https://kubernetes.io/docs/concepts/storage/volumes/#emptydir) with
`medium: Memory` at `/dev/shm`; its contents are removed with the pod, but survive container
restarts within that pod. Allow enough container memory for both the shared weights and
the rest of the server.

If you need `--ipc=host` or Kubernetes `hostIPC`, allow time for coordinated cleanup.
For example, with vLLM 0.25.1, set `--shutdown-timeout 33` and give the container a longer
grace period with `docker stop -t 45` or `terminationGracePeriodSeconds: 45`.
Adjust these timeouts to your workload; interrupted cleanup can still leave host SHM allocated.

For an embedded engine whose Python application stays alive, fallback cleanup can wait
until that application exits. The tracker preserves the coordinator, ownership journal,
and heartbeat metadata so interrupted reclamation remains recoverable. After stopping all
workers, use
`SharedOffloadSession.cleanup_namespace(namespace, manager_names=["default"])` to remove that
metadata and any remaining payloads, from the same IPC namespace and lock directory (`TMPDIR`).
The tracker does not clean up ordinary lock files or suppress its cleanup warnings.

After election, the creator reads the profile once and checks its parallel
metadata before model construction. Followers check the metadata in the published
state before they build their models. If the creator cannot read or accept the
profile, it publishes the startup failure to followers.

Create the profile with SHM disabled and writes enabled (`FT_SHM_ENABLED=0`,
`FT_PROFILE_READ_ONLY=0`; both are defaults). Keep the model, execution mode,
transfer mode, GPU budget, and block count the same; use a compatible parallel
configuration.

Without SHM, each DP worker keeps its own CPU weights. If those copies exceed
host RAM, profile a dense model at DP=1, then reuse that profile with
SHM at a higher DP count. Keep the other settings above unchanged. MoE profiles
require the same DP size, so this workaround does not apply to them.

SHM restores the saved allocation plan without refreshing profiles,
re-benchmarking H2D bandwidth, or replanning. Concurrent transfers can increase
waits and reduce throughput; synchronization preserves correctness. Profile at
the target DP count when RAM permits, but measure SHM serving performance on
the target hardware and workload either way. DP=1 timings do not capture replica
contention, and the DP=2 L1 test checks functionality only.

The example below uses DP=2 and eager execution for both runs. DP rank 0 saves
the profile:

```bash
PROFILE_DIR="$PWD/.flextensor-profiles/qwen2.5-7b-dp2-eager"
mkdir -p "$PROFILE_DIR"

docker run --rm --gpus all --shm-size=32g -p 8000:8000 --entrypoint bash \
  -e CUDA_VISIBLE_DEVICES=0,1 \
  -e FT_TRANSFER_MODE=allocation_block_transfer \
  -e FT_MAX_GPU_MEM_FRACTION=0.3 \
  -e FT_PROFILE_STORAGE_DIR=/profiles \
  -e FT_PROFILING_ITERS=1 \
  -e FT_VLLM_TIMING_BATCH=decode \
  -v "$PROFILE_DIR:/profiles" \
  -v "$PWD:/flextensor" \
  vllm/vllm-openai:v0.17.0 \
  -c 'pip install /flextensor && exec /flextensor/examples/vllm/serve.sh Qwen/Qwen2.5-7B-Instruct --enforce-eager --max-model-len 256 --max-num-seqs 1 --gpu-memory-utilization 0.9 --data-parallel-size 2 --data-parallel-backend mp'
```

Send requests with `client.sh` until DP rank 0 confirms saving the profile, then stop
the server:

```bash
bash examples/vllm/client.sh Qwen/Qwen2.5-7B-Instruct
```

```text
refreshed profile saved path=/profiles/<topology>/<shard>/profile.json samples=1
```

Then expose exactly two GPUs and start DP=2. Use a new
`FT_SHM_NAMESPACE` value for every server run:

```bash
SHM_NAMESPACE="qwen25-7b-dp2-$(date +%s)-$$"

docker run --rm --gpus all --shm-size=32g -p 8000:8000 --entrypoint bash \
  -e CUDA_VISIBLE_DEVICES=0,1 \
  -e FT_TRANSFER_MODE=allocation_block_transfer \
  -e FT_MAX_GPU_MEM_FRACTION=0.3 \
  -e FT_PROFILE_STORAGE_DIR=/profiles \
  -e FT_PROFILE_READ_ONLY=1 \
  -e FT_SHM_ENABLED=1 \
  -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
  -e FT_SHM_NAMESPACE="$SHM_NAMESPACE" \
  -e FT_SHM_WAIT_TIMEOUT=1800 \
  -v "$PROFILE_DIR:/profiles" \
  -v "$PWD:/flextensor" \
  vllm/vllm-openai:v0.17.0 \
  -c 'pip install /flextensor && exec /flextensor/examples/vllm/serve.sh Qwen/Qwen2.5-7B-Instruct --enforce-eager --max-model-len 256 --max-num-seqs 1 --gpu-memory-utilization 0.9 --data-parallel-size 2 --data-parallel-backend mp'
```

SHM startup fails if its profile is missing or incompatible. Ordinary read-only
startup falls back to conservative timings.

The container's `/dev/shm` must be large enough for the shared weights and other IPC
allocations. The examples set `--shm-size=32g`; increase it for larger models.

The SHM path does not restrict the model architecture. The current DP=2
acceptance test covers `Qwen2ForCausalLM`; other architectures are accepted but
have not been exercised by this test. Followers skip `load_weights()`, so a
model that depends on its non-tensor side effects may need architecture-specific
support.

This path requires vLLM 0.17.0 or later. The DP=2 acceptance test uses vLLM 0.17.0
and 0.25.1 with the following configuration:

- the FlexTensor worker with a native, unconverted, unquantized generation model and `load_format=auto`;
- `allocation_block_transfer` and an existing read-only topology-specific profile;
- one node with local `mp` data parallelism, `DP >= 2`, and TP, PP, PCP, and DCP all equal to 1;
- no external or hybrid DP load balancing, expert parallelism or EPLB, LoRA, or speculative decoding.

The L1 acceptance test targets DP=2 with `Qwen/Qwen2.5-7B-Instruct` and vLLM's
default compilation settings. Larger DP sizes are in the supported envelope
but have not yet been exercised by the L1 acceptance test.

## Choose vLLM compilation settings for the model

The single-worker profile-reuse tutorial uses vLLM's compiled path and CUDA
graphs. The SHM example above explicitly selects eager execution. Both paths
use the same compilation checks, and the FlexTensor worker derives the matching FlexTensor
configuration from the resolved vLLM configuration:

- `OffloadConfig.external_compile=True` only for `VLLM_COMPILE`; it is false for eager vLLM
  execution.
- `OffloadConfig.offload_timing="cuda_graph"` when CUDA graphs are requested at model load;
  otherwise it is `"eager"`.

The FlexTensor worker owns and overwrites those two settings. If you explicitly configure a
conflicting value, it logs a warning before overriding it. vLLM may resolve
attention-backend compatibility later and downgrade the requested CUDA-graph
mode. External timing events selected for a requested graph mode also support
eager execution, so each sampled `execute_model()` call uses actual replay
activity to choose CUDA-graph or eager finalization.

For `VLLM_COMPILE`, the default
`allocation_block_transfer` mode is supported. The resolved vLLM compilation
configuration must use attention-piecewise compilation, include every attention
operator in its splitting operators, and keep
`use_inductor_graph_partition=false`.

`CompilationMode.STOCK_TORCH_COMPILE` and whole-graph Inductor partitioning are
not supported. The FlexTensor worker also rejects elastic expert parallelism, u-batching,
and vLLM native weight transfer.

## Use speculative decoding

The FlexTensor worker accepts these `--speculative-config` methods:

- `mtp`, `eagle`, and `eagle3`, which run a draft model. vLLM maps per-model MTP
  names such as `qwen3_5_mtp` to `mtp`.
- `ngram`, `ngram_gpu`, `suffix`, and `custom_class`, which need no draft model.

Other methods, such as `draft_model` and `medusa`, stop the server before any
weights load with `does not support speculative decoding method=...`.

For example:

```bash
bash examples/vllm/serve.sh MODEL_NAME \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'
```

FlexTensor offloads only the target model's decoder layers. The draft model
stays on the GPU, together with every target-model tensor that it shares, such
as the embedding and LM head. In the [glossary](../../docs/glossary.md#root-model)'s terms, the
target model is the root model, the draft model is an external caller, and the
embedding and LM head are shared modules. When `FT_MAX_GPU_MEM_FRACTION` is set, the draft model's own bytes
count against that fraction, so FlexTensor leaves less room for target-model
weights. Look for this log line to see how much the draft model uses:

```text
external callers stay on GPU outside FlexTensor: ['speculative draft model'] gpu_bytes=...
```

If the draft model also shares a tensor that FlexTensor would otherwise
offload, such as a decoder-layer weight, that tensor stays on the GPU too, and
a warning names it:

```text
FlexTensor keeps N offload candidates on GPU because external callers ['speculative draft model'] share them: gpu_bytes=... tensors=[...]
```

With pipeline parallelism, vLLM runs the draft model on the last pipeline stage
only, so only that stage's worker keeps it on the GPU.

Speculative decoding verifies several tokens per request in each decode step,
so its decode timings differ from plain decoding. Saved profiles are kept apart
by method and token count: a profile directory gains a `spec=<method>-<k>`
part, such as `spec=mtp-3`. A run with a different `--speculative-config` does
not reuse the profile; collect a new one as in the tutorial above.

The shared-weights path for data-parallel workers does not support speculative
decoding yet.

## Use the helper with another model

```bash
bash examples/vllm/serve.sh MODEL_NAME [VLLM_ARGS...]
```

For example, eager mode is a caller choice, not a helper default:

```bash
bash examples/vllm/serve.sh MODEL_NAME --enforce-eager
```

The helper always enables FlexTensor and adds the stable worker class:

```text
flextensor.contrib.vllm.worker.FlexTensorOffloadWorker
```

## Scripts and configuration

- `install.sh` installs the versions in `requirements.txt`.
- `serve.sh` enables FlexTensor, adds the worker class, and forwards vLLM
  arguments.
- `client.sh` sends a chat completion request and lists available models. Its
  arguments are `MODEL_NAME [PORT]`, with port 8000 by default.

FlexTensor configuration uses `FT_*` environment variables. See the
[configuration reference](../../docs/explanation/configuration.md) and
[troubleshooting guide](../../docs/how-to/troubleshooting.md) for the complete
options and diagnostics.
