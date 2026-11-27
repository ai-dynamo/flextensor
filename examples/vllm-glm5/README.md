<!--
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
-->
# Serve GLM-5.2 on four PCIe GPUs with compressed offloading

This example serves [`zai-org/GLM-5.2-FP8`](https://huggingface.co/zai-org/GLM-5.2-FP8) with vLLM on four RTX PRO
6000 Server GPUs (96 GB, PCIe, no NVLink). The weights do not fit, so most of them are offloaded to host memory and
copied to the GPU for every forward pass. We compare vLLM's native offloader with FlexTensor using
[lossless CPU-ANS compression](../../docs/how-to/lossless-compression.md), on prefill-heavy traffic.

## Offloading is a must

GLM-5.2-FP8 is a 704 GiB checkpoint with 78 decoder layers. Split over four GPUs (TP4), each GPU needs 177 GiB:

![One RTX PRO 6000 holds 95.1 GiB; the TP4 share of the model is 177.2 GiB](assets/gpu-vs-model.svg)

You could serve the model with TP8 on all eight GPUs, but on this server they sit under two CPU sockets, so every
all-reduce would cross the link between them. This example uses the four GPUs of one socket.

## Fight for KV cache

The model is not the only thing that has to fit on the GPU: the KV cache needs room too. If you need a given KV cache
size, FlexTensor lets you cap the share of GPU memory that holds weights with `FT_MAX_GPU_MEM_FRACTION` (0.3 below).
Everything beyond the cap is offloaded to host memory:

![The same GPU and TP4 share: resident weights and transfer slots within FT_MAX_GPU_MEM_FRACTION, the KV cache, and the offloaded weights in host memory](assets/memory-layout.svg)

vLLM's native offloader sets the offloaded share from the perspective of the model, i.e. of every `g` layers
(`--offload-group-size`), it offloads `n` (`--offload-num-in-group`) and copies them in through `s` slots
(`--offload-prefetch-step`, e.g. 2, so that the slots alternate).

## Typical offloading scenarios

A copy is free while it hides under the previous layer's compute:

![Timeline: each weight copy is shorter than the compute of the previous layer](assets/copy-hidden.svg)

Here about 87% of the weights are offloaded, so the copies take longer than the compute and the GPU waits:

![Timeline: copies run back to back and the compute waits for each of them](assets/copy-too-long.svg)

## Our offloading scenario

With tensor parallelism, each layer also ends in an all-reduce. With no NVLink, the all-reduce uses the same PCIe
links as the copies. When a copy overlaps the all-reduce, the two slow each other down, as shown below:

![Timeline of two TP4 layers: the weight copy runs during the long all-reduce after MoE](assets/tp4-allreduce.svg)

## Compression

CPU-ANS keeps the offloaded weights compressed in host memory, copies the compressed bytes, and decodes them on the
GPU. The decoded weights are byte-identical to the originals. On GLM-5.2-FP8, the compressed blocks are 17%
smaller, so each pass moves about 26 GiB less per GPU over PCIe. The shorter copies also hold up the all-reduce for
less time:

![Timeline of the same two layers with CPU-ANS: compressed copies and a shorter all-reduce](assets/tp4-cpu-ans.svg)

A nice bonus: the pinned host memory of the four GPUs drops from about 610 to 510 GiB.

CPU-ANS is experimental: tensor parallelism under full vLLM serving, as used here, is not yet covered by its
[validation limits](../../docs/how-to/lossless-compression.md#validation-limits).

## Results

One node with eight RTX PRO 6000 Server GPUs, TP4 on the four GPUs of one CPU socket, vLLM 0.31.0, FlexTensor
`73be639` (nvCOMP 6.0.0.12).

### 16 requests in flight

The table uses two loads, each with one output token per request:

- **cold prefill**: distinct 8,192-token prompts, so every prompt token is computed;
- **80K shared prefix**: 81,920-token prompts that share a 73,728-token prefix, as in coding-agent traffic. The
  prefix cache serves the shared part, but the throughput still counts it.

Each row pairs a FlexTensor fraction with a native setting of similar KV capacity.

<table>
<tr>
  <th colspan="2">settings</th>
  <th colspan="3">KV tokens</th>
  <th colspan="3">tok/s (cold)</th>
  <th colspan="3">tok/s (prefix)</th>
</tr>
<tr>
  <th>FlexTensor<br>fraction</th><th>vLLM<br>params</th>
  <th>FlexTensor</th><th>native</th><th>gain</th>
  <th>FlexTensor</th><th>native</th><th>gain</th>
  <th>FlexTensor</th><th>native</th><th>gain</th>
</tr>
<tr>
  <th>0.1</th><th>g27n26s2</th>
  <td>1,301K</td><td>1,257K</td><td><b>+3.4%</b></td>
  <td>1,475</td><td>1,398</td><td><b>+5.5%</b></td>
  <td>14,489</td><td>13,752</td><td><b>+5.4%</b></td>
</tr>
<tr>
  <th>0.2</th><th>g13n12s2</th>
  <td>1,134K</td><td>1,117K</td><td><b>+1.5%</b></td>
  <td>1,479</td><td>1,412</td><td><b>+4.7%</b></td>
  <td>14,549</td><td>13,908</td><td><b>+4.6%</b></td>
</tr>
<tr>
  <th>0.3</th><th>g13n11s2</th>
  <td>913K</td><td>884K</td><td><b>+3.3%</b></td>
  <td>1,494</td><td>1,430</td><td><b>+4.5%</b></td>
  <td>14,579</td><td>14,062</td><td><b>+3.7%</b></td>
</tr>
<tr>
  <th>0.4</th><th>g10n8s2</th>
  <td>717K</td><td>698K</td><td><b>+2.7%</b></td>
  <td>1,513</td><td>1,444</td><td><b>+4.8%</b></td>
  <td>14,791</td><td>14,215</td><td><b>+4.1%</b></td>
</tr>
<tr>
  <th>0.5</th><th>g8n6s2</th>
  <td>547K</td><td>514K</td><td><b>+6.4%</b></td>
  <td>1,500</td><td>1,469</td><td><b>+2.1%</b></td>
  <td>14,742</td><td>14,363</td><td><b>+2.6%</b></td>
</tr>
</table>

`gGnNsS` stands for `--offload-group-size G --offload-num-in-group N --offload-prefetch-step S`. FlexTensor runs
with CPU-ANS.

![KV tokens against input tok/s for the five FlexTensor fractions and the five native settings, cold and with the 80K shared prefix, with the 0.1 and 0.3 pairs circled in the shared-prefix panel](assets/kv-vs-throughput.svg)

### Fewer requests in flight

A node that serves 16 requests at a time is just one case. In other cases, with fewer requests in flight, each pass
computes fewer tokens, so less of the copy time hides under compute and CPU-ANS's shorter copies count for more.
The 0.1 and 0.3 pairs on the 80K shared prefix:

<table>
<tr>
  <th colspan="3">settings</th>
  <th colspan="3">tok/s (prefix)</th>
</tr>
<tr>
  <th>FlexTensor<br>fraction</th><th>vLLM<br>params</th><th>requests<br>in flight</th>
  <th>FlexTensor</th><th>native</th><th>gain</th>
</tr>
<tr>
  <th rowspan="3">0.1</th><th rowspan="3">g27n26s2</th><th>1</th>
  <td>10,394</td><td>9,017</td><td><b>+15%</b></td>
</tr>
<tr>
  <th>4</th>
  <td>13,072</td><td>12,174</td><td><b>+7.4%</b></td>
</tr>
<tr>
  <th>16</th>
  <td>14,489</td><td>13,752</td><td><b>+5.4%</b></td>
</tr>
<tr>
  <th rowspan="3">0.3</th><th rowspan="3">g13n11s2</th><th>1</th>
  <td>10,633</td><td>9,613</td><td><b>+11%</b></td>
</tr>
<tr>
  <th>4</th>
  <td>13,237</td><td>12,582</td><td><b>+5.2%</b></td>
</tr>
<tr>
  <th>16</th>
  <td>14,579</td><td>14,062</td><td><b>+3.7%</b></td>
</tr>
</table>

![FlexTensor's input tok/s gain over native on the 80K shared prefix at one, four and 16 requests in flight: 0.1 over g27n26s2 +15%, +7.4% and +5.4%, 0.3 over g13n11s2 +11%, +5.2% and +3.7%, both pairs at 16 circled in the chart above](assets/low-concurrency.svg)

Up to 15% more throughput is not all: as the first table shows, these FlexTensor settings also hold over 3% more KV
tokens than their native pairs.

## Reproduce

You need four GPUs with 96 GB each under one CPU socket (check with `nvidia-smi topo -m`), at least 1 TiB of host
RAM, and 704 GiB of disk for the checkpoint. We used GPUs 4-7; any four under one socket (e.g. 0-3) should work if
each gets the same bandwidth to the host. Run the commands from the FlexTensor repository root.

```bash
export MODEL=$PWD/glm-5.2-fp8
hf download zai-org/GLM-5.2-FP8 --revision f33c6dc501ee5a2c7e35155653b1b1abbc320951 --local-dir "$MODEL"

SERVE_ARGS="--served-model-name zai-org/GLM-5.2-FP8 --tensor-parallel-size 4 --max-model-len 164096 \
  --max-num-batched-tokens 32768 --kv-cache-dtype fp8 --enable-prefix-caching --no-async-scheduling --seed 0"
DOCKER=(docker run --rm --gpus '"device=4,5,6,7"' --ipc=host -p 8000:8000 --entrypoint bash
  -e VLLM_USE_V2_MODEL_RUNNER=1 -e VLLM_USE_BREAKABLE_CUDAGRAPH=0 -e VLLM_SERVER_DEV_MODE=1
  -e VLLM_ENGINE_READY_TIMEOUT_S=3600 -v "$MODEL:/model" -v "$PWD:/flextensor")
```

Breakable CUDA graphs are off for both offloaders, because vLLM's native offloader fails to capture them on this
model. Dev mode enables the prefix-cache reset used in the benchmark step below.

**Native vLLM**, here at g13n11s2:

```bash
"${DOCKER[@]}" vllm/vllm-openai:v0.31.0 -c "exec vllm serve /model $SERVE_ARGS \
  --offload-backend prefetch --offload-group-size 13 --offload-num-in-group 11 --offload-prefetch-step 2"
```

**FlexTensor**, here at fraction 0.3. First record a timing profile. Start the server with an empty profile
directory:

```bash
mkdir -p profiles/m0.3
FT=(-e FT_MAX_GPU_MEM_FRACTION=0.3 -e FT_NUM_BLOCKS=8 -e FT_PROFILE_STORAGE_DIR=/profiles
  -v "$PWD/profiles/m0.3:/profiles")
"${DOCKER[@]}" "${FT[@]}" vllm/vllm-openai:v0.31.0 \
  -c "pip install '/flextensor[compression]' && exec /flextensor/examples/vllm/serve.sh /model $SERVE_ARGS"
```

Then send three short requests and wait for `refreshed profile saved ... samples=10` in the server log:

```bash
for _ in 1 2 3; do bash examples/vllm/client.sh zai-org/GLM-5.2-FP8; done
```

Stop the server and serve from the profile, with CPU-ANS:

```bash
"${DOCKER[@]}" "${FT[@]}" -e FT_PROFILE_READ_ONLY=1 -e FT_CPU_ANS_ENABLED=1 vllm/vllm-openai:v0.31.0 \
  -c "pip install '/flextensor[compression]' && exec /flextensor/examples/vllm/serve.sh /model $SERVE_ARGS"
```

The server log reports the KV capacity as `GPU KV cache size: N tokens`. With CPU-ANS on, it reports the
compressed sizes as `CPU-ANS ready ... raw_bytes=... compressed_bytes=...`.

**Benchmark** with [AIPerf](https://github.com/ai-dynamo/aiperf) 0.13.0. Reset the prefix cache before each load:

```bash
pip install aiperf==0.13.0
AIPERF=(aiperf profile --model zai-org/GLM-5.2-FP8 --tokenizer "$MODEL" --url http://localhost:8000
  --endpoint-type chat --streaming --use-server-token-count --random-seed 0
  --isl 8192 --isl-stddev 0 --osl 1 --osl-stddev 0 --extra-inputs ignore_eos:true)
SHARED=(--prefix-prompt-length 73728 --prefix-prompt-pool-size 1)

curl -X POST http://localhost:8000/reset_prefix_cache
"${AIPERF[@]}" --concurrency 16 --warmup-request-count 16 --request-count 64                # cold prefill

curl -X POST http://localhost:8000/reset_prefix_cache
"${AIPERF[@]}" "${SHARED[@]}" --concurrency 16 --warmup-request-count 16 --request-count 32 # 80K shared prefix

curl -X POST http://localhost:8000/reset_prefix_cache
"${AIPERF[@]}" "${SHARED[@]}" --concurrency 1 --warmup-request-count 2 --request-count 8    # 1 in flight

curl -X POST http://localhost:8000/reset_prefix_cache
"${AIPERF[@]}" "${SHARED[@]}" --concurrency 4 --warmup-request-count 4 --request-count 16   # 4 in flight
```

The tables report AIPerf's input token throughput.

## Need more?

As shown in [Our offloading scenario](#our-offloading-scenario), the weight copy slows down the all-reduce. In the
next example, we will show how FlexTensor schedules the copies around the collectives, raising both KV cache and
throughput by over 30%. Stay tuned.
