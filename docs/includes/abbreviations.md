<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Auto-appended to every page by pymdownx.snippets for tooltip definitions. -->
<!-- Keep entries sorted alphabetically. See docs/glossary.md for full descriptions. -->

*[ANS]: Asymmetric Numeral Systems, the lossless compression codec used by the optional CPU-ANS path.
*[assignment strategy]: Algorithm that maps weights to memory blocks for pipelined transfer (e.g., StrictRoundRobinAssignment).
*[auto trap]: Synonym for forward patching — FlexTensor automatically wraps matched modules' forward methods.
*[CPU-ANS]: Compressed-only CPU backing retrieved by transferring compressed bytes to GPU and decoding the original block; not quantization or a separate planner.
*[direct mode]: Trap implementation that routes parameter access through materialized tensors instead of intercepting every PyTorch operation at dispatch time. Lower overhead than indirect mode.
*[discovery phase]: First active phase — discovers which parameters belong to which traps through module ownership, direct getter access, or PyTorch operation interception.
*[external caller]: Code outside the root model's forward pass that runs modules of the root model, such as a speculative-decoding draft model.
*[forward patching]: The mechanism where offload() replaces a module's forward method with a wrapper that manages weight transfers. Also called "auto trap."
*[gap trap]: A trap whose module contains no offloadable weights. Gap traps extend the transfer window for neighboring traps.
*[GPU-local NUMA node]: The host NUMA node nearest a GPU, as its PCI device reports it; never a NUMA node backed by GPU memory.
*[host block]: A pinned CPU memory region that packs offloaded weights for copying to a memory block.
*[huge-page probe]: A once-per-process check that uses huge pages only where host-to-device copies from them run faster.
*[in-place module extension]: Preparing caller modules without copying their structure; getter paths temporarily change their classes while preserving module identity.
*[include pattern]: A glob-style string in OffloadConfig.include_patterns that selects which modules or parameters to include for offloading.
*[indirect mode]: Trap implementation that intercepts PyTorch operations via __torch_function__ to replace CPU tensors with GPU copies on the fly. More flexible than direct mode but higher overhead.
*[inference phase]: Third active phase — applies the computed offloading strategy for production execution. No timing collection.
*[inner tensor field]: A tensor attached as an attribute to another tensor (e.g., weight.scale for FP8 dequantization). Must be discovered and offloaded together with its parent.
*[latency mode]: Strategy mode activated by max_gpu_mem_fraction=None — optimises for minimum offloading latency with no explicit memory cap.
*[manual trap]: An offload_block() context manager that the user places explicitly around model code, as opposed to auto trap / forward patching.
*[memory block]: A pre-allocated GPU memory region used by block-based transfer modes for pipelined CPU-to-GPU copies.
*[memory mode]: Strategy mode activated by setting max_gpu_mem_fraction to a float — keeps peak GPU usage within a budget.
*[module class restoration]: Removing a manager's generated getters and restoring module class behavior, separately from restoring tensor data.
*[module execution]: The forward pass of the nn.Module wrapped by a trap — excludes the weight loading and release managed by the trap itself.
*[offload profile]: Serialized result of discovery and profiling (parameter maps, timing, strategy) that can be saved and reloaded to skip those phases.
*[offloading strategy]: Algorithm that decides which weights to keep on GPU vs. move to CPU (e.g., KnapsackStrategy, GreedyStrategy, AdaptiveStrategy).
*[plain tensor attribute]: A tensor stored directly on a module without registration as a parameter or buffer, such as module.scale.
*[profiling phase]: Second active phase — measures per-trap execution timing using CUDA events across profiling_iters iterations. "Profiling" is the process; the offload profile is the artifact.
*[release strategy]: Algorithm that decides when to free GPU memory after a trap finishes executing its module.
*[remote host memory]: Pinned memory on a NUMA node other than the GPU-local NUMA node of the GPU that copies it; copies run slower.
*[root model]: The nn.Module that FlexTensor offloads; in vLLM speculative decoding, the target model.
*[shared module]: A root-model module that an external caller also runs, such as the target model's embedding and LM head in speculative decoding.
*[source weights]: Original weight values available for a one-shot strategy replan: retained CPU copies on the raw path, or reconstructible canonical backing on the CPU-ANS path.
*[strategy replan]: Rebuilding the offloading strategy after INFERENCE from timings measured under torch.compile or CUDA graphs, instead of the eager timings collected during profiling.
*[tensor]: In FlexTensor context, a PyTorch tensor (usually a model parameter or buffer) that can be offloaded between GPU and CPU memory.
*[tensor data restoration]: Restoring tensor values and bindings before releasing loader-owned storage; original storage identity and device placement are not guaranteed.
*[tensor getter]: A property that resolves the current parameter or buffer slot through the active loader when the tensor is traced.
*[transfer mode]: The mechanism for physically moving weights between CPU and GPU (strategy, allocation_block_transfer, or raw_block_transfer).
*[transfer window]: The time available to pre-fetch the next trap's weights while the current trap's module executes on GPU.
*[transfer_budget_scale]: Multiplier on the time budget available for weight transfers (< 1 adds safety margin, > 1 allows more). Directly controls the budget in latency mode; used as the initial scale in memory mode.
*[trap]: A context manager that wraps a module's forward pass to manage weight loading, timing, and release for that module.
*[view profiling]: Profiling with tensor views into a shared GPU prefix and a per-trap rotating region; teardown restores the model's bindings.
