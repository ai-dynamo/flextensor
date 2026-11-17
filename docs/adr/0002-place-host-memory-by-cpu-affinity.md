<!--
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
-->
# Place host memory on the GPU-local NUMA node by CPU affinity

Copies from remote host memory run about 40% slower than from the GPU-local NUMA node (on GB200, and so does decode
end to end), and `cudaHostAlloc`, `torch.Tensor.pin_memory()` and `cudaHostRegister` all place pages where they are
first touched, while neither vLLM nor FlexTensor binds by default. FlexTensor therefore narrows the calling thread's
CPU mask to the GPU-local NUMA node's CPUs while it first touches the host memory it allocates and pins, so the
kernel's default local policy places the pages there; explicit user binding wins, because FlexTensor only narrows the
mask within what the thread already allows and never changes a memory policy.

## Considered Options

- Memory-policy syscalls (`set_mempolicy(MPOL_PREFERRED)` around allocation, or `mbind` on a block's range): precise
  and without CPU migration, but the default Docker and containerd seccomp profiles allow `mbind`, `set_mempolicy` and
  `get_mempolicy` only with `CAP_SYS_NICE`, so default containers would get no placement. They also need per-arch
  syscall numbers or libnuma, and would replace a user's policy unless they read it first, which needs the same
  capability.
- Policy syscalls with a CPU-affinity fallback on `EPERM`: the most coverage, but two mechanisms to maintain and test
  for the same result.
- Migrating pages that are already resident (`move_pages`): seccomp blocks it in default containers, and it copies
  every byte again at startup.
- Forcing the GPU-local NUMA node over explicit binding: overrides deliberate choices such as `numactl --interleave`.

## Consequences

- Only pages the calling thread touches first inside the scope are placed. Pages first touched by other threads, such
  as PyTorch's intra-op workers in a large `copy_()`, escape it, so allocation paths leave first touch to the calling
  thread: `cudaHostRegister`, a pinned allocation, or `MADV_POPULATE_WRITE` before a parallel copy.
- Pages already resident stay where they are: tensors the caller loaded and FlexTensor pins in place, and, in torch
  mode on a host without a usable `cudart`, blocks that PyTorch's pinned host cache reuses.
- A full GPU-local NUMA node falls back to other nodes instead of failing allocation.
- Nothing is placed when the thread's allowed CPUs exclude the GPU-local NUMA node or a memory policy binds elsewhere.
- A shared SHM segment is one copy, on its creator's GPU-local NUMA node; workers whose GPUs sit on another node read
  remote host memory.
- Every case above degrades silently, so a placement log read from `/proc/self/numa_maps` reports remote host memory
  and warns when it is more than 1% of the pinned bytes.
- The calling thread briefly runs only on the GPU-local NUMA node's CPUs while it allocates. Threads created in that
  window inherit the narrowed mask, so the window holds allocations only and no parallel work that could start
  PyTorch's intra-op pool. The CUDA driver's threads start there when the first registration creates the context,
  which keeps them near the GPU.
- Each host block gets its own mapping, and its bytes are advised `MADV_DONTDUMP` so that they never share a kernel
  mapping with alignment padding or neighbouring memory and `numa_maps` counts them exactly; host blocks are therefore
  left out of core dumps.
