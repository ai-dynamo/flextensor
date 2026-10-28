<!--
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
-->
# Integration Tests

Structure: `L{0,1,2}_<name>/` — each directory contains `.dockerimages`, `requirements.txt`, `test.sh`.

**GPU runner markers**: use `gpu_vram_*` / `gpu_vram_min_*` for memory, `gpu_sm_*` / `gpu_sm_min_*` for architecture, and `gpu_count_*` / `gpu_count_min_*` for device count. Combine count with memory or architecture requirements; CI maps them to available runners.

**requirements.txt**: comment non-obvious version floors with a public reference that justifies the pin, such as an
upstream issue, release note, or model card.

## test.sh Pattern

Leave `CUDA_VISIBLE_DEVICES` unchanged, including when it is unset; the runner/CI or local caller selects GPUs.

GPU checks and diagnostics run once in `tests/integration/conftest.py`.
Do not duplicate them in shell wrappers.

Copy `L0_cuda_graphs/test.sh`. For a test that needs vLLM, copy `L0_contrib_vllm/test.sh`: it installs requirements
through `../_install_requirements.sh`, which fails if pip would replace the installed vLLM.
