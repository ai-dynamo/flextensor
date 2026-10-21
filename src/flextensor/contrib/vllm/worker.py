# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Preserve the public class path for the FlexTensor vLLM worker."""

from flextensor.contrib.vllm.v2.worker import FlexTensorOffloadWorker

__all__ = ["FlexTensorOffloadWorker"]
