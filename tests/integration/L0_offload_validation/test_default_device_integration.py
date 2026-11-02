# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Offload under a user-set default CUDA device.

Users set ``torch.set_default_device("cuda")`` or run forwards inside ``with torch.device("cuda"):``. Every tensor
FlexTensor creates without an explicit ``device`` then lands on the GPU, so discovery, profiling and inference must
pass ``device`` wherever they allocate host memory.
"""

import contextlib
import uuid
from collections.abc import Generator

import pytest
import torch

from flextensor import get_offload_manager
from flextensor.offload_manager import OffloadPhase
from tests.integration._compile_helpers import (
    make_offload_config,
    make_simple_model,
    run_offload_lifecycle,
    tensor_checksum,
)

pytestmark = pytest.mark.gpu_vram_24g

DISCOVERY_ITERS = 1
PROFILING_ITERS = 3
FEEDBACK_ITERS = 2
MODULE_PATTERNS = ["input_projection", "layers.*", "output_projection"]
SEED = 42
DIM = 512


@contextlib.contextmanager
def _global_default_device() -> Generator[None]:
    previous = torch.get_default_device()
    torch.set_default_device("cuda")
    try:
        yield
    finally:
        torch.set_default_device(previous)


DEFAULT_DEVICE_SETUPS = {
    "set_default_device": _global_default_device,
    "device_context": lambda: torch.device("cuda"),
}


def _model(device: torch.device) -> torch.nn.Module:
    return make_simple_model(
        num_layers=4, dim=DIM, inter_dim=1024, num_experts=2, dtype=torch.bfloat16, device=device, seed=SEED
    )


@pytest.mark.parametrize("setup", DEFAULT_DEVICE_SETUPS)
def test_offload_under_default_cuda_device_matches_gpu_baseline(setup: str) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    x = torch.randn(1, 128, DIM, device="cuda", dtype=torch.bfloat16)
    model_gpu = _model(torch.device("cuda"))
    with torch.no_grad():
        baseline = x
        for _ in range(FEEDBACK_ITERS):
            baseline = model_gpu(baseline)
    del model_gpu

    om = get_offload_manager(f"test_default_device_{uuid.uuid4().hex[:8]}")
    config = make_offload_config(
        discovery_iters=DISCOVERY_ITERS,
        profiling_iters=PROFILING_ITERS,
        feedback_iters=FEEDBACK_ITERS,
        module_patterns=MODULE_PATTERNS,
    )
    try:
        with DEFAULT_DEVICE_SETUPS[setup]():
            proxy = om.offload(_model(torch.device("cpu")), config)
            *_, result = run_offload_lifecycle(
                proxy,
                x,
                discovery_iters=DISCOVERY_ITERS,
                profiling_iters=PROFILING_ITERS,
                feedback_iters=FEEDBACK_ITERS,
            )

        assert om._current_phase == OffloadPhase.INFERENCE
        assert om._tensor_manager.get_memory_transfer_stats(), "default strategy must benchmark transfers"
        assert tensor_checksum(result) == tensor_checksum(baseline)
    finally:
        om.release()
