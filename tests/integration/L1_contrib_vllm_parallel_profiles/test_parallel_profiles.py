# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Four-GPU profile acceptance for combined tensor/pipeline parallelism."""

import shutil
from pathlib import Path

import pytest

from tests.integration._vllm_profiles import run_profile_roundtrip

pytestmark = [pytest.mark.gpu_vram_min_96g, pytest.mark.gpu_count_min_4]


def test_tp2_pp2_profile_reuse() -> None:
    output_dir = Path(__file__).parent / "test_results" / "tp2_pp2_profile_reuse"
    shutil.rmtree(output_dir, ignore_errors=True)
    output_dir.mkdir(parents=True)
    run_profile_roundtrip(output_dir, tp_size=2, pp_size=2)
