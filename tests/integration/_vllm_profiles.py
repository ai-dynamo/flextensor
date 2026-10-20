# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Profile save/restart acceptance shared by L0 and L1 vLLM tests."""

import json
import os
from pathlib import Path

import pytest
import torch

from tests.integration._vllm_server import VllmCorrectnessCheck, VllmOffloadSmokeCase, run_vllm_server_test

QWEN_MODEL = "Qwen/Qwen2.5-7B-Instruct"
QWEN_CORRECTNESS = VllmCorrectnessCheck(expected_substrings=("Paris",))


def run_profile_roundtrip(test_output_dir: Path, tp_size: int, pp_size: int) -> None:
    worker_count = tp_size * pp_size
    if torch.cuda.device_count() < worker_count:
        reason = f"TP={tp_size} PP={pp_size} requires {worker_count} visible CUDA devices"
        if os.environ.get("FLEXTENSOR_REQUIRE_PARALLEL_PROFILE_TEST") == "1":
            pytest.fail(reason)
        pytest.skip(reason)
    profile_dir = test_output_dir / "profile"
    profile_dir.mkdir()
    base_case = (
        VllmOffloadSmokeCase(
            model_name=QWEN_MODEL,
            output_dir_name=f"qwen2_5_7b_v2_profile_refresh_tp{tp_size}_pp{pp_size}",
            cli_args=(
                "--max-model-len",
                "256",
                "--max-num-seqs",
                "1",
                "--tensor-parallel-size",
                str(tp_size),
                "--pipeline-parallel-size",
                str(pp_size),
                "--distributed-executor-backend",
                "mp",
                "--disable-custom-all-reduce",
                "--host",
                "0.0.0.0",  # noqa: S104 - workspace requires the externally reachable interface.
                "--port",
                "51159",
            ),
        )
        .with_flextensor_offload()
        .with_env_vars(
            ("FT_TRANSFER_MODE", "allocation_block_transfer"),
            ("FT_MIN_BLOCKS", "2"),
            ("FT_NUM_BLOCKS", "2"),
            ("FT_PROFILE_STORAGE_DIR", str(profile_dir)),
            ("FT_PROFILING_ITERS", "1"),
            ("FT_VLLM_TIMING_BATCH", "decode"),
            ("NCCL_P2P_DISABLE", "1"),
        )
    )

    _, _, refresh_logs = run_vllm_server_test(
        base_case,
        output_dir=test_output_dir / "refresh",
        correctness_check=QWEN_CORRECTNESS,
        server_ready_timeout=1800,
    )

    profile_files = sorted(profile_dir.rglob("profile.json"))
    assert len(profile_files) == worker_count
    assert (profile_dir / "profile.json").exists() is (worker_count == 1)
    ranks = set()
    for profile_file in profile_files:
        metadata = json.loads(profile_file.read_text())["profile_metadata"]["vllm_parallel"]
        topology = metadata["topology"]
        assert topology["tp_size"] == tp_size
        assert topology["pp_size"] == pp_size
        assert topology["dp_size"] == 1
        assert topology["pcp_size"] == topology["dcp_size"] == 1
        assert topology["enable_expert_parallel"] is False
        assert metadata["writer_dp_rank"] == 0
        ranks.add((metadata["ranks"]["tp_rank"], metadata["ranks"]["pp_rank"]))
        assert any(f"refreshed profile saved path={profile_file}" in line for line in refresh_logs)
    assert ranks == {(tp, pp) for tp in range(tp_size) for pp in range(pp_size)}
    saved_profiles = {path: path.read_bytes() for path in profile_files}

    _, _, restart_logs = run_vllm_server_test(
        base_case.with_env_vars(("FT_PROFILE_READ_ONLY", "1")),
        output_dir=test_output_dir / "restart",
        correctness_check=QWEN_CORRECTNESS,
        server_ready_timeout=1800,
    )

    for profile_file in profile_files:
        assert any(f"saved profile loaded path={profile_file}" in line for line in restart_logs)
        assert sum(f"profile verdict=accepted path={profile_file} " in line for line in restart_logs) == 1
    assert sum("profile verdict=accepted" in line for line in restart_logs) == worker_count
    assert not any("using conservative statistics" in line for line in restart_logs)
    assert not any("refreshed profile saved path=" in line for line in restart_logs)
    assert {path: path.read_bytes() for path in profile_dir.rglob("profile.json")} == saved_profiles
