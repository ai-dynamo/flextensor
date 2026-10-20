# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep SHM preparation tied to the topology used by its consumers."""

import json

import pytest

from tests.integration._vllm_shm import find_qwen_shm_profile


def test_find_shm_profile_uses_dense_execution_topology_and_ignores_legacy(tmp_path):
    (tmp_path / "profile.json").write_text("{}")
    for dp_size in (1, 2):
        path = tmp_path / f"dp{dp_size}" / "profile.json"
        path.parent.mkdir()
        path.write_text(
            json.dumps({
                "profile_metadata": {
                    "vllm_parallel": {
                        "topology": {"dp_size": dp_size},
                        "ranks": {"dp_rank": 0},
                        "writer_dp_rank": 0,
                    },
                },
            })
        )
    assert find_qwen_shm_profile(tmp_path) == tmp_path / "dp1" / "profile.json"


@pytest.mark.parametrize("match_count", [0, 2])
def test_find_shm_profile_requires_exactly_one_match(tmp_path, match_count):
    for index in range(match_count):
        path = tmp_path / str(index) / "profile.json"
        path.parent.mkdir()
        path.write_text(json.dumps({"profile_metadata": {"vllm_parallel": {"topology": {"dp_size": 1}}}}))
    with pytest.raises(AssertionError, match="one"):
        find_qwen_shm_profile(tmp_path)


@pytest.mark.parametrize("dp_size", [1, 2])
def test_shm_preparation_runs_target_dp_and_waits_for_its_profile(monkeypatch, tmp_path, dp_size):
    from types import SimpleNamespace

    from tests.integration import _vllm_shm

    monkeypatch.setattr(
        _vllm_shm.torch.cuda, "get_device_properties", lambda _index: SimpleNamespace(total_memory=80 * 1024**3)
    )

    def run(case, **kwargs):
        index = case.cli_args.index("--data-parallel-size")
        assert case.cli_args[index + 1] == str(dp_size)
        assert kwargs["correctness_check"].request_count == dp_size
        root = tmp_path / f"profile_dp{dp_size}"
        profile = root / "topology" / "shard" / "profile.json"
        profile.parent.mkdir(parents=True)
        profile.write_text(json.dumps({"profile_metadata": {"vllm_parallel": {"topology": {"dp_size": 1}}}}))
        return None, {}, [f"refreshed profile saved path={profile}"]

    monkeypatch.setattr(_vllm_shm, "run_vllm_server_test", run)
    assert _vllm_shm.create_qwen_shm_profile(tmp_path, tmp_path / "cache", dp_size=dp_size) == (
        tmp_path / f"profile_dp{dp_size}"
    )
