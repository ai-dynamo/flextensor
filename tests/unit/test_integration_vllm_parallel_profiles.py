# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check that parallel profile acceptance cannot pass with missing worker evidence."""

import json

import pytest

from tests.integration import _vllm_profiles as integration


@pytest.mark.parametrize(("tp_size", "pp_size"), [(1, 1), (1, 2), (2, 2)])
@pytest.mark.parametrize("failure", [None, "missing-profile", "wrong-rank", "missing-acceptance", "readonly-write"])
def test_profile_roundtrip_requires_every_worker(monkeypatch, tmp_path, tp_size, pp_size, failure):
    monkeypatch.setattr(integration.torch.cuda, "device_count", lambda: tp_size * pp_size)

    def run(case, **kwargs):
        assert kwargs["correctness_check"] == integration.QWEN_CORRECTNESS
        env = dict(case.extra_env_vars)
        root = tmp_path / "profile"
        logs = []
        if env.get("FT_PROFILE_READ_ONLY") == "1":
            for profile in root.rglob("profile.json"):
                logs.append(f"saved profile loaded path={profile}")
                logs.append(f"saved profile statistics accepted; profile verdict=accepted path={profile} identity={{}}")
            if failure == "missing-acceptance":
                logs.pop()
            if failure == "readonly-write":
                next(root.rglob("profile.json")).write_text("changed")
        else:
            for tp in range(tp_size):
                for pp in range(pp_size):
                    if failure == "missing-profile" and tp == pp == 0:
                        continue
                    profile = (
                        root / "profile.json" if tp_size == pp_size == 1 else root / f"tp{tp}-pp{pp}" / "profile.json"
                    )
                    profile.parent.mkdir(exist_ok=True)
                    profile.write_text(
                        json.dumps({
                            "profile_metadata": {
                                "vllm_parallel": {
                                    "topology": {
                                        "tp_size": tp_size,
                                        "pp_size": pp_size,
                                        "dp_size": 1,
                                        "pcp_size": 1,
                                        "dcp_size": 1,
                                        "enable_expert_parallel": False,
                                    },
                                    "ranks": {"tp_rank": -1 if failure == "wrong-rank" else tp, "pp_rank": pp},
                                    "writer_dp_rank": 0,
                                }
                            }
                        })
                    )
                    logs.append(f"refreshed profile saved path={profile}")
        return None, {}, logs

    monkeypatch.setattr(integration, "run_vllm_server_test", run)
    test = integration.run_profile_roundtrip
    if failure:
        with pytest.raises(AssertionError):
            test(tmp_path, tp_size, pp_size)
    else:
        test(tmp_path, tp_size, pp_size)


def test_required_parallel_profile_run_fails_without_devices(monkeypatch, tmp_path):
    monkeypatch.setattr(integration.torch.cuda, "device_count", lambda: 0)
    monkeypatch.setenv("FLEXTENSOR_REQUIRE_PARALLEL_PROFILE_TEST", "1")
    with pytest.raises(pytest.fail.Exception, match="requires 4 visible CUDA devices"):
        integration.run_profile_roundtrip(tmp_path, 2, 2)
