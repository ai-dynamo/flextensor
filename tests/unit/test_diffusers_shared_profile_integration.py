# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import json
from pathlib import Path

import pytest
import torch


def _load_integration_test():
    path = Path(__file__).resolve().parents[2] / "tests/integration/L1_example_diffusers/test.py"
    spec = importlib.util.spec_from_file_location("diffusers_l1", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("failure", [None, "latents", "storage", "switching"])
def test_shared_profile_validation(tmp_path, failure):
    module = _load_integration_test()
    baseline = tmp_path / "baseline.pt"
    shared = tmp_path / "shared.pt"
    report_path = tmp_path / "report.json"
    torch.save([torch.ones(2, 3)], baseline)
    torch.save([torch.ones(2, 3), torch.full((2, 3), 2.0 if failure == "latents" else 1.0)], shared)
    report = {
        "shared_storage_bytes": 1024,
        "shared_storage_pointer": 100,
        "model_storage_pointers": {"transformer": [100], "transformer2": [200 if failure == "storage" else 100]},
        "runs": [
            {"forward_calls": {"transformer": 4, "transformer2": 12}, "owner_sequence": ["transformer", "transformer2"]}
            for _ in range(2)
        ],
    }
    if failure == "switching":
        report["runs"][1]["owner_sequence"] = ["transformer2"]
    report_path.write_text(json.dumps(report))
    if failure:
        with pytest.raises(AssertionError):
            module._assert_shared_parity(baseline, shared, report_path)
    else:
        module._assert_shared_parity(baseline, shared, report_path)


def test_profile_reuse_requires_new_baseline_latents(tmp_path, monkeypatch):
    module = _load_integration_test()
    cwd = tmp_path / "profile-reuse"
    cwd.mkdir()
    baseline = cwd / "private-latents.pt"
    torch.save([torch.ones(2, 3)], baseline)

    def run_command(label, command, cwd, timeout_s):
        if label == "profile":
            return "Profiles saved to wan_profile"
        if label == "infer":
            assert not baseline.exists(), "Previous-run latents must be removed before inference"
            (cwd / "infer.mp4").write_bytes(b"video")
            return "Video saved to infer.mp4"
        pytest.fail("Missing baseline must fail before shared inference")

    monkeypatch.setattr(module, "_run_example_command", run_command)
    with pytest.raises(AssertionError, match=r"Expected output file was not created: .*private-latents\.pt"):
        module.test_profile_and_infer_commands(tmp_path, timeout_s=1.0)
