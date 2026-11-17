# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Numerical and memory gates shared by L1 and lightweight checker regressions."""

from __future__ import annotations

from typing import Any

import torch

MIB = 1024**2
MEMORY_TOLERANCE = 64 * MIB


def check_reports(private: dict[str, Any], shared: dict[str, Any]) -> None:
    assert not private["shared"] and shared["shared"]
    assert private["rank"] == shared["rank"]
    assert private["gpu"] == shared["gpu"] and private["torch"] == shared["torch"]
    assert shared["startup_peak_bytes"] <= private["startup_peak_bytes"] + MEMORY_TOLERANCE, "startup memory regressed"
    assert shared["pool_bytes_after_close"] == 0, "shared pool leaked after close"
    assert private["recovered_failure"] and shared["recovered_failure"]
    assert len(private["runs"]) == len(shared["runs"]) == 3
    for index, seed in enumerate((123, 456, 123)):
        baseline, candidate = private["runs"][index], shared["runs"][index]
        assert baseline["seed"] == candidate["seed"] == seed
        assert baseline["order"] == candidate["order"] == [1, 2], "both diffusion stages must execute"
        first, second = candidate["layouts"]["1"], candidate["layouts"]["2"]
        assert len(first) == len(second) == 1 and first == second, "stages must alias one GPU allocation"
        assert first[0][1] == candidate["pool_bytes"] > 0
        old_layouts = baseline["layouts"]
        first_addresses = {address for address, _ in old_layouts["1"]}
        second_addresses = {address for address, _ in old_layouts["2"]}
        assert first_addresses and second_addresses and first_addresses.isdisjoint(second_addresses)
        private_bytes = sum(size for layout in old_layouts.values() for _, size in layout)
        assert candidate["pool_bytes"] < private_bytes, "sharing must reduce managed GPU storage"
        assert candidate["peak_bytes"] <= baseline["peak_bytes"] + MEMORY_TOLERANCE, "peak GPU memory regressed"
        assert candidate["layouts"] == shared["layouts"], "pool addresses changed between requests"
    idle = [run["idle_bytes"] for run in shared["runs"]]
    assert max(idle) - min(idle) <= MEMORY_TOLERANCE, "GPU memory grew across requests/recovery"


def check_latents(reference: dict[str, torch.Tensor], candidate: dict[str, torch.Tensor]) -> None:
    assert reference.keys() == candidate.keys()
    assert {"1.video", "2.video"} <= reference.keys(), "missing stage latents"
    for name, expected in reference.items():
        actual = candidate[name]
        assert expected.numel() > 0 and torch.isfinite(expected).all() and torch.isfinite(actual).all()
        torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3, msg=f"Latent mismatch: {name}")
