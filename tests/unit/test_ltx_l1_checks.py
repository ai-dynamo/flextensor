# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prove that L1 gates fail on disabled sharing, corrupt outputs and memory regressions."""

import copy
import shutil

import numpy as np
import pytest
import torch

from tests.integration.L1_example_ltx_shared.checks import MEMORY_TOLERANCE, check_latents, check_reports


def reports():
    private = {
        "shared": False,
        "rank": 0,
        "gpu": "test",
        "torch": "test",
        "recovered_failure": True,
        "startup_peak_bytes": 4 * MEMORY_TOLERANCE,
        "runs": [
            {
                "seed": seed,
                "order": [1, 2],
                "layouts": {"1": [[100, 4096]], "2": [[200, 4096]]},
                "peak_bytes": 4 * MEMORY_TOLERANCE,
                "idle_bytes": MEMORY_TOLERANCE,
            }
            for seed in (123, 456, 123)
        ],
    }
    shared = copy.deepcopy(private)
    shared.update(shared=True, pool_bytes_after_close=0, layouts={"1": [[300, 4096]], "2": [[300, 4096]]})
    for run in shared["runs"]:
        run.update(layouts=copy.deepcopy(shared["layouts"]), pool_bytes=4096)
    return private, shared


def test_valid_shared_reports():
    check_reports(*reports())


@pytest.mark.parametrize("phase_peaks", [(300, 100, 200), (100, 300, 200), (100, 200, 300)])
def test_warmup_retains_construction_load_and_ready_peaks(tmp_path, monkeypatch, phase_peaks):
    from tests.integration.L1_example_ltx_shared.worker import warmup_memory_peaks

    requests = []
    synchronized = []
    current_peak = phase_peaks[0]

    def generate(payload):
        nonlocal current_peak
        requests.append(payload)
        current_peak = phase_peaks[len(requests)]

    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: current_peak)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: synchronized.append(current_peak))

    peaks = warmup_memory_peaks(generate, tmp_path, phase_peaks[0])

    assert requests == [
        {"output_path": str(tmp_path / "warmup-load.mp4"), "seed": 123},
        {"output_path": str(tmp_path / "warmup-ready.mp4"), "seed": 123},
    ]
    assert synchronized == list(phase_peaks[1:])
    assert peaks == dict(zip(("construction", "load", "ready"), phase_peaks, strict=True))
    assert max(peaks.values()) == 300


def test_input_video_without_system_ffmpeg(tmp_path, monkeypatch):
    pytest.importorskip("imageio_ffmpeg")
    av = pytest.importorskip("av")
    from tests.integration.L1_example_ltx_shared.test_shared_stages import make_input, read_frames

    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.delenv("IMAGEIO_FFMPEG_EXE", raising=False)
    assert shutil.which("ffmpeg") is None
    path = tmp_path / "input.mp4"
    make_input(path)

    frames = read_frames(path)
    assert frames.shape == (49, 256, 256, 3)
    assert not np.array_equal(frames[0], frames[-1])
    with av.open(str(path)) as container:
        assert container.streams.video[0].average_rate == 24
        stream = container.streams.audio[0]
        assert stream.sample_rate == 48000
        assert stream.codec_context.channels == 2
        audio = np.concatenate([frame.to_ndarray() for frame in container.decode(audio=0)], axis=1)
    assert audio.shape[0] == 2
    assert audio.shape[1] >= 48000 * 49 // 24
    assert np.isfinite(audio).all()
    assert np.abs(audio).max() > 0


@pytest.mark.parametrize(
    "regression",
    [
        "disabled",
        "no_stage2",
        "private_buffers",
        "no_savings",
        "startup",
        "peak",
        "growth",
        "leak",
        "no_recovery",
        "address_change",
        "missing_run",
        "seed",
    ],
)
def test_reports_reject_regressions(regression):  # noqa: C901 - explicit independent failure witnesses
    private, shared = reports()
    run = shared["runs"][-1]
    if regression == "disabled":
        shared["shared"] = False
    elif regression == "no_stage2":
        run["order"] = [1]
    elif regression == "private_buffers":
        run["layouts"]["2"][0][0] = 400
    elif regression == "no_savings":
        run["pool_bytes"] = 8192
        run["layouts"] = {"1": [[300, 8192]], "2": [[300, 8192]]}
    elif regression == "startup":
        shared["startup_peak_bytes"] += 2 * MEMORY_TOLERANCE
    elif regression == "peak":
        run["peak_bytes"] += 2 * MEMORY_TOLERANCE
    elif regression == "growth":
        run["idle_bytes"] += 2 * MEMORY_TOLERANCE
    elif regression == "leak":
        shared["pool_bytes_after_close"] = 4096
    elif regression == "no_recovery":
        shared["recovered_failure"] = False
    elif regression == "address_change":
        run["layouts"] = {"1": [[400, 4096]], "2": [[400, 4096]]}
    elif regression == "missing_run":
        shared["runs"].pop()
    else:
        run["seed"] = 0
    with pytest.raises(AssertionError):
        check_reports(private, shared)


@pytest.mark.parametrize("regression", [None, "changed", "nonfinite", "missing", "empty", "shape"])
def test_latent_gate(regression):
    expected = {name: torch.ones(2, 3) for name in ("1.video", "2.video", "1.audio", "2.audio")}
    actual = copy.deepcopy(expected)
    if regression == "changed":
        actual["2.video"] += 1
    elif regression == "nonfinite":
        actual["1.audio"][0, 0] = float("nan")
    elif regression == "missing":
        actual.pop("2.video")
    elif regression == "empty":
        expected["2.video"] = actual["2.video"] = torch.empty(0)
    elif regression == "shape":
        actual["2.audio"] = torch.ones(1, 3)
    if regression:
        with pytest.raises(AssertionError):
            check_latents(expected, actual)
    else:
        check_latents(expected, actual)
