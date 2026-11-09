# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Calibration leaves other threads' device-wide CUDA work, and its own result, intact."""

from __future__ import annotations

import json
import queue
import subprocess  # noqa: S404 - a failed CUDA graph capture can abort the whole process.
import sys
import threading
from pathlib import Path

import pytest
import torch

from flextensor.compression import runtime
from flextensor.compression.codec import Decoder
from tests.integration.L0_cpu_ans.test_lifecycle import _controller, _weights

pytestmark = pytest.mark.gpu_sm_min_80

REPOSITORY = Path(__file__).resolve().parents[3]
RESULT_PREFIX = "CALIBRATION_RESULT "


def calibrate_beside_device_synchronization(kind: str) -> None:
    """Child process: before each compressed retrieval, another thread synchronizes the whole device."""
    requests: queue.Queue[bool] = queue.Queue()
    answers: queue.Queue[str] = queue.Queue()

    def synchronize_device_on_request() -> None:
        while requests.get():
            try:
                torch.cuda.synchronize()
                answers.put("ok")
            except Exception as error:
                answers.put(f"{type(error).__name__}: {error}")

    retrieve = Decoder.enqueue
    other_thread: list[str] = []

    def retrieve_after_device_synchronization(decoder: Decoder, label: str) -> None:
        requests.put(True)
        other_thread.append(answers.get(timeout=60))
        retrieve(decoder, label)

    weights = _weights()
    expected = {tid: tensor.detach().clone() for tid, tensor in weights.items()}
    controller = _controller(kind, weights)
    worker = threading.Thread(target=synchronize_device_on_request, daemon=True)
    worker.start()
    try:
        ans = runtime.CpuAnsTransfer(controller, 2 << 20, None)
        controller.ans_transfer = ans
        stream = torch.cuda.Stream(device="cuda:0")
        with pytest.MonkeyPatch.context() as monkeypatch:
            # Real timing still runs; only its comparison is fixed, so the compressed result is checked too.
            monkeypatch.setattr(runtime, "is_winner", lambda *_args: True)
            monkeypatch.setattr(Decoder, "enqueue", retrieve_after_device_synchronization)
            ans.prepare(stream, slots_ready=True)
        controller.commit_construction()
        for label in ("ans", "raw"):
            with torch.cuda.stream(stream):
                controller.schedule_transfer(label)
            stream.synchronize()
            for tid in controller.label_to_cpu_tensor_id_map[label]:
                torch.testing.assert_close(controller.tensor_id_to_view_map[tid].cpu(), expected[tid], rtol=0, atol=0)
        print(RESULT_PREFIX + json.dumps({"compressed": sorted(ans.blocks), "other_thread": other_thread}), flush=True)
    finally:
        requests.put(False)
        worker.join(60)
        controller.shutdown()


@pytest.mark.parametrize("kind", ["allocation", "raw"])
def test_calibration_beside_device_synchronization(kind: str) -> None:
    code = (
        "from tests.integration.L0_cpu_ans.test_calibration_threads import calibrate_beside_device_synchronization\n"
        f"calibrate_beside_device_synchronization({kind!r})\n"
    )
    result = subprocess.run(  # noqa: S603 - fixed child program, no shell.
        [sys.executable, "-c", code],
        cwd=REPOSITORY,
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    outcomes = [
        line.removeprefix(RESULT_PREFIX) for line in result.stdout.splitlines() if line.startswith(RESULT_PREFIX)
    ]
    assert len(outcomes) == 1, result.stdout + result.stderr
    outcome = json.loads(outcomes[0])
    assert outcome["compressed"] == ["ans"]
    # Restoration and each of the seven timed samples ran beside a successful device synchronization.
    assert len(outcome["other_thread"]) >= 1 + 7
    assert set(outcome["other_thread"]) == {"ok"}
