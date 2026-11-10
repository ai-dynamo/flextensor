# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Setup timing stays eager, preserves samples and drains failed operations."""

from __future__ import annotations

import itertools
from contextlib import nullcontext
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest
import torch

from flextensor.compression import runtime
from flextensor.compression.binding import ByteRange
from flextensor.compression.codec import AnsMetadata, Decoder, EncodedBlock
from flextensor.compression.nvcomp_ans import AnsLibrary
from flextensor.host_pinning import HostPinner, HostPinRegistry

if TYPE_CHECKING:
    from collections.abc import Callable


@pytest.fixture
def timing_stream(monkeypatch: pytest.MonkeyPatch) -> tuple[Mock, list[int], list[int]]:
    stream = Mock(spec=torch.cuda.Stream)
    stream.device = torch.device("cuda:0")
    pending: list[int] = []
    completed: list[int] = []

    def synchronize() -> None:
        completed.extend(pending)
        pending.clear()

    stream.synchronize.side_effect = synchronize
    times = itertools.cycle([7.0, 1.0, 5.0, 2.0, 9.0, 3.0, 4.0])

    def elapsed(_end: object) -> float:
        assert not pending, "Read timing before the operation completed"
        return next(times)

    event = Mock(spec=torch.cuda.Event)
    event.elapsed_time.side_effect = elapsed
    monkeypatch.setattr(torch.cuda, "Event", Mock(return_value=event))
    monkeypatch.setattr(torch.cuda, "device", lambda *_: nullcontext())
    monkeypatch.setattr(torch.cuda, "stream", lambda *_: nullcontext())
    forbidden = Mock(side_effect=AssertionError("ANS setup must not create CUDA graphs"))
    monkeypatch.setattr(torch.cuda, "CUDAGraph", forbidden)
    monkeypatch.setattr(torch.cuda, "graph", forbidden)
    return stream, pending, completed


def test_measure_returns_median_of_completed_eager_samples(timing_stream: tuple[Mock, list[int], list[int]]) -> None:
    stream, pending, completed = timing_stream
    issued: list[int] = []

    def operation() -> None:
        issued.append(len(issued))
        pending.append(issued[-1])

    assert runtime.measure(operation, stream) == pytest.approx(4.0)
    assert issued == completed == list(range(10))  # Three warmups and seven samples, not graph replay.
    assert pending == []


@pytest.mark.parametrize("failure_at", [2, 5], ids=["warmup", "sample"])
def test_measure_failure_drains_pending_work_before_retry(
    timing_stream: tuple[Mock, list[int], list[int]], failure_at: int
) -> None:
    stream, pending, completed = timing_stream
    issued: list[int] = []

    def operation() -> None:
        issued.append(len(issued))
        pending.append(issued[-1])
        if len(issued) == failure_at:
            raise RuntimeError("injected timing operation failure")

    with pytest.raises(RuntimeError, match="injected timing operation failure"):
        runtime.measure(operation, stream)
    assert issued == completed == list(range(failure_at))
    assert pending == []
    assert runtime.measure(operation, stream) == pytest.approx(4.0)
    assert issued == completed == list(range(failure_at + 10))
    assert pending == []


@pytest.fixture
def candidate_transfer(monkeypatch: pytest.MonkeyPatch) -> tuple[runtime.CpuAnsTransfer, EncodedBlock, Mock]:
    raw = torch.zeros(32, dtype=torch.uint8)
    controller = SimpleNamespace(
        host_pinner=HostPinner(HostPinRegistry()),
        label_to_tensor_views_map={},
        block_map_cpu={"b": raw},
        gpu_block_view_map={"b": torch.empty_like(raw)},
        get_gpu_memory_bytes=lambda: 0,
    )
    transfer = runtime.CpuAnsTransfer(controller, 2 << 20, None)
    transfer.library = Mock(spec=AnsLibrary)
    transfer.stream = Mock(spec=torch.cuda.Stream)
    transfer.stream.device = torch.device("cuda:0")
    candidate = EncodedBlock(torch.zeros(17, dtype=torch.uint8), AnsMetadata(32, 17, (ByteRange(0, 17),), 1))
    decoder = Mock(spec=Decoder)
    decoder.restore.return_value = raw.clone()
    decoder.verify.return_value = True
    decoder.groups = {"b": [None]}
    decoder.enqueue.side_effect = lambda _: controller.gpu_block_view_map["b"].copy_(raw)
    monkeypatch.setattr(runtime, "encode_block", Mock(return_value=candidate))
    monkeypatch.setattr(runtime, "Decoder", Mock(return_value=decoder))
    return transfer, candidate, decoder


@pytest.mark.parametrize(
    "raw_ms,ans_ms,reason",
    [
        pytest.param(2.0, 1.0, None, id="winner"),
        pytest.param(2.0, 2.0, "not-faster", id="tie"),
        pytest.param(2.0, 3.0, "not-faster", id="slower"),
        pytest.param(0.0, 1.0, "invalid-timing", id="zero-raw"),
        pytest.param(-1.0, 1.0, "invalid-timing", id="negative-raw"),
        pytest.param(float("nan"), 1.0, "invalid-timing", id="nan-raw"),
        pytest.param(float("inf"), 1.0, "invalid-timing", id="infinite-raw"),
        pytest.param(float("-inf"), 1.0, "invalid-timing", id="negative-infinite-raw"),
        pytest.param(2.0, 0.0, "invalid-timing", id="zero-ans"),
        pytest.param(2.0, -1.0, "invalid-timing", id="negative-ans"),
        pytest.param(2.0, float("nan"), "invalid-timing", id="nan-ans"),
        pytest.param(2.0, float("inf"), "invalid-timing", id="infinite-ans"),
        pytest.param(2.0, float("-inf"), "invalid-timing", id="negative-infinite-ans"),
        pytest.param(-1.0, -2.0, "invalid-timing", id="both-negative"),
    ],
)
def test_candidate_uses_one_eager_comparison(
    candidate_transfer: tuple[runtime.CpuAnsTransfer, EncodedBlock, Mock],
    raw_ms: float,
    ans_ms: float,
    reason: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transfer, candidate, decoder = candidate_transfer
    times = iter([raw_ms, ans_ms])

    def measure(operation: Callable[[], None], _stream: torch.cuda.Stream) -> float:
        operation()
        return next(times)

    monkeypatch.setattr(runtime, "measure", measure)
    result = transfer._candidate("b")
    assert result is (candidate if reason is None else None)
    assert transfer._rejections == ({} if reason is None else {reason: 1})
    assert torch.equal(transfer.controller.gpu_block_view_map["b"], transfer._raw("b"))
    decoder.check.assert_called_once()
    decoder.close.assert_called_once()


def test_non_smaller_candidate_is_not_timed_or_decoded(
    candidate_transfer: tuple[runtime.CpuAnsTransfer, EncodedBlock, Mock], monkeypatch: pytest.MonkeyPatch
) -> None:
    transfer, _, decoder = candidate_transfer
    monkeypatch.setattr(runtime, "encode_block", Mock(return_value=None))
    monkeypatch.setattr(runtime, "measure", Mock(side_effect=AssertionError("Non-smaller block was timed")))
    assert transfer._candidate("b") is None
    assert transfer._rejections == {"not-smaller": 1}
    assert torch.equal(transfer._raw("b"), torch.zeros(32, dtype=torch.uint8))
    assert not transfer.blocks and not transfer._private_payloads
    assert decoder.mock_calls == []


@pytest.mark.parametrize("failure", ["bytes", "status", "timing"])
def test_candidate_checks_and_timing_failures_still_close_trial(
    candidate_transfer: tuple[runtime.CpuAnsTransfer, EncodedBlock, Mock],
    failure: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transfer, _, decoder = candidate_transfer
    timing = Mock(return_value=1.0)
    if failure == "bytes":
        decoder.verify.return_value = False
    elif failure == "status":
        decoder.check.side_effect = RuntimeError("injected status failure")
    else:
        timing.side_effect = RuntimeError("injected timing failure")
    monkeypatch.setattr(runtime, "measure", timing)
    with pytest.raises(RuntimeError, match=r"byte-exact|injected"):
        transfer._candidate("b")
    assert not transfer._rejections
    assert torch.equal(transfer._raw("b"), torch.zeros(32, dtype=torch.uint8))
    decoder.close.assert_called_once()
