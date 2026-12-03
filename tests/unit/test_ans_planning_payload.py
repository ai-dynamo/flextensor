# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Planning measures raw-policy payloads and releases only its own registrations."""

from __future__ import annotations

import gc
import mmap
from contextlib import nullcontext
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest
import torch
from torch.multiprocessing.reductions import StorageWeakRef

from flextensor.compression import planning
from flextensor.compression.binding import ByteRange
from flextensor.compression.codec import AnsMetadata, EncodedBlock
from flextensor.compression.cost_model import DecodeModel
from flextensor.compression.nvcomp_ans import AnsLibrary
from flextensor.compression.payload import host_allocation_bytes
from flextensor.compression.ratio_estimator import RatioEstimate
from flextensor.compression.runtime import AnsMemoryError
from flextensor.core.transfer import TransferStreamSynchronizationError
from flextensor.host_pinning import HostPinner, HostPinRegistry
from flextensor.memory_transfer_interpolator import MemoryTransferInterpolator

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


@pytest.fixture
def calibration(  # noqa: C901 - injected failures cover each allocation and cleanup boundary.
    monkeypatch: pytest.MonkeyPatch, registering_cudart: object
) -> Iterator[SimpleNamespace]:
    pinner = HostPinner(HostPinRegistry())
    stream = Mock(spec=torch.cuda.Stream)
    stream.device = torch.device("cpu")
    state = SimpleNamespace(
        pinner=pinner,
        stream=stream,
        library=Mock(spec=AnsLibrary),
        source=torch.arange(32, dtype=torch.uint8),
        expected=torch.arange(17, dtype=torch.uint8),
        failure=None,
        temporary=None,
        finals=[],
        decoded=[],
        batches=1,
        events=[],
        closed=0,
        use_shm=False,
        cudart=registering_cudart,
    )
    monkeypatch.setattr(torch.cuda, "device", lambda *_args: nullcontext())
    monkeypatch.setattr(planning, "admit_host", Mock())

    def encode(
        _source: torch.Tensor,
        _library: object,
        _stream: object,
        _capacity: int,
        _admit_gpu: object,
        _admit_host: object,
        *,
        pin_payload: Callable[[torch.Tensor], torch.Tensor],
    ) -> EncodedBlock:
        mapping = mmap.mmap(-1, mmap.PAGESIZE, flags=mmap.MAP_PRIVATE)
        temporary = torch.frombuffer(mapping, dtype=torch.uint8, count=17)
        temporary.copy_(state.expected)
        state.temporary = StorageWeakRef(temporary.untyped_storage())
        payload = pin_payload(temporary)
        state.finals.append(StorageWeakRef(payload.untyped_storage()))
        if state.failure == "encode":
            raise RuntimeError("injected encode failure")
        if state.failure == "encode-sync":
            error = TransferStreamSynchronizationError("injected encode sync failure")
            error._ans_encode_owners = [torch.empty(11, dtype=torch.uint8)]
            raise error
        return EncodedBlock(payload, AnsMetadata(32, 17, (ByteRange(0, 17),), 1))

    class TrialDecoder:
        def __init__(
            self,
            _library: object,
            _stream: object,
            targets: dict[str, tuple[EncodedBlock, torch.Tensor]],
            _capacity: int,
            _admit_gpu: object,
        ) -> None:
            self.targets = targets
            assert state.temporary.expired(), "Temporary compressed mapping survives into retrieval"
            if state.failure == "decoder":
                error = RuntimeError("injected decoder failure")
                error._ans_decoder_owner = self
                raise error

        def batch_count(self, label: str) -> int:
            assert label in self.targets
            return state.batches

        def upload(self, label: str, batch: int) -> None:
            block, _output = self.targets[label]
            assert torch.equal(block.payload, state.expected)
            assert block.payload.numel() == block.payload.untyped_storage().nbytes() == 17
            assert state.use_shm or pinner.registry.is_registered(block.payload.data_ptr())
            state.decoded.append(block.payload.clone())
            state.events.append(("upload", batch))

        def decode(self, label: str, batch: int) -> None:
            assert label in self.targets
            state.events.append(("decode", batch))

        def check(self) -> None:
            if state.failure == "check":
                raise RuntimeError("injected check failure")

        def close(self) -> None:
            if state.failure == "close":
                raise TransferStreamSynchronizationError("injected decoder close failure")
            self.targets.clear()
            state.closed += 1

    def measure(operation: Callable[[], None], _stream: object, *, prepare: Callable[[], None]) -> float:
        prepare()
        state.events.append("start")
        operation()
        state.events.append("end")
        if state.failure == "measure":
            raise RuntimeError("injected measure failure")
        return 1.25

    monkeypatch.setattr(planning, "encode_block", encode)
    monkeypatch.setattr(planning, "Decoder", TrialDecoder)
    monkeypatch.setattr(planning, "measure", measure)
    yield state
    # Only simulated CUDA registration was used; clear fault injection before fixture cleanup.
    state.failure = None
    stream.synchronize.side_effect = None
    pinner.release_all()


def _decode_sample(state: SimpleNamespace) -> tuple[float, int] | None:
    return planning._decode(
        state.source,
        state.library,
        state.stream,
        2 << 20,
        host_pinner=state.pinner,
        use_shm=state.use_shm,
    )


def test_two_calibrations_release_their_final_payloads_but_not_unrelated_pins(
    calibration: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = calibration
    unrelated = state.pinner.pin(torch.empty(19, dtype=torch.uint8))
    allocate = Mock(wraps=state.pinner.allocate)
    monkeypatch.setattr(state.pinner, "allocate", allocate)
    release = state.pinner.release_registered

    def release_after_close(payload: torch.Tensor) -> None:
        assert state.closed == allocate.call_count
        assert state.stream.synchronize.call_count >= state.closed
        release(payload)

    monkeypatch.setattr(state.pinner, "release_registered", release_after_close)
    for cycle in range(2):
        assert _decode_sample(state) == (1.25, 17)
        assert state.closed == cycle + 1
        assert len(state.pinner.registry) == 1 and state.pinner.registry.is_registered(unrelated.data_ptr())
        assert all(storage.expired() for storage in state.finals)
    assert [call.args for call in allocate.call_args_list] == [(17,), (17,)]
    assert all(torch.equal(decoded, state.expected) for decoded in state.decoded)


@pytest.mark.parametrize("failure", ["allocate", "register", "copy", "encode", "output", "decoder", "measure", "check"])
def test_failures_release_partial_payloads_before_fallback(
    calibration: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    state = calibration
    state.failure = failure
    unrelated = state.pinner.pin(torch.empty(19, dtype=torch.uint8))
    with monkeypatch.context() as patch:
        if failure == "allocate":
            patch.setattr(state.pinner, "allocate", Mock(side_effect=RuntimeError("injected allocate failure")))
        elif failure == "register":
            patch.setattr(state.cudart, "cudaHostRegister", lambda *_args: 1)
        elif failure == "copy":
            copy = torch.Tensor.copy_

            def copy_payload(target: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
                if state.pinner.registry.is_registered(target.data_ptr()):
                    state.finals.append(StorageWeakRef(target.untyped_storage()))
                    raise RuntimeError("injected final payload copy failure")
                return copy(target, source)

            patch.setattr(torch.Tensor, "copy_", copy_payload)
        elif failure == "output":
            empty = torch.empty

            def empty_output(size: int, **kwargs: object) -> torch.Tensor:
                if size == 32:
                    raise RuntimeError("injected output failure")
                return empty(size, **kwargs)

            patch.setattr(torch, "empty", empty_output)
        with pytest.raises(RuntimeError, match="cudaHostRegister failed" if failure == "register" else "injected"):
            _decode_sample(state)
    assert len(state.pinner.registry) == 1 and state.pinner.registry.is_registered(unrelated.data_ptr())
    gc.collect()
    assert all(storage.expired() for storage in state.finals)
    state.failure = None
    assert _decode_sample(state) == (1.25, 17)
    assert len(state.pinner.registry) == 1


@pytest.mark.parametrize("failure", ["sync", "close", "unregister", "encode-sync"])
def test_cleanup_failure_keeps_owners_for_explicit_retry(
    calibration: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    state = calibration
    unrelated = state.pinner.pin(torch.empty(19, dtype=torch.uint8))
    state.failure = failure
    if failure in {"sync", "encode-sync"}:
        state.stream.synchronize.side_effect = RuntimeError("injected transfer sync failure")
    unregister = state.cudart.cudaHostUnregister
    if failure == "unregister":
        monkeypatch.setattr(state.cudart, "cudaHostUnregister", lambda _ptr: 1)
    with pytest.raises(planning.CalibrationCleanupError) as raised:
        _decode_sample(state)
    pending = raised.value
    assert pending.resources.source is state.source
    assert len(state.pinner.registry) == 2 and len(pending.resources.payloads) == 1
    assert not state.finals[-1].expired()
    if failure == "encode-sync":
        assert len(pending.resources.encode_owners) == 1
        assert pending.resources.encode_owners[0].numel() == 11
    with pytest.raises(RuntimeError):
        pending.close()
    assert len(state.pinner.registry) == 2 and pending.resources.payloads
    state.failure = None
    state.stream.synchronize.side_effect = None
    monkeypatch.setattr(state.cudart, "cudaHostUnregister", unregister)
    pending.close()
    pending.close()
    assert not pending.resources.payloads and pending.resources.decoder is None
    assert not pending.resources.encode_owners and pending.resources.source is pending.resources.output is None
    assert len(state.pinner.registry) == 1 and state.pinner.registry.is_registered(unrelated.data_ptr())
    assert _decode_sample(state) == (1.25, 17)
    assert len(state.pinner.registry) == 1


def test_decode_time_sums_each_batch_with_its_upload_outside_the_timed_region(calibration: SimpleNamespace) -> None:
    state = calibration
    state.batches = 3
    assert _decode_sample(state) == (3 * 1.25, 17)
    assert state.events == [
        event for batch in range(3) for event in (("upload", batch), "start", ("decode", batch), "end")
    ]


def test_noncompressing_sample_never_allocates_a_final_payload(
    calibration: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = calibration
    monkeypatch.setattr(planning, "encode_block", lambda *_args, **_kwargs: None)
    allocate = Mock(side_effect=AssertionError("Noncompressing sample allocated a final payload"))
    monkeypatch.setattr(state.pinner, "allocate", allocate)
    assert _decode_sample(state) is None
    assert not state.pinner.registry and not state.decoded
    allocate.assert_not_called()


def test_shm_calibration_keeps_its_previous_payload_policy(
    calibration: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = calibration
    state.use_shm = True
    monkeypatch.setattr(planning, "_pinned_copy", lambda source: source.clone())
    allocate = Mock(side_effect=AssertionError("SHM calibration used private raw-policy backing"))
    monkeypatch.setattr(state.pinner, "allocate", allocate)
    assert _decode_sample(state) == (1.25, 17)
    assert not state.pinner.registry and state.closed == 1
    assert state.finals[-1].expired()
    allocate.assert_not_called()


@pytest.mark.parametrize("use_shm", [False, True])
def test_fits_accounts_for_source_both_payloads_and_pinned_scratch(
    monkeypatch: pytest.MonkeyPatch, use_shm: bool
) -> None:
    size = (2 << 20) + 17
    staging = 128 << 20
    monkeypatch.setattr(
        planning.CUDAMemorySnapshot, "capture", lambda _device: SimpleNamespace(available_bytes=1 << 40)
    )
    final_bytes = 4 << 20 if use_shm else host_allocation_bytes(size)
    expected = 2 * host_allocation_bytes(size) + final_bytes + staging
    requests = []

    def admit(amount: int) -> None:
        requests.append(amount)
        if amount > expected - 1:
            raise AnsMemoryError("insufficient host memory")

    monkeypatch.setattr(planning, "admit_host", admit)
    assert not planning._fits(size, 2 << 20, torch.device("cuda:1"), staging, use_shm=use_shm)
    assert requests == [expected]
    monkeypatch.setattr(planning, "admit_host", Mock())
    assert planning._fits(size, 2 << 20, torch.device("cuda:1"), staging, use_shm=use_shm)
    planning.admit_host.assert_called_once_with(expected)


def test_staging_estimate_queries_native_bounds_on_the_callers_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    stream = Mock(spec=torch.cuda.Stream)
    stream.device, stream.cuda_stream = torch.device("cuda:1"), 123
    device_context = Mock(return_value=nullcontext())
    monkeypatch.setattr(torch.cuda, "device", device_context)
    library = Mock(spec=AnsLibrary)
    library.requirements.return_value = SimpleNamespace(
        max_output_chunk_bytes=(1 << 20) + 1,
        encode_alignment=SimpleNamespace(output=16),
        decode_alignment=SimpleNamespace(input=32),
    )
    assert planning._encode_staging_bytes(library, stream, 16 << 20) == 16 << 20
    assert [call.args for call in library.requirements.call_args_list] == [(1, 1 << 20), (15, 1 << 20)]
    assert all(call.kwargs == {"stream": 123} for call in library.requirements.call_args_list)
    device_context.assert_called_once_with(stream.device)


@pytest.mark.parametrize("use_shm", [False, True])
def test_input_measurement_and_packed_planning_forward_the_pinner_and_policy(
    monkeypatch: pytest.MonkeyPatch, use_shm: bool
) -> None:
    pinner = HostPinner(HostPinRegistry())
    transfer = MemoryTransferInterpolator({16: 1.0, 32: 2.0})
    tensors = {"a": torch.zeros(32, dtype=torch.uint8), "b": torch.zeros(32, dtype=torch.uint8)}
    ratios = RatioEstimate({"a": 0.5, "b": 1.0}, {"a": 32, "b": 32}, {torch.uint8: 0.75})
    decode = DecodeModel(0.0, 0, 0.0, 0.0)
    calibration = Mock(return_value=decode)
    monkeypatch.setattr(planning, "calibrate_decode", calibration)
    monkeypatch.setattr(planning, "AnsLibrary", Mock())
    monkeypatch.setattr(torch.cuda, "Stream", Mock())
    monkeypatch.setattr(planning, "NvcompChunkSizer", Mock())
    monkeypatch.setattr(planning, "sample_ratios", Mock(return_value=ratios))
    for _cycle in range(2):
        plans = planning.plan_packed_blocks(
            tensors, transfer, torch.device("cuda:1"), 2 << 20, host_pinner=pinner, use_shm=use_shm
        )
        assert {label: plan.use_ans for label, plan in plans.items()} == {"a": True, "b": False}
        assert calibration.call_args.kwargs == {"host_pinner": pinner, "use_shm": use_shm}
    assert not pinner.registry


def test_planning_rejects_a_nonregistering_pinner_before_cuda_work(monkeypatch: pytest.MonkeyPatch) -> None:
    library = Mock()
    monkeypatch.setattr(planning, "AnsLibrary", library)
    with pytest.raises(ValueError, match="pinned_memory_mode='host_register'"):
        planning.measure_planning_inputs({}, {}, torch.device("cuda:0"), 2 << 20, host_pinner=HostPinner())
    library.assert_not_called()
