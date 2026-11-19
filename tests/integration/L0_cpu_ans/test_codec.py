# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native bounded-batch checks; never launch malformed native decode inputs."""

from __future__ import annotations

import gc
import mmap
import struct
from typing import TYPE_CHECKING, Any

import pytest
import torch
from beartype.roar import BeartypeCallHintParamViolation
from torch.multiprocessing.reductions import StorageWeakRef

from flextensor.compression.binding import AnsDecodeBinding, AnsEncodeBinding, ByteRange
from flextensor.compression.codec import (
    ADMISSION_SLACK_BYTES,
    CHUNK_BYTES,
    Decoder,
    byte_equal,
    codec_gpu_bytes,
    encode_block,
    validate_capacity,
)
from flextensor.compression.nvcomp_ans import AnsLibrary
from flextensor.compression.payload import finalize_payload
from flextensor.compression.runtime import RESTORE_MIN_STAGING_BYTES
from flextensor.host_pinning import HostPinner, HostPinRegistry

if TYPE_CHECKING:
    from collections.abc import Iterator

pytestmark = pytest.mark.gpu_sm_min_80


def _admit(_size: int) -> None:
    pass


def _pin(payload: torch.Tensor) -> torch.Tensor:
    return payload.pin_memory()


@pytest.fixture(scope="module")
def library() -> AnsLibrary:
    return AnsLibrary()


@pytest.fixture
def decode_arguments(library: AnsLibrary) -> Iterator[dict[str, Any]]:
    """Bind descriptors only; these validation tests never launch native decoding."""
    stream = torch.cuda.Stream(device="cuda:0")
    req = library.requirements(1, CHUNK_BYTES, stream=stream.cuda_stream)
    with torch.cuda.stream(stream):
        arguments = {
            "library": library,
            "stream": stream,
            "encoded": torch.empty(8, dtype=torch.uint8, device=stream.device),
            "encoded_ranges": (ByteRange(0, 8),),
            "decoded_sizes": (CHUNK_BYTES,),
            "output": torch.empty(CHUNK_BYTES, dtype=torch.uint8, device=stream.device),
            "output_ranges": (ByteRange(0, CHUNK_BYTES),),
            "workspace": torch.empty(req.decode_temp_bytes, dtype=torch.uint8, device=stream.device),
            "tables": torch.empty(5, dtype=torch.int64, device=stream.device),
            "statuses": torch.empty(1, dtype=torch.int32, device=stream.device),
        }
    try:
        yield arguments
    finally:
        stream.synchronize()


@pytest.mark.parametrize("explicit_none", [False, True], ids=["omitted", "none"])
def test_decode_binding_requires_caller_check_buffer(decode_arguments: dict[str, Any], explicit_none: bool) -> None:
    if explicit_none:
        decode_arguments["checks"] = None
    error = BeartypeCallHintParamViolation if explicit_none else TypeError
    with pytest.raises(error, match="checks"):
        AnsDecodeBinding(**decode_arguments)


@pytest.mark.parametrize(
    "kind,message",
    [
        ("device", "contiguous 1D"),
        ("dtype", "contiguous 1D"),
        ("shape", "contiguous 1D"),
        ("length", "check-buffer length"),
        ("strides", "contiguous 1D"),
        ("overlap", "must be disjoint"),
    ],
)
def test_decode_binding_validates_check_buffer(decode_arguments: dict[str, Any], kind: str, message: str) -> None:
    stream = decode_arguments["stream"]
    with torch.cuda.stream(stream):
        checks = {
            "device": torch.zeros(1, dtype=torch.int32, device="cpu"),
            "dtype": torch.zeros(1, dtype=torch.int64, device=stream.device),
            "shape": torch.zeros((), dtype=torch.int32, device=stream.device),
            "length": torch.zeros(2, dtype=torch.int32, device=stream.device),
            "strides": torch.zeros(4, dtype=torch.int32, device=stream.device)[::2],
            "overlap": decode_arguments["statuses"],
        }[kind]
    with pytest.raises(ValueError, match=message):
        AnsDecodeBinding(**decode_arguments, checks=checks)


def test_decode_binding_keeps_caller_check_buffer(decode_arguments: dict[str, Any]) -> None:
    with torch.cuda.stream(decode_arguments["stream"]):
        checks = torch.ones(1, dtype=torch.int32, device=decode_arguments["stream"].device)
    binding = AnsDecodeBinding(**decode_arguments, checks=checks)
    assert binding.check_arguments[3] is checks
    assert any(owner is checks for owner in binding.owners)
    assert checks.item() == 1  # Constructing another binding must not reset the shared failure flag.


@pytest.mark.parametrize("size", [CHUNK_BYTES - 1, 2 << 20, (2 << 20) + 257, 9 * CHUNK_BYTES + 257])
def test_multibatch_roundtrip_and_graph(size: int, library: AnsLibrary, monkeypatch: pytest.MonkeyPatch) -> None:
    capacity = 2 << 20
    stream = torch.cuda.Stream(device="cuda:0")
    source = torch.zeros(size, dtype=torch.uint8, pin_memory=True)
    source[-256:] = torch.arange(256, dtype=torch.uint8)  # Every bit pattern, including FP8 NaNs.
    encode_calls: list[tuple[int, int]] = []
    original_encode = AnsEncodeBinding.enqueue
    # Assert the ABI bytes independently of the production options constructor.
    expected_options = struct.pack("=iiBBB53x", 0, 9, 32, 0, 0)

    def encode(binding: AnsEncodeBinding) -> None:
        assert bytes(binding.arguments[8]) == expected_options
        encode_calls.append((binding.count, binding.owners[1].numel()))
        original_encode(binding)

    monkeypatch.setattr(AnsEncodeBinding, "enqueue", encode)
    candidate = encode_block(source, library, stream, capacity, _admit, _admit, pin_payload=_pin)
    assert candidate is not None
    assert all(count == 1 and output_bytes <= capacity for count, output_bytes in encode_calls)
    output = torch.empty(size, dtype=torch.uint8, device=stream.device)
    decoder = Decoder(library, stream, {"b": (candidate, output)}, capacity, _admit)
    graph = torch.cuda.CUDAGraph()
    try:
        groups = decoder.groups["b"]
        assert sum(binding.count for _, _, binding in groups) == (size + CHUNK_BYTES - 1) // CHUNK_BYTES
        assert all(staging.numel() <= capacity for _, staging, _ in groups)
        assert all(binding.check_arguments[3] is decoder.failed for _, _, binding in groups)
        assert all(any(owner is decoder.failed for owner in binding.owners) for _, _, binding in groups)
        if size > 2 * CHUNK_BYTES:
            assert any(binding.count > 1 for _, _, binding in groups)
        if size > 8 * CHUNK_BYTES:
            assert len(groups) > 1
        assert byte_equal(source, decoder.restore("b", _admit))
        decode_calls = []
        original_decode = AnsDecodeBinding.enqueue

        def decode(binding: AnsDecodeBinding) -> None:
            assert bytes(binding.arguments[8]) == expected_options
            decode_calls.append(binding.count)
            original_decode(binding)

        monkeypatch.setattr(AnsDecodeBinding, "enqueue", decode)
        with torch.cuda.graph(graph, stream=stream):
            decoder.enqueue("b")
        assert decode_calls == [binding.count for _, _, binding in groups]
        for _ in range(5):
            graph.replay()
            torch.cuda.synchronize(stream.device)
            decoder.check()
            assert byte_equal(source, output.cpu())
    finally:
        torch.cuda.synchronize(stream.device)
        graph.reset()
        decoder.close()


def test_host_allocations_ignore_cuda_default_device(library: AnsLibrary) -> None:
    source = torch.zeros(2 * CHUNK_BYTES + 257, dtype=torch.uint8, device="cpu", pin_memory=True)
    source[-256:] = torch.arange(256, dtype=torch.uint8, device="cpu")
    stream = torch.cuda.Stream(device="cuda:0")
    previous = torch.get_default_device()
    decoder = None
    try:
        torch.set_default_device("cuda")
        candidate = encode_block(source, library, stream, 2 << 20, _admit, _admit, pin_payload=_pin)
        assert candidate is not None and candidate.payload.device.type == "cpu"
        output = torch.empty(source.numel(), dtype=torch.uint8, device=stream.device)
        decoder = Decoder(library, stream, {"b": (candidate, output)}, 2 << 20, _admit)
        restored = decoder.restore("b", _admit)
        assert restored.device.type == "cpu"
        assert byte_equal(restored, source)
    finally:
        try:
            if decoder is not None:
                decoder.close()
        finally:
            torch.set_default_device(previous)


def test_decoder_close_releases_every_buffer(library: AnsLibrary) -> None:
    stream = torch.cuda.Stream(device="cuda:0")
    source = torch.zeros(CHUNK_BYTES, dtype=torch.uint8, pin_memory=True)
    candidate = encode_block(source, library, stream, 2 << 20, _admit, _admit, pin_payload=_pin)
    assert candidate is not None
    decoder = Decoder(
        library, stream, {"b": (candidate, torch.empty_like(source, device=stream.device))}, 2 << 20, _admit
    )
    storages = [StorageWeakRef(tensor.untyped_storage()) for tensor in decoder.buffers]
    decoder.close()
    gc.collect()
    assert all(storage.expired() for storage in storages)
    assert not decoder.targets and not decoder.groups and decoder.gpu_bytes == 0


def test_encode_64_mib_bound_does_not_limit_decode(library: AnsLibrary, monkeypatch: pytest.MonkeyPatch) -> None:
    size = (65 << 20) + 257
    source = torch.zeros(size, dtype=torch.uint8, pin_memory=True)
    stream = torch.cuda.Stream(device="cuda:0")
    encode_counts = []
    original = AnsEncodeBinding.enqueue

    def encode(binding: AnsEncodeBinding) -> None:
        encode_counts.append(binding.count)
        original(binding)

    monkeypatch.setattr(AnsEncodeBinding, "enqueue", encode)
    candidate = encode_block(source, library, stream, 512 << 20, _admit, _admit, pin_payload=_pin)
    assert candidate is not None and encode_counts == [64, 2]
    output = torch.empty(size, dtype=torch.uint8, device=stream.device)
    decoder = Decoder(library, stream, {"b": (candidate, output)}, 512 << 20, _admit)
    try:
        assert [binding.count for _, _, binding in decoder.groups["b"]] == [66]
        assert byte_equal(source, decoder.restore("b", _admit))
    finally:
        decoder.close()


@pytest.mark.parametrize("capacity", [2 << 20, 512 << 20])
def test_raw_policy_payload_decodes_exactly_without_changing_fixed_plan_gpu_memory(
    capacity: int, library: AnsLibrary
) -> None:
    """Same encoded bytes, capacity, output and decoder on ordinary versus raw-policy CPU backing."""
    generator = torch.Generator().manual_seed(3)
    source = (torch.randn(9 * CHUNK_BYTES + 257, generator=generator) * 0.05).to(torch.float8_e4m3fn).view(torch.uint8)
    stream = torch.cuda.Stream(device="cuda:0")
    pinner = HostPinner(HostPinRegistry())
    payloads: list[torch.Tensor] = []
    temporary: list[StorageWeakRef] = []

    def finalize(payload: torch.Tensor) -> torch.Tensor:
        temporary.append(StorageWeakRef(payload.untyped_storage()))
        return finalize_payload(payload, pinner, _admit, payloads.append)

    decoder = None
    try:
        block = encode_block(source, library, stream, capacity, _admit, _admit, pin_payload=finalize)
        assert block is not None and all(storage.expired() for storage in temporary)
        assert block.payload.is_pinned() and block.payload.numel() == block.metadata.payload_bytes
        assert block.payload.untyped_storage().nbytes() == block.metadata.payload_bytes
        assert pinner.registry.is_registered(block.payload.data_ptr())
        output = torch.empty(source.numel(), dtype=torch.uint8, device=stream.device)
        ordinary = torch.empty(block.payload.numel(), dtype=torch.uint8, device="cpu", pin_memory=True).copy_(
            block.payload
        )
        # Warm native kernels before comparing application buffer allocations.
        measured = []
        for payload in (ordinary, block.payload, ordinary, block.payload):
            stream.synchronize()
            before = torch.cuda.memory_allocated(stream.device)
            torch.cuda.reset_peak_memory_stats(stream.device)
            candidate = type(block)(payload, block.metadata)
            decoder = Decoder(library, stream, {"b": (candidate, output)}, capacity, _admit)
            with torch.cuda.stream(stream):
                decoder.enqueue("b")
            decoder.check()
            assert byte_equal(source, output.cpu())
            measured.append((decoder.gpu_bytes, torch.cuda.max_memory_allocated(stream.device) - before))
            decoder.close()
            decoder = None
            assert torch.cuda.memory_allocated(stream.device) == before
        assert measured[2] == measured[3]
        cursor = 0
        for span in block.metadata.encoded:
            assert not block.payload[cursor : span.offset].any()
            cursor = span.offset + span.size
    finally:
        stream.synchronize()
        if decoder is not None:
            decoder.close()
        for payload in payloads:
            pinner.release_registered(payload)
    assert not pinner.registry


def test_block_encoded_with_default_staging_restores_through_the_smallest(library: AnsLibrary) -> None:
    size = 9 * CHUNK_BYTES + 257
    generator = torch.Generator().manual_seed(0)
    weights = (torch.randn(size, generator=generator) * 0.02).to(torch.float8_e4m3fn).view(torch.uint8)
    source = weights.pin_memory()
    stream = torch.cuda.Stream(device="cuda:0")
    candidate = encode_block(source, library, stream, 512 << 20, _admit, _admit, pin_payload=_pin)
    assert candidate is not None
    output = torch.empty(size, dtype=torch.uint8, device=stream.device)
    decoder = Decoder(library, stream, {"b": (candidate, output)}, RESTORE_MIN_STAGING_BYTES, _admit)
    try:
        assert len(decoder.groups["b"]) > 1
        assert decoder.buffers[0].numel() <= RESTORE_MIN_STAGING_BYTES
        assert byte_equal(source, decoder.restore("b", _admit))
    finally:
        decoder.close()


@pytest.mark.parametrize("capacity", [2 << 20, 512 << 20])
def test_reused_staging_keeps_padding_zero_and_gpu_verify_is_byte_exact(capacity: int, library: AnsLibrary) -> None:
    size = (65 << 20) + 257
    generator = torch.Generator().manual_seed(0)
    weights = (torch.randn(size, generator=generator) * 0.05).to(torch.float8_e4m3fn).view(torch.uint8)
    source = weights.pin_memory()
    stream = torch.cuda.Stream(device="cuda:0")
    pinned: list[torch.Tensor] = []

    def pin_in_place(payload: torch.Tensor) -> torch.Tensor:
        assert payload.data_ptr() % mmap.PAGESIZE == 0
        pinned.append(payload)
        return payload.pin_memory()

    candidate = encode_block(source, library, stream, capacity, _admit, _admit, pin_payload=pin_in_place)
    assert candidate is not None
    assert [payload.numel() for payload in pinned] == [candidate.metadata.payload_bytes]
    assert torch.equal(pinned[0], candidate.payload)
    cursor = 0
    for span in candidate.metadata.encoded:
        assert not candidate.payload[cursor : span.offset].any()
        cursor = span.offset + span.size
    output = torch.empty(size, dtype=torch.uint8, device=stream.device)
    decoder = Decoder(library, stream, {"b": (candidate, output)}, capacity, _admit)
    try:
        staging = decoder.buffers[0].numel()
        assert staging < size  # The comparison runs in several staging uploads.
        torch.cuda.synchronize(stream.device)
        before = torch.cuda.memory_allocated(stream.device)
        torch.cuda.reset_peak_memory_stats(stream.device)
        assert decoder.verify("b", source)
        assert torch.cuda.max_memory_allocated(stream.device) - before <= ADMISSION_SLACK_BYTES
        for position in (0, staging - 1, staging, staging + 12345, size - 1):
            changed = source.clone()
            changed[position] ^= 0x80
            assert not decoder.verify("b", changed), position
            assert byte_equal(source, output.cpu())  # A mismatch never writes the decoded block.
        assert decoder.verify("b", source)  # The staging difference is refilled before each decode.
        assert not decoder.verify("b", source[:-1])
        assert byte_equal(source, decoder.restore("b", _admit))
    finally:
        decoder.close()


@pytest.mark.parametrize("capacity", [2 << 20, 512 << 20], ids=["small-staging", "default-staging"])
def test_codec_reserve_bounds_every_encode_and_decoder_allocation(capacity: int, library: AnsLibrary) -> None:
    sizes = [(65 << 20) + 257, (3 << 20) + 1]
    stream = torch.cuda.Stream(device="cuda:0")
    reserve = codec_gpu_bytes(library, capacity, sizes, stream=stream.cuda_stream)
    generator = torch.Generator().manual_seed(0)
    admitted: list[int] = []

    def admit(size: int) -> None:
        admitted.append(size + ADMISSION_SLACK_BYTES)

    def peak_above(base: int) -> int:
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() - base

    blocks = {}
    encode_peaks = []
    for index, size in enumerate(sizes):
        weights = (torch.randn(size, generator=generator) * 0.05).to(torch.float8_e4m3fn).view(torch.uint8)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        candidate = encode_block(weights.pin_memory(), library, stream, capacity, admit, _admit, pin_payload=_pin)
        blocks[f"b{index}"] = (candidate, size)
        encode_peaks.append(peak_above(base))
    targets = {
        label: (candidate, torch.empty(size, dtype=torch.uint8, device=stream.device))
        for label, (candidate, size) in blocks.items()
    }
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    decoder = Decoder(library, stream, targets, capacity, admit)
    try:
        decode_peak = peak_above(base)
        assert decoder.gpu_bytes + ADMISSION_SLACK_BYTES <= reserve
    finally:
        decoder.close()
    assert max(admitted) <= reserve
    assert max(*encode_peaks, decode_peak) <= reserve


def test_incompressible_block_does_not_survive_and_small_capacity_fails_early(library: AnsLibrary) -> None:
    stream = torch.cuda.Stream(device="cuda:0")
    source = torch.randint(0, 256, (2 * CHUNK_BYTES + 127,), dtype=torch.uint8).pin_memory()
    assert encode_block(source, library, stream, 2 << 20, _admit, _admit, pin_payload=_pin) is None
    with pytest.raises(ValueError, match="worst-case aligned"):
        validate_capacity(library, CHUNK_BYTES + 1, stream=stream.cuda_stream)


def test_completed_failure_is_sticky_in_inference_but_restoration_can_retry(library: AnsLibrary) -> None:
    source = torch.zeros(CHUNK_BYTES, dtype=torch.uint8, pin_memory=True)
    stream = torch.cuda.Stream(device="cuda:0")
    candidate = encode_block(source, library, stream, 2 << 20, _admit, _admit, pin_payload=_pin)
    assert candidate is not None
    output = torch.empty(source.numel(), dtype=torch.uint8, device=stream.device)
    decoder = Decoder(library, stream, {"b": (candidate, output)}, 2 << 20, _admit)
    try:
        with torch.cuda.stream(stream):
            decoder.failed.fill_(1)
            decoder.enqueue("b")
        with pytest.raises(RuntimeError, match="unusable"):
            decoder.check()
        assert byte_equal(source, decoder.restore("b", _admit))
    finally:
        decoder.close()
