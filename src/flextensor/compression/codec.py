# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded CPU-ANS encoding and capture-safe, multi-chunk decode batches."""

from __future__ import annotations

import ctypes as ct
import logging
from collections.abc import Callable, Iterable  # noqa: TC003
from dataclasses import dataclass
from typing import Any

import torch

from flextensor.compression.binding import AnsDecodeBinding, AnsEncodeBinding, ByteRange, validate_ranges
from flextensor.compression.nvcomp_ans import AnsLibrary  # noqa: TC001 - runtime annotations.
from flextensor.core.transfer import synchronize_transfer_stream

LOGGER = logging.getLogger(__name__)
CHUNK_BYTES = 1 << 20
DEFAULT_ANS_BUFFER_BYTES = 512 << 20
ENCODE_BATCH_BYTES = 64 << 20
# Per encoded chunk: four int64 pointer/size table entries and one int32 status.
_ENCODE_CHUNK_GPU_BYTES = 4 * 8 + 4
# Added to every GPU admission for allocator alignment and small binding/JIT auxiliaries.
ADMISSION_SLACK_BYTES = 2 << 20
_MEMCMP = ct.CDLL(None).memcmp
_MEMCMP.argtypes, _MEMCMP.restype = [ct.c_void_p, ct.c_void_p, ct.c_size_t], ct.c_int


def aligned(size: int, alignment: int) -> int:
    return (size + alignment - 1) // alignment * alignment


def pinned_allocation_bytes(size: int) -> int:
    """Conservatively account for PyTorch's power-of-two pinned allocation buckets."""
    return 1 << (size - 1).bit_length() if size else 0


def byte_equal(left: torch.Tensor, right: torch.Tensor) -> bool:
    """Compare physical CPU bytes without allocating tensor comparison scratch."""
    for tensor in (left, right):
        if tensor.device.type != "cpu" or tensor.dtype != torch.uint8 or tensor.ndim != 1 or not tensor.is_contiguous():
            raise ValueError("Byte comparison requires contiguous CPU byte vectors")
    return left.numel() == right.numel() and not _MEMCMP(left.data_ptr(), right.data_ptr(), left.numel())


def validate_capacity(library: AnsLibrary, capacity: int, *, stream: int) -> int:
    """Return the aligned native worst-case chunk size, or reject the capacity."""
    if type(capacity) is not int or capacity <= CHUNK_BYTES:
        raise ValueError("ans_buffer_bytes must be strictly greater than 1 MiB")
    req = library.requirements(1, CHUNK_BYTES, stream=stream)
    stride = aligned(req.max_output_chunk_bytes, max(req.encode_alignment.output, req.decode_alignment.input))
    if capacity < stride:
        raise ValueError(f"ans_buffer_bytes={capacity} cannot hold one worst-case aligned ANS chunk ({stride} bytes)")
    return stride


@dataclass(frozen=True)
class AnsMetadata:
    """Authoritative lengths independent of raw tensor views and GPU bindings."""

    original_bytes: int
    payload_bytes: int
    encoded: tuple[ByteRange, ...]
    alignment: int

    def __post_init__(self) -> None:
        if type(self.original_bytes) is not int or self.original_bytes <= 0:
            raise ValueError("ANS original byte count must be positive")
        if type(self.payload_bytes) is not int or not 0 < self.payload_bytes < self.original_bytes:
            raise ValueError("Retained ANS payload must be strictly smaller than raw")
        if type(self.alignment) is not int or not 0 < self.alignment <= 256 or self.alignment & (self.alignment - 1):
            raise ValueError("Invalid ANS chunk alignment")
        if len(self.encoded) != (self.original_bytes + CHUNK_BYTES - 1) // CHUNK_BYTES:
            raise ValueError("ANS chunk count disagrees with original length")
        cursor = 0
        for span in self.encoded:
            if span.offset != aligned(cursor, self.alignment) or span.size > 1 << 25:
                raise ValueError("Invalid ordered ANS chunk layout")
            cursor = span.offset + span.size
        if cursor != self.payload_bytes:
            raise ValueError("ANS payload extent disagrees with chunk metadata")
        validate_ranges(self.encoded, self.payload_bytes, 0, self.alignment)

    @property
    def decoded(self) -> tuple[ByteRange, ...]:
        return tuple(
            ByteRange(start, min(CHUNK_BYTES, self.original_bytes - start))
            for start in range(0, self.original_bytes, CHUNK_BYTES)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 2,
            "codec": "nvcomp-6.0.0.12-fp8_e4m3-32",
            "chunk_bytes": CHUNK_BYTES,
            "original_bytes": self.original_bytes,
            "payload_bytes": self.payload_bytes,
            "alignment": self.alignment,
            "encoded": [[span.offset, span.size] for span in self.encoded],
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> AnsMetadata:
        keys = {"version", "codec", "chunk_bytes", "original_bytes", "payload_bytes", "alignment", "encoded"}
        if (
            not isinstance(value, dict)
            or set(value) != keys
            or type(value["version"]) is not int
            or value["version"] != 2
            or value["codec"] != "nvcomp-6.0.0.12-fp8_e4m3-32"
        ):
            raise ValueError(
                "Unsupported CPU-ANS representation; rebuild from checkpoint weights in a fresh SHM namespace"
            )
        if (
            type(value["chunk_bytes"]) is not int
            or value["chunk_bytes"] != CHUNK_BYTES
            or not isinstance(value["encoded"], list)
        ):
            raise ValueError("Invalid CPU-ANS chunk descriptors")
        ranges = []
        for pair in value["encoded"]:
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError("Invalid CPU-ANS encoded range")
            ranges.append(ByteRange(*pair))
        return cls(value["original_bytes"], value["payload_bytes"], tuple(ranges), value["alignment"])


@dataclass(frozen=True)
class DecodeBatch:
    first: int
    count: int
    start: int
    size: int


def decode_batches(metadata: AnsMetadata, capacity: int) -> tuple[DecodeBatch, ...]:
    """Fill each batch using actual encoded lengths, not the encoder's 64 MiB limit."""
    if type(capacity) is not int or capacity <= CHUNK_BYTES:
        raise ValueError("ans_buffer_bytes must be strictly greater than 1 MiB")
    batches = []
    first = 0
    while first < len(metadata.encoded):
        start = metadata.encoded[first].offset
        end = first
        extent = 0
        while end < len(metadata.encoded):
            span = metadata.encoded[end]
            size = span.offset + span.size - start
            if size > capacity:
                break
            extent = size
            end += 1
        if end == first:
            raise ValueError("ANS staging capacity cannot hold an encoded chunk")
        batches.append(DecodeBatch(first, end - first, start, extent))
        first = end
    return tuple(batches)


@dataclass(frozen=True)
class DecodeFootprint:
    """GPU bytes one :class:`Decoder` binds: shared staging/workspace plus per-chunk tables."""

    staging: int = 0
    workspace: int = 0
    chunks: int = 0

    @classmethod
    def of(cls, library: AnsLibrary, metadata: AnsMetadata, capacity: int, *, stream: int) -> DecodeFootprint:
        staging = workspace = 0
        decoded = metadata.decoded
        for batch in decode_batches(metadata, capacity):
            sizes = decoded[batch.first : batch.first + batch.count]
            req = library.requirements(batch.count, max(r.size for r in sizes), stream=stream)
            if metadata.alignment != req.decode_alignment.input:
                raise ValueError("ANS representation alignment disagrees with native library")
            staging = max(staging, batch.size)
            workspace = max(workspace, req.decode_temp_bytes)
        return cls(staging, workspace, len(metadata.encoded))

    def __or__(self, other: DecodeFootprint) -> DecodeFootprint:
        return DecodeFootprint(
            max(self.staging, other.staging), max(self.workspace, other.workspace), self.chunks + other.chunks
        )

    @property
    def gpu_bytes(self) -> int:
        # Per chunk: five int64 pointer/size entries (40 bytes) + one int32 status (4 bytes).
        # The final 4 bytes hold the shared int32 failure flag.
        return self.staging + self.workspace + self.chunks * 44 + 4


def codec_gpu_bytes(library: AnsLibrary, capacity: int, block_sizes: Iterable[int], *, stream: int) -> int:
    """Upper bound on GPU bytes CPU-ANS keeps live while preparing and serving these raw blocks.

    Preparation encodes one batch at a time and then binds one decoder over the
    compressed blocks; the two never coexist, so the bound is the larger one.
    Native resource queries use the caller's CUDA stream on the target device.
    """
    stride = validate_capacity(library, capacity, stream=stream)
    batch = min(ENCODE_BATCH_BYTES // CHUNK_BYTES, capacity // stride)
    encode = library.requirements(batch, CHUNK_BYTES, stream=stream)
    output_stride = aligned(
        encode.max_output_chunk_bytes, max(encode.encode_alignment.output, encode.decode_alignment.input)
    )
    encoding = batch * CHUNK_BYTES + batch * output_stride + encode.encode_temp_bytes + batch * _ENCODE_CHUNK_GPU_BYTES
    chunks = sum(-(-size // CHUNK_BYTES) for size in block_sizes)
    # Each encoded chunk occupies at least one aligned unit of the staging buffer.
    batch_chunks = max(1, min(chunks, capacity // encode.decode_alignment.input))
    workspace = library.requirements(batch_chunks, CHUNK_BYTES, stream=stream).decode_temp_bytes
    decoding = DecodeFootprint(capacity, workspace, chunks).gpu_bytes
    return max(encoding, decoding) + ADMISSION_SLACK_BYTES


@dataclass
class EncodedBlock:
    payload: torch.Tensor
    metadata: AnsMetadata


def encode_block(
    source: torch.Tensor,
    library: AnsLibrary,
    stream: torch.cuda.Stream,
    capacity: int,
    admit_gpu: Callable[[int], None],
    admit_host: Callable[[int], None],
    *,
    allocate_payload: Callable[[int], torch.Tensor] | None = None,
) -> EncodedBlock | None:
    """Encode bounded batches while raw stays authoritative.

    A custom ``allocate_payload`` admits and owns the final CPU allocation,
    including cleanup on failure. Temporary pinned pieces remain codec-owned.
    """
    if source.device.type != "cpu" or source.dtype != torch.uint8 or source.ndim != 1 or not source.is_contiguous():
        raise ValueError("ANS requires a packed CPU byte vector")
    if not source.numel():
        return None
    stride = validate_capacity(library, capacity, stream=stream.cuda_stream)
    batch_chunks = min(ENCODE_BATCH_BYTES // CHUNK_BYTES, capacity // stride)
    pieces: list[torch.Tensor] = []
    ranges: list[ByteRange] = []
    cursor = 0
    owners: list[object] = []
    try:
        for begin in range(0, source.numel(), batch_chunks * CHUNK_BYTES):
            end = min(begin + batch_chunks * CHUNK_BYTES, source.numel())
            inputs = tuple(ByteRange(i - begin, min(CHUNK_BYTES, end - i)) for i in range(begin, end, CHUNK_BYTES))
            req = library.requirements(len(inputs), max(r.size for r in inputs), stream=stream.cuda_stream)
            count = len(inputs)
            output_stride = aligned(
                req.max_output_chunk_bytes, max(req.encode_alignment.output, req.decode_alignment.input)
            )
            admit_gpu(end - begin + count * output_stride + req.encode_temp_bytes + count * _ENCODE_CHUNK_GPU_BYTES)
            with torch.cuda.device(stream.device), torch.cuda.stream(stream):
                raw = source[begin:end].to(stream.device, non_blocking=False)
                encoded = torch.empty(count * output_stride, dtype=torch.uint8, device=stream.device)
                workspace = torch.empty(req.encode_temp_bytes, dtype=torch.uint8, device=stream.device)
                tables = torch.empty(count * 4, dtype=torch.int64, device=stream.device)
                statuses = torch.empty(count, dtype=torch.int32, device=stream.device)
            owners.extend((raw, encoded, workspace, tables, statuses))
            binding = AnsEncodeBinding(
                library,
                stream,
                raw,
                inputs,
                encoded,
                tuple(ByteRange(i * output_stride, output_stride) for i in range(count)),
                workspace,
                tables,
                statuses,
            )
            owners.append(binding)
            with torch.cuda.device(stream.device), torch.cuda.stream(stream):
                binding.enqueue()
            completed = binding.completed_ranges()
            base = cursor
            for span in completed:
                cursor = aligned(cursor, req.decode_alignment.input)
                ranges.append(ByteRange(cursor, span.size))
                cursor += span.size
            if cursor >= source.numel():
                return None
            admit_host(pinned_allocation_bytes(cursor - base))
            piece = torch.zeros(cursor - base, dtype=torch.uint8, device="cpu", pin_memory=True)
            owners.append(piece)
            with torch.cuda.device(stream.device), torch.cuda.stream(stream):
                for span, target in zip(completed, ranges[-count:], strict=True):
                    piece[target.offset - base : target.offset - base + target.size].copy_(
                        encoded[span.offset : span.offset + span.size],
                        non_blocking=True,
                    )
            synchronize_transfer_stream(stream)
            pieces.append(piece)
            owners.clear()
            del binding, raw, encoded, workspace, tables, statuses, piece
            LOGGER.info(
                "CPU-ANS encode device=%s raw_bytes=%d/%d encoded_bytes=%d", stream.device, end, source.numel(), cursor
            )
        if allocate_payload is None:
            admit_host(pinned_allocation_bytes(cursor))
            payload = torch.empty(cursor, dtype=torch.uint8, device="cpu", pin_memory=True)
        else:
            payload = allocate_payload(cursor)
        offset = 0
        for piece in pieces:
            payload[offset : offset + piece.numel()].copy_(piece)
            offset += piece.numel()
        return EncodedBlock(payload, AnsMetadata(source.numel(), cursor, tuple(ranges), req.decode_alignment.input))
    finally:
        try:
            synchronize_transfer_stream(stream)
        except BaseException as sync_error:
            # Keep every outstanding upload/download owner alive. A primary
            # encoding error, if any, is preserved in the exception context.
            sync_error.__dict__["_ans_encode_owners"] = owners
            raise


class Decoder:
    """One shared staging/workspace with prebound batches for immutable CPU payloads."""

    def __init__(
        self,
        library: AnsLibrary,
        stream: torch.cuda.Stream,
        targets: dict[str, tuple[EncodedBlock, torch.Tensor]],
        capacity: int,
        admit_gpu: Callable[[int], None],
    ) -> None:
        self.stream = stream
        self.targets = targets
        self.groups: dict[str, list[tuple[torch.Tensor, torch.Tensor, AnsDecodeBinding]]] = {}
        self.buffers: list[torch.Tensor] = []
        try:
            self._bind(library, targets, capacity, admit_gpu)
        except BaseException as error:
            # Partial bindings may already have enqueued descriptor uploads.
            error.__dict__["_ans_decoder_owner"] = self
            raise

    def _bind(
        self,
        library: AnsLibrary,
        targets: dict[str, tuple[EncodedBlock, torch.Tensor]],
        capacity: int,
        admit_gpu: Callable[[int], None],
    ) -> None:
        stream = self.stream
        plans = {label: decode_batches(block.metadata, capacity) for label, (block, _) in targets.items()}
        staging_size = max((batch.size for batches in plans.values() for batch in batches), default=0)
        workspace_size = 0
        chunks = 0
        for label, (block, output) in targets.items():
            if output.numel() != block.metadata.original_bytes or not block.payload.is_pinned():
                raise ValueError("ANS requires a pinned payload and the exact raw-sized GPU output")
            chunks += len(block.metadata.encoded)
            for batch in plans[label]:
                decoded = block.metadata.decoded[batch.first : batch.first + batch.count]
                req = library.requirements(batch.count, max(r.size for r in decoded), stream=stream.cuda_stream)
                if block.metadata.alignment != req.decode_alignment.input:
                    raise ValueError("ANS representation alignment disagrees with native library")
                workspace_size = max(workspace_size, req.decode_temp_bytes)
        # Per chunk: five int64 pointer/size entries (40 bytes) + one int32 status (4 bytes).
        # The final 4 bytes hold the shared int32 failure flag; staging/workspace are shared across batches.
        admit_gpu(staging_size + workspace_size + chunks * 44 + 4)
        with torch.cuda.device(stream.device), torch.cuda.stream(stream):
            staging = torch.empty(staging_size, dtype=torch.uint8, device=stream.device)
            work = torch.empty(workspace_size, dtype=torch.uint8, device=stream.device)
            tables = torch.empty(chunks * 5, dtype=torch.int64, device=stream.device)
            statuses = torch.empty(chunks, dtype=torch.int32, device=stream.device)
            failed = torch.zeros(1, dtype=torch.int32, device=stream.device)
        self.buffers.extend((staging, work, tables, statuses, failed))
        cursor = 0
        for label, (block, output) in targets.items():
            self.groups[label] = []
            decoded = block.metadata.decoded
            for batch in plans[label]:
                first, count = batch.first, batch.count
                source = block.payload[batch.start : batch.start + batch.size]
                transfer = staging[: batch.size]
                binding = AnsDecodeBinding(
                    library,
                    stream,
                    transfer,
                    tuple(
                        ByteRange(r.offset - batch.start, r.size) for r in block.metadata.encoded[first : first + count]
                    ),
                    tuple(r.size for r in decoded[first : first + count]),
                    output,
                    decoded[first : first + count],
                    work,
                    tables[cursor * 5 : (cursor + count) * 5],
                    statuses[cursor : cursor + count],
                    failed,
                )
                self.groups[label].append((source, transfer, binding))
                cursor += count
        synchronize_transfer_stream(stream)

    @property
    def failed(self) -> torch.Tensor:
        return self.buffers[-1]

    @property
    def gpu_bytes(self) -> int:
        return sum(t.untyped_storage().nbytes() for t in self.buffers)

    def enqueue(self, label: str) -> None:
        for source, staging, binding in self.groups[label]:
            staging.copy_(source, non_blocking=True)
            binding.enqueue()

    def check(self) -> None:
        synchronize_transfer_stream(self.stream)
        if self.failed.item():
            raise RuntimeError("CPU-ANS decode status/length check failed; weight generation is unusable")

    def restore(self, label: str, admit_host: Callable[[int], None]) -> torch.Tensor:
        """Decode into the existing slot; retryable CPU handoff never reads stale slot bytes."""
        block, output = self.targets[label]
        admit_host(block.metadata.original_bytes)
        result = torch.empty(block.metadata.original_bytes, dtype=torch.uint8, device="cpu")
        caller = torch.cuda.current_stream(self.stream.device)
        with torch.cuda.device(self.stream.device), torch.cuda.stream(self.stream):
            self.stream.wait_stream(caller)
            # Restoration is an explicit safe transition, not inference. Fresh
            # checks permit retry after a transient earlier verification failure.
            self.failed.zero_()
            self.enqueue(label)
        self.check()
        for start in range(0, result.numel(), ENCODE_BATCH_BYTES):
            result[start : start + ENCODE_BATCH_BYTES].copy_(output[start : start + ENCODE_BATCH_BYTES])
        return result

    def close(self) -> None:
        synchronize_transfer_stream(self.stream)
        self.groups.clear()
        self.targets.clear()
        self.buffers.clear()
