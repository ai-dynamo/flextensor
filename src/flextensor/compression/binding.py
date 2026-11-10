# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prevalidated native batches over owner-provided buffers and immutable descriptors."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import torch

from flextensor.compression.nvcomp_ans import AnsLibrary, native_options
from flextensor.core.transfer import synchronize_transfer_stream


@dataclass(frozen=True)
class ByteRange:
    offset: int
    size: int

    def __post_init__(self) -> None:
        if type(self.offset) is not int or self.offset < 0 or type(self.size) is not int or self.size <= 0:
            raise ValueError("ANS byte ranges need a nonnegative offset and positive length")
        if self.offset + self.size > (1 << 63) - 1:
            raise ValueError("ANS byte range overflows int64")


def validate_ranges(ranges: tuple[ByteRange, ...], capacity: int, base_address: int, alignment: int) -> None:
    """Reject bounds, overlapping chunks and alignment errors without CUDA access."""
    if capacity < 0 or base_address < 0 or alignment <= 0 or alignment & (alignment - 1):
        raise ValueError("Invalid ANS capacity/address/alignment")
    end = 0
    for span in sorted(ranges, key=lambda r: r.offset):
        if span.offset + span.size > capacity or (base_address + span.offset) % alignment:
            raise ValueError("ANS chunk violates logical bounds or alignment")
        if span.offset < end:
            raise ValueError("ANS chunk ranges overlap")
        end = span.offset + span.size


def _buffer(tensor: torch.Tensor, dtype: torch.dtype, device: torch.device) -> None:
    if tensor.device != device or tensor.dtype != dtype or tensor.ndim != 1 or not tensor.is_contiguous():
        raise ValueError(f"ANS requires a contiguous 1D {dtype} buffer on {device}")
    if tensor.requires_grad or tensor.is_conj() or tensor.is_neg():
        raise ValueError("ANS buffers cannot carry autograd/conjugate/negative state")
    storage = tensor.untyped_storage()
    offset = tensor.storage_offset() * tensor.element_size()
    if offset + tensor.numel() * tensor.element_size() > storage.nbytes():
        raise ValueError("ANS logical view exceeds storage")


def _disjoint(buffers: tuple[torch.Tensor, ...]) -> None:
    for (_, end), (start, _) in pairwise(
        sorted((t.data_ptr(), t.data_ptr() + t.numel() * t.element_size()) for t in buffers if t.numel())
    ):
        if start < end:
            raise ValueError("ANS inputs/outputs/workspace/descriptors must be disjoint")


class _Binding:
    def __init__(
        self,
        library: AnsLibrary,
        stream: torch.cuda.Stream,
        buffers: tuple[torch.Tensor, ...],
        tables: torch.Tensor,
        statuses: torch.Tensor,
        count: int,
        rows: int,
    ) -> None:
        self.library, self.stream = library, stream
        if not count or stream.device.type != "cuda":
            raise ValueError("ANS requires a nonempty CUDA batch")
        for tensor in buffers:
            _buffer(tensor, torch.uint8, stream.device)
        _buffer(tables, torch.int64, stream.device)
        _buffer(statuses, torch.int32, stream.device)
        if tables.numel() != count * rows or statuses.numel() != count:
            raise ValueError("ANS descriptor/status length mismatch")
        _disjoint((*buffers, tables, statuses))
        with torch.cuda.device(stream.device), torch.cuda.stream(stream):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("ANS descriptor binding must precede capture")
        self.owners = (*buffers, tables, statuses)
        self.tables, self.statuses, self.count = tables, statuses, count
        self.rows = tuple(tables.narrow(0, row * count, count) for row in range(rows))
        self.launched = False

    def upload(self, values: list[int]) -> None:
        self.upload_owner: torch.Tensor | None = torch.tensor(values, dtype=torch.int64, device="cpu")
        with torch.cuda.device(self.stream.device), torch.cuda.stream(self.stream):
            self.tables.copy_(self.upload_owner, non_blocking=False)
        synchronize_transfer_stream(self.stream)
        self.upload_owner = None

    def launch(self, function: Any, arguments: tuple[Any, ...], name: str) -> None:
        if torch.cuda.current_stream(self.stream.device).cuda_stream != self.stream.cuda_stream:
            raise ValueError("ANS must execute on its bound transfer stream")
        self.library.check(function(*arguments), name)
        self.launched = True

    def check_statuses(self) -> None:
        if not self.launched:
            raise RuntimeError("ANS batch has not executed")
        synchronize_transfer_stream(self.stream)
        for index, status in enumerate(self.statuses.tolist()):
            self.library.check(status, f"ANS chunk {index}")


class AnsEncodeBinding(_Binding):
    def __init__(
        self,
        library: AnsLibrary,
        stream: torch.cuda.Stream,
        source: torch.Tensor,
        source_ranges: tuple[ByteRange, ...],
        encoded: torch.Tensor,
        encoded_ranges: tuple[ByteRange, ...],
        workspace: torch.Tensor,
        tables: torch.Tensor,
        statuses: torch.Tensor,
    ) -> None:
        count = len(source_ranges)
        if not count or len(encoded_ranges) != count:
            raise ValueError("ANS encode chunk count mismatch")
        super().__init__(library, stream, (source, encoded, workspace), tables, statuses, count, 4)
        maximum = max(r.size for r in source_ranges)
        with torch.cuda.device(stream.device):
            req = library.requirements(count, maximum, stream=stream.cuda_stream)
        validate_ranges(source_ranges, source.numel(), source.data_ptr(), req.encode_alignment.input)
        validate_ranges(encoded_ranges, encoded.numel(), encoded.data_ptr(), req.encode_alignment.output)
        if any(r.size < req.max_output_chunk_bytes for r in encoded_ranges):
            raise ValueError("ANS output must cover the worst-case native bound")
        _workspace(workspace, req.encode_temp_bytes, req.encode_alignment.temp)
        self.encoded_ranges = encoded_ranges
        self.upload(
            [source.data_ptr() + r.offset for r in source_ranges]
            + [r.size for r in source_ranges]
            + [encoded.data_ptr() + r.offset for r in encoded_ranges]
            + [0] * count
        )
        self.arguments = (
            self.rows[0].data_ptr(),
            self.rows[1].data_ptr(),
            maximum,
            count,
            workspace.data_ptr(),
            req.encode_temp_bytes,
            self.rows[2].data_ptr(),
            self.rows[3].data_ptr(),
            native_options()[0],
            statuses.data_ptr(),
            stream.cuda_stream,
        )

    def enqueue(self) -> None:
        self.launch(self.library._encode, self.arguments, "ANS encode")  # noqa: SLF001

    def completed_ranges(self) -> tuple[ByteRange, ...]:
        self.check_statuses()
        lengths = self.rows[3].tolist()
        if any(not 0 < n <= r.size for n, r in zip(lengths, self.encoded_ranges, strict=True)):
            raise NvcompLengthError("Invalid native encoded length")
        return tuple(ByteRange(r.offset, n) for r, n in zip(self.encoded_ranges, lengths, strict=True))


class NvcompLengthError(RuntimeError):
    """Native results do not match authoritative original image lengths."""


class AnsDecodeBinding(_Binding):
    """Trusted lengths checked before CUDA; every decode checks native status and actual lengths."""

    def __init__(
        self,
        library: AnsLibrary,
        stream: torch.cuda.Stream,
        encoded: torch.Tensor,
        encoded_ranges: tuple[ByteRange, ...],
        decoded_sizes: tuple[int, ...],
        output: torch.Tensor,
        output_ranges: tuple[ByteRange, ...],
        workspace: torch.Tensor,
        tables: torch.Tensor,
        statuses: torch.Tensor,
        checks: torch.Tensor,
    ) -> None:
        count = len(encoded_ranges)
        # Keep these host checks before super(): native decode cannot establish trusted output bounds.
        if not count or len(decoded_sizes) != count or len(output_ranges) != count:
            raise ValueError("ANS decode chunk count mismatch")
        if any(type(n) is not int or n <= 0 for n in decoded_sizes):
            raise ValueError("ANS requires authoritative positive original lengths")
        if tuple(r.size for r in output_ranges) != decoded_sizes:
            raise ValueError("ANS output ranges must exactly match known decoded sizes")
        validate_ranges(output_ranges, output.numel(), 0, 1)
        validate_ranges(encoded_ranges, encoded.numel(), 0, 1)
        if any(r.size > 1 << 25 for r in encoded_ranges):
            raise ValueError("Encoded ANS chunk exceeds native limit")
        super().__init__(library, stream, (encoded, output, workspace), tables, statuses, count, 5)
        with torch.cuda.device(stream.device):
            req = library.requirements(count, max(decoded_sizes), stream=stream.cuda_stream)
        validate_ranges(encoded_ranges, encoded.numel(), encoded.data_ptr(), req.decode_alignment.input)
        validate_ranges(output_ranges, output.numel(), output.data_ptr(), req.decode_alignment.output)
        _workspace(workspace, req.decode_temp_bytes, req.decode_alignment.temp)
        self.decoded_sizes = decoded_sizes
        self.upload(
            [encoded.data_ptr() + r.offset for r in encoded_ranges]
            + [r.size for r in encoded_ranges]
            + list(decoded_sizes)
            + [0] * count
            + [output.data_ptr() + r.offset for r in output_ranges]
        )
        self.arguments = (
            self.rows[0].data_ptr(),
            self.rows[1].data_ptr(),
            self.rows[2].data_ptr(),
            self.rows[3].data_ptr(),
            count,
            workspace.data_ptr(),
            req.decode_temp_bytes,
            self.rows[4].data_ptr(),
            native_options()[1],
            statuses.data_ptr(),
            stream.cuda_stream,
        )
        # Every decode accumulates status/length failures into the caller-owned flag.
        # Decoder controls completion checks and resets for restoration.
        from flextensor.compression._checks import check_results

        with torch.cuda.device(stream.device), torch.cuda.stream(stream):
            _buffer(checks, torch.int32, stream.device)
            if checks.numel() != 1:
                raise ValueError("ANS check-buffer length mismatch")
            _disjoint((*self.owners, checks))
            self.check_arguments = (self.statuses, self.rows[3], self.rows[2], checks, count, 256)
            grid = ((count + 255) // 256, 1, 1)
            kernel = check_results.warmup(*self.check_arguments, grid=grid, num_warps=4, debug=True)
            self.check_results = kernel[grid]
        self.owners = (*self.owners, checks)
        synchronize_transfer_stream(stream)

    def enqueue(self) -> None:
        self.launch(self.library._decode, self.arguments, "ANS decode")  # noqa: SLF001
        self.check_results(*self.check_arguments, stream=self.stream.cuda_stream)


def _workspace(buffer: torch.Tensor, size: int, alignment: int) -> None:
    if buffer.numel() < size or (size and buffer.data_ptr() % alignment):
        raise ValueError("ANS workspace capacity/alignment mismatch")
