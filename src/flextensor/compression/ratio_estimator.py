# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-ANS compression ratios of weights, from their 1 MiB chunks.

:func:`sample_ratios` estimates every tensor's ratio from chunks spread over each layer;
:func:`measure_blocks` measures every chunk exactly. Sampled chunks are copied from the
original tensors into slots of one reusable staging block on the encoder's device, then
encoded in batches; only compressed lengths return.
"""

from __future__ import annotations

import bisect
import contextlib
import re
from collections.abc import (  # noqa: TC003 - beartype checks runtime annotations.
    Callable,
    Hashable,
    Iterable,
    Mapping,
    Sequence,
)
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import torch

from flextensor.compression.binding import AnsEncodeBinding, ByteRange
from flextensor.compression.codec import CHUNK_BYTES, aligned
from flextensor.compression.nvcomp_ans import AnsLibrary  # noqa: TC001 - beartype checks runtime annotations.
from flextensor.utils import _DEFAULT_PACKED_TENSOR_ALIGNMENT_BYTES

DEFAULT_STAGING_BYTES = 256 << 20


Key = Any
"""A hashable mapping key; ``Mapping`` keys are invariant, so ``Hashable`` would reject ``dict[int, ...]``."""


@runtime_checkable
class ChunkSizer(Protocol):
    """Compressed length of each byte range of a buffer on ``device``, ordered on ``stream``."""

    device: torch.device

    @property
    def stream(self) -> torch.cuda.Stream | None: ...

    def sizes(self, buffer: torch.Tensor, ranges: Sequence[ByteRange]) -> list[int]: ...


class NvcompChunkSizer:
    """Native ANS encode of staged chunks, ``batch_chunks`` at a time, into reused buffers."""

    def __init__(self, library: AnsLibrary, stream: torch.cuda.Stream, batch_chunks: int = 64) -> None:
        self.library, self.stream, self.device = library, stream, stream.device
        self.batch_chunks = batch_chunks
        with torch.cuda.device(self.device), torch.cuda.stream(stream):
            requirements = library.requirements(batch_chunks, CHUNK_BYTES, stream=stream.cuda_stream)
            self.stride = aligned(requirements.max_output_chunk_bytes, requirements.encode_alignment.output)
            self.encoded = torch.empty(batch_chunks * self.stride, dtype=torch.uint8, device=self.device)
            self.workspace = torch.empty(requirements.encode_temp_bytes, dtype=torch.uint8, device=self.device)
            self.tables = torch.empty(batch_chunks * 4, dtype=torch.int64, device=self.device)
            self.statuses = torch.empty(batch_chunks, dtype=torch.int32, device=self.device)

    def sizes(self, buffer: torch.Tensor, ranges: Sequence[ByteRange]) -> list[int]:
        lengths: list[int] = []
        for first in range(0, len(ranges), self.batch_chunks):
            batch = tuple(ranges[first : first + self.batch_chunks])
            count = len(batch)
            binding = AnsEncodeBinding(
                self.library,
                self.stream,
                buffer,
                batch,
                self.encoded[: count * self.stride],
                tuple(ByteRange(index * self.stride, self.stride) for index in range(count)),
                self.workspace,
                self.tables[: count * 4],
                self.statuses[:count],
            )
            with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
                binding.enqueue()
            lengths.extend(span.size for span in binding.completed_ranges())
        return lengths


@dataclass(frozen=True)
class RatioEstimate:
    """Compressed/raw byte ratio per tensor and per dtype; 1.0 means stored raw."""

    tensor_ratios: dict[Hashable, float]
    tensor_bytes: dict[Hashable, int]
    dtype_ratios: dict[torch.dtype, float]

    def block_ratio(self, keys: Iterable[Hashable]) -> float:
        """Byte-weighted ratio of tensors packed into one block."""
        keys = list(keys)
        total = sum(self.tensor_bytes[key] for key in keys)
        if total == 0:
            return 1.0
        return sum(self.tensor_ratios[key] * self.tensor_bytes[key] for key in keys) / total


@dataclass(frozen=True)
class _Chunk:
    owner: Hashable
    view: torch.Tensor
    start: int
    end: int

    @property
    def size(self) -> int:
        return self.end - self.start


def _bytes(tensor: torch.Tensor) -> torch.Tensor:
    flat = tensor.detach().reshape(-1)
    return (flat.contiguous() if flat.numel() else flat).view(torch.uint8)


def _sizes(chunks: Sequence[_Chunk], sizer: ChunkSizer, staging_bytes: int) -> list[int]:
    """Copy chunks into staging slots and size each; one staging block is reused throughout."""
    slots = max(1, min(len(chunks), staging_bytes // CHUNK_BYTES))
    on_stream = contextlib.nullcontext() if sizer.stream is None else torch.cuda.stream(sizer.stream)
    with on_stream:
        staging = torch.empty(slots * CHUNK_BYTES, dtype=torch.uint8, device=sizer.device)
    lengths: list[int] = []
    for first in range(0, len(chunks), slots):
        group = chunks[first : first + slots]
        with on_stream:
            for slot, chunk in enumerate(group):
                cursor = slot * CHUNK_BYTES
                staging[cursor : cursor + chunk.size].copy_(chunk.view[chunk.start : chunk.end], non_blocking=True)
        lengths.extend(sizer.sizes(staging, [ByteRange(slot * CHUNK_BYTES, c.size) for slot, c in enumerate(group)]))
    return lengths


def _owner_ratios(chunks: Sequence[_Chunk], lengths: Sequence[int]) -> dict[Hashable, float]:
    raw: dict[Hashable, int] = {}
    encoded: dict[Hashable, int] = {}
    for chunk, length in zip(chunks, lengths, strict=True):
        raw[chunk.owner] = raw.get(chunk.owner, 0) + chunk.size
        encoded[chunk.owner] = encoded.get(chunk.owner, 0) + length
    return {owner: min(1.0, encoded[owner] / raw[owner]) for owner in raw}


@dataclass(frozen=True)
class BlockRatios:
    """Exact ratios of each block's packed payload and of each tensor's own chunks."""

    block_ratios: dict[Hashable, float]
    tensor_ratios: dict[Hashable, float]


def _ratio(lengths: Sequence[int], raw: int) -> float:
    return min(1.0, sum(lengths) / raw) if raw else 1.0


def measure_blocks(
    blocks: Mapping[Key, Mapping[Key, torch.Tensor]],
    sizer: ChunkSizer,
    *,
    alignment: int = _DEFAULT_PACKED_TENSOR_ALIGNMENT_BYTES,
) -> BlockRatios:
    """Exact ratios from every chunk, copying each block to ``sizer.device`` once.

    Each block's tensors are packed into one device buffer, each at an ``alignment``-byte
    offset with zero padding, as allocation blocks pack them, then sized twice from it:
    in chunks cut at the packed offsets (the block's
    payload) and in chunks cut at each tensor's start (the tensor's own ratio). The buffer
    is reused and grows to the largest block.
    """
    on_stream = contextlib.nullcontext() if sizer.stream is None else torch.cuda.stream(sizer.stream)
    buffer = torch.empty(0, dtype=torch.uint8, device=sizer.device)
    block_ratios: dict[Hashable, float] = {}
    tensor_ratios: dict[Hashable, float] = {}
    for block, tensors in blocks.items():
        offsets: dict[Hashable, int] = {}
        total = 0
        for key, tensor in tensors.items():
            offsets[key] = total
            total = aligned(total + tensor.numel() * tensor.element_size(), alignment)
        if total == 0:
            block_ratios[block] = 1.0
            tensor_ratios.update(dict.fromkeys(tensors, 1.0))
            continue
        with on_stream:
            if buffer.numel() < total:
                del buffer
                buffer = torch.empty(total, dtype=torch.uint8, device=sizer.device)
            buffer[:total].zero_()
            for key, tensor in tensors.items():
                view = _bytes(tensor)
                buffer[offsets[key] : offsets[key] + view.numel()].copy_(view, non_blocking=True)
        packed = [ByteRange(start, min(CHUNK_BYTES, total - start)) for start in range(0, total, CHUNK_BYTES)]
        block_ratios[block] = _ratio(sizer.sizes(buffer, packed), total)
        owners: list[Hashable] = []
        ranges: list[ByteRange] = []
        for key, tensor in tensors.items():
            size = tensor.numel() * tensor.element_size()
            for start in range(0, size, CHUNK_BYTES):
                owners.append(key)
                ranges.append(ByteRange(offsets[key] + start, min(CHUNK_BYTES, size - start)))
        lengths: dict[Hashable, list[int]] = {key: [] for key in tensors}
        for owner, length in zip(owners, sizer.sizes(buffer, ranges) if ranges else [], strict=True):
            lengths[owner].append(length)
        for key, tensor in tensors.items():
            tensor_ratios[key] = _ratio(lengths[key], tensor.numel() * tensor.element_size())
    return BlockRatios(block_ratios, tensor_ratios)


def _weighted(ratios: Mapping[Hashable, float], sizes: Mapping[Hashable, int]) -> float:
    total = sum(sizes[key] for key in ratios)
    return sum(ratios[key] * sizes[key] for key in ratios) / total if total else 1.0


def layer_of(key: Hashable) -> int | None:
    """Layer index of a ``...layers.<index>.`` tensor name; ``None`` for other keys."""
    match = re.search(r"(?:^|\.)layers\.(\d+)\.", key) if isinstance(key, str) else None
    return int(match.group(1)) if match else None


def _group_chunks(keys: Sequence[Hashable], views: Mapping[Hashable, torch.Tensor], limit: int) -> list[_Chunk]:
    """Up to ``limit`` chunks at positions spread over ``keys`` packed in order, each in the tensor it falls in."""
    offsets = [0]
    for key in keys:
        offsets.append(offsets[-1] + views[key].numel())
    total = offsets[-1]
    chosen: dict[tuple[int, int], None] = {}
    for position in (index * total // limit for index in range(limit)) if total else ():
        part = bisect.bisect_right(offsets, position) - 1
        chosen[part, (position - offsets[part]) // CHUNK_BYTES] = None
    chunks = []
    for part, index in chosen:
        view = views[keys[part]]
        start = index * CHUNK_BYTES
        chunks.append(_Chunk(keys[part], view, start, min(view.numel(), start + CHUNK_BYTES)))
    return chunks


def sample_ratios(
    tensors: Mapping[Key, torch.Tensor],
    sizer: ChunkSizer,
    *,
    chunks_per_group: int = 1024,
    group: Callable[[Hashable], Hashable] | None = layer_of,
    staging_bytes: int = DEFAULT_STAGING_BYTES,
) -> RatioEstimate:
    """Per-tensor ratios from ``chunks_per_group`` chunks spread over each group's bytes, in one pass.

    Tensors are grouped by ``group(key)``, by default the layer of the tensor's name, and
    packed in order. Positions spaced evenly over the packed bytes each select the 1 MiB
    chunk of the tensor they fall in, so tensors are sampled in proportion to their size
    and any subset of a group can be priced through :meth:`RatioEstimate.block_ratio`.
    A tensor without samples takes the ratio of its group's tensors of the same dtype,
    else its dtype's, else raw (1.0).
    """
    if chunks_per_group < 1:
        raise ValueError(f"chunks_per_group must be positive, got {chunks_per_group}")
    views = {key: _bytes(tensor) for key, tensor in tensors.items()}
    sizes = {key: view.numel() for key, view in views.items()}
    groups: dict[Hashable, list[Hashable]] = {}
    for key in tensors:
        groups.setdefault(None if group is None else group(key), []).append(key)
    chunks = [chunk for keys in groups.values() for chunk in _group_chunks(keys, views, chunks_per_group)]
    sampled = _owner_ratios(chunks, _sizes(chunks, sizer, staging_bytes)) if chunks else {}
    by_dtype: dict[torch.dtype, list[Hashable]] = {}
    for key, tensor in tensors.items():
        by_dtype.setdefault(tensor.dtype, []).append(key)
    dtype_fallback = {
        dtype: _weighted({key: sampled[key] for key in keys if key in sampled}, sizes)
        for dtype, keys in by_dtype.items()
    }
    ratios: dict[Hashable, float] = {}
    for keys in groups.values():
        for dtype in {tensors[key].dtype for key in keys}:
            same = [key for key in keys if tensors[key].dtype == dtype]
            measured = {key: sampled[key] for key in same if key in sampled}
            fallback = _weighted(measured, sizes) if measured else dtype_fallback[dtype]
            ratios.update({key: sampled.get(key, fallback) for key in same})
    dtype_ratios = {dtype: _weighted({key: ratios[key] for key in keys}, sizes) for dtype, keys in by_dtype.items()}
    return RatioEstimate(ratios, sizes, dtype_ratios)
