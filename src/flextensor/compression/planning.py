# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Startup inputs for CPU-ANS planning, measured on the GPU: decode cost and weight ratios."""

from __future__ import annotations

import logging
import math
import time
from collections.abc import (  # noqa: TC003 - beartype checks runtime annotations.
    Hashable,
    Iterable,
    Mapping,
    Sequence,
)
from dataclasses import dataclass, field
from functools import partial

import torch

from flextensor.compression.codec import (
    CHUNK_BYTES,
    ENCODE_BATCH_BYTES,
    Decoder,
    aligned,
    encode_block,
    pinned_allocation_bytes,
    validate_capacity,
)
from flextensor.compression.cost_model import AnsCostModel, DecodeModel, fit_decode_model
from flextensor.compression.nvcomp_ans import AnsLibrary
from flextensor.compression.payload import finalize_payload, host_allocation_bytes
from flextensor.compression.ratio_estimator import (
    BlockRatios,
    Key,
    NvcompChunkSizer,
    RatioEstimate,
    measure_blocks,
    sample_ratios,
)
from flextensor.compression.runtime import AnsMemoryError, _trim_pinned_cache, admit_host, measure
from flextensor.core.transfer import synchronize_transfer_stream
from flextensor.gpu_budget import CUDAMemorySnapshot
from flextensor.host_pinning import HostPinner  # noqa: TC001 - beartype checks runtime annotations.
from flextensor.memory_transfer_interpolator import MemoryTransferInterpolator  # noqa: TC001
from flextensor.strategy.cpu_ans import AnsBlockPlan, AnsStrategyResult, plan_blocks, verify_plan

LOGGER = logging.getLogger(__name__)
SKIP_PLANNING_HINT = "Set cpu_ans_planning=False or FT_CPU_ANS_PLANNING=0 to skip planning calibration."

_MIB = 1 << 20
CALIBRATION_SIZES = tuple(_MIB << shift for shift in range(9))
"""Decode calibration blocks, 1 to 256 MiB: well past the decode knee, typically tens of MiB."""


def _no_admission(_size: int) -> None:
    """Calibration runs before any loader exists; an out-of-memory error aborts planning instead."""


def _pinned_copy(payload: torch.Tensor) -> torch.Tensor:
    """Keep SHM's existing calibration policy; its published shared mappings are unchanged."""
    admit_host(pinned_allocation_bytes(payload.numel()))
    return torch.empty(payload.numel(), dtype=torch.uint8, device="cpu", pin_memory=True).copy_(payload)


def weight_sample(tensors: Sequence[torch.Tensor], size_bytes: int) -> torch.Tensor:
    """``size_bytes`` of the tensors' bytes in one CPU byte vector, repeating them if the model is smaller."""
    sample = torch.empty(size_bytes, dtype=torch.uint8, device="cpu")
    filled = 0
    while filled < size_bytes:
        before = filled
        for tensor in tensors:
            flat = tensor.detach().reshape(-1).view(torch.uint8)
            count = min(flat.numel(), size_bytes - filled)
            sample[filled : filled + count].copy_(flat[:count])
            filled += count
            if filled == size_bytes:
                break
        if filled == before:
            raise ValueError("decode calibration needs non-empty weights")
    return sample


@dataclass
class _CalibrationResources:
    """Own one calibration's partial allocations until its stream can be quiesced."""

    host_pinner: HostPinner
    stream: torch.cuda.Stream
    source: torch.Tensor | None
    payloads: list[torch.Tensor] = field(default_factory=list)
    decoder: Decoder | None = None
    output: torch.Tensor | None = None
    encode_owners: list[object] = field(default_factory=list)

    def close(self) -> None:
        synchronize_transfer_stream(self.stream)
        if self.decoder is not None:
            self.decoder.close()
            self.decoder = None
        while self.payloads:
            self.host_pinner.release_registered(self.payloads[-1])
            self.payloads.pop()
        self.encode_owners.clear()
        self.source = self.output = None


class CalibrationCleanupError(RuntimeError):
    """Calibration cannot fall back while resources still await safe cleanup."""

    def __init__(self, resources: _CalibrationResources) -> None:
        super().__init__("CPU-ANS calibration cleanup incomplete; retry cleanup before reusing the manager")
        self.resources = resources

    def close(self) -> None:
        """Retry synchronization and release only this calibration's payload registrations."""
        self.resources.close()


def _retrieval(
    source: torch.Tensor,
    library: AnsLibrary,
    stream: torch.cuda.Stream,
    capacity: int,
    *,
    host_pinner: HostPinner,
    use_shm: bool = False,
) -> tuple[float, int] | None:
    """Eager ANS retrieval ms of ``source`` and its payload bytes; ``None`` if it does not compress."""
    resources = _CalibrationResources(host_pinner, stream, source)
    pin_payload = (
        _pinned_copy
        if use_shm
        else partial(finalize_payload, host_pinner=host_pinner, admit_host=admit_host, own=resources.payloads.append)
    )
    try:
        block = encode_block(source, library, stream, capacity, _no_admission, admit_host, pin_payload=pin_payload)
        if block is None:
            return None
        if use_shm:
            resources.payloads.append(block.payload)
        with torch.cuda.device(stream.device):
            resources.output = torch.empty(source.numel(), dtype=torch.uint8, device=stream.device)
        resources.decoder = Decoder(
            library, stream, {"calibration": (block, resources.output)}, capacity, _no_admission
        )
        measured = measure(partial(resources.decoder.enqueue, "calibration"), stream)
        resources.decoder.check()
        return measured, block.payload.numel()
    except BaseException as error:
        # Constructors and encoding retain partial asynchronous owners on the original error.
        resources.decoder = getattr(error, "_ans_decoder_owner", resources.decoder)
        resources.encode_owners = getattr(error, "_ans_encode_owners", [])
        raise
    finally:
        try:
            resources.close()
        except BaseException as error:
            raise CalibrationCleanupError(resources) from error


def _encode_staging_bytes(library: AnsLibrary, stream: torch.cuda.Stream, capacity: int) -> int:
    """Largest reused pinned encoder staging allocation, including PyTorch bucket rounding."""
    with torch.cuda.device(stream.device):
        stride = validate_capacity(library, capacity, stream=stream.cuda_stream)
        chunks = min(ENCODE_BATCH_BYTES // CHUNK_BYTES, capacity // stride)
        requirements = library.requirements(chunks, CHUNK_BYTES, stream=stream.cuda_stream)
    output_stride = aligned(
        requirements.max_output_chunk_bytes,
        max(requirements.encode_alignment.output, requirements.decode_alignment.input),
    )
    return pinned_allocation_bytes(chunks * output_stride)


def _fits(size: int, capacity: int, device: torch.device, staging_bytes: int, *, use_shm: bool = False) -> bool:
    """Room for sample, temporary and final payloads, and bounded codec scratch; assume payload < raw."""
    if CUDAMemorySnapshot.capture(device).available_bytes < size + capacity + (256 << 20):
        return False
    final_bytes = pinned_allocation_bytes(size) if use_shm else host_allocation_bytes(size)
    try:
        admit_host(2 * host_allocation_bytes(size) + final_bytes + staging_bytes)
    except AnsMemoryError:
        return False
    return True


def _calibration_source(
    weights: Sequence[torch.Tensor],
    size: int,
    capacity: int,
    device: torch.device,
    staging_bytes: int,
    *,
    use_shm: bool,
) -> torch.Tensor:
    if not _fits(size, capacity, device, staging_bytes, use_shm=use_shm):
        raise AnsMemoryError("CPU-ANS decode calibration needs room for the sample, two payloads and codec scratch")
    return weight_sample(weights, size)


def calibrate_decode(
    weights: Sequence[torch.Tensor],
    transfer: MemoryTransferInterpolator,
    library: AnsLibrary,
    stream: torch.cuda.Stream,
    capacity: int,
    max_bytes: int = CALIBRATION_SIZES[-1],
    sizes: Iterable[int] = CALIBRATION_SIZES,
    passes: int = 2,
    *,
    host_pinner: HostPinner,
    use_shm: bool = False,
) -> DecodeModel:
    """Fit decode time of blocks of ``weights``: eager ANS retrieval minus the curve's payload upload.

    Each of ``sizes`` keeps its fastest of ``passes`` measurements: a small block measured
    after heavier GPU work sometimes takes about 1 ms longer in every replay. Past them the
    size doubles up to ``max_bytes``, the largest planned block, as GPU and host memory
    allow, measured once: blocks that large dwarf that noise. Measuring the planned sizes
    keeps transfer-curve noise at 256 MiB from being extrapolated to multi-GiB blocks.
    """
    sizes = sorted(sizes)
    staging_bytes = _encode_staging_bytes(library, stream, capacity)
    source = _calibration_source(weights, sizes[-1], capacity, stream.device, staging_bytes, use_shm=use_shm)
    retrievals: dict[int, tuple[float, int]] = {}
    for attempt in range(passes):
        for size in sizes:
            LOGGER.info(
                "CPU-ANS decode calibration device=%s pass=%d/%d size=%d", stream.device, attempt + 1, passes, size
            )
            result = _retrieval(source[:size], library, stream, capacity, host_pinner=host_pinner, use_shm=use_shm)
            if result is not None and result[0] < retrievals.get(size, (math.inf, 0))[0]:
                retrievals[size] = result

    def decode_ms() -> dict[int, float]:
        # The profiled curve can exceed an eager upload of small payloads; decode is then unmeasurable.
        return {
            size: max(0.0, retrieval_ms - transfer.bytes_to_duration(payload))
            for size, (retrieval_ms, payload) in retrievals.items()
        }

    size, extended = sizes[-1], False
    # Measured up to the largest planned block, not stopped for lack of memory.
    covers_largest_block = size >= max_bytes
    while not covers_largest_block:
        size = min(2 * size, max_bytes)
        if not _fits(size, capacity, stream.device, staging_bytes, use_shm=use_shm):
            break
        del source
        source, extended = weight_sample(weights, size), True
        LOGGER.info("CPU-ANS decode calibration device=%s extended_size=%d", stream.device, size)
        result = _retrieval(source, library, stream, capacity, host_pinner=host_pinner, use_shm=use_shm)
        if result is not None:
            retrievals[size] = result
        covers_largest_block = size == max_bytes
    del source
    if extended:
        _trim_pinned_cache()  # Encoder staging still uses PyTorch's pinned cache; SHM calibration does too.
    measurements = decode_ms()
    for size, (retrieval_ms, payload) in sorted(retrievals.items()):
        LOGGER.info(
            "CPU-ANS decode calibration size=%d payload=%d ans_ms=%.4f decode_ms=%.4f",
            size,
            payload,
            retrieval_ms,
            measurements[size],
        )
    return fit_decode_model(measurements, covers_largest_block=covers_largest_block)


@dataclass(frozen=True)
class PlanningInputs:
    decode: DecodeModel
    ratios: RatioEstimate


def measure_planning_inputs(
    tensors: Mapping[Key, torch.Tensor],
    layers: Mapping[Key, Hashable],
    transfer: MemoryTransferInterpolator,
    device: torch.device,
    capacity: int,
    *,
    host_pinner: HostPinner,
    use_shm: bool = False,
) -> PlanningInputs:
    """Calibrate decode on the largest weights and sample every weight's ratio per layer, on ``device``.

    ``layers`` maps each tensor key to its layer, the group whose bytes ratio sampling spreads over.
    """
    if host_pinner.registry is None:
        raise ValueError("CPU-ANS planning requires pinned_memory_mode='host_register' with a host pin registry")
    library = AnsLibrary()
    stream = torch.cuda.Stream(device)
    start = time.perf_counter()
    largest = sorted(tensors.values(), key=lambda tensor: tensor.numel() * tensor.element_size(), reverse=True)
    group_bytes: dict[Hashable, int] = {}
    for key, tensor in tensors.items():
        group_bytes[layers[key]] = group_bytes.get(layers[key], 0) + tensor.numel() * tensor.element_size()
    decode = calibrate_decode(
        largest,
        transfer,
        library,
        stream,
        capacity,
        max(group_bytes.values(), default=0),
        host_pinner=host_pinner,
        use_shm=use_shm,
    )
    calibrated = time.perf_counter()
    ratios = sample_ratios(tensors, NvcompChunkSizer(library, stream), group=layers.__getitem__)
    LOGGER.info(
        "CPU-ANS planning inputs: decode %s in %.2f s; %d tensor ratios in %.2f s",
        decode,
        calibrated - start,
        len(ratios.tensor_ratios),
        time.perf_counter() - calibrated,
    )
    return PlanningInputs(decode, ratios)


def plan_packed_blocks(
    blocks: Mapping[str, torch.Tensor],
    transfer: MemoryTransferInterpolator,
    device: torch.device,
    capacity: int,
    *,
    host_pinner: HostPinner,
    use_shm: bool = False,
    verify: bool = False,
) -> dict[str, AnsBlockPlan]:
    """Plan ANS or raw for blocks already packed, e.g. restored from a profile, from their own bytes.

    Each block is one sampling group, so its ratio comes from chunks spread over its packed
    bytes, padding included, as the runtime encodes it. ``verify`` re-prices the plan at each
    block's exact ratio and logs the check, as ``cpu_ans_verify_plan`` does for a computed plan.
    """
    inputs = measure_planning_inputs(
        blocks,
        {label: label for label in blocks},
        transfer,
        device,
        capacity,
        host_pinner=host_pinner,
        use_shm=use_shm,
    )
    sizes = {label: block.numel() * block.element_size() for label, block in blocks.items()}
    total = sum(sizes.values())
    if total == 0:
        return {}
    ratios = {label: inputs.ratios.tensor_ratios[label] for label in sizes}
    model_ratio = sum(ratios[label] * size for label, size in sizes.items()) / total
    cost = AnsCostModel(transfer, inputs.decode, model_ratio)
    plans = plan_blocks(cost, sizes, ratios)
    if verify:
        exact = measure_plan_ratios({label: {label: block} for label, block in blocks.items()}, device)
        verify_plan(AnsStrategyResult(strategy_map={}, cost=cost, ans_plan=plans), exact)
    return plans


def measure_plan_ratios(blocks: Mapping[str, Mapping[Key, torch.Tensor]], device: torch.device) -> BlockRatios:
    """Exact ratio of every planned block, for :func:`flextensor.strategy.cpu_ans.verify_plan`."""
    start = time.perf_counter()
    exact = measure_blocks(blocks, NvcompChunkSizer(AnsLibrary(), torch.cuda.Stream(device)))
    LOGGER.info("CPU-ANS exact ratios of %d blocks in %.2f s", len(exact.block_ratios), time.perf_counter() - start)
    return exact
