# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Representation ownership underneath the existing raw block controllers."""

from __future__ import annotations

import hashlib
import logging
import math
import shutil
from collections import Counter
from collections.abc import Callable, Mapping  # noqa: TC003
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from statistics import median
from typing import Any

import psutil
import torch

from flextensor.compression.codec import (
    ADMISSION_SLACK_BYTES,
    AnsMetadata,
    DecodeFootprint,
    Decoder,
    EncodedBlock,
    byte_equal,
    encode_block,
    validate_capacity,
)
from flextensor.compression.nvcomp_ans import AnsLibrary
from flextensor.compression.payload import finalize_payload
from flextensor.core.transfer import synchronize_transfer_stream
from flextensor.gpu_budget import CUDAMemorySnapshot
from flextensor.host_pinning import HostPinner  # noqa: TC001 - beartype checks the attribute annotation.
from flextensor.shm import FlexibleSharedMemory

LOGGER = logging.getLogger(__name__)
# Smallest restore staging: holds the largest encoded chunk, which can exceed CHUNK_BYTES.
RESTORE_MIN_STAGING_BYTES = 2 << 20


class AnsMemoryError(ValueError):
    """Candidate resource admission failed; raw remains a valid alternative."""


_CGROUP_V2 = ("memory.max", "memory.current", "inactive_file")
_CGROUP_V1 = ("memory.limit_in_bytes", "memory.usage_in_bytes", "total_inactive_file")


def _cgroup_memory_paths(proc_cgroup: Path, mount: Path) -> list[tuple[Path, str, tuple[str, str, str]]]:
    candidates = []
    try:
        for line in proc_cgroup.read_text().splitlines():
            _hierarchy, controllers, relative = line.split(":", 2)
            if controllers == "":
                candidates.append((mount, relative, _CGROUP_V2))
            elif "memory" in controllers.split(","):
                candidates.append((mount / "memory", relative, _CGROUP_V1))
    except (OSError, ValueError):
        candidates = []
    return candidates or [(mount, "/", _CGROUP_V2), (mount / "memory", "/", _CGROUP_V1)]


def _cgroup_inactive_file(path: Path, key: str) -> int:
    """Estimate reclaimable cache; unavailable statistics must not discard a valid limit."""
    try:
        for line in (path / "memory.stat").read_text().splitlines():
            fields = line.split()
            if fields and fields[0] == key:
                return max(0, int(fields[1])) if len(fields) == 2 else 0
    except (OSError, ValueError):
        pass
    return 0


def _cgroup_available(
    proc_cgroup: Path = Path("/proc/self/cgroup"), mount: Path = Path("/sys/fs/cgroup")
) -> int | None:
    """Estimate headroom after inactive-file reclamation across this process's cgroup and ancestors.

    Without a private cgroup namespace the mount root is the host root, which has
    no limit files; nested Slurm/systemd limits live only on the process path.
    """
    available: int | None = None
    for root, relative, (limit_name, used_name, inactive_key) in _cgroup_memory_paths(proc_cgroup, mount):
        path = root / relative.lstrip("/")
        while True:
            try:
                limit = (path / limit_name).read_text().strip()
                if limit != "max":
                    usage = max(0, int((path / used_name).read_text()))
                    # Counters are sampled separately: never reclaim more than current usage.
                    reclaimable = min(usage, _cgroup_inactive_file(path, inactive_key))
                    remaining = max(0, int(limit) - (usage - reclaimable))
                    available = remaining if available is None else min(available, remaining)
            except (OSError, ValueError):
                pass
            if path == root or root not in path.parents:
                break
            path = path.parent
    return available


def admit_host(size: int) -> None:
    available = int(psutil.virtual_memory().available)
    cgroup_available = _cgroup_available()
    if cgroup_available is not None:
        available = min(available, cgroup_available)
    if size < 0 or size > available:
        raise AnsMemoryError(f"CPU-ANS requires {size} new host bytes; available={available}")


def _trim_pinned_cache() -> None:
    """Release retired PyTorch pinned blocks once at the creator's safe handoff.

    This process-wide cache operation releases only inactive allocations. It
    must never run in the inference path or change the global allocator policy.
    """
    empty_cache = getattr(torch._C, "_host_emptyCache", None)  # noqa: SLF001 - no public host-cache API.
    if callable(empty_cache):
        empty_cache()
    else:
        LOGGER.warning(
            "CPU-ANS cannot release retired PyTorch pinned-cache blocks on this build; "
            "locked host memory may exceed the live payload size"
        )


def is_winner(raw_bytes: int, encoded_bytes: int, raw_ms: float, ans_ms: float) -> bool:
    """Both independently measured metrics must strictly improve; ties stay raw."""
    return 0 < encoded_bytes < raw_bytes and math.isfinite(raw_ms) and math.isfinite(ans_ms) and 0 < ans_ms < raw_ms


def measure(
    operation: Callable[[], None], stream: torch.cuda.Stream, *, prepare: Callable[[], None] | None = None
) -> float:
    """Median eager time of ``operation`` on ``stream``; ``prepare`` is enqueued untimed before each run.

    Calibration never captures a CUDA graph: while a capture is underway, CUDA work
    on other threads, such as another manager's device synchronization, fails.
    """
    try:
        with torch.cuda.device(stream.device), torch.cuda.stream(stream):
            for _ in range(3):
                if prepare is not None:
                    prepare()
                operation()
            synchronize_transfer_stream(stream)
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            samples = []
            for _ in range(7):
                if prepare is not None:
                    prepare()
                start.record(stream)
                operation()
                end.record(stream)
                synchronize_transfer_stream(stream)
                samples.append(start.elapsed_time(end))
        return float(median(samples))
    finally:
        synchronize_transfer_stream(stream)


@dataclass(frozen=True)
class TensorLayout:
    offset: int
    dtype: torch.dtype
    shape: tuple[int, ...]
    stride: tuple[int, ...]

    def view(self, raw: torch.Tensor) -> torch.Tensor:
        result = torch.empty(0, dtype=self.dtype, device=raw.device)
        result.set_(
            raw.untyped_storage(),
            (raw.storage_offset() + self.offset) // result.element_size(),
            self.shape,
            self.stride,
        )
        return result


class CpuAnsTransfer:
    """Own one selected payload per block without owning a planner or scheduler.

    The controller supplies its already-packed CPU blocks and unchanged GPU views.
    Construction/teardown happens outside capture; inference only enqueues prebound
    copies and native batches on the loader's existing transfer stream.
    """

    def __init__(
        self,
        controller: Any,
        capacity: int,
        gpu_headroom: int | None,
        *,
        follower: bool = False,
        descriptors: dict[str, dict[str, Any]] | None = None,
        future_resident_bytes: int = 0,
        plan: Mapping[str, bool] | None = None,
    ) -> None:
        """``plan`` fixes ANS (``True``) or raw (``False``) per label; unplanned labels are timed."""
        if controller.host_pinner.registry is None:
            raise ValueError("CPU-ANS requires pinned_memory_mode='host_register' with a host pin registry")
        self.controller = controller
        self.capacity = capacity
        self.gpu_headroom = gpu_headroom
        self.future_resident_bytes = future_resident_bytes
        self.follower = follower
        self.descriptors = descriptors or {}
        self.plan = dict(plan or {})
        if follower and any(item["buffer_bytes"] != capacity for item in self.descriptors.values()):
            raise ValueError("CPU-ANS SHM requires the creator's ans_buffer_bytes")
        self.blocks: dict[str, EncodedBlock] = {}
        # Selected blocks whose raw copy is already gone; their payload is the only CPU source.
        self._retired: set[str] = set()
        self._footprint = DecodeFootprint()
        # Own partial/rejected allocations too, so failed sync/unregister can
        # retry without freeing a still-registered or in-flight source buffer.
        self._private_payloads: dict[str, torch.Tensor] = {}
        self._payload_pinner: HostPinner = controller.host_pinner
        self.segments: dict[str, FlexibleSharedMemory] = {}
        self.decoder: Decoder | None = None
        self.stream: torch.cuda.Stream | None = None
        self.library: AnsLibrary | None = None
        self.base_gpu_bytes = 0
        self.prepared = False
        self._rejections: Counter[str] = Counter()
        self._output_claim_depth = 0
        self.layouts: dict[str, tuple[TensorLayout, ...]] = {}
        self._slot_bytes = controller.get_gpu_memory_bytes()
        self._refresh_layouts()

    def _refresh_layouts(self) -> None:
        """Deferred pools provide physical outputs only when their storage is allocated."""
        for label, views in self.controller.label_to_tensor_views_map.items():
            output = self.controller.gpu_block_view_map[label]
            self.layouts[label] = tuple(
                TensorLayout(
                    view.storage_offset() * view.element_size() - output.storage_offset(),
                    view.dtype,
                    tuple(view.shape),
                    tuple(view.stride()),
                )
                for view in views
            )

    def _raw(self, label: str) -> torch.Tensor:
        block = self.controller.block_map_cpu[label]
        return block if isinstance(block, torch.Tensor) else block._require_block()  # noqa: SLF001

    def _spare_gpu_bytes(self) -> tuple[int, int, int]:
        """New codec GPU bytes admissible now, after slack; also live codec and available bytes."""
        if self.stream is None:
            raise RuntimeError("ANS transfer stream is not initialized")
        memory = CUDAMemorySnapshot.capture(self.stream.device)
        live = max(0, memory.allocated_bytes - self.base_gpu_bytes)
        available = max(0, memory.available_bytes - self.future_resident_bytes)
        spare = available if self.gpu_headroom is None else min(available, self.gpu_headroom - live)
        return spare - ADMISSION_SLACK_BYTES, live, available

    def _admit_gpu(self, size: int) -> None:
        spare, live, available = self._spare_gpu_bytes()
        if size > spare:
            raise AnsMemoryError(
                f"CPU-ANS GPU admission: new={size + ADMISSION_SLACK_BYTES}, live_codec={live}, "
                f"headroom={self.gpu_headroom}, available_after_residents={available}"
            )

    def _pin_payload(self, label: str, payload: torch.Tensor) -> torch.Tensor:
        """Own final raw-policy backing before copying; leave SHM creator calibration unchanged."""
        if label in self._private_payloads:
            raise RuntimeError(f"CPU-ANS already owns a private payload for {label}")
        if getattr(self.controller, "use_shm", False):
            # SHM publication still uses shared mappings, not the private raw allocator.
            self._private_payloads[label] = payload
            self._private_payloads[label] = self._payload_pinner.pin(payload)
            return self._private_payloads[label]
        return finalize_payload(
            payload, self._payload_pinner, admit_host, partial(self._private_payloads.__setitem__, label)
        )

    def _release_payload(self, label: str) -> None:
        """Retire private backing after the caller has quiesced all transfers."""
        payload = self._private_payloads.get(label)
        if payload is not None:
            self._payload_pinner.release_registered(payload)
            del self._private_payloads[label]

    def release_restored(self, label: str) -> None:
        """Free a block's private payload once construction recovery has restored its tensors.

        Call only after :meth:`synchronize`. Shared-memory payloads stay until :meth:`close`.
        """
        if label not in self._private_payloads:
            return
        # A failed unregister raises here and leaves the payload owned for close() to retry.
        self._release_payload(label)
        if self.decoder is not None:
            self.decoder.discard(label)
        self.blocks.pop(label, None)
        self._retired.discard(label)

    def _candidate(self, label: str) -> EncodedBlock | None:
        if self.library is None or self.stream is None:
            raise RuntimeError("ANS codec is not initialized")
        planned = self.plan.get(label)
        if planned is False:
            self._rejections["plan"] += 1
            LOGGER.info("CPU-ANS block=%s decision=raw reason=plan", label)
            return None
        source, output = self._raw(label), self.controller.gpu_block_view_map[label]
        candidate = encode_block(
            source,
            self.library,
            self.stream,
            self.capacity,
            self._admit_gpu,
            admit_host,
            pin_payload=partial(self._pin_payload, label),
        )
        if candidate is None:
            self._rejections["not-smaller"] += 1
            LOGGER.info("CPU-ANS block=%s decision=raw reason=not-smaller", label)
            return None
        trial = Decoder(self.library, self.stream, {label: (candidate, output)}, self.capacity, self._admit_gpu)
        try:
            # Verify against the exact raw block, including all packing padding.
            if not trial.verify(label, source):
                raise RuntimeError(f"CPU-ANS byte-exact verification failed for {label}")
            if planned:
                LOGGER.info("CPU-ANS block=%s decision=ans reason=plan", label)
                return candidate
            raw_ms = measure(lambda: output.copy_(source, non_blocking=True), self.stream)
            ans_ms = measure(lambda: trial.enqueue(label), self.stream)
            trial.check()
            wins = is_winner(source.numel(), candidate.payload.numel(), raw_ms, ans_ms)
            LOGGER.info(
                "CPU-ANS device=%s block=%s raw_bytes=%d ans_bytes=%d batches=%d raw_ms=%.6f ans_ms=%.6f",
                self.stream.device,
                label,
                source.numel(),
                candidate.payload.numel(),
                len(trial.groups[label]),
                raw_ms,
                ans_ms,
            )
            if wins:
                LOGGER.info("CPU-ANS block=%s decision=ans", label)
                return candidate
            reason = (
                "not-faster"
                if math.isfinite(raw_ms) and math.isfinite(ans_ms) and raw_ms > 0 and ans_ms > 0
                else "invalid-timing"
            )
            self._rejections[reason] += 1
            LOGGER.info("CPU-ANS block=%s decision=raw reason=%s", label, reason)
            return None
        finally:
            trial.close()

    def _segment(self, label: str, size: int, *, compressed: bool) -> torch.Tensor:
        block = self.controller.block_map_cpu[label]
        if not self.follower:
            admit_host(size)
            if size > shutil.disk_usage("/dev/shm").free:  # noqa: S108 - POSIX SHM capacity, not a temporary file.
                raise AnsMemoryError(f"CPU-ANS shared payload requires {size} bytes in /dev/shm")
        name = block.shm_block_name + ("_ans1" if compressed else "")
        segment = FlexibleSharedMemory(
            name=name,
            shm_size=0 if self.follower else size,
            pinned_memory=True,
            lock_class=block.lock_class,
            lock_acquire_timeout=max(5.0, size / (1 << 30)),
            device=self.controller.host_pinner.device,
            _owner=block.shm_owner,
        )
        self.segments[label] = segment
        if segment.shm_creator == self.follower or segment.block is None or segment.block.size != size:
            raise ValueError(f"CPU-ANS shared payload role/size mismatch for {label}")
        return torch.frombuffer(segment.block.buf, dtype=torch.uint8, count=size)

    def _attach(self) -> None:
        for label, descriptor in self.descriptors.items():
            metadata = AnsMetadata.from_dict(descriptor["metadata"])
            if metadata.original_bytes != self._raw(label).numel():
                raise ValueError(f"CPU-ANS original size differs from raw layout for {label}")
            payload = self._segment(label, metadata.payload_bytes, compressed=True)
            if hashlib.sha256(payload.numpy()).hexdigest() != descriptor["sha256"]:
                raise ValueError(f"CPU-ANS shared payload checksum mismatch for {label}")
            self.blocks[label] = EncodedBlock(payload, metadata)

    def _unpin(self, raw: torch.Tensor) -> None:
        self.controller.host_pinner.release_registered(raw)

    def _publish(self) -> None:
        for label in self.layouts:
            block = self.controller.block_map_cpu[label]
            candidate = self.blocks.get(label)
            source = candidate.payload if candidate is not None else self._raw(label)
            payload = self._segment(label, source.numel(), compressed=candidate is not None)
            payload.copy_(source)
            if not byte_equal(source, payload):
                raise RuntimeError(f"CPU-ANS shared publication failed verification for {label}")
            if candidate is not None:
                self._release_payload(label)  # prepare() closed the private decoder before publication.
                candidate.payload = payload
            else:
                self._unpin(source)
                block.block = payload
                block.views = [layout.view(payload) for layout in self.layouts[label]]
                block.shm_block = self.segments.pop(label)

    def _calibrate(self) -> None:
        for index, label in enumerate(self.layouts):
            LOGGER.info(
                "CPU-ANS calibration device=%s block=%s progress=%d/%d",
                self.controller.device_gpu,
                label,
                index + 1,
                len(self.layouts),
            )
            try:
                candidate = self._candidate(label)
            except AnsMemoryError as error:
                self._rejections["memory"] += 1
                LOGGER.info("CPU-ANS block=%s decision=raw reason=memory detail=%s", label, error)
                candidate = None
            if candidate is not None and self._admit_combined(label, candidate):
                self.blocks[label] = candidate
                self._retire(label)
            else:
                # An admission error can leave a partially bound decoder/upload.
                # A failed synchronization must keep the payload registered.
                self.synchronize()
                self._release_payload(label)

    def _admit_combined(self, label: str, candidate: EncodedBlock) -> bool:
        """Admit the shared decoder with ``candidate`` now: its raw copy is retired right after."""
        if self.library is None or self.stream is None:
            raise RuntimeError("ANS codec is not initialized")
        with torch.cuda.device(self.stream.device):
            candidate_footprint = DecodeFootprint.of(
                self.library, candidate.metadata, self.capacity, stream=self.stream.cuda_stream
            )
        footprint = self._footprint | candidate_footprint
        try:
            self._admit_gpu(footprint.gpu_bytes)
        except AnsMemoryError as error:
            self._rejections["memory"] += 1
            LOGGER.info("CPU-ANS block=%s decision=raw reason=combined-memory detail=%s", label, error)
            return False
        self._footprint = footprint
        return True

    def _bind_selected(self) -> None:
        if self.library is None or self.stream is None:
            raise RuntimeError("ANS codec is not initialized")
        self.decoder = Decoder(
            self.library,
            self.stream,
            {label: (block, self.controller.gpu_block_view_map[label]) for label, block in self.blocks.items()},
            self.capacity,
            self._admit_gpu,
        )

    def _admit_selected(self) -> None:
        # Include all descriptors in the shared arenas; fallback never replans.
        while self.blocks:
            try:
                self._bind_selected()
                return
            except AnsMemoryError:
                if self.follower:
                    raise
                self.synchronize()
                label = next(reversed(self.blocks))
                if label in self._retired:
                    self._rehydrate(label)
                self._release_payload(label)
                del self.blocks[label]
                self._rejections["memory"] += 1
                LOGGER.info("CPU-ANS block=%s decision=raw reason=combined-memory", label)

    def prepare(self, stream: torch.cuda.Stream, *, slots_ready: bool) -> None:
        """Prepare only after the caller confirms that the output slots exist."""
        if self.prepared:
            return
        self.stream = stream
        if not slots_ready:
            LOGGER.info("CPU-ANS preparation deferred until shared GPU pool allocation")
            return
        with self._output_claim():
            self._refresh_layouts()
            if self.gpu_headroom is not None:
                slot_bytes = self.controller.get_gpu_memory_bytes()
                self.gpu_headroom -= slot_bytes - self._slot_bytes
                self._slot_bytes = slot_bytes
            self._prepare(stream)
        # Leaving the output claim can still fail synchronization; report only a complete handoff.
        self.prepared = True
        LOGGER.info(
            "CPU-ANS ready device=%s compressed_blocks=%d/%d raw_bytes=%d compressed_bytes=%d codec_gpu_bytes=%d",
            stream.device,
            len(self.blocks),
            len(self.layouts),
            sum(block.metadata.original_bytes for block in self.blocks.values()),
            sum(block.payload.numel() for block in self.blocks.values()),
            self.gpu_bytes,
        )
        if not self.follower and self.layouts and not self.blocks:
            LOGGER.warning(
                "CPU-ANS selected no compressed blocks device=%s compressed_blocks=0/%d "
                "not-smaller=%d not-faster=%d invalid-timing=%d memory=%d plan=%d; continuing raw offloading. "
                "Set cpu_ans_enabled=False or FT_CPU_ANS_ENABLED=false to skip calibration on future loader builds. "
                "Enable INFO logging for flextensor.compression for per-block details.",
                stream.device,
                len(self.layouts),
                self._rejections["not-smaller"],
                self._rejections["not-faster"],
                self._rejections["invalid-timing"],
                self._rejections["memory"],
                self._rejections["plan"],
            )

    @contextmanager
    def _output_claim(self) -> Any:
        """Calibration and CPU restoration also write slots, outside inference leases."""
        pool = getattr(self.controller, "shared_gpu_blocks", None)
        if pool is None or self._output_claim_depth:
            yield
            return
        pool._acquire_unready(self)  # noqa: SLF001 - excludes other models' in-flight reads.
        self._output_claim_depth += 1
        try:
            previous = pool.take_previous_owner()
            if previous is not None:
                previous.join_after_forward()
            yield
        finally:
            self._output_claim_depth -= 1
            # Failed sync keeps the lease reachable for retryable controller cleanup.
            self.synchronize()
            pool.end_forward(self, filled=False)
            pool.detach_owner(self)

    def _prepare(self, stream: torch.cuda.Stream) -> None:
        # Attempts that fail before the final handoff must not inflate a later summary.
        self._rejections.clear()
        self.library = AnsLibrary()
        self.base_gpu_bytes = torch.cuda.memory_allocated(stream.device)
        with torch.cuda.device(stream.device):
            validate_capacity(self.library, self.capacity, stream=stream.cuda_stream)
            stream.wait_stream(torch.cuda.current_stream(stream.device))
        if self.follower:
            self._attach()
        else:
            self._calibrate()
        self._admit_selected()
        if getattr(self.controller, "use_shm", False) and not self.follower:
            # Copy final representations before READY; never publish raw SHM for a winner.
            if self.decoder is not None:
                self.decoder.close()
                self.decoder = None
            self._publish()
            if self.blocks:
                self._bind_selected()
        self._retire_raw()
        if not self.follower:
            _trim_pinned_cache()

    def _retire_raw(self) -> None:
        for label in self.blocks:
            if label not in self._retired:
                self._retire(label)

    def _retire(self, label: str) -> None:
        """Drop a selected block's raw copy, so raw and payload never coexist for all blocks."""
        self.synchronize()
        raw = self._raw(label)
        block = self.controller.block_map_cpu[label]
        if not isinstance(block, torch.Tensor):
            rollback = self.controller._construction_rollback  # noqa: SLF001
            rollback.replace_source(block, lambda label=label: self.cpu_views(label))
            self._unpin(raw)
            block.views = []
            block.block = None
        else:
            self._unpin(raw)
            del self.controller.block_map_cpu[label]
        self._retired.add(label)

    def _rehydrate(self, label: str) -> None:
        """Decode a dropped block back into a pinned raw block owned by the controller."""
        raw = self.controller.host_pinner.pin(self._restore(label))
        block = self.controller.block_map_cpu.get(label)
        if block is None:
            self.controller.block_map_cpu[label] = raw
        else:
            block.block = raw
            block.views = [layout.view(raw) for layout in self.layouts[label]]
        self._retired.discard(label)

    def _restore(self, label: str) -> torch.Tensor:
        with self._output_claim():
            if self.decoder is not None:
                return self.decoder.restore(label, admit_host)
            if self.library is None or self.stream is None:
                raise RuntimeError("ANS decoder is unavailable for restoration")
            # Before the shared decoder is bound, a retired block decodes through its own.
            block = self.blocks[label]
            target = {label: (block, self.controller.gpu_block_view_map[label])}
            capacity = self._restore_capacity(label, block.metadata)
            decoder = Decoder(self.library, self.stream, target, capacity, self._admit_gpu)
            try:
                return decoder.restore(label, admit_host)
            finally:
                decoder.close()

    def _restore_capacity(self, label: str, metadata: AnsMetadata) -> int:
        """The largest staging, up to ``capacity``, whose one-block restore decoder fits spare GPU memory.

        Decode batches are chosen per decoder from the chunk table, so a retired block whose raw
        copy is gone still comes back when the shared decoder no longer fits.
        """
        if self.library is None or self.stream is None:
            raise RuntimeError("ANS decoder is unavailable for restoration")
        smallest = min(RESTORE_MIN_STAGING_BYTES, self.capacity)
        spare = self._spare_gpu_bytes()[0]
        tables = DecodeFootprint(chunks=len(metadata.encoded)).gpu_bytes
        budget = spare - tables  # staging plus workspace
        capacity = min(self.capacity, budget)
        while capacity >= smallest:
            with torch.cuda.device(self.stream.device):
                footprint = DecodeFootprint.of(self.library, metadata, capacity, stream=self.stream.cuda_stream)
            if footprint.staging + footprint.workspace <= budget:
                break
            # Below the packed staging, so the batches shrink even if the workspace does not.
            capacity = budget - footprint.workspace
        if capacity < smallest:
            raise AnsMemoryError(
                f"CPU-ANS restore of {label} needs {smallest + tables} GPU bytes; "
                f"{max(0, spare)} spare after admission slack"
            )
        if capacity < self.capacity:
            LOGGER.info("CPU-ANS restore block=%s staging_bytes=%d under GPU memory pressure", label, capacity)
        return capacity

    def enqueue(self, label: str) -> bool:
        if label not in self.blocks:
            return False
        if self.decoder is None:
            raise RuntimeError("ANS decoder is unavailable")
        self.decoder.enqueue(label)
        return True

    def cpu_views(self, label: str) -> list[torch.Tensor]:
        raw = self._restore(label) if label in self.blocks else self._raw(label)
        return [layout.view(raw) for layout in self.layouts[label]]

    def export(self) -> dict[str, dict[str, Any]]:
        """Export live SHM representation metadata; private loaders need no payload hashes."""
        if not getattr(self.controller, "use_shm", False):
            return {}
        return {
            label: {
                "metadata": block.metadata.to_dict(),
                "sha256": hashlib.sha256(block.payload.numpy()).hexdigest(),
                "buffer_bytes": self.capacity,
            }
            for label, block in self.blocks.items()
        }

    @property
    def gpu_bytes(self) -> int:
        return self.decoder.gpu_bytes if self.decoder is not None else 0

    def shm_host_ranges(self) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
        """Return the address ranges of the SHM payload segments held here: created by this process, and attached."""
        created: list[tuple[int, int]] = []
        attached: list[tuple[int, int]] = []
        for segment in self.segments.values():
            if segment.block is not None and segment.block.size:
                view = torch.frombuffer(segment.block.buf, dtype=torch.uint8)
                (created if segment.shm_creator else attached).append((view.data_ptr(), view.data_ptr() + view.numel()))
        return created, attached

    def synchronize(self) -> None:
        """Quiesce transfers before rollback or releasing controller-owned slots."""
        if self.stream is not None:
            synchronize_transfer_stream(self.stream)

    def close(self) -> None:
        self.synchronize()
        if self.decoder is not None:
            self.decoder.close()
            self.decoder = None
        for label in list(self._private_payloads):
            self._release_payload(label)
        self.blocks.clear()
        self._retired.clear()
        self._footprint = DecodeFootprint()
        for label in list(self.segments):
            self.segments[label].close()
            del self.segments[label]
        # With ANS enabled, a replan must not strand an older raw generation in
        # the manager's registry. Do not change the raw-only controller contract.
        for block in self.controller.block_map_cpu.values():
            raw = block if isinstance(block, torch.Tensor) else block.block
            if raw is not None and raw.device.type == "cpu":
                self._unpin(raw)
        self.layouts.clear()
        self.library = None
        pool = getattr(self.controller, "shared_gpu_blocks", None)
        if pool is not None:
            pool.detach_owner(self)
