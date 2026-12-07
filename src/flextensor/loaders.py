# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import logging
import os
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager
from functools import partial
from typing import TYPE_CHECKING, Any, Protocol, cast, runtime_checkable

import torch

from flextensor.allocation_block import AllocationBlock, AllocationManager
from flextensor.compiler_utils import disable as _compiler_disable
from flextensor.compiler_utils import is_compiling as _is_compiling
from flextensor.construction_rollback import ConstructionRollback
from flextensor.core.transfer import (
    CudaTransferRuntime,
    TransferTicket,
    synchronize_transfer_stream,
)
from flextensor.core.transfer import (
    TransferStreamSynchronizationError as _TransferStreamSynchronizationError,
)
from flextensor.helpers import format_tensor_id_hint
from flextensor.host_pinning import HostPinner
from flextensor.instrumentation import instrumentable
from flextensor.offload_timing import OffloadTimingCollector
from flextensor.piecewise_prefetch_policy import PiecewisePrefetchPolicy
from flextensor.shared_gpu_blocks import SharedGpuBlocks
from flextensor.shm.flexible_shm import FlexibleSharedMemory
from flextensor.strategy_operations import find_transfers_for_preload

from .collectors import IterativeLayerStatistics, LayerStatistics, TensorStatistics
from .utils import (
    _DEFAULT_PACKED_TENSOR_ALIGNMENT_BYTES,
    clear_and_delete_tensor,
    delete_tensor,
    get_tensor_data,
    is_dense_layout,
    set_tensor_data,
)

if TYPE_CHECKING:
    from flextensor.compression.runtime import CpuAnsTransfer

LOGGER = logging.getLogger(__name__)

TransferStreamSynchronizationError = _TransferStreamSynchronizationError
_CONSTRUCTION_CLEANUP_ATTEMPTS = 2


# ======================================================================
# Helper Functions
# ======================================================================


def _compute_to_block_ids(
    label_to_block_id: dict[str, int],
    transfer_to_compute_map: dict[str, str],
) -> dict[str, list[int]]:
    result: dict[str, list[int]] = {}
    for transfer_label, compute_label in transfer_to_compute_map.items():
        result.setdefault(compute_label, []).append(label_to_block_id[transfer_label])
    return result


def _compute_preload(
    layer_stats: list[LayerStatistics],
    strategy: dict[str, list[TensorStatistics]],
) -> set[int]:
    """Compute tensor IDs that need to be preloaded.

    Args:
        layer_stats: Layer statistics.
        strategy: Strategy mapping layer labels to tensors to offload.

    Returns:
        Set of tensor IDs that are not included in the strategy.
    """
    preload_tensors_ids: set[int] = set()
    strategy_tensors_ids: set[int] = set()
    for layer_stat in layer_stats:
        # add tensors from current layer
        label = layer_stat.label
        if label in strategy:
            layer_strategy = strategy[label]
            for tensor_info in layer_strategy:
                strategy_tensors_ids.add(tensor_info.tensor_id)
        # check tensors which are not included in the strategy layer
        for tensor_info in layer_stat.tensors:
            if tensor_info.tensor_id not in strategy_tensors_ids:
                preload_tensors_ids.add(tensor_info.tensor_id)
    return preload_tensors_ids


def _compute_untimed_traced_preload(
    layer_stats: list[LayerStatistics],
    tensors_map: Mapping[int, torch.Tensor],
) -> set[int]:
    """Tensor IDs in ``tensors_map`` that appear in no layer at all.

    These are *traced but untimed* — their trap fired (so the tensor is
    registered in ``tensors_map`` and ``traced_tensors``) but no duration
    sample was recorded, so the label was dropped by
    :func:`flextensor.tensor_manager.compute_layer_statistics`. Without
    this rescue, ``TensorStrategyLoader.get(...)`` returns ``None`` for
    them and the trap path falls through to the original CPU tensor
    (a device-mismatch crash for parameterized GPU ops, or silent CPU
    compute when all operands happen to be CPU).

    Block loaders don't need an analogous rescue:
    ``MoveUnmappedTensorsToGPUProcessor`` already routes any non-view-mapped
    tensor to GPU as a *routing* decision (mapped → block view, unmapped →
    GPU pin), so the strategy-loader fall-through-to-CPU failure mode
    cannot occur there. The cost on the strategy path is permanent GPU
    residence for the rescued IDs (they sit in ``cpu_to_gpu_map`` for the
    loader's lifetime).

    The typical trigger is a profile-coverage gap (e.g. vLLM's
    ``logits_processor`` firing only at decode-time but profiled with
    prefill-shaped inputs). Anchored by
    ``tests/unit/test_untimed_traps_runtime.py``.

    Note: ``TensorStrategyLoader`` further narrows this set against
    the model's reachable tensor IDs (passed via
    ``reachable_tensor_ids``) so that ``tensors_map`` entries from any
    future non-model code path don't get moved to GPU as a side effect.
    """
    layer_tensor_ids: set[int] = set()
    for layer_stat in layer_stats:
        for tensor_info in layer_stat.tensors:
            layer_tensor_ids.add(tensor_info.tensor_id)
    return {tid for tid in tensors_map if tid not in layer_tensor_ids}


def _compute_untimed_traced_preload_iterative(
    layer_stats: list[IterativeLayerStatistics],
    tensors_map: Mapping[int, torch.Tensor],
) -> set[int]:
    """IDs in ``tensors_map`` absent from every iterative layer's ``tensor_ids``.

    Iterative-stats counterpart of :func:`_compute_untimed_traced_preload`;
    feeds :class:`UntimedTrapRescuer`.
    """
    layer_tensor_ids: set[int] = set()
    for stat in layer_stats:
        layer_tensor_ids.update(stat.tensor_ids)
    return {tid for tid in tensors_map if tid not in layer_tensor_ids}


def _compute_peak_memory_from_strategy(
    strategy_map: dict[str, list[TensorStatistics]],
    release_strategy_map: dict[str, list[TensorStatistics]],
    layer_stats: list[LayerStatistics],
) -> int:
    """Compute peak GPU memory by simulating the sliding window execution.

    This function simulates the tensor loading and release pattern during inference
    to determine the maximum memory required at any point. It iterates through layers
    in execution order, tracking which tensors are loaded (from strategy_map) and
    released (from release_strategy_map).

    Args:
        strategy_map: Dictionary mapping layer labels to lists of TensorStatistics
            representing tensors to load when entering that layer.
        release_strategy_map: Dictionary mapping layer labels to lists of TensorStatistics
            representing tensors to release when exiting that layer.
        layer_stats: List of LayerStatistics defining the execution order.

    Returns:
        Peak GPU memory in bytes - the maximum total size of tensors simultaneously
        loaded at any point during execution.
    """
    if not layer_stats:
        return 0

    # Track currently loaded tensors by their ID to avoid double-counting
    loaded_tensor_sizes: dict[int, int] = {}
    peak_memory = 0
    current_memory = 0

    for layer in layer_stats:
        label = layer.label

        # Load tensors from strategy_map when entering the layer
        if label in strategy_map:
            for tensor_info in strategy_map[label]:
                tensor_id = tensor_info.tensor_id
                if tensor_id not in loaded_tensor_sizes:
                    loaded_tensor_sizes[tensor_id] = tensor_info.size_bytes
                    current_memory += tensor_info.size_bytes

        # Update peak after loading (this is when memory is highest for this layer)
        peak_memory = max(peak_memory, current_memory)

        # Release tensors from release_strategy_map when exiting the layer
        if label in release_strategy_map:
            for tensor_info in release_strategy_map[label]:
                tensor_id = tensor_info.tensor_id
                if tensor_id in loaded_tensor_sizes:
                    current_memory -= loaded_tensor_sizes[tensor_id]
                    del loaded_tensor_sizes[tensor_id]

    return peak_memory


class Loader(ABC):
    @abstractmethod
    def enter(self, label: str) -> None:
        """
        Called when a particular block/tensor group is ready for compute/transfer.
        """

    @abstractmethod
    def exit(self, label: str) -> None:
        """
        Called when a particular block/tensor group is finished with compute/transfer.
        """

    def shutdown(self) -> None:
        """
        Release resources and clean up allocations.
        """
        return None


class _RawTensorDataBinder:
    """Temporarily point original tensor objects at active materialized storage."""

    def __init__(self, tensors_map: Mapping[int, torch.Tensor]) -> None:
        self.tensors_map = tensors_map
        self._original_data: dict[int, torch.Tensor] = {}
        self._shared_storage_ids = self._find_shared_storage_ids(tensors_map)

    @staticmethod
    def _storage_key(tensor: torch.Tensor) -> tuple[str, int]:
        return (str(tensor.device), tensor.untyped_storage().data_ptr())

    @classmethod
    def _find_shared_storage_ids(cls, tensors_map: Mapping[int, torch.Tensor]) -> dict[int, set[int]]:
        storage_to_tensors: dict[tuple[str, int], list[tuple[int, torch.Tensor]]] = {}
        for tensor_id, tensor in tensors_map.items():
            storage_to_tensors.setdefault(cls._storage_key(tensor), []).append((tensor_id, tensor))

        shared_storage_ids: dict[int, set[int]] = {}
        for tensors in storage_to_tensors.values():
            for index, (tensor_id, tensor) in enumerate(tensors):
                for other_id, other in tensors[index + 1 :]:
                    if not cls._storage_regions_may_overlap(tensor, other):
                        continue
                    shared_storage_ids.setdefault(tensor_id, {tensor_id}).add(other_id)
                    shared_storage_ids.setdefault(other_id, {other_id}).add(tensor_id)
        return shared_storage_ids

    @staticmethod
    def _storage_regions_may_overlap(left: torch.Tensor, right: torch.Tensor) -> bool:
        """Conservatively detect overlap between two views of one storage."""

        def byte_bounds(tensor: torch.Tensor) -> tuple[int, int] | None:
            if tensor.numel() == 0:
                return (0, 0)
            if tensor.layout != torch.strided or any(stride < 0 for stride in tensor.stride()):
                return None
            first_element = tensor.storage_offset()
            last_element = first_element + sum(
                (size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride(), strict=True)
            )
            element_size = tensor.element_size()
            return cast("tuple[int, int]", (first_element * element_size, (last_element + 1) * element_size))

        left_bounds = byte_bounds(left)
        right_bounds = byte_bounds(right)
        if left_bounds is None or right_bounds is None:
            return True
        return max(left_bounds[0], right_bounds[0]) < min(left_bounds[1], right_bounds[1])

    def _validate_bind(self, tensor_id: int, tensor: torch.Tensor, active_tensor: torch.Tensor) -> None:
        shared_ids = self._shared_storage_ids.get(tensor_id)
        if shared_ids is not None:
            msg = (
                f"Cannot bind tensor id {tensor_id}; managed tensor ids {sorted(shared_ids)} share storage "
                "with overlapping byte regions. Overlapping shared-storage parameters are not supported "
                "by raw materialization."
            )
            raise RuntimeError(msg)

        if active_tensor.layout != tensor.layout:
            msg = f"Materialized tensor layout {active_tensor.layout} does not match original layout {tensor.layout}."
            raise RuntimeError(msg)
        if active_tensor.dtype != tensor.dtype:
            msg = f"Materialized tensor dtype {active_tensor.dtype} does not match original dtype {tensor.dtype}."
            raise RuntimeError(msg)
        if active_tensor.shape != tensor.shape:
            msg = f"Materialized tensor shape {active_tensor.shape} does not match original shape {tensor.shape}."
            raise RuntimeError(msg)
        if active_tensor.stride() != tensor.stride():
            active_stride = active_tensor.stride()
            original_stride = tensor.stride()
            msg = f"Materialized tensor stride {active_stride} does not match original stride {original_stride}."
            raise RuntimeError(msg)

    @_compiler_disable
    def bind(self, tensor_id: int, active_tensor: torch.Tensor | None) -> None:
        tensor = self.tensors_map.get(tensor_id)
        if tensor is None or active_tensor is None or tensor_id in self._original_data:
            return
        self._validate_bind(tensor_id, tensor, active_tensor)
        with torch.no_grad():
            self._original_data[tensor_id] = tensor.data
            tensor.data = active_tensor

    @_compiler_disable
    def restore(self, tensor_ids: set[int]) -> None:
        for tensor_id in tensor_ids:
            original_data = self._original_data.pop(tensor_id, None)
            tensor = self.tensors_map.get(tensor_id)
            if tensor is not None and original_data is not None:
                with torch.no_grad():
                    tensor.data = original_data

    @_compiler_disable
    def restore_all(self) -> None:
        self.restore(set(self._original_data))


@instrumentable
class WarmupDirectTensorLoader(Loader):
    """Per-trap tensor loader for direct-mode discovery.

    Discovery normally records tensor IDs without building a full offload
    strategy yet. Direct-mode models still need a loader so attribute access
    sites that bypass torch dispatch, such as Triton custom kernels, see a
    materialized tensor while the current trap is executing.
    """

    def __init__(
        self,
        label_to_tensor_ids: dict[str, set[int]],
        tensors_map: Mapping[int, torch.Tensor],
        device_gpu: torch.device,
    ) -> None:
        self.label_to_tensor_ids = label_to_tensor_ids
        self.tensors_map = tensors_map
        self.device_gpu = device_gpu
        self.cpu_to_gpu_map: dict[int, torch.Tensor] = {}
        self._active_counts: dict[int, int] = {}
        self._active_labels: list[str] = []
        self._borrowed_by_label: dict[str, set[int]] = {}
        self._accessed_by_label: dict[str, set[int]] = {}
        self._data_binder = _RawTensorDataBinder(tensors_map)

    def get_label_tensor_ids(self, label: str) -> set[int]:
        """Return the tensor IDs that belong to *label*."""
        return set(self.label_to_tensor_ids.get(label, set()))

    def get_accessed_tensor_ids(self, label: str) -> set[int]:
        """Return tensor IDs read through direct getters while *label* was active."""
        return set(self._accessed_by_label.get(label, set()))

    @property
    def _active_label(self) -> str | None:
        return self._active_labels[-1] if self._active_labels else None

    def _retain_tensor(self, tensor_id: int) -> torch.Tensor | None:
        tensor = self.tensors_map.get(tensor_id)
        if tensor is None:
            return None

        count = self._active_counts.get(tensor_id, 0)
        if count:
            self._active_counts[tensor_id] = count + 1
            return self.cpu_to_gpu_map[tensor_id]

        active_tensor = tensor.to(device=self.device_gpu, copy=True)
        # Custom kernels may read the original Parameter object directly
        # instead of going through direct-mode property getters.
        if not _is_compiling():
            self._data_binder.bind(tensor_id, active_tensor)
        self.cpu_to_gpu_map[tensor_id] = active_tensor
        self._active_counts[tensor_id] = 1
        return active_tensor

    def _release_tensor(self, tensor_id: int) -> None:
        count = self._active_counts.get(tensor_id, 0)
        if count <= 0:
            return
        if count > 1:
            self._active_counts[tensor_id] = count - 1
            return

        self._active_counts.pop(tensor_id, None)
        if not _is_compiling():
            self._data_binder.restore({tensor_id})
        self.cpu_to_gpu_map.pop(tensor_id, None)

    def enter(self, label: str) -> None:
        """Materialize every tensor owned by the active discovery trap."""
        self._active_labels.append(label)
        tensor_ids = self.get_label_tensor_ids(label)

        for tensor_id in tensor_ids:
            self._retain_tensor(tensor_id)

    def exit(self, label: str) -> None:
        """Release tensors materialized for *label*."""
        tensor_ids = self.get_label_tensor_ids(label) | self._borrowed_by_label.pop(label, set())
        if self.device_gpu.type == "cuda" and tensor_ids:
            torch.cuda.synchronize(self.device_gpu)
        for tensor_id in tensor_ids:
            self._release_tensor(tensor_id)

        self._accessed_by_label.pop(label, None)
        if self._active_labels and self._active_labels[-1] == label:
            self._active_labels.pop()
        elif label in self._active_labels:
            self._active_labels.remove(label)

    def get(self, tensor_id: int) -> torch.Tensor | None:
        """Return the materialized tensor for *tensor_id*, when active."""
        active_label = self._active_label
        if active_label is not None:
            self._accessed_by_label.setdefault(active_label, set()).add(tensor_id)
            if tensor_id not in self.cpu_to_gpu_map and tensor_id in self.tensors_map:
                self._borrowed_by_label.setdefault(active_label, set()).add(tensor_id)
                return self._retain_tensor(tensor_id)
        return self.cpu_to_gpu_map.get(tensor_id)

    def release_memory(self) -> None:
        """Release any tensors left materialized by an interrupted warmup."""
        if self.device_gpu.type == "cuda" and self.cpu_to_gpu_map:
            torch.cuda.synchronize(self.device_gpu)
        if not _is_compiling():
            self._data_binder.restore_all()
        self.cpu_to_gpu_map.clear()
        self._active_counts.clear()
        self._active_labels.clear()
        self._borrowed_by_label.clear()
        self._accessed_by_label.clear()


class UntimedTrapRescuer:
    """Force-pin traced-but-untimed tensors to GPU for a loader's lifetime.

    "Traced but untimed" = present in ``tensors_map`` but absent from every
    layer's ``tensor_ids``. The rescuer copies them to GPU once at
    construction and is consulted by :meth:`TensorLayerLoader.get` on a
    cache miss.

    Complements the runtime cross-module fallback in
    :func:`flextensor.model_extension._make_tensor_getter`, which stays as
    the safety net for positional-argument reads (e.g. vLLM
    ``logits_processor(lm_head, …)``) that the static handoff cannot see.
    ``UntimedTrapRescuer`` only covers ids the strategy has *no* row for;
    the view-mode profile path (``ProfileBlockController`` +
    :class:`flextensor.tensor_processors.MoveUnmappedTensorsToGPUProcessor`)
    handles unmapped placement instead and does not use this rescuer.

    Trade-off: permanent GPU residence for rescued ids, in exchange for no
    per-trap H2D copy and no trap-duration taint.
    """

    def __init__(
        self,
        layer_stats: list[IterativeLayerStatistics],
        tensors_map: Mapping[int, torch.Tensor],
        device_gpu: torch.device,
        *,
        reachable_tensor_ids: set[int] | None = None,
        del_tensor_func: Callable[[torch.Tensor], None] = clear_and_delete_tensor,
        id_to_name_map: Mapping[int, str] | None = None,
    ) -> None:
        self.device_gpu = device_gpu
        self.pinned: dict[int, torch.Tensor] = {}
        self.owned_ids: set[int] = set()
        self.del_tensor = del_tensor_func

        rescue_ids = _compute_untimed_traced_preload_iterative(layer_stats, tensors_map)
        if reachable_tensor_ids is not None:
            rescue_ids &= reachable_tensor_ids
        if not rescue_ids:
            return

        rescue_bytes = sum(tensors_map[tid].numel() * tensors_map[tid].element_size() for tid in rescue_ids)

        try:
            for tensor_id in rescue_ids:
                tensor = tensors_map[tensor_id]
                if tensor.device != device_gpu:
                    self.pinned[tensor_id] = tensor.to(device=device_gpu, copy=True)
                    self.owned_ids.add(tensor_id)
                else:
                    self.pinned[tensor_id] = tensor
        except torch.cuda.OutOfMemoryError as e:
            self.shutdown()
            raise torch.cuda.OutOfMemoryError(
                f"GPU out of memory during untimed-trap rescue: pinning {len(rescue_ids)} tensor(s) "
                f"({rescue_bytes / 1024**3:.2f} GiB) missed by profile coverage."
            ) from e
        torch.cuda.synchronize()

        LOGGER.warning(
            "Untimed-trap rescue activated: %d tensor(s) (%.2f MiB) force-pinned to GPU "
            "[tensors: %s]. Likely a profile-coverage gap.",
            len(rescue_ids),
            rescue_bytes / (1024 * 1024),
            format_tensor_id_hint(rescue_ids, id_to_name_map),
        )

    def get(self, tensor_id: int) -> torch.Tensor | None:
        """Return the rescued GPU copy for ``tensor_id``, or ``None``."""
        return self.pinned.get(tensor_id)

    def pin(self, tensor_id: int, tensor: torch.Tensor) -> None:
        """Adopt ``tensor`` into the pinned set as passthrough (shared storage).

        Runtime callers (currently ``TensorLayerLoader.exit``) only ever
        adopt tensors already owned by the model, so the rescuer must not
        run ``del_tensor_func`` on them at shutdown — the model still
        references the same storage. Owned copies are only produced by
        ``__init__``; there is no supported path for a caller to transfer
        ownership after construction.
        """
        self.pinned[tensor_id] = tensor

    def shutdown(self) -> None:
        """Drop references to all rescued GPU tensors. Idempotent.

        Owned entries (fresh copies) go through ``del_tensor_func``;
        passthrough entries share storage with the model, so only the
        local reference is dropped.
        """
        if not self.pinned:
            return
        for tensor_id in list(self.pinned.keys()):
            gpu_tensor = self.pinned.pop(tensor_id)
            if tensor_id in self.owned_ids:
                self.del_tensor(gpu_tensor)
            else:
                del gpu_tensor
        self.owned_ids.clear()


@instrumentable
class TensorLayerLoader(Loader):
    """
    This loader manages tensor loading for specific layers within a trap/block context.
    It loads all required tensors when entering a layer and releases them upon exit.

    Note: This loader uses clear_and_delete_tensor by default for more aggressive memory release.
    It has been observed that the standard delete_tensor function does not work effectively
    in this context, potentially leading to insufficient cleanup.
    Further investigation is needed.
    """

    def __init__(
        self,
        layer_stats: list[IterativeLayerStatistics],
        tensors_map: Mapping[int, torch.Tensor],
        device_gpu: torch.device,
        delete_tensor_func: Callable[[torch.Tensor], None] = clear_and_delete_tensor,
        *,
        rescuer: UntimedTrapRescuer | None = None,
    ) -> None:
        """Construct a layer-scoped tensor loader.

        Args:
            layer_stats: Per-layer tensor-id manifests driving enter/exit.
            tensors_map: Canonical id -> tensor table (CPU master copies).
            device_gpu: Target GPU device.
            delete_tensor_func: Per-tensor release callable used in ``exit``.
            rescuer: Optional :class:`UntimedTrapRescuer` consulted by
                :meth:`get` on a cache miss. Defaults to ``None``.
        """
        self.layer_stats = layer_stats
        self.tensors_map = tensors_map
        self.layer_stats_map: dict[str, list[int]] = {}
        self.load_time_ms = 0.0
        for statistics in layer_stats:
            stats_list: list[int] = []
            if statistics.label in self.layer_stats_map:
                stats_list = self.layer_stats_map[statistics.label]
            stats_list.extend(statistics.tensor_ids)
            self.layer_stats_map[statistics.label] = stats_list
        self.loaded: list[torch.Tensor] = []
        self.device_gpu = device_gpu
        self.cpu_to_gpu_map: dict[int, torch.Tensor] = {}
        self._active_counts: dict[int, int] = {}
        self.del_tensor = delete_tensor_func
        self._data_binder = _RawTensorDataBinder(tensors_map)

        self.model_ids: set[int] = set()
        self.rescuer = rescuer

    def set_model_ids(self, tensor_ids: set[int]) -> None:
        self.model_ids = tensor_ids

    def get_label_tensor_ids(self, label: str) -> set[int]:
        """Return unique tensor IDs associated with *label*."""
        return set(self.layer_stats_map.get(label, []))

    @_compiler_disable
    def enter(self, label: str) -> None:
        """Load tensors for the specified layer."""
        start_time_ns = time.time_ns()
        tensor_ids_list = self.layer_stats_map.get(label, [])
        # TODO: after consolidating stats, remove unique_tensor_ids
        unique_tensor_ids = set()
        for tensor_id in tensor_ids_list:
            if tensor_id in unique_tensor_ids:
                continue
            unique_tensor_ids.add(tensor_id)

            count = self._active_counts.get(tensor_id, 0)
            if count:
                self._active_counts[tensor_id] = count + 1
                continue

            tensor = self.tensors_map[tensor_id]
            if tensor.device != self.device_gpu:
                gpu_tensor = tensor.to(device=self.device_gpu, copy=True)
                if not _is_compiling():
                    self._data_binder.bind(tensor_id, gpu_tensor)
                self.cpu_to_gpu_map[tensor_id] = gpu_tensor
                self._active_counts[tensor_id] = 1
        end_time_ns = time.time_ns()
        duration_ms = (end_time_ns - start_time_ns) / 1e6
        self.load_time_ms += duration_ms

    @_compiler_disable
    def exit(self, label: str) -> None:
        """Release tensors for the specified layer."""
        tensor_ids_list = self.layer_stats_map.get(label, [])
        # TODO: after consolidating stats, remove unique_tensor_ids
        unique_tensor_ids = set()
        for tensor_id in tensor_ids_list:
            if tensor_id in unique_tensor_ids:
                continue
            unique_tensor_ids.add(tensor_id)

            count = self._active_counts.get(tensor_id, 0)
            if count <= 0:
                # ``enter`` saw the canonical already on GPU and skipped it;
                # adopt into the rescuer so ``get`` keeps finding it.
                if self.rescuer is not None:
                    self.rescuer.pin(tensor_id, self.tensors_map[tensor_id])
                continue
            if count > 1:
                self._active_counts[tensor_id] = count - 1
                continue

            self._active_counts.pop(tensor_id, None)
            if not _is_compiling():
                self._data_binder.restore({tensor_id})
            gpu_tensor = self.cpu_to_gpu_map.get(tensor_id)
            if gpu_tensor is None:
                continue
            if tensor_id in self.model_ids:
                self.del_tensor(gpu_tensor)
            else:
                del gpu_tensor
            del self.cpu_to_gpu_map[tensor_id]

    def get(self, tensor_id: int) -> torch.Tensor | None:
        """Get tensor by ID if loaded, falling back to the rescuer."""
        if tensor_id in self.cpu_to_gpu_map:
            return self.cpu_to_gpu_map[tensor_id]
        if self.rescuer is not None:
            return self.rescuer.get(tensor_id)
        return None

    def release_memory(self) -> None:
        """Release memory (placeholder implementation)."""
        if not _is_compiling():
            self._data_binder.restore_all()
        for tensor_id, gpu_tensor in list(self.cpu_to_gpu_map.items()):
            if tensor_id in self.model_ids:
                self.del_tensor(gpu_tensor)
            del self.cpu_to_gpu_map[tensor_id]
        self._active_counts.clear()

    def shutdown(self) -> None:
        """Release loader resources, including any rescuer-pinned tensors."""
        if self.rescuer is not None:
            self.rescuer.shutdown()


@instrumentable
class TensorStrategyLoader(Loader):
    """
    This loader implements strategic tensor management using configurable loading and release strategies.
    It supports preloading, asynchronous transfers, and scheduled memory cleanup based on defined policies.
    """

    scheduled_releases: dict[str, torch.cuda.Event]
    transfer_events: dict[int, torch.cuda.Event]
    scheduled_transfers: dict[str, torch.cuda.Event]

    def __init__(
        self,
        layer_stats: list[LayerStatistics],
        strategy_map: dict[str, list[TensorStatistics]],
        release_strategy_map: dict[str, list[TensorStatistics]],
        tensors_map: Mapping[int, torch.Tensor],
        device_gpu: torch.device,
        release_tensors: bool,
        stream_priority: int,
        delete_tensor_func: Callable[[torch.Tensor], None] = delete_tensor,
        *,
        reachable_tensor_ids: set[int] | None = None,
    ) -> None:
        self.device_gpu = device_gpu
        self.layer_stats = layer_stats
        self.strategy_map = strategy_map
        self.release_strategy_map = release_strategy_map
        self.tensors_map = tensors_map
        self.cpu_to_gpu_map: dict[int, torch.Tensor] = {}
        # create transfer stream with higher priority
        self.transfer_stream = torch.cuda.Stream(device=self.device_gpu, priority=stream_priority)
        self.transfer_ongoing: set[int] = set()
        self.release_tensors = release_tensors
        self.use_events = True

        # preload tensors
        # TODO: create method for preloading tensors
        self.preload_ids = _compute_preload(layer_stats, strategy_map)
        # Rescue traced-but-untimed tensors so .get(...) doesn't return None
        # and fall through to the CPU tensor at trap time.
        rescue_ids = _compute_untimed_traced_preload(layer_stats, self.tensors_map)
        if reachable_tensor_ids is not None:
            # Narrow the rescue to model-reachable tensors only.
            rescue_ids &= reachable_tensor_ids
        if rescue_ids:
            # Only signal on the saved-state path; report_profiling_quality covers fresh runs.
            rescue_bytes = sum(
                self.tensors_map[tid].numel() * self.tensors_map[tid].element_size() for tid in rescue_ids
            )
            # Untimed-rescued tensors aren't in any layer_stat (that's *why*
            # they're rescued), so layer-name lookup isn't possible here.
            # Surface the sorted tensor IDs (truncated) so a user grepping a
            # profile dump can cross-reference which trapped tensors lost
            # their duration sample.
            sorted_ids = sorted(rescue_ids)
            id_hint = ", ".join(str(tid) for tid in sorted_ids[:8])
            if len(sorted_ids) > 8:
                id_hint += f", ... ({len(sorted_ids) - 8} more)"
            LOGGER.warning(
                "Untimed-trap rescue activated: %d tensor(s) (%.2f MiB) force-pinned to GPU "
                "[ids: %s]. Likely a profile-coverage gap.",
                len(rescue_ids),
                rescue_bytes / (1024 * 1024),
                id_hint,
            )
        self.preload_ids |= rescue_ids
        # Ids whose ``cpu_to_gpu_map`` entry is the canonical model tensor rather
        # than a loader-owned copy. Freeing one of these would corrupt the model's
        # weights silently, so ``release_for_label`` must never ``del_tensor`` them.
        self._passthrough_preload_ids: set[int] = set()
        for tensor_id, tensor in self.tensors_map.items():
            if tensor_id in self.preload_ids:
                if tensor.device == device_gpu:
                    gpu_tensor = tensor
                    self._passthrough_preload_ids.add(tensor_id)
                else:
                    gpu_tensor = tensor.to(device=device_gpu, copy=True)
                self.cpu_to_gpu_map[tensor_id] = gpu_tensor

        torch.cuda.synchronize()

        self.scheduled_releases = {}
        self.transfer_events = {}
        self.scheduled_transfers = {}
        self.del_tensor = delete_tensor_func

        self.tensor_id_to_release_label: dict[int, str] = {}
        self.load_to_release_labels_map: dict[str, set[str]] = {}
        self.prepare_load_to_release_labels_map()

    def prepare_load_to_release_labels_map(self) -> None:
        for label, strategy in self.release_strategy_map.items():
            for tensor_info in strategy:
                self.tensor_id_to_release_label[tensor_info.tensor_id] = label

        for label, strategy in self.strategy_map.items():
            release_labels = set()
            for tensor_info in strategy:
                tensor_id = tensor_info.tensor_id
                release_label = self.tensor_id_to_release_label[tensor_id]
                release_labels.add(release_label)
            self.load_to_release_labels_map[label] = release_labels

    @_compiler_disable
    def enter(self, label: str) -> None:
        if label not in self.strategy_map:
            return
        strategy = self.strategy_map[label]

        release_labels = self.load_to_release_labels_map[label]
        for release_label in release_labels:
            if release_label in self.scheduled_releases:
                del self.scheduled_releases[release_label]

        with torch.cuda.stream(self.transfer_stream):
            for tensor_info in strategy:
                tensor_id = tensor_info.tensor_id
                tensor = self.tensors_map[tensor_id]
                if tensor_id not in self.cpu_to_gpu_map:
                    self.cpu_to_gpu_map[tensor_id] = tensor.to(device=self.device_gpu, non_blocking=True, copy=True)

        # transfer events
        event = torch.cuda.Event()
        event.record(self.transfer_stream)
        self.scheduled_transfers[label] = event
        for tensor_info in strategy:
            tensor_id = tensor_info.tensor_id
            self.transfer_events[tensor_id] = event

    def release_for_label(self, label: str) -> None:
        release_strategy = self.release_strategy_map[label]
        for tensor_info in release_strategy:
            if tensor_info.tensor_id in self.cpu_to_gpu_map:
                if tensor_info.tensor_id in self._passthrough_preload_ids:
                    # Passthrough entry: the map holds the canonical model tensor,
                    # not a loader-owned copy. Deleting its storage would silently
                    # corrupt the model's weights rather than fail loudly.
                    continue
                gpu_tensor = self.cpu_to_gpu_map[tensor_info.tensor_id]
                self.del_tensor(gpu_tensor)
                del self.cpu_to_gpu_map[tensor_info.tensor_id]

    def release_memory(self) -> None:
        if not self.release_tensors:
            return
        labels_passed = []
        for key, ev_item in self.scheduled_releases.items():
            if ev_item.query():
                labels_passed.append(key)
        for key in labels_passed:
            self.release_for_label(key)
            del self.scheduled_releases[key]

        # release transfer events
        for label in labels_passed:
            if label not in self.strategy_map:
                continue
            strategy = self.strategy_map[label]
            for tensor_info in strategy:
                tensor_id = tensor_info.tensor_id
                if tensor_id in self.transfer_events:
                    del self.transfer_events[tensor_id]

    @_compiler_disable
    def exit(self, label: str) -> None:
        if not self.release_tensors:
            return

        if label not in self.release_strategy_map:
            if self.use_events:
                self.release_memory()
            return
        if self.use_events:
            self.release_memory_with_events(label)
        else:
            self.release_memory_with_stream_synchronize(label)

    def release_memory_with_events(self, label: str) -> None:
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream())
        self.release_memory()
        self.scheduled_releases[str(label)] = event

    def release_memory_with_stream_synchronize(self, label: str) -> None:
        torch.cuda.current_stream().synchronize()
        self.release_for_label(label)

    def get(self, tensor_id: int) -> torch.Tensor | None:
        if tensor_id in self.transfer_events:
            event = self.transfer_events[tensor_id]
            torch.cuda.current_stream().wait_event(event)
            del self.transfer_events[tensor_id]

        tensor = None
        if tensor_id in self.cpu_to_gpu_map:
            tensor = self.cpu_to_gpu_map[tensor_id]
        return tensor

    def get_gpu_memory_bytes(self) -> int:
        """Get peak GPU memory used during inference execution.

        Computes the maximum GPU memory that will be used at any point during
        inference by simulating the sliding window pattern of tensor loading
        and releasing.

        Returns:
            Peak GPU memory in bytes - the maximum total size of tensors
            simultaneously loaded at any point during execution.
        """
        return _compute_peak_memory_from_strategy(self.strategy_map, self.release_strategy_map, self.layer_stats)

    def shutdown(self) -> None:
        """Release constructor preloads and interrupted transfer state."""
        synchronize_transfer_stream(self.transfer_stream)
        for tensor_id, gpu_tensor in self.cpu_to_gpu_map.items():
            if tensor_id not in self._passthrough_preload_ids:
                self.del_tensor(gpu_tensor)
        self.cpu_to_gpu_map.clear()
        self._passthrough_preload_ids.clear()
        self.transfer_ongoing.clear()
        self.scheduled_releases.clear()
        self.transfer_events.clear()
        self.scheduled_transfers.clear()


def _validate_raw_tensor_alignment(tensor: torch.Tensor, offset_bytes: int, context: str) -> None:
    """Reject byte offsets that cannot be represented as typed storage offsets."""
    element_size = tensor.element_size()
    if offset_bytes % element_size:
        raise ValueError(
            f"raw_block_transfer {context}: {tensor.dtype} at byte offset {offset_bytes} requires a multiple of "
            f"{element_size} bytes; use transfer_mode='allocation_block_transfer' for aligned packing"
        )


def _validate_raw_tensor_layout(tensors: Iterable[tuple[str, torch.Tensor]]) -> None:
    """Check a whole unpadded block before packing can change any source tensor."""
    offset_bytes = 0
    for context, tensor in tensors:
        _validate_raw_tensor_alignment(tensor, offset_bytes, context)
        offset_bytes += tensor.numel() * tensor.element_size()


@runtime_checkable
class MemoryBlockController(Protocol):
    """Owns a block-transfer loader's host blocks and GPU blocks, and performs tensor data restoration for them."""

    @property
    def holds_sole_source(self) -> bool:
        """Whether this controller's backing is the only copy of the source weights (CPU-ANS)."""
        ...

    def restore_tensor_data(self, tensors: Mapping[int, torch.Tensor]) -> None:
        """Rebind tensors still backed by this controller to CPU source data that outlives it.

        Rebound tensors keep their values after :meth:`shutdown`. When :attr:`holds_sole_source` is true, call only
        after every output consumer has finished and the runtime loader has quiesced. Repeating the call after an
        interrupted restore rebinds only the remaining tensors.
        """
        ...

    def discard_tensor_data(self, tensors: Mapping[int, torch.Tensor]) -> None:
        """Detach tensors backed by this controller without copying their values; the model must be discarded."""
        ...

    def bind_model(self, bind: Callable[[], None]) -> None:
        """Run ``bind`` once this controller's GPU views exist: now, or when deferred shared GPU slots bind."""
        ...

    def export_block_descriptors(self) -> dict[str, dict[str, Any]]:
        """Describe each host block's encoded payload so another process can attach it; ``{}`` when none is shared."""
        ...

    def shm_host_ranges(self) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
        """Return address ranges of SHM host memory this process created, and of SHM host memory it attached to."""
        ...

    def get_tensor_id_to_view_mapping(self) -> dict[int, torch.Tensor]: ...

    def get_gpu_memory_bytes(self) -> int: ...

    def shutdown(self) -> None: ...

    def release_gpu_blocks(self) -> None: ...


def _restore_packed_sources(
    tensors: Mapping[int, torch.Tensor],
    tensor_ids: list[int],
    sources: list[torch.Tensor],
    loader_views: Mapping[int, torch.Tensor],
    *,
    copy: bool,
) -> None:
    """Rebind tensors that still use loader storage or a released placeholder to their packed CPU sources."""
    for tensor_id, source in zip(tensor_ids, sources, strict=True):
        tensor = tensors[tensor_id]
        current = get_tensor_data(tensor)
        loader_view = loader_views[tensor_id]
        # Released sources keep an empty placeholder until the model is bound to loader views.
        released = current.numel() == 0 < loader_view.numel()
        if released or current.untyped_storage()._cdata == loader_view.untyped_storage()._cdata:  # noqa: SLF001
            # Regular CPU blocks are ordinary tensor storage. Rebinding transfers
            # ownership to the model, so teardown can drop its references without a
            # second full weight copy. SHM blocks are explicitly unmapped by
            # ``block.release()`` and therefore still need independent storage.
            set_tensor_data(tensor, source.clone(memory_format=torch.preserve_format) if copy else source)


def _restore_ans_sources(
    controller: "RawBlockController | AllocationBlockController", tensors: Mapping[int, torch.Tensor]
) -> None:
    """Decode CPU-ANS sources for tensors that still use loader storage or a released placeholder."""
    ans = controller.ans_transfer
    if ans is None:
        raise RuntimeError("CPU-ANS backing is not available")
    if controller.device_gpu.type == "cuda":
        torch.cuda.synchronize(controller.device_gpu)
    for label in ans.layouts:
        pending = set()
        for tid in controller.label_to_cpu_tensor_id_map[label]:
            current = get_tensor_data(tensors[tid])
            loader_view = controller.tensor_id_to_view_map[tid]
            # Released sources keep an empty placeholder until the model is bound to loader views.
            released = current.numel() == 0 < loader_view.numel()
            if released or current.untyped_storage()._cdata == loader_view.untyped_storage()._cdata:  # noqa: SLF001
                pending.add(tid)
        if not pending:
            continue  # Already restored during a previous, interrupted handoff.
        views = ans.cpu_views(label)
        block = controller.block_map_cpu.get(label)
        shared_raw = isinstance(block, AllocationBlock) and block.shm_block is not None
        for tid, source in zip(controller.label_to_cpu_tensor_id_map[label], views, strict=True):
            if tid in pending:
                restored = source.clone(memory_format=torch.preserve_format) if shared_raw else source
                set_tensor_data(tensors[tid], restored)
        del views, source


def _discard_loader_sources(tensors: Mapping[int, torch.Tensor], loader_views: Mapping[int, torch.Tensor]) -> None:
    """Rebind tensors that still use loader storage to empty tensors."""
    for tensor_id, loader_view in loader_views.items():
        tensor = tensors[tensor_id]
        current_data = get_tensor_data(tensor)
        if current_data.untyped_storage()._cdata == loader_view.untyped_storage()._cdata:  # noqa: SLF001
            set_tensor_data(tensor, torch.empty(0, dtype=current_data.dtype, device=current_data.device))


def _log_construction_failure(primary_error: BaseException) -> None:
    """Log the setup error before construction recovery allocates memory to restore the sources.

    If the process dies during recovery, for example when a container memory limit is reached, this record is the
    only trace of the error.
    """
    LOGGER.error("Block loader setup failed; restoring source tensors before re-raising", exc_info=primary_error)


@instrumentable
class RawBlockController:
    def __init__(
        self,
        label_to_size_map: dict[str, int],
        block_sizes: dict[int, int],
        device_gpu: torch.device,
        tensors_map: Mapping[int, torch.Tensor],
        strategy_map: dict[str, list[TensorStatistics]],
        label_to_block_id: dict[str, int],
        *,
        host_pinner: HostPinner,
        release_tensor_memory: bool = True,
        retain_rollback: bool = False,
    ) -> None:
        self.ans_transfer = cast("CpuAnsTransfer | None", None)
        self.block_map_cpu: dict[str, torch.Tensor] = {}
        self.block_map_cpu_sizes: dict[str, int] = {}
        self.block_map_gpu: dict[int, torch.Tensor] = {}
        self.device_cpu = "cpu"
        self.device_gpu = device_gpu
        self.label_to_block_id = label_to_block_id
        self.host_pinner = host_pinner
        # When True (inference default), each source weight in ``tensors_map`` is
        # freed right after being copied into its pinned CPU block. Compiled
        # re-plan's first (non-destructive) build must pass False so originals
        # survive for the subsequent destructive rebuild.
        self.release_tensor_memory = release_tensor_memory
        self._construction_rollback = ConstructionRollback[str]() if retain_rollback else None
        self.block_meta_map: dict[str, list[tuple[int, int, torch.Size, torch.dtype, tuple[int, ...]]]] = {}
        self.label_to_cpu_tensor_id_map: dict[str, list[int]] = {}
        self.gpu_block_view_map: dict[str, torch.Tensor] = {}
        self.label_to_tensor_views_map: dict[str, list[torch.Tensor]] = {}
        self.tensor_id_to_view_map: dict[int, torch.Tensor] = {}
        try:
            self._allocate_blocks(label_to_size_map, block_sizes, tensors_map, strategy_map)
        except BaseException as primary_error:
            if self._construction_rollback is not None:
                self.abort_construction(primary_error)
            raise

    def _allocate_blocks(
        self,
        label_to_size_map: dict[str, int],
        block_sizes: dict[int, int],
        tensors_map: Mapping[int, torch.Tensor],
        strategy_map: dict[str, list[TensorStatistics]],
    ) -> None:
        # Validate every label before allocating/pinning blocks or releasing any
        # source. Use the same deduplicated order for validation and packing.
        unique_strategies = {
            label: {info.tensor_id: info for info in strategy} for label, strategy in strategy_map.items()
        }
        for label, unique in unique_strategies.items():
            _validate_raw_tensor_layout(
                (f"label {label!r} tensor {info.name!r}", tensors_map[tensor_id]) for tensor_id, info in unique.items()
            )

        # Process each layer: allocate block, copy tensors, release tensors.
        for label, strategy in strategy_map.items():
            if len(strategy) == 0:
                continue

            # Allocate CPU block for this layer.
            total_size = label_to_size_map[label]
            block = self.host_pinner.allocate(total_size, zeroed=True)
            self.block_map_cpu[label] = block
            self.block_map_cpu_sizes[label] = block.size(0)

            tensor_ids_list = list(unique_strategies[label])
            tensors_list = [tensors_map[tensor_id] for tensor_id in tensor_ids_list]

            self.block_meta_map[label] = []
            if self._construction_rollback is not None and self.release_tensor_memory:
                self._construction_rollback.record(label, strategy, tensors_map)
                self._construction_rollback.replace_source(label, partial(self.cpu_views, label))
            self.combine_tensors(tensors_list, block, metadata=self.block_meta_map[label])
            self.label_to_cpu_tensor_id_map[label] = tensor_ids_list

        # Allocate GPU blocks after all CPU blocks are populated
        for block_id, total_size in block_sizes.items():
            block = torch.zeros(total_size, dtype=torch.uint8, device=self.device_gpu)
            self.block_map_gpu[block_id] = block

        self.gpu_block_view_map = {}
        for label, block_id in self.label_to_block_id.items():
            gpu_block = self.block_map_gpu[block_id]
            cpu_block_size = self.block_map_cpu_sizes[label]
            gpu_block_view = gpu_block[:cpu_block_size]
            self.gpu_block_view_map[label] = gpu_block_view

        self.prepare_tensor_id_to_view_mapping()

    def prepare_tensor_id_to_view_mapping(self) -> None:
        self.label_to_tensor_views_map = {}
        for label, meta in self.block_meta_map.items():
            block_id = self.label_to_block_id[label]
            gpu_block = self.block_map_gpu[block_id]
            tensor_views = self.reconstruct_original_shapes(gpu_block, meta)
            self.label_to_tensor_views_map[label] = tensor_views

        self.tensor_id_to_view_map = {}
        for label, views in self.label_to_tensor_views_map.items():
            tensor_ids = self.label_to_cpu_tensor_id_map[label]
            for tensor_id, view in zip(tensor_ids, views, strict=False):
                self.tensor_id_to_view_map[tensor_id] = view

    def combine_tensors(
        self,
        tensors: list[torch.Tensor],
        combined: torch.Tensor,
        *,
        metadata: list[tuple[int, int, torch.Size, torch.dtype, tuple[int, ...]]] | None = None,
    ) -> list[tuple[int, int, torch.Size, torch.dtype, tuple[int, ...]]]:
        _validate_raw_tensor_layout((f"tensor {index}", tensor) for index, tensor in enumerate(tensors))
        if metadata is None:
            metadata = []
        current_idx = 0
        for tensor in tensors:
            tensor_shape = tensor.shape
            tensor_dtype = tensor.dtype
            tensor_stride = tensor.stride()
            num_elements = tensor.numel()
            element_size = tensor.element_size()
            nbytes = num_elements * element_size

            start_idx = current_idx
            end_idx = current_idx + nbytes

            if tensor.is_contiguous() and tensor.dim() > 0 and tensor.stride(-1) == 1:
                byte_tensor = tensor.view(torch.uint8).flatten()
            elif is_dense_layout(tensor):
                # Dense layouts include scalars and contiguous tensors whose
                # size-one last dimension has a non-unit stride. dtype view()
                # rejects those, just as it rejects column-major weight.t().
                # Read physical storage bytes without changing the layout.
                offset_bytes = tensor.storage_offset() * element_size
                byte_tensor = torch.empty(0, dtype=torch.uint8, device=tensor.device)
                byte_tensor.set_(tensor.untyped_storage(), offset_bytes, (nbytes,))  # type: ignore[call-overload]
            else:
                # Non-dense with gaps: copy to contiguous layout first.
                contig = tensor.contiguous()
                tensor_stride = contig.stride()
                byte_tensor = contig.view(torch.uint8).flatten()

            combined[start_idx:end_idx] = byte_tensor

            metadata.append((start_idx, end_idx, tensor_shape, tensor_dtype, tensor_stride))
            current_idx = end_idx

            if getattr(self, "release_tensor_memory", True):
                if getattr(self, "_construction_rollback", None) is not None:
                    self.host_pinner.release_registered(tensor)
                tensor.data = torch.empty(0, device="cpu", dtype=tensor_dtype)

        return metadata

    def reconstruct_original_shapes(
        self,
        combined_tensor: torch.Tensor,
        metadata: list[tuple[int, int, torch.Size, torch.dtype, tuple[int, ...]]],
    ) -> list[torch.Tensor]:
        """
        Reconstruct tensors with their original shapes, dtypes and strides
        from the uint8 combined tensor.

        Args:
            combined_tensor: The flattened combined uint8 tensor (reinterpreted bytes)
            metadata: List of (start_idx, end_idx, original_shape, dtype, strides) tuples

        Returns:
            List of tensors with original shapes, dtypes and strides
        """
        ust = combined_tensor.untyped_storage()
        reconstructed = []
        for index, (start_idx, _end_idx, original_shape, dtype, original_strides) in enumerate(metadata):
            t = torch.empty(0, dtype=dtype, device=combined_tensor.device)
            _validate_raw_tensor_alignment(t, start_idx, f"tensor {index}")
            storage_offset_elems = start_idx // t.element_size()
            t.set_(ust, storage_offset_elems, original_shape, original_strides)
            reconstructed.append(t)

        return reconstructed

    def get_tensor_id_to_view_mapping(self) -> dict[int, torch.Tensor]:
        return self.tensor_id_to_view_map

    def schedule_transfer(self, label: str, non_blocking: bool = True) -> None:
        if self.ans_transfer is not None and self.ans_transfer.enqueue(label):
            return
        cpu_block = self.block_map_cpu[label]
        gpu_block_view = self.gpu_block_view_map[label]
        gpu_block_view.copy_(cpu_block, non_blocking=non_blocking)

    def cpu_views(self, label: str) -> list[torch.Tensor]:
        """Read true source values, including during a failed ANS handoff."""
        if label in self.block_map_cpu:
            # Calibration can fail before a selected candidate is bound. Raw
            # remains authoritative until the retirement transaction completes.
            return self.reconstruct_original_shapes(self.block_map_cpu[label], self.block_meta_map[label])
        if self.ans_transfer is not None:
            return self.ans_transfer.cpu_views(label)
        raise RuntimeError(f"No canonical CPU source remains for {label}")

    def commit_construction(self) -> None:
        if self._construction_rollback is not None:
            self._construction_rollback.commit()

    def abort_construction(self, primary_error: BaseException) -> None:
        _log_construction_failure(primary_error)
        try:
            self.shutdown()
        except BaseException as cleanup_error:
            primary_error.__dict__["_flextensor_cleanup_controller"] = self
            primary_error.add_note(f"Raw-block cleanup remains retryable: {cleanup_error}")

    def shutdown(self) -> None:
        """Release resources only after pending construction recovery succeeds."""
        ans = getattr(self, "ans_transfer", None)
        rollback = getattr(self, "_construction_rollback", None)
        if ans is not None:
            ans.synchronize()
        if rollback is not None:
            pending = rollback.restore(
                attempts=_CONSTRUCTION_CLEANUP_ATTEMPTS, release=partial(self._release_restored_label, ans)
            )
            if pending:
                raise RuntimeError(f"Raw-block construction recovery remains incomplete for {pending}")
        if ans is not None:
            ans.close()
        if rollback is not None:
            for raw in self.block_map_cpu.values():
                self.host_pinner.release_registered(raw)
        for block in self.block_map_cpu.values():
            self.host_pinner.release(block)
        self.block_map_cpu.clear()
        self.block_map_cpu_sizes.clear()
        self.block_map_gpu.clear()
        self.block_meta_map.clear()
        self.label_to_cpu_tensor_id_map.clear()
        self.gpu_block_view_map.clear()
        self.label_to_tensor_views_map.clear()
        self.tensor_id_to_view_map.clear()

    def _release_restored_label(self, ans: "CpuAnsTransfer | None", label: str) -> None:
        """Free one label's compressed payload and raw block as soon as recovery has restored its tensors."""
        if ans is not None:
            ans.release_restored(label)
        block = self.block_map_cpu.get(label)
        if block is not None:
            self.host_pinner.release_registered(block)
            self.host_pinner.release(block)
            # Only a released block leaves the map; shutdown retries a failed release.
            del self.block_map_cpu[label]

    @property
    def holds_sole_source(self) -> bool:
        return self.ans_transfer is not None

    def restore_tensor_data(self, tensors: Mapping[int, torch.Tensor]) -> None:
        if self.ans_transfer is not None:
            _restore_ans_sources(self, tensors)
            return
        for label, block in self.block_map_cpu.items():
            views = self.reconstruct_original_shapes(block, self.block_meta_map[label])
            _restore_packed_sources(
                tensors, self.label_to_cpu_tensor_id_map[label], views, self.tensor_id_to_view_map, copy=False
            )

    def discard_tensor_data(self, tensors: Mapping[int, torch.Tensor]) -> None:
        _discard_loader_sources(tensors, self.tensor_id_to_view_map)

    def bind_model(self, bind: Callable[[], None]) -> None:
        bind()

    def export_block_descriptors(self) -> dict[str, dict[str, Any]]:
        return self.ans_transfer.export() if self.ans_transfer is not None else {}

    def shm_host_ranges(self) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
        # Raw blocks are private host memory registered through ``host_pinner``.
        return [], []

    def release_gpu_blocks(self) -> None:
        """Drop every reference to this controller's GPU block allocations.

        Mirrors :meth:`AllocationBlockController.release_gpu_blocks` so compiled
        re-plan can free loader-1 GPU storage before rebuilding. Caller contract:
        only safe once no live tensor (e.g. ``param.data``) aliases these views.
        """
        self.block_map_gpu = {}
        self.gpu_block_view_map = {}
        self.label_to_tensor_views_map = {}
        self.tensor_id_to_view_map = {}

    def get_gpu_memory_bytes(self) -> int:
        """Get total GPU memory used by transfer blocks.

        Returns:
            Total GPU memory in bytes allocated for transfer blocks.
        """
        total_bytes = 0
        for block in self.block_map_gpu.values():
            total_bytes += block.numel() * block.element_size()
        return total_bytes + (self.ans_transfer.gpu_bytes if self.ans_transfer is not None else 0)


@instrumentable
class AllocationBlockController:
    def __init__(  # noqa: C901 - allocation and rollback form one construction transaction.
        self,
        allocation_ordered: dict[int, list[str]],
        device_gpu: torch.device,
        tensors_map: Mapping[int, torch.Tensor],
        strategy_map: dict[str, list[TensorStatistics]],
        label_to_block_id: dict[str, int],
        use_shm: bool = False,
        shm_block_name_map: dict[str, str] | None = None,
        block_name_fn: Callable[[int], str] | None = None,
        *,
        load_from_shm: bool = False,
        shm_owner: FlexibleSharedMemory | None = None,
        host_pinner: HostPinner,
        release_tensor_memory: bool = True,
        defer_shm: bool = False,
        compressed_labels: frozenset[str] = frozenset(),
        shared_gpu_blocks: SharedGpuBlocks | None = None,
    ) -> None:
        self.ans_transfer = cast("CpuAnsTransfer | None", None)
        self.block_map_cpu = {}  # label to cpu block
        self.label_to_cpu_tensor_id_map = {}
        self.device_cpu = "cpu"
        self.device_gpu = device_gpu
        self.device_gpu_str = self._format_device_str(device_gpu)
        self.shared_gpu_blocks = shared_gpu_blocks
        self.shared_ready = shared_gpu_blocks is None or not shared_gpu_blocks.defer_allocation
        self._shared_layout_key = uuid.uuid4().hex
        self._shared_model_binding: Callable[[], None] | None = None
        if shared_gpu_blocks is not None and use_shm:
            raise ValueError("gpu_blocks cannot be used with SHM")
        self.block_map_gpu: dict[int, torch.Tensor] = {}  # block_id to gpu block
        self.label_to_gpu_block = {}
        self.label_to_tensor_views_map: dict[str, list[torch.Tensor]] = {}
        self.gpu_block_view_map: dict[str, torch.Tensor] = {}
        self.tensor_id_to_view_map: dict[int, torch.Tensor] = {}
        self.use_shm = use_shm
        attach_existing = use_shm and load_from_shm
        # Treat the caller's profile map as input. Publishing names into it
        # incrementally would leave a failed construction looking complete to
        # a later retry.
        self.shm_block_name_map = dict(shm_block_name_map or {}) if attach_existing else {}
        self._block_name_fn = block_name_fn or (lambda index: f"ft_{os.getpid()}_{index}")
        self.host_pinner = host_pinner
        # When True (inference default), source weights are released as they are
        # copied into pinned CPU blocks. Compiled re-plan profiling disables this
        # so a second, destructive controller can be built from the same tensors.
        self.release_tensor_memory = release_tensor_memory
        # Every successfully returned block enters this sole ownership ledger.
        self._owned_blocks: list[AllocationBlock] = []
        self._construction_rollback = ConstructionRollback[AllocationBlock]()

        try:
            if shared_gpu_blocks is not None:
                shared_gpu_blocks._attach_client(self._shared_layout_key)  # noqa: SLF001
            if release_tensor_memory and not attach_existing:
                self._validate_source_storage(allocation_ordered, strategy_map, tensors_map)
            for index, (_block_id, layers) in enumerate(allocation_ordered.items()):
                shm_prefix = self._get_shm_prefix(index, layers)
                allocation_manager = AllocationManager(
                    shm_block_name_prefix=shm_prefix,
                    load_from_shm=attach_existing,
                    shm_owner=shm_owner,
                    pinned_memory=True,
                    host_pinner=self.host_pinner,
                    release_tensor_memory=self.release_tensor_memory,
                )
                for label in layers:
                    strategy = strategy_map[label]
                    if len(strategy) == 0:
                        continue
                    if shm_prefix is not None and label not in self.shm_block_name_map:
                        self.shm_block_name_map[label] = shm_prefix
                    block = allocation_manager.block()
                    block.defer_shm = defer_shm and not attach_existing
                    # A registered source would otherwise outlive its release; rollback rebuilds it from the block.
                    block.retire_source_pins = defer_shm or (release_tensor_memory and not attach_existing)
                    block.layout_only = attach_existing and label in compressed_labels
                    # Record ownership before allocation or map publication:
                    # allocate() is where CPU SHM is created/attached and may
                    # fail after acquiring the handle.
                    self._owned_blocks.append(block)
                    if release_tensor_memory and not attach_existing:
                        self._construction_rollback.record(block, strategy, tensors_map)
                    # _add_tensors calls block.allocate(), which may release each
                    # source tensor according to release_tensor_memory.
                    tensor_ids_list = self._add_tensors(label, strategy, tensors_map, block)
                    self.block_map_cpu[label] = block
                    self.label_to_cpu_tensor_id_map[label] = tensor_ids_list

                if shared_gpu_blocks is None:
                    gpu_block = allocation_manager.create_max_block(device=self.device_gpu_str)
                    self._owned_blocks.append(gpu_block)
                    for label in layers:
                        self.label_to_gpu_block[label] = gpu_block

            if shared_gpu_blocks is not None and shared_gpu_blocks.defer_allocation:
                _, needed_bytes = self._shared_slot_layout(allocation_ordered)
                shared_gpu_blocks._register_layout(  # noqa: SLF001 - internal pool/controller preparation
                    self._shared_layout_key,
                    needed_bytes,
                    partial(self._materialize_shared_slots, allocation_ordered, label_to_block_id),
                )
            else:
                if shared_gpu_blocks is not None:
                    self._bind_shared_gpu_slots(allocation_ordered, shared_gpu_blocks)
                self._project_gpu_views(label_to_block_id)
        except BaseException as primary_error:
            _log_construction_failure(primary_error)
            if shared_gpu_blocks is not None:
                shared_gpu_blocks._unregister_layout(self._shared_layout_key)  # noqa: SLF001
            self._recover_owned_blocks()
            self._clear_allocation_maps()
            self.shm_block_name_map.clear()
            if self._owned_blocks:
                self._attach_cleanup_controller(primary_error)
            elif shared_gpu_blocks is not None:
                shared_gpu_blocks._detach_client(self._shared_layout_key)  # noqa: SLF001
            raise

    def _get_shm_prefix(self, index: int, layers: list[str]) -> str | None:
        if not self.use_shm:
            return None
        for label in layers:
            if label in self.shm_block_name_map:
                return self.shm_block_name_map[label]
        return self._block_name_fn(index)

    @staticmethod
    def _validate_source_storage(
        allocation_ordered: dict[int, list[str]],
        strategy_map: dict[str, list[TensorStatistics]],
        tensors_map: Mapping[int, torch.Tensor],
    ) -> None:
        """Reject unsupported storage groups before any source tensor is released."""
        managed_ids = {
            id(tensors_map[info.tensor_id])
            for layers in allocation_ordered.values()
            for label in layers
            for info in strategy_map.get(label, ())
        }
        sources = {
            id(tensor): tensor
            for tensor in tensors_map.values()
            if not tensor.is_meta and tensor.layout == torch.strided
        }
        shared_ids = _RawTensorDataBinder._find_shared_storage_ids(sources)  # noqa: SLF001
        for tensor_id in managed_ids:
            if tensor_id in shared_ids:
                # Disjoint views are normal after release() transfers packed
                # CPU storage back to the model. Only overlap is unsupported.
                raise ValueError(
                    "Block loaders cannot preserve distinct tensor views sharing storage with overlapping byte regions "
                    f"(tensor ids {sorted(shared_ids[tensor_id])}); use the strategy loader"
                )

    def _recover_owned_blocks(self) -> None:
        """Restore sources, free every block that is no longer needed, and keep the rest owned for a retry."""
        protected_blocks, failed_releases = self._restore_construction_sources()
        if self.ans_transfer is not None:
            # A pending compressed restore still needs every decoder/output owner.
            if protected_blocks:
                raise RuntimeError("CPU-ANS construction recovery is incomplete; retry before releasing buffers")
            self.ans_transfer.close()
        retained_block_ids = {id(block) for block in (*protected_blocks, *failed_releases)}
        failed_releases += self._release_blocks(
            [block for block in self._owned_blocks if id(block) not in retained_block_ids],
            attempts=_CONSTRUCTION_CLEANUP_ATTEMPTS,
        )
        self._owned_blocks = [*protected_blocks, *failed_releases]

    def _restore_construction_sources(self) -> tuple[list[AllocationBlock], list[AllocationBlock]]:
        """Restore released sources, freeing each host block and its CPU-ANS payload as soon as it is restored.

        Returns:
            Blocks that pending restores still need, and restored blocks whose release failed. Both stay owned.
        """
        labels = {id(block): label for label, block in self.block_map_cpu.items()}
        failed_releases: list[AllocationBlock] = []

        def release(block: AllocationBlock) -> None:
            if self._release_blocks([block], attempts=_CONSTRUCTION_CLEANUP_ATTEMPTS):
                failed_releases.append(block)
            else:
                self._owned_blocks = [owned for owned in self._owned_blocks if owned is not block]
            label = labels.get(id(block))
            if self.ans_transfer is not None and label is not None:
                self.ans_transfer.release_restored(label)

        protected_blocks = self._construction_rollback.restore(attempts=_CONSTRUCTION_CLEANUP_ATTEMPTS, release=release)
        return protected_blocks, failed_releases

    @staticmethod
    def _release_blocks(
        blocks: list[AllocationBlock],
        *,
        attempts: int,
    ) -> list[AllocationBlock]:
        """Release owned blocks with bounded retries for staged teardown."""
        pending = list(reversed(blocks))
        for _attempt in range(attempts):
            if not pending:
                break
            failed: list[AllocationBlock] = []
            for block in pending:
                try:
                    block.release()
                except BaseException:
                    # Construction cleanup must never replace the primary
                    # failure. Failed staged handles remain reachable below.
                    LOGGER.warning("Failed to release allocation block during cleanup", exc_info=True)
                    failed.append(block)
            pending = failed
        pending.reverse()
        return pending

    def _attach_cleanup_controller(
        self,
        primary_error: BaseException,
        cleanup_error: BaseException | None = None,
    ) -> None:
        """Keep retryable handles reachable without replacing the primary error."""
        try:
            primary_error.__dict__["_flextensor_cleanup_controller"] = self
            if cleanup_error is not None:
                primary_error.__dict__["_flextensor_cleanup_error"] = cleanup_error
            add_note = getattr(primary_error, "add_note", None)
            if callable(add_note):
                add_note(
                    "FlexTensor construction cleanup is incomplete; call "
                    "exception._flextensor_cleanup_controller.shutdown() to retry it."
                )
        except BaseException:
            LOGGER.exception("Could not attach retryable cleanup handles to the primary error")

    def _clear_allocation_maps(self) -> None:
        self.block_map_cpu.clear()
        self.label_to_cpu_tensor_id_map.clear()
        self.block_map_gpu.clear()
        self.label_to_gpu_block.clear()
        self.label_to_tensor_views_map.clear()
        self.gpu_block_view_map.clear()
        self.tensor_id_to_view_map.clear()

    def _project_gpu_views(self, label_to_block_id: dict[str, int]) -> None:
        for label, cpu_block in self.block_map_cpu.items():
            gpu_block = self.label_to_gpu_block[label]
            gpu_tensor_views, gpu_block_view = cpu_block.project_views(gpu_block)
            self.label_to_tensor_views_map[label] = gpu_tensor_views
            self.block_map_gpu[label_to_block_id[label]] = gpu_block_view
            self.gpu_block_view_map[label] = gpu_block_view
        self.prepare_tensor_id_to_view_mapping()

    def defer_model_binding(self, bind: Callable[[], None]) -> None:
        self._shared_model_binding = bind

    def _materialize_shared_slots(
        self, allocation_ordered: dict[int, list[str]], label_to_block_id: dict[str, int]
    ) -> None:
        if self.shared_gpu_blocks is None:
            raise RuntimeError("Deferred binding requires a shared pool")
        self._bind_shared_gpu_slots(allocation_ordered, self.shared_gpu_blocks)
        self._project_gpu_views(label_to_block_id)
        if self.ans_transfer is not None:
            if self.ans_transfer.stream is None:
                raise RuntimeError("Deferred ANS transfer stream is unavailable")
            self.ans_transfer.prepare(self.ans_transfer.stream, slots_ready=True)
        if self._shared_model_binding is not None:
            self._shared_model_binding()
            self._shared_model_binding = None
        self._construction_rollback.commit()
        self.shared_ready = True

    def _shared_slot_layout(
        self, allocation_ordered: dict[int, list[str]]
    ) -> tuple[list[tuple[list[str], int, int]], int]:
        """Size each physical slot for its largest packed layer."""
        alignment = _DEFAULT_PACKED_TENSOR_ALIGNMENT_BYTES
        layouts: list[tuple[list[str], int, int]] = []
        offset = 0
        for layers in allocation_ordered.values():
            sizes: dict[str, int] = {}
            for label in layers:
                cpu_block = self.block_map_cpu.get(label)
                if cpu_block is not None and cpu_block.block is not None:
                    sizes[label] = int(cpu_block.block.numel())
            if not sizes:
                continue
            labels = list(sizes)
            nbytes = max(sizes.values())
            layouts.append((labels, offset, nbytes))
            offset += (nbytes + alignment - 1) // alignment * alignment if alignment > 1 else nbytes
        return layouts, offset

    def _bind_shared_gpu_slots(
        self, allocation_ordered: dict[int, list[str]], shared_gpu_blocks: SharedGpuBlocks
    ) -> None:
        layouts, needed_bytes = self._shared_slot_layout(allocation_ordered)
        storage = shared_gpu_blocks.ensure_storage(needed_bytes)
        for labels, slot_offset, nbytes in layouts:
            gpu_block = AllocationBlock.wrap_storage(
                storage,
                slot_offset,
                nbytes,
                host_pinner=self.host_pinner,
                device=self.device_gpu_str,
            )
            self._owned_blocks.append(gpu_block)
            for label in labels:
                self.label_to_gpu_block[label] = gpu_block

    def _add_tensors(
        self,
        label: str,
        strategy: list[TensorStatistics],
        tensors_map: Mapping[int, torch.Tensor],
        block: AllocationBlock,
    ) -> list[int]:
        """Add tensors from strategy to an allocation block.

        Collects tensors referenced by the strategy, deduplicates by tensor ID,
        adds them to the allocation block, and allocates the block memory.
        Allocation releases each original tensor's storage after copying.

        Args:
            label: Layer label identifying this tensor group.
            strategy: List of TensorStatistics describing tensors to add.
            tensors_map: Mapping from tensor IDs to actual tensors.
            block: AllocationBlock to add tensors to and allocate.

        Returns:
            List of corresponding tensor IDs in the same order.

        Example:
            >>> block = allocation_manager.block()
            >>> ids = self._add_tensors("layer.0", strategy, tensors_map, block)
        """
        unique_tensor_ids: set[int] = set()
        tensor_ids_list: list[int] = []
        for tensor_info in strategy:
            tensor_id = tensor_info.tensor_id
            # TODO: after consolidating stats, remove unique_tensor_ids
            if tensor_id in unique_tensor_ids:
                continue
            unique_tensor_ids.add(tensor_id)

            tensor = tensors_map[tensor_id]
            tensor_ids_list.append(tensor_id)
            block.add(tensor)
        _views = block.allocate()
        return tensor_ids_list

    def _format_device_str(self, device_gpu: torch.device) -> str:
        """Format a torch device to its string representation.

        Args:
            device_gpu: The torch.device to format (e.g., cuda:0, cuda, cpu).

        Returns:
            String representation of the device, including index if present
            (e.g., "cuda:0" or "cuda").
        """
        device_str = str(device_gpu.type)
        if device_gpu.index is not None:
            device_str += ":" + str(device_gpu.index)
        return device_str

    def prepare_tensor_id_to_view_mapping(self) -> None:
        self.tensor_id_to_view_map = {}
        for label, views in self.label_to_tensor_views_map.items():
            tensor_ids = self.label_to_cpu_tensor_id_map[label]
            for tensor_id, view in zip(tensor_ids, views, strict=False):
                self.tensor_id_to_view_map[tensor_id] = view

    def get_tensor_id_to_view_mapping(self) -> dict[int, torch.Tensor]:
        """Expose CPU metadata views until deferred GPU binding completes."""
        if not self.shared_ready and not self.tensor_id_to_view_map:
            return {
                tensor_id: view
                for label, block in self.block_map_cpu.items()
                for tensor_id, view in zip(self.label_to_cpu_tensor_id_map[label], block.views, strict=True)
            }
        return self.tensor_id_to_view_map

    def schedule_transfer(self, label: str, non_blocking: bool = True) -> None:
        if self.ans_transfer is not None and self.ans_transfer.enqueue(label):
            return
        cpu_block = self.block_map_cpu[label]
        gpu_block_view = self.gpu_block_view_map[label]
        cpu_block.copy_to(gpu_block_view, non_blocking=non_blocking)

    def commit_construction(self) -> None:
        """Keep deferred ANS recovery until the pool binds its final GPU targets."""
        if self.shared_ready or self.ans_transfer is None:
            self._construction_rollback.commit()

    def restore_deferred_sources(self) -> None:
        """Restore sources before deferred binding completes, retaining buffers on failure.

        Raises:
            RuntimeError: If recovery is incomplete; retry before releasing buffers.
        """
        if self._construction_rollback.restore(attempts=_CONSTRUCTION_CLEANUP_ATTEMPTS):
            raise RuntimeError("Deferred CPU-ANS source recovery is incomplete; retry before releasing buffers")

    def cancel_construction_recovery(self) -> None:
        """Cancel recovery only after every discarded loader-backed tensor is detached."""
        self._construction_rollback.commit()

    @property
    def holds_sole_source(self) -> bool:
        return self.ans_transfer is not None

    def restore_tensor_data(self, tensors: Mapping[int, torch.Tensor]) -> None:
        if self.ans_transfer is not None:
            if not self.shared_ready:
                # No model binding or ANS source retirement happened before pool allocation.
                # On a failed deferred bind, the retained construction ledger performs recovery.
                self.restore_deferred_sources()
                return
            _restore_ans_sources(self, tensors)
            return
        for label, block in self.block_map_cpu.items():
            tensor_ids = self.label_to_cpu_tensor_id_map[label]
            if not self.shared_ready:
                for tensor_id, view in zip(tensor_ids, block.views, strict=True):
                    set_tensor_data(tensors[tensor_id], view)
                continue
            _restore_packed_sources(
                tensors, tensor_ids, block.views, self.tensor_id_to_view_map, copy=block.shm_block is not None
            )

    def discard_tensor_data(self, tensors: Mapping[int, torch.Tensor]) -> None:
        _discard_loader_sources(tensors, self.tensor_id_to_view_map)
        # Deferred ANS recovery must not reconstruct an explicitly discarded model.
        # Cancel it only after every loader-backed tensor has been detached.
        self.cancel_construction_recovery()

    def bind_model(self, bind: Callable[[], None]) -> None:
        if self.shared_ready:
            bind()
        else:
            self.defer_model_binding(bind)

    def export_block_descriptors(self) -> dict[str, dict[str, Any]]:
        return self.ans_transfer.export() if self.ans_transfer is not None else {}

    def abort_construction(self, primary_error: BaseException | None = None) -> None:
        """Restore source tensors and release resources after handoff failure."""
        if primary_error is not None:
            _log_construction_failure(primary_error)
        try:
            self.shutdown()
        except BaseException as cleanup_error:
            if primary_error is not None:
                self._attach_cleanup_controller(primary_error, cleanup_error)
            raise

    def shutdown(self) -> None:
        if self.ans_transfer is not None:
            self.ans_transfer.synchronize()
        if self.shared_gpu_blocks is not None:
            self.shared_gpu_blocks._unregister_layout(self._shared_layout_key)  # noqa: SLF001
        self._shared_model_binding = None
        self._recover_owned_blocks()
        # Released blocks have no views; retries must use the ownership ledger, not stale lookup maps.
        self._clear_allocation_maps()
        if self._owned_blocks:
            raise RuntimeError(
                f"AllocationBlockController cleanup remains incomplete for {len(self._owned_blocks)} block(s)"
            )
        if self.shared_gpu_blocks is not None:
            self.shared_gpu_blocks._detach_client(self._shared_layout_key)  # noqa: SLF001

    def release_gpu_blocks(self) -> None:
        """Drop references to GPU blocks once no live tensor aliases them."""
        gpu_block_ids = {id(block) for block in self.label_to_gpu_block.values()}
        self._owned_blocks = [block for block in self._owned_blocks if id(block) not in gpu_block_ids]
        self.label_to_gpu_block = {}
        self.block_map_gpu = {}
        self.gpu_block_view_map = {}
        self.label_to_tensor_views_map = {}
        self.tensor_id_to_view_map = {}

    def shm_host_ranges(self) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
        """Return the address ranges of this controller's SHM host memory: segments this process created, and segments
        it attached to, which sit wherever the process that created them placed them.

        SHM host blocks and CPU-ANS SHM payloads are registered by their segments, not by ``host_pinner``.
        """
        created: list[tuple[int, int]] = []
        attached: list[tuple[int, int]] = []
        for block in self.block_map_cpu.values():
            if block.shm_block is not None and block.block is not None and block.block.device.type == "cpu":
                ranges = created if block.is_memory_creator else attached
                ranges.append((block.block.data_ptr(), block.block.data_ptr() + block.block.numel()))
        if self.ans_transfer is not None:
            ans_created, ans_attached = self.ans_transfer.shm_host_ranges()
            created += ans_created
            attached += ans_attached
        return created, attached

    def get_gpu_memory_bytes(self) -> int:
        """Get total GPU memory used by transfer blocks.

        Returns:
            Total GPU memory in bytes allocated for transfer blocks.
        """
        seen_ptrs: set[int] = set()
        total_bytes = 0
        for gpu_block_view in self.block_map_gpu.values():
            # Use untyped_storage().nbytes() to get the full underlying allocation size,
            # not just the view size (views share storage with the full GPU block).
            # Unique slots packed into one uint8 must not be counted N times.
            ptr = gpu_block_view.untyped_storage().data_ptr()
            if ptr in seen_ptrs:
                continue
            seen_ptrs.add(ptr)
            total_bytes += gpu_block_view.untyped_storage().nbytes()
        return total_bytes + (self.ans_transfer.gpu_bytes if self.ans_transfer is not None else 0)


class PreallocatedLoader(Loader):
    device_gpu: torch.device
    label_to_block_id: dict[str, int]
    transfer_to_compute_map: dict[str, str]
    transfer_stream: torch.cuda.Stream
    first_layer_label: str | None
    _transfer_runtime: CudaTransferRuntime

    def __init__(
        self,
        allocation_controller: AllocationBlockController | RawBlockController,
        offload_timing_collector: "OffloadTimingCollector | None" = None,
        piecewise_prefetch_policy: "PiecewisePrefetchPolicy | None" = None,
    ):
        self.allocation_controller = allocation_controller
        self.offload_timing_collector = offload_timing_collector or OffloadTimingCollector(enabled=False)
        self.piecewise_prefetch_policy = piecewise_prefetch_policy or PiecewisePrefetchPolicy()
        self._active_label: str | None = None
        self._last_entered_label: str | None = None

    def _timed_transfer(self, label: str) -> None:
        """Copy ``label``'s block, recording its start for the timing collector."""
        # A method, not a per-call closure: beartype.claw wraps every nested def each time it is defined.
        self.offload_timing_collector.record_transfer_start(label, self.transfer_stream)
        self.allocation_controller.schedule_transfer(label)

    def _starts_forward(self, label: str) -> bool:
        """Return whether entering ``label`` starts a pass or recovers an unfinished one.

        Entering the first trap again after it exited, before any other trap, replays the
        current pass. Entering it while it never exited recovers from an aborted forward.
        """
        if self._memory_claim_pending:
            return True
        if label != self.first_layer_label:
            return False
        replay = self._transfer_runtime.is_active and self._last_entered_label == label and self._active_label is None
        return not replay

    def _record_window_end(self) -> None:
        label = getattr(self, "_active_label", None)
        if label is not None:
            self.offload_timing_collector.record_window_end(label)

    @abstractmethod
    def preload(self) -> None:
        """
        Method to pre-load tensors or data blocks as per loader strategy.
        """

    @abstractmethod
    def prepare(self) -> None:
        """
        Prepare the loader for transfers or computation.
        """

    def sync_prev_onload(self) -> None:
        """Make the current compute stream wait for prior transfer work."""
        raise NotImplementedError

    def join_after_forward(self) -> None:
        """Join transfer work at an integration-defined forward boundary."""
        raise NotImplementedError

    def shutdown(self) -> None:
        gpu_blocks = getattr(self, "gpu_blocks", None)
        if gpu_blocks is not None:
            gpu_blocks.detach_owner(self)
        self.allocation_controller.shutdown()

    def _quiesce_for_source_restore(self) -> None:
        """Retire implicit forward state after output consumers have synchronized.

        Called only at a source-restoration boundary, not between partial forwards.
        An explicit claim still owns the model; restoration must wait for its exit.
        """
        pool = self.gpu_blocks
        if pool is not None:
            if self._memory_claim_depth:
                raise RuntimeError("Cannot restore CPU-ANS weights during an active memory claim; exit the claim first")
            pool._check_restore_owner(  # noqa: SLF001 - validates the internal source handoff.
                self, restore_owner=self.allocation_controller.ans_transfer
            )
        # A previous shutdown attempt may have closed the runtime after restoring
        # every tensor but before controller cleanup completed. Do not join it again.
        if self._transfer_runtime.is_active:
            self._transfer_runtime.join()
        if isinstance(self, (PreallocatedBatchTransferTensorLoader, PreallocatedBatchTransferTensorLoaderReordered)):
            self.scheduled_transfers.clear()
        self.piecewise_prefetch_policy.reset()
        if pool is not None:
            # Direct calls that miss the last trap can stack implicit leases.
            # abort_forward is owner-specific: never revoke a foreign reservation.
            pool.abort_forward(self, release_all=True)

    def claim_memory(self, *, prepare_weights: bool = True) -> Any:
        """Hold shared storage, optionally filling full-model weights before entry."""
        return self._memory_claim(prepare_weights=prepare_weights)

    def forward_memory(self) -> Any:
        """Hold storage across the whole forward, preserving pipelined loading."""
        return self._memory_claim(prepare_weights=False)

    @contextmanager
    def _memory_claim(self, *, prepare_weights: bool) -> Any:
        pool = getattr(self, "gpu_blocks", None)
        if pool is None:
            raise RuntimeError("claim_memory() requires a shared GPU pool")
        valid = pool.begin_forward(self)
        if self._memory_claim_depth == 0:
            self._memory_claim_pending = True
        self._memory_claim_depth += 1
        try:
            previous = pool.take_previous_owner()
            if previous is not None:
                previous.join_after_forward()
            if prepare_weights and self._unique_resident and not valid and not self._finish_pending_unique_fill():
                self._fill_all_unique_slots()
                pool.mark_filled(self)
            yield
            if self._memory_claim_depth == 1:
                self._finish_pending_unique_fill()
        except BaseException:
            # Close pending transfers before dropping an aborted exclusive lease.
            self._transfer_runtime.join()
            if isinstance(
                self, (PreallocatedBatchTransferTensorLoader, PreallocatedBatchTransferTensorLoaderReordered)
            ):
                self.scheduled_transfers.clear()
            self.piecewise_prefetch_policy.reset()
            pool.abort_forward(self, release_all=self._memory_claim_depth == 1)
            self._memory_claim_pending = True
            raise
        else:
            pool.end_forward(self)
        finally:
            self._memory_claim_depth -= 1
            if self._memory_claim_depth == 0:
                self._memory_claim_pending = False

    def release_memory(self) -> None:
        """
        Release memory.
        """
        return None

    def get_gpu_memory_bytes(self) -> int:
        """Get total GPU memory used by transfer blocks.

        Delegates to the block controller to compute GPU memory usage.

        Returns:
            Total GPU memory in bytes allocated for transfer blocks.
        """
        return self.allocation_controller.get_gpu_memory_bytes()

    def _init_unique_residency(
        self,
        *,
        unique_resident: bool,
        gpu_blocks: SharedGpuBlocks | None,
        pipelined_fill: bool = False,
    ) -> None:
        """Attach exclusive-residency state used by the batch loaders."""
        self.gpu_blocks = gpu_blocks
        self._unique_resident = bool(unique_resident)
        self._pipelined_fill = bool(pipelined_fill) and self._unique_resident
        self._private_slots_valid = False
        self._skip_h2d_this_forward = False
        self._memory_claim_depth = 0
        self._memory_claim_pending = False
        self._skip_schedule_this_forward = False

    def _fill_all_unique_slots(self, *, record_events: bool = False) -> None:
        """Copy each unique slot, joining before return unless record_events is set.

        With events, each consuming trap waits for its own copy before compute."""
        ordered = sorted(self.label_to_block_id.items(), key=lambda item: item[1])
        if not ordered:
            return
        device = self.device_gpu
        is_cuda = isinstance(device, torch.device) and device.type == "cuda"
        if not is_cuda:
            for label, _block_id in ordered:
                self.allocation_controller.schedule_transfer(label, non_blocking=False)
            return
        tc = self.offload_timing_collector
        pp = self.piecewise_prefetch_policy
        self._transfer_runtime.begin()
        for label, block_id in ordered:
            compute_label = self.transfer_to_compute_map.get(label, label)
            ticket = self._transfer_runtime.submit(
                block_id,
                partial(self._timed_transfer, label),
                trace_label=f"schedule={label} consume={compute_label}",
            )
            if record_events:
                reordered = cast("PreallocatedBatchTransferTensorLoaderReordered", self)
                reordered.scheduled_transfers.setdefault(compute_label, []).append(ticket)
                pp.on_schedule(schedule_label=label, compute_label=compute_label)
            tc.record_transfer_end(label, self.transfer_stream)
        if not record_events:
            self._transfer_runtime.join()

    def _prepare_unique_residency(self) -> bool:
        """Fill private bulk slots now; defer shared and pipelined fills to a forward.

        Return True to skip the ordinary constructor preload."""
        if self.gpu_blocks is not None:
            return True
        if not getattr(self, "_unique_resident", False):
            return False
        if self._pipelined_fill:
            return True
        self._fill_all_unique_slots()
        self._private_slots_valid = True
        return True

    def _finish_pending_unique_fill(self) -> bool:
        """Complete a partial prefetched pass without copying its slots again."""
        if not (
            self._unique_resident
            and self._pipelined_fill
            and self._skip_schedule_this_forward
            and self._transfer_runtime.is_active
        ):
            return False
        self._transfer_runtime.join()
        reordered = cast("PreallocatedBatchTransferTensorLoaderReordered", self)
        reordered.scheduled_transfers.clear()
        self.piecewise_prefetch_policy.reset()
        self._skip_schedule_this_forward = False
        self._skip_h2d_this_forward = True
        if self.gpu_blocks is not None:
            self.gpu_blocks.mark_filled(self)
        else:
            self._private_slots_valid = True
        return True

    def _claim_forward_residency(self) -> None:
        """Claim shared slots and refill invalid full-model packs.

        Bulk fill joins before compute. Prefetch enqueues all copies here and
        waits per consuming trap; neither mode reschedules the same fill."""
        gpu_blocks = getattr(self, "gpu_blocks", None)
        unique_resident = getattr(self, "_unique_resident", False)
        slots_valid = gpu_blocks.begin_forward(self) if gpu_blocks is not None else self._private_slots_valid
        if gpu_blocks is not None:
            # The context owns the lease; trap boundaries must not consume it.
            if self._memory_claim_depth:
                gpu_blocks.end_forward(self)
            previous = gpu_blocks.take_previous_owner()
            if previous is not None:
                previous.join_after_forward()

        self._memory_claim_pending = False
        if not unique_resident:
            if gpu_blocks is not None:
                self.preload()
            self._skip_h2d_this_forward = False
            self._skip_schedule_this_forward = False
            return
        if slots_valid:
            self._skip_h2d_this_forward = True
            self._skip_schedule_this_forward = False
            return
        if self._pipelined_fill:
            self._fill_all_unique_slots(record_events=True)
            self._skip_h2d_this_forward = False
            self._skip_schedule_this_forward = True
            return
        self._fill_all_unique_slots()
        if gpu_blocks is not None:
            gpu_blocks.mark_filled(self)
        self._skip_h2d_this_forward = True
        self._skip_schedule_this_forward = False

    def _complete_forward_residency(self) -> None:
        """Mark unique slots valid after a completed last-layer join."""
        self._skip_schedule_this_forward = False
        if self._unique_resident:
            self._skip_h2d_this_forward = True
        gpu_blocks = getattr(self, "gpu_blocks", None)
        if gpu_blocks is not None:
            if self._memory_claim_depth:
                if self._unique_resident:
                    gpu_blocks.mark_filled(self)
            else:
                gpu_blocks.end_forward(self, filled=self._unique_resident)
            return
        if getattr(self, "_unique_resident", False):
            self._private_slots_valid = True


@instrumentable
class PreallocatedBatchTransferTensorLoader(PreallocatedLoader):
    def __init__(
        self,
        layer_stats: list[LayerStatistics],
        device_gpu: torch.device,
        label_to_block_id: dict[str, int],
        transfer_to_compute_map: dict[str, str],
        allocation_controller: AllocationBlockController | RawBlockController,
        offload_timing_collector: "OffloadTimingCollector | None" = None,
        piecewise_prefetch_policy: "PiecewisePrefetchPolicy | None" = None,
        unique_resident: bool = False,
        gpu_blocks: SharedGpuBlocks | None = None,
        pipelined_fill: bool = False,
    ) -> None:
        if pipelined_fill:
            raise ValueError(
                "pipelined_fill needs PreallocatedBatchTransferTensorLoaderReordered: "
                "this loader waits in exit(), after compute has already read the weights."
            )
        super().__init__(
            allocation_controller,
            offload_timing_collector=offload_timing_collector,
            piecewise_prefetch_policy=piecewise_prefetch_policy,
        )
        self.device_gpu = device_gpu
        self.cpu_to_gpu_map: dict[int, torch.Tensor] = {}

        self.label_to_block_id = label_to_block_id
        self.transfer_to_compute_map = transfer_to_compute_map

        self._transfer_runtime = CudaTransferRuntime(device_gpu)
        self.transfer_stream = self._transfer_runtime.transfer_stream
        self.scheduled_transfers: dict[str, TransferTicket] = {}
        self._compute_to_block_ids = _compute_to_block_ids(label_to_block_id, transfer_to_compute_map)
        ans = getattr(allocation_controller, "ans_transfer", None)
        if ans is not None:
            ans.prepare(
                self.transfer_stream,
                slots_ready=isinstance(allocation_controller, RawBlockController) or allocation_controller.shared_ready,
            )

        self.first_layer_label: str | None = None
        self.last_layer_label: str | None = None

        if layer_stats:
            self.first_layer_label = layer_stats[0].label
            self.last_layer_label = layer_stats[-1].label

        self.preload_transfers = find_transfers_for_preload(self.transfer_to_compute_map, layer_stats)
        self._init_unique_residency(unique_resident=unique_resident, gpu_blocks=gpu_blocks)
        self.prepare()

    @_compiler_disable
    def sync_prev_onload(self) -> None:
        """Make the current compute stream wait for prior transfer work."""
        torch.cuda.current_stream().wait_stream(self.transfer_stream)

    @_compiler_disable
    def preload(self) -> None:
        if not self.preload_transfers:
            return
        self._transfer_runtime.begin()
        for label in self.preload_transfers:
            block_id = self.label_to_block_id[label]
            self._transfer_runtime.submit(
                block_id,
                partial(self.allocation_controller.schedule_transfer, label),
                trace_label=f"schedule={label} consume={self.transfer_to_compute_map[label]}",
            )
        self._transfer_runtime.join()

    def prepare(self) -> None:
        if self._prepare_unique_residency():
            return
        self.preload()

    @_compiler_disable
    def enter(self, label: str) -> None:
        tc = self.offload_timing_collector
        pp = self.piecewise_prefetch_policy
        starts_forward = self._starts_forward(label)
        self._active_label = label
        self._last_entered_label = label

        if starts_forward:
            recovering = self._transfer_runtime.is_active
            if recovering:
                pending_count = len(self.scheduled_transfers)
                self._transfer_runtime.join()
                LOGGER.debug(
                    "%s: abort recovery — joined transfer stream and clearing %d scheduled entries",
                    type(self).__name__,
                    pending_count,
                )
                self.scheduled_transfers.clear()

            tc.on_pass_start()
            pp.reset()
            self._claim_forward_residency()

        if getattr(self, "_skip_h2d_this_forward", False):
            tc.record_compute_start(label)
            return

        if not self._transfer_runtime.is_active:
            self._transfer_runtime.begin()

        if label not in self.label_to_block_id:
            tc.record_compute_start(label)
            return

        block_id = self.label_to_block_id[label]
        pending = self._transfer_runtime.pending_ticket(block_id)
        if pending is not None and pending is self.scheduled_transfers.get(label):
            tc.record_compute_start(label)
            return

        self.scheduled_transfers[label] = self._transfer_runtime.submit(
            block_id,
            partial(self._timed_transfer, label),
            trace_label=f"schedule={label} consume={self.transfer_to_compute_map[label]}",
        )
        pp.on_schedule(schedule_label=label, compute_label=label)
        tc.record_transfer_end(label, self.transfer_stream)
        tc.record_compute_start(label)

    @_compiler_disable
    def exit(self, label: str) -> None:
        tc = self.offload_timing_collector
        pp = self.piecewise_prefetch_policy

        # Record compute_end BEFORE the wait so compute_ms reflects
        # pure forward work, not forward + stall.
        tc.record_compute_end(label)
        self._active_label = None

        ticket = self.scheduled_transfers.get(label)
        if ticket is not None:
            tc.record_wait_start(label)
            self._transfer_runtime.wait_ready(ticket)
            pp.on_wait(label)
            tc.record_wait_end(label)

        slots = self._compute_to_block_ids.get(label)
        if self._transfer_runtime.is_active and slots:
            for slot in slots:
                self._transfer_runtime.finish_use(slot)
        else:
            torch.cuda.current_stream().record_event()

        # Cross-iteration sync: record event on transfer stream after last layer.
        # Also serves as the final join to bring the transfer stream back to the
        # compute stream, required for CUDA graph capture completeness.
        if label == self.last_layer_label:
            from flextensor.piecewise_prefetch_policy import PiecewisePrefetchPolicyError

            if self._transfer_runtime.is_active:
                self._transfer_runtime.join()

            # Clear maps even if strict policy raises (same contract as
            # join_after_forward) so capture-session handles never leak.
            policy_error: BaseException | None = None
            try:
                pp.on_piece_join(at_last_layer=True)
            except PiecewisePrefetchPolicyError as exc:
                policy_error = exc

            # After join: drop completion maps (incl. scheduled_transfers).
            self.scheduled_transfers.clear()
            self._complete_forward_residency()

            if policy_error is not None:
                raise policy_error

    @_compiler_disable
    def join_after_forward(self) -> None:
        """Join transfer_stream back to compute_stream at end of forward / piece.

        Call before CUDA-graph ``capture_end`` (FULL once, PIECEWISE every piece)
        so forked H2D is not left unjoined. Under PIECEWISE, last-layer ``exit()``
        alone is not enough — earlier pieces never reach it.

        Always clears transfer/event maps (even when the join itself is skipped):
        capture-session event handles are invalid across piece/iteration
        boundaries. Safe at end of forward / piece — not mid-forward.

        The piecewise-prefetch policy check runs first for diagnostics, but the
        stream join and map clears always run afterward — even if the policy
        raises in strict mode — otherwise ``capture_end`` fails with
        ``cudaErrorStreamCaptureUnjoined``.
        """
        from flextensor.piecewise_prefetch_policy import PiecewisePrefetchPolicyError

        pp = self.piecewise_prefetch_policy
        policy_error: BaseException | None = None
        try:
            pp.on_piece_join(at_last_layer=False)
        except PiecewisePrefetchPolicyError as exc:
            policy_error = exc

        self._record_window_end()
        self._transfer_runtime.join()
        self.scheduled_transfers.clear()

        if policy_error is not None:
            raise policy_error

    def release_memory(self) -> None:
        pass

    def shutdown(self) -> None:
        self._transfer_runtime.close()
        super().shutdown()


@instrumentable
class PreallocatedBatchTransferTensorLoaderReordered(PreallocatedLoader):
    def __init__(
        self,
        layer_stats: list[LayerStatistics],
        device_gpu: torch.device,
        label_to_block_id: dict[str, int],
        transfer_to_compute_map: dict[str, str],
        allocation_controller: AllocationBlockController | RawBlockController,
        offload_timing_collector: "OffloadTimingCollector | None" = None,
        piecewise_prefetch_policy: "PiecewisePrefetchPolicy | None" = None,
        unique_resident: bool = False,
        gpu_blocks: SharedGpuBlocks | None = None,
        pipelined_fill: bool = False,
    ) -> None:
        super().__init__(
            allocation_controller,
            offload_timing_collector=offload_timing_collector,
            piecewise_prefetch_policy=piecewise_prefetch_policy,
        )
        self.device_gpu = device_gpu
        self.cpu_to_gpu_map: dict[int, torch.Tensor] = {}

        self.label_to_block_id = label_to_block_id
        self.transfer_to_compute_map = transfer_to_compute_map

        self._transfer_runtime = CudaTransferRuntime(device_gpu)
        self.transfer_stream = self._transfer_runtime.transfer_stream
        self.scheduled_transfers: dict[str, list[TransferTicket]] = {}
        self._last_ticket_by_trigger: dict[str, TransferTicket] = {}
        self._compute_to_block_ids = _compute_to_block_ids(label_to_block_id, transfer_to_compute_map)
        self._preloaded_compute_labels: set[str] = set()
        ans = getattr(allocation_controller, "ans_transfer", None)
        if ans is not None:
            ans.prepare(
                self.transfer_stream,
                slots_ready=isinstance(allocation_controller, RawBlockController) or allocation_controller.shared_ready,
            )

        # Track iteration boundary for CUDA graph capture
        self.first_layer_label: str | None = None
        self.last_layer_label: str | None = None

        if layer_stats:
            self.first_layer_label = layer_stats[0].label
            self.last_layer_label = layer_stats[-1].label

        self.preload_transfers = find_transfers_for_preload(self.transfer_to_compute_map, layer_stats)
        self._init_unique_residency(
            unique_resident=unique_resident,
            gpu_blocks=gpu_blocks,
            pipelined_fill=pipelined_fill,
        )
        self.prepare()

    @_compiler_disable
    def sync_prev_onload(self) -> None:
        """Make the current compute stream wait for prior transfer work."""
        torch.cuda.current_stream().wait_stream(self.transfer_stream)

    @_compiler_disable
    def preload(self) -> None:
        if not self.preload_transfers:
            return
        self._transfer_runtime.begin()
        for label, compute_label in self.preload_transfers.items():
            block_id = self.label_to_block_id[label]
            self._transfer_runtime.submit(
                block_id,
                partial(self.allocation_controller.schedule_transfer, label),
                trace_label=f"schedule={label} consume={compute_label}",
            )
            self._preloaded_compute_labels.add(compute_label)
        self._transfer_runtime.join()

    def prepare(self) -> None:
        if self._prepare_unique_residency():
            return
        self.preload()

    @_compiler_disable
    def enter(self, label: str) -> None:
        tc = self.offload_timing_collector
        pp = self.piecewise_prefetch_policy
        starts_forward = self._starts_forward(label)
        self._active_label = label
        self._last_entered_label = label

        if starts_forward:
            recovering = self._transfer_runtime.is_active
            if recovering:
                pending_count = len(self.scheduled_transfers)
                self._transfer_runtime.join()
                LOGGER.debug(
                    "%s: abort recovery — joined transfer stream and clearing %d scheduled entries",
                    type(self).__name__,
                    pending_count,
                )
                self.scheduled_transfers.clear()

            tc.on_pass_start()
            pp.reset()
            self._claim_forward_residency()

        if getattr(self, "_skip_h2d_this_forward", False):
            tc.record_compute_start(label)
            return

        if not self._transfer_runtime.is_active:
            self._transfer_runtime.begin()

        if label in self._preloaded_compute_labels:
            pp.on_wait(label)

        # Wait for the transfer that provides this layer's data before compute reads it.
        self._wait_for_layer(label)

        # Pipelined fill already issued every slot at claim, so there is
        # nothing left to schedule per trap.
        if label not in self.label_to_block_id or self._skip_schedule_this_forward:
            tc.record_compute_start(label)
            return

        self._schedule_block_transfer(label)

        # Identity plans copy on demand, including the first trap.
        if self.transfer_to_compute_map[label] == label:
            self._wait_for_layer(label)

        tc.record_compute_start(label)

    def _wait_for_layer(self, label: str) -> None:
        tickets = self.scheduled_transfers.pop(label, None)
        if not tickets:
            return
        self.offload_timing_collector.record_wait_start(label)
        for ticket in tickets:
            self._transfer_runtime.wait_ready(ticket)
        self.piecewise_prefetch_policy.on_wait(label)
        self.offload_timing_collector.record_wait_end(label)

    def _schedule_block_transfer(self, label: str) -> None:
        """Issue the rolling-block H2D transfer for ``label`` on the transfer stream.

        A trigger replayed before its consumer runs does not schedule its transfer again.
        """
        tc = self.offload_timing_collector
        pp = self.piecewise_prefetch_policy
        block_id = self.label_to_block_id[label]
        compute_label = self.transfer_to_compute_map[label]
        pending = self._transfer_runtime.pending_ticket(block_id)
        if (
            pending is not None
            and pending is self._last_ticket_by_trigger.get(label)
            and any(ticket is pending for ticket in self.scheduled_transfers.get(compute_label, ()))
        ):
            return

        ticket = self._transfer_runtime.submit(
            block_id,
            partial(self._timed_transfer, label),
            trace_label=f"schedule={label} consume={compute_label}",
        )
        tc.record_transfer_end(label, self.transfer_stream)
        self.scheduled_transfers.setdefault(compute_label, []).append(ticket)
        self._last_ticket_by_trigger[label] = ticket
        pp.on_schedule(schedule_label=label, compute_label=compute_label)

    @_compiler_disable
    def exit(self, label: str) -> None:
        tc = self.offload_timing_collector
        pp = self.piecewise_prefetch_policy

        # Record compute_end BEFORE the join so compute_ms reflects
        # pure forward work, not forward + stall.
        tc.record_compute_end(label)
        self._active_label = None

        slots = self._compute_to_block_ids.get(label)
        if self._transfer_runtime.is_active and slots:
            for slot in slots:
                self._transfer_runtime.finish_use(slot)
        else:
            torch.cuda.current_stream().record_event()

        # Join: bring transfer stream back to compute stream after last layer.
        # Required for CUDA graph capture completeness.
        if label == self.last_layer_label:
            from flextensor.piecewise_prefetch_policy import PiecewisePrefetchPolicyError

            if self._transfer_runtime.is_active:
                self._transfer_runtime.join()

            # Clear maps even if strict policy raises (same contract as
            # join_after_forward) so capture-session handles never leak.
            policy_error: BaseException | None = None
            try:
                pp.on_piece_join(at_last_layer=True)
            except PiecewisePrefetchPolicyError as exc:
                policy_error = exc

            # After join: drop completion maps (incl. scheduled_transfers).
            self.scheduled_transfers.clear()
            self._complete_forward_residency()

            if policy_error is not None:
                raise policy_error

    @_compiler_disable
    def join_after_forward(self) -> None:
        """Join transfer_stream back to compute_stream at end of forward / piece.

        Call before CUDA-graph ``capture_end`` (FULL once, PIECEWISE every piece)
        so forked H2D is not left unjoined. Always clears transfer/event maps.
        Outstanding remapped (schedule≠compute) prefetches here mean rearrange
        overlap was broken by the boundary; see
        :class:`~flextensor.piecewise_prefetch_policy.PiecewisePrefetchPolicy`.

        Stream join / map clears always run even if the policy raises (strict
        mode); otherwise capture ends with ``cudaErrorStreamCaptureUnjoined``.
        """
        from flextensor.piecewise_prefetch_policy import PiecewisePrefetchPolicyError

        pp = self.piecewise_prefetch_policy
        policy_error: BaseException | None = None
        try:
            pp.on_piece_join(at_last_layer=False)
        except PiecewisePrefetchPolicyError as exc:
            policy_error = exc

        self._record_window_end()
        self._transfer_runtime.join()
        self.scheduled_transfers.clear()

        if policy_error is not None:
            raise policy_error

    def release_memory(self) -> None:
        pass

    def shutdown(self) -> None:
        self._transfer_runtime.close()
        super().shutdown()
