# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import copy
import logging
import types
from collections import deque
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast, get_args

import psutil
import torch
from torch.multiprocessing.reductions import StorageWeakRef

from flextensor import _numa
from flextensor._logging import ensure_diagnostics_visible, get_diagnostics_logger
from flextensor.allocation_block import AllocationBlock
from flextensor.benchmark_tensor_mode import BenchmarkReplace, NoOpBenchmark, TensorBenchmarkMode
from flextensor.collectors import (
    IterativeLayerStatistics,
    IterativeLayerStatisticsCollector,
    IterativeLayerStatisticsFilter,
    LayerStatistics,
    TensorStatistics,
)
from flextensor.config import BLOCK_TRANSFER_MODES, OffloadTimingMode, PiecewisePrefetchMode, ProfileMode
from flextensor.core.transfer import TransferStreamSynchronizationError
from flextensor.gpu_budget import (
    MIN_GPU_BUDGET_BYTES,
    STATE_ADOPTION_GPU_RESERVE_BYTES,
    CUDAMemorySnapshot,
    ans_codec_reserve_bytes,
    reserve_strategy_invisible_gpu_budget,
    resolve_gpu_budget,
)
from flextensor.helpers import ProfilingSuspender, TrapNestingGuard, format_tensor_id_hint
from flextensor.host_pinning import HostPinner, HostPinRegistry, PinnedMemoryMode, make_host_pinner
from flextensor.instrumentation import instrumentable
from flextensor.layer_statistics_analyzer import (
    LayerStatisticsAnalyzer,
    format_effective_layer_duration_table,
    report_profiling_quality,
)
from flextensor.loaders import (
    AllocationBlockController,
    PreallocatedBatchTransferTensorLoader,
    PreallocatedBatchTransferTensorLoaderReordered,
    PreallocatedLoader,
    RawBlockController,
    TensorLayerLoader,
    TensorStrategyLoader,
    UntimedTrapRescuer,
    WarmupDirectTensorLoader,
)
from flextensor.memory_transfer_benchmark import (
    benchmark_memory_transfers,
    extract_memory_transfers_from_layer_stats,
    format_memory_transfer_table,
)

# Compatibility exports; noqa keeps unused-import fixes from removing them.
from flextensor.model_extension import (  # noqa: F401
    _extension_class,
    _materialize_traced_tensor,
    extend_nn_module,
    prepare_model,
    restore_model,
    restore_nn_module,
)
from flextensor.model_state_capture import capture_model_state
from flextensor.offload_timing import (
    OFFLOAD_TIMING_LOG_EVERY,
    OFFLOAD_TIMING_MEASURE_MAX_PASSES,
    OffloadTimingCollector,
    OffloadTimingReport,
    OffloadTimingSnapshot,
)
from flextensor.piecewise_prefetch_policy import PiecewisePrefetchPolicy
from flextensor.profile_block_controller import ProfileBlockController
from flextensor.shared_gpu_blocks import SharedGpuBlocks
from flextensor.shm.flexible_shm import FlexibleSharedMemory  # noqa: TC001 - beartype checks attribute assignments
from flextensor.state_adoption import PinningMode, target_from_profile
from flextensor.state_handler import (
    LoaderInputData,
    TensorManagerState,
    TensorManagerStateHandler,
)
from flextensor.state_transition import MemoryCapacity, StateTransitionPlan, plan_state_transition
from flextensor.strategy import (
    BlockStrategyData,
    GreedyStrategy,
    KnapsackStrategy,
    NthLayerStrategy,
    Strategy,
    UniqueBlockResidentStrategy,
)
from flextensor.strategy.all_layers import AllLayersStrategy
from flextensor.strategy.evaluation import estimate_plan_overhead
from flextensor.strategy.protocol import StrategyComputeError
from flextensor.strategy.utils import (
    compute_label_to_size_map,
    log_block_table,
    strategy_has_transfer_gaps,
    warn_budget_slowdown,
)
from flextensor.strategy_operations import (
    create_allocation_ordered,
    rearrange_transfers,
    remap_strategy,
    remove_layers_compound,
)
from flextensor.tensor import TraceTensor
from flextensor.tensor_discovery import (
    ModuleTracker,
    detect_cross_module_reads,
    discover_untraced_tensors_for_layers,
    get_non_offloaded_tensor_ids,
    get_offload_module_tensor_ids,
    has_offload_modules,
    resolve_include_patterns,
    validate_include_patterns,
)
from flextensor.tensor_processors import (
    BenchmarkTensorProcessor,
    MoveUnmappedTensorsToGPUProcessor,
    TensorReplacementProcessor,
    compute_reachable_tensor_ids,
    preprocess_model,
)
from flextensor.trap_tensor_mode import (
    Trap,
    TrapDirect,
    TrapInfer,
    TrapInferDirect,
    TrapProfileView,
    WarmupTrap,
    WarmupTrapDirect,
)
from flextensor.types import GPUMemoryUsage
from flextensor.utils import get_tensor_data, set_tensor_data

_PROFILE_MODES: tuple[str, ...] = get_args(ProfileMode)

if TYPE_CHECKING:
    from collections.abc import ItemsView  # noqa: F401 - used in a static-only type comment

    from flextensor.model_extension import TensorFieldCache  # noqa: F401 - used in a static-only type comment
    from flextensor.offload_manager import TensorManagerProtocol as _TensorManagerProtocol

logger = logging.getLogger(__name__)
_STATE_ADOPTION_HOST_RESERVE_BYTES = 4 * 1024**3
_STATE_ADOPTION_GPU_RESERVE_BYTES = STATE_ADOPTION_GPU_RESERVE_BYTES


# =============================================================================
# Helper Functions
# =============================================================================


def _compute_duration(layer_stats: list[LayerStatistics]) -> float:
    """Calculate total duration across all layers."""
    duration_ms = 0.0
    for layer in layer_stats:
        duration_ms += layer.duration
    return duration_ms


def _compute_resource_release_strategy(
    strategy: dict[str, list[TensorStatistics]],
    layer_stats: list[LayerStatistics],
) -> dict[str, list[TensorStatistics]]:
    """Compute which tensors to release at each layer.

    Args:
        strategy: Strategy mapping layer labels to tensors to offload.
        layer_stats: Layer statistics.

    Returns:
        Release strategy mapping layer labels to tensors to release.
    """
    release_strategy: dict[str, list[TensorStatistics]] = {}
    offload_tensor_ids: set[int] = set()
    for _layer, tensor_info_list in strategy.items():
        for tensor_info in tensor_info_list:
            offload_tensor_ids.add(tensor_info.tensor_id)

    for stat in layer_stats:
        tensor_info_list = []
        for tensor_info in stat.tensors:
            if tensor_info.tensor_id in offload_tensor_ids:
                tensor_info_list.append(tensor_info)
        if len(tensor_info_list) > 0:
            release_strategy[stat.label] = tensor_info_list

    return release_strategy


class ModelDict:
    """Resolve live dict entries through the tensor loader."""

    def __init__(self, tensor_manager=None, model=None):
        # type: (TensorManager | None, Mapping[str, object] | None) -> None
        self.tensor_manager = cast("TensorManager", tensor_manager)
        self.model = cast("Mapping[str, object]", model)
        self._missing_fields_by_id = {}  # type: TensorFieldCache

    def __getitem__(self, key):
        # type: (str) -> object
        tensor = self.model[key]
        # Follow replaced entries instead of serving the previous tensor.
        tensor_id = id(tensor)

        if self.tensor_manager.is_traced_by_id(tensor_id):
            new_tensor = _materialize_traced_tensor(
                cast("torch.Tensor", tensor), tensor_id, self.tensor_manager, key, self._missing_fields_by_id
            )
            if new_tensor is not None:
                tensor = new_tensor
        return tensor

    def items(self):
        # type: () -> ItemsView[str, object]
        return self.model.items()


def compute_layer_statistics(
    iterative_layer_statistics: Any,
    tensor_statistics_map: dict[int, TensorStatistics],
) -> list[LayerStatistics]:
    """Convert iterative (collection-time) stats to strict (strategy-time) stats.

    Entries whose ``duration`` is ``None`` — i.e. labels that were discovered
    but never had a duration sample recorded — are dropped here. This is the
    phase boundary where the collector's tolerant shape is narrowed down to
    the strategy package's requirement that every ``LayerStatistics.duration``
    is a real measurement.

    Dropping is silent; which traps were untimed is reported by
    :class:`flextensor.layer_statistics_analyzer.UntimedTrapsReport`.
    """
    layers_stats = []
    for iterative_layer_stat in iterative_layer_statistics:
        if iterative_layer_stat.duration is None:
            continue

        tensors = []
        for tensor_id in iterative_layer_stat.tensor_ids:
            if tensor_id not in tensor_statistics_map:
                continue
            size_bytes = tensor_statistics_map[tensor_id].size_bytes
            load_time_ms = tensor_statistics_map[tensor_id].load_time_ms
            tensors.append(
                TensorStatistics(tensor_id=tensor_id, name="", size_bytes=size_bytes, load_time_ms=load_time_ms),
            )

        layers_statistics = LayerStatistics(
            label=iterative_layer_stat.label,
            tensors=tensors,
            duration=iterative_layer_stat.duration,
        )
        layers_stats.append(layers_statistics)

    return layers_stats


def _validate_cpu_ans_planning(planning: bool, verify_plan: bool) -> None:
    if verify_plan and not planning:
        raise ValueError("cpu_ans_verify_plan requires cpu_ans_planning=True")


if TYPE_CHECKING:
    # Keep the structural contract visible near the concrete implementation.
    _TENSOR_MANAGER_PROTOCOL: type[_TensorManagerProtocol]


@instrumentable
class TensorManager:
    def __init__(
        self,
        device_gpu: str | torch.device,
        tensor_manager_load_strategy: Strategy,
        pinned_memory: bool = True,
        pinned_memory_mode: PinnedMemoryMode = "host_register",
        loader_type: str = "allocation_block_transfer",
        remove_layers_operations: list[dict[str, Any]] | None = None,
        blocks: int = 4,
        move_top_level_buffers_to_gpu: bool = True,
        use_shm: bool = False,
        include_patterns: list[str] | None = None,
        exclude_patterns: list[str] | None = None,
        enable_diagnostics: bool = False,
        max_gpu_mem_fraction: float | None = None,
        profile_mode: ProfileMode = "view",
        *,
        cpu_ans_enabled: bool = False,
        ans_buffer_bytes: int = 512 << 20,
        ans_memory_accounting: bool = False,
        cpu_ans_planning: bool = True,
        cpu_ans_verify_plan: bool = False,
        _direct_mode: bool = True,
        _use_trace_tensor: bool = False,
        _rearrange_transfers: bool = False,
        _compute_transfer_gap: int = 1,
        _enable_untraced_tensor_discovery: bool = True,
        _offload_timing: OffloadTimingMode = "off",
        _piecewise_prefetch: PiecewisePrefetchMode = "warn",
        _offload_timing_log_every: int = OFFLOAD_TIMING_LOG_EVERY,
        _offload_timing_measure_max_passes: int = OFFLOAD_TIMING_MEASURE_MAX_PASSES,
        gpu_blocks: SharedGpuBlocks | None = None,
    ) -> None:
        """
        Initialize TensorManager with configurable tensor loading strategy.

        Args:
            device_gpu: GPU device to use
            tensor_manager_load_strategy: Strategy for loading tensors
            pinned_memory: Whether to use pinned (page-locked) memory for CPU tensors.
                Required for non-blocking transfers on a separate CUDA stream so that
                weight copies can overlap with GPU computation. Increases host memory
                pressure since pinned pages cannot be swapped. (default: True)
            pinned_memory_mode: How to pin CPU tensors when ``pinned_memory=True``.
                ``"host_register"`` (default) uses ``cudaHostRegister`` to pin in place
                (no copy, lower peak host RAM); ``"torch"`` uses
                :meth:`torch.Tensor.pin_memory` (fresh pinned copy). On a CUDA host whose
                cudart binding is broken or missing, raw offloading falls back to
                ``"torch"`` with a WARNING log naming the cause. CPU-ANS requires
                ``"host_register"`` and rejects that fallback. On a CPU-only host, ``pinned_memory=True``
                raises ``RuntimeError`` at construction — set ``pinned_memory=False``
                for CPU-only deployments. SHM segments built with
                ``pinned_memory=True`` register in place regardless of this setting;
                SHM segments built with ``pinned_memory=False`` are not registered.
                (default: "host_register")
            loader_type: Type of tensor loader to use. Options:
                - "strategy": Uses TensorStrategyLoader
                - "raw_block_transfer": Uses PreallocatedBatchTransferTensorLoader with RawBlockController
                - "allocation_block_transfer": Uses PreallocatedBatchTransferTensorLoader with AllocationBlockController
            remove_layers_operations: List of operations to remove layers from the strategy map
            blocks: Number of blocks to use for the block transfer loaders (default: 4)
            move_top_level_buffers_to_gpu: Whether to move top-level model buffers to GPU
                during discovery initialization (default: True)
            include_patterns: List of patterns to include for offloading. Parameters not matching
                are kept on GPU permanently (default: None → ["*"]).
            exclude_patterns: List of patterns to exclude from offloading. Passed through to tensor
                discovery for parameter-level filtering (default: None)
            enable_diagnostics: Whether to log diagnostic information (layer duration statistics,
                block assignment table) after strategy computation (default: False)
            max_gpu_mem_fraction: Fraction of total GPU memory to use as budget, in (0.0, 1.0].
                Resolved to bytes at compute time via :func:`flextensor.gpu_budget.resolve_gpu_budget`. If None,
                no memory constraint is applied (latency mode). (default: None)
            profile_mode: Profile-phase mechanism. ``"view"``/``"getter"`` are
                profiling variants of the model-patching runtime and affect only
                the profile phase; ``"torch_function"`` selects the indirect
                runtime, which also changes warmup and inference. One of:

                * ``"view"`` — default. Patches the profile model with views
                  into a rotating GPU block plus a shared prefix for tensors
                  reused across labels. Pre-allocates substantial GPU memory
                  during profile — pick ``"getter"`` if you are tight on
                  memory. Incompatible with ``_use_trace_tensor=True``. See
                  ``profile_mode`` in ``docs/explanation/configuration.md`` for
                  the timing model and memory formula.
                * ``"getter"`` — profile model uses property getters that route
                  every parameter access through ``TensorLayerLoader``. Lower
                  profile-phase GPU footprint than ``"view"`` at the cost of
                  attribute-getter overhead in per-trap durations.
                * ``"torch_function"`` — fallback using ``TorchFunctionMode`` traps
                  that rewrite tensor arguments per call, without patching the
                  model. Significant overhead, not torch.compile-compatible; only
                  valid with ``loader_type='strategy'``.
            cpu_ans_enabled: Opt in to measured, compressed-only CPU-ANS block backing.
                Requires pinned block transfers and usable ``pinned_memory_mode="host_register"``.
            ans_buffer_bytes: Maximum compressed GPU staging bytes, shared by the loader.
            ans_memory_accounting: Check codec allocations against remaining configured GPU headroom.
                Defaults to False; physical-memory checks and actual memory reporting always remain active.
            cpu_ans_planning: Plan offloading with the predicted CPU-ANS retrieval cost and decide
                ANS or raw per block from it, instead of timing every block. Defaults to True; inert
                without ``cpu_ans_enabled``. A testing switch that may be removed.
            cpu_ans_verify_plan: Also measure every planned block's exact ratio and log how the
                plan's decisions and retrieval times differ. Requires ``cpu_ans_planning``.
            _direct_mode: Internal — runtime family. ``True`` (default) uses the
                model-patching runtime across warmup/profile/inference; ``False``
                uses the indirect ``TorchFunctionMode`` runtime (requires
                ``loader_type='strategy'``). ``profile_mode='torch_function'``
                forces this ``False``. Not part of the public API.
            _use_trace_tensor: Internal debug flag — enables TraceTensor + BenchmarkReplace
                for per-tensor offload timing. Not part of the public API.
            _rearrange_transfers: Internal — whether to enable transfer rearrangement.
                Auto-enabled when permanent gap layers are detected. (default: False)
            _compute_transfer_gap: Internal — minimum layer gap between a block's compute
                and its next transfer during rearrangement. (default: 1)
            _enable_untraced_tensor_discovery: Internal — whether to discover untraced
                tensors (e.g., FP8 weights passed to Triton kernels). (default: True)
            _offload_timing: Offload-timing mode forwarded from
                :attr:`~flextensor.config.OffloadConfig.offload_timing`
                (``"off"`` / ``"eager"`` / ``"cuda_graph"``). (default: ``"off"``)
            _piecewise_prefetch: Piecewise prefetch policy forwarded from
                :attr:`~flextensor.config.OffloadConfig.piecewise_prefetch`
                (``"off"`` / ``"warn"`` / ``"error"``). (default: ``"warn"``)
            _offload_timing_log_every: Internal — log rolling timing table every N
                passes; ``0`` disables. (default: :data:`~flextensor.offload_timing.OFFLOAD_TIMING_LOG_EVERY`)
            _offload_timing_measure_max_passes: Internal — max finalized passes in
                the durable measure store (ring buffer).
                (default: :data:`~flextensor.offload_timing.OFFLOAD_TIMING_MEASURE_MAX_PASSES`)
            gpu_blocks: Optional exclusive GPU buffer shared by two named
                managers. Attached only when the inference loader is built
                (profile keeps a private rotating block). Supports streaming
                and full-model residency. (default: None)
        """
        if remove_layers_operations is None:
            remove_layers_operations = []
        # Normalize at the boundary so every downstream consumer (loaders,
        # rescuer, device comparisons) gets a concrete ``torch.device`` rather
        # than having to re-handle the ``str`` form.
        self.device_gpu: torch.device = torch.device(device_gpu) if isinstance(device_gpu, str) else device_gpu
        self.tensor_statistics_map: dict[int, TensorStatistics] = {}
        self.tensors_map: Any = {}
        self.trap_class: Any = None
        self.tensor_layer_loader: Any = None
        self.layer_statistics_collector: Any = None
        self.tensor_manager_load_strategy = tensor_manager_load_strategy
        self.release_tensors = True
        self.pinned_memory = pinned_memory
        self.pinned_memory_mode = pinned_memory_mode
        if type(ans_buffer_bytes) is not int or ans_buffer_bytes <= 1 << 20:
            raise ValueError("ans_buffer_bytes must be strictly greater than 1 MiB")
        if cpu_ans_enabled and (loader_type not in BLOCK_TRANSFER_MODES or not pinned_memory):
            raise ValueError("CPU-ANS requires pinned block transfers")
        if cpu_ans_enabled and pinned_memory_mode != "host_register":
            raise ValueError("CPU-ANS requires pinned_memory_mode='host_register'")
        _validate_cpu_ans_planning(cpu_ans_planning, cpu_ans_verify_plan)
        self.cpu_ans_enabled = cpu_ans_enabled
        self.ans_buffer_bytes = ans_buffer_bytes
        self.ans_memory_accounting = ans_memory_accounting
        self._ans_memory_accounting_warned = False
        self.cpu_ans_planning = cpu_ans_enabled and cpu_ans_planning
        self.cpu_ans_verify_plan = cpu_ans_verify_plan
        self._ans_planning_cleanup: Any = None
        self._reset_ans_planning()
        self._ans_replan_available = False
        self.host_pinner: HostPinner = make_host_pinner(pinned_memory, pinned_memory_mode, device=self.device_gpu)
        if cpu_ans_enabled and self.host_pinner.registry is None:
            raise RuntimeError(
                "CPU-ANS requires pinned_memory_mode='host_register', but CUDA host registration is unavailable; "
                "PyTorch pinning fallback is not supported"
            )
        self._benchmark_cls: type[TensorBenchmarkMode] = BenchmarkReplace if _use_trace_tensor else NoOpBenchmark
        if profile_mode not in _PROFILE_MODES:
            raise ValueError(f"Invalid profile_mode={profile_mode!r}; expected one of {_PROFILE_MODES!r}.")
        self.profile_mode: ProfileMode = profile_mode
        # Runtime family: True = model-patching, False = indirect (torch_function).
        self._direct_mode: bool = False if profile_mode == "torch_function" else _direct_mode
        self.traced_tensors: set[int] = set()
        self.transfer_stream_priority = 1
        self.blocks = blocks
        self.move_top_level_buffers_to_gpu = move_top_level_buffers_to_gpu
        self.enable_untraced_tensor_discovery = _enable_untraced_tensor_discovery
        self.offload_timing: OffloadTimingMode = _offload_timing
        self.enable_offload_timing = _offload_timing != "off"
        self.enable_offload_timing_external_events = _offload_timing == "cuda_graph"
        self.offload_timing_log_every = _offload_timing_log_every
        self.offload_timing_measure_max_passes = max(1, int(_offload_timing_measure_max_passes))
        self.piecewise_prefetch: PiecewisePrefetchMode = _piecewise_prefetch
        self.enable_piecewise_prefetch_check = _piecewise_prefetch != "off"
        self.strict_piecewise_prefetch = _piecewise_prefetch == "error"
        # Durable offload-timing measure store (replan / collect). Fed by the
        # loader's OffloadTimingCollector via on_pass; independent of the
        # collector's rolling log window. Capped ring buffer — see
        # OFFLOAD_TIMING_MEASURE_MAX_PASSES.
        self._offload_timing_measure: deque[OffloadTimingSnapshot] = deque(
            maxlen=self.offload_timing_measure_max_passes
        )
        validate_include_patterns(include_patterns)
        self.include_patterns = resolve_include_patterns(include_patterns)
        self.exclude_patterns = exclude_patterns or []
        self.enable_diagnostics = enable_diagnostics
        if self.enable_diagnostics:
            ensure_diagnostics_visible()
        self._max_gpu_mem_fraction = max_gpu_mem_fraction
        self.gpu_blocks = gpu_blocks
        if gpu_blocks is not None and loader_type != "allocation_block_transfer":
            raise ValueError(
                f"gpu_blocks requires loader_type='allocation_block_transfer'; got loader_type={loader_type!r}."
            )

        self.traps_duration_ms = 0.0
        self.model_ids: set[int] = set()
        self.block_data: BlockStrategyData | None = None

        self.loader_type = loader_type
        self.remove_layers_operations = remove_layers_operations
        self.rearrange_transfers = _rearrange_transfers
        self.min_compute_transfer_gap = _compute_transfer_gap
        self.use_trace_tensor = _use_trace_tensor
        if _use_trace_tensor:
            self.is_traced = self.is_traced_trace_tensor  # type: ignore[method-assign]

        self._validate_profile_mode_combination()

        self.model: Any = None
        self.tensor_id_to_name_map: dict[int, str] = {}
        self.tensor_manager_state: Any = None
        self.use_shm = use_shm
        self.load_from_shm = False
        self.shm_namespace: str | None = None
        self.shm_owner: FlexibleSharedMemory | None = None
        self._unmapped_tensors_bytes = 0
        self.module_tracker: ModuleTracker | None = None
        self._non_offloaded_tensors_moved = False
        self._layer_stats_computed = False
        # Compiled re-plan state. ``_first_loader_non_destructive`` and
        # ``_replan_source_data``: without these, the first ``prepare_final_model``
        # repoints ``param.data`` onto loader-1's rolling GPU views and orphans the
        # true CPU weights, so the rebuild would copy stale rolling-buffer bytes and
        # corrupt the model.
        self._first_loader_non_destructive: bool = False
        self._replan_source_data: dict[int, torch.Tensor] = {}
        # Preserve failed-replan diagnostics after the inference loader is released.
        self._replan_failed_reason: str | None = None
        # Retain partially released loaders for a shutdown retry.
        self._orphaned_loaders: list[tuple[Any, bool]] = []
        # Retained so teardown can restore dict-container entries patched with views.
        self._profile_view_model: Any = None
        self.memory_transfer_stats: dict[int, float] | None = None
        self._in_place_original_classes: dict[torch.nn.Module, type[torch.nn.Module]] = {}
        self.trap_start_event = torch.cuda.Event(enable_timing=True)
        self.trap_end_event = torch.cuda.Event(enable_timing=True)
        self.trap_nesting_guard = TrapNestingGuard()
        self._profiling_suspender = ProfilingSuspender()
        self.skip_discovery_requested: bool = False
        # True only while a profile restored from *outside* this manager
        # (``load_profile`` / ``offload_from_profile``) is waiting to be
        # consumed. ``tensor_manager_state`` alone cannot express this: the
        # loader setup also stores state as a side effect of a normal cycle
        # reaching INFERENCE, so branching on it would make a second
        # ``offload()`` replay the previous model's plan.
        self._state_restored_from_profile: bool = False
        self.layer_stats: list[IterativeLayerStatistics] | None = None
        # True only while ``layer_stats`` holds a static seed built by
        # ``_build_layer_stats_from_forward_patching``. Tracked explicitly
        # rather than inferred from ``layer_stats is None`` so a second
        # offload cycle cannot mistake the previous cycle's stats for a seed.
        self._layer_stats_seeded_statically: bool = False
        self.observed_cross_refs: set[int] = set()
        self._active_trap_tainted: bool = False
        # Populated when the inference strategy / loader is built.
        self.stats: list[LayerStatistics] = []

    @property
    def tensor_layer_loader(self):
        # type: () -> Any
        """Active loader; assignments refresh the getter dispatch used on weight reads."""
        # Keep runtime type-check wrappers off loader reads in traps.
        return self._active_tensor_loader

    @tensor_layer_loader.setter
    def tensor_layer_loader(self, loader: Any) -> None:
        self._tensor_loader_get = None
        self._active_tensor_loader = loader
        self._tensor_loader_get = (
            getattr(loader, "get", None) if self.__dict__.get("_tensor_access_failure") is None else None
        )

    @property
    def _replan_failed_reason(self) -> str | None:
        """Failure that disables cached getter dispatch, even if a loader remains installed."""
        return self.__dict__.get("_tensor_access_failure")

    @_replan_failed_reason.setter
    def _replan_failed_reason(self, failure: str | None) -> None:
        self._tensor_loader_get = None
        self._tensor_access_failure = failure
        self._tensor_loader_get = (
            getattr(self.__dict__.get("_active_tensor_loader"), "get", None) if failure is None else None
        )

    def arm_non_destructive_first_loader(self) -> None:
        """Keep source weights intact on the first inference loader build.

        Call before the INFERENCE transition when a post-compile strategy replan
        may rebuild the loader from compiled timings (pre-replan loader).
        One-shot: consumed by the first inference loader build.
        """
        self._first_loader_non_destructive = True

    @property
    def replan_source_weights_available(self) -> bool:
        """Whether a replan could still restore true source weights.

        ``True`` between :meth:`arm_non_destructive_first_loader` and the
        rebuild that consumes the snapshot. Once
        :meth:`replan_from_compiled_durations` has copied the originals into new
        blocks (or :meth:`clear_replan_state` dropped them), a further rebuild
        would read loader rolling-buffer views and corrupt the model, so it is
        refused — see :attr:`~flextensor.OffloadManager.strategy_replan_status`.
        """
        return bool(
            self._first_loader_non_destructive
            or self._replan_source_data
            or getattr(self, "_ans_replan_available", False)
        )

    def clear_replan_state(self) -> None:
        """Drop replan arming and any retained source-weight snapshot.

        Called when compiled activation is torn down or restarted so a later
        eager/view re-offload cannot keep an obsolete model-sized host copy,
        build another non-destructive loader from a stale flag, or stay poisoned
        by a previous activation's re-plan failure.
        """
        self._first_loader_non_destructive = False
        self._replan_source_data = {}
        self._ans_replan_available = False
        self._replan_failed_reason = None

    @property
    def replan_failure_reason(self) -> str | None:
        """Why the manager is unusable after a failed re-plan, or ``None`` if healthy."""
        return self._replan_failed_reason

    def _validate_profile_mode_combination(self) -> None:
        """Reject impossible direct-mode / loader-type / trace combinations."""
        block_loaders = ("allocation_block_transfer", "raw_block_transfer")

        if not self._direct_mode and self.loader_type in block_loaders:
            msg = (
                f"Indirect mode (profile_mode='torch_function' or _direct_mode=False) "
                f"is incompatible with loader_type={self.loader_type!r}. Use the direct "
                f"runtime (profile_mode='getter'/'view') or set loader_type='strategy'."
            )
            raise ValueError(msg)

        if self._direct_mode and self.profile_mode == "view" and self.use_trace_tensor:
            msg = (
                "profile_mode='view' is incompatible with _use_trace_tensor=True. "
                "Set profile_mode='getter' to use tracing."
            )
            raise ValueError(msg)

    @property
    def direct_enabled(self) -> bool:
        """``True`` when the model-patching ("direct") runtime is active.

        This is the runtime-family axis (warmup/profile/inference), held by
        :attr:`_direct_mode`. ``False`` selects the indirect ``TorchFunctionMode``
        runtime. Independent of the profile-phase variant (``view``/``getter``).
        """
        return self._direct_mode

    @property
    def _profile_uses_views(self) -> bool:
        """``True`` when profile patches the model with views into a rotating block.

        Only meaningful in the direct family; ``view`` is ignored when indirect.
        """
        return self._direct_mode and self.profile_mode == "view"

    @property
    def host_pin_registry(self) -> HostPinRegistry | None:
        """The :class:`HostPinRegistry` backing host_register mode, or ``None`` in torch mode."""
        return self.host_pinner.registry

    @property
    def ans_planning_cleanup(self) -> Any:
        """The retained ``CalibrationCleanupError`` whose cleanup must be retried, or ``None``."""
        return self._ans_planning_cleanup

    def should_pin_in_preprocess(self) -> bool:
        """Whether ``preprocess_model`` should pin during model preparation.

        Block-loader paths (``allocation_block_transfer`` / ``raw_block_transfer``)
        pin their own per-block buffers later, so preprocess pins nothing for
        those loader types regardless of :attr:`pinned_memory`.
        """
        if self.loader_type in ("allocation_block_transfer", "raw_block_transfer"):
            return False
        return self.pinned_memory

    def build_parameters_mapping(self, model: Any) -> None:
        self.tensor_id_to_name_map = {}
        if isinstance(model, torch.nn.Module):
            for name, tensor in model.named_parameters():
                self.tensor_id_to_name_map[id(tensor)] = name
        elif isinstance(model, dict):
            for name, t in model.items():
                self.tensor_id_to_name_map[id(t)] = name

    def _move_non_offloaded_tensors_to_gpu(self, *, extra_pin_ids: set[int] | None = None) -> None:
        """Move non-offloaded tensors to GPU and remove them from offload tracking.

        Identifies tensors not matching include_patterns or matching
        exclude_patterns and moves them to GPU permanently. The processor
        receives a mapping of *offloaded* tensors; parameters absent from
        this mapping (the non-offloaded ones) are treated as unmapped and
        moved to GPU. Their IDs are then removed from tensors_map and
        traced_tensors so the offload system ignores them.

        After completion, ``tensors_map`` is frozen via :class:`types.MappingProxyType`
        to prevent accidental mutation during profile and inference phases.

        This method is idempotent — safe to call multiple times. Guarded by
        the _non_offloaded_tensors_moved flag.

        Args:
            extra_pin_ids: Optional set of tensor IDs to additionally pin
                permanently on GPU. Ids present in ``tensors_map`` are
                popped from it and from ``traced_tensors``; ids absent
                are silently skipped — source them from the same
                ``tensors_map`` you were tracking.
                :func:`flextensor.tensor_discovery.detect_cross_module_reads`
                feeds this with children whose parent chain has multiple
                offloaded parents (shared expert / multi-router shapes);
                the vLLM ``logits_processor(lm_head, …)`` positional-arg
                shape is *not* detected there and is instead handled at
                runtime by the :func:`flextensor.model_extension._make_tensor_getter`
                fallback.
        """
        if self._non_offloaded_tensors_moved:
            return
        non_offloaded_ids = get_non_offloaded_tensor_ids(
            self.model,
            self.tensors_map,
            self.include_patterns,
            self.exclude_patterns,
        )
        if extra_pin_ids:
            non_offloaded_ids = set(non_offloaded_ids) | set(extra_pin_ids)
        if non_offloaded_ids:
            non_offloaded_tensors = [self.tensors_map[tid] for tid in non_offloaded_ids if tid in self.tensors_map]
            non_offloaded_bytes = sum(t.nelement() * t.element_size() for t in non_offloaded_tensors)

            identity_mapping = {tid: t for tid, t in self.tensors_map.items() if tid not in non_offloaded_ids}
            processor = MoveUnmappedTensorsToGPUProcessor(self.device_gpu, identity_mapping)
            try:
                processor.apply(self.model)
            except torch.cuda.OutOfMemoryError as e:
                raise torch.cuda.OutOfMemoryError(
                    f"GPU out of memory while moving {len(non_offloaded_tensors)} non-offloaded tensors "
                    f"({non_offloaded_bytes / 1024**3:.2f} GiB) to GPU. "
                    "Parameters NOT matching `include_patterns` (or matching `exclude_patterns`) "
                    "stay on GPU permanently. Broaden `include_patterns` or narrow "
                    "`exclude_patterns` to reduce permanent GPU memory usage."
                ) from e

            for tid in non_offloaded_ids:
                self.tensors_map.pop(tid, None)
                self.traced_tensors.discard(tid)

            self.build_parameters_mapping(self.model)

        self._non_offloaded_tensors_moved = True
        self.tensors_map = types.MappingProxyType(self.tensors_map)

    def set_model(self, model: torch.nn.Module | dict[str, object] | ModelDict) -> None:
        # Quiesce the previous model's calibration before changing any per-model state.
        # Replan assigns ``self.model`` directly, so it keeps the measured inputs.
        self._reset_ans_planning()
        self.model = model
        # A new model invalidates the once-per-model preprocessing guard.
        # ``_move_non_offloaded_tensors_to_gpu`` is idempotent *per model*; left
        # set, it returns immediately and the new model's non-matching
        # parameters are never moved to GPU, so they stay on CPU and fail the
        # first GPU forward. ``set_model`` is the one seam that runs exactly
        # once per offload cycle and never mid-cycle.
        self._non_offloaded_tensors_moved = False
        # That method freezes ``tensors_map`` when it completes; it mutates the
        # map (``pop``) on the next pass, so hand back a mutable copy. The
        # entries themselves are replaced by ``preprocess_model``.
        if isinstance(self.tensors_map, types.MappingProxyType):
            self.tensors_map = dict(self.tensors_map)
        self.build_parameters_mapping(self.model)

    def _close_ans_planning(self) -> None:
        pending = getattr(self, "_ans_planning_cleanup", None)
        if pending is not None:
            pending.close()
            self._ans_planning_cleanup = None

    def _reset_ans_planning(self) -> None:
        self._close_ans_planning()
        self._ans_planning_inputs: Any = None
        self._ans_plan: dict[str, bool] | None = None
        # True once this cycle computed a strategy; a restored saved state carries no plan.
        self._ans_strategy_computed = False
        self._ans_plan_verified = False

    @property
    def state_restored_from_profile(self) -> bool:
        """Whether a profile restored from outside this manager awaits consumption.

        ``True`` only between a ``load_profile`` / ``offload_from_profile``
        restore and the ``initialize_inference`` that consumes it.

        Read this rather than testing ``tensor_manager_state``: a normal cycle
        reaching INFERENCE also stores state, so that attribute cannot tell a
        restored profile apart from a previous live cycle.
        """
        return self._state_restored_from_profile

    def set_skip_discovery(self, skip_discovery: bool) -> None:
        """Configure the manager to skip discovery iterations.

        When enabled and forward patching is in use, layer statistics are built
        directly from the patched modules during ``initialize_warmup`` instead
        of being collected from discovery-phase iterations.

        Stored on :attr:`skip_discovery_requested` and read once by
        :meth:`initialize_warmup`. Must be called before ``initialize_warmup``
        to take effect; calling it later does not change behaviour.

        Args:
            skip_discovery: If True, bypass discovery iterations and discover
                tensor-to-layer mappings statically from forward-patched modules.
        """
        self.skip_discovery_requested = skip_discovery

    def initialize_warmup(self) -> Any:
        model = self.model
        # Only an externally restored profile short-circuits to inference. A
        # previous live cycle also leaves ``tensor_manager_state`` populated,
        # and branching on that would make a second ``offload()`` on this
        # manager serve the *previous* model's plan and tensor IDs.
        if self._state_restored_from_profile:
            self.prepare_infer_load_mode()
            final_model = self.prepare_final_model(model)  # patch model
            self.model = final_model
            return self.model

        if not self.use_trace_tensor:  # TODO: add support for trace tensor
            preprocess_model(
                model,
                self,
                self.device_gpu,
                pin_memory=self.should_pin_in_preprocess(),
                host_pinner=self.host_pinner,
                move_top_level_buffers_to_gpu=self.move_top_level_buffers_to_gpu,
            )
            cross_ref_pin_ids = detect_cross_module_reads(
                cast("torch.nn.Module | dict[Any, Any] | None", model),
                get_offload_module_tensor_ids(
                    model,
                    self.tensors_map,
                    include_patterns=self.include_patterns,
                    exclude_patterns=self.exclude_patterns,
                ),
            )
            if cross_ref_pin_ids:
                pin_bytes = sum(
                    self.tensors_map[tid].numel() * self.tensors_map[tid].element_size()
                    for tid in cross_ref_pin_ids
                    if tid in self.tensors_map
                )
                logger.warning(
                    "Cross-module reference pin: %d tensor(s) (%.2f MiB) force-pinned to GPU [tensors: %s].",
                    len(cross_ref_pin_ids),
                    pin_bytes / (1024 * 1024),
                    format_tensor_id_hint(cross_ref_pin_ids, self.tensor_id_to_name_map),
                )
            self._move_non_offloaded_tensors_to_gpu(extra_pin_ids=cross_ref_pin_ids)
        self.prepare_model_ids(model)  # TODO: Move to preprocess_model after remove benchmark context

        self.prepare_warmup_mode()

        if self.skip_discovery_requested and has_offload_modules(
            cast("torch.nn.Module | dict[Any, Any] | None", model)
        ):
            self.layer_stats = self._build_layer_stats_from_forward_patching()
            self._layer_stats_seeded_statically = True
            for layer_stat in self.layer_stats:
                self.layer_statistics_collector.add_tensors(layer_stat.label, layer_stat.tensor_ids)

        return self.model

    def initialize_profile(self) -> Any:
        if self._state_restored_from_profile:
            return self.model
        self._move_non_offloaded_tensors_to_gpu()
        profile_model = self.model
        if self.direct_enabled:
            try:
                profile_model = self.prepare_profile_direct_mode_model(self.model)
                self.prepare_profile_direct_mode()
            except BaseException:
                # Suppress teardown errors so the original failure propagates.
                for cleanup in (self._teardown_profile_block_controller, self._restore_owned_module_classes):
                    try:
                        cleanup()
                    except Exception:
                        logger.exception("Profile-setup cleanup failed; preserving the original error.")
                raise
        else:
            self.prepare_profile_mode()
        return profile_model

    def initialize_inference(self) -> Any:
        if self._state_restored_from_profile:
            final_model = self.model
            self.model = None
            # The restore has been consumed; a later ``offload()`` on this
            # manager must run a fresh discovery/profile cycle.
            self._state_restored_from_profile = False
        else:
            # Profiling getters must not outlive their loader, including a failed build.
            self._restore_owned_module_classes()
            self.prepare_infer_mode()
            final_model = self.prepare_final_model(self.model)  # patch model
            self.model = None
        return final_model

    # TODO: Fix me, remove!
    def prepare_model_ids(self, model: torch.nn.Module | dict[str, object] | ModelDict) -> None:
        tensors_ids = set()
        iterator: Any = None
        if isinstance(model, torch.nn.Module):
            iterator = model.named_parameters()
        elif isinstance(model, dict):
            iterator = model.items()

        for _name, tensor in iterator:
            tensors_ids.add(id(tensor))
            self.set_model_ids(tensors_ids)

    def set_model_ids(self, tensors_ids: set[int]) -> None:
        self.model_ids = tensors_ids

    def _build_layer_stats_from_forward_patching(self) -> list[IterativeLayerStatistics]:
        """Build layer statistics from forward-patched modules to skip discovery.

        Discovers tensors directly from patched modules without running
        discovery iterations. Only meaningful when ``has_offload_modules(self.model)``
        is true; the caller (``initialize_warmup``) already enforces that
        precondition.

        Uses ``duration=0.0`` (not ``None``) so the entries carry a usable
        duration wherever they are consumed. The placeholders persist for the
        whole profiling phase — ``_compute_profile_layer_stats`` does not
        rebuild a statically seeded list — and are read only by
        ``TensorLayerLoader`` / ``UntimedTrapRescuer``, which use ``tensor_ids``
        alone. ``prepare_infer_mode`` later discards this list entirely and
        rebuilds from ``layer_statistics_collector``, which by then holds the
        real measurements the strategy consumes.

        Patched modules whose tensor manifest is empty (e.g. every parameter
        excluded by ``exclude_patterns``, or all params shared with another
        layer and deduplicated upstream) are dropped from the returned list
        and logged at ``WARNING`` so the user can correct their patterns
        rather than silently lose offload coverage for that label.

        Returns:
            List of :class:`IterativeLayerStatistics` populated from patched
            modules. Empty when ``self.model`` is ``None`` or no patched
            modules are found.
        """
        if self.model is None:
            return []

        label_to_tensor_ids = get_offload_module_tensor_ids(
            self.model,
            self.tensors_map,
            include_patterns=self.include_patterns,
            exclude_patterns=self.exclude_patterns,
        )

        stats: list[IterativeLayerStatistics] = []
        dropped_labels: list[str] = []
        for label, tensor_ids in label_to_tensor_ids.items():
            if tensor_ids:
                stats.append(IterativeLayerStatistics(label=label, tensor_ids=tensor_ids, duration=0.0))
            else:
                dropped_labels.append(label)

        if dropped_labels:
            logger.warning(
                "skip_discovery: %d patched module(s) had no offloadable tensors and were "
                "excluded from layer_stats. Their traps will fall through the rescuer at "
                "profile time (best case) or device-mismatch at runtime (worst case). "
                "Labels: %s. Check include_patterns / exclude_patterns.",
                len(dropped_labels),
                ", ".join(sorted(dropped_labels)),
            )

        return stats

    def prepare_warmup_mode(self) -> None:
        self.layer_statistics_collector = IterativeLayerStatisticsCollector()
        # Fresh discovery cycle -> the next profile setup must rebuild stats.
        # Drop the previous cycle's list too: a second ``offload()`` reuses this
        # TensorManager, and keeping stale stats here would wire the profile
        # loader with the previous model's tensor IDs.
        self._layer_stats_computed = False
        self._layer_stats_seeded_statically = False
        self.layer_stats = None
        # Same reasoning: these are CPython ``id()`` values from the previous
        # cycle's (now freed) tensors, so ids can be recycled. A stale entry
        # would suppress the new tensor's promotion warning and silently drop
        # it from layer_stats in ``prepare_infer_mode``.
        self.observed_cross_refs.clear()
        if self._use_direct_warmup_model():
            label_to_tensor_ids = get_offload_module_tensor_ids(
                self.model,
                self.tensors_map,
                include_patterns=self.include_patterns,
                exclude_patterns=self.exclude_patterns,
            )
            self.tensor_layer_loader = WarmupDirectTensorLoader(
                label_to_tensor_ids,
                self.tensors_map,
                self.device_gpu,
            )
            self.trap_class = WarmupTrapDirect
            return

        self.trap_class = WarmupTrap
        self.tensor_layer_loader = None
        # Initialize module tracker for manual traps (no forward patching).
        # With forward patching, we can discover tensors directly via named_parameters().
        if self.model is not None and isinstance(self.model, torch.nn.Module) and not has_offload_modules(self.model):
            self.module_tracker = ModuleTracker()
            self.module_tracker.register(self.model)

    def _use_direct_warmup_model(self) -> bool:
        return (
            self.direct_enabled
            and not self.use_trace_tensor
            and isinstance(self.model, torch.nn.Module)
            and has_offload_modules(self.model)
        )

    def _build_untimed_rescuer(self) -> UntimedTrapRescuer:
        """Build an :class:`UntimedTrapRescuer` for the strategy loader.

        Narrows the rescue scope to ``self.model_ids`` so unrelated
        ``tensors_map`` entries don't get force-pinned as a side effect.

        Raises:
            RuntimeError: ``layer_stats`` is ``None`` (callers must populate
                it before constructing the rescuer).
        """
        layer_stats = self.layer_stats
        if layer_stats is None:
            raise RuntimeError("layer_stats must be populated before rescuer construction")
        return UntimedTrapRescuer(
            layer_stats,
            self.tensors_map,
            self.device_gpu,
            reachable_tensor_ids=self.model_ids,
            id_to_name_map=self.tensor_id_to_name_map,
        )

    def prepare_profile_direct_mode_model(self, model: Any) -> Any:
        """Return the profile-phase model for ``profile_mode`` in {``view``, ``getter``}.

        Must be called before :meth:`prepare_profile_direct_mode`. View mode
        patches the model with block-views — in place for ``nn.Module``, on a
        shallow copy for ``dict``-shaped models — and stages the controller into
        ``self.tensor_layer_loader``; getter mode extends modules in place with
        property getters. No-op for ``torch_function``.
        """
        if self._profile_uses_views:
            # Dict entries alias views directly, not through ``.data``, so teardown rewrites
            # the container it was handed; copying keeps self.model out of that.
            if isinstance(model, dict):
                model = copy.copy(model)
            return self._prepare_view_profile_model(model)
        if self.loader_type in {"allocation_block_transfer", "raw_block_transfer"} or self.direct_enabled:
            return self.prepare_model(model)
        return model

    def _compute_profile_layer_stats(self) -> list[IterativeLayerStatistics]:
        """Materialize ``self.layer_stats`` for profile and unregister the module tracker.

        Idempotent: safe to call from any profile-setup path
        (``prepare_profile_direct_mode_model`` view, ``prepare_profile_direct_mode``
        getter, ``prepare_profile_mode`` torch_function).

        Returns:
            The materialized layer statistics. Never ``None`` — callers pass
            this straight into loaders that require a concrete list.
        """
        if self._layer_stats_computed:
            return self.layer_stats or []

        # When skip_discovery is honored, layer_stats were seeded statically by
        # _build_layer_stats_from_forward_patching() during initialize_warmup;
        # do not overwrite them here. ``prepare_warmup_mode`` clears both the
        # seed flag and the list, so this cannot pick up a previous cycle's stats.
        if not self._layer_stats_seeded_statically:
            self.layer_stats = self.layer_statistics_collector.get_layer_stats()

        # Applied to both paths: ``TensorLayerLoader.enter`` indexes
        # ``tensors_map`` unguarded, so every id here must be a known tensor.
        self.layer_stats = IterativeLayerStatisticsFilter().filter_by_tensor_ids(
            self.layer_stats or [],
            set(self.tensors_map.keys()),
        )
        if self.enable_untraced_tensor_discovery:
            self.layer_stats = discover_untraced_tensors_for_layers(
                self.layer_stats,
                self.tensors_map,
                self.model,
                self.tensor_id_to_name_map,
                module_tracker=self.module_tracker,
                include_patterns=self.include_patterns,
                exclude_patterns=self.exclude_patterns,
            )

        if self.module_tracker is not None:
            self.module_tracker.unregister()
            self.module_tracker = None

        self._layer_stats_computed = True
        return self.layer_stats or []

    def _prepare_view_profile_model(self, profile_model: Any) -> Any:
        """Build the view-mode profile controller and patch ``profile_model`` with its views.

        The controller is installed as ``self.tensor_layer_loader`` immediately
        so the failure-recovery path in :meth:`initialize_profile` (and
        :meth:`_teardown_profile_block_controller`) can find it via the loader
        slot. ``prepare_profile_direct_mode`` later wires the matching trap
        class against the same instance.
        """
        layer_stats = self._compute_profile_layer_stats()

        gpu_budget_bytes = resolve_gpu_budget(self._max_gpu_mem_fraction, self.device_gpu)
        controller = ProfileBlockController(
            layer_stats,
            self.tensors_map,
            self.device_gpu,
            pinned_memory=self.pinned_memory,
            pinned_memory_mode=self.pinned_memory_mode,
            gpu_budget_bytes=gpu_budget_bytes,
        )
        self.tensor_layer_loader = controller
        self._prepare_view_model_from_id_to_view_map(profile_model, controller.get_tensor_id_to_view_mapping())
        self._profile_view_model = profile_model
        return profile_model

    def _teardown_profile_block_controller(self) -> None:
        """Restore ``.data`` via ``self.tensors_map`` and drop the view-mode
        controller. No-op for any other profile mode.
        """
        controller = self.tensor_layer_loader
        if not isinstance(controller, ProfileBlockController):
            return

        # Pass the patched model so teardown can restore dict-container entries.
        profile_model = self._profile_view_model if self._profile_view_model is not None else self.model
        try:
            controller.teardown(cast("torch.nn.Module | dict[str, object] | None", profile_model), self.tensors_map)
        finally:
            # Drop the refs unconditionally; the block is already released by
            # ``teardown``'s own finally.
            self._profile_view_model = None
            self.tensor_layer_loader = None

    def prepare_profile_direct_mode(self) -> None:
        """Wire the profile-phase trap class for ``profile_mode`` in {``view``, ``getter``}.

        Must run after :meth:`prepare_profile_direct_mode_model`. View mode
        raises ``RuntimeError`` if that method hasn't built the controller
        yet; getter mode builds the loader inline.
        """
        if self._profile_uses_views:
            if not isinstance(self.tensor_layer_loader, ProfileBlockController):
                raise RuntimeError("view-mode controller missing; call prepare_profile_direct_mode_model() first.")
            self.trap_class = TrapProfileView
            return

        layer_stats = self._compute_profile_layer_stats()

        # TODO: When profile direct mode switches to using view models (prepare_view_model),
        # this TensorLayerLoader may need to be replaced with a view-compatible loader
        self.tensor_layer_loader = TensorLayerLoader(
            layer_stats,
            self.tensors_map,
            self.device_gpu,
            rescuer=self._build_untimed_rescuer(),
        )
        self.tensor_layer_loader.set_model_ids(self.model_ids)  # TODO: Fix me, remove

        self.trap_class = TrapDirect

    def prepare_profile_mode(self) -> None:
        """Wire the profile-phase trap for ``profile_mode='torch_function'``.

        Single-call setup (the ``torch_function`` path doesn't patch the model).
        """
        layer_stats = self._compute_profile_layer_stats()
        self.tensor_layer_loader = TensorLayerLoader(
            layer_stats,
            self.tensors_map,
            self.device_gpu,
            rescuer=self._build_untimed_rescuer(),
        )
        self.tensor_layer_loader.set_model_ids(self.model_ids)  # TODO: Fix me, remove
        self.trap_class = Trap

    def _select_infer_trap_class(self) -> type:
        """Select the eager inference trap class.

        Compiled-offload auto-patched units do **not** use this trap: their
        forwards call ``pre_compute/post_compute`` helpers directly. Manual
        ``offload_block`` keeps the eager traps (:class:`TrapInferDirect` /
        :class:`TrapInfer`).
        """
        return TrapInferDirect if self.direct_enabled else TrapInfer

    def _create_loader(
        self, data: LoaderInputData, *, prepare_state: bool = True, release_tensor_memory: bool = True
    ) -> None:
        """Create tensor layer loader from input data.

        This is the unified loader creation method that works with both fresh computation
        and restored state data.

        Args:
            data: LoaderInputData containing all necessary loader configuration.
            prepare_state: Whether to prepare and store the tensor manager state after
                creating the loader. Set to False when loading from saved state
                (state is already prepared).
            release_tensor_memory: Forwarded to block loaders; when False the source
                weights in ``tensors_map`` are preserved (used by the non-destructive
                pre-replan loader). Ignored by the ``strategy`` loader.
        """
        self.trap_class = self._select_infer_trap_class()
        if getattr(self, "cpu_ans_enabled", False):
            from flextensor.compression.codec import validate_capacity
            from flextensor.compression.nvcomp_ans import AnsLibrary

            if self.device_gpu.type != "cuda":
                raise ValueError("CPU-ANS requires a CUDA output device")
            # Reject missing codecs or impossible chunk capacities before any
            # destructive packing. No optional native import on the raw path.
            library = AnsLibrary()
            with torch.cuda.device(self.device_gpu):
                validate_capacity(library, self.ans_buffer_bytes, stream=torch.cuda.current_stream().cuda_stream)

        # Release profile-time rescuer pins before the inference loader takes over.
        if self.tensor_layer_loader is not None:
            self.tensor_layer_loader.shutdown()
            self.tensor_layer_loader = None

        if self.loader_type == "strategy":
            self._setup_strategy_loader(data, prepare_state=prepare_state)
        elif self.loader_type == "raw_block_transfer":
            self._setup_raw_block_loader(data, prepare_state=prepare_state, release_tensor_memory=release_tensor_memory)
        elif self.loader_type == "allocation_block_transfer":
            self._setup_allocation_block_loader(
                data, prepare_state=prepare_state, release_tensor_memory=release_tensor_memory
            )
        else:
            msg = f"Unknown loader type: {self.loader_type}"
            raise ValueError(msg)
        self._log_host_memory_placement()

    def _log_host_memory_placement(self) -> None:
        """Log where the inference loader's pinned host memory landed relative to the GPU-local NUMA node."""
        placement = _numa.HostPlacement(self.device_gpu if self.pinned_memory else None)
        if not placement.applies:
            return
        loader = self._runtime_preallocated_loader()
        controller = loader.allocation_controller if loader is not None else None
        created, attached = (
            controller.shm_host_ranges() if isinstance(controller, AllocationBlockController) else ([], [])
        )
        placement.report(self.host_pinner.host_memory_by_node(), created=created, attached=attached)

    def _runtime_preallocated_loader(self) -> PreallocatedLoader | None:
        loader = self.tensor_layer_loader
        return loader if isinstance(loader, PreallocatedLoader) else None

    def sync_prev_onload(self) -> None:
        loader = self._runtime_preallocated_loader()
        if loader is not None:
            loader.sync_prev_onload()

    def join_after_forward(self) -> None:
        loader = self._runtime_preallocated_loader()
        if loader is not None:
            loader.join_after_forward()

    def _log_inference_diagnostics(
        self,
        block_data: BlockStrategyData | None,
        *,
        duration_analyzer: LayerStatisticsAnalyzer | None = None,
    ) -> None:
        """Emit the inference duration, transfer, and block tables together."""
        if not self.enable_diagnostics:
            return

        duration_table = (
            duration_analyzer.format_statistics_table()
            if duration_analyzer is not None
            else format_effective_layer_duration_table(self.stats)
        )
        get_diagnostics_logger().info("Layer duration statistics:\n%s", duration_table)
        if self.memory_transfer_stats:
            get_diagnostics_logger().info(
                "Memory transfer statistics:\n%s",
                format_memory_transfer_table(self.memory_transfer_stats),
            )
        log_block_table(
            self.stats,
            self.load_strategy,
            block_data,
            type(self.tensor_manager_load_strategy).__name__,
        )

    def prepare_infer_load_mode(self) -> None:
        """Prepare inference mode from saved state.

        This method is called when tensor_manager_state has been loaded from a saved profile.
        It extracts LoaderInputData from the state and creates the appropriate loader.

        Unlike :meth:`prepare_infer_mode`, this does not call
        ``report_profiling_quality``: its untimed-trap signal lives in the
        collector, which is dropped by :func:`compute_layer_statistics`
        before state is serialized. The load-time equivalent is the
        unconditional rescue warning in
        :class:`flextensor.loaders.TensorStrategyLoader`.

        When :meth:`arm_non_destructive_first_loader` was set (compiled replan
        after ``offload_from_profile`` / SHM restore), preserves source weights
        and snapshots them into ``_replan_source_data`` — same contract as
        :meth:`prepare_infer_mode`.
        """
        self.load_strategy = self.tensor_manager_state.load_strategy
        self.stats = self.tensor_manager_state.stats
        self.memory_transfer_stats = extract_memory_transfers_from_layer_stats(self.stats)
        loader_data = self.tensor_manager_state.to_loader_input_data()
        block_data = None
        if self.enable_diagnostics and self.loader_type in BLOCK_TRANSFER_MODES:
            block_data = BlockStrategyData(
                label_to_size_map=loader_data.label_to_size_map,
                allocation_ordered=loader_data.allocation_ordered,
                block_sizes=loader_data.block_sizes,
                label_to_block_id=loader_data.label_to_block_id,
                transfer_to_compute_map=loader_data.transfer_to_compute_map,
            )
        self._log_inference_diagnostics(block_data)

        def build(release_tensor_memory: bool) -> None:
            self._create_loader(loader_data, prepare_state=False, release_tensor_memory=release_tensor_memory)
            if getattr(self, "cpu_ans_enabled", False):
                controller = self.tensor_layer_loader.allocation_controller
                self.tensor_manager_state.ans_block_descriptors = controller.ans_transfer.export()

        self._build_first_inference_loader(build)

    def _build_first_inference_loader(self, build: Callable[[bool], None]) -> None:
        """Consume the one-shot replan arm and retain source weights only after a successful build."""
        # CPU-ANS restores offloaded originals from canonical backing, so it always releases sources.
        release_tensor_memory = not self._first_loader_non_destructive or getattr(self, "cpu_ans_enabled", False)
        try:
            build(release_tensor_memory)
            if self._first_loader_non_destructive:
                # Snapshot before prepare_final_model repoints params onto rolling views.
                self._capture_replan_sources()
        except Exception:
            if self._first_loader_non_destructive:
                # Also drop an earlier cycle's snapshot: replan's guard keys off this being
                # non-empty and would rebuild from weights that no longer match the model.
                self._replan_source_data = {}
                self._ans_replan_available = False
                logger.warning(
                    "FlexTensor: non-destructive first-loader arm consumed by a failed loader build or "
                    "source-weight snapshot; any subsequent build runs destructively, and a compiled "
                    "re-plan will decline to rebuild rather than use stale source weights."
                )
            raise
        finally:
            # One-shot regardless of success or failure: a stale armed flag on
            # retry would build another non-destructive loader from inconsistent state.
            self._first_loader_non_destructive = False

    def _setup_strategy_loader(self, data: LoaderInputData, *, prepare_state: bool = True) -> None:
        """Setup TensorStrategyLoader for 'strategy' loader type.

        Args:
            data: LoaderInputData containing loader configuration.
            prepare_state: Whether to prepare and store state after setup
                (False when loading from saved state).
        """
        if self.enable_offload_timing:
            msg = (
                f"offload_timing={self.offload_timing!r} requires a block transfer_mode "
                f"(allocation_block_transfer or raw_block_transfer); got "
                f"loader_type={self.loader_type!r}. Inference timing is recorded by "
                f"PreallocatedLoader enter/exit hooks, which the strategy loader "
                f"does not install."
            )
            raise ValueError(msg)

        # Use release_strategy from data if available (from state), otherwise compute it
        release_strategy = data.release_strategy
        if not release_strategy:
            release_strategy = _compute_resource_release_strategy(self.load_strategy, self.stats)

        self.tensor_layer_loader = TensorStrategyLoader(
            self.stats,
            self.load_strategy,
            release_strategy,
            self.tensors_map,
            self.device_gpu,
            self.release_tensors,
            self.transfer_stream_priority,
            reachable_tensor_ids=compute_reachable_tensor_ids(self.model),
        )

        if prepare_state:
            self.tensor_manager_state = self.prepare_tensor_manager_state(
                self.loader_type,
                data.allocation_ordered,
                data.label_to_size_map,
                data.block_sizes,
                self.load_strategy,
                release_strategy,
                data.label_to_block_id,
                self.stats,
                data.transfer_to_compute_map,
                shm_block_name_map=None,
            )

    def _setup_raw_block_loader(
        self, data: LoaderInputData, *, prepare_state: bool = True, release_tensor_memory: bool = True
    ) -> None:
        """Setup RawBlockController loader for 'raw_block_transfer' loader type.

        Args:
            data: LoaderInputData containing loader configuration.
            prepare_state: Whether to prepare and store state after setup
                (False when loading from saved state).
            release_tensor_memory: When True (default) the controller frees each
                source weight after copying into the CPU block. False preserves
                ``tensors_map`` for a later compiled-duration replan rebuild.
        """
        label_to_size_map = data.label_to_size_map
        allocation_ordered = data.allocation_ordered
        block_sizes = data.block_sizes
        label_to_block_id = data.label_to_block_id
        transfer_to_compute_map = data.transfer_to_compute_map

        # Apply transfer rearrangement only during fresh computation (prepare_state=True)
        # When loading from state, rearrangements were already applied
        tensor_loader_class: Any = PreallocatedBatchTransferTensorLoader
        unique_resident = self._is_unique_resident()
        pipelined_fill = self._is_pipelined_fill()
        if pipelined_fill or (
            not unique_resident and any(label == compute for label, compute in transfer_to_compute_map.items())
        ):
            tensor_loader_class = PreallocatedBatchTransferTensorLoaderReordered
        elif self.rearrange_transfers and not unique_resident:
            tensor_loader_class = PreallocatedBatchTransferTensorLoaderReordered
            if prepare_state:
                transfer_to_compute_map, label_to_block_id, remapped_layers = rearrange_transfers(
                    transfer_to_compute_map,
                    label_to_block_id,
                    self.stats,
                    self.min_compute_transfer_gap,
                )
                allocation_ordered = create_allocation_ordered(label_to_block_id, self.stats)
                self._remap_transfer_labels(remapped_layers)
                label_to_size_map = compute_label_to_size_map(self.stats, self.load_strategy)

        block_controller = RawBlockController(
            label_to_size_map,
            block_sizes,
            self.device_gpu,
            self.tensors_map,
            self.load_strategy,
            label_to_block_id,
            host_pinner=self.host_pinner,
            release_tensor_memory=release_tensor_memory,
            retain_rollback=getattr(self, "cpu_ans_enabled", False),
        )

        try:
            self._configure_cpu_ans(block_controller, data)
            self.tensor_layer_loader = tensor_loader_class(
                self.stats,
                self.device_gpu,
                label_to_block_id,
                transfer_to_compute_map,
                allocation_controller=block_controller,
                offload_timing_collector=self._make_offload_timing_collector(),
                piecewise_prefetch_policy=self._make_piecewise_prefetch_policy(),
                unique_resident=unique_resident,
                gpu_blocks=None,
                pipelined_fill=pipelined_fill,
            )
            if prepare_state:
                self.tensor_manager_state = self.prepare_tensor_manager_state(
                    self.loader_type,
                    allocation_ordered,
                    label_to_size_map,
                    block_sizes,
                    self.load_strategy,
                    {},  # release_strategy is empty for block loaders
                    label_to_block_id,
                    self.stats,
                    transfer_to_compute_map,
                    shm_block_name_map=None,
                )
        except BaseException as primary_error:
            if getattr(self, "cpu_ans_enabled", False):
                self.tensor_layer_loader = None
                block_controller.abort_construction(primary_error)
            raise
        block_controller.commit_construction()

    def _remap_transfer_labels(self, remapped_layers: dict[str, str]) -> None:
        """Rename moved transfers in the load strategy and in the CPU-ANS plan, which names the same blocks."""
        self.load_strategy = remap_strategy(self.load_strategy, remapped_layers)
        if getattr(self, "_ans_plan", None):
            self._ans_plan = remap_strategy(self._ans_plan, remapped_layers)

    def _configure_cpu_ans(self, controller: Any, data: LoaderInputData) -> None:
        if not getattr(self, "cpu_ans_enabled", False):
            if self.load_from_shm and data.ans_block_descriptors:
                raise ValueError("Compressed SHM requires cpu_ans_enabled=True")
            return
        from flextensor.compression.runtime import CpuAnsTransfer
        from flextensor.tensor_processors import compute_reachable_tensor_map

        mapped = set(controller.get_tensor_id_to_view_mapping())
        # Keep slots and residency unchanged; count entire surviving storages
        # once, including resident buffers/views not represented by statistics.
        tensors = compute_reachable_tensor_map(self.model) if self.model is not None else self.tensors_map
        resident_storages = {}
        future_storages = {}
        for tid, tensor in tensors.items():
            if tid in mapped:
                continue
            storage = tensor.untyped_storage()
            key = (tensor.device, StorageWeakRef(storage))
            resident_storages[key] = storage.nbytes()
            if tensor.device != self.device_gpu:
                future_storages[key] = storage.nbytes()
        budget = data.gpu_budget_bytes
        if self._max_gpu_mem_fraction is not None:
            total_bytes = torch.cuda.get_device_properties(self.device_gpu).total_memory
            fraction_budget = int(total_bytes * self._max_gpu_mem_fraction)
            budget = fraction_budget if budget is None else min(budget, fraction_budget)
        if budget is not None:
            budget = max(0, budget - sum(resident_storages.values()) - controller.get_gpu_memory_bytes())
            if not self.ans_memory_accounting:
                if not self._ans_memory_accounting_warned:
                    logger.warning(
                        "ans_memory_accounting=False: CPU-ANS codec allocations are not checked against the GPU "
                        "budget (max_gpu_mem_fraction when set); the strategy budget reserves their worst-case "
                        "footprint. Physical-memory checks and actual codec-memory reporting remain enabled. "
                        "Set ans_memory_accounting=True to keep a block raw if its codec allocation does not fit."
                    )
                    self._ans_memory_accounting_warned = True
                budget = None
        future_resident = sum(future_storages.values())
        plan = self._ans_block_plan(controller, data)
        controller.ans_transfer = CpuAnsTransfer(
            controller,
            self.ans_buffer_bytes,
            budget,
            follower=self.load_from_shm,
            descriptors=data.ans_block_descriptors if self.load_from_shm else None,
            future_resident_bytes=future_resident,
            plan=plan,
        )

    def _ans_block_plan(self, controller: Any, data: LoaderInputData) -> dict[str, bool] | None:
        """The planned CPU-ANS decision per label; ``None`` lets the runtime time every block."""
        if self.load_from_shm:
            return None
        if data.ans_plan is not None:
            return data.ans_plan
        plan = getattr(self, "_ans_plan", None)
        if plan is None and not getattr(self, "_ans_strategy_computed", True):
            plan = self._plan_restored_blocks(controller)
        return plan

    def _plan_restored_blocks(self, controller: Any) -> dict[str, bool] | None:
        """Plan CPU-ANS for blocks packed from a saved state, which carries no plan.

        Without ``cpu_ans_planning``, a transfer curve, or on safely cleaned-up measurement failures,
        the runtime times every block instead. Incomplete cleanup must be retried before reuse.
        """
        self._close_ans_planning()
        if not getattr(self, "cpu_ans_planning", False) or not self.memory_transfer_stats:
            return None
        from flextensor.compression.planning import SKIP_PLANNING_HINT, CalibrationCleanupError, plan_packed_blocks
        from flextensor.memory_transfer_interpolator import MemoryTransferInterpolator

        blocks = {}
        for label in controller.label_to_tensor_views_map:
            block = controller.block_map_cpu[label]
            blocks[label] = block if isinstance(block, torch.Tensor) else block._require_block()  # noqa: SLF001
        try:
            plans = plan_packed_blocks(
                blocks,
                MemoryTransferInterpolator(self.memory_transfer_stats),
                self.device_gpu,
                self.ans_buffer_bytes,
                host_pinner=controller.host_pinner,
                use_shm=getattr(controller, "use_shm", False),
                verify=getattr(self, "cpu_ans_verify_plan", False),
            )
        except CalibrationCleanupError as error:
            self._ans_planning_cleanup = error
            raise
        except TransferStreamSynchronizationError:
            raise
        except (RuntimeError, ValueError) as error:
            logger.warning(
                "CPU-ANS planning unavailable for restored blocks, timing every block instead: %s. %s",
                error,
                SKIP_PLANNING_HINT,
            )
            return None
        return {label: plan.use_ans for label, plan in plans.items()}

    def _make_offload_timing_collector(self) -> OffloadTimingCollector:
        """Return an offload timing collector (disabled no-op when timing is off)."""
        if not self.enable_offload_timing:
            return OffloadTimingCollector(enabled=False)
        labels = [stat.label for stat in self.stats]
        return OffloadTimingCollector(
            labels,
            enabled=True,
            external_events=self.enable_offload_timing_external_events,
            log_every=self.offload_timing_log_every,
            on_pass=self._record_offload_timing_pass,
        )

    def _record_offload_timing_pass(self, snapshot: OffloadTimingSnapshot) -> None:
        """Sink for :class:`OffloadTimingCollector.on_pass` (durable measure)."""
        self._offload_timing_measure.append(snapshot)

    def _clear_offload_timing_measure(self) -> None:
        self._offload_timing_measure.clear()

    def _drain_offload_timing_measure(self) -> OffloadTimingReport | None:
        if not self.enable_offload_timing or not self._offload_timing_measure:
            return None
        report = OffloadTimingCollector._build_report(self._offload_timing_measure)  # noqa: SLF001
        self._offload_timing_measure.clear()
        return report

    def _make_piecewise_prefetch_policy(self) -> PiecewisePrefetchPolicy:
        """Return a piecewise prefetch policy (disabled no-op when check is off)."""
        if not self.enable_piecewise_prefetch_check:
            return PiecewisePrefetchPolicy(enabled=False)
        return PiecewisePrefetchPolicy(enabled=True, strict=self.strict_piecewise_prefetch)

    def _make_shm_block_name_fn(self) -> Callable[[int], str] | None:
        """Build a block-naming function from the SHM namespace, if available."""
        if self.shm_namespace is not None:
            from flextensor.shm.namespace import weight_block_name

            ns = self.shm_namespace

            def _name_fn(index: int) -> str:
                return weight_block_name(ns, index)

            return _name_fn

        if self.use_shm:
            logger.warning("SHM enabled but shm_namespace is None — using PID-based block names (not shareable)")
        return None

    def _is_unique_resident(self) -> bool:
        if isinstance(self.tensor_manager_load_strategy, AllLayersStrategy):
            return self.tensor_manager_load_strategy.unique_resident
        return isinstance(self.tensor_manager_load_strategy, UniqueBlockResidentStrategy)

    def _is_pipelined_fill(self) -> bool:
        """Whether fill copies need per-trap waits before compute.

        Keep the strategy mapping; rotating-block rearrangement does not apply."""
        return self._is_unique_resident() and bool(getattr(self.tensor_manager_load_strategy, "pipelined_fill", False))

    def _setup_allocation_block_loader(
        self, data: LoaderInputData, *, prepare_state: bool = True, release_tensor_memory: bool = True
    ) -> None:
        """Setup AllocationBlockController loader for 'allocation_block_transfer' loader type.

        Args:
            data: LoaderInputData containing loader configuration.
            prepare_state: Whether to prepare and store state after setup
                (False when loading from saved state).
            release_tensor_memory: When True (default) the controller frees each
                source weight in ``tensors_map`` after copying it into its pinned
                CPU block. Pass False for a pre-replan loader that keeps source
                weights intact so a later replan can rebuild a destructive loader
                from compiled per-layer timings.
        """
        allocation_ordered = data.allocation_ordered
        label_to_block_id = data.label_to_block_id
        transfer_to_compute_map = data.transfer_to_compute_map

        # Apply transfer rearrangement only during fresh computation (prepare_state=True)
        # When loading from state, rearrangements were already applied
        tensor_loader_class: Any = PreallocatedBatchTransferTensorLoader
        unique_resident = self._is_unique_resident()
        pipelined_fill = self._is_pipelined_fill()
        if pipelined_fill or (
            not unique_resident and any(label == compute for label, compute in transfer_to_compute_map.items())
        ):
            tensor_loader_class = PreallocatedBatchTransferTensorLoaderReordered
        elif self.rearrange_transfers and not unique_resident:
            tensor_loader_class = PreallocatedBatchTransferTensorLoaderReordered
            if prepare_state:
                transfer_to_compute_map, label_to_block_id, remapped_layers = rearrange_transfers(
                    transfer_to_compute_map,
                    label_to_block_id,
                    self.stats,
                    self.min_compute_transfer_gap,
                )
                allocation_ordered = create_allocation_ordered(label_to_block_id, self.stats)
                self._remap_transfer_labels(remapped_layers)

        block_name_fn = self._make_shm_block_name_fn()

        block_controller = AllocationBlockController(
            allocation_ordered,
            self.device_gpu,
            self.tensors_map,
            self.load_strategy,
            label_to_block_id,
            use_shm=self.use_shm,
            shm_block_name_map=data.shm_block_name_map,
            block_name_fn=block_name_fn,
            load_from_shm=self.load_from_shm,
            shm_owner=self.shm_owner,
            host_pinner=self.host_pinner,
            release_tensor_memory=release_tensor_memory,
            defer_shm=getattr(self, "cpu_ans_enabled", False),
            compressed_labels=frozenset(data.ans_block_descriptors) if self.load_from_shm else frozenset(),
            shared_gpu_blocks=self.gpu_blocks,
        )
        tensor_layer_loader = None
        try:
            self._configure_cpu_ans(block_controller, data)
            tensor_layer_loader = tensor_loader_class(
                self.stats,
                self.device_gpu,
                label_to_block_id,
                transfer_to_compute_map,
                allocation_controller=block_controller,
                offload_timing_collector=self._make_offload_timing_collector(),
                piecewise_prefetch_policy=self._make_piecewise_prefetch_policy(),
                unique_resident=unique_resident,
                gpu_blocks=self.gpu_blocks,
                pipelined_fill=pipelined_fill,
            )
            self.tensor_layer_loader = tensor_layer_loader

            if prepare_state:
                tensor_manager_state = self.prepare_tensor_manager_state(
                    self.loader_type,
                    allocation_ordered,
                    {},  # label_to_size_map is empty for allocation block loader
                    data.block_sizes,
                    self.load_strategy,
                    {},  # release_strategy is empty for block loaders
                    label_to_block_id,
                    self.stats,
                    transfer_to_compute_map,
                    shm_block_name_map=(block_controller.shm_block_name_map if self.use_shm else None),
                )
        except BaseException as primary_error:
            if tensor_layer_loader is not None and getattr(self, "tensor_layer_loader", None) is tensor_layer_loader:
                self.tensor_layer_loader = None
            try:
                block_controller.abort_construction(primary_error)
            except BaseException:
                # abort_construction retains retryable handles on the primary
                # error. Cleanup must not replace the wrapper failure.
                logger.warning("Allocation-block loader construction cleanup is incomplete", exc_info=True)
            raise

        if prepare_state:
            self.tensor_manager_state = tensor_manager_state
        block_controller.commit_construction()
        # Creator/follower is a one-build role. Retaining follower mode would
        # make a later fresh offload on this reusable TensorManager attach stale
        # namespace blocks. The controller keeps its own immutable role for
        # teardown; failures above leave this flag intact so callers can retry.
        self.load_from_shm = False

    def _benchmark_tensor_statistics(self) -> dict[int, TensorStatistics]:
        """
        Benchmark tensor transfer times for all tracked tensors.

        Returns:
            Dictionary mapping tensor_id to TensorStatistics.
        """
        benchmark_tensors = BenchmarkTensorProcessor(device_gpu=self.device_gpu)
        for _tensor_id, tensor in self.tensors_map.items():
            benchmark_tensors.process(tensor)
        return benchmark_tensors.get_results()["tensor_statistics_map"]

    def _get_memory_transfer_stats(self) -> dict[int, float]:
        """
        Get memory transfer statistics for the strategy.

        Extracts from layer stats for KnapsackStrategy, GreedyStrategy, NthLayerStrategy.
        Uses live GPU benchmarking for all other strategies.

        Returns:
            Dictionary mapping tensor size (bytes) to transfer time (ms).
        """
        if isinstance(
            self.tensor_manager_load_strategy,
            (KnapsackStrategy, GreedyStrategy, NthLayerStrategy, UniqueBlockResidentStrategy, AllLayersStrategy),
        ):
            return extract_memory_transfers_from_layer_stats(self.stats)
        return benchmark_memory_transfers(self.stats, self.device_gpu, host_pinner=self.host_pinner)

    def get_memory_transfer_stats(self) -> dict[int, float] | None:
        """Get the memory transfer statistics computed during profiling.

        Returns:
            Dictionary mapping tensor size (bytes) to transfer time (ms),
            or None if profiling has not yet completed.
        """
        return self.memory_transfer_stats

    def _report_cross_layer_access(self) -> None:
        """Warn about tensors that triggered the getter fallback during profiling.

        Each id was read from outside its declared layer window. Each
        access issues an inline H2D copy and taints the *currently active
        trap* if one was open at the time (see
        :meth:`mark_current_trap_tainted`); accesses outside any trap
        window do not taint a duration sample.
        """
        if not self.observed_cross_refs:
            return
        logger.warning(
            "Cross-layer tensor access detected: %d tensor(s) read outside their "
            "declared layer window during profiling; each read issued an inline H2D "
            "copy and, when it happened inside an active trap, tainted that trap's "
            "duration sample. Tensors: %s",
            len(self.observed_cross_refs),
            format_tensor_id_hint(self.observed_cross_refs, self.tensor_id_to_name_map),
        )

    def prepare_infer_mode(self) -> None:
        """Prepare inference mode from fresh profiling data.

        This method is called after profiling to compute the load strategy and create
        the appropriate loader for inference.
        """
        # View-mode profile owns a per-profile rotating block plus a shared
        # prefix; release them before inference allocates its own per-strategy
        # CPU/GPU blocks. The CUDA caching allocator keeps the freed bytes in
        # its pool, so inference's allocations reuse them without going back
        # to the driver.
        self._teardown_profile_block_controller()

        duration_analyzer = report_profiling_quality(self.layer_statistics_collector)
        self._report_cross_layer_access()

        self.layer_stats = self.layer_statistics_collector.get_layer_stats()
        # Remove tensors that are not parameters!
        self.build_parameters_mapping(self.model)
        tensors_map_keys = set(self.tensors_map.keys())
        tensors_names_keys = set(self.tensor_id_to_name_map.keys())
        difference = tensors_map_keys.difference(tensors_names_keys)
        self.layer_stats = IterativeLayerStatisticsFilter().filter_excluding_tensor_ids(
            self.layer_stats,
            difference,
        )

        # Drop runtime-detected cross-module refs: their ``.data`` is
        # already GPU-resident (mutated by the getter fallback), so any
        # strategy_map entry would cost a per-cycle D2D alloc/copy/free.
        if self.observed_cross_refs:
            self.layer_stats = IterativeLayerStatisticsFilter().filter_excluding_tensor_ids(
                self.layer_stats,
                self.observed_cross_refs,
            )

        # Remove duplicates
        self.layer_stats = IterativeLayerStatisticsFilter().filter_by_tensor_ids(
            self.layer_stats,
            set(self.tensors_map.keys()),
        )

        self.tensor_statistics_map = self._benchmark_tensor_statistics()
        self.stats = compute_layer_statistics(self.layer_stats, self.tensor_statistics_map)
        self.memory_transfer_stats = self._get_memory_transfer_stats()

        self._build_first_inference_loader(
            lambda release: self._compute_strategy_and_build_loader(
                release_tensor_memory=release, duration_analyzer=duration_analyzer
            )
        )

    def _capture_replan_sources(self) -> None:
        if getattr(self, "cpu_ans_enabled", False):
            self._ans_replan_available = True
            self._replan_source_data = {}
        else:
            self._replan_source_data = {tid: self.tensors_map[tid].data for tid in self.tensors_map}

    def _compute_strategy_and_build_loader(
        self,
        *,
        release_tensor_memory: bool = True,
        duration_analyzer: LayerStatisticsAnalyzer | None = None,
    ) -> None:
        """Compute the load strategy from ``self.stats`` and build the inference loader.

        Shared by :meth:`prepare_infer_mode` (first build) and
        :meth:`replan_from_compiled_durations` (corrected rebuild). Reads the
        already-computed ``self.stats`` and ``self.memory_transfer_stats`` so the
        re-plan can call it after rewriting per-layer durations, without
        re-running discovery/profiling.

        Args:
            release_tensor_memory: Forwarded to the block loader. False builds a
                non-destructive pre-replan loader that preserves ``tensors_map``
                until a compiled-duration replan rebuilds the loader.
        """
        memory_stats = self.memory_transfer_stats
        shared_bytes = self.gpu_blocks.allocated_bytes if self.gpu_blocks is not None else 0
        max_gpu_mem_bytes = resolve_gpu_budget(
            self._max_gpu_mem_fraction, self.device_gpu, logger=logger, reusable_bytes=shared_bytes
        )
        budget_reservation = reserve_strategy_invisible_gpu_budget(
            max_gpu_mem_bytes,
            model=self.model,
            loader_type=self.loader_type,
            device_gpu=self.device_gpu,
            layer_stats=self.stats,
            tensors_map=self.tensors_map,
        )
        if (
            self.enable_diagnostics
            and budget_reservation.reserved_bytes
            and max_gpu_mem_bytes is not None
            and budget_reservation.effective_budget is not None
        ):
            get_diagnostics_logger().info(
                "GPU memory reserved for always-resident tensors: %.2f MiB (%d tensor(s)). "
                "Strategy budget: %.2f MiB -> %.2f MiB.",
                budget_reservation.reserved_bytes / 1024**2,
                budget_reservation.reserved_count,
                max_gpu_mem_bytes / 1024**2,
                budget_reservation.effective_budget / 1024**2,
            )
        strategy_gpu_budget = self._reserve_ans_codec(budget_reservation.effective_budget)
        result = self._planning_strategy(memory_stats).compute(self.stats, memory_stats, strategy_gpu_budget)
        self._record_ans_plan(result)
        load_strategy = remove_layers_compound(result.strategy_map, self.stats, self.remove_layers_operations)
        if shared_bytes and self._max_gpu_mem_fraction is not None and result.block_data is not None:
            self._validate_shared_plan_budget(
                load_strategy, result.block_data, shared_bytes, budget_reservation.reserved_bytes
            )
        if max_gpu_mem_bytes is not None and memory_stats:
            warn_budget_slowdown(
                max_gpu_mem_bytes,
                estimate_plan_overhead(result, self.stats, memory_stats),
                "forward pass with the profiled inputs",
                fraction_set=self._max_gpu_mem_fraction is not None,
                replan_pending=self._first_loader_non_destructive,
            )
        self.traps_duration_ms = _compute_duration(self.stats)
        self.load_strategy = load_strategy
        self.block_data = result.block_data

        # Auto-enable rearrange_transfers when there are permanent gap layers
        # (layers with zero tensors).  Unique-slot residency is identity fill
        # and must not be remapped onto a rotating pipeline.
        if not self.rearrange_transfers and not self._is_unique_resident():
            has_permanent_gaps = any(len(layer.tensors) == 0 and i > 0 for i, layer in enumerate(self.stats))
            if has_permanent_gaps and strategy_has_transfer_gaps(load_strategy, self.stats):
                self.rearrange_transfers = True
                logger.info("Auto-enabled rearrange_transfers: detected permanent gap layers")

        self._log_inference_diagnostics(self.block_data, duration_analyzer=duration_analyzer)

        # Create LoaderInputData from fresh computation
        if self.loader_type == "strategy":
            loader_data = LoaderInputData()  # Strategy loader uses minimal data
        else:
            if self.block_data is None:
                raise ValueError("Block data not available. Strategy must compute block_data for block loaders.")
            block_sizes = self.block_data.block_sizes
            if isinstance(block_sizes, list):
                block_sizes = dict(enumerate(block_sizes))
            loader_data = LoaderInputData(
                gpu_budget_bytes=max_gpu_mem_bytes,
                allocation_ordered=self.block_data.allocation_ordered,
                label_to_block_id=self.block_data.label_to_block_id,
                transfer_to_compute_map=self.block_data.transfer_to_compute_map,
                label_to_size_map=self.block_data.label_to_size_map,
                block_sizes=block_sizes,
            )

        self._create_loader(loader_data, prepare_state=True, release_tensor_memory=release_tensor_memory)

    def _reserve_ans_codec(self, budget: int | None) -> int | None:
        """``budget`` less the CPU-ANS codec reserve, so codec allocations fit what the strategy leaves."""
        if not self.cpu_ans_enabled or budget is None:
            return budget
        codec_bytes = ans_codec_reserve_bytes(self.ans_buffer_bytes, self.stats, self.device_gpu)
        if budget - codec_bytes < MIN_GPU_BUDGET_BYTES:
            raise RuntimeError(
                "Insufficient strategy GPU budget after reserving CPU-ANS codec memory: "
                f"budget={budget} bytes, ans_codec_bytes={codec_bytes} bytes, "
                f"minimum_required={MIN_GPU_BUDGET_BYTES} bytes"
            )
        logger.info("CPU-ANS codec reserve: %d bytes; strategy budget %d bytes", codec_bytes, budget - codec_bytes)
        return budget - codec_bytes

    def _planning_strategy(self, memory_stats: dict[int, float] | None) -> Any:
        """The load strategy, wrapped to plan with CPU-ANS cost when ``cpu_ans_planning`` is on.

        Decode calibration and ratio sampling run once and are reused by a re-plan. Safely cleaned-up
        failures leave planning raw and the runtime timing every block. Incomplete cleanup aborts setup.
        """
        self._close_ans_planning()
        strategy = self.tensor_manager_load_strategy
        if not getattr(self, "cpu_ans_planning", False) or not memory_stats or self.load_from_shm:
            return strategy
        from flextensor.compression.planning import SKIP_PLANNING_HINT, CalibrationCleanupError, measure_planning_inputs
        from flextensor.memory_transfer_interpolator import MemoryTransferInterpolator
        from flextensor.strategy.cpu_ans import AnsPlannedStrategy

        if self._ans_planning_inputs is None:
            layers = {tensor.tensor_id: layer.label for layer in self.stats for tensor in layer.tensors}
            tensors = {tensor_id: self.tensors_map[tensor_id] for tensor_id in layers}
            try:
                self._ans_planning_inputs = measure_planning_inputs(
                    tensors,
                    layers,
                    MemoryTransferInterpolator(memory_stats),
                    self.device_gpu,
                    self.ans_buffer_bytes,
                    host_pinner=self.host_pinner,
                    use_shm=self.use_shm,
                )
            except CalibrationCleanupError as error:
                self._ans_planning_cleanup = error
                raise
            except TransferStreamSynchronizationError:
                raise
            except (RuntimeError, ValueError) as error:
                logger.warning(
                    "CPU-ANS planning unavailable, timing every block instead: %s. %s", error, SKIP_PLANNING_HINT
                )
                return strategy
        inputs = self._ans_planning_inputs
        return AnsPlannedStrategy(strategy, decode=inputs.decode, ratios=inputs.ratios)

    def _record_ans_plan(self, result: Any) -> None:
        from flextensor.strategy.cpu_ans import AnsStrategyResult

        self._ans_strategy_computed = True
        self._ans_plan = None
        if not isinstance(result, AnsStrategyResult) or result.cost is None:
            return
        self._ans_plan = {label: plan.use_ans for label, plan in result.ans_plan.items()}
        # A re-plan's tensors_map may already point into loader slots, so only the first plan is checked.
        if getattr(self, "cpu_ans_verify_plan", False) and not self._ans_plan_verified:
            self._ans_plan_verified = True
            from flextensor.compression.planning import measure_plan_ratios
            from flextensor.strategy.cpu_ans import verify_plan

            blocks = {
                label: {tensor.tensor_id: self.tensors_map[tensor.tensor_id] for tensor in result.strategy_map[label]}
                for label in result.ans_plan
            }
            verify_plan(result, measure_plan_ratios(blocks, self.device_gpu))

    def _validate_shared_plan_budget(
        self,
        load_strategy: dict[str, list[TensorStatistics]],
        blocks: BlockStrategyData,
        shared_bytes: int,
        invisible_bytes: int,
    ) -> None:
        """Credit only the shared bytes used by this plan, not unused capacity."""
        sizes = blocks.block_sizes
        block_bytes = sum(sizes.values() if isinstance(sizes, dict) else sizes)
        budget = resolve_gpu_budget(
            self._max_gpu_mem_fraction,
            self.device_gpu,
            logger=logger,
            reusable_bytes=min(shared_bytes, block_bytes),
        )
        offloaded = {tensor.tensor_id for tensors in load_strategy.values() for tensor in tensors}
        resident_sizes = {
            tensor.tensor_id: tensor.size_bytes
            for layer in self.stats
            for tensor in layer.tensors
            if tensor.tensor_id not in offloaded
        }
        required = block_bytes + sum(resident_sizes.values()) + invisible_bytes
        if budget is not None and required > budget:
            raise StrategyComputeError(
                "Shared offload exceeds the GPU weight budget: "
                "unused pool capacity cannot fund private resident weights"
            )

    def _rewrite_durations_with_compiled(self, durations_by_label: dict[str, float]) -> tuple[list, int]:
        """Return a new ``stats`` list with compiled durations, plus the rewrite count.

        Labels absent from ``durations_by_label`` (or with a non-positive time)
        keep their existing eager duration.
        """
        new_stats = []
        rewritten = 0
        for stat in self.stats:
            compiled_ms = durations_by_label.get(stat.label)
            if compiled_ms is not None and compiled_ms > 0:
                new_stats.append(stat.model_copy(update={"duration": float(compiled_ms)}))
                rewritten += 1
            else:
                new_stats.append(stat)
        return new_stats, rewritten

    def _restore_original_weights_before_replan(self) -> None:
        """Repoint managed ``param.data`` to ``_replan_source_data`` originals.

        Restores true CPU weights before the destructive rebuild, not stale
        loader-1 rolling-buffer views.
        """
        if getattr(self, "_ans_replan_available", False):
            self._restore_block_loader_tensor_data()
            return
        restored = 0
        for tid, original in self._replan_source_data.items():
            param = self.tensors_map.get(tid)
            if param is not None:
                param.data = original
                restored += 1
        logger.info(
            "FlexTensor re-plan: restored %d/%d params to original weights before rebuild.",
            restored,
            len(self._replan_source_data),
        )

    def replan_from_compiled_durations(
        self,
        durations_by_label: dict[str, float],
        model: Any,
    ) -> bool:
        """Recompute offload strategy from compiled per-layer timings and rebuild the loader.

        Rewrites **compute** durations only, then rebuilds a destructive loader
        from intact weights, repoints ``param.data``, and releases loader-1.
        Reuses the existing :attr:`memory_transfer_stats` size→time curve for
        H2D cost (tensor sizes / bandwidth are assumed unchanged under
        CUDA-graph replay). Runtime offload-timing ``transfer_ms`` / ``wait_ms``
        are not strategy inputs — see
        :meth:`~flextensor.offload_timing.OffloadTimingReport.compute_budgets_by_profile_label`.

        Safe without recompile: the graph reads ``param.data`` each call and
        drives the loader via ``pre_compute/post_compute`` custom ops.

        Args:
            durations_by_label: ``label -> compiled compute / hiding budget (ms)``.
            model: Live model to repoint onto the rebuilt block views.

        Returns:
            True if replanned; False if nothing to do.
        """
        if getattr(self, "gpu_blocks", None) is not None:
            raise RuntimeError(
                "Strategy replan is not supported with shared GPU blocks; prepare a new pool to change the layout"
            )
        if not durations_by_label:
            logger.warning("FlexTensor re-plan: no compiled durations supplied; keeping eager-profile strategy.")
            return False
        if not self.stats:
            logger.warning("FlexTensor re-plan: no layer statistics available; cannot re-plan.")
            return False
        if not self._replan_source_data and not getattr(self, "_ans_replan_available", False):
            logger.warning(
                "FlexTensor re-plan: original-weight snapshot is missing "
                "(_first_loader_non_destructive was not armed before the first build, or the "
                "snapshot was dropped after a failed loader build); "
                "refusing to rebuild to avoid corrupting weights. Keeping eager-profile strategy."
            )
            return False

        new_stats, rewritten = self._rewrite_durations_with_compiled(durations_by_label)
        if rewritten == 0:
            logger.warning(
                "FlexTensor re-plan: none of the %d compiled durations matched a profiled layer label; "
                "keeping eager-profile strategy.",
                len(durations_by_label),
            )
            return False

        logger.info(
            "FlexTensor re-plan: rewriting %d/%d layer durations with compiled timings and recomputing strategy.",
            rewritten,
            len(self.stats),
        )
        saved_stats = self.stats

        self._restore_original_weights_before_replan()

        # Release loader-1 before rebuild; restore already detached ``param.data``.
        # Frees GPU blocks early so peak memory stays ~1x during re-plan.
        old_loader = self.tensor_layer_loader
        # A failed rebuild must not leave a released loader installed.
        self.tensor_layer_loader = None
        expect_gpu_blocks = self.loader_type in {"allocation_block_transfer", "raw_block_transfer"}
        try:
            problems = self._release_loader_blocks(old_loader, expect_gpu_blocks=expect_gpu_blocks)
        except Exception as error:
            # Only synchronization and CPU-ANS teardown failures propagate; both stop the rebuild.
            self._orphaned_loaders.append((old_loader, expect_gpu_blocks))
            self._replan_failed_reason = f"{type(error).__name__}: {error}"
            raise
        if problems:
            # Keep partially released blocks reachable for shutdown retry.
            self._orphaned_loaders.append((old_loader, expect_gpu_blocks))
            logger.warning(
                "FlexTensor re-plan: previous loader was not fully released (%s); "
                "GPU memory pressure may cause OOM during rebuild. Retained for retry at shutdown().",
                "; ".join(problems),
            )

        # Recompute strategy + build the destructive inference loader from the
        # (now-restored) source weights. ``self.model`` is temporarily set so the
        # strategy-invisible GPU budget reservation sees the real residents.
        self.model = model
        try:
            self.stats = new_stats
            self._compute_strategy_and_build_loader(release_tensor_memory=True)
            # Repoint the live model's params onto the rebuilt block views.
            self.prepare_final_model(model)
        except Exception as exc:
            self.stats = saved_stats
            # Retain source weights: prepare_final_model may have partially installed dead views.
            self._replan_failed_reason = f"{type(exc).__name__}: {exc}"
            # Log the traceback: this crosses vLLM/Ray boundaries that drop __cause__.
            logger.exception("FlexTensor re-plan: rebuild failed after releasing the inference loader.")
            raise RuntimeError(
                f"FlexTensor compiled-offload: replan failed after releasing the inference loader "
                f"(underlying error: {type(exc).__name__}: {exc}). Inference is unsafe. Restart the process; "
                "free GPU memory and retry, or use compiled view-profile "
                "(compile_fn + profile_mode='view') instead of replan."
            ) from exc
        finally:
            self.model = None

        # The rebuild has consumed the originals (offloaded weights were copied
        # into the new blocks and emptied); drop the snapshot so the host memory
        # it pinned can be reclaimed.
        self._replan_source_data = {}
        self._ans_replan_available = False

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return True

    def _release_orphaned_loaders(self) -> None:
        """Retry releasing loaders whose re-plan teardown only partially succeeded.

        Best-effort: a loader that fails again is dropped, since shutdown() is the
        last chance to free it and there is nothing further to retry against.
        Synchronization and CPU-ANS teardown failures keep the remaining loaders for a retry.
        """
        if not self._orphaned_loaders:
            return
        pending, self._orphaned_loaders = self._orphaned_loaders, []
        for index, (loader, expect_gpu_blocks) in enumerate(pending):
            # Missing block-release hooks must still count as failures on retry.
            try:
                problems = self._release_loader_blocks(loader, expect_gpu_blocks=expect_gpu_blocks)
            except Exception:
                self._orphaned_loaders.extend(pending[index:])
                raise
            if problems:
                logger.warning(
                    "FlexTensor shutdown: retained loader %s still not fully released (%s); "
                    "its blocks leak until process exit.",
                    type(loader).__name__,
                    "; ".join(problems),
                )

    def _release_loader_blocks(  # noqa: C901 - strict CPU-ANS teardown and best-effort release share one contract.
        self, loader: Any, *, expect_gpu_blocks: bool
    ) -> list[str]:
        """Release CPU/GPU blocks; return failures, including missing required hooks.

        ``expect_gpu_blocks`` requires a GPU release hook. Synchronization errors propagate, and so do
        CPU-ANS teardown errors: its compressed backing is the only source copy."""
        if loader is None:
            return []

        controller = getattr(loader, "allocation_controller", None)
        if (
            isinstance(controller, (AllocationBlockController, RawBlockController))
            and getattr(controller, "ans_transfer", None) is not None
        ):
            # Do not start a new generation after a failed sole-source teardown.
            loader.shutdown()
            controller.release_gpu_blocks()
            return []

        problems = []

        shutdown = getattr(loader, "shutdown", None)
        if callable(shutdown):
            try:
                shutdown()
            except TransferStreamSynchronizationError:
                raise
            except Exception:  # best-effort cleanup must not abort inference
                logger.exception("FlexTensor re-plan: error releasing the previous loader's CPU blocks.")
                problems.append("shutdown() raised, so pinned CPU blocks may be retained")
        else:
            problems.append("loader exposes no shutdown(), so pinned CPU blocks were never released")

        controller = getattr(loader, "allocation_controller", None)
        release_gpu_blocks = getattr(controller, "release_gpu_blocks", None)
        if callable(release_gpu_blocks):
            try:
                release_gpu_blocks()
            except Exception:  # best-effort cleanup must not abort inference
                logger.exception("FlexTensor re-plan: error releasing the previous loader's GPU blocks.")
                problems.append("release_gpu_blocks() raised, so GPU blocks may be retained")
        elif expect_gpu_blocks:
            problems.append(
                "loader exposes no allocation_controller.release_gpu_blocks(), so GPU blocks were never released"
            )

        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:  # a sticky CUDA error must not abort the rest of teardown
                logger.exception("FlexTensor re-plan: empty_cache() failed after releasing the loader.")
        return problems

    def prepare_tensor_manager_state(
        self,
        loader_type: str,
        allocation_ordered: dict[int, list[str]],
        label_to_size_map: dict[str, int],
        block_sizes: dict[int, int],
        load_strategy: dict[str, list[TensorStatistics]],
        release_strategy: dict[str, list[TensorStatistics]],
        label_to_block_id: dict[str, int],
        stats: list[LayerStatistics],
        transfer_to_compute_map: dict[str, str],
        shm_block_name_map: dict[str, str] | None,
    ) -> TensorManagerState:
        """Delegate to TensorManagerStateHandler for state preparation."""
        state_handler = TensorManagerStateHandler(self)
        return state_handler.prepare_state(
            loader_type=loader_type,
            allocation_ordered=allocation_ordered,
            label_to_size_map=label_to_size_map,
            block_sizes=block_sizes,
            load_strategy=load_strategy,
            release_strategy=release_strategy,
            label_to_block_id=label_to_block_id,
            stats=stats,
            transfer_to_compute_map=transfer_to_compute_map,
            shm_block_name_map=shm_block_name_map,
        )

    def _validate_state_residency(self, state: TensorManagerState) -> None:
        """Reject incompatible saved plans before moving or rebinding weights."""
        strategy = getattr(self, "tensor_manager_load_strategy", None)
        if isinstance(strategy, AllLayersStrategy):
            eligible = {tensor.name for layer in state.stats for tensor in layer.tensors if tensor.size_bytes > 0}
            offloaded = {tensor.name for tensors in state.load_strategy.values() for tensor in tensors}
            missing = eligible - offloaded
            if missing:
                raise ValueError(
                    "Saved profile keeps managed weights resident but keep_resident_weights=False; "
                    f"re-profile with the new policy. Resident tensors: {sorted(missing)}"
                )
        unique = isinstance(strategy, UniqueBlockResidentStrategy) or (
            isinstance(strategy, AllLayersStrategy) and strategy.unique_resident
        )
        slots = list(state.label_to_block_id.values())
        if unique and len(set(slots)) != len(slots):
            raise ValueError("Saved profile reuses GPU slots; full-model residency requires unique slots. Re-profile.")

    def restore_state(
        self,
        model: torch.nn.Module | dict[str, object] | ModelDict,
        state: TensorManagerState,
        *,
        load_from_shm: bool = False,
    ) -> None:
        """Delegate to TensorManagerStateHandler for state restoration."""
        self._validate_state_residency(state)
        state_handler = TensorManagerStateHandler(self)
        state_handler.restore_state(
            cast("torch.nn.Module | dict[str, object]", model), state, load_from_shm=load_from_shm
        )
        if isinstance(model, torch.nn.Module):
            # ``set_model()`` intentionally builds the parameters-only mapping
            # used by fresh profiling. Restored-state export happens after
            # ``initialize_inference()`` clears ``self.model``, however, so it
            # cannot recover resident buffers later via ``prepare_state``.
            # Preserve their live ids here without changing fresh-profile
            # filtering semantics.
            for name, buffer in model.named_buffers():
                self.tensor_id_to_name_map.setdefault(id(buffer), name)

    def export_state(self) -> TensorManagerState:
        """Export a deep-isolated snapshot rebuilt from the live block runtime.

        Returns:
            A state containing current tensor IDs, view IDs, statistic names,
            and SHM block names.

        Raises:
            RuntimeError: If no restored state or live allocation-block
                controller is available.
        """
        restored_state = self.tensor_manager_state
        if restored_state is None:
            raise RuntimeError("Cannot export TensorManager state: no live restored state is available")
        if self.loader_type != "allocation_block_transfer" or restored_state.loader_type != self.loader_type:
            raise RuntimeError("TensorManager state export requires loader_type='allocation_block_transfer'")

        loader = self.tensor_layer_loader
        controller = getattr(loader, "allocation_controller", None)
        if not isinstance(controller, AllocationBlockController):
            raise RuntimeError("TensorManager state export requires a live AllocationBlockController")

        exported = TensorManagerStateHandler(self).prepare_state(
            loader_type=restored_state.loader_type,
            allocation_ordered=restored_state.allocation_ordered,
            label_to_size_map=restored_state.label_to_size_map,
            block_sizes=restored_state.block_sizes,
            load_strategy=self.load_strategy,
            release_strategy=restored_state.release_strategy,
            label_to_block_id=restored_state.label_to_block_id,
            stats=self.stats,
            transfer_to_compute_map=restored_state.transfer_to_compute_map,
            shm_block_name_map=controller.shm_block_name_map,
        )
        exported.profile_metadata = restored_state.profile_metadata
        return copy.deepcopy(exported)

    def plan_state_adoption(
        self,
        model: torch.nn.Module,
        state: TensorManagerState,
        *,
        host_reserve_bytes: int = _STATE_ADOPTION_HOST_RESERVE_BYTES,
        gpu_reserve_bytes: int = _STATE_ADOPTION_GPU_RESERVE_BYTES,
    ) -> StateTransitionPlan:
        """Plan a read-only transition from ``model`` to a saved placement.

        Args:
            model: Model whose current tensor placement is captured.
            state: Saved profile describing the target placement and loader strategy.
            host_reserve_bytes: Available host memory excluded from planning. The
                4-GiB default leaves room for Python, framework, and loader setup;
                tune it for the deployment rather than treating it as an invariant.
            gpu_reserve_bytes: Available GPU memory excluded from planning. The
                1-GiB default leaves room for CUDA/framework runtime growth; tune it
                for the deployment rather than treating it as an invariant.

        Returns:
            A transition plan. This method does not move or pin tensors, allocate
            loaders, patch ``model``, or activate the manager.

        Raises:
            ValueError: If the reserves are invalid, the saved profile is
                incompatible with this manager or model, or its metadata is invalid.
            RuntimeError: If the planned transition exceeds available capacity.
        """
        self._validate_state_residency(state)
        if state.loader_type != self.loader_type:
            raise ValueError(
                f"Saved state uses loader_type='{state.loader_type}' but TensorManager is configured "
                f"with loader_type='{self.loader_type}'. Re-profile or use a matching transfer mode."
            )
        if type(host_reserve_bytes) is not int or host_reserve_bytes < 0:
            raise ValueError("host_reserve_bytes must be a non-negative integer")
        if type(gpu_reserve_bytes) is not int or gpu_reserve_bytes < 0:
            raise ValueError("gpu_reserve_bytes must be a non-negative integer")
        host_available_bytes = psutil.virtual_memory().available
        gpu_memory = CUDAMemorySnapshot.capture(self.device_gpu)
        current = capture_model_state(model)
        pinning: PinningMode = (
            "none" if not self.pinned_memory else "in_place" if self.host_pinner.registry is not None else "copy"
        )
        target, transition = target_from_profile(
            current,
            state,
            target_device=str(self.device_gpu),
            pinning=pinning,
            use_shm=self.use_shm,
            release_per_block=self._rebuilds_sources_from_blocks(),
        )
        return plan_state_transition(
            current,
            target,
            transition=transition,
            capacity=MemoryCapacity(
                host_bytes=max(0, host_available_bytes - host_reserve_bytes),
                gpu_bytes=max(0, gpu_memory.available_bytes - gpu_reserve_bytes),
            ),
        )

    def _rebuilds_sources_from_blocks(self) -> bool:
        # CPU-ANS block construction records a rollback and frees each source once its block is packed.
        return (
            bool(getattr(self, "cpu_ans_enabled", False))
            and self.loader_type in BLOCK_TRANSFER_MODES
            and not (self.use_shm and self.load_from_shm)
        )

    def block_rebuilt_tensors(self) -> set[int]:
        """Return ``id()`` of adopted tensors that a failed takeover rebuilds from loader blocks.

        Call after :meth:`restore_adopted_state`. Callers need not retain these
        tensors' sources: construction rollback restores them before the loader
        commits, and :meth:`shutdown` restores them afterwards.
        """
        state = self.tensor_manager_state
        if state is None or not self._rebuilds_sources_from_blocks():
            return set()
        return {id(self.tensors_map[stat.tensor_id]) for stats in state.load_strategy.values() for stat in stats}

    def execute_state_adoption(self, model: torch.nn.Module, plan: StateTransitionPlan) -> None:
        """Execute a plan returned by :meth:`plan_state_adoption`.

        This operation is not transactional. If a migration or pinning step
        fails, the exception reports completed and current groups, but completed
        groups are not rolled back. Run it before loader construction,
        ``torch.compile``, or CUDA-graph capture because it replaces live tensor
        storages and invalidates earlier references or captures. After success, call
        :meth:`restore_adopted_state` before constructing the saved-state loader.

        Args:
            model: Model captured when the plan was created.
            plan: Validated storage migration and pinning plan.
        """
        TensorManagerStateHandler(self).execute_state_adoption(model, plan)

    def restore_adopted_state(self, model: torch.nn.Module, state: TensorManagerState) -> None:
        """Restore saved loader metadata after successful state adoption.

        Rebinds saved tensor IDs, strategies, statistics, and model ownership
        without repeating placement preprocessing established by
        :meth:`execute_state_adoption`.

        Args:
            model: Model whose state-adoption plan was executed.
            state: Saved profile used to create that plan.
        """
        self._validate_state_residency(state)
        TensorManagerStateHandler(self).restore_state(model, state, preprocess_model_state=False)

    def _save_state_to_file(self, file_path: Path | str) -> None:
        """Internal: Save state to a specific file path."""
        if self.tensor_manager_state is None:
            raise RuntimeError(
                "Cannot save profile: no state available. "
                "Profile is only available after profiling completes and inference mode is initialized."
            )
        TensorManagerStateHandler.save_to_file(file_path, self.tensor_manager_state)

    def _load_state_from_file(self, file_path: Path | str) -> TensorManagerState:
        """Internal: Load state from a specific file path."""
        return TensorManagerStateHandler.load_from_file(file_path)

    def save_profile(self, profile_directory: str) -> None:
        """Save current profile to directory.

        Args:
            profile_directory: Directory to save profile to; created if missing.

        Raises:
            ProfileNotDurableError: If ``profile.json`` was replaced but syncing
                its directory failed; the new profile is in place.
            OSError: If the save fails before ``profile.json`` is replaced; the
                previous file is unchanged.
        """
        self._save_state_to_file(Path(profile_directory) / "profile.json")

    def load_state(self, profile_directory: str) -> TensorManagerState:
        """Load profile state from directory without restoring.

        Use this when you need access to the state object before restoring,
        e.g., to read state.gpu_tensors_names or state.view_tensors_names.

        Args:
            profile_directory: Directory containing the profile

        Returns:
            The loaded state object
        """
        profile_file = Path(profile_directory) / "profile.json"
        return self._load_state_from_file(profile_file)

    def load_profile(self, profile_directory: str, model: torch.nn.Module) -> None:
        """Load profile from directory and restore state to model.

        This method loads a saved TensorManagerState and restores it to the manager,
        but does NOT configure loaders or finalize the manager for inference. It only
        sets the internal tensor_manager_state and associates the model.

        After calling this method, you MUST call the following methods in order:

        1. initialize_warmup() - Configures tensor layer loaders via prepare_infer_load_mode()
           and patches the model with inference traps via prepare_final_model().

        2. initialize_profile() - Prepares the model for profiling mode. When a saved state
           exists, this is a no-op and returns the model as-is. However, if there are changes
           that require re-profiling, this method handles the profile mode setup.

        3. initialize_inference() - Finalizes the manager for inference mode and releases
           the internal model reference (sets self.model = None) to free memory.

        Example:
            >>> tm = TensorManager(device_gpu="cuda:0", ...)
            >>> tm.load_profile("/path/to/profile", model)
            >>> model = tm.initialize_warmup()  # Required: configures loaders and patches model
            >>> model = tm.initialize_profile()  # Prepares profiling (no-op if state exists)
            >>> model = tm.initialize_inference()  # Releases model reference
            >>> # Now the model is ready for inference

        Args:
            profile_directory: Directory containing the profile.
            model: Model to restore state to. The model should match the architecture
                used when the profile was originally saved.

        Note:
            Future versions may add an optional parameter to automatically run
            finalization (initialize_warmup, initialize_profile, initialize_inference)
            after loading the profile.
        """
        state = self.load_state(profile_directory)
        self.restore_state(model, state)

    def suspend_profiling(self) -> None:
        """Suppress duration recording; see :class:`~flextensor.helpers.ProfilingSuspender`."""
        self._profiling_suspender.suspend()

    def resume_profiling(self) -> None:
        """Release one outstanding :meth:`suspend_profiling` call."""
        self._profiling_suspender.resume()

    # See `flextensor.helpers.ProfilingSuspender.suspended` for the `-> Any` rationale
    # (beartype + @contextmanager cross-version compatibility).
    @contextmanager
    def pause_profiling(self) -> Any:
        """Context-manager form of :meth:`suspend_profiling` / :meth:`resume_profiling`.

        Shares the refcount, so it nests freely with the raw methods.
        """
        with self._profiling_suspender.suspended():
            yield

    def is_profiling_suspended(self) -> bool:
        """``True`` while any :meth:`suspend_profiling` call is outstanding."""
        return self._profiling_suspender.is_suspended()

    def clear_profiling_durations(self) -> None:
        """Clear all accumulated duration measurements.

        No-op if no collector is active.
        """
        if self.layer_statistics_collector is not None:
            self.layer_statistics_collector.clear_duration_measurements()

    def record_tensors(
        self,
        label: str,
        tensor_ids: list[int] | set[int],
        *,
        respect_suspension: bool = False,
    ) -> None:
        """Record tensor IDs without a duration sample.

        Whether to skip recording while profiling is suspended:

        * **DISCOVERY** (default, ``WarmupTrap``): always record.
        * **PROFILING** (``Trap`` tainted branch): skip while suspended.

        No-op if no collector is active, or if ``respect_suspension`` is
        ``True`` while profiling is currently suspended.
        """
        if self.layer_statistics_collector is None:
            return
        if respect_suspension and self.is_profiling_suspended():
            return
        self.layer_statistics_collector.add_tensors(label, tensor_ids)

    def record_all(self, label: str, tensor_ids: list[int] | set[int], duration_ms: float) -> None:
        """Record tensor IDs and duration for a PROFILING-phase trap exit.

        No-op if no collector is active or profiling is suspended. Suspending
        skips both the tensor IDs and the duration sample so a paused warmup
        pass cannot widen per-layer tensor sets on data-dependent models
        (MoE / conditional branches).
        """
        if self.layer_statistics_collector is None:
            return
        if self.is_profiling_suspended():
            return
        self.layer_statistics_collector.add_tensors(label, tensor_ids)
        self.layer_statistics_collector.add_duration(label, duration_ms)

    def record_duration(self, label: str, duration_ms: float) -> None:
        """Record a duration sample unless profiling is suspended.

        No-op if no collector is active or profiling is suspended.
        """
        if self.layer_statistics_collector is None:
            return
        if not self.is_profiling_suspended():
            self.layer_statistics_collector.add_duration(label, duration_ms)

    def trap(self, name: str) -> Any:
        return self.trap_class(self, name, self.device_gpu)

    def is_current_trap_tainted(self) -> bool:
        """Whether the active trap window has been marked tainted."""
        return self._active_trap_tainted

    def reset_current_trap_taint(self) -> None:
        """Clear the taint flag after a trap consumes it, so the next window starts clean."""
        self._active_trap_tainted = False

    def _is_trap_active(self) -> bool:
        """Whether a profile or warmup trap window is currently open.

        Inference traps intentionally do not acquire the nesting guard, so
        this returns ``False`` during inference.
        """
        return self.trap_nesting_guard.is_active()

    def mark_current_trap_tainted(self) -> None:
        """Mark the active trap window as corrupted; its duration sample will be dropped.

        Called by :func:`flextensor.model_extension._promote_cross_layer_tensor` when a
        cross-module reference forces an inline CPU->GPU copy. No-op when no trap is
        active (see
        :meth:`_is_trap_active`) — getter calls outside a trap window must
        not poison a future trap's duration sample.
        """
        if not self._is_trap_active():
            return
        self._active_trap_tainted = True

    def release_memory(self) -> None:
        if self.tensor_layer_loader is not None:
            self.tensor_layer_loader.release_memory()

    def _restore_block_loader_tensor_data(self) -> None:
        controller = getattr(self.tensor_layer_loader, "allocation_controller", None)
        if (
            isinstance(controller, (AllocationBlockController, RawBlockController))
            and getattr(controller, "ans_transfer", None) is not None
        ):
            self._restore_ans_block_loader(controller)
            return
        if isinstance(controller, AllocationBlockController):
            views_by_label = {label: block.views for label, block in controller.block_map_cpu.items()}
        elif isinstance(controller, RawBlockController):
            views_by_label = {
                label: controller.reconstruct_original_shapes(block, controller.block_meta_map[label])
                for label, block in controller.block_map_cpu.items()
            }
        else:
            return

        for label, views in views_by_label.items():
            for tensor_id, source_view in zip(controller.label_to_cpu_tensor_id_map[label], views, strict=True):
                tensor = self.tensors_map[tensor_id]
                if isinstance(controller, AllocationBlockController) and not controller.shared_ready:
                    set_tensor_data(tensor, source_view)
                    continue
                current_data = get_tensor_data(tensor)
                current_storage = current_data.untyped_storage()._cdata  # noqa: SLF001
                loader_storage = (
                    controller.tensor_id_to_view_map[tensor_id].untyped_storage()._cdata  # noqa: SLF001
                )
                if current_storage == loader_storage:
                    # Regular CPU blocks are ordinary tensor storage. Rebinding
                    # transfers ownership to the model, so controller teardown
                    # can drop its references without a second full weight copy.
                    # SHM blocks are explicitly unmapped by ``block.release()``
                    # and therefore still need independent storage.
                    requires_copy = (
                        controller.block_map_cpu[label].shm_block is not None
                        if isinstance(controller, AllocationBlockController)
                        else False
                    )
                    restored_data = (
                        source_view.clone(memory_format=torch.preserve_format) if requires_copy else source_view
                    )
                    set_tensor_data(tensor, restored_data)

    def _restore_ans_block_loader(  # noqa: C901 - quiescing, recovery, and rebinding form one source handoff.
        self, controller: RawBlockController | AllocationBlockController
    ) -> None:
        ans = controller.ans_transfer
        if ans is None:
            raise RuntimeError("CPU-ANS backing is not available")
        # Restore only after all output consumers have finished. The decoder uses
        # the same slots and must not be blocked by this loader's abandoned lease.
        if self.device_gpu.type == "cuda":
            torch.cuda.synchronize(self.device_gpu)
        loader = self._runtime_preallocated_loader()
        if loader is not None:
            loader._quiesce_for_source_restore()  # noqa: SLF001 - manager owns the source-restoration boundary.
        if isinstance(controller, AllocationBlockController) and not controller.shared_ready:
            # No model binding or ANS source retirement happened before pool allocation.
            # On a failed deferred bind, the retained construction ledger performs recovery.
            controller.restore_deferred_sources()
            return
        for label in ans.layouts:
            pending = set()
            for tid in controller.label_to_cpu_tensor_id_map[label]:
                current = get_tensor_data(self.tensors_map[tid])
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
                    set_tensor_data(self.tensors_map[tid], restored)
            del views, source

    def _discard_block_loader_tensor_data(self) -> None:
        """Detach managed tensors from loader-owned storage without copying values.

        This is only safe when the caller explicitly discards the model.
        Rebinding projected loader views to empty tensors lets controller
        teardown release its rolling GPU blocks and CPU SHM blocks without
        first cloning every shared weight into private storage.
        """
        controller = getattr(self.tensor_layer_loader, "allocation_controller", None)
        if not isinstance(controller, (AllocationBlockController, RawBlockController)):
            return

        for tensor_id, loader_view in controller.tensor_id_to_view_map.items():
            tensor = self.tensors_map[tensor_id]
            current_data = get_tensor_data(tensor)
            current_storage = current_data.untyped_storage()._cdata  # noqa: SLF001
            loader_storage = loader_view.untyped_storage()._cdata  # noqa: SLF001
            if current_storage == loader_storage:
                discarded_data = torch.empty(0, dtype=current_data.dtype, device=current_data.device)
                set_tensor_data(tensor, discarded_data)

        if isinstance(controller, AllocationBlockController):
            # Deferred ANS recovery must not reconstruct an explicitly discarded model.
            # Cancel it only after every loader-backed tensor has been detached.
            controller.cancel_construction_recovery()

    def _restore_owned_module_classes(self) -> None:
        """Remove this manager's getters, keeping failed restorations available for retry."""
        class_restore_error: Exception | None = None
        for module in reversed(list(self._in_place_original_classes)):
            try:
                extension = _extension_class(module)
                owner_ref = extension.__dict__["_flextensor_manager_ref"] if extension is not None else None
                if owner_ref is not None and owner_ref() is self:
                    restore_nn_module(module)
            except Exception as error:
                if class_restore_error is None:
                    class_restore_error = error
            else:
                del self._in_place_original_classes[module]
        if class_restore_error is not None:
            raise class_restore_error

    def shutdown(self, *, preserve_model: bool = True) -> None:
        """Release TensorManager resources.

        Args:
            preserve_model: Restore loader-managed tensor values before
                releasing their backing blocks. When ``False``, detach those
                tensors without copying their values; the model is unusable
                afterward and must be discarded.
        """
        # A failed planner can still have in-flight uploads on its own stream. Quiesce it before
        # any loader teardown or registry-wide release, and retain it if cleanup must be retried.
        self._close_ans_planning()
        self._restore_owned_module_classes()

        if preserve_model:
            self._restore_block_loader_tensor_data()
        else:
            self._discard_block_loader_tensor_data()
        teardown_error: Exception | None = None
        cleanup_steps = [
            self._teardown_profile_block_controller,
            # Profile teardown can clear this reference; resolve it afterwards.
            lambda: self.tensor_layer_loader.shutdown() if self.tensor_layer_loader is not None else None,
            self._release_orphaned_loaders,
        ]
        for cleanup in cleanup_steps:
            try:
                cleanup()
            except TransferStreamSynchronizationError:
                # Outstanding transfers may still read pinned storage.
                raise
            except Exception as error:
                if teardown_error is None:
                    teardown_error = error
        try:
            self.host_pinner.release_all()
        except Exception:
            if teardown_error is None:
                raise
            logger.exception(
                "host_pinner.release_all() raised during shutdown; remaining pins will leak until process exit"
            )
        if teardown_error is not None:
            raise teardown_error

    def get_gpu_memory_usage(self) -> GPUMemoryUsage:
        """Get GPU memory usage by FlexTensor in inference mode.

        Returns the memory used by GPU transfer blocks and unmapped tensors
        that were moved to GPU. This method should be called after the manager
        has transitioned to inference mode (after discovery and profiling phases).

        Returns:
            GPUMemoryUsage: Memory breakdown with per-component bytes and MB values.
                See `GPUMemoryUsage` for field details.

        Raises:
            RuntimeError: If called before inference mode is initialized or after a
                failed compiled re-plan.

        Examples:
            >>> tensor_manager.initialize_inference()
            >>> usage = tensor_manager.get_gpu_memory_usage()
            >>> print(f"GPU blocks: {usage.blocks_mb:.2f} MB")
            >>> print(f"Unmapped tensors: {usage.unmapped_tensors_mb:.2f} MB")
            >>> print(f"Total: {usage.total_mb:.2f} MB")
        """
        if self._replan_failed_reason is not None:
            msg = (
                "Cannot get GPU memory usage: the inference loader was released for a compiled "
                f"strategy re-plan that then failed ({self._replan_failed_reason}). "
                "This manager is unusable; restart the process."
            )
            raise RuntimeError(msg)
        if self.tensor_layer_loader is None:
            msg = "Cannot get GPU memory usage before inference mode is initialized"
            raise RuntimeError(msg)

        blocks_bytes = self.tensor_layer_loader.get_gpu_memory_bytes()
        return GPUMemoryUsage(
            blocks_bytes=blocks_bytes,
            unmapped_tensors_bytes=self._unmapped_tensors_bytes,
            total_bytes=blocks_bytes + self._unmapped_tensors_bytes,
        )

    def collect_offload_timing(self) -> OffloadTimingReport | None:
        """Collect aggregate offload timing from the durable measure store.

        Flushes any pending **eager** pass into the durable store first
        (:meth:`~flextensor.offload_timing.OffloadTimingCollector.flush_pending_eager_pass`):
        :meth:`~flextensor.offload_timing.OffloadTimingCollector.on_pass_start`
        only publishes the previous pass, so a one-forward window would
        otherwise drain empty.

        Does **not** call
        :meth:`~flextensor.offload_timing.OffloadTimingCollector.finalize_replay_pass`:
        per-replay :meth:`OffloadManager.update_offload_timing` already
        publishes into this store, and a second finalize with the default
        ``replay_generation=-1`` would duplicate the last pass (dedup only
        applies for ``replay_generation >= 0``). Periodic log-window clears
        on the collector do not affect this readout. Retention is capped by
        :data:`~flextensor.offload_timing.OFFLOAD_TIMING_MEASURE_MAX_PASSES`
        (oldest passes drop when the ring is full).
        Prefer :meth:`OffloadManager.collect_offload_timing` at the public API.

        Returns:
            :class:`~flextensor.offload_timing.OffloadTimingReport`, or
            ``None`` when offload timing is disabled or the durable measure
            store is empty after flush.
        """
        if not self.enable_offload_timing:
            return None
        loader = self.tensor_layer_loader
        collector = getattr(loader, "offload_timing_collector", None) if loader is not None else None
        if (
            collector is not None
            and getattr(collector, "enabled", False)
            and hasattr(collector, "flush_pending_eager_pass")
        ):
            collector.flush_pending_eager_pass()
        return self._drain_offload_timing_measure()

    def is_traced_trace_tensor(self, tensor: Any) -> bool:
        return isinstance(tensor, TraceTensor)

    def is_traced(self, tensor: Any) -> bool:
        if not isinstance(tensor, torch.Tensor):
            return False
        tensor_id = id(tensor)
        return tensor_id in self.traced_tensors

    def is_traced_by_id(self, tensor_id: int) -> bool:
        return tensor_id in self.traced_tensors

    # Return type is `Any` instead of `Iterator[TensorBenchmarkMode]` or `Generator[...]` due to
    # beartype compatibility issues across Python versions. The `@contextmanager` decorator returns
    # a `_GeneratorContextManager` which beartype fails to validate against `Iterator`/`Generator`
    # on Python 3.10, while `AbstractContextManager` fails on Python 3.11+.
    @contextmanager
    def benchmark_context(self, iterations: int = 10) -> Any:
        """
        Create a benchmarking context that automatically integrates results into TensorManager.

        This method provides a context manager that creates a benchmark instance using the
        configured benchmark_cls, and automatically copies the benchmark results to the
        TensorManager's stats attributes upon context exit.

        Args:
            iterations: Number of benchmark iterations to perform

        Returns:
            Context manager that yields the benchmark instance (TensorBenchmarkMode).

        Examples:
            >>> with tensor_manager.benchmark_context() as benchmark:
            ...     model = {name: layer.to(torch.bfloat16) for name, layer in model.items()}
            >>> # Stats are automatically integrated into tensor_manager
        """
        benchmark_instance = self._benchmark_cls(
            device_gpu=self.device_gpu,
            pinned_memory=self.pinned_memory,
            iterations=iterations,
            host_pinner=self.host_pinner,
        )

        with benchmark_instance as benchmark:
            try:
                yield benchmark
            finally:
                results = benchmark.get_results()
                self.tensor_statistics_map = results["tensor_statistics_map"]
                self.tensors_map = results["tensors_map"]
                for tensor_id, _tensor in self.tensors_map.items():
                    self.traced_tensors.add(tensor_id)

    def _prepare_view_model_from_id_to_view_map(
        self,
        model: torch.nn.Module | dict[str, object] | ModelDict | None,
        tensor_id_to_view_map: dict[int, torch.Tensor],
    ) -> None:
        mapped_meta_tensor_ids = {
            tensor_id
            for tensor_id in tensor_id_to_view_map
            if (tensor := self.tensors_map.get(tensor_id)) is not None and tensor.is_meta
        }
        move_to_gpu_processor = MoveUnmappedTensorsToGPUProcessor(self.device_gpu, tensor_id_to_view_map)
        move_to_gpu_processor.apply(model)

        # Tensors outside any per-layer block (embeddings, lm_head, top-level
        # norms, etc.) are moved to GPU here (device copy). This is the documented
        # normal pattern, not a rescue: ``get_gpu_memory_usage()`` exposes the
        # footprint via ``unmapped_tensors_bytes``, and profile-coverage gaps
        # for *trapped* labels are surfaced upstream by
        # ``report_profiling_quality`` (fresh runs) and the strategy-loader
        # rescue warning (saved-state load).
        self._unmapped_tensors_bytes = move_to_gpu_processor.unmapped_gpu_bytes

        replace_tensor_processor = TensorReplacementProcessor(tensor_id_to_view_map)
        replace_tensor_processor.apply(model)

        if mapped_meta_tensor_ids:
            if isinstance(model, torch.nn.Module):
                live_tensors: dict[str, object] = dict(model.named_parameters())
            elif isinstance(model, dict):
                live_tensors = model
            else:
                live_tensors = {}

            refreshed_tensors_map = dict(self.tensors_map)
            for tensor_id in mapped_meta_tensor_ids:
                tensor_name = self.tensor_id_to_name_map.get(tensor_id)
                replacement = live_tensors.get(tensor_name) if tensor_name is not None else None
                if not isinstance(replacement, torch.Tensor) or replacement.is_meta:
                    raise RuntimeError(
                        "Mapped meta tensor was not materialized in the final model: "
                        f"tensor_id={tensor_id}, name={tensor_name!r}"
                    )
                # Controller/state mappings intentionally retain the original
                # profile id. Only refresh the value so teardown and any other
                # ownership-sensitive path operate on the live Parameter that
                # replaced the meta placeholder.
                refreshed_tensors_map[tensor_id] = replacement
            self.tensors_map = refreshed_tensors_map

    def _bind_deferred_view_model(self, model: Any, controller: AllocationBlockController) -> None:
        self._prepare_view_model_from_id_to_view_map(model, controller.get_tensor_id_to_view_mapping())

    def prepare_view_model(
        self, model: torch.nn.Module | dict[str, object] | ModelDict | None
    ) -> torch.nn.Module | dict[str, object] | ModelDict | None:
        new_model = model
        if self.loader_type in {"allocation_block_transfer", "raw_block_transfer"}:
            block_controller = self.tensor_layer_loader.allocation_controller
            if isinstance(block_controller, AllocationBlockController) and not block_controller.shared_ready:
                block_controller.defer_model_binding(
                    lambda: self._bind_deferred_view_model(new_model, block_controller)
                )
            else:
                tensor_id_to_view_map = block_controller.get_tensor_id_to_view_mapping()
                self._prepare_view_model_from_id_to_view_map(new_model, tensor_id_to_view_map)

        return new_model

    def prepare_final_model(self, model: Any, *, in_place: bool = False) -> Any:
        if self.loader_type in {"allocation_block_transfer", "raw_block_transfer"}:
            # Remove the profile getter descriptors before installing block views: block
            # loaders expose no ``get()``, so a surviving getter hard-fails on first read.
            restore_model(model)
            return self.prepare_view_model(model)
        if self.direct_enabled:
            return self.prepare_model(model, in_place=in_place)
        return model

    def prepare_model(self, model: Any, *, in_place: bool = False) -> Any:
        new_model = model
        if self.direct_enabled:
            if isinstance(model, dict):
                new_model = ModelDict(self, model)
            elif isinstance(model, torch.nn.Module):
                try:
                    new_model = prepare_model(model, self)
                finally:
                    # Track only our classes, including failed rollback remnants.
                    for module in model.modules():
                        extension = _extension_class(module)
                        if extension is not None and extension.__dict__["_flextensor_manager_ref"]() is self:
                            self._in_place_original_classes[module] = extension.__dict__["_flextensor_base_class"]
        return new_model
