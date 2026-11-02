# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ``TensorManager.replan_from_compiled_durations``.

The re-plan rewrites per-layer compute durations with compiled timings,
recomputes the strategy via the shared build helper, repoints the model, and
releases the previous (non-destructive) loader. These tests exercise that
orchestration without a GPU or a real model by stubbing the build/repoint steps.
"""

from unittest.mock import MagicMock, patch

import pytest
import torch

from flextensor.collectors import IterativeLayerStatisticsCollector, LayerStatistics
from flextensor.loaders import TransferStreamSynchronizationError
from flextensor.tensor_manager import TensorManager


def _make_manager(durations: dict[str, float]) -> tuple[TensorManager, MagicMock, MagicMock]:
    tm = TensorManager.__new__(TensorManager)
    tm.loader_type = "allocation_block_transfer"
    tm._replan_failed_reason = None
    tm._orphaned_loaders = []
    tm.stats = [LayerStatistics(label=label, tensors=[], duration=7.0) for label in durations]
    old_loader = MagicMock()
    tm.tensor_layer_loader = old_loader
    # A non-empty snapshot is required by the re-plan guard (it refuses to
    # rebuild without the pre-repoint originals). Empty tensors_map means the
    # restore loop is a no-op, which is fine for the orchestration-only tests.
    tm.tensors_map = {}
    tm._replan_source_data = {0: torch.empty(0)}
    # Stub the heavy build/repoint steps; the re-plan logic is what we test.
    build = MagicMock()

    def _fake_build(*, release_tensor_memory: bool = True) -> None:
        # Simulate a rebuilt (different) loader so the old one is released.
        tm.tensor_layer_loader = MagicMock(name="rebuilt_loader")
        build(release_tensor_memory=release_tensor_memory)

    tm._compute_strategy_and_build_loader = _fake_build  # type: ignore[method-assign]
    tm.prepare_final_model = MagicMock()  # type: ignore[method-assign]
    return tm, build, old_loader


def test_replan_rewrites_durations_and_rebuilds_destructively() -> None:
    tm, build, old_loader = _make_manager({"model.layers.0": 3.9, "model.layers.1": 4.0})
    model = object()

    assert tm.replan_from_compiled_durations({"model.layers.0": 3.9, "model.layers.1": 4.0}, model) is True

    durations = {stat.label: stat.duration for stat in tm.stats}
    assert durations == {"model.layers.0": 3.9, "model.layers.1": 4.0}
    build.assert_called_once_with(release_tensor_memory=True)
    tm.prepare_final_model.assert_called_once_with(model)
    old_loader.shutdown.assert_called_once()
    # Model reference is released again after the re-plan.
    assert tm.model is None


def test_replan_frees_old_loader_before_rebuild() -> None:
    """The previous loader's GPU+CPU blocks must be released *before* the rebuild.

    This is the peak-memory guard: freeing the old blocks first lets the caching
    allocator reuse the segments for the rebuilt loader, keeping peak GPU memory
    at ~1x. The test records call order and asserts the old loader's
    ``shutdown`` and ``release_gpu_blocks`` both run before the build.
    """
    tm, _build, old_loader = _make_manager({"model.layers.0": 3.9})
    events: list[str] = []
    old_loader.shutdown.side_effect = lambda: events.append("cpu_release")
    old_loader.allocation_controller.release_gpu_blocks.side_effect = lambda: events.append("gpu_release")

    def _tracking_build(*, release_tensor_memory: bool = True) -> None:
        events.append("build")
        tm.tensor_layer_loader = MagicMock(name="rebuilt_loader")

    tm._compute_strategy_and_build_loader = _tracking_build  # type: ignore[method-assign]

    assert tm.replan_from_compiled_durations({"model.layers.0": 3.9}, object()) is True

    assert events.index("cpu_release") < events.index("build")
    assert events.index("gpu_release") < events.index("build")
    old_loader.allocation_controller.release_gpu_blocks.assert_called_once()


def test_replan_preserves_unmatched_layer_durations() -> None:
    tm, _build, _old = _make_manager({"model.layers.0": 7.0, "model.layers.1": 7.0})

    # Only one label has a compiled timing; the other keeps its eager duration.
    assert tm.replan_from_compiled_durations({"model.layers.0": 3.5}, object()) is True

    durations = {stat.label: stat.duration for stat in tm.stats}
    assert durations == {"model.layers.0": 3.5, "model.layers.1": 7.0}


def test_replan_noops_without_durations() -> None:
    tm, build, _old = _make_manager({"model.layers.0": 7.0})

    assert tm.replan_from_compiled_durations({}, object()) is False
    build.assert_not_called()


def test_replan_noops_when_no_label_matches() -> None:
    tm, build, _old = _make_manager({"model.layers.0": 7.0})

    assert tm.replan_from_compiled_durations({"other.layer": 3.0}, object()) is False
    build.assert_not_called()


def test_replan_refuses_without_original_weight_snapshot() -> None:
    """No pre-repoint snapshot => rebuild would copy stale views => must refuse."""
    tm, build, _old = _make_manager({"model.layers.0": 7.0})
    tm._replan_source_data = {}  # arming was missed before the first build

    assert tm.replan_from_compiled_durations({"model.layers.0": 3.5}, object()) is False
    build.assert_not_called()


def test_replan_restores_original_weights_before_rebuild() -> None:
    """The rebuild must read the original CPU weights, not the stale GPU views.

    Reproduces the corruption fix: the first ``prepare_final_model`` repoints
    ``param.data`` onto loader-1's rolling views (here a ``stale`` tensor). The
    re-plan must restore ``param.data`` to the captured original *before* the
    destructive rebuild copies it, otherwise the rebuilt blocks get stale bytes.
    """
    tm = TensorManager.__new__(TensorManager)
    tm.loader_type = "allocation_block_transfer"
    tm._replan_failed_reason = None
    tm._orphaned_loaders = []
    tm.stats = [LayerStatistics(label="model.layers.0", tensors=[], duration=7.0)]
    tm.tensor_layer_loader = MagicMock()

    original = torch.full((4,), 3.0)
    stale = torch.full((4,), 99.0)  # stands in for loader-1's rolling GPU view
    param = torch.nn.Parameter(original.clone(), requires_grad=False)
    tid = id(param)
    tm.tensors_map = {tid: param}
    # Snapshot captured right after the non-destructive build, before repoint.
    tm._replan_source_data = {tid: param.data}
    # Simulate the first prepare_final_model repointing onto the stale view.
    param.data = stale

    seen_at_build: dict[int, torch.Tensor] = {}

    def _fake_build(*, release_tensor_memory: bool = True) -> None:
        # Capture what the rebuild would copy from for each managed param.
        for t, p in tm.tensors_map.items():
            seen_at_build[t] = p.data.clone()
        tm.tensor_layer_loader = MagicMock(name="rebuilt_loader")

    tm._compute_strategy_and_build_loader = _fake_build  # type: ignore[method-assign]
    tm.prepare_final_model = MagicMock()  # type: ignore[method-assign]

    assert tm.replan_from_compiled_durations({"model.layers.0": 3.9}, object()) is True

    # The rebuild saw the original weights, not the stale rolling view.
    assert torch.equal(seen_at_build[tid], original)
    assert not torch.equal(seen_at_build[tid], stale)
    # Snapshot is cleared afterwards so its host memory can be reclaimed.
    assert tm._replan_source_data == {}


def test_replan_raises_after_loader_release_when_build_fails() -> None:
    tm, _build, old_loader = _make_manager({"model.layers.0": 3.9})
    snapshot = dict(tm._replan_source_data)
    original_stats = list(tm.stats)

    def _failing_build(*, release_tensor_memory: bool = True) -> None:
        raise RuntimeError("OOM during rebuild")

    tm._compute_strategy_and_build_loader = _failing_build  # type: ignore[method-assign]

    with pytest.raises(RuntimeError, match="Inference is unsafe"):
        tm.replan_from_compiled_durations({"model.layers.0": 3.9}, object())

    old_loader.shutdown.assert_called_once()
    # stats and snapshot preserved so original weights are still reachable.
    assert tm._replan_source_data == snapshot
    assert [stat.duration for stat in tm.stats] == [stat.duration for stat in original_stats]
    # model reference must be cleared by the finally block even after failure.
    assert tm.model is None


def test_replan_proceeds_when_loader_shutdown_raises(caplog: pytest.LogCaptureFixture) -> None:
    """CPU block release failure must not abort the re-plan."""
    tm, build, old_loader = _make_manager({"model.layers.0": 3.9})
    old_loader.shutdown.side_effect = RuntimeError("driver gone")

    with caplog.at_level("WARNING", logger="flextensor.tensor_manager"):
        assert tm.replan_from_compiled_durations({"model.layers.0": 3.9}, object()) is True
    # Rebuild still ran despite shutdown failure.
    build.assert_called_once_with(release_tensor_memory=True)
    # GPU block release still attempted after CPU failure.
    old_loader.allocation_controller.release_gpu_blocks.assert_called_once()
    # Partial-release warning names the CPU side so operators know which pool leaked.
    warning = next((r.getMessage() for r in caplog.records if r.levelname == "WARNING"), "")
    assert "pinned CPU blocks may be retained" in warning
    assert "GPU blocks" not in warning
    # The loader stays referenced so shutdown() can retry, instead of leaking with no handle.
    # The original GPU-block expectation rides along so the retry can't report the leak as fixed.
    assert tm._orphaned_loaders == [(old_loader, True)]


def test_replan_proceeds_when_gpu_release_raises(caplog: pytest.LogCaptureFixture) -> None:
    """GPU block release failure must not abort the re-plan."""
    tm, build, old_loader = _make_manager({"model.layers.0": 3.9})
    old_loader.allocation_controller.release_gpu_blocks.side_effect = RuntimeError("CUDA error")

    with caplog.at_level("WARNING", logger="flextensor.tensor_manager"):
        assert tm.replan_from_compiled_durations({"model.layers.0": 3.9}, object()) is True
    build.assert_called_once_with(release_tensor_memory=True)
    warning = next((r.getMessage() for r in caplog.records if r.levelname == "WARNING"), "")
    assert "GPU blocks may be retained" in warning
    assert "pinned CPU blocks" not in warning
    assert tm._orphaned_loaders == [(old_loader, True)]


def test_replan_nulls_loader_ref_before_old_shutdown() -> None:
    """``tensor_layer_loader`` must be nulled before the old loader's shutdown runs.

    Guards against a regression where teardown code inspecting ``tensor_layer_loader``
    during shutdown would touch an already-dying object.
    """
    tm, _build, old_loader = _make_manager({"model.layers.0": 3.9})
    observed: list[object] = []
    old_loader.shutdown.side_effect = lambda: observed.append(tm.tensor_layer_loader)

    assert tm.replan_from_compiled_durations({"model.layers.0": 3.9}, object()) is True
    assert observed == [None]


def test_shared_replan_rejected_before_weights_or_loader_change() -> None:
    from flextensor.shared_gpu_blocks import SharedGpuBlocks

    tm, build, old_loader = _make_manager({"layer": 1.0})
    tm.gpu_blocks = SharedGpuBlocks(device="cpu")
    original = torch.ones(4)
    param = torch.nn.Parameter(torch.zeros(4))
    tm.tensors_map = {id(param): param}
    tm._replan_source_data = {id(param): original}
    with pytest.raises(RuntimeError, match="not supported with shared GPU blocks"):
        tm.replan_from_compiled_durations({"layer": 0.5}, object())
    assert torch.equal(param, torch.zeros(4))
    old_loader.shutdown.assert_not_called()
    build.assert_not_called()


def _make_load_mode_manager(*, armed: bool) -> tuple[TensorManager, MagicMock]:
    """Minimal TM for ``prepare_infer_load_mode`` release/snapshot contracts."""
    tm = TensorManager.__new__(TensorManager)
    tm.enable_diagnostics = False
    tm._first_loader_non_destructive = armed
    tm._replan_source_data = {}
    weight = torch.nn.Parameter(torch.full((2,), 1.5), requires_grad=False)
    tm.tensors_map = {id(weight): weight}
    state = MagicMock()
    state.load_strategy = object()
    state.stats = []
    state.to_loader_input_data.return_value = object()
    tm.tensor_manager_state = state
    create = MagicMock()
    tm._create_loader = create  # type: ignore[method-assign]
    return tm, create


def test_prepare_infer_load_mode_preserves_sources_when_replan_armed() -> None:
    """Saved-profile / SHM restore must snapshot weights when replan is armed."""
    tm, create = _make_load_mode_manager(armed=True)
    weight = next(iter(tm.tensors_map.values()))

    tm.prepare_infer_load_mode()

    create.assert_called_once_with(
        tm.tensor_manager_state.to_loader_input_data.return_value,
        prepare_state=False,
        release_tensor_memory=False,
    )
    assert set(tm._replan_source_data) == {id(weight)}
    assert torch.equal(tm._replan_source_data[id(weight)], weight.data)
    # Arming is one-shot after the first inference loader build.
    assert tm._first_loader_non_destructive is False


def test_prepare_infer_load_mode_releases_sources_when_replan_not_armed() -> None:
    tm, create = _make_load_mode_manager(armed=False)

    tm.prepare_infer_load_mode()

    create.assert_called_once_with(
        tm.tensor_manager_state.to_loader_input_data.return_value,
        prepare_state=False,
        release_tensor_memory=True,
    )
    assert tm._replan_source_data == {}


def test_clear_replan_state_drops_arm_and_snapshot() -> None:
    tm = TensorManager.__new__(TensorManager)
    tm._first_loader_non_destructive = True
    tm._replan_source_data = {0: torch.empty(0)}

    tm.clear_replan_state()

    assert tm._first_loader_non_destructive is False
    assert tm._replan_source_data == {}


# ---------------------------------------------------------------------------
# Failed-build arms: the one-shot flag must be consumed on failure too.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fresh", [False, True])
def test_failed_loader_build_consumes_arm_and_drops_stale_snapshot(
    caplog: pytest.LogCaptureFixture, fresh: bool
) -> None:
    """A raising build must not leave the non-destructive arm set for a retry.

    A stale arm would build a second non-destructive loader with no matching
    snapshot; a stale snapshot would let a later re-plan rebuild from weights that
    no longer match the model. Both are dropped, and the failure propagates.
    """
    tm, create = _make_load_mode_manager(armed=True)
    prepare = tm.prepare_infer_load_mode
    if fresh:
        tm.model = torch.nn.Linear(2, 2)
        tm.observed_cross_refs = set()
        tm.tensor_layer_loader = None
        tm._profile_block_controller = None
        tm.layer_statistics_collector = IterativeLayerStatisticsCollector()
        tm._compute_strategy_and_build_loader = create
        prepare = tm.prepare_infer_mode
    tm._replan_source_data = {0: torch.empty(0)}  # left over from an earlier cycle
    create.side_effect = RuntimeError("allocation failed")

    with (
        patch.object(tm, "_benchmark_tensor_statistics", return_value={}),
        patch.object(tm, "_get_memory_transfer_stats", return_value={}),
        caplog.at_level("WARNING", logger="flextensor.tensor_manager"),
        pytest.raises(RuntimeError, match="allocation failed"),
    ):
        prepare()

    assert tm._first_loader_non_destructive is False
    assert tm._replan_source_data == {}
    warning = next((r.getMessage() for r in caplog.records if r.levelname == "WARNING"), "")
    assert "consumed by a failed loader build" in warning
    assert "decline to rebuild" in warning


def test_failed_loader_build_stays_quiet_when_arm_was_never_set() -> None:
    """The unarmed path is the common case; it must not emit the replan warning."""
    tm, create = _make_load_mode_manager(armed=False)
    create.side_effect = RuntimeError("allocation failed")

    with pytest.raises(RuntimeError, match="allocation failed"):
        tm.prepare_infer_load_mode()

    assert tm._first_loader_non_destructive is False
    assert tm._replan_source_data == {}


# ---------------------------------------------------------------------------
# Loader release accounting
# ---------------------------------------------------------------------------


def test_release_loader_blocks_reports_absent_hooks_as_not_released() -> None:
    """A loader with no release hooks leaks exactly like one whose hooks raise.

    Tracking only exceptions would report full success for a loader that was
    never given the chance to free anything.
    """
    tm = TensorManager.__new__(TensorManager)

    class _NoHooks:
        allocation_controller = None

    problems = tm._release_loader_blocks(_NoHooks(), expect_gpu_blocks=True)

    assert any("no shutdown()" in p for p in problems)
    assert any("no allocation_controller.release_gpu_blocks()" in p for p in problems)
    # A loader type that owns no GPU blocks must not be reported for the GPU side.
    assert not any("release_gpu_blocks" in p for p in tm._release_loader_blocks(_NoHooks(), expect_gpu_blocks=False))


def test_release_loader_blocks_reports_none_loader_as_fully_released() -> None:
    tm = TensorManager.__new__(TensorManager)

    assert tm._release_loader_blocks(None, expect_gpu_blocks=True) == []


def test_shutdown_retries_loaders_that_only_partially_released(caplog: pytest.LogCaptureFixture) -> None:
    """Re-plan hands failed loaders to shutdown() instead of dropping the last handle.

    Without the retained reference the only handle to a partially-released loader
    dies with the re-plan stack frame, and its pinned host blocks leak for the
    process lifetime with nothing left to free them.
    """
    tm = TensorManager.__new__(TensorManager)
    tm._in_place_original_classes = {}
    tm.tensor_layer_loader = None
    tm.host_pinner = MagicMock()
    tm._teardown_profile_block_controller = MagicMock()  # type: ignore[method-assign]
    recovers = MagicMock()
    still_broken = MagicMock()
    still_broken.shutdown.side_effect = RuntimeError("still busy")
    tm._orphaned_loaders = [(recovers, False), (still_broken, False)]

    with caplog.at_level("WARNING", logger="flextensor.tensor_manager"):
        tm.shutdown()

    recovers.shutdown.assert_called_once()
    still_broken.shutdown.assert_called_once()
    # shutdown() is the last chance, so a second failure is reported and dropped
    # rather than retried forever.
    assert tm._orphaned_loaders == []
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert any("leak until process exit" in w for w in warnings)
    assert len(warnings) == 1, "the loader that recovered must not be reported"


def test_gpu_memory_usage_reports_failed_replan_as_the_cause() -> None:
    """After a failed re-plan the error must say why.

    Otherwise operators get "before inference mode is initialized", which is
    actively misleading — inference *was* initialized, then torn down.
    """
    tm = TensorManager.__new__(TensorManager)
    # Loader construction can fail after assigning a partially initialized loader.
    tm.tensor_layer_loader = MagicMock()
    tm._replan_failed_reason = "OutOfMemoryError: CUDA out of memory"

    with pytest.raises(RuntimeError, match=r"re-plan that then failed.*CUDA out of memory"):
        tm.get_gpu_memory_usage()


def test_shutdown_releases_every_pool_even_if_profile_teardown_raises(caplog: pytest.LogCaptureFixture) -> None:
    """One failing teardown step must not skip the others.

    ``_teardown_profile_block_controller`` is known to raise (see
    ``test_teardown_profile_block_controller_propagates``). Sharing a single ``try`` with
    the loader shutdown and the orphan retry meant that one exception silently leaked the
    live loader's pinned blocks *and* every retained orphan.
    """
    tm = TensorManager.__new__(TensorManager)
    tm._in_place_original_classes = {}
    live_loader = MagicMock()
    tm.tensor_layer_loader = live_loader
    tm.host_pinner = MagicMock()
    orphan = MagicMock()
    tm._orphaned_loaders = [(orphan, False)]
    tm._teardown_profile_block_controller = MagicMock(  # type: ignore[method-assign]
        side_effect=RuntimeError("teardown failed")
    )

    with (
        caplog.at_level("WARNING", logger="flextensor.tensor_manager"),
        pytest.raises(RuntimeError, match="teardown failed"),
    ):
        tm.shutdown()

    live_loader.shutdown.assert_called_once()
    orphan.shutdown.assert_called_once()
    tm.host_pinner.release_all.assert_called_once()
    assert tm._orphaned_loaders == []


@pytest.mark.parametrize("failure_stage", ["profile", "loader", "orphan"])
def test_shutdown_sync_failure_preserves_pins_and_pending_loaders(failure_stage: str) -> None:
    tm = TensorManager.__new__(TensorManager)
    tm._in_place_original_classes = {}
    tm.tensor_layer_loader = MagicMock()
    tm.host_pinner = MagicMock()
    tm._teardown_profile_block_controller = MagicMock()
    orphan = MagicMock()
    tm._orphaned_loaders = [(orphan, True)]
    failing_step = {
        "profile": tm._teardown_profile_block_controller,
        "loader": tm.tensor_layer_loader.shutdown,
        "orphan": orphan.shutdown,
    }[failure_stage]
    failing_step.side_effect = TransferStreamSynchronizationError("transfer still running")

    with pytest.raises(TransferStreamSynchronizationError, match="transfer still running"):
        tm.shutdown()

    tm.host_pinner.release_all.assert_not_called()
    orphan.allocation_controller.release_gpu_blocks.assert_not_called()
    assert tm._orphaned_loaders == [(orphan, True)]
    if failure_stage == "profile":
        tm.tensor_layer_loader.shutdown.assert_not_called()

    failing_step.side_effect = None
    tm.shutdown()
    tm.host_pinner.release_all.assert_called_once()
    assert tm._orphaned_loaders == []


def test_replan_sync_failure_retains_loader_and_prevents_rebuild() -> None:
    tm, build, old_loader = _make_manager({"layer": 1.0})
    old_loader.shutdown.side_effect = TransferStreamSynchronizationError("transfer still running")

    with pytest.raises(TransferStreamSynchronizationError, match="transfer still running"):
        tm.replan_from_compiled_durations({"layer": 2.0}, model=object())

    assert tm._orphaned_loaders == [(old_loader, True)]
    assert "transfer still running" in tm.replan_failure_reason
    old_loader.allocation_controller.release_gpu_blocks.assert_not_called()
    build.assert_not_called()


def test_clear_replan_state_also_clears_the_failure_sentinel() -> None:
    """A new activation must not stay poisoned by the previous one's re-plan failure."""
    tm = TensorManager.__new__(TensorManager)
    tm._first_loader_non_destructive = True
    tm._replan_source_data = {0: torch.empty(0)}
    tm._replan_failed_reason = "OutOfMemoryError: boom"

    tm.clear_replan_state()

    assert tm.replan_failure_reason is None
