# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import errno
import importlib.util
import os
import stat
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import pytest

from flextensor.collectors import LayerStatistics, TensorStatistics
from flextensor.config import OffloadConfig
from flextensor.contrib.vllm.v2.profile_identity import resolve_profile_identity
from flextensor.offload_timing import (
    OFFLOAD_TIMING_MEASURE_MAX_PASSES,
    OffloadTimingReport,
    OffloadTimingSnapshot,
    TrapTimingStats,
)
from flextensor.state_handler import TensorManagerState, TensorManagerStateHandler

from ._v2_worker_test_utils import _install_bootstrap_fakes, _worker
from .test_v2_profile_identity import _identity


@pytest.fixture
def profile_module(worker_module):
    return worker_module.inference_profile


def _single_identity():
    return resolve_profile_identity(SimpleNamespace(parallel_config=SimpleNamespace(), model_config=SimpleNamespace()))


def _scheduled(*, context: tuple[int, ...] = (), generation: tuple[int, ...] = (), replay: bool = True):
    context_ids = tuple(f"context-{index}" for index in range(len(context)))
    generation_ids = tuple(f"generation-{index}" for index in range(len(generation)))
    return SimpleNamespace(
        num_scheduled_tokens=dict(zip((*context_ids, *generation_ids), (*context, *generation), strict=True)),
        scheduled_new_reqs=[SimpleNamespace(req_id=request_id) for request_id in context_ids],
        scheduled_cached_reqs=SimpleNamespace(is_context_phase=lambda _request_id: False),
        replay=replay,
        result=object(),
    )


def _runtime_worker(worker_module):
    worker = _worker(worker_module, [])
    worker.model_runner.uniform_decode_query_len = 1
    worker._flextensor_profile_refresh_enabled = True
    worker._flextensor_timing_batch = "decode"
    worker._flextensor_profile_sample_count = 0
    worker._flextensor_profile_sample_target = 2
    worker._flextensor_replay_patch = ()
    worker._flextensor_profile_identity = _single_identity()
    return worker


def _install_fake_cudagraph(profile_module, monkeypatch):
    class FakeCUDAGraph:
        def __init__(self) -> None:
            self.failure = None

        def replay(self):
            if self.failure is not None:
                raise self.failure
            return "replayed"

    monkeypatch.setattr(profile_module.torch.cuda, "CUDAGraph", FakeCUDAGraph)
    return FakeCUDAGraph()


def _fresh_profile_module(profile_module):
    spec = importlib.util.spec_from_file_location("_fresh_v2_inference_profile", profile_module.__file__)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)
    return module


@pytest.mark.parametrize(
    ("scheduler_output", "expected"),
    [
        (_scheduled(context=(1,)), "prefill"),
        (_scheduled(context=(128,) * 8), "prefill"),
        (_scheduled(generation=(1,)), "decode"),
        (_scheduled(generation=(4,) * 16), "decode"),
        (_scheduled(context=(16,), generation=(1,)), None),
        (_scheduled(), None),
    ],
)
def test_classify_timing_batch(profile_module, scheduler_output, expected) -> None:
    assert profile_module.classify_timing_batch(scheduler_output) == expected


def test_replay_counter_advances_only_after_success(profile_module, monkeypatch) -> None:
    graph = _install_fake_cudagraph(profile_module, monkeypatch)
    patches = profile_module.patch_cudagraph_replay_counter()

    graph.failure = RuntimeError("replay failed")
    with pytest.raises(RuntimeError, match="replay failed"):
        graph.replay()
    assert profile_module.current_cudagraph_replay_generation(patches) == 0

    graph.failure = None
    assert graph.replay() == "replayed"
    assert profile_module.current_cudagraph_replay_generation(patches) == 1


def test_breakable_replay_counts_prebound_segments_as_one_pass(profile_module, monkeypatch) -> None:
    graph = _install_fake_cudagraph(profile_module, monkeypatch)

    class BreakableCapture:
        segments = (graph.replay, graph.replay)

        def replay(self) -> None:
            for segment in self.segments:
                segment()

    monkeypatch.setitem(
        sys.modules, "vllm.compilation.breakable_cudagraph", SimpleNamespace(BreakableCUDAGraphCapture=BreakableCapture)
    )
    capture = BreakableCapture()
    original = BreakableCapture.replay
    for _ in range(2):
        patches = profile_module.patch_cudagraph_replay_counter()
        graph.failure = RuntimeError("segment failed")
        with pytest.raises(RuntimeError, match="segment failed"):
            capture.replay()
        assert profile_module.current_cudagraph_replay_generation(patches) == 0
        graph.failure = None
        capture.replay()
        assert profile_module.current_cudagraph_replay_generation(patches) == 1
        profile_module.restore_cudagraph_replay(patches)
        assert BreakableCapture.replay is original


def test_replay_counter_reuses_installed_wrapper_owned_generation(profile_module, monkeypatch) -> None:
    graph = _install_fake_cudagraph(profile_module, monkeypatch)
    patches = profile_module.patch_cudagraph_replay_counter()
    assert not hasattr(profile_module.torch.cuda.CUDAGraph.replay, "_ft_vllm_timing_wrapped")
    graph.replay()

    fresh_profile_module = _fresh_profile_module(profile_module)
    fresh_patches = fresh_profile_module.patch_cudagraph_replay_counter()
    graph.replay()

    assert profile_module.current_cudagraph_replay_generation(patches) == 2
    assert fresh_profile_module.current_cudagraph_replay_generation(fresh_patches) == 2


def test_restore_replay_patch_does_not_overwrite_later_replacement(profile_module, monkeypatch) -> None:
    _install_fake_cudagraph(profile_module, monkeypatch)
    original = profile_module.torch.cuda.CUDAGraph.replay
    patch = profile_module.patch_cudagraph_replay_counter()
    assert patch
    assert profile_module.torch.cuda.CUDAGraph.replay is not original

    profile_module.restore_cudagraph_replay(patch)
    assert profile_module.torch.cuda.CUDAGraph.replay is original

    second_patch = profile_module.patch_cudagraph_replay_counter()
    assert second_patch
    assert profile_module.torch.cuda.CUDAGraph.replay is not original

    def replacement(_graph):
        return None

    profile_module.torch.cuda.CUDAGraph.replay = replacement
    profile_module.restore_cudagraph_replay(second_patch)
    assert profile_module.torch.cuda.CUDAGraph.replay is replacement


def test_execute_model_keeps_only_matching_real_graph_batches(worker_module, profile_module, monkeypatch) -> None:
    worker = _runtime_worker(worker_module)
    timing_calls = []
    worker._flextensor_bootstrap_offloader = SimpleNamespace(
        begin_offload_timing_sample=lambda: timing_calls.append("begin"),
        finish_offload_timing_sample=lambda replay_generation: timing_calls.append(replay_generation) or True,
    )
    base_worker = worker_module.FlexTensorOffloadWorker.__mro__[1]
    graph = _install_fake_cudagraph(profile_module, monkeypatch)
    worker._flextensor_replay_patch = profile_module.patch_cudagraph_replay_counter()

    def execute(_worker, scheduler_output):
        if scheduler_output.replay:
            graph.replay()
        return scheduler_output.result

    monkeypatch.setattr(base_worker, "execute_model", execute)
    saves = []
    monkeypatch.setattr(worker, "_save_refreshed_profile", lambda: saves.append("save"))

    prefill = _scheduled(context=(4, 1))
    first_decode = _scheduled(generation=(1, 1), replay=False)
    second_decode = _scheduled(generation=(1,))
    worker.execute_model(prefill)
    worker.execute_model(first_decode)
    worker.execute_model(second_decode)

    assert timing_calls == ["begin", None, "begin", 2]
    assert worker._flextensor_profile_sample_count == 2
    assert saves == ["save"]


def test_execute_model_skips_replayed_empty_batch_without_disabling_refresh(
    worker_module, profile_module, monkeypatch
) -> None:
    worker = _runtime_worker(worker_module)
    base_worker = worker_module.FlexTensorOffloadWorker.__mro__[1]
    graph = _install_fake_cudagraph(profile_module, monkeypatch)
    worker._flextensor_replay_patch = profile_module.patch_cudagraph_replay_counter()

    def execute(_worker, scheduler_output):
        graph.replay()
        return scheduler_output.result

    monkeypatch.setattr(base_worker, "execute_model", execute)
    updates = []

    empty = _scheduled()
    assert worker.execute_model(empty) is empty.result
    assert worker._flextensor_profile_refresh_enabled

    worker._flextensor_bootstrap_offloader = SimpleNamespace(
        begin_offload_timing_sample=lambda: None,
        finish_offload_timing_sample=lambda replay_generation: updates.append(replay_generation) or True,
    )
    worker.execute_model(_scheduled(generation=(1,)))

    assert len(updates) == 1
    assert worker._flextensor_profile_sample_count == 1
    assert worker._flextensor_profile_refresh_enabled


def test_compile_starts_fresh_production_sampling_after_vllm_capture(
    worker_module, profile_module, monkeypatch
) -> None:
    worker = _runtime_worker(worker_module)
    worker._flextensor_profile_sample_count = 1
    events = worker._events
    worker._flextensor_bootstrap_offloader = SimpleNamespace(
        reset_offload_timing_sampling=lambda: events.append("reset-offload-timing"),
    )
    graph = _install_fake_cudagraph(profile_module, monkeypatch)

    result = worker.compile_or_warm_up_model()

    assert result == "compilation-times"
    assert events == ["vllm-compile-or-warm-up", "reset-offload-timing"]
    graph.replay()
    assert profile_module.current_cudagraph_replay_generation(worker._flextensor_replay_patch) == 1
    assert worker._flextensor_profile_sample_count == 0


def test_compile_excludes_warmup_execute_from_production_sampling(worker_module, profile_module, monkeypatch) -> None:
    worker = _runtime_worker(worker_module)
    worker._flextensor_profile_sample_target = 1
    worker._offload_config = OffloadConfig(pinned_memory=False)
    worker._flextensor_bootstrap_offloader = SimpleNamespace(
        begin_offload_timing_sample=lambda: None,
        finish_offload_timing_sample=lambda replay_generation: True,
        cancel_offload_timing_sample=lambda: None,
        reset_offload_timing_sampling=lambda: None,
        runtime_state=object(),
    )
    base_worker = worker_module.FlexTensorOffloadWorker.__mro__[1]
    warmup = _scheduled(generation=(1,), replay=False)

    def compile_or_warm_up_model(_worker):
        worker.execute_model(warmup)
        return "compilation-times"

    monkeypatch.setattr(base_worker, "compile_or_warm_up_model", compile_or_warm_up_model)
    monkeypatch.setattr(base_worker, "execute_model", lambda _worker, scheduler_output: scheduler_output.result)
    monkeypatch.setattr(profile_module, "patch_cudagraph_replay_counter", lambda: ())
    monkeypatch.setattr(profile_module, "save_refreshed_profile", lambda **_kwargs: None)

    assert worker.compile_or_warm_up_model() == "compilation-times"

    assert worker._flextensor_profile_refresh_enabled
    assert worker._flextensor_profile_sample_count == 0


def test_first_timing_failure_disables_refresh(worker_module, profile_module, monkeypatch) -> None:
    worker = _runtime_worker(worker_module)
    restores = []
    base_worker = worker_module.FlexTensorOffloadWorker.__mro__[1]
    graph = _install_fake_cudagraph(profile_module, monkeypatch)
    worker._flextensor_replay_patch = profile_module.patch_cudagraph_replay_counter()

    def execute(_worker, scheduler_output):
        graph.replay()
        return scheduler_output.result

    monkeypatch.setattr(base_worker, "execute_model", execute)
    updates = []
    worker._flextensor_bootstrap_offloader = SimpleNamespace(
        begin_offload_timing_sample=lambda: None,
        finish_offload_timing_sample=lambda replay_generation: updates.append(replay_generation) or False,
    )
    monkeypatch.setattr(
        worker_module.inference_profile,
        "restore_cudagraph_replay",
        lambda patch: restores.append(patch),
    )

    worker.execute_model(_scheduled(generation=(1,)))
    worker.execute_model(_scheduled(generation=(1,)))

    assert len(updates) == 1
    assert worker._flextensor_profile_sample_count == 0
    assert not worker._flextensor_profile_refresh_enabled
    assert restores


def test_multiple_graph_replays_in_one_selected_call_publish_once(worker_module, profile_module, monkeypatch) -> None:
    worker = _runtime_worker(worker_module)
    graph = _install_fake_cudagraph(profile_module, monkeypatch)
    worker._flextensor_replay_patch = profile_module.patch_cudagraph_replay_counter()
    base_worker = worker_module.FlexTensorOffloadWorker.__mro__[1]
    monkeypatch.setattr(
        base_worker,
        "execute_model",
        lambda _worker, scheduler_output: (graph.replay(), graph.replay(), scheduler_output.result)[-1],
    )
    finishes = []
    worker._flextensor_bootstrap_offloader = SimpleNamespace(
        begin_offload_timing_sample=lambda: None,
        finish_offload_timing_sample=lambda replay_generation: finishes.append(replay_generation) or True,
    )

    worker.execute_model(_scheduled(generation=(1,)))

    assert finishes == [2]
    assert worker._flextensor_profile_sample_count == 1


def test_mixed_batch_serves_without_consuming_sample(worker_module, monkeypatch) -> None:
    worker = _runtime_worker(worker_module)
    timing_calls = []
    worker._flextensor_bootstrap_offloader = SimpleNamespace(
        begin_offload_timing_sample=lambda: timing_calls.append("begin"),
        finish_offload_timing_sample=lambda replay_generation: timing_calls.append(replay_generation) or True,
    )

    result = worker.execute_model(_scheduled(context=(8,), generation=(1,)))

    assert result is not None
    assert timing_calls == []
    assert worker._flextensor_profile_refresh_enabled


def test_shutdown_restores_replay_patch(worker_module, profile_module, monkeypatch) -> None:
    worker = _runtime_worker(worker_module)
    _install_fake_cudagraph(profile_module, monkeypatch)
    original = profile_module.torch.cuda.CUDAGraph.replay
    worker._flextensor_replay_patch = profile_module.patch_cudagraph_replay_counter()
    assert profile_module.torch.cuda.CUDAGraph.replay is not original

    worker.shutdown()

    assert profile_module.torch.cuda.CUDAGraph.replay is original
    assert worker._flextensor_replay_patch == ()


def test_load_model_rejects_refresh_target_above_retention(worker_module, monkeypatch) -> None:
    events: list[str] = []
    worker = _worker(worker_module, events)
    _install_bootstrap_fakes(worker_module, monkeypatch, events)
    config = OffloadConfig(
        profile_storage_dir="/profiles",
        offload_timing="cuda_graph",
        profiling_iters=OFFLOAD_TIMING_MEASURE_MAX_PASSES + 1,
        pinned_memory=False,
    )
    monkeypatch.setattr(worker_module, "load_config", lambda **_kwargs: config)
    monkeypatch.setattr(worker_module, "_vllm_version", lambda: "0.23.0")
    monkeypatch.setenv("FT_VLLM_TIMING_BATCH", "decode")
    monkeypatch.setattr(worker_module, "atexit", SimpleNamespace(register=lambda _callback: None))

    with pytest.raises(
        RuntimeError,
        match=rf"profiling_iters.*{OFFLOAD_TIMING_MEASURE_MAX_PASSES}",
    ):
        worker.load_model()

    assert events == []


def _runtime_state(duration: float = 1.0) -> TensorManagerState:
    tensor = TensorStatistics(
        tensor_id=7,
        name="layer.weight",
        size_bytes=16,
        load_time_ms=0.75,
    )

    return TensorManagerState(
        loader_type="strategy",
        tensor_id_to_name_map={7: "layer.weight"},
        allocation_ordered={},
        label_to_size_map={},
        block_sizes={},
        load_strategy={"layer": [tensor]},
        release_strategy={"layer": [tensor]},
        label_to_block_id={},
        stats=[LayerStatistics(label="layer", tensors=[tensor], duration=duration)],
        transfer_to_compute_map={},
        view_tensors_ids=[],
        view_tensors_names=[],
        gpu_tensors_names=[],
        shm_block_name_map=None,
    )


def test_parallel_profile_refresh_round_trip_preserves_every_worker(profile_module, monkeypatch, tmp_path):
    config = OffloadConfig(profile_storage_dir=str(tmp_path), pinned_memory=False)
    report = OffloadTimingReport(per_trap=(TrapTimingStats(label="captured", compute_min=2.5),))
    monkeypatch.setattr(profile_module.flextensor, "collect_offload_timing", lambda: report)
    identities = [
        _identity(monkeypatch, tensor_parallel_size=2, pipeline_parallel_size=2, ranks={"tp": tp, "pp": pp})
        for tp in range(2)
        for pp in range(2)
    ]
    state = _runtime_state()
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(
            pool.map(
                lambda identity: profile_module.save_refreshed_profile(config=config, state=state, identity=identity),
                identities,
            )
        )
    assert len(list(tmp_path.rglob("profile.json"))) == 4
    for identity in identities:
        loaded = profile_module.load_saved_profile(config, identity)
        assert loaded.profile_metadata["vllm_parallel"] == identity.metadata()
        assert loaded.stats[0].duration == pytest.approx(2.5)
    assert state.profile_metadata == {}


def test_dp_nonwriter_does_not_collect_or_overwrite(profile_module, monkeypatch, tmp_path):
    identity = _identity(monkeypatch, data_parallel_size=2, data_parallel_rank=1)
    monkeypatch.setattr(
        profile_module.flextensor, "collect_offload_timing", lambda: pytest.fail("nonwriter must not collect")
    )
    profile_module.save_refreshed_profile(
        config=OffloadConfig(profile_storage_dir=str(tmp_path), pinned_memory=False),
        state=_runtime_state(),
        identity=identity,
    )
    assert not list(tmp_path.rglob("profile.json"))


def test_dense_replica_accepts_writer_profile_after_vllm_dp_reset(profile_module, monkeypatch, tmp_path):
    writer = _identity(monkeypatch, is_moe=False, data_parallel_index=0)
    replica = _identity(monkeypatch, is_moe=False, data_parallel_index=1)
    state = replace(_runtime_state(), profile_metadata={"vllm_parallel": writer.metadata()})
    TensorManagerStateHandler.save_to_file(writer.directory(tmp_path) / "profile.json", state)
    config = OffloadConfig(profile_storage_dir=str(tmp_path), profile_read_only=True, pinned_memory=False)

    loaded = profile_module.load_saved_profile(config, replica)

    assert loaded is not None
    assert loaded.profile_metadata["vllm_parallel"]["ranks"]["dp_rank"] == 0
    assert replica.metadata()["ranks"]["dp_rank"] == 1


@pytest.mark.parametrize("read_only", [False, True])
@pytest.mark.parametrize("tp_size", [1, 2])
def test_legacy_root_profile_is_rejected_and_only_single_gpu_writable_start_replaces_it(
    profile_module, monkeypatch, tmp_path, read_only, tp_size
):
    identity = _identity(monkeypatch, tensor_parallel_size=tp_size)
    state = _runtime_state()
    TensorManagerStateHandler.save_to_file(tmp_path / "profile.json", state)
    original = (tmp_path / "profile.json").read_bytes()
    config = OffloadConfig(profile_storage_dir=str(tmp_path), profile_read_only=read_only, pinned_memory=False)
    assert profile_module.load_saved_profile(config, identity) is None
    report = OffloadTimingReport(per_trap=(TrapTimingStats(label="captured", compute_min=2.5),))
    monkeypatch.setattr(profile_module.flextensor, "collect_offload_timing", lambda: report)
    profile_module.save_refreshed_profile(config=config, state=state, identity=identity)
    if read_only:
        assert (tmp_path / "profile.json").read_bytes() == original
        assert profile_module.load_saved_profile(config, identity) is None
    else:
        loaded = profile_module.load_saved_profile(config, identity)
        assert loaded is not None
        assert loaded.profile_metadata["vllm_parallel"] == identity.metadata()
        assert loaded.stats[0].duration == pytest.approx(2.5)
        assert ((tmp_path / "profile.json").read_bytes() != original) is (tp_size == 1)


def test_profile_identity_metadata_mismatch_uses_fallback(profile_module, monkeypatch, tmp_path):
    identity = _identity(monkeypatch)
    foreign = _identity(monkeypatch, data_parallel_size=2)
    state = replace(_runtime_state(), profile_metadata={"vllm_parallel": foreign.metadata()})
    TensorManagerStateHandler.save_to_file(identity.directory(tmp_path) / "profile.json", state)
    config = OffloadConfig(profile_storage_dir=str(tmp_path), pinned_memory=False)
    assert profile_module.load_saved_profile(config, identity) is None


def test_speculative_profile_round_trip_never_serves_plain_decoding(profile_module, monkeypatch, tmp_path):
    plain = _identity(monkeypatch)
    mtp = _identity(monkeypatch, speculative=SimpleNamespace(method="mtp", num_speculative_tokens=3))
    config = OffloadConfig(profile_storage_dir=str(tmp_path), pinned_memory=False)
    report = OffloadTimingReport(per_trap=(TrapTimingStats(label="layer", compute_min=2.5),))
    monkeypatch.setattr(profile_module.flextensor, "collect_offload_timing", lambda: report)

    profile_module.save_refreshed_profile(config=config, state=_runtime_state(), identity=mtp)

    assert [path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("profile.json")] == [
        "spec=mtp-3/profile.json"
    ]
    loaded = profile_module.load_saved_profile(config, mtp)
    assert loaded is not None
    assert loaded.stats[0].duration == pytest.approx(2.5)
    assert profile_module.load_saved_profile(config, plain) is None


@pytest.mark.parametrize(
    ("saved_speculative", "current_speculative"),
    [
        pytest.param(None, SimpleNamespace(method="mtp", num_speculative_tokens=3), id="plain-profile-spec-run"),
        pytest.param(
            SimpleNamespace(method="mtp", num_speculative_tokens=1),
            SimpleNamespace(method="mtp", num_speculative_tokens=3),
            id="different-token-count",
        ),
    ],
)
def test_profile_from_other_speculative_config_uses_conservative_fallback(
    worker_module, profile_module, monkeypatch, tmp_path, saved_speculative, current_speculative
):
    saved = _identity(monkeypatch, speculative=saved_speculative)
    current = _identity(monkeypatch, speculative=current_speculative)
    state = replace(_runtime_state(), profile_metadata={"vllm_parallel": saved.metadata()})
    # A profile copied by hand into the current identity's directory still carries its recorded identity.
    TensorManagerStateHandler.save_to_file(current.directory(tmp_path) / "profile.json", state)
    config = OffloadConfig(profile_storage_dir=str(tmp_path), pinned_memory=False)

    assert profile_module.load_saved_profile(config, current) is None
    assert any(
        level == "warning" and "different --speculative-config" in message
        for level, message in worker_module._test_logger_records
    )


def test_successful_profile_load_logs_path(worker_module, profile_module, monkeypatch, tmp_path) -> None:
    state = replace(_runtime_state(), profile_metadata={"vllm_parallel": _single_identity().metadata()})
    monkeypatch.setattr(profile_module.TensorManagerStateHandler, "load_from_file", lambda _path: state)

    assert (
        profile_module.load_saved_profile(
            OffloadConfig(profile_storage_dir=str(tmp_path), pinned_memory=False), _single_identity()
        )
        is state
    )
    assert any(
        level == "info"
        and f"saved profile loaded path={_single_identity().directory(tmp_path) / 'profile.json'}" in message
        for level, message in worker_module._test_logger_records
    )


def test_save_without_profile_directory_does_not_collect(profile_module, monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(profile_module.flextensor, "collect_offload_timing", lambda: calls.append("collect"))

    profile_module.save_refreshed_profile(
        identity=_single_identity(),
        config=OffloadConfig(profile_storage_dir=None, pinned_memory=False),
        state=_runtime_state(),
    )

    assert calls == []


def test_load_without_storage_reports_its_conservative_verdict(worker_module, profile_module):
    assert profile_module.load_saved_profile(OffloadConfig(pinned_memory=False), _single_identity()) is None
    assert any(
        "profile verdict=conservative" in message and "reason=storage_disabled" in message
        for _level, message in worker_module._test_logger_records
    )


def test_save_logs_report_pass_count(profile_module, monkeypatch, tmp_path) -> None:
    snapshot = OffloadTimingSnapshot()
    report = OffloadTimingReport(
        per_trap=(TrapTimingStats(label="layer", compute_min=2.5),),
        passes=(snapshot, snapshot),
    )
    info_calls = []
    monkeypatch.setattr(profile_module.flextensor, "collect_offload_timing", lambda: report)
    monkeypatch.setattr(profile_module.LOGGER, "info", lambda *args: info_calls.append(args))

    profile_module.save_refreshed_profile(
        identity=_single_identity(),
        config=OffloadConfig(profile_storage_dir=str(tmp_path), pinned_memory=False),
        state=_runtime_state(),
    )

    assert info_calls[-1][-1] == 2


def test_incomplete_report_logs_bounded_missing_label_sample(profile_module, monkeypatch, tmp_path) -> None:
    state = _runtime_state()
    state.stats = [LayerStatistics(label=f"unit.{index}", tensors=[], duration=1.0) for index in range(12)]
    report = OffloadTimingReport(per_trap=(TrapTimingStats(label="captured", compute_min=2.5),))
    warning_calls = []
    monkeypatch.setattr(profile_module.flextensor, "collect_offload_timing", lambda: report)
    monkeypatch.setattr(profile_module.LOGGER, "warning", lambda *args: warning_calls.append(args))

    profile_module.save_refreshed_profile(
        identity=_single_identity(),
        config=OffloadConfig(profile_storage_dir=str(tmp_path), pinned_memory=False),
        state=state,
    )

    message = " ".join(str(part) for part in warning_calls[-1])
    assert "11/12" in message
    missing_labels = [f"unit.{index}" for index in range(1, 12)]
    assert f"sample={sorted(missing_labels)[:10]}" in message


def test_save_refreshed_profile_replaces_only_copied_durations(profile_module, monkeypatch, tmp_path) -> None:
    state = _runtime_state()
    report = OffloadTimingReport(
        per_trap=(TrapTimingStats(label="captured", compute_min=2.5),),
    )
    monkeypatch.setattr(profile_module.flextensor, "collect_offload_timing", lambda: report)

    profile_module.save_refreshed_profile(
        identity=_single_identity(),
        config=OffloadConfig(profile_storage_dir=str(tmp_path), pinned_memory=False),
        state=state,
    )

    saved = TensorManagerStateHandler.load_from_file(_single_identity().directory(tmp_path) / "profile.json")
    assert state.stats[0].duration == pytest.approx(1.0)
    assert state.stats[0].tensors[0].load_time_ms == pytest.approx(0.75)
    assert saved.stats[0].duration == pytest.approx(2.5)
    assert saved.stats[0].tensors[0].load_time_ms == pytest.approx(0.75)
    assert saved.load_strategy["layer"][0].load_time_ms == pytest.approx(0.75)
    assert saved.tensor_id_to_name_map == {7: "layer.weight"}


def test_failed_directory_sync_logs_saved_but_not_durable(worker_module, profile_module, monkeypatch, tmp_path) -> None:
    identity = _single_identity()
    report = OffloadTimingReport(per_trap=(TrapTimingStats(label="layer", compute_min=2.5),))
    monkeypatch.setattr(profile_module.flextensor, "collect_offload_timing", lambda: report)
    real_fsync = os.fsync

    def fsync(fd: int) -> None:
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", fsync)

    profile_module.save_refreshed_profile(
        identity=identity,
        config=OffloadConfig(profile_storage_dir=str(tmp_path), pinned_memory=False),
        state=_runtime_state(duration=7.0),
    )

    profile_file = identity.directory(tmp_path) / "profile.json"
    warnings = [message for level, message in worker_module._test_logger_records if level == "warning"]
    assert any(
        f"refreshed profile saved path={profile_file}, but it may not survive a power loss" in message
        for message in warnings
    )
    assert not any("keeping the previous profile" in message for message in warnings)
    assert TensorManagerStateHandler.load_from_file(profile_file).stats[0].duration == pytest.approx(2.5)


def test_incomplete_report_preserves_previous_profile(profile_module, monkeypatch, tmp_path) -> None:
    previous = _runtime_state(duration=7.0)
    tmp_path.mkdir(parents=True, exist_ok=True)
    TensorManagerStateHandler.save_to_file(_single_identity().directory(tmp_path) / "profile.json", previous)
    state = _runtime_state()
    monkeypatch.setattr(profile_module.flextensor, "collect_offload_timing", lambda: OffloadTimingReport())

    profile_module.save_refreshed_profile(
        identity=_single_identity(),
        config=OffloadConfig(profile_storage_dir=str(tmp_path), pinned_memory=False),
        state=state,
    )

    saved = TensorManagerStateHandler.load_from_file(_single_identity().directory(tmp_path) / "profile.json")
    assert saved.stats[0].duration == pytest.approx(7.0)


def test_worker_disables_refresh_before_profile_save(worker_module, monkeypatch) -> None:
    worker = _runtime_worker(worker_module)
    state = _runtime_state()
    worker._flextensor_bootstrap_offloader = SimpleNamespace(runtime_state=state)
    worker._offload_config = OffloadConfig(profile_storage_dir="/profiles", pinned_memory=False)
    calls = []
    monkeypatch.setattr(
        worker_module.inference_profile,
        "save_refreshed_profile",
        lambda **kwargs: calls.append(kwargs),
    )

    worker._save_refreshed_profile()

    assert not worker._flextensor_profile_refresh_enabled
    assert calls == [
        {
            "config": worker._offload_config,
            "state": state,
            "identity": worker._flextensor_profile_identity,
        }
    ]
