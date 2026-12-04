# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ranks with different layers synchronize the transfer benchmark without hanging and keep their own curves."""

import multiprocessing
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

from flextensor import memory_transfer_benchmark
from flextensor.collectors import LayerStatistics, TensorStatistics
from flextensor.memory_transfer_benchmark import benchmark_memory_transfers, resolve_transfer_sync

_MIB = 1 << 20
_LAYER_BYTES = (32 * _MIB, 2 * _MIB)
_DELAY_S = (0.0, 2.0)


def _rank(rank: int, init_file: str, results: "multiprocessing.Queue[tuple[int, int, dict[int, float]]]") -> None:
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=len(_LAYER_BYTES),
        timeout=timedelta(seconds=30),
    )
    try:
        memory_transfer_benchmark._time_copy = lambda _destination, source: (
            (rank + 1) * source.numel() * source.element_size() / _MIB
        )
        barrier = resolve_transfer_sync("all_ranks", torch.device("cpu"))
        assert barrier is not None
        calls = 0

        def sync() -> None:
            nonlocal calls
            calls += 1
            barrier()

        time.sleep(_DELAY_S[rank])
        layer = LayerStatistics(
            label="l0",
            tensors=[TensorStatistics(tensor_id=0, name="w", size_bytes=_LAYER_BYTES[rank], load_time_ms=0.0)],
            duration=1.0,
        )
        curve = benchmark_memory_transfers(
            [layer], torch.device("cpu"), pin_memory=False, max_size_bytes=64 * _MIB, min_size_bytes=_MIB, sync=sync
        )
        results.put((rank, calls, curve))
    finally:
        dist.destroy_process_group()


def test_ranks_with_different_layers_return_with_their_own_curves(tmp_path: Path) -> None:
    context = multiprocessing.get_context("spawn")
    results = context.Queue()
    processes = [
        context.Process(target=_rank, args=(rank, str(tmp_path / "init"), results)) for rank in range(len(_LAYER_BYTES))
    ]
    try:
        for process in processes:
            process.start()
        returned = sorted(results.get(timeout=60) for _ in processes)
        for process in processes:
            process.join(timeout=30)
            assert process.exitcode == 0
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)

    (_, calls_0, curve_0), (_, calls_1, curve_1) = returned
    assert calls_0 == calls_1 == 9
    assert curve_0 == {size * _MIB: float(size) for size in (32, 16, 8, 4, 2, 1)}
    assert curve_1 == {size * _MIB: 2.0 * size for size in (2, 1)}


def _rank_skipping_benchmark(
    rank: int, init_file: str, errors: "multiprocessing.Queue[str]", done: "multiprocessing.synchronize.Event"
) -> None:
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=2, timeout=timedelta(seconds=30)
    )
    try:
        group = dist.new_group(backend="gloo", timeout=timedelta(seconds=2))
        if rank == 0:
            barrier = resolve_transfer_sync("auto", torch.device("cpu"), group=group, group_name="the benchmark group")
            assert barrier is not None
            try:
                barrier()
            except RuntimeError as error:
                errors.put(str(error))
            else:
                errors.put("")
        else:
            done.wait(timeout=60)
    finally:
        dist.destroy_process_group()


def test_rank_waiting_for_a_rank_that_skips_the_benchmark_names_the_setting(tmp_path: Path) -> None:
    context = multiprocessing.get_context("spawn")
    errors = context.Queue()
    done = context.Event()
    processes = [
        context.Process(target=_rank_skipping_benchmark, args=(rank, str(tmp_path / "init"), errors, done))
        for rank in range(2)
    ]
    try:
        for process in processes:
            process.start()
        message = errors.get(timeout=60)
        done.set()
        for process in processes:
            process.join(timeout=30)
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)

    assert "FT_TRANSFER_BENCHMARK_SYNC=off" in message
    assert "2 ranks of the benchmark group" in message
