# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise real resource trackers in isolated Python process families."""

from __future__ import annotations

import contextlib
import multiprocessing
import os
import signal
import subprocess  # noqa: S404 - a fresh interpreter must own the family's tracker.
import sys
import tempfile
import uuid
from multiprocessing import resource_tracker
from multiprocessing.connection import Connection
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch

import posix_ipc
import pytest
from shm.multiprocess_utils import EVENT_TIMEOUT, assert_clean_exit
from shm.test_coordinator_multiprocess import _make_minimal_state

from flextensor.shared_offload import SharedOffloadSession
from flextensor.shm import FlexibleSharedMemory, ShmCoordinator
from flextensor.shm.namespace import coord_block_name, profile_block_name

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from multiprocessing.process import BaseProcess

_TIMEOUT = max(30.0, EVENT_TIMEOUT * 6)


def _names(namespace: str) -> set[str]:
    coord = coord_block_name(namespace)
    return {
        coord,
        coord + "_b",
        coord + "_km",
        "sm_" + coord + "_kd",
        profile_block_name(namespace),
        namespace + "_data",
    }


def _existing(names: set[str]) -> set[str]:
    existing = set()
    for name in names:
        try:
            block = posix_ipc.SharedMemory("/" + name)
        except posix_ipc.ExistentialError:
            continue
        block.close_fd()
        existing.add(name)
    return existing


def _pausing_tracker(fd: int, event_fd: int, first: str) -> None:
    """Run CPython's tracker with a deterministic unlink order and interruption point."""

    class CleanupOrder(set[str]):
        def __iter__(self) -> Iterator[str]:
            return iter(sorted(super().__iter__(), key=lambda name: (name != "/" + first, name)))

    events = Connection(event_fd, readable=False)
    unlink = resource_tracker._CLEANUP_FUNCS["shared_memory"]  # noqa: SLF001

    def unlink_and_pause(name: str) -> None:
        unlink(name)
        events.send(name)
        signal.pause()  # The controller kills this tracker after observing the first unlink.

    with (
        patch.object(resource_tracker, "set", CleanupOrder, create=True),
        patch.dict(resource_tracker._CLEANUP_FUNCS, shared_memory=unlink_and_pause),  # noqa: SLF001
    ):
        resource_tracker.main(fd)


def _interrupt_tracker(namespace: str, first: str) -> None:
    """Kill workers, then kill their real tracker after exactly one SHM unlink."""
    read_fd, write_fd = os.pipe()
    events, child_events = multiprocessing.Pipe(duplex=False)
    script = (
        "from shm.test_process_family_tracking import _pausing_tracker\n"
        f"_pausing_tracker({read_fd}, {child_events.fileno()}, {first!r})\n"
    )
    tracker = subprocess.Popen(  # noqa: S603 - fixed helper and inherited descriptors.
        [sys.executable, "-c", script], pass_fds=(read_fd, child_events.fileno())
    )
    os.close(read_fd)
    child_events.close()
    try:
        state = resource_tracker._resource_tracker  # noqa: SLF001
        assert state._fd is None  # noqa: SLF001 - this controller must have a fresh tracker.
        try:
            with patch.object(state, "_fd", write_fd), patch.object(state, "_pid", tracker.pid):
                _exercise_family(namespace, True, "killed")
        finally:
            os.close(write_fd)  # EOF starts the tracker's shutdown cleanup.
        assert events.poll(_TIMEOUT), "tracker did not unlink a segment"
        events.recv()
        tracker.kill()
        assert tracker.wait(_TIMEOUT) == -signal.SIGKILL
    finally:
        if tracker.poll() is None:
            tracker.kill()
        tracker.wait(_TIMEOUT)
        events.close()


@pytest.mark.parametrize("first_suffix", ["_b", "_km"])
def test_interrupted_tracker_preserves_namespace_recovery(
    first_suffix: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A killed tracker must leave the inventory needed to reclaim remaining payloads."""
    user_namespace = "tr_" + uuid.uuid4().hex[:8]
    namespace = SharedOffloadSession(user_namespace).namespace_for("m")
    first = coord_block_name(namespace) + first_suffix
    payloads = {profile_block_name(namespace), namespace + "_data"}
    metadata = _names(namespace) - payloads
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    # All workers are joined before cleanup; expire their heartbeat leases without sleeping.
    monkeypatch.setattr("flextensor.shm.cleanup.DEFAULT_KEEP_ALIVE_SECONDS", 0)
    script = (
        "from shm.test_process_family_tracking import _interrupt_tracker\n"
        f"_interrupt_tracker({namespace!r}, {first!r})\n"
    )
    try:
        for _ in range(2):
            result = subprocess.run(  # noqa: S603 - fixed helper and generated namespace.
                [sys.executable, "-c", script],
                cwd=Path(__file__).resolve().parents[1],
                env={**os.environ, "TMPDIR": str(tmp_path)},
                capture_output=True,
                text=True,
                timeout=8 * _TIMEOUT,
                check=False,
            )
            assert result.returncode == 0, result.stdout + result.stderr
            assert "KeyError" not in result.stderr, result.stderr
            assert _existing(metadata) == metadata
            assert len(_existing(payloads)) == 1, "tracker must have reclaimed exactly one payload"
            SharedOffloadSession.cleanup_namespace(user_namespace, manager_names=["m"], timeout=0)
            assert not _existing(_names(namespace)), "explicit cleanup left unrecoverable SHM"
            SharedOffloadSession.cleanup_namespace(user_namespace, manager_names=["m"], timeout=0)
    finally:
        for name in _names(namespace):
            with contextlib.suppress(posix_ipc.ExistentialError):
                posix_ipc.unlink_shared_memory("/" + name)


def _worker(namespace: str, tracked: bool, mode: str, pipe: Connection) -> None:
    coordinator = ShmCoordinator(namespace, _track_process_family=tracked)
    if coordinator.is_creator:
        coordinator.write_profile(_make_minimal_state())
        block = FlexibleSharedMemory(namespace + "_data", 8, _owner=coordinator.memory_owner)
        block.block.buf[:8] = b"weights!"
        if mode != "initialization_failure":
            coordinator.notify_ready()
    else:
        coordinator.wait_for_ready(timeout=_TIMEOUT)
        assert coordinator.read_profile().loader_type == "allocation_block_transfer"
        block = FlexibleSharedMemory(namespace + "_data", 0, _owner=coordinator.memory_owner)
    pipe.send("ready")
    while True:
        command = pipe.recv()
        if command == "check":
            assert bytes(block.block.buf[:8]) == b"weights!"
            pipe.send("checked")
        elif command == "fail":
            os._exit(17)
        elif command == "close":
            coordinator.close()
            coordinator.close()
            pipe.send("closed")
            return
        elif command == "unlink_failure":
            unlink = SharedMemory.unlink
            suffix = "_b" if mode == "journal_failure" else ""
            target = coord_block_name(namespace) + suffix

            def fail_unlink(
                shm: SharedMemory, target: str = target, unlink: Callable[[SharedMemory], None] = unlink
            ) -> None:
                if shm.name == target:
                    raise OSError("injected unlink failure")
                unlink(shm)

            with patch.object(SharedMemory, "unlink", fail_unlink), pytest.raises(OSError, match="injected unlink"):
                coordinator.close()
            pipe.send("failed")


def _receive(pipe: Connection, expected: str) -> None:
    assert pipe.poll(_TIMEOUT), f"worker did not report {expected}"
    assert pipe.recv() == expected


def _exercise_family(namespace: str, tracked: bool, mode: str) -> None:
    """Controller stays alive while workers close, fail, or are killed."""
    context = multiprocessing.get_context("spawn")
    workers: list[BaseProcess] = []
    pipes: list[Connection] = []

    def start() -> None:
        parent, child = context.Pipe()
        process = context.Process(target=_worker, args=(namespace, tracked, mode, child))
        process.start()
        child.close()
        workers.append(process)
        pipes.append(parent)
        _receive(parent, "ready")

    def close(index: int) -> None:
        pipes[index].send("close")
        _receive(pipes[index], "closed")
        workers[index].join(_TIMEOUT)
        assert_clean_exit(workers[index], "tracked SHM worker")

    try:
        start()
        assert _existing(_names(namespace)) == _names(namespace)
        if mode == "initialization_failure":
            pipes[0].send("fail")
            workers[0].join(_TIMEOUT)
            assert workers[0].exitcode == 17
        elif mode in {"anchor_failure", "journal_failure"}:
            pipes[0].send("unlink_failure")
            _receive(pipes[0], "failed")
            workers[0].kill()
            workers[0].join(_TIMEOUT)
            assert workers[0].exitcode == -signal.SIGKILL
        else:
            start()
            if mode == "graceful":
                close(0)
                start()  # A late follower must still be able to attach after creator close.
            else:
                workers[0].kill()
                workers[0].join(_TIMEOUT)
                assert workers[0].exitcode == -signal.SIGKILL
            assert _existing(_names(namespace)) == _names(namespace)
            pipes[1].send("check")
            _receive(pipes[1], "checked")
            if mode == "graceful":
                close(1)
                close(2)
                assert not _existing(_names(namespace))
                # Reuse the namespace in this same family: stale tracker entries
                # must not survive normal teardown or produce shutdown warnings.
                start()
                close(3)
                assert not _existing(_names(namespace))
                return
            workers[1].kill()
            workers[1].join(_TIMEOUT)
            assert workers[1].exitcode == -signal.SIGKILL
        assert _existing(_names(namespace)), "cleanup must wait for the controller's exit"
    finally:
        for process in workers:
            if process.is_alive():
                process.kill()
            process.join(_TIMEOUT)
        for pipe in pipes:
            pipe.close()


@pytest.mark.parametrize(
    ("tracked", "mode"),
    [(True, mode) for mode in ("graceful", "killed", "initialization_failure", "anchor_failure", "journal_failure")]
    + [(False, "killed")],
)
def test_process_family_lifetime(tracked: bool, mode: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only opted-in families reclaim payloads after abrupt exit; peers retain access."""
    user_namespace = "tr_" + uuid.uuid4().hex[:8]
    namespace = SharedOffloadSession(user_namespace).namespace_for("m")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr("flextensor.shm.cleanup.DEFAULT_KEEP_ALIVE_SECONDS", 0)
    script = (
        "from shm.test_process_family_tracking import _exercise_family\n"
        f"_exercise_family({namespace!r}, {tracked!r}, {mode!r})\n"
    )
    try:
        for _ in range(2):
            result = subprocess.run(  # noqa: S603 - fixed helper, generated namespace, and parametrized mode.
                [sys.executable, "-c", script],
                cwd=Path(__file__).resolve().parents[1],
                env={**os.environ, "TMPDIR": str(tmp_path)},
                capture_output=True,
                text=True,
                timeout=8 * _TIMEOUT,
                check=False,
            )
            assert result.returncode == 0, result.stdout + result.stderr
            assert "KeyError" not in result.stderr, result.stderr
            if mode == "graceful":
                assert "resource_tracker" not in result.stderr, result.stderr
            if mode == "graceful":
                expected = set()
            elif not tracked:
                expected = _names(namespace)
            elif mode == "anchor_failure":
                expected = {coord_block_name(namespace)}
            else:
                expected = _names(namespace) - {profile_block_name(namespace), namespace + "_data"}
            assert _existing(_names(namespace)) == expected
            SharedOffloadSession.cleanup_namespace(user_namespace, manager_names=["m"], timeout=0)
            assert not _existing(_names(namespace))
    finally:
        for name in _names(namespace):
            with contextlib.suppress(posix_ipc.ExistentialError):
                posix_ipc.unlink_shared_memory("/" + name)
