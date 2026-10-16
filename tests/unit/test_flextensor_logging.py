# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Delivery contracts for diagnostics and ordinary FlexTensor records."""

from __future__ import annotations

import logging
from io import StringIO

import pytest

from flextensor._logging import (
    _BRIDGE_MARKER,
    _DIAGNOSTICS_MARKER,
    DIAGNOSTICS_LOGGER_NAME,
    ensure_diagnostics_visible,
    get_diagnostics_logger,
)


@pytest.fixture(autouse=True)
def _reset_logger_state(monkeypatch) -> None:
    # The shared restore_logging_state fixture restores the original host setup.
    for name in ("", "flextensor", DIAGNOSTICS_LOGGER_NAME):
        logger = logging.getLogger(name)
        monkeypatch.setattr(logger, "handlers", [])
        logger.setLevel(logging.WARNING if not name else logging.NOTSET)
        logger.propagate = True
        monkeypatch.delattr(logger, _BRIDGE_MARKER, raising=False)
        monkeypatch.delattr(logger, _DIAGNOSTICS_MARKER, raising=False)


def _sink(logger_name: str, level: int = logging.INFO) -> StringIO:
    output = StringIO()
    handler = logging.StreamHandler(output)
    handler.setLevel(level)
    logging.getLogger(logger_name).addHandler(handler)
    return output


@pytest.mark.parametrize("logger_name", ["", "flextensor", DIAGNOSTICS_LOGGER_NAME])
def test_configured_handler_receives_diagnostics_once(logger_name, capsys) -> None:
    logging.getLogger().handlers = []
    output = _sink(logger_name)
    ensure_diagnostics_visible()
    ensure_diagnostics_visible()

    get_diagnostics_logger().info("diagnostic-probe")

    assert output.getvalue().splitlines() == ["diagnostic-probe"]
    assert capsys.readouterr().err == ""


def test_multiple_configured_sinks_are_preserved(capsys) -> None:
    logging.getLogger().handlers = []
    outputs = [_sink(""), _sink("flextensor")]
    ensure_diagnostics_visible()

    get_diagnostics_logger().info("multi-sink")

    assert [output.getvalue().splitlines() for output in outputs] == [["multi-sink"], ["multi-sink"]]
    assert capsys.readouterr().err == ""


def test_standalone_fallback_delivers_once_after_repeated_setup(capsys) -> None:
    logging.getLogger().handlers = []
    ensure_diagnostics_visible()
    ensure_diagnostics_visible()

    get_diagnostics_logger().info("standalone-probe")

    assert capsys.readouterr().err.count("standalone-probe") == 1


@pytest.mark.parametrize("logger_name", ["", "flextensor"])
def test_warning_logger_level_keeps_diagnostics_visible_and_core_info_filtered(logger_name, capsys) -> None:
    logging.getLogger().handlers = []
    output = _sink(logger_name)
    logging.getLogger(logger_name).setLevel(logging.WARNING)
    ensure_diagnostics_visible()

    logging.getLogger("flextensor.tensor_manager").info("ordinary-info")
    get_diagnostics_logger().info("diagnostic-info")

    assert output.getvalue().splitlines() == ["diagnostic-info"]
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("logger_name", ["", "flextensor", DIAGNOSTICS_LOGGER_NAME])
def test_warning_handler_gets_warning_while_fallback_delivers_info(logger_name, capsys) -> None:
    logging.getLogger().handlers = []
    output = _sink(logger_name, logging.WARNING)
    ensure_diagnostics_visible()

    get_diagnostics_logger().info("diagnostic-info")
    get_diagnostics_logger().warning("diagnostic-warning")

    assert output.getvalue().splitlines() == ["diagnostic-warning"]
    fallback = capsys.readouterr().err
    assert fallback.count("diagnostic-info") == 1
    assert "diagnostic-warning" not in fallback


def test_application_handler_added_after_diagnostics_suppresses_fallback(capsys) -> None:
    logging.getLogger().handlers = []
    ensure_diagnostics_visible()
    output = _sink("")

    get_diagnostics_logger().info("late-host-handler")

    assert output.getvalue().splitlines() == ["late-host-handler"]
    assert capsys.readouterr().err == ""


def test_unreachable_root_handler_does_not_suppress_fallback(capsys) -> None:
    logging.getLogger().handlers = []
    output = _sink("")
    logging.getLogger("flextensor").propagate = False
    ensure_diagnostics_visible()

    get_diagnostics_logger().info("unreachable-host")

    assert output.getvalue() == ""
    assert capsys.readouterr().err.count("unreachable-host") == 1


def test_application_filter_remains_authoritative(capsys) -> None:
    logging.getLogger().handlers = []
    output = _sink("")
    logging.getLogger().handlers[0].addFilter(lambda _record: False)
    ensure_diagnostics_visible()

    get_diagnostics_logger().info("intentionally-filtered")

    assert output.getvalue() == ""
    assert capsys.readouterr().err == ""


def test_repeated_setup_recovers_when_host_handler_threshold_changes(capsys) -> None:
    logging.getLogger().handlers = []
    output = _sink("")
    ensure_diagnostics_visible()
    logging.getLogger().handlers[0].setLevel(logging.WARNING)
    ensure_diagnostics_visible()

    get_diagnostics_logger().info("changed-threshold")

    assert output.getvalue() == ""
    assert capsys.readouterr().err.count("changed-threshold") == 1
