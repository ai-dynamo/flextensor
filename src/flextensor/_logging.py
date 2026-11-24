# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FlexTensor logging utilities.

Owns diagnostics visibility, fallback handlers, and external handler adoption.
Host integrations discover their handlers without managing FlexTensor's state.
"""

from __future__ import annotations

import logging

DIAGNOSTICS_LOGGER_NAME = "flextensor.diagnostics"

_BRIDGE_MARKER = "_flextensor_bridge_installed"
_DIAGNOSTICS_MARKER = "_flextensor_diagnostics_handler_installed"
_HELPER_HANDLER_MARKER = "_flextensor_helper_installed"
# Separate from _BRIDGE_MARKER: degraded mode deliberately does not stamp
# _BRIDGE_MARKER so a later call can upgrade to real vLLM handlers.
_DEGRADED_NOTIFIED_MARKER = "_flextensor_degraded_notified"


def _has_handler_for(logger: logging.Logger, level: int) -> bool:
    cursor: logging.Logger | None = logger
    while cursor is not None:
        if any(
            not getattr(handler, _HELPER_HANDLER_MARKER, False) and handler.level <= level
            for handler in cursor.handlers
        ):
            return True
        if not cursor.propagate:
            break
        cursor = cursor.parent
    return False


class _FallbackHandler(logging.StreamHandler):
    def filter(self, record: logging.LogRecord) -> bool:
        # Recheck at emission: application handlers can appear after setup.
        return not _has_handler_for(logging.getLogger(record.name), record.levelno) and bool(super().filter(record))


def _ensure_fallback_handler(logger: logging.Logger) -> None:
    ft = logging.getLogger("flextensor")
    if _has_handler_for(logger, logging.INFO) or any(
        getattr(handler, _HELPER_HANDLER_MARKER, False) for handler in ft.handlers
    ):
        return
    handler = _FallbackHandler()
    handler.setLevel(logging.INFO)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    setattr(handler, _HELPER_HANDLER_MARKER, True)
    ft.addHandler(handler)


def _configure_logging_handlers(handlers: list[logging.Handler], level: int) -> None:
    """Adopt external handlers, or retain a recoverable fallback when absent."""
    ft = logging.getLogger("flextensor")
    if getattr(ft, _BRIDGE_MARKER, False):
        return
    if not handlers:
        _ensure_fallback_handler(ft)
        if ft.level == logging.NOTSET:
            ft.setLevel(level)
        return

    for handler in list(ft.handlers):
        if getattr(handler, _HELPER_HANDLER_MARKER, False):
            ft.removeHandler(handler)
    for handler in handlers:
        if handler not in ft.handlers:
            ft.addHandler(handler)
    ft.setLevel(level)
    ft.propagate = False
    setattr(ft, _BRIDGE_MARKER, True)
    if getattr(get_diagnostics_logger(), _DIAGNOSTICS_MARKER, False):
        _ensure_fallback_handler(get_diagnostics_logger())


def get_diagnostics_logger() -> logging.Logger:
    """Return the dedicated logger for FlexTensor diagnostic tables."""
    return logging.getLogger(DIAGNOSTICS_LOGGER_NAME)


def diagnostics_enabled() -> bool:
    return bool(getattr(get_diagnostics_logger(), _DIAGNOSTICS_MARKER, False))


def ensure_diagnostics_visible() -> None:
    """Configure ``flextensor.diagnostics`` so its INFO records are visible.

    Logger levels on ancestors do not suppress these explicitly enabled records.
    Reachable application handlers keep their levels and filters. A fallback on
    ``flextensor`` delivers records only when no reachable handler accepts their
    level; custom application filters remain authoritative. Repeated calls
    account for changed handler thresholds without duplicating the fallback.
    """
    diag = get_diagnostics_logger()
    diag.setLevel(logging.INFO)
    diag.propagate = True
    _ensure_fallback_handler(diag)
    setattr(diag, _DIAGNOSTICS_MARKER, True)


__all__ = [
    "DIAGNOSTICS_LOGGER_NAME",
    "diagnostics_enabled",
    "ensure_diagnostics_visible",
    "get_diagnostics_logger",
]
