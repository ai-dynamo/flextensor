# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""vLLM logging bridge -- copies vLLM's handlers onto the ``flextensor`` logger."""

from __future__ import annotations

import logging
import sys
import traceback

from flextensor._logging import _DEGRADED_NOTIFIED_MARKER, _configure_logging_handlers

_STDERR_PREFIX = "FlexTensor: "


def install_flextensor_logging_bridge() -> None:
    """Route ``flextensor.*`` logs through vLLM's configured handlers.

    Idempotent. If a prior diagnostics-helper handler is present and vLLM
    handlers are found, core logging adopts them and evicts an unnecessary
    fallback. If no ``vllm.flextensor`` ancestor has handlers, core logging
    ensures a fallback where needed and permits a subsequent upgrade.

    May raise on a broken vLLM install (missing ``vllm.logger``, partial
    import, etc.). Module-level callers should use
    :func:`safely_install_flextensor_logging_bridge`.
    """
    from vllm.logger import init_logger

    source = init_logger("vllm.flextensor")

    # Walk up to find the ancestor where vLLM installed handlers.
    cursor: logging.Logger | None = source
    handlers: list[logging.Handler] = []
    while cursor is not None:
        if cursor.handlers:
            handlers = cursor.handlers
            break
        cursor = cursor.parent

    _configure_logging_handlers(handlers, source.getEffectiveLevel())
    if not handlers:
        # Bypass the logger — it would propagate through `flextensor` and
        # duplicate via the StreamHandler just installed above.
        ft = logging.getLogger("flextensor")
        if not getattr(ft, _DEGRADED_NOTIFIED_MARKER, False):
            sys.stderr.write(
                f"{_STDERR_PREFIX}vLLM logging bridge found no ancestor with handlers; "
                f"using FlexTensor logging with a fallback where needed.\n"
            )
            setattr(ft, _DEGRADED_NOTIFIED_MARKER, True)


def safely_install_flextensor_logging_bridge() -> None:
    """Call :func:`install_flextensor_logging_bridge`, swallowing the narrow
    set of failures the bridge can plausibly emit.

    For module-level use in ``loader.py`` / ``worker.py`` / ``snapshot.py`` —
    diagnostic logging must never block class registration. Failures are
    written to ``sys.stderr`` and logged.

    Only the documented failure modes (broken ``vllm.logger`` import,
    partial vLLM install, mis-shaped logger ancestry) are absorbed.  Any
    other exception (e.g. a circular import inside ``flextensor._logging``
    itself) propagates so the real bug crashes loudly at import time
    rather than turning into an invisible logging-bridge degradation
    hours later.
    """
    try:
        install_flextensor_logging_bridge()
    except (ImportError, AttributeError, RuntimeError):
        # stderr is the only sink guaranteed when the stdlib handler chain
        # (which this bridge was meant to populate) is unreachable.
        msg = "FlexTensor logging bridge install failed; diagnostic tables may be invisible."
        sys.stderr.write(f"{_STDERR_PREFIX}{msg}\n")
        traceback.print_exc(file=sys.stderr)
        logging.getLogger(__name__).exception("%s Continuing without the bridge.", msg)


__all__ = [
    "install_flextensor_logging_bridge",
    "safely_install_flextensor_logging_bridge",
]
