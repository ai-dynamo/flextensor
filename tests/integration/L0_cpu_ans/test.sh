#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Native codec, compressed-only ownership, graph/replan, and spawned SHM checks.
set -xeo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -z "${CI:-}" ] && [ -f "$SCRIPT_DIR/requirements.txt" ]; then
  # Keep a prepared nvCOMP variant: co-installed cu12 and cu13 wheels are rejected at load.
  if python3 -c 'import importlib.metadata as m, sys; sys.exit(not any(d.metadata["Name"].startswith("nvidia-libnvcomp-cu") for d in m.distributions()))'; then
    echo "nvCOMP already installed; skipping $SCRIPT_DIR/requirements.txt"
  else
    python3 -m pip install -r "$SCRIPT_DIR/requirements.txt" --quiet
  fi
fi
PYTEST_ARGS=(-v -rA -s --tb=short --maxfail=3 --durations=10 --log-cli-level=INFO)
[ -n "${PYTEST_MARKER:-}" ] && PYTEST_ARGS+=(-m "$PYTEST_MARKER")
timeout "${TIMEOUT:-1800}" python3 -m pytest "$SCRIPT_DIR" "${PYTEST_ARGS[@]}"
