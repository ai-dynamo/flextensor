#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -xeo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ "${CI:-}" = "true" ]; then
  export LTX_ACCEPT_EXTERNAL_LICENSES="${LTX_ACCEPT_EXTERNAL_LICENSES:-1}"
  export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
  export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
fi
if [ -z "${CI:-}" ] && [ -f "$SCRIPT_DIR/requirements.txt" ]; then
  pip install -r "$SCRIPT_DIR/requirements.txt" --quiet
fi
python3 - <<'PY'
import torch
import torchaudio
from ltx_pipelines.ic_lora import ICLoraPipeline
from ltx_pipelines.lipdub import LipDubPipeline

print(f"PyTorch {torch.__version__}, TorchAudio {torchaudio.__version__}")
print(f"LTX imports OK: {LipDubPipeline.__name__}, {ICLoraPipeline.__name__}")
PY
PYTEST_ARGS=(-v -rA -s --tb=short --maxfail=3 --durations=10)
[ -n "${PYTEST_MARKER:-}" ] && PYTEST_ARGS+=(-m "$PYTEST_MARKER")
# Outside the checkout by default; CI can select a directory to collect as artifacts.
RESULTS_DIR="${LTX_TEST_RESULTS_DIR:-$(mktemp -d -t ltx-shared-l1-XXXXXX)}"
mkdir -p "$RESULTS_DIR"
publish_artifacts() {
  if [ -n "${CI:-}" ]; then
    python3 - "$RESULTS_DIR" "$SCRIPT_DIR/test_results" <<'PYARTIFACTS'
import shutil
import sys
from pathlib import Path

source, destination = map(Path, sys.argv[1:])
for path in source.rglob("*"):
    if path.is_file() and (path.name in {"run.log", "command.json", "junit.xml"}
                           or path.name.startswith("report-rank") or path.suffix == ".mp4"):
        target = destination / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.resolve() != path.resolve():
            shutil.copy2(path, target)
PYARTIFACTS
  fi
}
trap publish_artifacts EXIT
timeout "${TIMEOUT:-43200}" python3 -m pytest "$SCRIPT_DIR" "${PYTEST_ARGS[@]}" \
  --basetemp="$RESULTS_DIR/pytest" --junitxml="$RESULTS_DIR/junit.xml"
