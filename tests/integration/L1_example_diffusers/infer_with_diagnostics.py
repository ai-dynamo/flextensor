#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the profile-reuse ``run_infer.py`` example with parity diagnostics.

Wraps the example's ``load_pipeline`` and ``generate`` and then calls its
``main()``, so the user-facing command path stays under test. Unknown
arguments are forwarded to the example.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any

import torch

import flextensor

REPO_ROOT = Path(__file__).resolve().parents[3]
INFER_SCRIPT = REPO_ROOT / "examples" / "diffusers" / "profile-reuse" / "run_infer.py"
MANAGER_NAMES = ("transformer", "transformer2")


def _load_example() -> Any:
    spec = importlib.util.spec_from_file_location("run_infer", INFER_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {INFER_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _model_storage_pointers(name: str) -> list[int]:
    controller = flextensor.get_offload_manager(name).get_tensor_manager().tensor_layer_loader.allocation_controller
    return sorted({view.untyped_storage().data_ptr() for view in controller.block_map_gpu.values()})


def _storage_report(pool: flextensor.SharedGpuBlocks | None) -> dict[str, Any]:
    return {
        "shared_storage_bytes": pool.allocated_bytes if pool is not None else None,
        "shared_storage_pointer": pool.storage.data_ptr() if pool is not None else None,
        "model_storage_pointers": {name: _model_storage_pointers(name) for name in MANAGER_NAMES},
    }


class _CallRecorder:
    """Count transformer forwards and record the order models take the pool."""

    def __init__(self) -> None:
        self.calls: dict[str, int] = {}
        self.owners: list[str] = []

    def reset(self) -> None:
        self.calls.clear()
        self.owners.clear()

    def hook(self, name: str) -> Any:
        def record(_module: Any, _inputs: Any) -> None:
            self.calls[name] = self.calls.get(name, 0) + 1
            if not self.owners or self.owners[-1] != name:
                self.owners.append(name)

        return record

    def run(self) -> dict[str, Any]:
        return {"forward_calls": dict(self.calls), "owner_sequence": list(self.owners)}


def _generate_with_diagnostics(
    generate: Any,
    pipe: Any,
    example_args: Any,
    pool: flextensor.SharedGpuBlocks | None,
    args: argparse.Namespace,
    pipe_kwargs: dict[str, Any],
) -> Any:
    report: dict[str, Any] = {"runs": [], **(_storage_report(pool) if args.report else {})}
    recorder = _CallRecorder()
    final: dict[str, torch.Tensor] = {}

    def capture_latents(_pipe: Any, _step: int, _timestep: Any, values: dict[str, Any]) -> dict[str, Any]:
        final["latents"] = values["latents"]
        return values

    handles = [
        model.register_forward_pre_hook(recorder.hook(name))
        for name, model in zip(MANAGER_NAMES, (pipe.transformer, pipe.transformer_2), strict=True)
    ]
    latents = []
    try:
        for _ in range(args.repeat):
            recorder.reset()
            final.clear()
            frames = generate(pipe, example_args, callback_on_step_end=capture_latents, **pipe_kwargs)
            if "latents" not in final:
                raise RuntimeError("Pipeline did not produce latents")
            latents.append(final["latents"].detach().cpu())
            report["runs"].append(recorder.run())
    finally:
        for handle in handles:
            handle.remove()

    torch.save(latents, args.latents_output)
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2))
    return frames


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--repeat", type=int, default=1, help="Number of generations with the loaded models")
    parser.add_argument("--latents-output", required=True, help="Save final latents from every generation")
    parser.add_argument("--report", help="Save shared storage and transformer-call diagnostics as JSON")
    args, example_argv = parser.parse_known_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")

    example = _load_example()
    load_pipeline = example.load_pipeline
    generate = example.generate
    pools: list[flextensor.SharedGpuBlocks | None] = []

    def load_and_record_pool(*load_args: Any, **load_kwargs: Any) -> Any:
        pipe, pool = load_pipeline(*load_args, **load_kwargs)
        pools.append(pool)
        return pipe, pool

    def generate_with_diagnostics(pipe: Any, example_args: Any, **pipe_kwargs: Any) -> Any:
        return _generate_with_diagnostics(generate, pipe, example_args, pools[-1], args, pipe_kwargs)

    example.load_pipeline = load_and_record_pool
    example.generate = generate_with_diagnostics
    example.main(example_argv)


if __name__ == "__main__":
    main()
