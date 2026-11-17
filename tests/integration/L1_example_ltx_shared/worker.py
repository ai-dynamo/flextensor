# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the real LTX service classes; keep diagnostics outside the example API."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import torch

import flextensor

if TYPE_CHECKING:
    from collections.abc import Callable

ROOT = Path(__file__).resolve().parents[3]


def load_example(example: str) -> Any:
    path = ROOT / "examples/ltx23" / example / "serve_infer.py"
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("ltx_serving", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def storage_report(service: Any) -> dict[str, Any]:
    layouts = {}
    for index in (1, 2):
        manager = flextensor.get_offload_manager(f"ltx_stage{index}")
        controller = manager.get_tensor_manager().tensor_layer_loader.allocation_controller
        # Addresses are recorded to prove aliasing within this process, never used as durable identities.
        layouts[str(index)] = sorted({
            (view.untyped_storage().data_ptr(), view.untyped_storage().nbytes())
            for view in controller.block_map_gpu.values()
        })
    stages = service.cache.shared_stages
    return {"layouts": layouts, "pool_bytes": stages.pool.allocated_bytes if stages else 0}


class StageRecorder:
    def __init__(self, service: Any) -> None:
        self.service = service
        self.latents: dict[str, torch.Tensor] = {}
        self.order: list[int] = []
        self.inject_failure = False

    def run(self, original: Any, stage: Any, model: Any, *args: Any, **kwargs: Any) -> Any:
        index = self.service.cache.stage_index
        self.order.append(index)
        result = original(stage, model, *args, **kwargs)
        for kind, state in zip(("video", "audio"), result, strict=True):
            if state is not None:
                self.latents[f"{index}.{kind}"] = state.latent.detach().cpu().clone()
        if self.inject_failure and index == 1:
            raise RuntimeError("injected L1 stage failure")
        return result


def warmup_memory_peaks(
    generate: Callable[[dict[str, Any]], Any], output: Path, construction_peak: int
) -> dict[str, int]:
    """Measure loading and a ready-cache warmup, retaining peaks across request resets."""
    peaks = {"construction": construction_peak}
    for phase in ("load", "ready"):
        generate({"output_path": str(output / f"warmup-{phase}.mp4"), "seed": 123})
        torch.cuda.synchronize()
        peaks[phase] = torch.cuda.max_memory_allocated()
    return peaks


def serve(module: Any, args: Any, runtime: Any, output: Path) -> None:
    rank = runtime.rank if runtime else 0
    torch.cuda.reset_peak_memory_stats()
    service = (
        module.OutpaintFlexTensorService(args, runtime, from_profile=True)
        if runtime
        else module.LipDubFlexTensorService(args, from_profile=True)
    )
    generate = service.generate_local if runtime else service.generate
    construction_peak = torch.cuda.max_memory_allocated()
    recorder = StageRecorder(service)
    original_run = module.DiffusionStage.run

    def run(stage: Any, model: Any, *positional: Any, **keywords: Any) -> Any:
        return recorder.run(original_run, stage, model, *positional, **keywords)

    report: dict[str, Any] = {
        "rank": rank,
        "runs": [],
        "shared": args.shared_buffers,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
    }
    try:
        with patch.object(module.DiffusionStage, "run", run):
            report["startup_phase_peaks_bytes"] = warmup_memory_peaks(generate, output, construction_peak)
            report["startup_peak_bytes"] = max(report["startup_phase_peaks_bytes"].values())
            report.update(storage_report(service))
            for index, seed in enumerate((123, 456, 123)):
                if index == 2:
                    recorder.inject_failure = True
                    try:
                        generate({"output_path": str(output / "failure.mp4"), "seed": 123})
                    except RuntimeError as exc:
                        if "injected L1 stage failure" not in str(exc):
                            raise
                        report["recovered_failure"] = True
                    else:
                        raise AssertionError("Injected stage failure did not propagate")
                    finally:
                        recorder.inject_failure = False
                recorder.latents.clear()
                recorder.order.clear()
                result = generate({"output_path": str(output / f"{index}.mp4"), "seed": seed})
                torch.cuda.synchronize()
                torch.save(recorder.latents, output / f"{index}-rank{rank}.pt")
                report["runs"].append({
                    "seed": seed,
                    "order": list(recorder.order),
                    "wall_s": result["wall_s"],
                    "peak_bytes": torch.cuda.max_memory_allocated(),
                    "idle_bytes": torch.cuda.memory_allocated(),
                    **storage_report(service),
                })
    finally:
        service.cache.close()
        for name in ("ltx_stage1", "ltx_stage2", "ltx_text"):
            flextensor.release(name, preserve_model=False)
        if service.cache.shared_stages:
            report["pool_bytes_after_close"] = service.cache.shared_stages.pool.allocated_bytes
        (output / f"report-rank{rank}.json").write_text(json.dumps(report, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--example", choices=("lipdub", "outpaint"), required=True)
    parser.add_argument("--mode", choices=("profile", "private", "shared"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    options, argv = parser.parse_known_args()
    module = load_example(options.example)
    sys.argv = [str(module.__file__), "profile" if options.mode == "profile" else "serve", *argv]
    if options.mode == "shared":
        sys.argv.append("--shared-buffers")
    args = module.parse_args()
    runtime = None
    try:
        if options.example == "outpaint":
            runtime = module.ContextParallelRuntime.initialize(args.context_parallel_size)
            args = module.resolve_model_artifacts(args, runtime)
        if options.mode == "profile":
            if runtime:
                module.drive_profile(args, runtime)
            else:
                module.drive_profile(args)
        else:
            serve(module, args, runtime, options.output_dir)
    finally:
        if runtime:
            runtime.close()


if __name__ == "__main__":
    main()
