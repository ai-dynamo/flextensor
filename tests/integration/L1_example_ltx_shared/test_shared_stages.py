# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Full-checkpoint parity/memory tests: small models cannot verify the LTX pipeline contract."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess  # noqa: S404 - each serving mode needs an independent CUDA lifetime
import sys
from contextlib import suppress
from pathlib import Path

import numpy as np
import pytest
import torch

from tests.integration._diffusion_metrics import assert_video_parity
from tests.integration.L1_example_ltx_shared.checks import check_latents, check_reports

ROOT = Path(__file__).resolve().parents[3]
WORKER = Path(__file__).with_name("worker.py")


def run_command(command: list[str], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(ROOT / "src"), str(ROOT), env.get("PYTHONPATH", "")))
    env["PYTHONUNBUFFERED"] = "1"
    env.pop("CUDA_LAUNCH_BLOCKING", None)
    # A shell override must not silently disable the offloading under test.
    for key in tuple(env):
        if key.startswith("FT_"):
            del env[key]
    log = directory / "run.log"
    (directory / "command.json").write_text(json.dumps(command, indent=2))
    with log.open("w") as stream:
        process = subprocess.Popen(  # noqa: S603 - controlled example/test entrypoints
            command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True
        )

        def terminate(_signum: int, _frame: object) -> None:
            raise SystemExit(128 + signal.SIGTERM)

        previous = signal.signal(signal.SIGTERM, terminate)
        try:
            code = process.wait(timeout=int(os.environ.get("LTX_TEST_TIMEOUT", "7200")))
        finally:
            # Give torchrun time to terminate its rank workers before escalating.
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            signal.signal(signal.SIGTERM, previous)
    assert code == 0, f"LTX subprocess failed: {log}\n" + "\n".join(log.read_text().splitlines()[-80:])


def resolve_model_paths() -> dict[str, str]:
    """Resolve once, so profiling and both modes use identical local checkpoint files."""
    manifest = os.environ.get("LTX_TEST_ASSETS")
    if manifest:
        paths = json.loads(Path(manifest).read_text())
    else:
        if os.environ.get("LTX_ACCEPT_EXTERNAL_LICENSES") != "1":
            pytest.fail(
                "Set LTX_TEST_ASSETS to local model paths, or acknowledge model terms with "
                "LTX_ACCEPT_EXTERNAL_LICENSES=1 and configure Hugging Face access to Gemma"
            )
        from huggingface_hub import hf_hub_download, snapshot_download

        paths = {
            "distilled_checkpoint_path": hf_hub_download("Lightricks/LTX-2.3", "ltx-2.3-22b-distilled-1.1.safetensors"),
            "spatial_upsampler_path": hf_hub_download(
                "Lightricks/LTX-2.3", "ltx-2.3-spatial-upscaler-x2-1.1.safetensors"
            ),
            "gemma_root": snapshot_download("google/gemma-3-12b-it-qat-q4_0-unquantized"),
            "lipdub_lora": hf_hub_download(
                "Lightricks/LTX-2.3-22b-IC-LoRA-DubIt",
                "ltx-2.3-22b-ic-lora-dubit-0.9.safetensors",
                revision="1456334c3d69924de5083e553733b108ed1147f2",
            ),
            "outpaint_lora": hf_hub_download(
                "oumoumad/LTX-2.3-22b-IC-LoRA-Outpaint", "ltx-2.3-22b-ic-lora-outpaint.safetensors"
            ),
        }
    for name in ("distilled_checkpoint_path", "spatial_upsampler_path", "gemma_root", "lipdub_lora", "outpaint_lora"):
        assert name in paths and Path(paths[name]).exists(), f"Missing model asset: {name}"
        paths[name] = str(Path(paths[name]).resolve())
    return paths


@pytest.fixture(scope="session")
def model_paths() -> dict[str, str]:
    return resolve_model_paths()


def make_input(path: Path) -> None:
    from imageio_ffmpeg import get_ffmpeg_exe

    # Two seconds of deterministic moving imagery and stereo audio; no external media download.
    subprocess.run(  # noqa: S603 - fixed ffmpeg invocation with a pytest-owned output
        [
            shutil.which("ffmpeg") or get_ffmpeg_exe(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=192x256:rate=24",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000",
            "-vf",
            "pad=256:256:32:0:black",
            "-frames:v",
            "49",
            "-t",
            str(49 / 24),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ac",
            "2",
            str(path),
        ],
        check=True,
        timeout=60,
    )


def read_frames(path: Path) -> np.ndarray:
    import av

    with av.open(str(path)) as container:
        frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
    assert frames, f"No decoded frames: {path}"
    return np.stack(frames).astype(np.float32) / 255


@pytest.mark.parametrize(
    "example,cp",
    [
        pytest.param("lipdub", 1, marks=(pytest.mark.gpu_count_1, pytest.mark.gpu_vram_min_80g), id="lipdub-cp1"),
        pytest.param("outpaint", 1, marks=(pytest.mark.gpu_count_1, pytest.mark.gpu_vram_min_80g), id="outpaint-cp1"),
        pytest.param("outpaint", 2, marks=(pytest.mark.gpu_count_2, pytest.mark.gpu_vram_min_80g), id="outpaint-cp2"),
        pytest.param("outpaint", 4, marks=(pytest.mark.gpu_count_4, pytest.mark.gpu_vram_min_96g), id="outpaint-cp4"),
    ],
)
def test_real_ltx_shared_stages(example: str, cp: int, tmp_path: Path, request: pytest.FixtureRequest) -> None:
    if torch.cuda.device_count() < cp:
        pytest.skip(f"This configuration requires {cp} GPUs")
    # Resolve assets only after checking this case can run on the selected hardware.
    models = request.getfixturevalue("model_paths")
    run_case(example, cp, tmp_path, models)


def run_case(example: str, cp: int, tmp_path: Path, models: dict[str, str]) -> None:
    source = tmp_path / "input.mp4"
    make_input(source)
    common = [
        "--profile-dir",
        str(tmp_path / "profiles"),
        "--height",
        "256",
        "--width",
        "256",
        "--offload-text",
        "--discovery-iters",
        "1",
        "--profiling-iters",
        "2",
    ]
    for key in ("distilled_checkpoint_path", "spatial_upsampler_path", "gemma_root"):
        common += ["--" + key.replace("_", "-"), models[key]]
    common += ["--lora-path", models[f"{example}_lora"]]
    if example == "outpaint":
        common += [
            "--conditioning-video",
            str(source),
            "--context-parallel-size",
            str(cp),
            "--num-frames",
            "49",
            "--frame-rate",
            "24",
            "--audio-mode",
            "none",
        ]
    else:
        common += ["--reference-video", str(source)]
    for mode in ("profile", "private", "shared"):
        output = tmp_path / mode
        prefix = [sys.executable]
        if cp > 1:
            prefix += ["-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={cp}", "--max-restarts=0"]
        command = [
            *prefix,
            str(WORKER),
            "--example",
            example,
            "--mode",
            mode,
            "--output-dir",
            str(output),
            *common,
            "--output-path",
            str(output / "profile.mp4"),
        ]
        run_command(command, output)
    for rank in range(cp):
        private = json.loads((tmp_path / "private" / f"report-rank{rank}.json").read_text())
        shared = json.loads((tmp_path / "shared" / f"report-rank{rank}.json").read_text())
        check_reports(private, shared)
        for index in range(3):
            name = f"{index}-rank{rank}.pt"
            baseline = torch.load(tmp_path / "private" / name, weights_only=True)
            candidate = torch.load(tmp_path / "shared" / name, weights_only=True)
            check_latents(baseline, candidate)
        check_latents(
            torch.load(tmp_path / "shared" / f"0-rank{rank}.pt", weights_only=True),
            torch.load(tmp_path / "shared" / f"2-rank{rank}.pt", weights_only=True),
        )
    for index in range(3):
        baseline = read_frames(tmp_path / "private" / f"{index}.mp4")
        candidate = read_frames(tmp_path / "shared" / f"{index}.mp4")
        assert baseline.shape == candidate.shape == (49, 256, 256, 3)
        assert_video_parity(baseline, candidate, min_psnr=40)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the Outpaint CP8 matrix row outside CI")
    parser.add_argument("--work-dir", type=Path, required=True)
    options = parser.parse_args()
    if torch.cuda.device_count() < 8:
        parser.error("CP8 requires eight visible GPUs")
    options.work_dir.mkdir(parents=True, exist_ok=False)
    run_case("outpaint", 8, options.work_dir, resolve_model_paths())
