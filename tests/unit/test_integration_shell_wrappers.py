# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the environment passed by integration entrypoints to test processes."""

import os
import shutil
import subprocess  # noqa: S404 - exercise the integration shell entrypoints
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TEST_SCRIPTS = sorted((REPO_ROOT / "tests" / "integration").rglob("test.sh"))


@pytest.mark.parametrize("script", TEST_SCRIPTS, ids=lambda path: path.parent.name)
@pytest.mark.parametrize("visible_devices", [None, "", "0", "4,5,6,7", "GPU-uuid-1,GPU-uuid-2"])
def test_integration_scripts_preserve_cuda_visible_devices(
    script: Path, visible_devices: str | None, tmp_path: Path
) -> None:
    # Run unmodified entrypoints in a temporary tree to isolate generated results.
    for source in (
        script,
        REPO_ROOT / "tests/integration/_install_requirements.sh",
        REPO_ROOT / "examples/vllm/install.sh",
    ):
        destination = tmp_path / source.relative_to(REPO_ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # Replace dependencies, but keep the shell flow through timeout and Python launch.
    python_stub = (
        '#!/bin/sh\ncase "$1" in -c|-) exit 0;; esac\n'
        'printf "%s:%s\\n" "${CUDA_VISIBLE_DEVICES+x}" "${CUDA_VISIBLE_DEVICES-}" >> "$CUDA_MASK_LOG"\n'
    )
    for name, content in {
        "python": python_stub,
        "python3": python_stub,
        "pip": "#!/bin/sh\nexit 0\n",
        "timeout": '#!/bin/sh\nwhile [ "${1#--}" != "$1" ]; do shift; done\nshift\nexec "$@"\n',
    }.items():
        executable = bin_dir / name
        executable.write_text(content)
        executable.chmod(0o755)

    mask_log = tmp_path / "cuda_masks.txt"
    env = {
        **os.environ,
        "CI": "true",
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "CUDA_MASK_LOG": str(mask_log),
    }
    env.pop("CUDA_VISIBLE_DEVICES", None)
    if visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = visible_devices

    result = subprocess.run(  # noqa: S603 - repository script with stubbed test commands
        ["/bin/bash", str(tmp_path / script.relative_to(REPO_ROOT))],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    masks = mask_log.read_text().splitlines()
    assert masks
    assert set(masks) == {":" if visible_devices is None else f"x:{visible_devices}"}


@pytest.mark.parametrize("ci", [None, "false", "true"])
@pytest.mark.parametrize("override", [None, "0", "1"])
@pytest.mark.parametrize("variable", ["NCCL_P2P_DISABLE", "HF_HUB_DISABLE_XET"])
def test_ltx_script_sets_ci_transport_defaults(
    ci: str | None, override: str | None, variable: str, tmp_path: Path
) -> None:
    script = tmp_path / "test.sh"
    shutil.copyfile(REPO_ROOT / "tests/integration/L1_example_ltx_shared/test.sh", script)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    python_stub = bin_dir / "python3"
    python_stub.write_text(
        f'#!/bin/sh\nif [ "$1" = "-m" ]; then\n  printf "%s\\n" "${{{variable}-unset}}" > "$TRANSPORT_ENV_LOG"\nfi\n'
    )
    python_stub.chmod(0o755)
    timeout_stub = bin_dir / "timeout"
    timeout_stub.write_text('#!/bin/sh\nwhile [ "${1#--}" != "$1" ]; do shift; done\nshift\nexec "$@"\n')
    timeout_stub.chmod(0o755)
    for name in ("dirname", "mkdir"):
        executable = shutil.which(name)
        assert executable is not None
        (bin_dir / name).symlink_to(executable)
    env_log = tmp_path / "transport_env.txt"
    env = {
        **os.environ,
        "PATH": str(bin_dir),
        "TRANSPORT_ENV_LOG": str(env_log),
        "LTX_TEST_RESULTS_DIR": str(tmp_path / "results"),
    }
    for name, value in (("CI", ci), (variable, override)):
        env.pop(name, None)
        if value is not None:
            env[name] = value

    result = subprocess.run(  # noqa: S603 - repository script with stubbed Python entrypoints
        ["/bin/bash", str(script)], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30, check=False
    )

    assert result.returncode == 0, result.stdout + result.stderr
    expected = override if override is not None else ("1" if ci == "true" else "unset")
    assert env_log.read_text().strip() == expected
