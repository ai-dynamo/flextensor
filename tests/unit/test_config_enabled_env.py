# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the ``FT_ENABLED`` kill switch in ``load_config``."""

import os
import subprocess  # noqa: S404 - clean interpreter without adapter imports
import sys
from pathlib import Path

import pytest

import flextensor.config as config_module
from flextensor.config import load_config, load_config_from_env, load_config_from_file


@pytest.fixture(autouse=True)
def isolate_config_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in tuple(os.environ):
        if name.startswith("FT_"):
            monkeypatch.delenv(name)
    monkeypatch.setattr(config_module, "_REGISTERED_ENV_VARS", set())


class TestKillSwitch:
    @pytest.mark.parametrize(
        ("name", "value"),
        [
            ("FT_VLLM_USE_V2_WORKER", "1"),
            ("FT_BOGUS", "1"),
            ("FT_CONFIG_FILE", "/nonexistent/flextensor.yaml"),
            ("FT_GPU_DEVICE", "abc"),
        ],
        ids=["unregistered-adapter", "unknown", "missing-file", "bad-value"],
    )
    def test_ft_enabled_zero_ignores_other_ft_variables(
        self, monkeypatch: pytest.MonkeyPatch, name: str, value: str
    ) -> None:
        monkeypatch.setenv("FT_ENABLED", "0")
        monkeypatch.setenv(name, value)

        config = load_config(gpu_device=3)

        assert config.enabled is False
        assert config.gpu_device == 3

    @pytest.mark.parametrize("value", ["false", "no", "off", "FALSE"])
    def test_falsy_spellings_trigger_kill_switch(self, monkeypatch: pytest.MonkeyPatch, value: str) -> None:
        monkeypatch.setenv("FT_ENABLED", value)
        monkeypatch.setenv("FT_BOGUS", "1")

        assert load_config().enabled is False

    def test_kill_switch_skips_config_file(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        config_file = tmp_path / "flextensor.yaml"
        config_file.write_text("enabled: true\ngpu_device: 5\n")
        monkeypatch.setenv("FT_CONFIG_FILE", str(config_file))
        monkeypatch.setenv("FT_ENABLED", "0")

        config = load_config()

        assert config.enabled is False
        assert config.gpu_device == 0

    def test_load_config_from_env_honours_kill_switch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("FT_ENABLED", "0")
        monkeypatch.setenv("FT_BOGUS", "1")

        assert load_config_from_env().enabled is False

    @pytest.mark.parametrize("enabled", [False, 0, "false"])
    def test_enabled_false_kwarg_reads_config_file(self, tmp_path: Path, enabled: bool | int | str) -> None:
        config_file = tmp_path / "flextensor.yaml"
        config_file.write_text("gpu_device: 5\n")

        config = load_config_from_file(config_file, enabled=enabled)

        assert config.enabled is False
        assert config.gpu_device == 5

    def test_enabled_false_kwarg_missing_file_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("FT_CONFIG_FILE", "/nonexistent/flextensor.yaml")

        with pytest.raises(FileNotFoundError, match="Config file not found"):
            load_config(enabled=False)

    def test_enabled_true_kwarg_overrides_ft_enabled_zero(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("FT_ENABLED", "0")
        monkeypatch.setenv("FT_BOGUS", "1")

        with pytest.raises(ValueError, match="FT_BOGUS"):
            load_config(enabled=True)

    def test_invalid_ft_enabled_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("FT_ENABLED", "maybe")

        with pytest.raises(ValueError, match="Failed to convert FT_ENABLED=maybe"):
            load_config()


class TestStrictValidationKept:
    def test_ft_enable_typo_suggests_ft_enabled(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("FT_ENABLE", "0")

        with pytest.raises(ValueError) as exc_info:
            load_config()

        assert str(exc_info.value) == (
            "Unrecognized environment variable with FT_ prefix: FT_ENABLE. Did you mean: FT_ENABLED?"
        )

    @pytest.mark.parametrize("enabled", ["1", None], ids=["enabled", "default-off"])
    def test_unknown_name_raises(self, monkeypatch: pytest.MonkeyPatch, enabled: str | None) -> None:
        if enabled is not None:
            monkeypatch.setenv("FT_ENABLED", enabled)
        monkeypatch.setenv("FT_BOGUS", "1")

        with pytest.raises(ValueError, match="Unrecognized environment variable with FT_ prefix: FT_BOGUS"):
            load_config()

    def test_missing_config_file_raises_unless_disabled(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("FT_CONFIG_FILE", "/nonexistent/flextensor.yaml")

        with pytest.raises(FileNotFoundError, match="Config file not found"):
            load_config()

    def test_config_file_without_enabled_enables_offloading(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        config_file = tmp_path / "flextensor.yaml"
        config_file.write_text("gpu_device: 1\n")
        monkeypatch.setenv("FT_CONFIG_FILE", str(config_file))

        config = load_config()

        assert config.enabled is True
        assert config.gpu_device == 1


def test_disabled_interpreter_without_adapter_imports_loads_config() -> None:
    env = {name: value for name, value in os.environ.items() if not name.startswith("FT_")}
    env |= {"FT_ENABLED": "0", "FT_VLLM_USE_V2_WORKER": "1", "FT_BOGUS": "1"}

    result = subprocess.run(  # noqa: S603 - fixed test script, no external input
        [sys.executable, "-c", "import flextensor; print(flextensor.load_config().enabled)"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        env=env,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == "False"
