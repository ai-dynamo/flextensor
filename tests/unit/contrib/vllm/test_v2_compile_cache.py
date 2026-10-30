# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
import os
import sys
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from flextensor._version import __version__
from flextensor.config import OffloadConfig
from flextensor.contrib.vllm.v2.compile_cache import (
    ADDITIONAL_CONFIG_KEY,
    COMPILE_CACHE_EXEMPT_FIELDS,
    COMPILE_CACHE_FIELDS,
    add_compile_cache_factors,
    compile_cache_factors,
)
from flextensor.contrib.vllm.v2.errors import VllmFlexTensorV2Error

if TYPE_CHECKING:
    from collections.abc import Callable


def test_every_offload_config_field_is_classified() -> None:
    keyed = set(COMPILE_CACHE_FIELDS)
    exempt = set(COMPILE_CACHE_EXEMPT_FIELDS)

    assert not keyed & exempt
    # A new OffloadConfig field must be added to COMPILE_CACHE_FIELDS if it can change the
    # traced graph, otherwise to COMPILE_CACHE_EXEMPT_FIELDS with the reason.
    assert keyed | exempt == set(OffloadConfig.model_fields)


def test_factors_track_wrapped_units_and_version() -> None:
    config = OffloadConfig(include_patterns=["model.layers.*"], exclude_patterns=[], pinned_memory=False)

    assert compile_cache_factors(config) == {
        "version": __version__,
        "external_compile": False,
        "include_patterns": ["model.layers.*"],
        "exclude_patterns": [],
    }
    narrowed = config.model_copy(update={"exclude_patterns": ["model.layers.0"]})
    assert compile_cache_factors(narrowed) != compile_cache_factors(config)


def test_factors_ignore_runtime_placement() -> None:
    config = OffloadConfig(max_gpu_mem_fraction=0.5, pinned_memory=False)

    assert compile_cache_factors(config.model_copy(update={"max_gpu_mem_fraction": 0.2})) == compile_cache_factors(
        config
    )


def test_add_keeps_other_additional_config_entries() -> None:
    config = OffloadConfig(pinned_memory=False)
    vllm_config = SimpleNamespace(additional_config={"other": 1})

    add_compile_cache_factors(vllm_config, config)

    assert vllm_config.additional_config == {"other": 1, ADDITIONAL_CONFIG_KEY: compile_cache_factors(config)}


def _install_vllm_envs(monkeypatch: pytest.MonkeyPatch, read_aot_compile: Callable[[], bool]) -> None:
    envs = ModuleType("vllm.envs")
    envs.__getattr__ = lambda name: read_aot_compile() if name == "VLLM_USE_AOT_COMPILE" else None  # type: ignore[method-assign]
    vllm = ModuleType("vllm")
    vllm.envs = envs  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.envs", envs)


def test_add_disables_aot_compile_for_non_dict_additional_config(monkeypatch, caplog) -> None:
    monkeypatch.setenv("VLLM_USE_AOT_COMPILE", "1")
    _install_vllm_envs(monkeypatch, lambda: os.environ["VLLM_USE_AOT_COMPILE"] == "1")
    additional_config = object()
    vllm_config = SimpleNamespace(additional_config=additional_config)

    with caplog.at_level(logging.WARNING, logger="flextensor.contrib.vllm.v2.compile_cache"):
        add_compile_cache_factors(vllm_config, OffloadConfig(pinned_memory=False))

    assert vllm_config.additional_config is additional_config
    assert os.environ["VLLM_USE_AOT_COMPILE"] == "0"
    assert "disables vLLM AOT compile cache" in caplog.text


def test_add_fails_when_vllm_keeps_aot_compile(monkeypatch) -> None:
    monkeypatch.setenv("VLLM_USE_AOT_COMPILE", "1")
    _install_vllm_envs(monkeypatch, lambda: True)
    vllm_config = SimpleNamespace(additional_config=object())

    with pytest.raises(VllmFlexTensorV2Error, match="could not disable vLLM AOT compile cache"):
        add_compile_cache_factors(vllm_config, OffloadConfig(pinned_memory=False))
