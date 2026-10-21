# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the vLLM default include/exclude pattern resolver."""

from flextensor.config import OffloadConfig
from flextensor.contrib.vllm._patterns import (
    VLLM_DEFAULT_EXCLUDE_PATTERNS,
    VLLM_DEFAULT_INCLUDE_PATTERNS,
    resolve_vllm_patterns,
)


def test_wildcard_include_gets_vllm_layer_defaults() -> None:
    includes, excludes = resolve_vllm_patterns(OffloadConfig())

    assert includes == [
        "class:*DecoderLayer",
        "class:*DecoderBlock",
        "class:*TransformerBlock",
        "model.embed_tokens",
        "model.norm",
        "model.norm_f",
        "lm_head",
        "logits_processor",
        "language_model.model.embed_tokens",
        "language_model.model.norm",
        "language_model.lm_head",
        "language_model.logits_processor",
    ]
    assert excludes == [
        "class:GateLinear",
        "model.layers.*.mixer.shared_experts",
        "model.layers.*.mixer.fc1_latent_proj",
        "model.layers.*.mixer.fc2_latent_proj",
        "model.layers.*.mlp.shared_expert",
        "language_model.model.layers.*.mlp.shared_expert",
        "language_model.model.layers.*.mlp.gate",
        "language_model.model.layers.*.mlp.shared_expert_gate",
        "language_model.model.layers.*.linear_attn.A_log",
        "language_model.model.layers.*.linear_attn.dt_bias",
    ]
    assert "*" not in includes


def test_resolver_returns_copies_of_defaults() -> None:
    includes, excludes = resolve_vllm_patterns(OffloadConfig())
    includes.append("mutated")
    excludes.append("mutated")

    assert "mutated" not in VLLM_DEFAULT_INCLUDE_PATTERNS
    assert "mutated" not in VLLM_DEFAULT_EXCLUDE_PATTERNS


def test_explicit_empty_exclude_patterns_are_preserved() -> None:
    _, excludes = resolve_vllm_patterns(OffloadConfig(exclude_patterns=[]))

    assert excludes == []


def test_custom_include_and_exclude_patterns_are_preserved() -> None:
    config = OffloadConfig(
        include_patterns=["custom.layers.*"],
        exclude_patterns=["custom.layers.*.keep_on_gpu"],
    )

    includes, excludes = resolve_vllm_patterns(config)

    assert includes == ["custom.layers.*"]
    assert excludes == ["custom.layers.*.keep_on_gpu"]
    assert includes is not config.include_patterns
    assert excludes is not config.exclude_patterns
