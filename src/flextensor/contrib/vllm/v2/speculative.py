# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate vLLM speculative decoding and find the draft model that stays on GPU outside FlexTensor."""

from __future__ import annotations

from typing import Any

from torch import nn

from flextensor.contrib.vllm.v2.errors import VllmFlexTensorV2Error

_MODEL_FREE_METHODS = frozenset({"custom_class", "ngram", "ngram_gpu", "suffix"})
# vLLM >= 0.17 rewrites per-model MTP methods such as ``qwen3_5_mtp`` to ``mtp`` before workers start.
_DRAFT_MODEL_METHODS = frozenset({"eagle", "eagle3", "mtp"})
# vLLM model runner attributes that own the draft model: V1 ``drafter``, V2 ``speculator``.
_DRAFT_OWNER_ATTRIBUTES = ("drafter", "speculator")


def _speculative_method(vllm_config: Any) -> str | None:
    speculative_config = getattr(vllm_config, "speculative_config", None)
    if speculative_config is None:
        return None
    return getattr(speculative_config, "method", None)


def validate_speculative_config(vllm_config: Any) -> None:
    """Reject speculative configs FlexTensor does not support, before any weights load."""
    speculative_config = getattr(vllm_config, "speculative_config", None)
    if speculative_config is None:
        return
    method = _speculative_method(vllm_config)
    if method not in _MODEL_FREE_METHODS and method not in _DRAFT_MODEL_METHODS:
        supported = sorted(_MODEL_FREE_METHODS | _DRAFT_MODEL_METHODS)
        raise VllmFlexTensorV2Error(
            f"does not support speculative decoding method={method!r}; "
            f"choose a supported method in --speculative-config: {supported}"
        )
    num_tokens = getattr(speculative_config, "num_speculative_tokens", None)
    if type(num_tokens) is not int or num_tokens < 1:
        raise VllmFlexTensorV2Error(
            f"speculative decoding method={method!r} needs num_speculative_tokens >= 1 in --speculative-config, "
            f"got {num_tokens!r}"
        )


def speculative_identity(vllm_config: Any) -> dict[str, Any] | None:
    """Return the speculative settings that change decode-pass shapes, for profile identity.

    Expects a config that ``validate_speculative_config`` accepted.
    """
    speculative_config = getattr(vllm_config, "speculative_config", None)
    if speculative_config is None:
        return None
    return {"method": speculative_config.method, "num_speculative_tokens": speculative_config.num_speculative_tokens}


def _is_last_pipeline_rank(vllm_config: Any) -> bool:
    if getattr(getattr(vllm_config, "parallel_config", None), "pipeline_parallel_size", 1) == 1:
        return True
    from vllm.distributed import parallel_state

    return bool(parallel_state.get_pp_group().is_last_rank)


def resident_draft_model(vllm_config: Any, model_runner: Any) -> nn.Module | None:
    """Return the loaded draft model, unwrapped from vLLM's CUDA-graph wrappers, or ``None`` without one.

    vLLM loads the draft model only on the last pipeline-parallel rank, so other ranks return ``None``.

    Raises:
        VllmFlexTensorV2Error: If the configured method needs a draft model and the model runner exposes none.
    """
    method = _speculative_method(vllm_config)
    if method not in _DRAFT_MODEL_METHODS or not _is_last_pipeline_rank(vllm_config):
        return None
    for attribute in _DRAFT_OWNER_ATTRIBUTES:
        owner = getattr(model_runner, attribute, None)
        model = getattr(owner, "model", None)
        if model is None:
            continue
        while not isinstance(model, nn.Module) and hasattr(model, "runnable"):
            model = model.runnable
        if not isinstance(model, nn.Module):
            raise VllmFlexTensorV2Error(
                f"model_runner.{attribute}.model is not an nn.Module: type={type(model).__name__}"
            )
        return model
    raise VllmFlexTensorV2Error(
        f"speculative decoding method={method!r} is enabled, but the vLLM model runner exposes no draft model"
    )
