# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep vLLM compile cache artifacts of FlexTensor starts apart from other starts.

vLLM keys its AOT ``torch.compile`` artifacts by vLLM config and environment.
FlexTensor wraps offload-unit forwards with ``pre_compute``/``post_compute``
custom ops, which that key does not see. Without an extra factor, a FlexTensor
start loads a graph compiled without those ops and offloaded weights are never
loaded. ``VllmConfig.compute_hash`` hashes ``additional_config``, so the worker
adds the factors there, or disables the AOT cache when it cannot.

Every :class:`~flextensor.config.OffloadConfig` field is classified below. A
field that changes which modules get wrapped, or how the wrapped forward
traces, belongs in :data:`COMPILE_CACHE_FIELDS`. ``FT_*`` settings read outside
``OffloadConfig`` are not covered by this classification; add them to
:func:`compile_cache_factors` by hand if they ever change the traced graph.
"""

import logging
import os
from collections.abc import Mapping
from typing import Any

from flextensor._version import __version__
from flextensor.config import OffloadConfig
from flextensor.contrib.vllm.v2.errors import VllmFlexTensorV2Error

LOGGER = logging.getLogger(__name__)

ADDITIONAL_CONFIG_KEY = "flextensor"
_AOT_COMPILE_ENV = "VLLM_USE_AOT_COMPILE"

COMPILE_CACHE_FIELDS: tuple[str, ...] = ("external_compile", "include_patterns", "exclude_patterns")
"""Fields that select the wrapped offload units, so they shape the traced graph."""

_RUNTIME = "runtime placement or loading behind the opaque custom ops"
_PROFILING = "profiling or discovery, outside the cached inference graph"
_SETUP = "process, storage, or weight-source setup"
_OUTPUT = "diagnostic output only"

COMPILE_CACHE_EXEMPT_FIELDS: Mapping[str, str] = {
    "enabled": "factors are added only when enabled",
    "gpu_device": _SETUP,
    "pinned_memory": _RUNTIME,
    "pinned_memory_mode": _RUNTIME,
    "shm_enabled": _SETUP,
    "shm_namespace": _SETUP,
    "shm_wait_timeout": _SETUP,
    "discovery_iters": _PROFILING,
    "skip_discovery": _PROFILING,
    "profiling_iters": _PROFILING,
    "profile_mode": _PROFILING,
    "transfer_benchmark_sync": _PROFILING,
    "transfer_budget_scale": _RUNTIME,
    "transfer_mode": _RUNTIME,
    "cpu_ans_enabled": _RUNTIME,
    "ans_buffer_bytes": _RUNTIME,
    "ans_memory_accounting": _RUNTIME,
    "cpu_ans_planning": _RUNTIME,
    "cpu_ans_verify_plan": _RUNTIME,
    "num_blocks": _RUNTIME,
    "min_blocks": _RUNTIME,
    "max_gpu_mem_fraction": _RUNTIME,
    "profile_storage_dir": _SETUP,
    "profile_read_only": _SETUP,
    "load_strategy": _RUNTIME,
    "keep_resident_weights": _RUNTIME,
    "residency": _RUNTIME,
    "gpu_pool": _RUNTIME,
    "gpu_blocks": _RUNTIME,
    "enable_instrumentation": _OUTPUT,
    "instrumentation_output_dir": _OUTPUT,
    "offload_timing": _RUNTIME,
    "piecewise_prefetch": _RUNTIME,
    "enable_diagnostics": _OUTPUT,
}
"""Fields that cannot change the traced graph, with the reason."""


def compile_cache_factors(offload_config: OffloadConfig) -> dict[str, Any]:
    """Return the FlexTensor factors for vLLM's compile cache key.

    Args:
        offload_config: Resolved worker config, after vLLM pattern defaults are applied.

    Returns:
        JSON-serializable factors: FlexTensor version and :data:`COMPILE_CACHE_FIELDS` values.
    """
    return {"version": __version__, **{name: getattr(offload_config, name) for name in COMPILE_CACHE_FIELDS}}


def add_compile_cache_factors(vllm_config: Any, offload_config: OffloadConfig) -> None:
    """Keep this start's vLLM compile cache apart from starts without FlexTensor.

    Adds FlexTensor factors to a dict ``additional_config``. A non-dict
    ``additional_config`` (an object with its own ``compute_hash``) cannot take
    them, so this process disables vLLM's AOT compile cache instead. vLLM's
    other compile cache already keys on the traced source files, which include
    FlexTensor's wrapped forward. Call before vLLM compiles and before it caches
    environment variables, which vLLM does after ``Worker.load_model``.

    Args:
        vllm_config: vLLM config whose ``compute_hash`` keys the compile cache.
        offload_config: Resolved worker config.

    Raises:
        VllmFlexTensorV2Error: If vLLM still enables AOT compile after the override.
    """
    additional_config = vllm_config.additional_config
    if isinstance(additional_config, dict):
        vllm_config.additional_config = {
            **additional_config,
            ADDITIONAL_CONFIG_KEY: compile_cache_factors(offload_config),
        }
        return

    from vllm import envs

    os.environ[_AOT_COMPILE_ENV] = "0"
    if envs.VLLM_USE_AOT_COMPILE:
        raise VllmFlexTensorV2Error(
            f"could not disable vLLM AOT compile cache for a non-dict additional_config "
            f"({type(additional_config).__name__}); vLLM already cached {_AOT_COMPILE_ENV}"
        )
    LOGGER.warning(
        "FlexTensor disables vLLM AOT compile cache: additional_config is %s, not a dict, "
        "so it cannot carry FlexTensor compile cache factors. Each start compiles again.",
        type(additional_config).__name__,
    )
