# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parallel topology, shard, and speculative decoding identity for vLLM's persisted profiles."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from urllib.parse import quote

from flextensor.contrib.vllm.v2.speculative import speculative_identity
from flextensor.state_handler import TensorManagerState  # noqa: TC001 - beartype needs the runtime symbol

_PROFILE_METADATA_KEY = "vllm_parallel"


@dataclass(frozen=True, slots=True)
class VllmProfileIdentity:
    topology: dict[str, Any]
    ranks: dict[str, int | None]
    # Speculative decoding verifies 1 + k tokens per request, so decode timings differ from plain decoding.
    speculative: dict[str, Any] | None = None

    @property
    def is_writer(self) -> bool:
        return self.ranks["ep_rank"] is not None or self.ranks["dp_rank"] == 0

    def directory(self, root: str | Path) -> Path:
        topology_parts = [
            f"{axis}{self.topology[f'{axis}_size']}"
            for axis in ("tp", "pp", "dp", "pcp", "dcp")
            if self.topology[f"{axis}_size"] != 1
        ]
        if self.topology["enable_expert_parallel"]:
            topology_parts.append("ep")
            for key, label, default in (
                ("enable_eplb", "eplb", False),
                ("enable_ep_weight_filter", "ep-filter", False),
                ("expert_placement_strategy", "placement", "linear"),
                ("all2all_backend", "all2all", "allgather_reducescatter"),
                ("num_redundant_experts", "redundant", 0),
            ):
                value = self.topology[key]
                if value != default:
                    encoded = quote(str(value), safe="")
                    topology_parts.append(f"{label}={encoded}")
        if self.speculative is not None:
            method = quote(self.speculative["method"], safe="")
            topology_parts.append(f"spec={method}-{self.speculative['num_speculative_tokens']}")
        rank_axes = [axis for axis in ("tp", "pp", "pcp") if self.topology[f"{axis}_size"] > 1]
        if self.ranks["ep_rank"] is not None:
            if self.topology["dp_size"] > 1:
                rank_axes.append("dp")
            rank_axes.append("ep")
        shard = "-".join(f"{axis}{self.ranks[f'{axis}_rank']}" for axis in rank_axes)
        return Path(root) / "-".join(topology_parts) / shard

    def metadata(self) -> dict[str, Any]:
        metadata = {
            "topology": dict(self.topology),
            "ranks": dict(self.ranks),
            "writer_dp_rank": self.ranks["dp_rank"] if self.ranks["ep_rank"] is not None else 0,
        }
        # Omitted when off, so profiles saved before speculative identity existed keep matching.
        if self.speculative is not None:
            metadata["speculative"] = dict(self.speculative)
        return metadata

    def stamp(self, state: TensorManagerState) -> TensorManagerState:
        """Return a copy of *state* that records this identity, for saving."""
        return replace(state, profile_metadata={**state.profile_metadata, _PROFILE_METADATA_KEY: self.metadata()})

    def mismatch_reason(self, state: TensorManagerState) -> str | None:
        """Return why the saved *state* cannot serve this worker, or ``None`` if it can."""
        saved = state.profile_metadata.get(_PROFILE_METADATA_KEY)
        if not isinstance(saved, dict):
            return "saved vLLM profile has no parallel identity; regenerate the profile"
        expected = self.metadata()
        # Every DP replica reads the profile its writer saved.
        expected["ranks"]["dp_rank"] = expected["writer_dp_rank"]
        if saved.get("speculative") != expected.get("speculative"):
            return (
                "saved vLLM profile was recorded with a different --speculative-config; "
                f"saved={saved.get('speculative')} current={expected.get('speculative')}; "
                "regenerate the profile with the current --speculative-config"
            )
        if saved != expected:
            return "saved vLLM parallel identity does not match this topology/shard; regenerate the profile"
        return None


def resolve_profile_identity(vllm_config: Any) -> VllmProfileIdentity:
    """Resolve initialized worker groups; DP rank is global even for independent engines."""
    parallel = vllm_config.parallel_config
    is_moe = getattr(vllm_config.model_config, "is_moe", False)
    topology = {
        "tp_size": getattr(parallel, "tensor_parallel_size", 1),
        "pp_size": getattr(parallel, "pipeline_parallel_size", 1),
        # vLLM erases dense DP sizes before worker creation; replicas share an independent execution topology.
        "dp_size": getattr(parallel, "data_parallel_size", 1) if is_moe else 1,
        "pcp_size": getattr(parallel, "prefill_context_parallel_size", 1),
        "dcp_size": getattr(parallel, "decode_context_parallel_size", 1),
        "enable_expert_parallel": getattr(parallel, "enable_expert_parallel", False),
    }
    if any(
        type(topology[f"{axis}_size"]) is not int or topology[f"{axis}_size"] < 1
        for axis in ("tp", "pp", "dp", "pcp", "dcp")
    ):
        raise ValueError("vLLM profile parallel sizes must be positive integers")
    if topology["enable_expert_parallel"]:
        topology.update(
            enable_eplb=getattr(parallel, "enable_eplb", False),
            enable_ep_weight_filter=getattr(parallel, "enable_ep_weight_filter", False),
            expert_placement_strategy=getattr(parallel, "expert_placement_strategy", "linear"),
            all2all_backend=getattr(parallel, "all2all_backend", "allgather_reducescatter"),
            num_redundant_experts=getattr(getattr(parallel, "eplb_config", None), "num_redundant_experts", 0),
        )

    def group_rank(axis: str) -> int:
        if topology[f"{axis}_size"] == 1:
            return 0
        from vllm.distributed import parallel_state

        rank = getattr(parallel_state, f"get_{axis}_group")().rank_in_group
        if type(rank) is not int or not 0 <= rank < topology[f"{axis}_size"]:
            raise ValueError(f"invalid vLLM {axis} rank {rank!r} for size {topology[f'{axis}_size']}")
        return rank

    dp_rank = getattr(parallel, "data_parallel_index", getattr(parallel, "data_parallel_rank", 0))
    if type(dp_rank) is not int or dp_rank < 0 or (is_moe and dp_rank >= topology["dp_size"]):
        raise ValueError(f"invalid vLLM DP rank {dp_rank!r} for size {topology['dp_size']}")
    ranks: dict[str, int | None] = {f"{axis}_rank": group_rank(axis) for axis in ("tp", "pp", "pcp", "dcp")}
    ranks["dp_rank"] = dp_rank
    ranks["ep_rank"] = None
    if topology["enable_expert_parallel"] and is_moe:
        from vllm.distributed.parallel_state import get_ep_group

        ranks["ep_rank"] = get_ep_group().rank_in_group
    return VllmProfileIdentity(topology=topology, ranks=ranks, speculative=speculative_identity(vllm_config))
