# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib
import re
import sys
from types import ModuleType, SimpleNamespace

import pytest

from ._v2_test_utils import _empty_state


def _identity(monkeypatch, *, ranks=None, is_moe=True, speculative=None, **parallel):
    module = importlib.import_module("flextensor.contrib.vllm.v2.profile_identity")
    distributed = ModuleType("vllm.distributed.parallel_state")
    monkeypatch.setitem(sys.modules, "vllm", ModuleType("vllm"))
    parent = ModuleType("vllm.distributed")
    parent.parallel_state = distributed
    monkeypatch.setitem(sys.modules, "vllm.distributed", parent)
    for group in ("tp", "pp", "pcp", "dcp", "ep"):
        rank = (ranks or {}).get(group, 0)
        setattr(distributed, f"get_{group}_group", lambda rank=rank: SimpleNamespace(rank_in_group=rank))
    if not is_moe:
        distributed.get_ep_group = lambda: pytest.fail("dense models have no EP group")
    monkeypatch.setitem(sys.modules, "vllm.distributed.parallel_state", distributed)
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(**parallel),
        model_config=SimpleNamespace(is_moe=is_moe),
        speculative_config=speculative,
    )
    return module.resolve_profile_identity(config)


def test_pp_and_tp_workers_never_share_destinations(monkeypatch, tmp_path):
    paths = {
        _identity(monkeypatch, tensor_parallel_size=2, pipeline_parallel_size=2, ranks={"tp": tp, "pp": pp}).directory(
            tmp_path
        )
        for tp in range(2)
        for pp in range(2)
    }
    assert {path.relative_to(tmp_path).as_posix() for path in paths} == {
        "tp2-pp2/tp0-pp0",
        "tp2-pp2/tp0-pp1",
        "tp2-pp2/tp1-pp0",
        "tp2-pp2/tp1-pp1",
    }
    assert tmp_path not in paths
    assert all(path.relative_to(tmp_path).parts[0] == "tp2-pp2" for path in paths)


def test_default_topology_has_no_directory_but_keeps_explicit_metadata(monkeypatch, tmp_path):
    identity = _identity(monkeypatch)
    assert identity.directory(tmp_path) == tmp_path
    assert identity.metadata()["topology"] == {
        "tp_size": 1,
        "pp_size": 1,
        "dp_size": 1,
        "pcp_size": 1,
        "dcp_size": 1,
        "enable_expert_parallel": False,
    }


def test_readable_topology_includes_only_nondefault_parallel_sizes(monkeypatch, tmp_path):
    identity = _identity(monkeypatch, tensor_parallel_size=2, pipeline_parallel_size=2, ranks={"tp": 1})
    assert identity.directory(tmp_path) == tmp_path / "tp2-pp2" / "tp1-pp0"


def test_rank_directory_keeps_active_axes_and_explicit_metadata(monkeypatch, tmp_path):
    identity = _identity(monkeypatch, tensor_parallel_size=2, pipeline_parallel_size=2, ranks={"tp": 1, "pp": 1})
    assert identity.directory(tmp_path) == tmp_path / "tp2-pp2" / "tp1-pp1"
    assert identity.metadata()["ranks"] == {
        "tp_rank": 1,
        "pp_rank": 1,
        "pcp_rank": 0,
        "dcp_rank": 0,
        "dp_rank": 0,
        "ep_rank": None,
    }


def test_ordinary_dp_shares_profile_but_only_dp_zero_writes(monkeypatch, tmp_path):
    first = _identity(monkeypatch, data_parallel_size=2, data_parallel_rank=0)
    second = _identity(monkeypatch, data_parallel_size=2, data_parallel_rank=1)
    assert first.directory(tmp_path) == second.directory(tmp_path)
    assert first.is_writer
    assert not second.is_writer
    assert second.metadata()["writer_dp_rank"] == 0


def test_writer_selection_uses_preserved_outer_dp_index(monkeypatch):
    replica = _identity(monkeypatch, is_moe=False, data_parallel_size=2, data_parallel_rank=0, data_parallel_index=1)
    assert replica.metadata()["ranks"]["dp_rank"] == 1
    assert not replica.is_writer


def test_dense_dp_reconfiguration_shares_across_replica_counts(monkeypatch, tmp_path):
    standalone = _identity(monkeypatch, is_moe=False)
    for configured_size in (1, 2, 8):
        replica = _identity(
            monkeypatch,
            is_moe=False,
            data_parallel_size=configured_size,
            data_parallel_rank=0,
            data_parallel_index=1,
        )
        assert replica.directory(tmp_path) == standalone.directory(tmp_path)
        assert replica.metadata()["topology"]["dp_size"] == 1
        assert replica.metadata()["ranks"]["dp_rank"] == 1
        assert not replica.is_writer


def test_moe_dp_still_isolates_replica_counts(monkeypatch, tmp_path):
    first = _identity(monkeypatch, is_moe=True, data_parallel_size=2)
    second = _identity(monkeypatch, is_moe=True, data_parallel_size=4)
    assert first.directory(tmp_path) != second.directory(tmp_path)


def test_ep_shards_across_dp_keep_their_own_profiles(monkeypatch, tmp_path):
    first = _identity(monkeypatch, data_parallel_size=2, data_parallel_rank=0, enable_expert_parallel=True)
    second = _identity(
        monkeypatch, data_parallel_size=2, data_parallel_rank=1, enable_expert_parallel=True, ranks={"ep": 1}
    )
    assert first.directory(tmp_path) != second.directory(tmp_path)
    assert first.is_writer and second.is_writer
    assert second.metadata()["ranks"]["ep_rank"] == 1
    assert first.directory(tmp_path).name == "dp0-ep0"
    assert second.directory(tmp_path).name == "dp1-ep1"


@pytest.mark.parametrize(
    "setting,value",
    [
        ("tensor_parallel_size", 2),
        ("pipeline_parallel_size", 2),
        ("data_parallel_size", 2),
        ("prefill_context_parallel_size", 2),
        ("decode_context_parallel_size", 2),
        ("enable_expert_parallel", True),
    ],
)
def test_topology_changes_cannot_reuse_another_configuration(monkeypatch, tmp_path, setting, value):
    baseline = _identity(monkeypatch)
    changed = _identity(monkeypatch, **{setting: value})
    assert baseline.directory(tmp_path) != changed.directory(tmp_path)


@pytest.mark.parametrize(
    "setting,value",
    [
        ("enable_eplb", True),
        ("enable_ep_weight_filter", True),
        ("expert_placement_strategy", "round_robin"),
        ("all2all_backend", "deepep_low_latency"),
        ("eplb_config", SimpleNamespace(num_redundant_experts=2)),
    ],
)
def test_ep_layout_settings_isolate_profiles(monkeypatch, tmp_path, setting, value):
    baseline = _identity(monkeypatch, enable_expert_parallel=True)
    changed = _identity(monkeypatch, enable_expert_parallel=True, **{setting: value})
    assert baseline.directory(tmp_path) != changed.directory(tmp_path)


def test_ep_directory_omits_defaults_and_encodes_setting_values(monkeypatch, tmp_path):
    baseline = _identity(monkeypatch, enable_expert_parallel=True)
    assert baseline.directory(tmp_path) == tmp_path / "ep" / "ep0"

    embedded = _identity(monkeypatch, enable_expert_parallel=True, all2all_backend="custom/redundant=2")
    separate = _identity(
        monkeypatch,
        enable_expert_parallel=True,
        all2all_backend="custom",
        eplb_config=SimpleNamespace(num_redundant_experts=2),
    )
    assert embedded.directory(tmp_path) == tmp_path / "ep-all2all=custom%2Fredundant%3D2" / "ep0"
    assert embedded.directory(tmp_path) != separate.directory(tmp_path)


def test_pcp_workers_are_distinct_and_dcp_rank_is_recorded(monkeypatch, tmp_path):
    first = _identity(monkeypatch, prefill_context_parallel_size=2, decode_context_parallel_size=2)
    second = _identity(
        monkeypatch, prefill_context_parallel_size=2, decode_context_parallel_size=2, ranks={"pcp": 1, "dcp": 1}
    )
    assert first.directory(tmp_path) != second.directory(tmp_path)
    assert second.metadata()["ranks"]["dcp_rank"] == 1
    assert first.directory(tmp_path).name == "pcp0"
    assert second.directory(tmp_path).name == "pcp1"


@pytest.mark.parametrize("tp_size,dcp_size", [(2, 2), (4, 2), (4, 4)])
def test_dcp_workers_are_already_separated_by_tp_rank(monkeypatch, tmp_path, tp_size, dcp_size):
    identities = [
        _identity(
            monkeypatch,
            tensor_parallel_size=tp_size,
            decode_context_parallel_size=dcp_size,
            ranks={"tp": tp, "dcp": tp % dcp_size},
        )
        for tp in range(tp_size)
    ]
    assert {identity.directory(tmp_path) for identity in identities} == {
        tmp_path / f"tp{tp_size}-dcp{dcp_size}" / f"tp{tp}" for tp in range(tp_size)
    }
    assert [identity.metadata()["ranks"]["dcp_rank"] for identity in identities] == [
        tp % dcp_size for tp in range(tp_size)
    ]


def test_dense_model_does_not_query_missing_ep_group(monkeypatch):
    identity = _identity(monkeypatch, is_moe=False, enable_expert_parallel=True)
    assert identity.metadata()["ranks"]["ep_rank"] is None


def test_invalid_rank_fails_before_resolving_a_profile_path(monkeypatch):
    with pytest.raises(ValueError, match="rank"):
        _identity(monkeypatch, tensor_parallel_size=2, ranks={"tp": 2})


def test_speculative_decoding_gets_its_own_profile_directory(monkeypatch, tmp_path):
    plain = _identity(monkeypatch)
    mtp = _identity(monkeypatch, speculative=SimpleNamespace(method="mtp", num_speculative_tokens=3))
    eagle3_tp = _identity(
        monkeypatch,
        tensor_parallel_size=2,
        ranks={"tp": 1},
        speculative=SimpleNamespace(method="eagle3", num_speculative_tokens=2),
    )

    assert plain.directory(tmp_path) == tmp_path
    assert mtp.directory(tmp_path) == tmp_path / "spec=mtp-3"
    assert eagle3_tp.directory(tmp_path) == tmp_path / "tp2-spec=eagle3-2" / "tp1"
    assert "speculative" not in plain.metadata()
    assert mtp.metadata()["speculative"] == {"method": "mtp", "num_speculative_tokens": 3}


def test_profile_saved_by_the_dp_writer_serves_every_replica(monkeypatch):
    writer = _identity(monkeypatch, is_moe=False, data_parallel_size=2, data_parallel_rank=0)
    replica = _identity(monkeypatch, is_moe=False, data_parallel_size=2, data_parallel_rank=1)
    saved = writer.stamp(_empty_state())

    assert writer.mismatch_reason(saved) is None
    assert replica.mismatch_reason(saved) is None


@pytest.mark.parametrize(
    ("saved", "reason"),
    [
        pytest.param(lambda _plain, _mtp: _empty_state(), "has no parallel identity", id="missing"),
        pytest.param(
            lambda plain, _mtp: plain.stamp(_empty_state()),
            r"different --speculative-config; saved=None current=\{",
            id="spec",
        ),
        pytest.param(
            lambda _plain, mtp: mtp.stamp(_empty_state()), "does not match this topology/shard", id="topology"
        ),
    ],
)
def test_profile_from_another_identity_is_rejected_with_its_reason(monkeypatch, saved, reason):
    plain = _identity(monkeypatch)
    mtp_tp = _identity(
        monkeypatch, tensor_parallel_size=2, speculative=SimpleNamespace(method="mtp", num_speculative_tokens=3)
    )
    current = _identity(monkeypatch, speculative=SimpleNamespace(method="mtp", num_speculative_tokens=3))

    assert re.search(reason, current.mismatch_reason(saved(plain, mtp_tp)))
