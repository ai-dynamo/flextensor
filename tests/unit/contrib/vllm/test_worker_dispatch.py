# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib
import sys
import types

PUBLIC_MODULE = "flextensor.contrib.vllm.worker"
V2_MODULE = "flextensor.contrib.vllm.v2.worker"


class V2Worker:
    pass


def _target_module(name: str, worker: type) -> types.ModuleType:
    module = types.ModuleType(name)
    module.FlexTensorOffloadWorker = worker
    return module


def test_public_worker_always_exports_v2(monkeypatch) -> None:
    monkeypatch.delitem(sys.modules, PUBLIC_MODULE, raising=False)
    monkeypatch.setitem(sys.modules, V2_MODULE, _target_module(V2_MODULE, V2Worker))

    module = importlib.import_module(PUBLIC_MODULE)

    assert module.FlexTensorOffloadWorker is V2Worker
