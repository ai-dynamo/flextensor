# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FlexTensor GPU-pool lifecycle, independent of LTX HTTP and media handling."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import AbstractContextManager

    import torch

import flextensor

STAGE_NAMES = {1: "ltx_stage1", 2: "ltx_stage2"}


class SharedStageBuffers:
    """Restore both stage layouts before allocating one process-local GPU pool."""

    def __init__(self, device: str) -> None:
        self.pool = flextensor.SharedGpuBlocks(device=device, defer_allocation=True)
        self._attempted: list[str] = []
        self._ready = False

    def prepare(
        self,
        stages: tuple[Any, Any],
        build: Callable[..., torch.nn.Module],
        models: dict[int, torch.nn.Module],
    ) -> None:
        """Use existing profile builders, rolling back even a partial second load."""
        if self._attempted:
            raise RuntimeError("Shared stages are already prepared")
        try:
            for index, name in STAGE_NAMES.items():
                self._attempted.append(name)
                stage = stages[index - 1]
                models[index] = build(stage, index)
            self.pool.allocate()
            self._ready = True
        except BaseException:
            self.close()
            models.clear()
            raise

    def claim(self, stage_index: int) -> AbstractContextManager[Any]:
        """Lease one stage's buffers for all its denoising forwards."""
        if not self._ready:
            raise RuntimeError("Prepare both stages before generation")
        # Preserve each restored streaming schedule; transfer work stays in forwards.
        return cast(
            "AbstractContextManager[Any]", flextensor.claim_memory(STAGE_NAMES[stage_index], prepare_weights=False)
        )

    def close(self) -> None:
        """Release only managers owned by this cache; safe after partial setup."""
        self._ready = False
        while self._attempted:
            flextensor.release(self._attempted.pop(), preserve_model=False)
