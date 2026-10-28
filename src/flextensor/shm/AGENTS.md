<!--
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
-->
# Shared Memory

Segments outlive any one process, so every rule here protects other workers or a later run.

- Every block a coordinator creates is owned by it: owners close blocks locally, and only the last coordinator unlinks
  their names.
- Register every new segment so cleanup can retire it after its creator dies, including after SIGKILL. Never rely on
  the creator's finalizers or `atexit`.
- Mark a segment ready only when it is complete. On failure, mark it failed and roll back what was created.
- Hold the keep-alive lock while opening an existing segment.
- Join only a live generation. A new worker must not revive an abandoned one.
- A layout change bumps `SHM_PROTOCOL_VERSION` and adds a line to its History.
