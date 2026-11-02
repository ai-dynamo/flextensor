<!--
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
-->
# Extend modules in place during offload

Copying a module graph while sharing its tensors creates a second structure whose attributes, hooks, and bound methods
can diverge from the caller's model. FlexTensor instead prepares the caller's modules in place: getter paths install
temporary subclasses, while view paths bind tensors to loader-managed storage. This preserves module identity and makes
getter access follow the current parameter or buffer slot, at the cost of explicit ownership and restoration duties.

## Considered Options

- **Copy the module graph and share tensors.** This isolates class changes from the caller, but requires rebinding
  methods and preserving aliases, hooks, and custom module state. Replacing a parameter or attribute on one graph can
  leave the other graph stale; sharing tensors also does not isolate mutations to their storage.
- **Intercept every tensor operation.** `__torch_function__` avoids generated module subclasses, but adds dispatch
  overhead and does not cover every direct tensor access in custom kernels. Keep `profile_mode="torch_function"` as an
  alternative, rather than requiring interception for all models.
- **Extend the caller's modules in place (chosen).** Preserve module identity and use getters or block views according
  to the active profile and transfer modes. Accept temporary class and storage changes under the managed lifecycle.

## Consequences

- A getter resolves the live `_parameters` or `_buffers` slot on every read. It must not capture the parameter that
  occupied the slot when the getter was installed. Keep loader dispatch cached on loader/replan state changes and
  tensor-field metadata guarded by weak references; do not add reflection or full loader validation to resident reads.
  Failed replans and missing loaders must still raise instead of returning stale CPU storage. Benchmark getter changes
  with both repeated parameter reads and model forwards, including peak GPU memory.
- Each generated subclass belongs to a manager. Reusing that manager must not stack subclasses; handing ownership to
  another manager must replace the old getters. Failed preparation rolls back class changes, and an old manager's
  cleanup must not remove a newer manager's extension. Getter closures must not retain managers after restoration;
  runtime annotation wrappers that cache closures can violate this lifetime requirement.
- Remove profile getters before replacing their loader with a block-transfer inference loader, which has no getter
  interface. Preserve subclasses added by third parties when restoring module classes; if the generated base cannot
  be removed safely, neutralize its descriptors and manager references rather than discarding third-party behavior.
- Module class restoration and tensor data restoration are separate operations. View profiling replaces ordinary
  tensor attributes, buffers, and container entries as well as parameter data. Teardown must restore those bindings
  before discarding the rotating profile block, including after partial setup and interrupted profiling. Restoring
  parameters alone can leave attributes pointing at another trap's data.
- Normal `release()` preserves managed tensor values but does not promise the original storage identity or device
  placement. Transfer synchronization must complete before releasing storage still in use. Retain ownership of failed
  cleanup for retry, and test two complete offload/release cycles plus setup and teardown failures.
- While subclasses are installed, exact-type checks and whole-model pickling are unavailable. Use managed forwards
  while offload is active, and apply or remove pruning and parametrizations before offload or after release. An inert
  generated base retained beneath a third-party subclass can still prevent exact-type checks or pickling after release.

See the [module lifecycle contract](../explanation/phases.md#model-ownership), the
[glossary](../glossary.md#in-place-module-extension), and the
[model lifecycle regression tests](../../tests/integration/L0_offload_validation/test_model_object_contract_integration.py).
