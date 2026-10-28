<!--
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
-->
# Deprecation

**Policy**: Deprecated in `vX.Y` → remove in `vX.(Y+1)` minimum. State removal version explicitly.

Use `@deprecated(msg)` from `typing_extensions`. Add `.. deprecated:: vX.Y` to the docstring (`v`-prefix to match git
tags). Message: "`old` is deprecated and will be removed in vX.Y. Use `new` instead." Drop the last sentence if there is
no replacement.

- Properties: `@property` outermost, `@deprecated(msg)` directly under it; the reverse raises `TypeError` at class
  definition.
- To warn only on some calls: `@deprecated(msg, category=None)` for type checkers, plus
  `warnings.warn(msg, DeprecationWarning, stacklevel=2)` where it applies.
- Pydantic fields: `Field(deprecated=msg)` warns only on access. For a construction-time warning, add a
  `mode="before"` model validator that warns (`stacklevel=2`) and maps the old field to its replacement.

## Process

Commit: `chore(deprecate): mark <X> deprecated, remove in v<Y.Z>` → add to `### Deprecated` in `CHANGELOG.md`. Removal: `BREAKING CHANGE:` paragraph → `### Removed`.
