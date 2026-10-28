<!--
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
-->
# Changelog

`CHANGELOG.md` follows Keep a Changelog and is published with the public GitHub mirror. Readers are library users
deciding whether and how to upgrade.

## When to Add an Entry

- Add one in the same PR/MR as any change users can observe: public API, `OffloadConfig` fields, `FT_*` variables,
  saved formats, logs or errors that scripts may match, supported versions, or behavior.
- Skip refactors, tests, CI, and internal docs.
- One entry per user-visible change. If a later PR/MR changes or fixes something still under `## [Unreleased]`,
  including a regression from the same cycle, edit that entry or add nothing.
- Raising the minimum Python, `torch`, or `vllm` version is a `**Breaking:**` Changed entry. List other dependency
  changes only if users notice them.

## Writing an Entry

- Put it under `## [Unreleased]` in `### Added`, `### Changed`, `### Deprecated`, `### Removed`, `### Fixed`, or
  `### Security`.
- Fixed if the old behavior was a bug; Changed if it worked as designed. Performance changes go in Changed with the
  measured effect. Security entries start with the CVE or GHSA ID.
- Start every entry with an imperative verb ("Add", "Remove", "Fix", "Raise") or "`X` now …". Lead with what users
  can now do, what stops working, or the new default. Use 1–3 lines.
- Name public API, `FT_*` variables, and config fields in backticks. Do not name internal classes, modules, or
  helpers.
- Give a cause only when users could observe it themselves, such as an upstream API move or a manual workaround
  they had to apply.
- Breaking entries go first in their section and start with `**Breaking:**`, then the verb. Say what users must do:
  regenerate profiles, unset a variable, switch to the replacement. Quote error text that scripts may match.
- Deprecations name the replacement, if any, and the removal version; see `deprecation.md`.
- Links to public upstream issues are fine. No internal ticket IDs, PR/MR IDs, or internal links.

## Releasing

In a `chore(release): prepare vX.Y.Z` PR/MR:

1. Merge entries for the same feature, drop entries for changes reverted within the cycle, and check that every
   Deprecated entry names its removal version.
2. Insert `## [X.Y.Z] — YYYY-MM-DD` below `## [Unreleased]`, so the current entries move under the new version and
   `## [Unreleased]` stays empty. The date is the planned PyPI publish date; correct it if publishing slips. With two
   or more breaking entries, add one or two sentences under the heading that point to the migration steps.
3. At the bottom, point `[Unreleased]` at `vX.Y.Z...HEAD` and add
   `[X.Y.Z]: https://github.com/ai-dynamo/flextensor/compare/v<previous>...vX.Y.Z`.
4. After the release PR/MR merges, a maintainer tags `vX.Y.Z` on the release commit and publishes the GitHub release:
   a short summary of highlights and upgrade notes, then a link to this version's `CHANGELOG.md` section. Publishing
   can't be undone, so agents stop once the release PR/MR merges.
