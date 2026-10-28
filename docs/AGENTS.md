<!--
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
-->
# Documentation Guidelines

## Diataxis Framework

| Quadrant | Directory | Nav section |
|----------|-----------|-------------|
| Tutorials | `quick-start.md`, root | Get Started |
| How-to | `how-to/` | Guides |
| Explanation | `explanation/` | Understand |
| Reference | `api/` (auto-generated via mkdocstrings) | Reference |

## Changing Pages

- List every page in `nav:` in `mkdocs.yml`.
- Validate with `uv run --group docs mkdocs build --strict`.
- When renaming headings, grep for old anchors.
- API cross-refs: `` [`OffloadConfig`][flextensor.OffloadConfig] ``
- Use relative paths for cross-page links (`../how-to/troubleshooting.md`).

## Terminology

Follow `glossary.md`. Add new terms to `includes/abbreviations.md` too (hover tooltips).

## Style

Write in plain English, following the [Google developer documentation style guide](https://developers.google.com/style):
second person, present tense, active voice.

## Audience

Docs serve humans and AI agents: never convey information only through visual formatting.
