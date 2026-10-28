<!--
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
-->
# Submitting Changes

PRs/MRs are squash-merged into their target branch. The title becomes the commit subject; the body is the description
or the branch's commit messages, depending on the host's settings. The public GitHub repository mirrors `main` with its
full history. Treat every title, description, and branch commit message as public, including in stacked PRs/MRs:
when the base PR/MR merges first, the host retargets the stacked PR/MR to the base PR/MR's target.

A stacked PR/MR targets another PR/MR's branch. Say so in a PR/MR comment (`Stacked on <base PR/MR>; merge that
first.`), not in the description, which can reach `main`. If the stacked PR/MR merges into the base branch first, only
the base PR/MR's squash commit reaches `main`, so add the stacked change to the base PR/MR's description.

## Scope

One topic per PR/MR. Deprecating and removing an API land in separate PRs/MRs. So do `requires-python`, `torch`, or
`vllm` bound changes.

## Title

Conventional Commits with a subsystem scope, as in `git log`: `vllm`, `shm`, `offload`, `config`, `strategy`, `tensors`,
`tests`. No ticket or PR/MR IDs. Example: `fix(vllm)!: save separate profiles for parallel workers`.

## Description

The description can become the squash commit body, so write it for someone reading `git log` later. Keep it under about
250 words; if it needs more, split the PR/MR or move the detail into docs. Use no headings.

- Start with one or two sentences on why the change is needed, then at most five bullets on what changes for users or
  callers. Do not list files, commits, or review history, and do not restate the diff.
- For a fix without a regression test, add one line on why. For changes to transfer, prefetch, or memory planning, add
  one line with the measured effect on throughput or latency and peak GPU memory, or "not measured" and why.
- Add a `Merge danger:` paragraph: what can break, the blast radius, and whether a revert restores state such as saved
  profiles or SHM segments. Omit it for docs-only or test-only PRs/MRs.
- For a `feat` or `fix` with no `CHANGELOG.md` entry, add one line on why: not user-visible, or fixes an unreleased
  change.
- For breaking changes, add a `BREAKING CHANGE:` paragraph after the bullets; only a `Related to <ticket ID>` line
  may follow it.

## Validation

Post validation as a PR/MR comment, not in the description. It stays out of `main` history, but a comment on a public
host is still public. Give commands and results, not narrative: tests run, with pass counts. For GPU runs, give the GPU
model and the vLLM or PyTorch version. Name the tests not run, such as GPU, multi-GPU, or L1/L2 integration tests. For
changes to transfer, prefetch, or memory planning, give before/after throughput or latency with peak GPU memory, or
say "not measured" and why.

## Public Content

- No non-public company information; see the public-mirror rule in `AGENTS.md`. Post internal evidence, such as a
  pipeline ID, only in comments on an internal host.

## Review

Push the fix first, then reply in the same thread with its SHA. To decline, give a reason. Do not resolve threads; the
reviewer does.
