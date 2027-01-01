---
type: Playbook
title: Prepare a pull request
description: "Pre-submission author workflow for self-checking diffs via full-repo search, targeted non-code review rules, and make presubmit."
tags: [playbook, authoring, presubmit]
status: stable
---

# Procedure

1. [Verify issue acceptance](../../issue_triage.md#before-implementation-or-review) before implementing non-trivial work. Check the scope again before requesting review.
2. Read sibling implementations and callers across the repository, and grep any newly declared string or numeric constant before adding a duplicate.
3. Self-check new or modified tests against the `Testing` section of [AGENTS.md](../../../AGENTS.md#testing) and confirm new assertions fail when the guarded production branch is inverted.
4. Before requesting review, complete the applicable author checklist:
   - **Plugin graduation**: register new plugins at `StabilityAlpha`; for non-grandfathered `Beta` registrations (including `Alpha`-to-`Beta` promotions and direct-to-`Beta` parsers) add the micro-benchmark (`Benchmark*`), user guide, behavioral test, and config example to `test/testdata/plugins/beta_maturity.yaml`; for `Beta`-to-`Stable` promotions add `test/testdata/plugins/stable/v1/<plugin-type>.yaml` (see [plugin_graduation_tiers.md](../decisions/plugin_graduation_tiers.md)).
   - **Existing plugins and hot-path changes**: run relevant `Benchmark*` micro-benchmarks and behavioral tests for existing plugins, request handling, scheduling, or flow-control hot paths, and justify any intentional regression in the PR description.
   - **Core framework changes**: audit cross-component callers (`cmd/`, `pkg/epp/`, `pkg/coordinator/`, `pkg/sidecar/`) and compatibility guarantees on `apix/config/v1/` and plugin interfaces.
5. Route touched paths through [Review a pull request](review_a_pull_request.md) and inspect any matching `0` to `2` Stage-1 rule files in `rules/` whose `When:` condition applies.
6. Run targeted `-race` tests (or `make test-unit`, `make -f Makefile.coord.mk test-unit` when touching coordinator code, and `make test-integration-hermetic` when touching controller or wiring code) alongside `make presubmit` (and `python3 hack/render_playbook.py --check` when editing `docs/review/`) before opening or updating the pull request.
