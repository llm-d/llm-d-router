---
type: Playbook
title: Prepare a pull request
description: "Pre-submission author workflow for self-checking diffs via full-repo search, targeted non-code review rules, and make presubmit."
tags: [playbook, authoring, presubmit]
status: stable
---

# Procedure

1. Confirm non-trivial changes link a public GitHub issue (`Part of #` for multi-slice work, `Fixes #` only for complete issue resolution).
2. Read sibling implementations and callers across the repository, and grep any newly declared string or numeric constant before adding a duplicate.
3. Self-check new or modified tests against the `Testing` section of [AGENTS.md](../../../AGENTS.md#testing) and confirm new assertions fail when the guarded production branch is inverted.
4. Before requesting review, complete the applicable author checklist:
   - **Plugin graduation**: register new plugins at `StabilityAlpha`; for non-grandfathered `Beta` registrations (including `Alpha`-to-`Beta` promotions and direct-to-`Beta` parsers) add the micro-benchmark (`Benchmark*`), user guide, behavioral test, and config example to `test/testdata/plugins/beta_maturity.yaml`; for `Beta`-to-`Stable` promotions add `test/testdata/plugins/stable/v1/<plugin-type>.yaml` (see [plugin_graduation_tiers.md](../decisions/plugin_graduation_tiers.md)).
   - **Existing plugins and hot-path changes**: run relevant `Benchmark*` micro-benchmarks and behavioral tests for existing plugins, request handling, scheduling, or flow-control hot paths, and justify any intentional regression in the PR description.
   - **Core framework changes**: audit cross-component callers (`cmd/`, `pkg/epp/`, `pkg/coordinator/`, `pkg/sidecar/`) and compatibility guarantees on `apix/config/v1/` and plugin interfaces.
5. Route touched paths through [Review a pull request](review_a_pull_request.md) and inspect any matching `0` to `2` Stage-1 rule files in `rules/` whose `When:` condition applies.
6. Run targeted `-race` tests (or `make test-unit`, `make -f Makefile.coord.mk test-unit` when touching coordinator code, and `make test-integration-hermetic` when touching controller or wiring code) alongside `make presubmit` (and `python3 hack/render_playbook.py --check` when editing `docs/review/`) before opening or updating the pull request.

## Changes across components

Trace one request through the components affected by the change. For example, send two prompts in one `/v1/completions` request with NIXLv2 and `always-disagg-pd-decider`.

**Proposed invariant.** Each prompt must get its own remote prefill and KV handoff. If the connector cannot do that, reject the batch before scheduling it. A rejected batch must leave no worker with a request or a load charge.

**Where it breaks.** The EPP [counts work against the selected endpoints](../../../pkg/epp/framework/plugins/requesthandling/dataproducer/inflightload/producer.go). The [sidecar](../../../pkg/sidecar/proxy/dispatch.go) sees two prompts, clears the prefill target and sends the batch to decode alone. Correcting the counters alone would still let the request bypass mandatory prefill.

**Evidence.** The [PD-3 sidecar test](../../../pkg/sidecar/proxy/dispatch_test.go) passes because the span accurately reports the bypass. The [PD-4 cross-component test](../../../pkg/sidecar/proxy/pd_invariant_test.go) fails because the EPP selected and charged a prefill worker and the sidecar sent the request to decode alone. See [#6333](https://github.com/llm-d/llm-d-router/issues/6333) for the load impact.

**Still unverified.** [Run the checks](../../../test/invariants/README.md) and identify where the test starts and ends. PD-4 starts with an admitted request and stops at the outbound handlers. A rejection test must start before scheduling. A transfer test must check the KV handoff for each prompt.
