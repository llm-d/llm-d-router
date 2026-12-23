---
type: Open Question
title: "Disaggregated serving stage modeling in EPP flow control"
description: "Whether disaggregated stages become an explicit Stage rung in the flow-control Demand Graph or Request remains the atomic admission boundary over an internal Execution/Supply DAG."
tags: ["project-direction", "flow-control", "disaggregation"]
status: draft
sources:
  - { id: "issue-4208-ic-6832792225", resource: "https://github.com/llm-d/llm-d-router/issues/4208#issuecomment-6832792225", author: "human:LukeAVanDrie", last_modified: "2026-11-12T18:47:47Z" }
  - { id: "issue-4208-ic-6832828515", resource: "https://github.com/llm-d/llm-d-router/issues/4208#issuecomment-6832828515", author: "human:LukeAVanDrie", last_modified: "2026-11-12T18:49:12Z" }
  - { id: "pr-5098-rev-6257194435", resource: "https://github.com/llm-d/llm-d-router/pull/5098#pullrequestreview-6257194435", author: "human:roytman", last_modified: "2026-12-09T09:31:43Z" }
  - { id: "issue-4208-ic-7943070661", resource: "https://github.com/llm-d/llm-d-router/issues/4208#issuecomment-7943070661", author: "human:chalshik", last_modified: "2026-12-22T08:21:25Z" }
---

# Question

Whether disaggregated serving stages (`conditional-decode`, `encode[0..k]`, `prefill`, `decode`) should be modeled as an explicit `Stage` rung in the flow-control Demand Graph, or whether `Request` stays the atomic admission boundary between the Demand Graph and an internal Execution/Supply DAG.[^issue-4208-ic-6832792225]

# Context

Single-request admission is unsafe when one EPP serves both prefill and decode stages in disaggregated serving. Ad-hoc bypass or ignore flags that skip flow control on decode stages are rejected because every request must traverse flow control without branching admission paths.[^issue-4208-ic-6832828515]

On `main`, a single EPP (`dispatchStep` and `partitionEndpoints` in `pkg/epp/flowcontrol/controller/internal/processor.go`) computes saturation separately for prefill and decode pools, gates every priority band on the maximum of the two, and excludes encode-only pods from both buckets.[^pr-5098-rev-6257194435] In the unified single-EPP topology (`cmd/router`, merged in #5722 and specified in open PR #5098), this couples stages so decode calls wait on prefill saturation, prefill calls wait on decode saturation, and encode calls are gated on prefill/decode saturation without encode pod load affecting admission, unlike `3epp` where each EPP gates only on its own pool.[^pr-5098-rev-6257194435]

Hermetic integration and kind E2E tests confirm that holding decode calls in Flow Control behind prefill saturation (up to `defaultRequestTTL`, 60s) exceeds vLLM's NIXL `kv_lease_duration` (30s default from `vllm#66011`), ending in HTTP 500 (`kv_load_failure_policy: fail`) or wrong text with HTTP 200 (`recompute` / pre-v0.35.0).[^issue-4208-ic-7943070661]

# Positions

- **Position A**: Add `Stage` (`conditional-decode`, `encode[0..k]`, `prefill`, `decode`) as a first-class rung inside the flow-control Demand Graph (`Program -> Thread -> Request -> Stage -> Token`), or gate each call on the stage it targets so `cmd/router` supports per-phase flow control.[^issue-4208-ic-6832792225][^pr-5098-rev-6257194435]
- **Position B**: Keep `Request` as the atomic admission boundary between the Demand Graph and an internal Execution/Supply DAG (entry admission with non-blocking stage continuations).[^issue-4208-ic-6832792225]

# Resolution criteria

Settle the Demand Graph versus Execution/Supply DAG boundary in #4208 and per-phase stage gating in `cmd/router` (#5098, #5926), then graduate this file to `decisions/`.

[^issue-4208-ic-6832792225]: [#4208](https://github.com/llm-d/llm-d-router/issues/4208#issuecomment-6832792225) (human:LukeAVanDrie)
[^issue-4208-ic-6832828515]: [#4208](https://github.com/llm-d/llm-d-router/issues/4208#issuecomment-6832828515) (human:LukeAVanDrie)
[^pr-5098-rev-6257194435]: [#5098](https://github.com/llm-d/llm-d-router/pull/5098#pullrequestreview-6257194435) (human:roytman)
[^issue-4208-ic-7943070661]: [#4208](https://github.com/llm-d/llm-d-router/issues/4208#issuecomment-7943070661) (human:chalshik)
