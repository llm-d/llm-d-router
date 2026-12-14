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
---

# Question

Whether disaggregated serving stages (`conditional-decode`, `encode[0..k]`, `prefill`, `decode`) should be modeled as an explicit `Stage` rung in the flow-control Demand Graph, or whether `Request` stays the atomic admission boundary between the Demand Graph and an internal Execution/Supply DAG.[^issue-4208-ic-6832792225]

# Context

Single-request admission is unsafe when one EPP serves both prefill and decode stages in disaggregated serving. Ad-hoc bypass or ignore flags that skip flow control on decode stages are rejected because every request must traverse flow control without branching admission paths.[^issue-4208-ic-6832828515]

On `main`, a single EPP (`dispatchStep` and `partitionEndpoints` in `pkg/epp/flowcontrol/controller/internal/processor.go`) computes saturation separately for prefill and decode pools, gates every priority band on the maximum of the two, and excludes encode-only pods from both buckets.[^pr-5098-rev-6257194435] In a unified single-EPP topology (`cmd/router`, proposed in PR #5098 `epp-linked-coordinator`), this couples stages so decode calls wait on prefill saturation, prefill calls wait on decode saturation, and encode calls are gated on prefill/decode saturation without encode pod load affecting admission, unlike `3epp` where each EPP gates only on its own pool.[^pr-5098-rev-6257194435]

# Positions

- **Position A**: Add `Stage` (`conditional-decode`, `encode[0..k]`, `prefill`, `decode`) as a first-class rung inside the flow-control Demand Graph (`Program -> Thread -> Request -> Stage -> Token`), or gate each call on the stage it targets so `cmd/router` supports per-phase flow control.[^issue-4208-ic-6832792225][^pr-5098-rev-6257194435]
- **Position B**: Keep `Request` as the atomic admission boundary between the Demand Graph and an internal Execution/Supply DAG (entry admission with non-blocking stage continuations).[^issue-4208-ic-6832792225]

# Resolution criteria

Settle the Demand Graph versus Execution/Supply DAG boundary in #4208 and per-phase stage gating in `cmd/router` (#5098), then graduate this file to `decisions/`.

[^issue-4208-ic-6832792225]: [#4208](https://github.com/llm-d/llm-d-router/issues/4208#issuecomment-6832792225) (human:LukeAVanDrie)
[^issue-4208-ic-6832828515]: [#4208](https://github.com/llm-d/llm-d-router/issues/4208#issuecomment-6832828515) (human:LukeAVanDrie)
[^pr-5098-rev-6257194435]: [#5098](https://github.com/llm-d/llm-d-router/pull/5098#pullrequestreview-6257194435) (human:roytman)
