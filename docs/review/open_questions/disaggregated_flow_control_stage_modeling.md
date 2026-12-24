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
  - { id: "issue-4208-ic-7911322980", resource: "https://github.com/llm-d/llm-d-router/issues/4208#issuecomment-7911322980", author: "human:chalshik", last_modified: "2026-12-21T12:01:35Z" }
  - { id: "issue-4208-ic-7943070661", resource: "https://github.com/llm-d/llm-d-router/issues/4208#issuecomment-7943070661", author: "human:chalshik", last_modified: "2026-12-22T08:21:25Z" }
---

# Question

Whether disaggregated serving stages (`conditional-decode`, `encode[0..k]`, `prefill`, `decode`) should be modeled as an explicit `Stage` rung in the flow-control Demand Graph, or whether `Request` stays the atomic admission boundary between the Demand Graph and an internal Execution/Supply DAG.[^issue-4208-ic-6832792225]

# Context

Single-request admission is unsafe when one EPP serves both prefill and decode stages in disaggregated serving. Ad-hoc bypass or ignore flags that skip flow control on decode stages are rejected because every request must traverse flow control without branching admission paths.[^issue-4208-ic-6832828515]

In `cmd/router`, a single EPP [gates every priority band](../../../pkg/epp/flowcontrol/controller/internal/processor.go#L669-L742) on the higher of prefill and decode saturation. Either pool can delay calls to the other. Encode calls face the same limit, but encode-only pods contribute to neither pool.[^pr-5098-rev-6257194435]

The longest measured decode hold in the kind test was 18.1s. The simulator used a 5s KV lease to reproduce expiry. Late calls returned HTTP 500 in failure mode or wrong text with HTTP 200 when simulating vLLM before 0.35.0.[^issue-4208-ic-7943070661]

The default 60s queue TTL allows a wait longer than the default 30s NIXL lease. No measured hold reached 30s. Decode heartbeats can renew the lease only after the request reaches the engine. From vLLM 0.35.0 onward, `kv_load_failure_policy: fail` rejects an expired read, while `recompute` reruns prefill on the decode worker.[^issue-4208-ic-7911322980][^issue-4208-ic-7943070661]

# Positions

- **Position A**: Add `Stage` (`conditional-decode`, `encode[0..k]`, `prefill`, `decode`) as a first-class rung inside the flow-control Demand Graph (`Program -> Thread -> Request -> Stage -> Token`), or gate each call on the stage it targets so `cmd/router` supports per-phase flow control.[^issue-4208-ic-6832792225][^pr-5098-rev-6257194435]
- **Position B**: Keep `Request` as the atomic admission boundary between the Demand Graph and an internal Execution/Supply DAG (entry admission with non-blocking stage continuations).[^issue-4208-ic-6832792225]

# Resolution criteria

Settle the Demand Graph versus Execution/Supply DAG boundary in #4208 and per-phase stage gating in `cmd/router` (#5098, #5926), then graduate this file to `decisions/`.

[^issue-4208-ic-6832792225]: [#4208](https://github.com/llm-d/llm-d-router/issues/4208#issuecomment-6832792225) (human:LukeAVanDrie)
[^issue-4208-ic-6832828515]: [#4208](https://github.com/llm-d/llm-d-router/issues/4208#issuecomment-6832828515) (human:LukeAVanDrie)
[^pr-5098-rev-6257194435]: [#5098](https://github.com/llm-d/llm-d-router/pull/5098#pullrequestreview-6257194435) (human:roytman)
[^issue-4208-ic-7911322980]: [#4208](https://github.com/llm-d/llm-d-router/issues/4208#issuecomment-7911322980) (human:chalshik)
[^issue-4208-ic-7943070661]: [#4208](https://github.com/llm-d/llm-d-router/issues/4208#issuecomment-7943070661) (human:chalshik)
