---
type: Open Question
title: "Disaggregated serving stage modeling in EPP flow control"
description: "Whether disaggregated stages become an explicit Stage rung in the flow-control Demand Graph or Request remains the atomic admission boundary over an internal Execution/Supply DAG."
tags: ["project-direction", "flow-control", "disaggregation"]
status: draft
sources:
  - { id: "issue-4208-ic-6832792225", resource: "https://github.com/llm-d/llm-d-router/issues/4208#issuecomment-6832792225", author: "human:LukeAVanDrie", last_modified: "2026-11-12T18:47:47Z" }
  - { id: "issue-4208-ic-6832828515", resource: "https://github.com/llm-d/llm-d-router/issues/4208#issuecomment-6832828515", author: "human:LukeAVanDrie", last_modified: "2026-11-12T18:49:12Z" }
---

# Question

Whether disaggregated serving stages (`conditional-decode`, `encode[0..k]`, `prefill`, `decode`) should be modeled as an explicit `Stage` rung in the flow-control Demand Graph, or whether `Request` stays the atomic admission boundary between the Demand Graph and an internal Execution/Supply DAG.[^issue-4208-ic-6832792225]

# Context

Single-request admission is unsafe when one EPP serves both prefill and decode stages in disaggregated serving. Ad-hoc bypass or ignore flags that skip flow control on decode stages are rejected because every request must traverse flow control without branching admission paths.[^issue-4208-ic-6832828515]

# Positions

- **Position A**: Add `Stage` (`conditional-decode`, `encode[0..k]`, `prefill`, `decode`) as a first-class rung inside the flow-control Demand Graph (`Program -> Thread -> Request -> Stage -> Token`).[^issue-4208-ic-6832792225]
- **Position B**: Keep `Request` as the atomic admission boundary between the Demand Graph and an internal Execution/Supply DAG (entry admission with non-blocking stage continuations).[^issue-4208-ic-6832792225]

# Resolution criteria

Settle the Demand Graph versus Execution/Supply DAG boundary in #4208, then graduate this file to `decisions/`.

[^issue-4208-ic-6832792225]: [#4208](https://github.com/llm-d/llm-d-router/issues/4208#issuecomment-6832792225) (human:LukeAVanDrie)
[^issue-4208-ic-6832828515]: [#4208](https://github.com/llm-d/llm-d-router/issues/4208#issuecomment-6832828515) (human:LukeAVanDrie)
