---
type: Decision
title: "Endpoint health stall detection measures transport liveness without SSE parsing"
description: "endpoint-health-filter stall health measures raw response body-byte transport liveness and excludes SSE parsing so the per-chunk path stays API-agnostic and allocation-free."
tags: ["performance-on-the-request-path", "health", "sse"]
status: stable
verified: { by: "human:liu-cong", at: "2026-12-10T21:43:59Z" }
sources:
  - { id: "issue-5061-ic-7560792913", resource: "https://github.com/llm-d/llm-d-router/issues/5061#issuecomment-7560792913", author: "human:timurista", last_modified: "2026-12-09T17:58:57Z" }
  - { id: "issue-5061-ic-7601491099", resource: "https://github.com/llm-d/llm-d-router/issues/5061#issuecomment-7601491099", author: "human:liu-cong", last_modified: "2026-12-10T21:43:59Z" }
---

# Context

Extending stall detection in `endpoint-health-filter` to disaggregated P/D (#5061, #5062) raised whether stall health should parse SSE payloads to distinguish token-generation progress from SSE keepalive comments or pre-token events (such as `/v1/responses` `response.created`).[^issue-5061-ic-7560792913][^issue-5061-ic-7601491099]

# Positions considered

- **Position A**: Parse SSE frames inside `endpoint-health-filter` so keepalive-only or pre-token streams do not reset the stall clock.[^issue-5061-ic-7560792913]
- **Position B**: Keep `endpoint-health-filter` stall health scoped to raw response body-byte (transport) liveness across both aggregated and disaggregated serving, documenting keepalive/pre-token streams as an explicit boundary requiring active probing or metrics-based token-counter checks.[^issue-5061-ic-7560792913][^issue-5061-ic-7601491099]

# Outcome

Position B (issue #5061 closed). SSE parsing is excluded from `endpoint-health-filter` so the per-chunk streaming path stays API-agnostic and allocation-free; keepalive comments and pre-token events count as transport liveness, and generation-progress detection belongs in active probing or token-counter metrics.[^issue-5061-ic-7601491099]

[^issue-5061-ic-7560792913]: [#5061](https://github.com/llm-d/llm-d-router/issues/5061#issuecomment-7560792913) (human:timurista)
[^issue-5061-ic-7601491099]: [#5061](https://github.com/llm-d/llm-d-router/issues/5061#issuecomment-7601491099) (human:liu-cong)
