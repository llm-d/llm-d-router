---
type: Decision
title: "SessionStateRegistry owns factual session state while flow-control plugins own policy state"
description: "session-state-producer records factual session and endpoint state in SessionStateRegistry while flow-control plugins retain their own policy state such as decayed service and paused-session tracking."
tags: ["project-direction", "session-state", "flow-control"]
status: stable
sources:
  - { id: "issue-3796-ic-6782334362", resource: "https://github.com/llm-d/llm-d-router/issues/3796#issuecomment-6782334362", author: "human:zetxqx", last_modified: "2026-11-10T23:37:32Z" }
  - { id: "issue-3796-ic-7006579270", resource: "https://github.com/llm-d/llm-d-router/issues/3796#issuecomment-7006579270", author: "human:helloravi", last_modified: "2026-11-19T10:33:22Z" }
---

# Context

Unifying per-session and per-endpoint session tracking across `turn-priority`, `thunder-agent`, and `las` raised the boundary between shared factual session records and plugin-specific scheduling policy state.[^issue-3796-ic-6782334362][^issue-3796-ic-7006579270]

Related rule: [External conversation history vs bounded routing state](../rules/settled_architectural_boundaries.md#external-conversation-history-vs-bounded-routing-state).

# Positions considered

- **Position A**: Store policy-derived metrics such as LAS decayed service inside `SessionStateRegistry` so every flow-control plugin drops its local ledger (proposed in closed PR #3962).[^issue-3796-ic-6782334362]
- **Position B**: Restrict `SessionStateRegistry` (owned by `session-state-producer`) to factual session and endpoint state while keeping policy-specific state inside each flow-control plugin.[^issue-3796-ic-6782334362]

# Outcome

Position B. Shared factual state belongs in `SessionStateRegistry`: `#3956`, `#3957`, and `#3958` publish request-level session counters (`TurnsTaken`, `InFlightRequests`, `LastResponseAt`, and token totals) via `RequestHeader` dynamic `SessionState` attributes (`ReadSessionState`), while follow-up work under `#3796` covers bound endpoint, committed and in-flight tokens, per-endpoint capacity and bound sessions, and a read-only `SessionReader`.[^issue-3796-ic-6782334362][^issue-3796-ic-7006579270] Policy state stays private to each plugin: PR #3962 was closed because LAS decayed service is policy state, and `thunder-agent` retains its paused-session set and Pick-to-PreRequest reservations.

[^issue-3796-ic-6782334362]: [#3796](https://github.com/llm-d/llm-d-router/issues/3796#issuecomment-6782334362) (human:zetxqx)
[^issue-3796-ic-7006579270]: [#3796](https://github.com/llm-d/llm-d-router/issues/3796#issuecomment-7006579270) (human:helloravi)
