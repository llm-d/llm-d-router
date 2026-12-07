---
type: Open Question
title: "Stateful concurrency and quota ledgers in RequestHeaderProcessor vs Flow Control"
description: "Whether RequestHeaderProcessor plugins may maintain per-replica concurrency holds and daily token quotas ahead of Flow Control or must stay stateless with capacity gating in pkg/epp/flowcontrol and quotas in a Gateway rate limiter."
tags: ["project-direction", "flow-control", "plugin-framework-contracts"]
status: draft
sources:
  - { id: "pr-3740-rev-5936579972", resource: "https://github.com/llm-d/llm-d-router/pull/3740#pullrequestreview-5936579972", author: "human:elevran", last_modified: "2026-11-17T10:40:04Z" }
  - { id: "pr-3740-rev-6102994901", resource: "https://github.com/llm-d/llm-d-router/pull/3740#pullrequestreview-6102994901", author: "human:elevran", last_modified: "2026-11-29T13:04:55Z" }
  - { id: "pr-3740-r4730938544", resource: "https://github.com/llm-d/llm-d-router/pull/3740#discussion_r4730938544", author: "human:liu-cong", last_modified: "2026-11-29T10:04:45Z" }
  - { id: "pr-3740-r4730938538", resource: "https://github.com/llm-d/llm-d-router/pull/3740#discussion_r4730938538", author: "human:liu-cong", last_modified: "2026-11-29T10:04:45Z" }
---

# Question

Whether per-tenant concurrency holds and daily token quotas belong in a `RequestHeaderProcessor` ahead of Flow Control (as merged in Alpha `qos-contract`, PR #3740) or whether `RequestHeaderProcessor` must stay stateless while SLO concurrency gating lives in `pkg/epp/flowcontrol` and load-independent cross-replica token quotas live in an external Gateway rate limiter.[^pr-3740-rev-5936579972][^pr-3740-r4730938544][^pr-3740-r4730938538]

# Context

PR #3740 merged `qos-contract` at `Alpha` maturity with approval from `elevran` alongside follow-up tracking on #4131, while review comments raised architectural concerns about holding concurrency slots across Flow Control queue wait and maintaining isolated per-replica daily token ledgers in pod memory.[^pr-3740-rev-6102994901][^pr-3740-r4730938544][^pr-3740-r4730938538]

# Positions

- **Position A**: Allow `RequestHeaderProcessor` plugins to combine priority/class assignment with bounded per-replica concurrency holds and fixed-window daily token budgets settled at end of stream ahead of Flow Control.[^pr-3740-rev-5936579972][^pr-3740-rev-6102994901]
- **Position B**: Keep `RequestHeaderProcessor` strictly stateless for classification, place SLO concurrency gating inside `pkg/epp/flowcontrol` where queued wait and dispatched execution are separated cleanly, and enforce load-independent 24-hour cross-replica token quotas upstream at the API Gateway (for example via Envoy global rate limiting or `ext_authz`).[^pr-3740-r4730938544][^pr-3740-r4730938538]

# Resolution criteria

Resolve the plugin boundary before `qos-contract` graduates out of `Alpha` (tracked via #4131), then graduate this file to `decisions/`.

[^pr-3740-rev-5936579972]: [#3740](https://github.com/llm-d/llm-d-router/pull/3740#pullrequestreview-5936579972) (human:elevran)
[^pr-3740-rev-6102994901]: [#3740](https://github.com/llm-d/llm-d-router/pull/3740#pullrequestreview-6102994901) (human:elevran)
[^pr-3740-r4730938544]: [#3740](https://github.com/llm-d/llm-d-router/pull/3740#discussion_r4730938544) (human:liu-cong)
[^pr-3740-r4730938538]: [#3740](https://github.com/llm-d/llm-d-router/pull/3740#discussion_r4730938538) (human:liu-cong)
