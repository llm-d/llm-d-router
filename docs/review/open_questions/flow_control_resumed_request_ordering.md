---
type: Open Question
title: "Resumed-request trust boundary and eviction-count capping in Flow Control"
description: "Framework-level resumed-before-fresh queue ordering settled in PR #5162; remaining open questions cover the resumption signal trust boundary in admission/Coordinator and eviction-count tracking and capping."
tags: ["project-direction", "flow-control", "eviction"]
status: draft
sources:
  - { id: "issue-5125-ic-7576081011", resource: "https://github.com/llm-d/llm-d-router/issues/5125#issuecomment-7576081011", author: "human:PyExtreme", last_modified: "2026-12-10T05:26:15Z" }
  - { id: "issue-5125-ic-7577538081", resource: "https://github.com/llm-d/llm-d-router/issues/5125#issuecomment-7577538081", author: "human:sudoalok", last_modified: "2026-12-10T06:34:02Z" }
  - { id: "issue-5125-ic-7598246814", resource: "https://github.com/llm-d/llm-d-router/issues/5125#issuecomment-7598246814", author: "human:LukeAVanDrie", last_modified: "2026-12-10T19:43:06Z" }
  - { id: "pr-5162-rev-6341449613", resource: "https://github.com/llm-d/llm-d-router/pull/5162#pullrequestreview-6341449613", author: "human:liu-cong", last_modified: "2026-12-14T23:22:09Z" }
  - { id: "issue-5125-ic-7717367606", resource: "https://github.com/llm-d/llm-d-router/issues/5125#issuecomment-7717367606", author: "human:LukeAVanDrie", last_modified: "2026-12-14T23:25:50Z" }
  - { id: "issue-5125-ic-7742176655", resource: "https://github.com/llm-d/llm-d-router/issues/5125#issuecomment-7742176655", author: "human:LukeAVanDrie", last_modified: "2026-12-15T16:35:03Z" }
---

# Question

How Flow Control establishes a trusted resumption signal in `pkg/epp/requestcontrol/admission.go` / Coordinator and tracks or caps per-request eviction counts following framework-level resumed-before-fresh ordering in #5162.[^issue-5125-ic-7577538081][^issue-5125-ic-7598246814][^issue-5125-ic-7717367606]

# Context

Escalating priority objectives for retried requests risks reclamation evicting running background work below a blocked higher band.[^issue-5125-ic-7576081011] Merged PR #5162 settled the framework ordering half: `FlowControlRequest.Resumed()`, `priorityQueue` resumed-before-fresh ordering via `queue.NewOrderingPolicy` orthogonal to `OrderingPolicy` plugins, and three band-scoped resumed metrics.[^issue-5125-ic-7598246814][^pr-5162-rev-6341449613] In `pkg/epp/requestcontrol/admission.go`, `flowControlRequest.resumed` remains unset (`false`), leaving caller-trust plumbing and eviction-count capping open.[^issue-5125-ic-7717367606][^issue-5125-ic-7742176655]

# Positions

- **Position A**: Signal resumption via Coordinator-managed headers or async-worker headers stripped/authenticated at external ingress, with optional eviction-count tracking to prevent repeated eviction loops.[^issue-5125-ic-7576081011][^issue-5125-ic-7717367606]
- **Position B**: Derive resumption state exclusively from a validated internal/trusted attribute rather than trusting client-controlled HTTP headers, and enforce explicit eviction-count capping before setting `Resumed()` in `requestcontrol`.[^issue-5125-ic-7577538081][^issue-5125-ic-7598246814]

# Resolution criteria

Settle the resumption signal trust boundary in Coordinator/`requestcontrol` and eviction-count tracking/capping in #5125, then graduate this file to `decisions/`.

[^issue-5125-ic-7576081011]: [#5125](https://github.com/llm-d/llm-d-router/issues/5125#issuecomment-7576081011) (human:PyExtreme)
[^issue-5125-ic-7577538081]: [#5125](https://github.com/llm-d/llm-d-router/issues/5125#issuecomment-7577538081) (human:sudoalok)
[^issue-5125-ic-7598246814]: [#5125](https://github.com/llm-d/llm-d-router/issues/5125#issuecomment-7598246814) (human:LukeAVanDrie)
[^pr-5162-rev-6341449613]: [#5162](https://github.com/llm-d/llm-d-router/pull/5162#pullrequestreview-6341449613) (human:liu-cong)
[^issue-5125-ic-7717367606]: [#5125](https://github.com/llm-d/llm-d-router/issues/5125#issuecomment-7717367606) (human:LukeAVanDrie)
[^issue-5125-ic-7742176655]: [#5125](https://github.com/llm-d/llm-d-router/issues/5125#issuecomment-7742176655) (human:LukeAVanDrie)
