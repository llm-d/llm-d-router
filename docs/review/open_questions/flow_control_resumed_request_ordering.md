---
type: Open Question
title: "Framework-level resumed-request ordering vs OrderingPolicy plugins and eviction tracking"
description: "How Flow Control prioritizes retried or resumed evicted requests at the framework ordering level orthogonal to OrderingPolicy plugins, tracks and caps eviction counts, and validates resumption state."
tags: ["project-direction", "flow-control", "eviction"]
status: draft
sources:
  - { id: "issue-5125-ic-7576081011", resource: "https://github.com/llm-d/llm-d-router/issues/5125#issuecomment-7576081011", author: "human:PyExtreme", last_modified: "2026-12-10T05:26:15Z" }
  - { id: "issue-5125-ic-7577538081", resource: "https://github.com/llm-d/llm-d-router/issues/5125#issuecomment-7577538081", author: "human:sudoalok", last_modified: "2026-12-10T06:34:02Z" }
  - { id: "issue-5125-ic-7598246814", resource: "https://github.com/llm-d/llm-d-router/issues/5125#issuecomment-7598246814", author: "human:LukeAVanDrie", last_modified: "2026-12-10T19:43:06Z" }
---

# Question

How Flow Control prioritizes retried or resumed evicted requests ahead of fresh requests in the same priority band, how eviction counts are tracked and capped, and whether resumption state comes from a validated request attribute rather than a raw client header.[^issue-5125-ic-7576081011][^issue-5125-ic-7577538081][^issue-5125-ic-7598246814]

# Context

Escalating priority objectives for retried requests risks reclamation evicting running background work below a blocked higher band.[^issue-5125-ic-7576081011] Issue #5125 evaluates ordering resumed requests ahead of fresh requests within the same band instead.[^issue-5125-ic-7576081011][^issue-5125-ic-7598246814]

# Positions

- **Position A**: Implement an Alpha `resumed-first-ordering-policy` `OrderingPolicy` plugin reading `x-llm-d-request-resumed` (within the limits of the band's `FairnessPolicy`, such as per-flow ordering under round-robin or weighted fair share).[^issue-5125-ic-7576081011]
- **Position B**: Handle resumed-request prioritization as a Flow Control framework ordering change orthogonal to `OrderingPolicy` implementations, using a validated request attribute rather than trusting client-controlled headers directly, with eviction-count tracking and capping still open.[^issue-5125-ic-7577538081][^issue-5125-ic-7598246814]

# Resolution criteria

Settle the framework-level ordering design, eviction-count tracking and capping, and resumption signal trust boundary in #5125, then graduate this file to `decisions/`.

[^issue-5125-ic-7576081011]: [#5125](https://github.com/llm-d/llm-d-router/issues/5125#issuecomment-7576081011) (human:PyExtreme)
[^issue-5125-ic-7577538081]: [#5125](https://github.com/llm-d/llm-d-router/issues/5125#issuecomment-7577538081) (human:sudoalok)
[^issue-5125-ic-7598246814]: [#5125](https://github.com/llm-d/llm-d-router/issues/5125#issuecomment-7598246814) (human:LukeAVanDrie)
