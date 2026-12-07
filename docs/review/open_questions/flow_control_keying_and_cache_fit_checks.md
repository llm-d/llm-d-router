---
type: Open Question
title: "Flow Control keying, capacity fit checks, and P/D cache provenance"
description: "How Flow Control and SessionStateRegistry key queues and session records, enforce cache-aware capacity fit checks, and track Seam D cached-token provenance on P/D transfer paths."
tags: ["project-direction", "flow-control", "session-state"]
status: draft
sources:
  - { id: "issue-4021-ic-6667523179", resource: "https://github.com/llm-d/llm-d-router/issues/4021#issuecomment-6667523179", author: "human:LukeAVanDrie", last_modified: "2026-11-05T19:41:47Z" }
  - { id: "issue-4021-ic-6671746771", resource: "https://github.com/llm-d/llm-d-router/issues/4021#issuecomment-6671746771", author: "human:liu-cong", last_modified: "2026-11-05T22:59:15Z" }
  - { id: "issue-4021-ic-7445569501", resource: "https://github.com/llm-d/llm-d-router/issues/4021#issuecomment-7445569501", author: "human:timurista", last_modified: "2026-12-05T21:20:55Z" }
  - { id: "pr-4161-rev-5949622134", resource: "https://github.com/llm-d/llm-d-router/pull/4161#pullrequestreview-5949622134", author: "human:LukeAVanDrie", last_modified: "2026-11-18T18:09:45Z" }
---

# Question

How Flow Control and `SessionStateRegistry` key queues and session records (`(TenantID, ProgramID)` versus leaf session/thread ID), enforce cache-aware overload protection (admission cold-miss shedding versus a core capacity fit check plus intra-tenant fairness), and establish Seam D cached-token provenance on P/D transfer paths.[^issue-4021-ic-6667523179][^issue-4021-ic-6671746771][^issue-4021-ic-7445569501][^pr-4161-rev-5949622134]

# Context

Issue #4021 coordinates cross-pillar Flow Control contracts across agent lineage, session state, fairness policies, and cache-aware admission, while PR #4161 surfaced how cold-miss dispatch gating interacts with fairness policies and core capacity checks. On P/D paths, decode usage fallback (#4637) can report an entire prompt as cached after KV transfer even when prefill computed it cold, requiring explicit cache provenance before weighted fair share credits cached tokens against provisional dispatch charges.[^issue-4021-ic-7445569501][^pr-4161-rev-5949622134]

# Positions

- **Position A**: Key `FlowKey.ID` and `SessionStateRegistry` on `(TenantID, ProgramID)` while keeping `agent-lineage` (`DerivedRootKey`) separate from `agent-identity` (`AgentIdentityKey`), and handle cache-aware overload protection at admission or via per-class dispatch gates.[^issue-4021-ic-6667523179][^pr-4161-rev-5949622134]
- **Position B**: Keep leaf session/thread ID as the base key in `SessionStateRegistry` (attaching optional tenant/program metadata for joins) so KV-footprint and prefix-cache accounting remain accurate per sub-agent thread; place one side-effect-free endpoint capacity fit check in Flow Control core supplied by `SaturationDetector` while scoping warm-vs-cold preference inside intra-tenant fairness; and require Seam D cache provenance so decoded KV-transfer prompts without prefill usage are not credited as cache hits.[^issue-4021-ic-6671746771][^issue-4021-ic-7445569501][^pr-4161-rev-5949622134]

# Resolution criteria

Resolve the Seam A keying contract, core capacity fit-check boundary, and Seam D P/D cache provenance contract in #4021, then graduate settled parts to `decisions/`.

[^issue-4021-ic-6667523179]: [#4021](https://github.com/llm-d/llm-d-router/issues/4021#issuecomment-6667523179) (human:LukeAVanDrie)
[^issue-4021-ic-6671746771]: [#4021](https://github.com/llm-d/llm-d-router/issues/4021#issuecomment-6671746771) (human:liu-cong)
[^issue-4021-ic-7445569501]: [#4021](https://github.com/llm-d/llm-d-router/issues/4021#issuecomment-7445569501) (human:timurista)
[^pr-4161-rev-5949622134]: [#4161](https://github.com/llm-d/llm-d-router/pull/4161#pullrequestreview-5949622134) (human:LukeAVanDrie)
