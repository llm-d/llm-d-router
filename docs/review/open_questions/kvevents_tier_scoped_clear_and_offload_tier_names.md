---
type: Open Question
title: "Cross-engine KV-event tier-scoped AllBlocksCleared and offload medium mapping"
description: "Whether router AllBlocksCleared can safely scope by device tier while vLLM CPU offload resets emit no event, and whether kv-cache-evictor or the router normalizes SHARED_STORAGE vs STORAGE tier names."
tags: ["project-direction", "kvevents", "kvcache"]
status: draft
sources:
  - { id: "issue-5010-ic-7872704055", resource: "https://github.com/llm-d/llm-d-router/issues/5010#issuecomment-7872704055", author: "human:sohom-cs", last_modified: "2026-12-19T18:44:54Z" }
  - { id: "issue-5422-ic-7849993944", resource: "https://github.com/llm-d/llm-d-router/issues/5422#issuecomment-7849993944", author: "human:sohom-cs", last_modified: "2026-12-18T18:42:13Z" }
  - { id: "issue-5422-ic-7899809594", resource: "https://github.com/llm-d/llm-d-router/issues/5422#issuecomment-7899809594", author: "human:sohom-cs", last_modified: "2026-12-21T02:40:09Z" }
  - { id: "issue-5422-ic-7987440602", resource: "https://github.com/llm-d/llm-d-router/issues/5422#issuecomment-7987440602", author: "human:sohom-cs", last_modified: "2026-12-23T09:34:57Z" }
  - { id: "pr-5910", resource: "https://github.com/llm-d/llm-d-router/pull/5910", author: "human:sohom-cs", last_modified: "2026-12-25T06:23:46Z" }
---

# Question

How `pkg/kvevents` should handle tier-scoped `AllBlocksCleared` events and offload-tier medium mismatches across vLLM (`cpu/manager.py`, `fs` tier), `llmd_fs_backend`, and `kv-cache-evictor` (#5010, #5422).[^issue-5010-ic-7872704055][^issue-5422-ic-7987440602]

# Context

In #5010, source verification against vLLM showed `AllBlocksCleared` carries no medium: `reset_external=false` keeps CPU offload blocks while `pkg/kvevents/pool.go` clears all tiers, yet with `reset_external=true`, `vllm/v1/kv_offload/cpu/manager.py` clears the CPU tier with zero KV events, so scoping un-annotated `AllBlocksCleared` to GPU alone would retain stale CPU entries until vLLM emits scoped clears for every reset tier.[^issue-5010-ic-7872704055] PR #5910 merged optional tier-scoped `Index.Clear(ctx, podIdentifier, deviceTiers...)` and clears only the named tier when `AllBlocksCleared` specifies a `DeviceTier`, while leaving un-annotated `AllBlocksCleared` pod-wide.[^pr-5910] In #5422, `llmd_fs_backend` (`shared_storage`, final release 0.23) leaves `all_success` uncleared and counts full-queue drops as done, requiring router-side suppression of `BlockStored` while excluded; meanwhile vLLM's `fs` and object tiers report `STORAGE`, while `kv-cache-evictor` crawls vLLM's `fs` layout yet emits `BlockRemoved` as `SHARED_STORAGE`.[^issue-5422-ic-7849993944][^issue-5422-ic-7899809594]

# Positions

- **Position A**: Keep un-annotated `AllBlocksCleared` pod-wide until upstream vLLM emits scoped clears for both GPU and CPU (`reset_external=true`), and have `kv-cache-evictor` emit the engine's native medium (`STORAGE`) so the router maintains no source-to-tier mapping.[^issue-5010-ic-7872704055][^issue-5422-ic-7987440602]
- **Position B**: Pair router tier-scoped `Index.Clear` (#5910) with router-side evictor source-tier mapping so `SHARED_STORAGE` matches the endpoint's own `STORAGE` events.[^pr-5910][^issue-5422-ic-7899809594][^issue-5422-ic-7987440602]

# Resolution criteria

Decide upstream scoped CPU/GPU clear requirements in #5010 and whether `kv-cache-evictor` normalizes `SHARED_STORAGE` to `STORAGE` in #5422, then graduate settled parts to `decisions/`.

[^issue-5010-ic-7872704055]: [#5010](https://github.com/llm-d/llm-d-router/issues/5010#issuecomment-7872704055) (human:sohom-cs)
[^issue-5422-ic-7849993944]: [#5422](https://github.com/llm-d/llm-d-router/issues/5422#issuecomment-7849993944) (human:sohom-cs)
[^issue-5422-ic-7899809594]: [#5422](https://github.com/llm-d/llm-d-router/issues/5422#issuecomment-7899809594) (human:sohom-cs)
[^issue-5422-ic-7987440602]: [#5422](https://github.com/llm-d/llm-d-router/issues/5422#issuecomment-7987440602) (human:sohom-cs)
[^pr-5910]: [#5910](https://github.com/llm-d/llm-d-router/pull/5910) (human:sohom-cs)
