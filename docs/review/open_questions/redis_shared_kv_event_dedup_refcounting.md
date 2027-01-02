---
type: Open Question
title: "Shared RedisIndex KV-event deduplication and reference counting across EPP replicas"
description: "How multi-replica EPP deployments coordinate KV-event reference counts and removal handling on a shared RedisIndex without naive HINCRBY double-counting or leaked keys."
tags: ["project-direction", "kvcache", "kvevents", "ha"]
status: draft
sources:
  - { id: "pr-5420-r4977697204", resource: "https://github.com/llm-d/llm-d-router/pull/5420#discussion_r4977697204", author: "human:ahg-g", last_modified: "2026-12-18T13:00:26Z" }
  - { id: "pr-5420-r4977697209", resource: "https://github.com/llm-d/llm-d-router/pull/5420#discussion_r4977697209", author: "human:ahg-g", last_modified: "2026-12-18T13:00:26Z" }
---

# Question

How multi-replica EPP deployments sharing a `RedisIndex` coordinate KV-event deduplication reference counts (`#5338`) when replicas restart, join mid-stream, or miss `BlockStored` frames.[^pr-5420-r4977697204][^pr-5420-r4977697209]

# Context

`eventDedupFilter` holds per-replica in-memory reference counts and passes unknown `BlockRemoved` hashes through defensively.[^pr-5420-r4977697204] Because `RedisIndex` sets no TTL on request or `engine:<hash>` keys and `EnsureSubscriber` skips reset without `kvEventsSourceRef` or `snapshotSocketPort`, suppressing unknown removals in memory leaks Redis entries permanently after restarts, rolling upgrades, or failed `anchoredStore` writes.[^pr-5420-r4977697204] Meanwhile, a replica joining between duplicate `BlockStored` events observes count `1` and evicts the block on the first `BlockRemoved`.[^pr-5420-r4977697209]

# Positions

- **Position A**: Keep unknown-removal pass-through in `eventDedupFilter` and coordinate shared reference counts in Redis via Lua updates deduplicated by `(podIdentifier, publisherID, sequence)` rather than naive `HINCRBY` across independently subscribed replicas.[^pr-5420-r4977697204][^pr-5420-r4977697209]
- **Position B**: Use single-writer KV-event ingestion for shared `RedisIndex` deployments so one authoritative writer tracks and applies reference-counted stores and removals.[^pr-5420-r4977697209]

# Resolution criteria

Decide between sequence-deduplicated Redis Lua reference counting and single-writer ingestion for `#5338`, then graduate this file to `decisions/`.

[^pr-5420-r4977697204]: [#5420](https://github.com/llm-d/llm-d-router/pull/5420#discussion_r4977697204) (human:ahg-g)
[^pr-5420-r4977697209]: [#5420](https://github.com/llm-d/llm-d-router/pull/5420#discussion_r4977697209) (human:ahg-g)
