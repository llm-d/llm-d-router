---
type: Decision
title: "p2p-syncer v2 incremental replication and TTL expiry for dropped deletes"
description: "p2p-syncer v2 stays opt-in until recovery and B3 checks pass, uses marker-driven targeted repair without progress acks, and relies on per-value TTL expiry for queue-dropped Deletes rather than a v2 live-endpoint inventory."
tags: ["project-direction", "datalayer", "p2p"]
status: stable
verified: { by: "human:ahg-g", at: "2026-12-22T23:11:05Z" }
sources:
  - { id: "issue-5585-ic-7948385213", resource: "https://github.com/llm-d/llm-d-router/issues/5585#issuecomment-7948385213", author: "human:ahg-g", last_modified: "2026-12-22T11:08:47Z" }
  - { id: "issue-5822-ic-7971320129", resource: "https://github.com/llm-d/llm-d-router/issues/5822#issuecomment-7971320129", author: "human:ahg-g", last_modified: "2026-12-22T23:11:05Z" }
  - { id: "pr-5707", resource: "https://github.com/llm-d/llm-d-router/pull/5707", author: "human:sohom-cs", last_modified: "2026-12-22T22:26:20Z" }
  - { id: "pr-5849", resource: "https://github.com/llm-d/llm-d-router/pull/5849", author: "human:ahg-g", last_modified: "2026-12-22T18:11:17Z" }
---

# Context

`p2p-syncer` v1 resent full prefix windows every `refreshInterval`, saturating peer links at scale (#5585), while disconnected link queues that overflowed and dropped a `Delete` could replay older queued snapshots on reconnect (#5822).[^issue-5585-ic-7948385213][^issue-5822-ic-7971320129]

# Positions considered

- **Position A**: Flip `protocolVersion: v2` to default immediately, add separate per-frame progress acknowledgments, and introduce a `v2` live-endpoint inventory capability to prune values whose `Delete` frame was dropped by a full queue.[^issue-5585-ic-7948385213][^issue-5822-ic-7971320129]
- **Position B**: Keep `v2` opt-in (`default: v1`) until incremental B2/B3 and mixed-version/recovery tests pass targeting `< 5 MB/s` steady-state per directed link; use targeted `RepairRequest`s driven by periodic markers without separate progress acks; on reconnect drain queued non-delete snapshots while preserving pending `Delete`s; and rely on independent per-value `stateTTL` expiry for queue-dropped `Delete`s rather than a separate `v2` inventory.[^issue-5585-ic-7948385213][^issue-5822-ic-7971320129][^pr-5707][^pr-5849]

# Outcome

Position B. Issue #5822 closed after PR #5707 and B2b (#5849) landed: reconnecting streams drop obsolete queued non-delete frames while keeping valid `Delete`s, and values whose `Delete` was lost to queue overflow expire independently by TTL without heartbeat extension or a `v2` inventory.[^issue-5822-ic-7971320129][^pr-5707][^pr-5849]

[^issue-5585-ic-7948385213]: [#5585](https://github.com/llm-d/llm-d-router/issues/5585#issuecomment-7948385213) (human:ahg-g)
[^issue-5822-ic-7971320129]: [#5822](https://github.com/llm-d/llm-d-router/issues/5822#issuecomment-7971320129) (human:ahg-g)
[^pr-5707]: [#5707](https://github.com/llm-d/llm-d-router/pull/5707) (human:sohom-cs)
[^pr-5849]: [#5849](https://github.com/llm-d/llm-d-router/pull/5849) (human:ahg-g)
