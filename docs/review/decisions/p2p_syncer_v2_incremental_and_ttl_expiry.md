---
type: Decision
title: "p2p-syncer v2 rollout and expiry of values after dropped deletes"
description: "p2p-syncer v2 stays opt-in until B2 is complete and mixed-version and recovery tests pass. Each peer value expires independently if a queue drops its delete."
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

Sending full prefix windows every `refreshInterval` consumes bandwidth even when few entries change. A disconnected peer also risks receiving stale snapshots if a full queue drops a `Delete`.[^issue-5585-ic-7948385213][^issue-5822-ic-7971320129]

# Positions considered

- **Position A**: Make `v2` the default immediately. Acknowledge each frame and maintain a live-endpoint inventory to prune values after missed deletes.[^issue-5585-ic-7948385213][^issue-5822-ic-7971320129]
- **Position B**: Keep `v1` as the default while validating incremental replication. Use periodic markers to trigger targeted `RepairRequest` messages without separate progress acknowledgments. Let each value expire independently after a missed delete.[^issue-5585-ic-7948385213][^issue-5822-ic-7971320129][^pr-5849]

# Outcome

Position B. Keep `v2` opt-in until B2 delivers the incremental sender and receiver and the mixed-version and recovery tests pass. The steady-state bandwidth target is under 5 MB/s per directed link.[^issue-5585-ic-7948385213]

On reconnect, [syncLink](../../../pkg/epp/framework/plugins/datalayer/cross_plugin/p2p/p2p_syncer.go#L1533-L1598) discards queued non-delete frames, keeps pending `Delete` frames and sends current state.[^pr-5707] If the queue dropped a `Delete`, the peer retains its copy until that value's TTL expires. A generic heartbeat cannot extend that TTL, so `v2` needs no separate inventory.[^issue-5822-ic-7971320129]

[^issue-5585-ic-7948385213]: [#5585](https://github.com/llm-d/llm-d-router/issues/5585#issuecomment-7948385213) (human:ahg-g)
[^issue-5822-ic-7971320129]: [#5822](https://github.com/llm-d/llm-d-router/issues/5822#issuecomment-7971320129) (human:ahg-g)
[^pr-5707]: [#5707](https://github.com/llm-d/llm-d-router/pull/5707) (human:sohom-cs)
[^pr-5849]: [#5849](https://github.com/llm-d/llm-d-router/pull/5849) (human:ahg-g)
