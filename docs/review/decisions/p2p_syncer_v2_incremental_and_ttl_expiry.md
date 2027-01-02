---
type: Decision
title: "p2p-syncer v2 rollout and expiry of values after dropped deletes"
description: "p2p-syncer v2 remains opt-in (v1 default) while Track 3 beta work (#5568) proceeds after RFC #5585 closed. Each peer value expires independently if a queue drops its delete."
tags: ["project-direction", "datalayer", "p2p"]
status: stable
verified: { by: "human:ahg-g", at: "2026-12-22T23:11:05Z" }
sources:
  - { id: "issue-5585-ic-7948385213", resource: "https://github.com/llm-d/llm-d-router/issues/5585#issuecomment-7948385213", author: "human:ahg-g", last_modified: "2026-12-22T11:08:47Z" }
  - { id: "issue-5822-ic-7971320129", resource: "https://github.com/llm-d/llm-d-router/issues/5822#issuecomment-7971320129", author: "human:ahg-g", last_modified: "2026-12-22T23:11:05Z" }
  - { id: "pr-5707", resource: "https://github.com/llm-d/llm-d-router/pull/5707", author: "human:sohom-cs", last_modified: "2026-12-22T22:26:20Z" }
  - { id: "pr-5849", resource: "https://github.com/llm-d/llm-d-router/pull/5849", author: "human:ahg-g", last_modified: "2026-12-22T18:11:17Z" }
  - { id: "pr-6219", resource: "https://github.com/llm-d/llm-d-router/pull/6219", author: "human:yyywah", last_modified: "2026-12-28T06:15:08Z" }
  - { id: "issue-5585", resource: "https://github.com/llm-d/llm-d-router/issues/5585", author: "human:ahg-g", last_modified: "2026-12-28T13:00:14Z" }
  - { id: "issue-5568", resource: "https://github.com/llm-d/llm-d-router/issues/5568", author: "human:ahg-g", last_modified: "2027-01-02T08:12:30Z" }
---

# Context

Sending full prefix windows every `refreshInterval` consumes bandwidth even when few entries change. A disconnected peer also risks receiving stale snapshots if a full queue drops a `Delete`.[^issue-5585-ic-7948385213][^issue-5822-ic-7971320129]

# Positions considered

- **Position A**: Make `v2` the default immediately. Acknowledge each frame and maintain a live-endpoint inventory to prune values after missed deletes.[^issue-5585-ic-7948385213][^issue-5822-ic-7971320129]
- **Position B**: Keep `v1` as the default while validating incremental replication. Use periodic markers to trigger targeted `RepairRequest` messages without separate progress acknowledgments. Let each value expire independently after a missed delete.[^issue-5585-ic-7948385213][^issue-5822-ic-7971320129][^pr-5849]

# Outcome

Position B. RFC `#5585` closed completed on `2026-12-28` after `#6219` met its six acceptance criteria, while `v2` remains opt-in (`v1` is still the default in [parseProtocolVersion](../../../pkg/epp/framework/plugins/datalayer/cross_plugin/p2p/v2_transport.go#L100-L103)) as remaining beta hardening proceeds in `#5568`.[^issue-5585-ic-7948385213][^issue-5585][^pr-6219][^issue-5568] The steady-state bandwidth target is under 5 MB/s per directed link.[^issue-5585-ic-7948385213]

On reconnect, [syncLink](../../../pkg/epp/framework/plugins/datalayer/cross_plugin/p2p/p2p_syncer.go#L2024-L2129) discards queued non-delete frames, keeps pending `Delete` frames and sends current state.[^pr-5707] If the queue dropped a `Delete`, the peer retains its copy until that value's TTL expires. A generic heartbeat cannot extend that TTL, so `v2` needs no separate inventory.[^issue-5822-ic-7971320129]

[^issue-5585-ic-7948385213]: [#5585](https://github.com/llm-d/llm-d-router/issues/5585#issuecomment-7948385213) (human:ahg-g)
[^issue-5822-ic-7971320129]: [#5822](https://github.com/llm-d/llm-d-router/issues/5822#issuecomment-7971320129) (human:ahg-g)
[^pr-5707]: [#5707](https://github.com/llm-d/llm-d-router/pull/5707) (human:sohom-cs)
[^pr-5849]: [#5849](https://github.com/llm-d/llm-d-router/pull/5849) (human:ahg-g)
[^pr-6219]: [#6219](https://github.com/llm-d/llm-d-router/pull/6219) (human:yyywah)
[^issue-5585]: [#5585](https://github.com/llm-d/llm-d-router/issues/5585) (human:ahg-g)
[^issue-5568]: [#5568](https://github.com/llm-d/llm-d-router/issues/5568) (human:ahg-g)
