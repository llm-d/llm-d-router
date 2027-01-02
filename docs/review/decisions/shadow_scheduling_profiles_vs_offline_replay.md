---
type: Decision
title: "Offline doctor replay first with in-process shadow scheduling profiles on hold"
description: "Evaluate candidate scheduling configs via offline doctor replay (#5135 merged 2026-12-24) before considering in-process shadowProfiles, keeping PR #5199 on hold and apix/config/v1 unchanged."
tags: ["project-direction", "scheduling", "configuration-helm-and-compatibility"]
status: stable
verified: { by: "human:ahg-g", at: "2027-01-02T08:56:01Z" }
sources:
  - { id: "pr-5199-rev-6424505143", resource: "https://github.com/llm-d/llm-d-router/pull/5199#pullrequestreview-6424505143", author: "human:ahg-g", last_modified: "2026-12-19T15:27:29Z" }
  - { id: "pr-5135", resource: "https://github.com/llm-d/llm-d-router/pull/5135", author: "human:sohom-cs", last_modified: "2026-12-24T03:25:10Z" }
  - { id: "issue-5198-ic-8303190637", resource: "https://github.com/llm-d/llm-d-router/issues/5198#issuecomment-8303190637", author: "human:ahg-g", last_modified: "2027-01-02T08:56:01Z" }
---

# Context

RFC #5198 and PR #5199 proposed running sampled candidate `SchedulingProfile`s read-only alongside the live primary profile (`shadowProfiles`), while PR #5135 (merged `2026-12-24`) captures scheduling decisions for offline `doctor` analysis and replay.[^pr-5199-rev-6424505143][^pr-5135] Review on #5199 put Slice 1 on hold pending settlement of the overlap with capture/offline replay (#5135, #2326, #5277) and live canary splits (`HTTPRoute` / #5430), plus strict shadow isolation (mutating filters such as `prefix-cache-affinity-filter`, unshared `DataProducer` dependencies, unsampled traces, and `headerTrigger` sanitization).[^pr-5199-rev-6424505143]

# Positions considered

- **Position A**: Ship read-only in-process `shadowProfiles` behind a default-off `FeatureGate` (with `fwkrh`/producer isolation, unsampled trace context, and minimal metrics/hot-reload) for evaluating unseen filter/scorer compositions live before capture-replay v2 lands.[^pr-5199-rev-6424505143]
- **Position B**: Rely on request capture plus offline `doctor replay` (#5135, #2326, #5277) first and keep `shadowProfiles` (PR #5199) on hold with no `apix/config/v1` additions.[^pr-5199-rev-6424505143][^issue-5198-ic-8303190637]

# Outcome

Position B (settled `2027-01-02` on RFC `#5198`).[^issue-5198-ic-8303190637] Land `doctor replay` first (requiring #5913, recording latency predictions, topology, and the peer endpoint, listing new `DataKey` methods on `pkg/epp/framework/interface/plugin/datakey.go`, and testing live-config replay with `max-score-picker`), and keep PR #5199 (`shadowProfiles`) on hold without adding fields to `apix/config/v1`. Revisit `shadowProfiles` only if operators need multi-day observation beyond the 50 MiB (~1,000-decision) capture cap or plugins that offline replay cannot run.[^issue-5198-ic-8303190637]

[^pr-5199-rev-6424505143]: [#5199](https://github.com/llm-d/llm-d-router/pull/5199#pullrequestreview-6424505143) (human:ahg-g)
[^pr-5135]: [#5135](https://github.com/llm-d/llm-d-router/pull/5135) (human:sohom-cs)
[^issue-5198-ic-8303190637]: [#5198](https://github.com/llm-d/llm-d-router/issues/5198#issuecomment-8303190637) (human:ahg-g)
