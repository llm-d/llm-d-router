---
type: Open Question
title: "In-process shadow scheduling profiles vs offline capture-replay and live canary splits"
description: "Whether live routing evaluation uses in-process shadow scheduling profiles (shadowProfiles) vs offline request capture/replay (#5135, #2326, #5277) and live HTTPRoute/#5430 canaries, and minimal FeatureGate-guarded apix/config/v1 surface."
tags: ["project-direction", "scheduling", "configuration-helm-and-compatibility"]
status: draft
sources:
  - { id: "pr-5199-rev-6424505143", resource: "https://github.com/llm-d/llm-d-router/pull/5199#pullrequestreview-6424505143", author: "human:ahg-g", last_modified: "2026-12-19T15:27:29Z" }
---

# Question

Whether EPP should add in-process shadow scheduling profile evaluation (`shadowProfiles`) as a primary evaluation mechanism relative to request capture and offline counterfactual replay (#5135, #2326, #5277) and live canary traffic splits (Gateway `HTTPRoute` or #5430), and what minimal `apix/config/v1` surface (behind a default-off `FeatureGate`, with or without `headerTrigger`) should ship first.[^pr-5199-rev-6424505143]

# Context

RFC #5198 and PR #5199 propose running sampled candidate `SchedulingProfile`s read-only alongside the live primary profile. Review on #5199 put Slice 1 on hold until RFC #5198 settles the architectural overlap with capture/offline replay (which already handles filter-drain and scorer-weight checks without live request-path overhead or side-effect risks) and live canaries (needed for closed-loop TTFT and hit-rate measurement), as well as strict isolation requirements (rejecting shadow-only plugins with `fwkrh` hooks or unshared `DataProducer` dependencies, unsampled trace `SpanContext`, and `headerTrigger` sanitization).[^pr-5199-rev-6424505143]

# Positions

- **Position A**: Ship read-only in-process `shadowProfiles` behind a default-off `FeatureGate` (with `fwkrh`/producer isolation, unsampled trace context, and minimal metrics/hot-reload) for evaluating unseen filter/scorer compositions live before capture-replay v2 lands.[^pr-5199-rev-6424505143]
- **Position B**: Rely on request capture plus offline counterfactual replay (#5135, #2326, #5277) for filter/weight evaluation and live canary splits (`HTTPRoute` / #5430) for closed-loop TTFT and prefix-cache hit-rate measurement, deferring `shadowProfiles` from `apix/config/v1`.[^pr-5199-rev-6424505143]

# Resolution criteria

Settle mechanism preference and minimal `apix/config/v1` surface on RFC #5198 before merging PR #5199, then graduate this file to `decisions/`.

[^pr-5199-rev-6424505143]: [#5199](https://github.com/llm-d/llm-d-router/pull/5199#pullrequestreview-6424505143) (human:ahg-g)
