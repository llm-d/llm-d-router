---
type: Decision
title: "Per-endpoint utilization limits in utilization-detector over endpoint-attribute-filter"
description: "utilization-detector resolves per-endpoint queue-depth and KV-cache limits from endpoint attributes for both Filter and Saturation instead of pivoting to endpoint-attribute-filter."
tags: ["project-direction", "scheduling", "flow-control"]
status: stable
verified: { by: "human:liu-cong", at: "2026-12-30T01:25:15Z" }
sources:
  - { id: "issue-4167-ic-7562197757", resource: "https://github.com/llm-d/llm-d-router/issues/4167#issuecomment-7562197757", author: "human:liu-cong", last_modified: "2026-12-09T18:51:33Z" }
  - { id: "issue-4167-ic-8206046572", resource: "https://github.com/llm-d/llm-d-router/issues/4167#issuecomment-8206046572", author: "human:liu-cong", last_modified: "2026-12-30T01:25:15Z" }
---

# Context

Utilization-based scheduling checks are consolidating onto `endpoint-attribute-filter` and `endpoint-attribute-scorer` (#2275, #2059, #3628).[^issue-4167-ic-7562197757] `endpoint-attribute-filter` implements only `scheduling.Filter` and compares a `ScalarMetricValue` attribute only against a static float `value`, whereas `utilization-detector` implements both `scheduling.Filter` and `flowcontrol.SaturationDetector` (`Saturation()`).[^issue-4167-ic-7562197757]

# Positions considered

- **Position A**: Extend `endpoint-attribute-filter` for attribute-vs-attribute threshold comparison (with static fallback, `0` as no limit, optional headroom multiplier, and `InFlightLoad`/`DeferredQueueSize`-adjusted queue depth exposed as a scalar attribute) when scheduling filtering is the target or `utilization-detector`'s auto-injected `Filter` role is decoupled (#4646, #5072).[^issue-4167-ic-7562197757]
- **Position B**: Add per-endpoint overrides inside `utilization-detector` so `Filter` and `Saturation()` resolve one consistent limit per endpoint during rollouts and on heterogeneous pools.[^issue-4167-ic-7562197757][^issue-4167-ic-8206046572]

# Outcome

Position B (settled `2026-12-30` on `#4167`, withdrawing the `endpoint-attribute-filter` pivot).[^issue-4167-ic-8206046572] `utilization-detector` resolves per-endpoint queue-depth and KV-cache limits from optional `Consumes()` attributes (falling back to static thresholds and built-in defaults; `0` is treated as invalid rather than unlimited, and KV limits validate to `(0, 1]`) so `Filter` and `Saturation()` share one per-endpoint limit, matching `concurrency-detector`. Generic attribute-vs-attribute comparison in `endpoint-attribute-filter` stays a separate issue.[^issue-4167-ic-8206046572]

[^issue-4167-ic-7562197757]: [#4167](https://github.com/llm-d/llm-d-router/issues/4167#issuecomment-7562197757) (human:liu-cong)
[^issue-4167-ic-8206046572]: [#4167](https://github.com/llm-d/llm-d-router/issues/4167#issuecomment-8206046572) (human:liu-cong)
