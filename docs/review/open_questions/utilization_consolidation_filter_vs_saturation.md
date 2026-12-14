---
type: Open Question
title: "Consolidating utilization thresholds onto endpoint-attribute-filter vs utilization-detector Saturation"
description: "Whether per-endpoint dynamic queue-depth and KV-cache thresholds consolidate onto generic endpoint-attribute-filter or also require per-endpoint limits in flow-control SaturationDetector."
tags: ["project-direction", "scheduling", "flow-control"]
status: draft
sources:
  - { id: "issue-4167-ic-7562197757", resource: "https://github.com/llm-d/llm-d-router/issues/4167#issuecomment-7562197757", author: "human:liu-cong", last_modified: "2026-12-09T18:51:33Z" }
---

# Question

How to support per-endpoint dynamic queue-depth and KV-cache thresholds without duplicating threshold plumbing in `utilization-detector` while consolidating utilization checks onto `endpoint-attribute-filter`.[^issue-4167-ic-7562197757]

# Context

Utilization-based scheduling checks are consolidating onto `endpoint-attribute-filter` and `endpoint-attribute-scorer` (#2275, #2059, #3628).[^issue-4167-ic-7562197757] Today `endpoint-attribute-filter` implements only `scheduling.Filter` and its `threshold` algorithm compares a `ScalarMetricValue` attribute only against a static float `value`, whereas `utilization-detector` implements both `scheduling.Filter` and `flowcontrol.SaturationDetector` (`Saturation()`).[^issue-4167-ic-7562197757]

# Positions

- **Position A**: Extend `endpoint-attribute-filter` for attribute-vs-attribute threshold comparison (with static fallback, `0` as no limit, optional headroom multiplier, and `InFlightLoad`/`DeferredQueueSize`-adjusted queue depth exposed as a scalar attribute) when scheduling filtering is the target or `utilization-detector`'s auto-injected `Filter` role is decoupled (#4646, #5072).[^issue-4167-ic-7562197757]
- **Position B**: If flow-control backpressure (`Saturation()`) also needs per-endpoint limits during rollouts or on heterogeneous pools, build a generic attribute-based `SaturationDetector` or add per-endpoint overrides to `utilization-detector`.[^issue-4167-ic-7562197757]

# Resolution criteria

Decide whether per-endpoint dynamic limits target scheduling `Filter` alone via `endpoint-attribute-filter` or also require `SaturationDetector` support, then graduate this file to `decisions/`.

[^issue-4167-ic-7562197757]: [#4167](https://github.com/llm-d/llm-d-router/issues/4167#issuecomment-7562197757) (human:liu-cong)
