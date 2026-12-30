---
type: Decision
title: "Drop endpoint subsetting under N+2 deprecation over flow-control subset gating"
description: "Endpoint subsetting (x-gateway-destination-endpoint-subset) is deprecated and removed on the N+2 schedule rather than adding per-request candidate-subset saturation gating to flow control."
tags: ["project-direction", "flow-control", "configuration-helm-and-compatibility"]
status: stable
sources:
  - { id: "issue-3077-ic-6910798140", resource: "https://github.com/llm-d/llm-d-router/issues/3077#issuecomment-6910798140", author: "human:elevran", last_modified: "2026-11-16T08:01:29Z" }
  - { id: "issue-3077-ic-7272450649", resource: "https://github.com/llm-d/llm-d-router/issues/3077#issuecomment-7272450649", author: "human:elevran", last_modified: "2026-11-30T08:04:26Z" }
---

# Context

Flow control computes one pool-wide saturation value per priority band in `Locate(ctx, nil)` before selecting a queued request, so per-request `x-gateway-destination-endpoint-subset` metadata is ignored during flow-control saturation gating.[^issue-3077-ic-6910798140][^issue-3077-ic-7272450649]

Related rule: [N+2 deprecation for shipped surfaces and zero shims for unshipped surfaces](../rules/governance_and_compatibility_policy.md#n2-deprecation-for-shipped-surfaces-and-zero-shims-for-unshipped-surfaces).

# Positions considered

- **Position A**: Extend flow control saturation gating to evaluate per-request candidate subsets before dispatching queued requests.[^issue-3077-ic-7272450649]
- **Position B**: Deprecate and remove endpoint subsetting support under the N+2 deprecation schedule rather than complicating flow-control band gating.[^issue-3077-ic-6910798140][^issue-3077-ic-7272450649]

# Outcome

Position B. Issue #3077 was closed to drop endpoint subsetting support under the N+2 deprecation cycle, starting with deprecation log warnings when `x-gateway-destination-endpoint-subset` is used.[^issue-3077-ic-7272450649] Flow control reduces the pool to a single per-band saturation gate, leaving no clean boundary for per-request candidate subsets, and subsetting mainly worked around gaps in specific proxies.

[^issue-3077-ic-6910798140]: [#3077](https://github.com/llm-d/llm-d-router/issues/3077#issuecomment-6910798140) (human:elevran)
[^issue-3077-ic-7272450649]: [#3077](https://github.com/llm-d/llm-d-router/issues/3077#issuecomment-7272450649) (human:elevran)
