---
type: Open Question
title: "NIXL link-health receiver attribution poisoning and Stage-1 decode steering"
description: "Whether NIXL link-health protection stays a decode-only fallback in nixl-health-pd-decider or moves to per-pair engine failure attribution with prefill filtering and Stage-1 decode steering before graduating beyond Alpha."
tags: ["project-direction", "disaggregation", "health"]
status: draft
sources:
  - { id: "pr-4073-r4503553522", resource: "https://github.com/llm-d/llm-d-router/pull/4073#discussion_r4503553522", author: "human:liu-cong", last_modified: "2026-11-07T20:11:11Z" }
  - { id: "pr-4073-r4897412111", resource: "https://github.com/llm-d/llm-d-router/pull/4073#discussion_r4897412111", author: "human:satyamg1620", last_modified: "2026-12-12T06:55:40Z" }
---

# Question

How NIXL link-health protection should graduate beyond Alpha without receiver-side attribution poisoning collapsing cluster-wide disaggregation or overloading degraded decode pods with local prefill.[^pr-4073-r4503553522][^pr-4073-r4897412111]

# Context

Merged PR #4073 introduced `nixl-health-pd-decider` at Alpha (`pkg/epp/framework/plugins/scheduling/profilehandler/disagg/nixl_health_pd_decider.go`), monitoring decode-side `vllm:nixl_num_failed_transfers_total` (`NixlFailedTransfers`) and returning `false` from `deciderPlugin` to serve requests decode-only on the already-picked decode endpoint.[^pr-4073-r4503553522][^pr-4073-r4897412111] Because `vllm:nixl_num_failed_transfers_total` does not identify which prefill peer failed and the decider runs after `decodeProfile` picks the decode pod, one broken prefill pod can cause all decode pods to decline P/D while leaving the broken prefill pod active, and a degraded decode pod receives local prefill load instead of Stage 1 picking a healthy decode pod.[^pr-4073-r4503553522]

# Positions

- **Position A**: Keep `nixl-health-pd-decider` as an Alpha `deciderPlugin` fallback (following `kv-compat-pd-decider`) so unattributed link failures fall back to decode-only serving rather than failing open in `endpoint-health-filter` while one bad prefill pod causes all decode pods to look unhealthy.[^pr-4073-r4897412111]
- **Position B**: Decouple transport health from request disaggregation by adding per-pair engine failure attribution (failed transfers labeled by remote engine ID), a prefill-profile `Filter` on `PeerEndpointAttributeKey` (analogous to `kv-compat-filter`), and decode-stage scoring or filtering so Stage 1 steers away from degraded decode pods.[^pr-4073-r4503553522][^pr-4073-r4897412111]

# Resolution criteria

Decide whether `nixl-health-pd-decider` requires per-pair engine attribution, prefill-profile pairwise filtering, and decode-stage steering before promoting out of Alpha, then graduate this file to `decisions/`.

[^pr-4073-r4503553522]: [#4073](https://github.com/llm-d/llm-d-router/pull/4073#discussion_r4503553522) (human:liu-cong)
[^pr-4073-r4897412111]: [#4073](https://github.com/llm-d/llm-d-router/pull/4073#discussion_r4897412111) (human:satyamg1620)
