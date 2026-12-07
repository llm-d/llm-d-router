---
type: Open Question
title: "Prefix-cache affinity decode hotspot release formula"
description: "Whether prefix-cache-affinity-filter graduates its default ttftEstimate: full hotspot release formula and how load_override bounds spillover and excludes sticky pods when Flow Control is off."
tags: ["performance-on-the-request-path", "prefix-cache", "unr-09"]
status: draft
sources:
  - { id: "pr-3278-ic-6229715180", resource: "https://github.com/llm-d/llm-d-router/pull/3278#issuecomment-6229715180", author: "human:kaushikmitr", last_modified: "2026-10-17T04:37:49Z" }
  - { id: "pr-3421-ic-6233960957", resource: "https://github.com/llm-d/llm-d-router/pull/3421#issuecomment-6233960957", author: "human:kaushikmitr", last_modified: "2026-10-17T12:37:26Z" }
  - { id: "issue-3422-ic-6545951468", resource: "https://github.com/llm-d/llm-d-router/issues/3422#issuecomment-6545951468", author: "human:kaushikmitr", last_modified: "2026-10-31T16:17:06Z" }
  - { id: "pr-4971-rev-6201674577", resource: "https://github.com/llm-d/llm-d-router/pull/4971#pullrequestreview-6201674577", author: "human:ahg-g", last_modified: "2026-12-05T08:23:47Z" }
  - { id: "issue-4042-ic-7486000402", resource: "https://github.com/llm-d/llm-d-router/issues/4042#issuecomment-7486000402", author: "human:ahg-g", last_modified: "2026-12-07T14:57:34Z" }
---

# Question

Whether `prefix-cache-affinity-filter` graduates `ttftEstimate: full` as the settled default after 8xH200 validation and code-owner sign-off, and whether priced `load_override` also needs bounded spillover (`maxSpillEndpoints`) or sticky-pod exclusion when Flow Control is off.[^pr-3278-ic-6229715180][^pr-3421-ic-6233960957][^pr-4971-rev-6201674577][^issue-4042-ic-7486000402]

# Context

Surfaced in conflict audit `UNR-09`. Queue-term TTFT hotspot release with slot-bound and KV-bound guards (#3421, #3422), full uncached prefill pricing (#3514), and flipping `DefaultConfig.TTFTEstimate` to `full` with `backlog` retained as an opt-out (#4971) have merged on `main`.[^issue-3422-ic-6545951468][^pr-4971-rev-6201674577] Formal graduation to `decisions/` remains open in #4042 pending 8xH200 benchmark validation and code-owner review, alongside two unresolved cascade-mitigation questions: whether bounded `load_override` spillover (`#4275`, `maxSpillEndpoints`) is still needed when Flow Control is off, and omitting `sticky` from priced `load_override` once per-profile `injectSaturationFilter: false` decouples the post-affinity `utilization-detector` filter.[^pr-4971-rev-6201674577][^issue-4042-ic-7486000402]

# Positions

- **Position A**: Rely on `ttftEstimate: full` (with `backlog` opt-out) and Flow Control without adding bounded spillover complexity if 8xH200 runs confirm cascades stay bounded, tracking sticky exclusion separately once `injectSaturationFilter: false` lands.[^pr-3278-ic-6229715180][^pr-4971-rev-6201674577][^issue-4042-ic-7486000402]
- **Position B**: Keep queue-wait and active prefill pricing plus bounded `load_override` spillover (`#4275`, `maxSpillEndpoints`) if legitimate hotspot bursts still scatter across cold pods when Flow Control is disabled.[^pr-3421-ic-6233960957][^issue-4042-ic-7486000402]

# Resolution criteria

Graduate this file to `decisions/` once the 8xH200 suite evaluates `ttftEstimate: full` under Flow Control OFF and localized-hotspot scenarios in #4042, code owner `kaushikmitr` signs off, and the disposition of #4275 and sticky exclusion on priced `load_override` is recorded.

[^pr-3278-ic-6229715180]: [#3278](https://github.com/llm-d/llm-d-router/pull/3278#issuecomment-6229715180) (human:kaushikmitr)
[^pr-3421-ic-6233960957]: [#3421](https://github.com/llm-d/llm-d-router/pull/3421#issuecomment-6233960957) (human:kaushikmitr)
[^issue-3422-ic-6545951468]: [#3422](https://github.com/llm-d/llm-d-router/issues/3422#issuecomment-6545951468) (human:kaushikmitr)
[^pr-4971-rev-6201674577]: [#4971](https://github.com/llm-d/llm-d-router/pull/4971#pullrequestreview-6201674577) (human:ahg-g)
[^issue-4042-ic-7486000402]: [#4042](https://github.com/llm-d/llm-d-router/issues/4042#issuecomment-7486000402) (human:ahg-g)
