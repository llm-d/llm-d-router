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
  - { id: "issue-4042-ic-7562961730", resource: "https://github.com/llm-d/llm-d-router/issues/4042#issuecomment-7562961730", author: "human:cheng-hsiang-chiu", last_modified: "2026-12-09T19:20:10Z" }
  - { id: "issue-4042-ic-7577468842", resource: "https://github.com/llm-d/llm-d-router/issues/4042#issuecomment-7577468842", author: "human:ahg-g", last_modified: "2026-12-10T06:30:29Z" }
  - { id: "issue-4042-ic-7693744889", resource: "https://github.com/llm-d/llm-d-router/issues/4042#issuecomment-7693744889", author: "human:ahg-g", last_modified: "2026-12-14T09:25:49Z" }
---

# Question

Whether `prefix-cache-affinity-filter` graduates `ttftEstimate: full` as the settled default after 8xH200 validation and code-owner sign-off, and whether priced `load_override` also needs sticky-pod exclusion when Flow Control is off.[^pr-3278-ic-6229715180][^pr-3421-ic-6233960957][^pr-4971-rev-6201674577][^issue-4042-ic-7486000402]

# Context

Surfaced in conflict audit `UNR-09`. Queue-term TTFT hotspot release with slot-bound and KV-bound guards (#3421, #3422), full uncached prefill pricing (#3514), speculative prefix-cache abort release (#4780), flipping `DefaultConfig.TTFTEstimate` to `full` (#4971), and the cold-target congestion guard `maxColdKVCacheUsage: 0.85` (#5103) have merged on `main`.[^issue-3422-ic-6545951468][^pr-4971-rev-6201674577][^issue-4042-ic-7577468842]

In 8xTP=2 H200 verification for #4042, `ttftEstimate: full` plus #4780 and #5103 cut localized hotspot p99 TTFT 12.7x (99.99% completion; 100% without #4780), Flow Control ON plus `prefix-cache-aware-admitter` (#3465) prevented 4/8-pod outage cascades (0 timeouts, 0 overrides, 91.5% completed), and #5103 cut intra-outage `load_override` thrashing under Flow Control OFF by 94.2% to 97.0% without localized-hotspot regression.[^issue-4042-ic-7562961730][^issue-4042-ic-7577468842] Issue #4042 closed after agreeing to close #4275 (`maxSpillEndpoints`) and move Step 5 (`injectSaturationFilter: false`, `utilization-filter` staleness guard in #5268, and potential sticky exclusion on priced `load_override`) to #5267, while formal graduation to `decisions/` still awaits code-owner `kaushikmitr` sign-off.[^issue-4042-ic-7577468842][^issue-4042-ic-7693744889]

# Positions

- **Position A**: Rely on `ttftEstimate: full`, `maxColdKVCacheUsage: 0.85` (#5103), and Flow Control ON plus #3465 without bounded spillover heuristics (#4275 closed), tracking sticky exclusion separately under Step 5 (#5267) once `injectSaturationFilter: false` decouples `utilization-detector`.[^pr-3278-ic-6229715180][^pr-4971-rev-6201674577][^issue-4042-ic-7486000402][^issue-4042-ic-7577468842]
- **Position B**: Keep queue-wait and active prefill pricing plus bounded `load_override` spillover (`maxSpillEndpoints`) if legitimate hotspot bursts still scatter across cold pods when Flow Control is disabled.[^pr-3421-ic-6233960957][^issue-4042-ic-7486000402]

# Resolution criteria

Graduate this file to `decisions/` once code owner `kaushikmitr` signs off on the 8xH200 validation and #4275 disposition, and Step 5 (#5267) resolves sticky exclusion on priced `load_override`.

[^pr-3278-ic-6229715180]: [#3278](https://github.com/llm-d/llm-d-router/pull/3278#issuecomment-6229715180) (human:kaushikmitr)
[^pr-3421-ic-6233960957]: [#3421](https://github.com/llm-d/llm-d-router/pull/3421#issuecomment-6233960957) (human:kaushikmitr)
[^issue-3422-ic-6545951468]: [#3422](https://github.com/llm-d/llm-d-router/issues/3422#issuecomment-6545951468) (human:kaushikmitr)
[^pr-4971-rev-6201674577]: [#4971](https://github.com/llm-d/llm-d-router/pull/4971#pullrequestreview-6201674577) (human:ahg-g)
[^issue-4042-ic-7486000402]: [#4042](https://github.com/llm-d/llm-d-router/issues/4042#issuecomment-7486000402) (human:ahg-g)
[^issue-4042-ic-7562961730]: [#4042](https://github.com/llm-d/llm-d-router/issues/4042#issuecomment-7562961730) (human:cheng-hsiang-chiu)
[^issue-4042-ic-7577468842]: [#4042](https://github.com/llm-d/llm-d-router/issues/4042#issuecomment-7577468842) (human:ahg-g)
[^issue-4042-ic-7693744889]: [#4042](https://github.com/llm-d/llm-d-router/issues/4042#issuecomment-7693744889) (human:ahg-g)
