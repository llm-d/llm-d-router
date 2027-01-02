# Prefix Cache Affinity Filter (`prefix-cache-affinity-filter`)

**Type:** `prefix-cache-affinity-filter`

## When to use this filter

Enable this filter when your workload has repeated or similar prompts across requests (e.g.,
shared system prompts, multi-turn conversations, or RAG pipelines with overlapping context).
In these scenarios, vLLM's automatic prefix caching keeps KV cache blocks from previous
requests in GPU memory. Without this filter, the default load-balancing strategy may route a
request to any endpoint, forcing a full prefill even when another endpoint already has most
of the prompt cached. This filter steers requests toward endpoints that hold a cache hit,
converting expensive prefill into a near-free cache lookup and significantly reducing
time-to-first-token (TTFT).

If your workload consists of unique, non-overlapping prompts, this filter has no effect
because no endpoint will accumulate cache hits, and the filter falls through to keeping all
candidates (no-op).

## Difference from `prefix-cache-scorer`

The `prefix-cache-scorer` plugin scores endpoints by prefix cache hit ratio. It works with
any picker, but the choice of picker creates a trade-off:

- **With `max-score-picker`** (the default): the scorer consistently picks the single
  highest-scoring endpoint, which maximizes cache hits but causes **hot-spotting** — many
  concurrent requests with similar prompts all land on the same endpoint, overloading it and
  degrading TTFT.
- **With `weighted-random-picker`**: requests spread across endpoints proportional to their
  cache scores. This avoids hot-spotting but dilutes cache affinity — requests are frequently
  sent to endpoints with low or zero cache hits, losing the prefill savings that prefix
  caching provides.

This filter resolves the trade-off by operating as a **pre-filter** rather than a scorer.
It narrows the candidate set to only the sticky endpoints (those above `affinityThreshold`),
then passes them to downstream plugins. When paired with `weighted-random-picker`, requests
are spread across the sticky set — maintaining cache affinity while distributing load. The
TTFT load gate (`maxTTFTPenaltyMs`) adds automatic back-off: if sticky endpoints become
overloaded and their TTFT exceeds non-sticky endpoints by more than the configured penalty,
the filter breaks stickiness and opens up all endpoints, preventing the hot-spotting problem.
The exploration mechanism (`explorationProbability`) seeds cache state on other
endpoints over time, preventing permanent stickiness to a fixed subset.

## Overview

Probabilistic filter that narrows candidates to "sticky" endpoints. An endpoint is sticky
when it has a high prefix cache score for the current request, meaning the request's prompt
(or most of it) is already cached on that endpoint from a previous request with the same or
similar prompt. Routing to a sticky endpoint avoids redundant prefill computation, reducing
TTFT.

Can be instantiated multiple times with different thresholds (e.g., 0.99 for global gate,
0.80 for within-tier gate).

## Behavior

- Keep only endpoints with prefix cache score >= `affinityThreshold`. The score is the share of the
  prompt's blocks cached on the endpoint, counted without device-tier weights
- If no endpoints pass, all are kept (no-op)
- With probability `explorationProbability` (default 0, disabled), skip the gate entirely for exploration
- Queue cap: an engine with a cap on its waiting queue (SGLang `--max-queued-requests`, vLLM
  `--max-num-queued-reqs`) rejects a request that finds the queue full. With an
  `engine-capacity-extractor` configured, the filter drops a sticky endpoint
  whose queue has four fifths of its places taken. The rest, at least one place of a queue with
  several, is for requests that are being placed at the same moment and are not counted yet. When every
  sticky endpoint is full in this sense, only the non-sticky endpoints that are not full and are below
  `maxColdKVCacheUsage` are kept, with the outcome `queue_cap_override`. When there is none, the sticky
  set is kept, with the outcome `cold_target_guard`. The queue is the scraped one or, if larger, the
  in-flight requests beyond the running slots of the engine, which also covers the requests sent since
  the last scrape. The scraped running requests stand in for the slots when the scrape shows a queue or
  when `MaxNumSeqs` is unknown, as for SGLang, so a burst on an idle SGLang pod counts toward the queue
  cap until the next scrape. The check comes before the TTFT load gate and also applies with
  `maxTTFTPenaltyMs: 0`. The extractor is an Alpha plugin and needs `--allow-experimental-plugins`
- TTFT load gate: if best sticky endpoint's TTFT exceeds best eligible non-sticky by more than
  `maxTTFTPenaltyMs`, break stickiness and keep sticky plus eligible non-sticky endpoints
  (0 = always stick). When `maxColdKVCacheUsage > 0` (default `0.85`), non-sticky endpoints
  with KV cache usage at or above `maxColdKVCacheUsage` are excluded from spillover; if no
  non-sticky endpoint remains below it, stickiness is kept, and the outcome is
  `cold_target_guard` instead of `sticky` when best sticky TTFT exceeds best non-sticky by
  more than `maxTTFTPenaltyMs`. The
  per-endpoint TTFT is estimated from in-flight tokens as
  `(inFlightTokens + uncachedRequestTokens) / peakPrefillThroughput * 1000` (ms) when
  `ttftSource` is `prefillThroughput` (default) and `ttftEstimate` is `full` (default);
  when `ttftEstimate` is `backlog` the numerator is `inFlightTokens`. With `full`, the estimate also adds
  `queued / completionsPerSecond * 1000`, the time a new request waits to be admitted.
  `queued` is the EPP's in-flight requests beyond `maxNumSeqs` (when `maxNumSeqs > 0`),
  or, when KV cache usage is at or above `queueWaitKVCacheThreshold`, the model
  server's `waitingQueueSize` if that is larger. `maxNumSeqs` must match the model
  server's `--max-num-seqs`. The queued requests' own prefill follows their wait, so
  their share of `inFlightTokens` is left out, taken as `queued` of the requests whose
  tokens are still counted. `completionsPerSecond` counts requests routed by the EPP
  that finished, failed or were cancelled on the endpoint, over the last 30 s, or over
  the last 120 s when the 30 s window holds fewer than 5; a rate below one completion in
  30 s is taken as one completion in 30 s. The KV-bound wait is approximate: it assumes that each completion
  admits one waiting request, which holds for slots. Under KV pressure, freed blocks go
  first to running requests' decode growth, shared prefix blocks stay referenced, a long
  request at the front of the queue can need several completions, and preemptions put
  running requests back in the queue, so the real wait is usually longer. At the start
  of a burst, when few requests have completed, the rate lags and the queue wait can be
  overestimated, even with the 120 s window. With the queue wait, `maxTTFTPenaltyMs` acts as a budget for
  queueing on the sticky endpoint: its queue grows until its wait exceeds the other
  endpoints' by about that much, then requests spill over. The TTFT comes from the latency predictor when
  `ttftSource` is `latencyPredictor`, and from the [step profile](#step-profile) when
  `ttftSource` is `prefillSteps`
- If either the sticky or non-sticky set has no endpoint with the TTFT source attribute
  (`LatencyPredictionInfo` or `InFlightLoad`, plus `UncachedRequestTokens` when
  `ttftEstimate` is `full` or `ttftSource` is `prefillSteps`), the TTFT load gate is skipped and all
  endpoints are kept; the `missing_signal` outcome is recorded. If no endpoints have
  `PrefixCacheMatchInfo`, all prefix scores default to 0 and no endpoints pass the affinity
  threshold, so all are kept (no-op)

## Composition requirements

The filter narrows the candidate set or leaves it unchanged; the routing decision is made
by the scorers and picker that run after it. When the TTFT load gate breaks stickiness, the
filter keeps all endpoints, and the request moves off the sticky set only if downstream
scoring prefers the less-loaded endpoints. Nothing tells the scorers that a break happened;
they apply the same weights to whatever candidates arrive.

Scorers running after this filter must not include a separately weighted prefix-affinity
scorer. Each scorer's output is clamped to [0, 1] before weighting, so the other scorers can
favor a non-sticky endpoint by at most the sum of their weights (loadWeightSum), while a
prefix-affinity scorer penalizes it by its weight (prefixWeight) times the prefix cache
score difference. The break can therefore move a request only to endpoints whose prefix
cache score is within loadWeightSum / prefixWeight of the sticky endpoint's. A prefix weight
at or above loadWeightSum lets a zero-match endpoint at best tie a fully matched sticky one;
at or above loadWeightSum / affinityThreshold no zero-match endpoint can beat any sticky
endpoint outright (at exact equality a tie, resolved at random, remains possible). The break
still moves requests to partially warm endpoints inside the bound, so a weighted
`prefix-cache-scorer` with `max-score-picker` attenuates the gate in proportion to the prefix
weight, up to full inertness for cold endpoints. Breaks are counted by
`llm_d_epp_prefix_cache_affinity_filter_decisions_total` with `outcome="load_override"`. A
break that changed no routing decision shows as that counter climbing while the sticky
endpoint's queue depth and TTFT hold; there is no counter for a break that left the request
on the same endpoint.

Excluding a weighted prefix scorer does not remove affinity from the post-break decision.
The recommended load scorers count uncached tokens (the endpoint's uncached tokens in flight
plus the tokens of this request the endpoint has not cached), so cache warmth lowers a
request's cost on a warm endpoint in the same units as the load it is compared against.

Recommended compositions pair the filter with a single load scorer and `max-score-picker`:
`token-load-scorer` for prefill-bound workloads, `active-request-scorer` for decode-bound
workloads. `weighted-random-picker` spreads requests across the sticky set rather than
concentrating them on the top-scored endpoint; the picker choice does not affect the
scorer requirement. The
[optimized-baseline guide](https://github.com/llm-d/llm-d/tree/main/guides/optimized-baseline)
ships the prefill-bound composition, and the
[Sticky Until Saturated post](https://llm-d.ai/blog/sticky-until-saturated-token-aware-routing)
documents the strategy and its calibration.

## Config

| Parameter | Type | Required | Default | Description |
| ----------- | ------ | ---------- | --------- | ------------- |
| `affinityThreshold` | `float64` | No | `0.80` | Prefix cache score threshold for stickiness |
| `explorationProbability` | `float64` | No | `0` | Probability of skipping the gate |
| `maxTTFTPenaltyMs` | `float64` | No | `5000` | Max TTFT penalty (ms) before breaking stickiness. 0 = always stick |
| `ttftSource` | `string` | No | `prefillThroughput` | TTFT source for the load gate: `prefillThroughput`, `prefillSteps` or `latencyPredictor` |
| `peakPrefillThroughput` | `float64` | No | `15928` | Peak prefill throughput (tokens/sec), used to estimate TTFT when `ttftSource` is `prefillThroughput` |
| `prefixMatchInfoProducerName` | `string` | No | (empty) | Name of the prefix cache producer to read `PrefixCacheMatchInfo` from; empty reads `approx-prefix-cache-producer` |
| `inFlightLoadProducerName` | `string` | No | (empty) | Name of the `inflight-load-producer` to read `InFlightLoad` (and `UncachedRequestTokens` when `ttftEstimate` is `full`) from when `maxTTFTPenaltyMs` > 0 and `ttftSource` is `prefillThroughput`; empty reads the default producer |
| `latencyPredictionInfoProducerName` | `string` | No | (empty) | Name of the `predicted-latency-producer` to read `LatencyPredictionInfo` from when `ttftSource` is `latencyPredictor`; empty reads the default producer |
| `engineCapacityExtractorName` | `string` | No | (empty) | Name of the `engine-capacity-extractor` to read `EngineCapacity` from for the queue cap; empty reads the instance named `engine-capacity-extractor` |
| `p2pSourceProducerName` | `string` | No | (empty) | Name of the `p2p-source-producer` whose decision is paired with this filter's outcome per request; empty disables the pairing |
| `ttftEstimate` | `string` | No | `full` | TTFT estimation method with `prefillThroughput` or `prefillSteps` source: `full` or `backlog` |
| `maxNumSeqs` | `int` | No | `0` | Model server's running-request limit (vLLM `max_num_seqs`); with `ttftEstimate: full`, a value > 0 adds the slot queue wait to the estimate |
| `queueWaitKVCacheThreshold` | `float64` | No | `0.95` | KV cache usage in [0, 1] at or above which waiting requests wait for KV cache; with `ttftEstimate: full`, a value > 0 adds their wait to the estimate |
| `maxColdKVCacheUsage` | `float64` | No | `0.85` | KV cache usage ceiling in [0, 1] for non-sticky spillover targets; non-sticky endpoints at or above it are excluded from `load_override` and `queue_cap_override` (0 disables) |
| `prefillSteps` | `object` | With `ttftSource: prefillSteps` | (none) | Engine profile for the step estimate; see [Step profile](#step-profile) |

The `peakPrefillThroughput` default of `15928` tokens/sec is calibrated for Qwen 32B on
2x H100 80GB (TP=2) with vLLM 0.19, measured as the prefill throughput of a single
unloaded chunk of `max_num_batched_tokens` (8192) tokens. It is hardware-, model-, and
serving-stack-specific; retune it for a different deployment, or set `ttftSource`
to `latencyPredictor` to source TTFT from the latency predictor instead.

With `ttftEstimate: backlog`, the TTFT estimate omits the request's own prefill, so
`maxTTFTPenaltyMs` has to account for the extra prefill the request would run on a
non-sticky endpoint. With `ttftEstimate: full`, each endpoint's estimate adds the
request's uncached tokens on that endpoint, so the non-sticky endpoint's estimate already
contains that extra prefill. A `backlog`-tuned `maxTTFTPenaltyMs` under `full` might break
stickiness later than intended. With `full`, set `maxTTFTPenaltyMs` lower than a
`backlog`-tuned value.

For shared-prefix workloads whose match ratios fall below `0.80` (for example, `0.50` to
`0.75`), setting `affinityThreshold` in the `0.50` to `0.60` range can raise cache hit rates
and lower TTFT when the pool has KV cache headroom and the TTFT load gate is calibrated
(`peakPrefillThroughput` measured for the target model, GPU, and serving stack, paired with a
matching `maxTTFTPenaltyMs`). Multi-turn pools running near KV cache saturation evict earlier
prefixes across turns and see little gain until KV cache headroom is available. Without a
calibrated load gate, a lower `affinityThreshold` marks more requests sticky and can pin
bursts to one endpoint before `load_override` triggers. The default `affinityThreshold` stays
`0.80` while `5000` ms is verified on dedicated GPUs against the outage and hotspot scenarios
from [#4042](https://github.com/llm-d/llm-d-router/issues/4042)
([#5603](https://github.com/llm-d/llm-d-router/issues/5603)).

## Step profile

A throughput in tokens per second describes an engine whose prefill time grows in
proportion to the prompt. An engine that prefills in steps behaves differently: a step
takes about the same time whether it computes a few tokens or its whole token budget,
so a short request costs a full step, and every request in flight adds to the next
one's wait whatever its length. `ttftSource: prefillSteps` estimates TTFT from a profile of
such an engine:

| Parameter | Type | Required | Description |
| ----------- | ------ | ---------- | ------------- |
| `tokensPerStep` | `int` | Yes | New prompt tokens one step computes (vLLM `--max-num-batched-tokens`) |
| `requestsPerStep` | `int` | Yes | Requests one step works on at a time (vLLM `--max-num-seqs`) |
| `stepMs` | `float64` | Yes | Time of one step |
| `requestMs` | `float64` | No | Time each pending request on the endpoint adds to the request. 0 (default) uses `stepMs` |
| `readMicrosecondsPerToken` | `float64` | No | Time per prompt token, cached or not, to render and tokenize the prompt on the way to its first step |
| `restoreMs` | `float64` | No | Time to bring a cached prefix from outside GPU memory back into it, paid once per request |
| `handoffMs` | `float64` | No | Time from the step that computed a request's last prompt token to its first response byte |

For each endpoint, with `requests` the requests on it that have not returned a first
token (`InFlightLoad.PendingRequests`), less `queued` with `ttftEstimate: full`,
`tokens` the prompt tokens of the request being scheduled that the endpoint computes
(`UncachedRequestTokens`), `cached` its cached tokens on the endpoint, and `restore`
equal to `restoreMs` when the endpoint holds part of the request's confirmed cached
prefix outside GPU memory (0 otherwise, and when the prefix producer reports no tiers).
Speculative index entries count as GPU-resident:

```
own     = max(ceil(tokens / tokensPerStep), 1)
own     = ceil(tokens * min(requests + 1, requestsPerStep) / tokensPerStep)  if own > 1
TTFT_ms = readMicrosecondsPerToken * (cached + tokens) / 1000 + restore
          + requests * requestMs + own * stepMs + handoffMs
```

With `ttftEstimate: full`, the estimate also adds `queued / completionsPerSecond * 1000`,
the queue wait described above. The queued requests are charged that wait in place of
`requestMs`.

Every pending request costs `requestMs`, and the tokens the request computes cost
their steps. The engine works on up to `requestsPerStep` requests in one step,
so a pending request costs less than a step. A prompt longer than one step shares
each of its steps with the pending requests, up to `requestsPerStep` requests in
all. The read and the handoff are the same on every endpoint, so the load gate's
decision rests on the pending requests, the steps and the restore. The estimate always
counts the request's own tokens, with either `ttftEstimate`. A request
decoding on an aggregated engine is not pending, so it adds no `requestMs`. With
`addEstimatedOutputTokens` on the `in-flight-load-producer`, a request stays pending until
its end of stream, so it does.

`tokensPerStep` and `requestsPerStep` are engine flags. `stepMs`, `requestMs`,
`readMicrosecondsPerToken` and `handoffMs` are measured through the router, from the
time between dispatch and the first streamed token:

- `stepMs`: the difference between prompts of 2 and 1 times `tokensPerStep` uncached
  tokens on an idle engine.
- `requestMs`: under open-loop traffic of short new tails on cached prompts, the
  increase of the median time per pending request when the request was scheduled.
- `readMicrosecondsPerToken`: send a long prompt, then the same prompt with a short new
  tail, and a short prompt with the same tail. The difference between the two tails,
  divided by the long prompt's length.
- `handoffMs`: a short prompt's time minus `stepMs`, under light traffic. A short
  request on an engine that has been idle for seconds returns about 150 ms sooner.

`restoreMs` is measured on an idle engine from its own counters, with prompts of random
token ids and `max_tokens: 1`: send a long prompt, send other prompts until the engine
has moved it out of GPU memory, then send it again with a short new tail. The queue plus
prefill time of that request minus the same request served from GPU memory.

Profiled values hold for one model, accelerator and engine build.

## Dependencies

- Reads `PrefixCacheMatchInfo` from endpoint attributes (from `prefix-cache-scorer`)
- Reads `InFlightLoad` for the TTFT load gate when `ttftSource` is `prefillThroughput` or `prefillSteps`, and with `ttftEstimate: full` the endpoint's `WaitingQueueSize` metric (from `in-flight-load-producer` and the metrics extractor)
- Reads the endpoint's `KVCacheUsagePercent` metric (from the metrics extractor) when `maxColdKVCacheUsage > 0`, or when `ttftEstimate` is `full` with `queueWaitKVCacheThreshold > 0`
- Reads `EngineCapacity` (from `engine-capacity-extractor`; optional), `InFlightLoad` and the endpoint's `WaitingQueueSize` and `RunningRequestsSize` metrics for the queue cap
- Reads `UncachedRequestTokens` for the TTFT load gate when `ttftEstimate` is `full` or `ttftSource` is `prefillSteps` (from `in-flight-load-producer`)
- Reads `LatencyPredictionInfo` for the TTFT load gate when `ttftSource` is `latencyPredictor` (from `predicted-latency-producer`)
- Reads `P2PSourceDecision` in `PreRequest` when `p2pSourceProducerName` is set (from `p2p-source-producer`; optional)

**Configuration Example:**

```yaml
plugins:
  - type: prefix-cache-affinity-filter
    name: prefix-affinity
    parameters:
      affinityThreshold: 0.80
      explorationProbability: 0.01
      maxTTFTPenaltyMs: 5000
      ttftSource: prefillThroughput
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: prefix-affinity
```

## Metrics

- `llm_d_epp_prefix_cache_affinity_filter_decisions_total`: one count per `Filter` call, labelled
  by `outcome`.
- `llm_d_epp_prefix_cache_affinity_filter_p2p_decisions_total`: with `p2pSourceProducerName` set,
  each filtered request's outcome paired with the `p2p-source-producer`'s decision.

See [Prefix-cache affinity filter and P2P](../../../../../../../docs/metrics.md#prefix-cache-affinity-filter-and-p2p)
for the paired counter's labels.
