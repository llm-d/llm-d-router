# Tier TTFT Scorer Plugin

**Type:** `tier-ttft-scorer`

This plugin scores each endpoint by an estimate of the time to first token (TTFT) of the
request on that endpoint. The estimate has the load of the endpoint and the time to load
the cached prefix of the request from each cache tier.

## What it does

```text
TTFT(p) = C + load(p) + sum over tiers t of H_t(p) * b / B_t
```

- `C`: fixed cost of a request (`fixedSeconds`).
- `load(p)`: the TTFT estimate of
  [`prefix-cache-affinity-filter`](../../filter/prefixcacheaffinity/README.md) with
  `ttftSource: prefillThroughput` and `ttftEstimate: full`. See [Load](#load).
- `H_t(p)`: tokens that `p` loads from tier `t`.
- `b`: KV cache bytes per token (`kvBytesPerToken`).
- `B_t`: load speed of tier `t` (`bandwidthBytesPerSec`).

The endpoint with the lowest estimate gets score `1`. Each other endpoint gets the lowest
estimate divided by its own estimate. Endpoints within `tieBand` of the lowest estimate
get score `1`, so a scorer with a lower weight can decide between them.

### Tiers

The scorer reads `CachedBlocksByTier` of `PrefixCacheMatchInfo`. Each value is the cached
prefix of one tier, from the first block of the prompt. The scorer has no tier name in its
code. A tier is a key of `bandwidthBytesPerSec`.

- The `gpu` tier is the cache of the engine. It has no load time.
- The engine reads a token from the fastest tier that has it. A tier gives the tokens
  between the end of the faster tiers and its own end.
- The tokens of a tier that has no `bandwidthBytesPerSec` entry count as uncached.

Example with `cpu: 17e9`, `shared_storage: 4.5e9` and `kvBytesPerToken: 147456`. An
endpoint has a prompt of 8,192 tokens with 1,024 tokens in `gpu`, 4,096 in `cpu` and
6,144 in `shared_storage`:

| Tokens | Source | Time |
| --- | --- | --- |
| 0 to 1,024 | `gpu` | 0 |
| 1,024 to 4,096 | `cpu` | 3,072 x 147,456 / 17e9 = 27 ms |
| 4,096 to 6,144 | `shared_storage` | 2,048 x 147,456 / 4.5e9 = 67 ms |
| 6,144 to 8,192 | prefill | counted in `load(p)` as 2,048 uncached tokens |

### Load

```text
load(p) = (inFlightTokens + uncachedTokens) / peakPrefillThroughput
        + queued / completionsPerSecond
```

- `inFlightTokens`, `completionsPerSecond`: `Tokens` and `CompletionsPerSecond` of
  `InFlightLoad`.
- `uncachedTokens`: the prompt tokens that no tier with a bandwidth has.
- `queued`: the requests that the model server has not admitted. With `maxNumSeqs` above
  `0`, it is the in-flight requests above `maxNumSeqs`. When the KV cache usage of the
  endpoint is at or above `queueWaitKVCacheThreshold`, it is the waiting queue of the
  model server, if that is larger.

The prefill of the queued requests comes after their wait, so their share of
`inFlightTokens` is left out. A completion rate below one completion in 30 s is taken as
one completion in 30 s. These rules are the rules of `prefix-cache-affinity-filter`.

An endpoint without `InFlightLoad` has no backlog and no queue in its estimate.

## Scheduling intent

The scorer returns category `Balance`. It prefers the endpoint that has the prefix in a
fast tier, and it moves requests away from that endpoint when its load costs more time
than the cache saves.

## Inputs consumed

- `PrefixCacheMatchInfo` (required), from the `precise-prefix-cache-producer` named in
  `prefixMatchInfoProducerName`. A tier source such as
  [`lmcache-residency-producer`](../../../requesthandling/dataproducer/lmcacheresidency/README.md)
  adds the tiers that are not in the engine.
- `InFlightLoad` (required), from
  [`inflight-load-producer`](../../../requesthandling/dataproducer/inflightload/README.md).
- `DeferredQueueSize` (optional), when `queueWaitKVCacheThreshold` is above `0`.
- The `WaitingQueueSize` and `KVCacheUsagePercent` metrics of the endpoint.

## Parameters

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `prefixMatchInfoProducerName` | `string` | Yes | | Name of the `precise-prefix-cache-producer` instance. |
| `kvBytesPerToken` | `float64` | Yes | | KV cache bytes per token of the model. |
| `bandwidthBytesPerSec` | `map[string]float64` | Yes | | Load speed of each tier in bytes per second. The keys are tier names of `CachedBlocksByTier`. One entry or more. |
| `peakPrefillThroughput` | `float64` | Yes | | Prefill speed of an endpoint in tokens per second. Use the value of `prefix-cache-affinity-filter`. |
| `inFlightLoadProducerName` | `string` | No | (empty) | Name of the `inflight-load-producer` instance. Empty reads the default producer. |
| `maxNumSeqs` | `int` | No | `0` | Limit of the model server on running requests (vLLM `--max-num-seqs`). A value above `0` adds the wait for a running slot. |
| `queueWaitKVCacheThreshold` | `float64` | No | `0.95` | KV cache usage in [0, 1] at or above which the waiting queue of the model server counts as queued requests. `0` turns this off. |
| `fixedSeconds` | `float64` | No | `0.03` | `C`. With `0`, an idle endpoint that has the full prompt in `gpu` has an estimate of `0`, and all other endpoints get score `0`. |
| `tieBand` | `float64` | No | `0.05` | Fraction of the lowest estimate within which endpoints get the same score. |
| `budgetSeconds` | `float64` | No | `0.0008` | Scoring time above which the decision is counted as `scored_over_budget`. The scores are kept. |

Measure the required values on the serving hardware. The TTFT of a prompt with no cache
gives `peakPrefillThroughput`. The TTFT of the same prompt from each tier gives the
bandwidth of that tier.

## Configuration

```yaml
plugins:
  - type: token-producer
    parameters:
      modelName: model-name
      vllm:
        url: http://render:8000
  - type: topology-extractor
  - type: precise-prefix-cache-producer
    name: prefix
  - type: lmcache-residency-producer
    parameters:
      sharedIndexProducerRef: prefix
      coordinatorURL: http://lmcache-coordinator.lmcache.svc.cluster.local:9300
      modelNames:
        model-name: /models/model-name
      l2Order: [fs_native]
  - type: inflight-load-producer
    parameters:
      prefixMatchInfoProducerName: prefix
  - type: tier-ttft-scorer
    parameters:
      prefixMatchInfoProducerName: prefix
      kvBytesPerToken: 147456
      peakPrefillThroughput: 19000
      maxNumSeqs: 64
      bandwidthBytesPerSec:
        cpu: 17e9
        shared_storage: 4.5e9
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: tier-ttft-scorer
        weight: 10
```

The values in the example are for an 8B model on one GPU, with the `cpu` tier in node
memory and the `shared_storage` tier on a network file system.

## Limits

The plugin is `Alpha`.

- The estimate has no time for the loads that are in flight on a cache server. Endpoints
  that share one cache server compete for its bandwidth, and `InFlightLoad` does not have
  this load.
- `inflight-load-producer` counts a cached block of any tier as cached. A tier that has no
  `bandwidthBytesPerSec` entry is uncached for the request in this scorer, but cached in
  `inFlightTokens`. Give a bandwidth to each tier that the producer publishes.
- `fixedSeconds` and `peakPrefillThroughput` are constants. The scorer does not learn them
  from measured TTFT.

## Metrics

| Metric | Type | Labels | Description |
| --- | --- | --- | --- |
| `llm_d_epp_tier_ttft_decisions_total` | Counter | `plugin_name`, `result` | Scoring results: `scored`, `scored_no_tiers` (no endpoint has tier data, ranked by the load only), `scored_over_budget` or `neutral_no_data` (no prompt length, all scores are `0`). |
| `llm_d_epp_tier_ttft_score_duration_seconds` | Histogram | `plugin_name` | Time to score all candidate endpoints of one request. |

## Related Documentation

- [Precise Prefix Cache Producer](../../../requesthandling/dataproducer/preciseprefixcache/README.md)
- [LMCache Residency Producer](../../../requesthandling/dataproducer/lmcacheresidency/README.md)
- [In-Flight Load Producer](../../../requesthandling/dataproducer/inflightload/README.md)
- [Prefix Cache Affinity Filter](../../filter/prefixcacheaffinity/README.md)
