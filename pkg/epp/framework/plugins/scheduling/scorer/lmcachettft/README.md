# LMCache TTFT Scorer

**Type:** `lmcache-ttft-scorer`

Scores each endpoint by an estimate of the time to first token (TTFT) of the request on
that endpoint. The estimate uses the prefix that the endpoint has in GPU memory, the prefix
that [LMCache](https://github.com/LMCache/LMCache) can supply and the tier of each chunk,
and the load of the endpoint.

```text
TTFT(p) = C + W(p) + sum over tiers t of H_t(p) * b / B_t + U(p) / R
```

- `C`: fixed cost of a request (`fixedSeconds`).
- `W(p)`: queue wait on endpoint `p`.
- `H_t(p)`: tokens that `p` loads from tier `t` (`l1`, `l2`, `p2p`).
- `b`: KV cache bytes per token (`kvBytesPerToken`).
- `B_t`: bandwidth of tier `t` (`bandwidthBytesPerSec`).
- `U(p)`: tokens that `p` must prefill, the tokens after the GPU prefix and the LMCache
  prefix.
- `R`: prefill speed (`prefillTokensPerSec`).

The endpoint with the lowest estimate gets score `1`. Each other endpoint gets the lowest
estimate divided by its own estimate. Endpoints within `tieBand` of the lowest estimate
get score `1`, so a scorer with a lower weight can decide between them.

The scorer reads [`ResidencyMatchInfo`](../../../datalayer/attribute/lmcache/README.md)
from the `lmcache-residency-producer`. When `prefixMatchInfoProducerName` is set, it reads
the GPU prefix from the `gpu` tier of `PrefixCacheMatchInfo`.

## Queue wait

In mode `ttft`, `W(p)` is the larger of two values:

- The prefill time of the requests that this EPP sent to `p` and that are in prefill, plus
  `perRequestSeconds` for each request that this EPP sent to `p` and that has no last token.
- The waiting queue of `p` from its metrics, times the mean prefill time of a request plus
  `perRequestSeconds`. This value includes requests from other EPP replicas.

When the request must load chunks from LMCache, `W(p)` also includes the fetch time in
flight on the node of `p`, times `nodeFetchWeight`. The fetch time in flight is the larger
of the fetches that this EPP sent to the node and the retrieve operations that the LMCache
server reports, times the mean fetch time.

In mode `fetch-only`, `W(p)` is `0`.

## Learned values

The scorer measures the TTFT of each streaming request at the first response chunk and
compares it with the estimate of the selected endpoint.

- `C` is an exponential moving average of the TTFT minus the prefill time, from requests
  with no fetch, no request ahead and no queue wait (`learnFixedSeconds`).
- The cost of a request ahead is an exponential moving average of the remaining time
  divided by the number of requests ahead, from requests with no fetch
  (`learnPerRequestSeconds`).

The bandwidths, `kvBytesPerToken` and `prefillTokensPerSec` are not learned.

## Missing data

- A request with no prompt length gets score `0` on all endpoints.
- An endpoint with `Unknown` or `NoData` residency data, or with none, counts no LMCache
  chunk. Its estimate uses the GPU prefix and the queue wait.
- For an endpoint with `Incomplete` residency data, each `l1` chunk costs
  `incompleteL1Weight` times its fetch time plus the remaining part of its prefill time.
- A chunk on a tier that has no `bandwidthBytesPerSec` entry ends the LMCache prefix.

## Parameters

- `kvBytesPerToken` (float, required): KV cache bytes per token of the model.
- `prefillTokensPerSec` (float, required): Prefill speed of an endpoint.
- `bandwidthBytesPerSec` (map, required): Load speed of each tier in bytes per second. The
  keys `l1` and `l2` are required. `p2p` and `l2:<adapter>` are optional.
- `mode` (string, optional, default: `ttft`): `ttft` or `fetch-only`.
- `residencyProducerName` (string, optional, default: `lmcache-residency-producer`):
  Instance of the residency producer.
- `prefixMatchInfoProducerName` (string, optional): Instance of the
  `precise-prefix-cache-producer` that supplies the GPU prefix. Empty: no GPU prefix.
- `fixedSeconds` (float, optional, default: `0.03`): `C`, or its first value when
  `learnFixedSeconds` is on.
- `learnFixedSeconds` (bool, optional, default: `true`): Learns `C`.
- `perRequestSeconds` (float, optional, default: `0.04`): Cost of each request ahead, or
  its first value when `learnPerRequestSeconds` is on.
- `learnPerRequestSeconds` (bool, optional, default: `true`): Learns that cost.
- `minPerRequestSeconds` (float, optional, default: `0.01`): Minimum of the learned cost.
- `meanComputeSeconds` (float, optional): Prefill time assumed for each request in the
  waiting queue. `0` learns it from the requests that this EPP sent.
- `meanUncachedTokens` (float, optional): The same value in tokens. Used when
  `meanComputeSeconds` is `0`.
- `meanFetchSeconds` (float, optional): Fetch time assumed for each retrieve operation that
  an LMCache server reports. `0` learns it.
- `nodeFetchWeight` (float, optional, default: `0.2`): Part of the fetch time in flight on
  the node that a request with a fetch waits for. `0` turns the term off.
- `incompleteL1Weight` (float, optional, default: `0.5`): Probability, from 0 to 1, that an
  `l1` chunk of a server with a sequence gap is in the cache.
- `tieBand` (float, optional, default: `0.05`): Fraction of the lowest estimate within
  which endpoints get the same score.
- `budgetSeconds` (float, optional, default: `0.0008`): Scoring time above which the
  decision is counted as `scored_over_budget`. The scores are kept.
- `inflightTTL` (duration, optional, default: `2m`): Time after which a request with no
  last token is removed from the in-flight load. Set it above the longest response time.

Measure the three required values on the serving hardware: the TTFT of a prompt with no
cache gives `prefillTokensPerSec`, and the TTFT of the same prompt from each tier gives the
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
  - type: endpoint-notification-source
  - type: precise-prefix-cache-producer
    name: precise-cache
  - type: lmcache-residency-producer
    parameters:
      coordinatorURL: http://lmcache-coordinator.lmcache.svc.cluster.local:9300
      kafkaBootstrapServers: kafka.lmcache.svc.cluster.local:9092
      modelNames:
        model-name: /models/model-name
  - type: lmcache-ttft-scorer
    parameters:
      prefixMatchInfoProducerName: precise-cache
      kvBytesPerToken: 147456
      prefillTokensPerSec: 19000
      bandwidthBytesPerSec:
        l1: 17e9
        l2: 4.5e9
  - type: queue-scorer
dataLayer:
  sources:
    - pluginRef: endpoint-notification-source
      extractors:
        - pluginRef: precise-cache
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: lmcache-ttft-scorer
        weight: 10
      - pluginRef: queue-scorer
        weight: 1
```

The values in the example are for an 8B model on one GPU with `l1` in node memory and `l2`
on a network file system.

## Limits

The plugin is `Alpha`. The in-flight load is in the memory of each EPP replica. With more
than one replica, a replica sees the requests of the other replicas only through the
waiting queue of each endpoint and the retrieve operations of each LMCache server.

## Metrics

- `llm_d_epp_lmcache_ttft_decisions_total`: scoring results by `result` (`scored`,
  `scored_no_residency`, `scored_over_budget`, `neutral_no_data`).
- `llm_d_epp_lmcache_ttft_score_duration_seconds`: time to score all endpoints of a request.
- `llm_d_epp_lmcache_ttft_estimate_error_seconds`: measured TTFT minus the estimate of the
  selected endpoint, per streaming request.
- `llm_d_epp_lmcache_ttft_inflight_requests`: requests that this EPP sent and that have no
  last token.
- `llm_d_epp_lmcache_ttft_fixed_seconds`, `llm_d_epp_lmcache_ttft_per_request_seconds`:
  values of `C` and of the cost of a request ahead.

See [LMCache residency and TTFT scorer](../../../../../../../docs/metrics.md#lmcache-residency-and-ttft-scorer).

## Related Documentation

- [LMCache Residency Producer](../../../requesthandling/dataproducer/lmcacheresidency/README.md)
- [LMCache Attributes](../../../datalayer/attribute/lmcache/README.md)
