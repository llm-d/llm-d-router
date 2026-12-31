# Approximate Prefix Cache Producer Plugin

**Type:** `approx-prefix-cache-producer`

Prepares per-endpoint prefix cache match data consumed by the `prefix-cache-affinity-filter`, `prefix-cache-scorer`, and `disaggregatedset-rollout-screener` (with `revisionGating.affinity.prefixCache`).

**When it runs.** By default the producer runs after screeners, on the screened endpoints, before admission and scheduling. When a screener consumes `PrefixCacheMatchInfo`, or the producer is listed under `requestHandler.dataProducers`, it runs during request handling instead, on every located endpoint before screeners, and its `token-producer` moves with it. It runs once per request either way: in request handling, filters and scorers read the match info it wrote there. Running during request handling matches more endpoints per request, so per-endpoint work grows with the candidates the screeners remove. See [Request Control](../../../../../../../docs/architecture.md#request-control).

For each request, the plugin consumes `request.Body.TokenizedPrompt` (token IDs), hashes the token IDs into fixed-size blocks, and looks up which endpoints have recently served requests with a matching prefix. It writes a `PrefixCacheMatchInfo` attribute onto each candidate endpoint, then records the selected endpoint(s) in the index after scheduling completes (via `PreRequest`).

If the director rejects the request after `PreRequest`, the producer cancels the pending index update or removes the blocks it inserted. It also withdraws the prompt from the recent window published to peers. The same rollback applies when the stream ends abnormally before its first chunk or the response carries an error status. Shared blocks from earlier requests stay indexed. A stream interrupted after its first chunk without an error status keeps its entries because the model server has run prefill. An error status, such as the status of an error event or an SGLang gRPC error item, removes them even after output.

`TokenizedPrompt` is produced by a `token-producer`. When none is configured, the framework auto-creates one with the tokenizer-free `estimate` backend, so prefix caching works without extra setup; configure a `token-producer` explicitly to select the vLLM `/render` backend.

**Parameters:**

- `autoTune` (bool, optional, default: `true`): Infer `blockSizeTokens` and `lruCapacityPerServer` from endpoint metrics when available.
- `blockSizeTokens` (int, optional, default: `64`): Prefix block size in tokens. Used when `autoTune` is false or endpoint metrics are unavailable; ignored when auto-tuned from metrics. Values below the minimum of `64` are clamped up at request time (see #1158).
- `maxPrefixBlocksToMatch` (int, optional, default: `2048`): Maximum number of prefix blocks hashed and matched per request. Not auto-tuned. Applies only when `maxPrefixTokensToMatch` is `0`.
- `maxPrefixTokensToMatch` (int, optional, default: `131072`): Cap expressed in tokens instead of blocks (`maxBlocks = maxPrefixTokensToMatch / blockSizeTokens`). Not auto-tuned. Takes precedence over `maxPrefixBlocksToMatch` when set (> 0); set to `0` to fall back to the block-based cap. The `131072` default (128K, the context window of large production models such as gpt-oss 120b) is a reasonable upper bound that covers the long-prompt use cases seen in production.

Setting both caps to `0` matches the whole prompt. Prompt length is bounded by the model server's context window, so this caps matching at one context window without needing to name a token count. With 100k-token prompts, matching 100,000 tokens instead of 4,096 did not raise peak EPP CPU (see [operations](../../../../../../../docs/operations.md#performance-reference-data)). To turn prefix matching off, remove this producer from the configuration rather than zeroing the caps.
- `lruCapacityPerServer` (int, optional, default: `31250`): Per-pod LRU index capacity. Used when `autoTune` is false or endpoint metrics are unavailable; ignored when auto-tuned from metrics. With `autoTune`, a pod first indexed before its metrics are scraped starts at this capacity and is resized to the metrics-derived capacity once metrics arrive; a later scrape that lacks the metrics does not shrink it back. When the model server offloads KV cache but does not report the offload tier's capacity, set it together with `capacityTiers: [cpu]` (vLLM v0.32.0 and earlier, SGLang before v0.5.10), which keeps `autoTune` on, or with `autoTune: false` (trtllm-serve with `use_kv_cache_manager_v2`). The producer logs a warning once per pod when it detects that case on vLLM.
- `capacityTiers` (list of strings, optional, default: `[hbm, cpu]`): Which KV cache tiers the auto-tuned per-pod capacity covers. `hbm` is the GPU cache, read from the model server's block count. `cpu` is a host-memory offload tier, read from the token capacity the model server reports for it (SGLang `sglang:hicache_host_total_tokens`, vLLM `cpu_kv_cache_size_tokens` on `vllm:kv_offload_config_info`). The index is sized to the largest listed tier the model server reports, in router blocks. An offload tier holds a copy of the HBM tier, so the tiers are compared, not added. List one tier for a producer that tracks that tier next to a second producer tracking the other (see the tiered example below). A `[cpu]` producer uses `lruCapacityPerServer` while the model server does not report the tier's capacity. trtllm-serve reports one block count for both tiers, so `[cpu]` alone does not apply to it. Ignored when `autoTune` is false. See [TotalKVCacheTokens](../../../../../../../docs/plugin-metric-protocol.md#totalkvcachetokens-optional) for the per-engine metrics.
- `syncCrossReplicaState` (bool, optional, default: `true`): When a `CrossReplicaSyncer` (for example `redis-syncer`) is configured, publish a capped recent window of per-prompt prefix block hashes per decode endpoint and add peer-only prompts to the local indexer. When the syncer provides peer snapshots (`redis-syncer` does), a background worker imports a peer window whenever it changes and requests match against the local indexer only; otherwise the merge runs on the request path before matching. Local recent-window prompts are not re-applied on every request. This shares recent placements across active-active EPP replicas; it does not snapshot the full local LRU and is not a restart restore. Set `false` to keep the producer local-only. See also [operations](../../../../../../../docs/operations.md#scaling-modes-active-active-vs-active-passive).
- `maxSyncedTokens` (int, optional, default: `2000000`): Caps both the published and merged recent windows per endpoint. At the default settings, the budget equals `lruCapacityPerServer` times `blockSizeTokens`. The hash budget is `maxSyncedTokens / blockSizeTokens`, with a minimum of one hash. The merge visits replicas in turn, newest prompt first. It stops reading a replica if the next whole prompt exceeds the remaining budget. Each distinct prompt that fits counts once.
- `crossReplicaStateTTL` (duration, optional, default: unset): Extend the TTL for recent windows beyond the syncer's `stateTTL` (default `2s`). Shorter values have no effect. Set this only after all EPP replicas support it. Imported prompts stay in the index until LRU eviction, regardless of the TTL.
  - With `p2p-syncer`, each receiver applies its local setting to peer windows. A longer TTL retains a silent peer's window and peer slot for longer. Replicas send only their own windows. A restarted process cannot recover its predecessor's window from peers.
  - With `redis-syncer`, a restarted EPP can import its predecessor's window until the Redis entries expire. On one cluster, an immediate restart read those entries about 1 to 2 seconds after the kill. A value of `15s` allows for one additional 10-second kubelet delay. The test did not cover that delay. A longer TTL can delay imports because peers read more entries each interval. Peers can also import blocks that a model server already evicted. Replicas do not republish imported prompts.
- `excludeDecodeWhenDisaggregated` (bool, optional, default: `false`): Record a disaggregated request, one that also picked a prefill endpoint, on the prefill endpoint only. Set it for hybrid Mamba/GDN models served with P/D: their decode endpoints cannot serve a prefix hit from KV received over the P/D transfer, so without it `prefix-based-pd-decider` skips prefill on a repeat and the decode endpoint recomputes the whole prompt. It also removes decode-side prefix affinity for disaggregated requests: the decode profile's prefix scorer no longer prefers the decode endpoint that served the prompt, so a repeat may land on a different decode endpoint. Decode-only requests still record the decode endpoint.
- `indexCompletions` (bool, optional, default: `false`): Also record the prompt followed by the generated text of a non-streamed `/v1/completions` request on the decode endpoint that served it, so a later request that continues that text matches it. The serving endpoint is the one the proxy reports in the `x-gateway-destination-endpoint-served` response metadata, or the endpoint picked first when the proxy reports none; nothing is recorded when the reported endpoint is not one of those picked. It applies only when the token-producer uses the `estimate` backend, the request has one string prompt with echo disabled, and the response ends normally with one choice. It does not apply to a disaggregated request when `excludeDecodeWhenDisaggregated` is set. With `syncCrossReplicaState`, the longer sequence takes the place of the prompt in the recent window.
- `classify` (bool, optional, default: `false`): Publish a pre-admission cache class from this producer's index. It applies only when the consumed `token-producer` uses the `estimate` backend, and it uses that producer's estimate configuration and the request's `x-llm-d-*` headers. A request seen before Produce has recorded a block size is `unready`. Otherwise the class is a `hit` when the matched-block ratio reaches `hitMatchRatio` and the matched tokens reach `minMatchedTokens`, and a `miss` otherwise. The match is the longest prefix any indexed pod holds, taken per prompt and summed. Admission and scheduling are unchanged. The series are in [metrics](../../../../../../../docs/metrics.md#cache-class).
- `hitMatchRatio` (float, optional, default: `0.3`): Fraction of hashed blocks that must match for a `hit`. Read only when `classify` is true. Must be in `[0, 1]`. An omitted field uses the default; `0` is a configured value.
- `minMatchedTokens` (int, optional, default: `1024`): Matched-token floor for a `hit`. A prefix below this floor stays a `miss` even when its block ratio is high. Read only when `classify` is true. Must be `>= 0`. An omitted field uses the default; `0` is a configured value.
- `blockSize` (int, optional): Deprecated — character-based block size. Use `blockSizeTokens` instead.

**Configuration Examples:**

Standard single instance:
```yaml
plugins:
  - type: approx-prefix-cache-producer
    parameters:
      autoTune: true
      lruCapacityPerServer: 1000
```

Configuring multiple named instances (e.g., for tiered caching with different parameters):
```yaml
plugins:
  - name: gpuPrefixProducer
    type: approx-prefix-cache-producer
    parameters:
      autoTune: true
      capacityTiers: [hbm]
  - name: cpuPrefixProducer
    type: approx-prefix-cache-producer
    parameters:
      autoTune: true
      capacityTiers: [cpu]
      lruCapacityPerServer: 19200  # used until the model server reports its offload tier's capacity
  - name: gpuPrefixScorer
    type: prefix-cache-scorer
    parameters:
      prefixMatchInfoProducerName: gpuPrefixProducer
  - name: cpuPrefixScorer
    type: prefix-cache-scorer
    parameters:
      prefixMatchInfoProducerName: cpuPrefixProducer
```

---

## Related Documentation
- [Prefix Cache Scorer](../../../scheduling/scorer/prefix/README.md)
- [Prefix Cache Affinity Filter](../../../scheduling/filter/prefixcacheaffinity/README.md)
- [DisaggregatedSet Rollout Screener: Prefix Cache Affinity](../../screener/disaggregatedsetrollout/README.md#prefix-cache-affinity)

## Multi-cluster support

`multicluster-approx-prefix-cache-producer` is the cluster-scoped variant. Its indexer keys on endpoint identity, so over cluster-endpoints it tracks (cluster, block) and routes a repeated prefix back to its cluster. It hashes 64-token blocks, so a shared prefix must be at least about 64 tokens to match.
