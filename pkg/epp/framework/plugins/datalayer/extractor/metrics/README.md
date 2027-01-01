# Core Metrics Extractor

**Type:** `core-metrics-extractor`

> [!NOTE]
> This plugin is enabled by default together with `metrics-data-source`. You do not need to explicitly declare it in your configuration, but it can be disabled if metrics collection is unnecessary.

The Core Metrics Extractor is a data layer plugin responsible for extracting model server metrics from a data source and storing them as endpoint attributes. It supports multiple inference engines and can be configured to map engine-specific metric names to a standard set of internal keys.

## What it does

1.  Receives a `PrometheusMetricMap` from a metrics data source (e.g., `metrics-data-source`).
2.  Identifies the inference engine type of the endpoint (e.g., vLLM, SGLang, Triton) using a Pod label.
3.  Looks up the metric specifications for that engine.
4.  Extracts values for standard metrics:
    -   **Waiting Queue Size**: Number of requests waiting in the engine's queue.
    -   **Running Requests Size**: Number of requests currently being processed.
    -   **KV Cache Usage**: Percentage of KV cache currently utilized.
    -   **LoRA Adapters**: Information about active and waiting LoRA adapters.
    -   **Cache Configuration** (optional): Block size and total number of GPU blocks. Absent families or unmatched series for `cacheInfoSpec`, `cacheBlockSizeSpec`, or `cacheNumBlocksSpec` leave existing fields unchanged without emitting an extraction error (logged once at default verbosity and at `TRACE` thereafter), while malformed values (`NaN`/`Inf`, unsupported types, or non-integer labels) still fail extraction.
    -   **Offload-extended KV cache capacity** (optional): The token capacity of a host-memory KV cache tier (`cacheTotalTokensSpec`, read from a label when `cacheTotalTokensLabelName` is set) and whether the engine has offloaded KV cache at all (`cacheOffloadDetectionSpec`, true while the metric is above zero). The built-in configs read SGLang's `sglang:hicache_host_total_tokens` and vLLM's `cpu_kv_cache_size_tokens` label on `vllm:kv_offload_config_info`, and detect vLLM offloading from `vllm:kv_offload_total_bytes_total`. A scrape without these families is not an extraction error (logged once at default verbosity and at `TRACE` thereafter). See [TotalKVCacheTokens](../../../../../../../docs/plugin-metric-protocol.md#totalkvcachetokens-optional).
    -   **Tiered Offloading** (optional): vLLM KV cache tiering metrics (`kv_offload_tiering_*`, vLLM 0.28.0 or later) when vLLM is configured with `TieringOffloadingSpec`. Skipped without an extraction error on non-tiering deployments.
5.  Stores these values as attributes on the endpoint, making them available to scheduling plugins.

### Families with several series

A model server that runs several engines in one Pod exposes one series per engine, distinguished by a label such as `engine`. vLLM data parallelism with internal load balancing is one example. The pod-level attributes cover every series that matches the metric spec:

-   `WaitingQueueSize` and `RunningRequestsSize` are the sum over the matching series, so both count requests for the whole Pod. The utilization detector's scrape-lag credit compares their sum with the Pod's in-flight request count, and queue-depth thresholds apply to the Pod total. For the built-in `sglang` config, when matching series carry `dp_rank` alongside intra-shard parallelism labels (`pp_rank`, `tp_rank`, `moe_ep_rank`, such as with `--enable-metrics-for-all-schedulers`), summing collapses replicas sharing all other labels to the lowest `(pp_rank, tp_rank, moe_ep_rank)` tuple so each logical data-parallel shard is counted once while preserving distinct shards on Attention-DP builds that omit `dp_rank`.
-   `KVCacheUsagePercent` is the maximum over the matching series: the engine closest to its limit describes the Pod, and the value stays a fraction.
-   `KvCacheMaxTokenCapacity` is the maximum over the matching series, in line with the block count, which is read from one series: each engine's offload tier is sized for that engine, and the prefix cache index is sized per engine's cache.
-   The tiered offloading attributes are the sum over the matching series, so they cover every engine rank of the Pod. Series of the primary tier (`tier="0:primary"`) are never included.
-   The NIXL failure counters are the sum over the matching series, so they cover every engine of the Pod.
-   The SGLang disaggregated queue attributes (`sglang_decode_prealloc_queue_reqs`, `sglang_prefill_bootstrap_queue_reqs`, and `sglang_prefill_inflight_queue_reqs`) are the sum over the matching series, so they cover every engine rank of the Pod. Under `--enable-metrics-for-all-schedulers` with intra-shard parallelism (`TP > 1` or `PP > 1`), custom metrics use plain `sum` aggregation rather than intra-shard replica deduplication.

An endpoint that is one of several data-parallel ranks behind its Pod's port (see [Data-parallel ranks behind one port](../../../../../../../docs/data-parallel-ranks.md)) reads only its own rank's series. The extractor drops every series whose rank label names a different rank than the endpoint's data-parallel rank, then applies the rules above to the series left, which is the rank's own value for each per-engine family. Series without the rank label are kept. The engine config's `rankLabelName` sets the rank label; the built-in `vllm` config uses `engine` and the `sglang` config uses `dp_rank`, and the other built-in configs set none, so their rank endpoints read the combined Pod values.

Multi-port pools whose ranks share one scraped `/metrics` port can enable per-rank filtering with `filterByRank: true`. For example, an SGLang Rust server pool serves gRPC on per-rank ports and exposes all ranks on rank 0's HTTP port. Pair `metrics-data-source` `port` with `filterByRank: true` so each rank endpoint reads only its own `dp_rank` series.

A family with a single matching series yields that series' value. A NaN or infinite value on any matching series fails the extraction of that attribute, which keeps its previous value. LoRA, cache configuration, and `customMetrics` entries without `aggregation` read one series. A `customMetrics` entry with `aggregation: sum` adds every matching series.

## Attributes produced

The plugin populates several standard fields on the endpoint's `Metrics` struct:

-   `WaitingQueueSize` (int)
-   `RunningRequestsSize` (int)
-   `KVCacheUsagePercent` (float64)
-   `MaxActiveModels` (int)
-   `ActiveModels` (map[string]int)
-   `WaitingModels` (map[string]int)
-   `UpdateTime` (time.Time)

The three scalar load and utilization metrics (`WaitingQueueSize`, `RunningRequestsSize`, and `KVCacheUsagePercent`) are also published to the endpoint's attribute map (`ep.GetAttributes()`) as `ScalarMetricValue` under `ScalarMetricDataKey`, so `endpoint-attribute-scorer` and `endpoint-attribute-filter` can consume them directly without duplicating them in `customMetrics`. When a `customMetrics` entry uses one of those built-in keys as its `attributeKey`, that entry exclusively owns the attribute on `ep.GetAttributes()` while the built-in spec continues to populate `Metrics`.

An engine config may name a `deferredRequestsSpec`: the queued requests that wait on a KV transfer in progress. The extractor publishes it as the `DeferredQueueSize` scalar attribute, 0 on a scrape without the series or with a non-finite one, and leaves `WaitingQueueSize` as the queue total. The `utilization-detector` subtracts `DeferredQueueSize` from its queue-depth term. The built-in `vllm` config reads `vllm:num_requests_kv_fetch_by_stage{stage="in_progress"}`, which vLLM publishes from v0.32.0 on engines with a KV consumer role (`kv_consumer` or `kv_both`); on other vLLM engines the attribute is 0. Requests whose transfer has not started or has finished, and requests that wait on a LoRA slot or a grammar compile, are not counted and stay in the queue-depth term. An `engineConfigs` entry named `vllm` replaces the built-in config, so set `deferredRequestsSpec` there to keep the attribute.

The extractor also publishes the `EffectiveWaitingQueueSize` scalar attribute: `Metrics.WaitingQueueSize` less the `DeferredQueueSize` attribute, the value that `utilization-filter` compares for `waiting-queue`. It equals the full waiting queue when the endpoint has no `DeferredQueueSize`, or has one that is negative or above the waiting queue. It is absent until a scrape reports the waiting queue. A `customMetrics` entry with this `attributeKey` owns the attribute.

### Scalar samples

`Metrics` fields and scalar attributes keep their last valid value when a later scrape lacks the metric, and `UpdateTime` advances when a scrape extracts any metric. A consumer that needs to know whether one metric is current reads its `ScalarSample`, which holds the last valid value and the time of the scrape that observed it:

-   `GetMetrics().ScalarSample(field)` for `WaitingQueueSize`, `RunningRequestsSize`, and `KVCacheUsagePercent`, declared in `Consumes()` as `ScalarSampleDataKey(field)`.
-   `GetMetrics().CustomScalarSample(attributeKey)` for each `customMetrics` entry, declared as `CustomScalarSampleDataKey(attributeKey)`.

A scrape that observes a valid value records it with the same time it writes to `UpdateTime`. A missing metric, a NaN or infinite value, and a failed poll leave the sample unchanged, so `ScalarSample.FreshWithin(maxAge)` turns false once `maxAge` passes. A `ScrapeTime` older than `UpdateTime` shows that a later scrape extracted other metrics without this one. When the endpoint resolves to a different engine mapping, its samples are discarded. The `Metrics` fields and the scalar attributes are not reset: they keep the previous mapping's values until the new mapping observes each metric, so a consumer that must not act on them reads the sample instead.

The built-in `vllm` config also stores the NIXL KV transfer failure counters as scalar attributes. vLLM reports them only when it runs with the NixlConnector, and an endpoint that has never reported them carries none of these attributes.

| Attribute | vLLM metric | Counted on |
|---|---|---|
| `NixlFailedTransfers` | `vllm:nixl_num_failed_transfers_total` | The endpoint reading the KV cache (decode). |
| `NixlFailedNotifications` | `vllm:nixl_num_failed_notifications_total` | The endpoint reading the KV cache (decode). |
| `NixlKVExpiredRequests` | `vllm:nixl_num_kv_expired_reqs_total` | The endpoint that produced the KV cache (prefill). |

The EPP exposes the same values per endpoint, see [Inference pool metrics](../../../../../../../docs/metrics.md#inference-pool).

When tiered offloading metrics are detected, the following scalar metric attributes are also produced (stored via `ScalarMetricDataKey`):

-   `tiering_chunk_hits` (float64)
-   `tiering_chunk_queries` (float64)
-   `tiering_read_bytes` (float64)
-   `tiering_read_time` (float64)
-   `tiering_promotion_failures` (float64)
-   `tiering_allocation_failures` (float64)

vLLM 0.28.0 or later reports these counters, and only when it runs with `TieringOffloadingSpec`. vLLM creates each series on its first event, so an endpoint that offloads can still lack some of them, for example the failure counters until the first failure. An attribute without a series stays unset, or keeps its last value if its series was reported before. A plugin sees an unset attribute as missing: `endpoint-attribute-scorer` scores the endpoint `0.0`, and `endpoint-attribute-filter` keeps or drops it according to `onMissing`.

No built-in plugin reads these attributes by default. `endpoint-attribute-scorer` and `endpoint-attribute-filter` read them through `attributeKey`. The values are cumulative counters.

The built-in `vllm` config stores the number of open WebSocket connections as the `ActiveWebSockets` scalar attribute, read from `vllm:websocket_connections_active`. vLLM reports this metric only when the served model supports the realtime endpoint (`/v1/realtime`). An endpoint that has never reported it has no `ActiveWebSockets` attribute. To drop endpoints above a connection limit, use the [endpoint attribute filter](../../../scheduling/filter/endpointattribute/README.md) with `attributeKey: ActiveWebSockets`.

The built-in `sglang` config stores the number of decode requests waiting on KV preallocation as the `sglang_decode_prealloc_queue_reqs` scalar attribute (`SGLangDecodePreallocQueueReqsDataKey`), read from `sglang:num_decode_prealloc_queue_reqs{priority=""}` with `aggregation: sum` and `optional: true`. SGLang reports this metric only on disaggregated decode workers; unified and prefill-only workers omit it without an extraction error, and an endpoint that has never reported it has no `sglang_decode_prealloc_queue_reqs` attribute. Consumers can read it via `endpoint-attribute-scorer` (`attributeKey: sglang_decode_prealloc_queue_reqs`) or `endpoint-attribute-filter` (`attribute: sglang_decode_prealloc_queue_reqs`).

Similarly, the built-in `sglang` config stores two disaggregated prefill queue gauges as optional scalar attributes (both with `aggregation: sum` and `optional: true`):

| Attribute | SGLang metric | Reported on |
|---|---|---|
| `sglang_prefill_bootstrap_queue_reqs` | `sglang:num_prefill_bootstrap_queue_reqs{priority=""}` | Disaggregated prefill workers (bootstrap handshake queue). |
| `sglang_prefill_inflight_queue_reqs` | `sglang:num_prefill_inflight_queue_reqs{priority=""}` | Disaggregated prefill workers (in-flight KV transfer queue). |

Unified and decode-only workers omit both gauges without an extraction error, and an endpoint that has never reported them carries neither attribute. Consumers can read them via `endpoint-attribute-scorer` or `endpoint-attribute-filter`.

### Scrapes shared between EPP replicas

With `syncCrossReplicaState: true`, each EPP publishes its last scrape of an endpoint under an `OwnershipSingleOwner` key. The other EPPs apply it as if they had scraped the endpoint themselves: the `Metrics` fields, the scalar attributes and the scalar samples. Of two observations of one metric the later counts, whichever EPP made it, so a metric missing from a scrape keeps its last value and the time of that value. An EPP publishes only what it scraped itself, and stops once a later scrape of a peer was applied. A scrape read with another engine mapping is ignored.

An applied scrape is dated on the receiving EPP's clock: its first arrival minus the age it had when it was published. The publishing EPP measures that age, so clock skew between replicas has no effect. The date is later than the real scrape by the time the value spent in transit. Publishing a scrape again does not change its date, so the metrics go stale once their publisher stops scraping. An EPP that starts after that can date an old scrape too late, by up to a second or half its age.

### One scrape per endpoint

With `syncCrossReplicaState: true` and peer discovery (`dataLayer.discovery.peers`), the EPPs also split the scrapes between them: one EPP scrapes each `/metrics` URL, instead of all of them. A rendezvous hash of the URL ranks the EPPs, and the first one scrapes it. Every other EPP leaves the URL to those that rank before it, until the last scrape it got from them is older than the fallback time:

    max(2 * scrape interval, scrape interval + 2 * dataLayer.crossReplica.syncInterval)

That is 450ms at the default intervals (50ms and 200ms), and 100ms at the `20ms` that the Helm charts set for `p2p-syncer`. When the first EPP dies, the second one replaces it at the full rate, and the others follow the second. An EPP that gets nothing from those before it scrapes for itself, for example while the replicas run different engine configs.

-   The peer discovery has to report the ID of the EPP itself, as `k8s-peer-discovery` does. Without it, every EPP scrapes every endpoint.
-   All extractors of the data source have to share their scrapes. If another extractor is bound to it, by the configuration or by a plugin, every EPP scrapes every endpoint.
-   Startup and `--validate-config` fail if `--metrics-staleness-threshold`, or the `metricsStalenessThreshold` of a `utilization-detector` or `utilization-filter`, is not above the fallback time. `utilization-detector` defaults to `200ms`. Leave some room above it: a scrape that arrives is applied at the next sync, so metrics get about as old as the fallback time while nothing fails, and one scrape interval older when an EPP dies.
-   Only the EPP that scrapes an engine sees at once that it stops answering. The others poll it after the fallback time, and an `endpoint-health-filter` whose `pollSource` is this source counts their failures from then on.
-   `llm_d_epp_datalayer_polls_total` counts the polls that an EPP made itself.

## Configuration

The plugin config supports:

-   `engineLabelKey`: The Pod label key used to identify the engine type. Defaults to `llm-d.ai/engine-type`.
-   `defaultEngine`: The engine type to use if the label is missing. Defaults to `vllm`.
-   `filterByRank`: Filter scraped families to each endpoint's `RankIndex` by `rankLabelName`, even when endpoints use distinct ports. Defaults to `false`. Set to `true` when multi-port ranks share one scraped `/metrics` port.
-   `syncCrossReplicaState`: Publish the metrics this replica scrapes to the other EPP replicas and apply theirs, when `dataLayer.crossReplica` names a syncer. With peer discovery, one replica scrapes each endpoint. Defaults to `false`. See [Scrapes shared between EPP replicas](#scrapes-shared-between-epp-replicas) and [One scrape per endpoint](#one-scrape-per-endpoint).
-   `engineConfigs`: A list of engine-specific metric specifications.
    Each engineConfig can set `rankLabelName`, the label naming the data-parallel rank of a series (see [Families with several series](#families-with-several-series)).
    Each engineConfig can include `customMetrics` entries.
    Each entry maps a scalar metric selector to an endpoint attribute key.
    Gauge, counter, and untyped samples are supported. Histogram and summary
    families are extraction errors; select a scalar series such as `_sum` or
    `_count` instead. An unsupported type keeps the attribute's previous value,
    or leaves it unset if no value has been extracted.
    A source metric missing from the scrape is an extraction error unless its
    `customMetrics` entry sets `optional: true`, which skips that entry for
    the scrape (logging once at default verbosity and at `TRACE` thereafter).
    A selector supports exact matches (`label="value"`) and exclusions (`label!="value"`).
    As in PromQL, a value may be double-, single- or backtick-quoted, and a quoted value may contain `,`, `=` or `}`. Double- and single-quoted values take Go escape sequences (so `"C:\\temp"` is needed for a literal backslash) and cannot span lines; backtick-quoted values are raw. An unquoted value that starts with `=` or `~` must be quoted.
    Configuration fails to load if a selector repeats the same label and operator with different values.
    As in PromQL, a series without the label has the value `""`, so `label=""` selects it.
    Without `aggregation`, the extractor reads the latest matching series.
    With `aggregation: sum`, the extractor adds the values of every Prometheus series that matches metricSpec.
    An engineConfig named after a built-in engine replaces that built-in config, including its `customMetrics`.
    Only the built-in vLLM config includes the tiering counters. Other built-in engine configs do not extract them. An engine that exposes equivalent metrics can configure them with `customMetrics` entries.

### Built-in Engine Configurations

The plugin comes with built-in support for the following engines:
-   `vllm`
-   `vllm-omni`
-   `sglang`
-   `atom`
-   `trtllm-serve`
-   `triton-tensorrt-llm`

To correctly establish the mapping, model server Pods should be labeled using the `engineLabelKey` with the engine type as follows:

```yaml
metadata:
  labels:
    llm-d.ai/engine-type: vllm # other options: vllm-omni, sglang, atom, trtllm-serve, triton-tensorrt-llm, triton 

```

### Custom Engine Configuration Example

```yaml
type: core-metrics-extractor
parameters:
  engineConfigs:
    - name: "my-custom-engine"
      queuedRequestsSpec: "custom_queue_size{status=waiting}"
      runningRequestsSpec: "custom_running_size"
      kvUsageSpec: "custom_cache_utilization"
      customMetrics:
        - attributeKey: "custom.queue_depth"
          metricSpec: "custom_queue_depth{tier=gold}"
```

and the model server deployment Pods should have the label:

```yaml
metadata:
  labels:
    llm-d.ai/engine-type: my-custom-engine

```

### vLLM Tiered Offloading Configuration

The built-in vLLM selectors for the five tier-labeled counters exclude `tier="0:primary"` and use `aggregation: sum`.
Each attribute is the sum over all secondary tiers and engine ranks.
The allocation-failure counter has no `tier` label and also uses `aggregation: sum`.
Deployments that need these totals need no override.

To read the tiers separately, define a vLLM entry in `engineConfigs` with one `customMetrics` item for each tier,
and name the tier in each selector. To read the primary tier's lookup counters, use a `customMetrics` selector that names
`tier="0:primary"`.

vLLM does not label `vllm:kv_offload_tiering_promotion_allocation_failures_total`
with a tier, so its selector must not name one. A selector that names a tier
never matches it, and `tiering_allocation_failures` stays unset.

vLLM builds the label as `{position}:{type}`, where `position` is the entry's
index in `secondary_tiers` plus one and `type` is that entry's `type` string.
The types built into vLLM 0.28.0 are `fs`, `p2p`, `obj` (S3-compatible stores)
and `example`; later vLLM versions also build in `kvcr`. An out-of-tree tier
reports the `type` it declares. Ordering decides the number, so
`secondary_tiers: [p2p, fs]` reports `1:p2p` and `2:fs`, and the specs here must
mirror the deployed order.

> [!NOTE]
> Overriding `engineConfigs` for `"vllm"` replaces the entire built-in
> config, so all standard metric specs must be re-specified alongside the
> tiering entries.

```yaml
type: core-metrics-extractor
parameters:
  engineConfigs:
    - name: "vllm"
      # Standard specs (required, since overriding replaces the built-in config)
      queuedRequestsSpec: "vllm:num_requests_waiting"
      deferredRequestsSpec: 'vllm:num_requests_kv_fetch_by_stage{stage="in_progress"}'
      runningRequestsSpec: "vllm:num_requests_running"
      kvUsageSpec: "vllm:kv_cache_usage_perc"
      loraSpec: "vllm:lora_requests_info"
      cacheInfoSpec: "vllm:cache_config_info"
      cacheTotalTokensSpec: "vllm:kv_offload_config_info"
      cacheTotalTokensLabelName: "cpu_kv_cache_size_tokens"
      cacheOffloadDetectionSpec: "vllm:kv_offload_total_bytes_total"
      # Per-tier offloading specs
      customMetrics:
        - attributeKey: "tiering_chunk_hits_fs"
          metricSpec: "vllm:kv_offload_tiering_chunk_hits_total{tier=\"1:fs\"}"
          aggregation: sum
          optional: true
        - attributeKey: "tiering_chunk_hits_p2p"
          metricSpec: "vllm:kv_offload_tiering_chunk_hits_total{tier=\"2:p2p\"}"
          aggregation: sum
          optional: true
        - attributeKey: "tiering_chunk_hits_obj"
          metricSpec: "vllm:kv_offload_tiering_chunk_hits_total{tier=\"3:obj\"}"
          aggregation: sum
          optional: true
```

### vLLM CPU-Only Offloading

The metrics of `CPUOffloadingSpec` (
`vllm:kv_offload_cpu_cache_usage_perc`,
`vllm:kv_offload_cpu_cache_write_usage_perc`,
`vllm:kv_offload_cpu_cache_read_usage_perc`,
`vllm:kv_offload_store_bytes_total`,
`vllm:kv_offload_load_bytes_total`
) are not extracted by default. Add the ones you need as `customMetrics` entries:

```yaml
type: core-metrics-extractor
parameters:
  engineConfigs:
    - name: "vllm"
      # Standard specs (required, overriding replaces the built-in config)
      queuedRequestsSpec: "vllm:num_requests_waiting"
      deferredRequestsSpec: 'vllm:num_requests_kv_fetch_by_stage{stage="in_progress"}'
      runningRequestsSpec: "vllm:num_requests_running"
      kvUsageSpec: "vllm:kv_cache_usage_perc"
      loraSpec: "vllm:lora_requests_info"
      cacheInfoSpec: "vllm:cache_config_info"
      cacheTotalTokensSpec: "vllm:kv_offload_config_info"
      cacheTotalTokensLabelName: "cpu_kv_cache_size_tokens"
      cacheOffloadDetectionSpec: "vllm:kv_offload_total_bytes_total"
      customMetrics:
        - attributeKey: "cpu_offload_usage"
          metricSpec: "vllm:kv_offload_cpu_cache_usage_perc"
```

## Multi-cluster support

`multicluster-metrics-extractor` is the cluster-scoped variant. It reads only a pool's aggregate metrics into the `llm-d.ai/multicluster-*` attributes that the multicluster scorers and `multicluster-rendezvous-filter` read, rather than running per-pod engine extraction. Pair it with `multicluster-metrics-data-source`. See the [wiring example](../../../README.md#example).

| Pool metric (parameter) | Attribute | Notes |
| --- | --- | --- |
| `llm_d_epp_average_kv_cache_utilization` (`kvCacheUtilizationMetric`) | `llm-d.ai/multicluster-kv-cache-utilization` | |
| `llm_d_epp_average_queue_size` (`queueSizeMetric`) | `llm-d.ai/multicluster-queue-size` | |
| `llm_d_epp_ready_endpoints` (`readyEndpointsMetric`) | `llm-d.ai/multicluster-ready-endpoints` | Optional. A new count applies after holding 5 min (from 0: 30 s); a drop to 0 at once; missing for 5 min: -1 (not reported) |
| `llm_d_epp_flow_control_queue_size` (`flowControlQueueMetric`), `llm_d_epp_flow_control_request_queue_duration_seconds` (`flowControlWaitMetric`) | `llm-d.ai/multicluster-flow-control` | Optional. Per priority: requests held, mean wait of requests dispatched, expired (`EvictedTTL`) or cancelled while queued (`EvictedContextCancelled`) in the last 30 s, predicted wait (see `FlowControlBand.PredictedWait`), last dispatch time. Each series is diffed on its own, so a deleted idle flow is not a counter reset. When the pool exports the `llm_d_epp_flow_control_replicas_*` gauges (its EPP replicas share flow control state through `flowControl.crossReplica`), the bands come from those instead, so any replica's scrape reads the whole pool; the predicted wait stays the scraped replica's own |
| (written on every scrape that reads a pool aggregate) | `llm-d.ai/multicluster-metrics-updated-at` | Unix seconds; readers treat an old value as a cluster that stopped answering |
