# Utilization Detector Plugin

**Type:** `utilization-detector`

Reactive saturation detection and scheduling filter based on telemetry from LLM serving backends.

> [!NOTE]
> This plugin is enabled by default when flow control is enabled. You do not need to explicitly declare it in your configuration.

## What it does

This plugin uses a two-tier approach to manage average pool load and protect individual endpoints.

### Role in Flow Control (The Gatekeeper)
The detector implements the `SaturationDetector` interface to provide a utilization gradient, allowing the Flow Controller to apply proportional backpressure when the system is overloaded.

It relies on a "roofline model", evaluating both the queue depth and the KV cache utilization to find the most constrained resource for a given endpoint:

    EndpointScore = max(QueueDepth / QueueThreshold, KVCacheUsage / KVCacheThreshold, ProjectedKVCacheUsage)

With no pending dispatches, pool saturation is the average of the endpoint scores:

    PoolSaturation = Average(EndpointScore)

**Which term sets the saturation:** when an evaluation of a non-empty candidate list reads 1.0 or more, the detector logs `Saturation is at or above 1.0` with these keys:

- `stage`, `endpoints`, `saturation`: the stage evaluated, the number of candidate endpoints and the value returned.
- `queueDepth`, `kvCache`, `projectedKVCache`, `staleMetrics`: the part of `saturation` each term sets. An endpoint's score counts toward the largest of its three terms in `EndpointScore`, and equal terms count toward the one that comes first there. An endpoint scored as saturated for missing or stale metrics counts toward `staleMetrics`, so the four add up to `saturation`. An endpoint whose KV cache term is the largest adds nothing to `queueDepth`, whatever its queue depth. When requests waiting for placement raise the saturation, `queueDepth` is the queue estimate that includes them, and `kvCache` and `projectedKVCache` count only the endpoints the scheduling filter excludes on a KV cache term.
- `endpointsAtQueueDepthThreshold`, `endpointsAtKVCacheThreshold`, `endpointsAtProjectedKVCacheCapacity`: the number of endpoints with fresh metrics whose queue depth is at or above their resolved queue depth threshold, the number whose KV cache usage is at or above their resolved KV cache threshold, and the number whose `ProjectedKVCacheUsage` is at or above 1.0. An endpoint at several of these limits is in each of their counts.

With the default thresholds (5 and 0.95), two endpoints with empty queues and 95% KV cache usage and two endpoints with a queue depth of 5 and 10% KV cache usage both read 1.0. The first pair logs `queueDepth=0 kvCache=1 endpointsAtQueueDepthThreshold=0 endpointsAtKVCacheThreshold=2` and the second logs `queueDepth=1 kvCache=0 endpointsAtQueueDepthThreshold=2 endpointsAtKVCacheThreshold=0`.

The line is logged at most once every 30 seconds for each stage. An admission plugin such as `prefix-cache-aware-admitter` evaluates the endpoints kept for one request under the same stage name, so its evaluation can log the line for that interval, with `endpoints` below the size of the stage.

**Heterogeneous Deployments:** Because this detector calculates saturation as an unweighted average of individual endpoint scores, it treats all endpoints equally regardless of their physical capacity. In deployments with heterogeneous compute (e.g., mixing H100 and L4 nodes), a small, saturated endpoint has the exact same impact on global backpressure as a massive, saturated endpoint. Contrast this with the Concurrency Detector, which evaluates saturation as a single aggregate fraction, biasing toward larger endpoints.
*Note: Endpoints with missing or stale metrics are scored according to `stalenessPolicy`: as 100% saturated under `saturated`, or excluded from the pool average under `ignore` and `hold` (default). While no endpoint has fresh metrics, `hold` scores each with its last ones for `stalenessHoldDuration`. An empty candidate list reads 1.0 under each policy.*

**Operational dependency:** under `saturated`, a fleet-wide scrape outage pins
`flow_control_pool_saturation` at 1.0 and halts dispatch entirely. The `flow_control_stale_endpoints` gauge and a
rate-limited detector log distinguish this from genuine overload: stale endpoints read exactly 1.0, while genuine
oversubscription typically reads above 1.0. Select `saturated` where admitting requests without a backpressure
signal is worse than not serving them. Staleness also tends to correlate with
overload: a server too busy to serve its metrics endpoint is often the one that is saturated, so `ignore`
discounts the endpoints most likely to be overloaded from the backpressure signal. It excludes stale endpoints
from the saturation average as soon as they are stale and scores an all-stale pool at 0.0, consistent with the
Filter's fail-open fallback. Under `ignore`,
a fleet-wide scrape outage means dispatching with no backpressure signal at all; the stale-endpoints gauge and
detector log are the primary operational signal in that posture.

`hold`, the default, is between the two. While some endpoints have fresh metrics, it excludes the stale ones as `ignore` does. The
last scores of pods that stopped answering would show room that the live pods do not have. When no endpoint is fresh,
each keeps the score of its last scrape for `stalenessHoldDuration` and is then excluded. A short scrape gap of the
whole pool therefore neither halts dispatch nor drops the backpressure, and with an `inflight-load-producer` the queue
term still counts every request that is sent during the gap. A pool whose metrics EPP has never read dispatches, so a
wrong scrape path does not stop its traffic.

`stalenessPolicy` governs the `SaturationDetector` role only. The `Filter` role always drops stale candidates
and falls back to the original list when every candidate is stale, independent of this setting. Slow scrape
cadences should be tuned with `metricsStalenessThreshold` rather than `ignore`: if the poll interval is
longer than the staleness threshold, every sample reads stale between polls and `saturated` will block
dispatch almost continuously.

**Scrape-lag compensation:** `WaitingQueueSize` is scraped on a poller while the Flow Controller's dispatch loop runs far faster, so between two scrapes the queue term is stale-low and the gate would let the controller over-dispatch. When an `inflight-load-producer` is configured, the queue term is corrected by the in-flight requests the scrape does not yet reflect:

    Credit = max(0, InFlightRequests - (WaitingQueueSize + RunningRequestsSize))
    QueueScore = (WaitingQueueSize - DeferredQueueSize + Credit) / QueueThreshold

With the `flowControl` gate on and this detector gating dispatch, directly or as a child of a `max-saturation-detector`, the EPP adds the default `inflight-load-producer` when the detector reads it and it is not configured. A configuration whose `inFlightLoadProducerName` names a producer that is not configured is then rejected.

`InFlightRequests` is the producer's per-endpoint counter, incremented in `PreRequest` and decremented on request completion, so the correction already accounts for requests that returned since the last scrape. Endpoints without the attribute contribute zero credit. `DeferredQueueSize` is the `core-metrics-extractor` attribute for the queued requests that wait on a KV transfer in progress; endpoints whose engine config names no `deferredRequestsSpec` carry no such attribute, and a deferred count above the waiting queue (series scraped out of step) leaves the queue term unchanged.

**Requests waiting for placement.** A request released by flow control appears in no engine metric until it is placed, so the EPP replica that released it holds a reservation for it. The director releases the reservation after the `PreRequest` hooks finish. By then the configured in-flight producer has published the request to its endpoints; without a producer, the next engine scrape updates the queue. An error before placement also releases the reservation. When `flowControl.crossReplica` publishes band demand, the requests peer replicas released and have not placed yet count as reservations too, as of each peer's last publish. The in-flight producer's `syncCrossReplicaState` does not change this, because the scraped queue already covers the requests peers place. Without `flowControl.crossReplica`, each replica counts its own reservations alone.

The detector adds each reservation to the queue estimate as one queued request, so a pool with empty queues has at most `queueDepthThreshold x endpoints` requests between release and `PreRequest` at a time, 20 with four endpoints and a threshold of five. That bounds the dispatch rate at `queueDepthThreshold x endpoints / window`, where the window is the time a request spends between release and `PreRequest`, which includes a `token-producer` render call. A pool whose endpoints each complete more than `queueDepthThreshold` requests within one window is held below its capacity. Set `queueDepthThreshold` above that count for such a pool. The bound of `queueDepthThreshold x endpoints` holds for each EPP replica. Replicas that release within one publication cycle of each other have not read each other's requests, so a burst that reaches N replicas at once can release up to N times as many.

If a possible destination has a higher KV score, measured or projected, than queue score, its queue can grow to that score before its saturation increases. The pool score rises when the reservations exceed that difference, summed over the fresh endpoints the scheduling filter keeps. When fresh endpoints exist but the filter keeps none, it returns its original list and the detector sums the difference over all fresh endpoints. Under `hold`, when no endpoint is fresh, the filter also returns its original list, and the sum covers the held endpoints.

The detector reads pending dispatches before it samples the endpoints. From the in-flight producer's `PreRequest` until the director's release, a request can appear in both readings. Dispatch and in-flight eviction use the same saturation. With `enableEviction`, a gate that the queue estimate closes, reservations included, evicts a sheddable request for a waiting higher-priority one even while the engines have free slots.

In a disaggregated pool, the controller evaluates prefill and decode separately and gates on the higher score. Each stage uses the same pending count and its own endpoints. Interleaved endpoints count in both stages. With `stalenessPolicy: ignore`, the denominator is the number of fresh endpoints in that stage. With `hold` it is the same, or the number of held endpoints when none in that stage is fresh.

The correction rests on these assumptions:

- **`RunningRequestsSize` must be populated.** The subtraction of running requests is only sound when the metrics mapping defines `runningRequestsSpec` (defaults exist for vLLM and SGLang). A custom mapping without it leaves `RunningRequestsSize` at 0, and the credit over-counts by the running count.
- **In-flight view across EPP replicas.** `WaitingQueueSize + RunningRequestsSize` is engine-global. When a cross-replica syncer is configured and the producer's `syncCrossReplicaState` is true (the default), `InFlightRequests` is the sum over all EPP replicas, so the correction holds with multiple replicas. Without a syncer, or with `syncCrossReplicaState: false`, each replica sees only its own requests, the credit floors at 0, and the compensation is lost.

**Projected KV cache growth:** `KVCacheUsage` is the usage at the last scrape, and a running sequence takes more blocks as it decodes. Requests dispatched while the cache reads low can fill it later, and the engine then preempts running sequences. When the `inflight-load-producer` sets `kvGrowthMaxOutputTokens`, the score also covers what the running requests can still take:

    ProjectedKVCacheUsage = KVCacheUsage + KVGrowthTokens / KVCacheCapacity

- `KVGrowthTokens` is the producer's [KV cache growth](../../../requesthandling/dataproducer/inflightload/README.md) for the endpoint. Like `InFlightRequests`, it covers other EPP replicas' requests only when the producer's state is synced across replicas.
- `KVCacheCapacity` is the scraped block count times the block size (`cacheInfoSpec`, or `cacheBlockSizeSpec` and `cacheNumBlocksSpec`, in the metrics mapping).

The term is compared with the whole cache: it reaches 1.0 when the projected need equals the capacity, whatever `kvCacheUtilThreshold` is. It is zero for an endpoint with no projected growth. It is also zero for an endpoint whose capacity is not scraped, which the detector logs at most once every 30 seconds.

`KVGrowthTokens` is the growth beyond what the running requests hold, so a request's prompt enters the term through `KVCacheUsage`. Until a scrape shows the prompt of a dispatched request in `KVCacheUsage`, the term leaves out that prompt's uncached tokens.

### Role in Scheduling (The Traffic Shaper)
The detector implements the `Filter` interface to protect individual endpoints. It removes endpoints from candidate lists if their telemetry is stale, or if they exceed specific safety limits:

    MaxQueueLimit = QueueThreshold * (1 + Headroom)
    MaxKVCacheLimit = min(1.0, KVCacheThreshold * (1 + Headroom))

The queue depth compared against `MaxQueueLimit` includes the scrape-lag credit. An endpoint whose `ProjectedKVCacheUsage` reaches 1.0 is also removed; `Headroom` does not apply to it.

This approach allows the Flow Controller to manage average pool load, while the Scheduler retains the flexibility to burst above ideal targets (the "Headroom") to satisfy affinity or scoring objectives.

**Fail-Open Fallback:** To prevent complete routing failure, if *all* candidate endpoints are filtered out (i.e., the entire cluster is over the safety limits or stale), the filter softens and returns the original list of endpoints, allowing the scheduler's scorers to pick the least-bad option. Each such call increments the `utilization_detector_filter_fail_open_total` counter.

### Engines with a bounded queue

An engine with a cap on its waiting queue rejects a request that finds the queue full. `MaxQueueLimit` must not be above that cap: the filter would keep an endpoint whose engine rejects the request. SGLang with `--enable-priority-scheduling` can abort a waiting request of lower priority instead of the new one.

| Engine | Flag | Highest `MaxQueueLimit` |
|---|---|---|
| SGLang | `--max-queued-requests`, a cap for each data-parallel rank, ignored with `--disaggregation-mode prefill` or `decode` | The value times the ranks behind the endpoint |
| vLLM | `--max-num-queued-reqs`, a cap on the waiting and running requests of all engines behind the port | The value less `--max-num-seqs` times those engines |
| `llm-d-inference-sim` | `--max-waiting-queue-length` | The value |

With an `engine-capacity-extractor` configured, the filter compares `MaxQueueLimit` every 30 seconds with the cap on the command line of its candidate pods and logs a warning with both numbers, once for each distinct cap. The extractor is an Alpha plugin and needs `--allow-experimental-plugins`. This configuration keeps `MaxQueueLimit` at 6 for SGLang with `--max-queued-requests 8`:

```yaml
plugins:
- type: engine-capacity-extractor
- type: utilization-detector
  parameters:
    queueDepthThreshold: 5
    headroom: 0.2
```

A limit within the cap does not rule out every rejection: the filter returns all candidates when none passes, the queue depth can lag the engine's queue, and one data-parallel rank can fill its queue before the others.

### Per-endpoint thresholds

During a rollout that changes a model server's limits, or in a pool with different model server configurations, each endpoint can publish its own limits through the `core-metrics-extractor`. `Filter`, including its check against the engine's queue cap, and `Saturation` use the same resolved limits.

For each endpoint and each signal, the detector resolves the threshold in this order:

1. The value of the endpoint attribute named by `queueDepthThresholdAttribute` or `kvCacheUtilThresholdAttribute`, if that value is valid.
2. The configured `queueDepthThreshold` or `kvCacheUtilThreshold`.
3. The built-in default, 5 for queue depth and 0.95 for KV cache utilization.

A queue depth threshold attribute is valid when it is a positive finite number. A KV cache threshold attribute is valid when it is in (0, 1]. A missing, zero, negative, NaN, or infinite value, a KV cache value above 1, or a value of another type falls back to the detector threshold. The detector logs the first fallback once. `headroom` applies to the resolved thresholds, and the Filter KV cache limit remains capped at 1.0.

When endpoints have different queue thresholds, each endpoint's queue is divided by its own threshold, and requests waiting for placement are spread in proportion to the queue thresholds of the fresh endpoints that Filter keeps, or of all measured endpoints when none is routable. Leaving both attribute parameters empty keeps the configured thresholds for every endpoint.

Example for custom model servers that publish their limits as gauges:

```yaml
plugins:
- type: core-metrics-extractor
  parameters:
    engineConfigs:
      - name: my-custom-engine
        queuedRequestsSpec: "model_server:queue_size"
        runningRequestsSpec: "model_server:running_requests"
        kvUsageSpec: "model_server:kv_cache_usage_perc"
        customMetrics:
          - attributeKey: MaxWaitingRequests
            metricSpec: "model_server:max_waiting_requests"
            optional: true
          - attributeKey: MaxKVCacheUsage
            metricSpec: "model_server:max_kv_cache_usage"
            optional: true
- type: utilization-detector
  parameters:
    queueDepthThreshold: 2
    kvCacheUtilThreshold: 0.9
    queueDepthThresholdAttribute: MaxWaitingRequests
    kvCacheUtilThresholdAttribute: MaxKVCacheUsage
```

## Inputs consumed

The plugin consumes standard metrics from endpoints:
- `WaitingQueueSize` (Queue depth metric).
- `RunningRequestsSize` (Running requests metric, used by the scrape-lag credit).
- `KVCacheUsagePercent` (KV cache utilization metric).
- `CacheBlockSize` and `CacheNumBlocks` (KV cache capacity, used by the projected KV cache growth).
- `UpdateTime` (Timestamp used to calculate metric staleness).

It optionally consumes the `InFlightLoad` endpoint attribute of an `inflight-load-producer` for the scrape-lag credit and the projected KV cache growth, and the `EngineCapacity` attribute of the `engine-capacity-extractor` for the check of the queue limit. It also optionally consumes the threshold attributes named by `queueDepthThresholdAttribute` and `kvCacheUtilThresholdAttribute` when those parameters are set.

## Configuration

The plugin accepts JSON parameters decoding to the following fields:

- `queueDepthThreshold` (`int`): Target waiting queue depth limit. Serves as the "ideal" queue capacity for a single endpoint. Must be > 0. (Default: `5`)
- `kvCacheUtilThreshold` (`float64`): Target KV cache memory utilization limit, expressed as a fraction. Must be in `(0.0, 1.0]`. (Default: `0.95`)
- `metricsStalenessThreshold` (`string` / duration): Maximum age of metrics before an endpoint is considered stale. How stale endpoints are scored is controlled by `stalenessPolicy`. Must be > 0. (Default: `"200ms"`)
- `stalenessPolicy` (`string`): How endpoints with missing or stale metrics contribute to pool saturation: `"saturated"` scores them as fully saturated; `"ignore"` excludes them from the saturation average; `"hold"` excludes them too, except that while no endpoint has fresh metrics it scores each with its last ones for `stalenessHoldDuration`. (Default: `"hold"`)
- `stalenessHoldDuration` (`string` / duration): How long past `metricsStalenessThreshold` the `"hold"` policy scores an endpoint with its last metrics while none is fresh. Must be > 0, and only valid with `"hold"`. (Default: `"5s"`)
- `headroom` (`float64`): Allowed burst capacity above the ideal thresholds, expressed as a fraction (e.g., `0.2` for 20%). Must be >= 0.0. (Default: `0.0`)
- `inFlightLoadProducerName` (`string`): Name of the `inflight-load-producer` whose `InFlightLoad` attribute supplies the scrape-lag credit and the projected KV cache growth. Empty selects the default producer. (Default: `""`)
- `engineCapacityExtractorName` (`string`): Name of the `engine-capacity-extractor` whose `EngineCapacity` attribute holds the queue cap of each engine. Empty selects the instance named `engine-capacity-extractor`, the name an unnamed instance gets. (Default: `""`)
- `queueDepthThresholdAttribute` (`string`): Name of the scalar metric attribute published by `core-metrics-extractor` that holds an endpoint's queue depth threshold. See [Per-endpoint thresholds](#per-endpoint-thresholds). (Default: `""`)
- `kvCacheUtilThresholdAttribute` (`string`): Name of the scalar metric attribute published by `core-metrics-extractor` that holds an endpoint's KV cache utilization threshold. See [Per-endpoint thresholds](#per-endpoint-thresholds). (Default: `""`)

## Trade-offs

Unlike the Concurrency Detector, this approach operates as a closed-loop controller. It is immune to estimation divergence and reflects the actual performance limits of the continuous batching engine's memory manager. However, it suffers from two fundamental flaws of reactive systems:

1. **Telemetry Staleness (The Thundering Herd)**: Because it relies on asynchronous polling, the view of the endpoint state is perpetually delayed. A sudden burst of traffic can create a severe "thundering herd" condition, where the scheduler routes massive request volumes to a seemingly healthy endpoint before the next metric interval reveals it is completely saturated.
2. **Reactive Backpressure**: By definition, this detector only signals saturation after the inference engine is already under physical duress. It cannot preemptively shield an endpoint from an initial queue buildup; it can only throttle traffic after the physical limits have been breached and latency (TTFT/TPOT) has already degraded. The projected KV cache growth is the one term that rises before the cache fills.
