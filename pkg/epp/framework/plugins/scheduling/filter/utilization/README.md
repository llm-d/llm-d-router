# Utilization Filter Plugin

**Type:** `utilization-filter`

This plugin filters candidate endpoints by utilization metrics.

## What it does

For each scheduling cycle, the plugin evaluates the configured `conditions` against each candidate endpoint. Each condition caps one metric; an endpoint is kept only when it satisfies every condition, and dropped as soon as any condition's metric exceeds its `maxValue`. Multiple conditions therefore express an OR of overload rules: `conditions: [{running-requests <= 40}, {waiting-queue <= 0}]` drops an endpoint when it has more than 40 running requests or a `waiting-queue` value above 0.

Supported metrics:

- `active-requests` — the in-flight request count tracked by the EPP, produced by the `inflight-load-producer` data producer. The count covers every request the EPP has routed to the endpoint and not yet seen complete, so it includes both running and queued requests; the EPP does not distinguish the two.
- `heavy-prefills` — the number of in-flight heavy prefills tracked by the EPP, produced by the `inflight-load-producer` data producer when it sets `heavyPrefillTokenThreshold`. A request counts on the endpoint that executes its prefill when its uncached prompt tokens reach the threshold, until the prefill completes. Capping this metric keeps new cold prefills off endpoints already paying for a long uncached prefill.
- `running-requests` — the running request count reported by the model server.
- `waiting-queue` — the waiting queue size reported by the model server, less the `DeferredQueueSize` attribute of the [`core-metrics-extractor`](../../../datalayer/extractor/metrics/README.md): the queued requests that wait on a KV transfer in progress. An endpoint without the attribute, or with a count that is negative or above its waiting queue, keeps the full waiting queue size.
- `total-requests` — the sum of the running request count and the waiting queue size reported by the model server. The sum uses the raw waiting queue size and does not subtract `DeferredQueueSize`, so it includes queued requests that wait on a KV transfer.
- `kv-cache-utilization` — the KV cache usage fraction (0 to 1) reported by the model server.

Endpoints missing a metric are treated as having a zero value for it. When every endpoint is filtered out and `fallbackOnEmpty` is `true`, the original candidate list is returned unchanged, so the request can still be routed somewhere.

When `metricsStalenessThreshold` is set, an endpoint whose model-server metrics are missing or older than the threshold is also dropped, by the same rule as the [`utilization-detector`](../../../flowcontrol/saturationdetector/utilization/README.md) filter. Without it, an endpoint whose metrics stopped updating is judged by its last scraped values. If the metrics poll interval is longer than the threshold, every endpoint reads stale between polls, and the filter logs a warning at startup.

## Inputs consumed

When a condition uses `active-requests` or `heavy-prefills`, the plugin consumes `InFlightLoadDataKey` (`InFlightLoad`) — the per-endpoint in-flight load snapshot maintained by the `inflight-load-producer` data producer. When a condition uses `waiting-queue`, the plugin reads the optional `DeferredQueueSize` attribute. The model-server metrics are read directly from the endpoint's scraped metrics and need no producer.

## Configuration

| Parameter                  | Required | Description                                                                                     |
|----------------------------|----------|--------------------------------------------------------------------------------------------------|
| `conditions`               | yes      | List of metric caps; at least one. An endpoint must satisfy all of them to be kept.               |
| `conditions[].metric`      | yes      | One of `active-requests`, `heavy-prefills`, `running-requests`, `waiting-queue`, `total-requests`, `kv-cache-utilization`. |
| `conditions[].maxValue`    | yes      | Maximum metric value an endpoint may have and still pass the condition. Must be non-negative; for `kv-cache-utilization` it is a fraction and must be at most 1. |
| `metricsStalenessThreshold` | no      | Maximum age of an endpoint's model-server metrics, as a duration such as `2s`. Must be greater than 0. Unset by default, which turns the staleness check off. |
| `fallbackOnEmpty`          | no       | When `true`, return the unfiltered candidates if every endpoint was dropped. Default `false`.     |
| `inFlightLoadProducerName` | no       | `active-requests` and `heavy-prefills` only: name of the in-flight load producer instance to consume from. Defaults to the default producer. |

**Configuration Example:**
```yaml
plugins:
  - type: utilization-filter
    name: drop-overloaded-endpoints
    parameters:
      conditions:
        - metric: running-requests
          maxValue: 40
        - metric: waiting-queue
          maxValue: 0
        - metric: kv-cache-utilization
          maxValue: 0.8
      fallbackOnEmpty: true
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: drop-overloaded-endpoints
```

**Heavy-prefill cap example:**
```yaml
plugins:
  - type: inflight-load-producer
    parameters:
      heavyPrefillTokenThreshold: 8192
  - type: utilization-filter
    parameters:
      conditions:
        - metric: heavy-prefills
          maxValue: 1
      fallbackOnEmpty: true
schedulingProfiles:
  - name: prefill
    plugins:
      - pluginRef: utilization-filter
```

## See also

The `active-request-scorer` plugin and `endpoint-attribute-scorer` instances on `RunningRequestsSize`, `WaitingQueueSize`, and `KVCacheUsagePercent` are the scoring counterparts of this filter: instead of dropping endpoints, they rank them by the same signals, except that the `WaitingQueueSize` scorer ranks by the full waiting queue size. The `endpoint-attribute-filter` plugin filters by arbitrary custom metrics configured through the metrics extraction layer.
