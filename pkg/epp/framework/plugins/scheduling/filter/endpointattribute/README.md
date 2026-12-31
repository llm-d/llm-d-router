# Endpoint Attribute Filter Plugin

**Type:** `endpoint-attribute-filter`

This plugin filters candidate endpoints by a single configured numeric endpoint attribute.

## What it does

For each scheduling cycle, the plugin reads the configured attribute (`attributeKey`) from each candidate endpoint and keeps only the endpoints whose value satisfies the configured algorithm. Four algorithms are supported:

| Algorithm | Description |
|-----------|-------------|
| `threshold` | Compare each endpoint against a fixed value using a comparison operator. |
| `range` | Keep endpoints whose value falls within an inclusive `[min, max]` range. |
| `topK` | Keep the K best endpoints by attribute value; endpoints tied with the K-th value are all kept. |
| `percentile` | Keep endpoints at or above (or at or below) a computed percentile of the candidate values. |

### `threshold`

An endpoint is kept when

$$\text{value(endpoint)} \; \langle op \rangle \; \text{threshold.value}$$

is true for the configured `threshold.operator`.

### `range`

An endpoint is kept when

$$\text{range.min} \leq \text{value(endpoint)} \leq \text{range.max}$$

This is more convenient than two separate `threshold` filters (`GreaterThan` + `LessThan`) and correctly expresses "within range" as a single condition. Useful for mixed-model deployments where a request must only be routed to endpoints whose context-length capacity is within a required window.

### `topK`

Endpoints are ranked by their attribute value and the K highest (when `higherIsBetter: true`) or lowest (when `higherIsBetter: false`) are kept. Endpoints tied with the K-th value are all kept, so a tie can keep more than K endpoints — within a tie the attribute carries no information, so the choice is left to the downstream scorers. When K exceeds the number of endpoints with the attribute, all of them are kept.

Useful at fleet scale to narrow the candidate set before expensive scorers run, reducing per-request scorer compute.

### `percentile`

Endpoints are sorted ascending by attribute value, and the nearest-rank percentile cutoff is computed as the value at position `ceil(P/100 * N)` (1-based) in the sorted array. When `higherIsBetter: true`, endpoints with value >= cutoff are kept; when `higherIsBetter: false`, endpoints with value <= cutoff are kept.

Unlike a fixed `threshold`, the percentile cutoff adapts to the current candidate distribution—useful under dynamic load where absolute thresholds become ineffective.

### Policies for missing attributes and empty results

These policies apply to all four algorithms:

- **`onMissing`** — what happens to an endpoint that does not have the attribute: `Pass` keeps it (the default), `Fail` drops it. For `topK` and `percentile`, missing-attribute endpoints are excluded from ranking and then kept or dropped according to this policy.
- **`fallbackOnEmpty`** — when every endpoint is filtered out and this is `true`, the original candidate list is returned unchanged, so the request can still be routed somewhere. Default `false`.

Choose `onMissing` by what a missing attribute means:

- **Load metrics** (`WaitingQueueSize`, `EffectiveWaitingQueueSize`, `RunningRequestsSize`, `KVCacheUsagePercent`) are published only after an endpoint's first successful scrape, so an endpoint without the attribute has unknown load. Use `Fail` with `fallbackOnEmpty: true`, which still routes requests before any endpoint has been scraped. With `Pass`, an unscraped endpoint stays in while loaded endpoints are dropped, and can receive all of the traffic.
- **Attributes that some endpoints do not publish by design**: use `Pass` to keep those endpoints.

> [!WARNING]
> `ActiveRequests` is published by the [`inflight-load-producer`](../../../requesthandling/dataproducer/inflightload/README.md). If that producer is not running, no endpoint has the attribute and the filter keeps every endpoint, with the default `onMissing: Pass` and also with `onMissing: Fail` and `fallbackOnEmpty: true`. With `onMissing: Fail` alone it drops every endpoint. The configuration is still valid: when the filter keeps every endpoint, the only sign is the startup log message `optional data key has no producer`. The EPP can create the producer for other plugins, such as `active-request-scorer`, but not for this filter. List `inflight-load-producer` under `plugins` and set the filter's `producer` to its name.

The attribute is a numeric `ScalarMetricValue` endpoint attribute. With `producer` unset it reads a built-in scalar metric (`WaitingQueueSize`, `EffectiveWaitingQueueSize`, `RunningRequestsSize`, `KVCacheUsagePercent`) or a `customMetrics` entry of the core metrics extractor (see the [metrics extractor](../../../datalayer/extractor/metrics/README.md)); set `producer` to read the attribute of another plugin, such as `ActiveRequests` of the [in-flight load producer](../../../requesthandling/dataproducer/inflightload/README.md) or `GPUUtilization` of the [DCGM extractor](../../../datalayer/extractor/dcgm/README.md).

## Inputs consumed

The plugin consumes:

- the configured `attributeKey` (`ScalarMetricValue`)

## Configuration

| Parameter                       | Required | Description                                                                              |
|---------------------------------|----------|------------------------------------------------------------------------------------------|
| `attributeKey`                  | yes      | Endpoint attribute to read, e.g. `RunningRequestsSize` or `custom.queue_depth`.          |
| `producer`                      | no       | Plugin publishing the attribute. Omitted defaults to the core metrics extractor; set to e.g. `dcgm-extractor` to read another producer's attribute, or to `""` for a producer-agnostic attribute. An `attributeKey` containing `/` is rejected unless `producer` is set explicitly. |
| `onMissing`                     | no       | `Pass` (default) or `Fail` — keep or drop endpoints missing the attribute.                |
| `fallbackOnEmpty`               | no       | When `true`, return the unfiltered candidates if every endpoint was dropped. Default `false`. |
| `algorithm.type`                | yes      | One of `threshold`, `range`, `topK`, or `percentile`.                                     |

### `threshold` parameters

| Parameter                       | Required | Description                                                                              |
|---------------------------------|----------|------------------------------------------------------------------------------------------|
| `algorithm.threshold.operator`  | yes      | `LessThan`, `LessThanOrEqual`, `GreaterThan`, `GreaterThanOrEqual`, `Equal` or `NotEqual`. |
| `algorithm.threshold.value`     | yes      | The value compared against the endpoint's attribute.                                      |

### `range` parameters

| Parameter                | Required | Description                                                                              |
|--------------------------|----------|------------------------------------------------------------------------------------------|
| `algorithm.range.min`    | yes      | Minimum value (inclusive). Must be <= `max`.                                              |
| `algorithm.range.max`    | yes      | Maximum value (inclusive). Must be >= `min`.                                              |

### `topK` parameters

| Parameter                       | Required | Description                                                                              |
|---------------------------------|----------|------------------------------------------------------------------------------------------|
| `algorithm.topK.k`              | yes      | Number of endpoints to keep. Must be a positive integer. Ties at the K-th value are all kept, so more than K may survive.   |
| `algorithm.topK.higherIsBetter` | yes      | `true` keeps the K highest values; `false` keeps the K lowest. No default: omitted `true`-intent configs would silently invert under Go's bool zero value. |

### `percentile` parameters

| Parameter                          | Required | Description                                                                              |
|------------------------------------|----------|------------------------------------------------------------------------------------------|
| `algorithm.percentile.percentile`   | yes      | Percentile cutoff in `[0, 100]`.                                                          |
| `algorithm.percentile.higherIsBetter` | yes     | `true` keeps endpoints >= the percentile cutoff; `false` keeps those <= it. No default: omitted `true`-intent configs would silently invert under Go's bool zero value.   |

**Configuration Example (threshold):**
```yaml
plugins:
  - type: endpoint-attribute-filter
    name: drop-loaded-endpoints
    parameters:
      attributeKey: "RunningRequestsSize"
      onMissing: "Fail"
      fallbackOnEmpty: true
      algorithm:
        type: "threshold"
        threshold:
          operator: "LessThan"
          value: 10
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: drop-loaded-endpoints
```

**Configuration Example (threshold on in-flight requests):**
```yaml
plugins:
  - type: inflight-load-producer
  - type: endpoint-attribute-filter
    name: drop-busy-endpoints
    parameters:
      attributeKey: "ActiveRequests"
      producer: "inflight-load-producer"
      fallbackOnEmpty: true
      algorithm:
        type: "threshold"
        threshold:
          operator: "LessThanOrEqual"
          value: 40
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: drop-busy-endpoints
```

**Configuration Example (range):**
```yaml
plugins:
  - type: endpoint-attribute-filter
    name: context-length-window
    parameters:
      attributeKey: "max_context_length"
      onMissing: "Fail"
      fallbackOnEmpty: true
      algorithm:
        type: "range"
        range:
          min: 4096
          max: 131072
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: context-length-window
```

**Configuration Example (topK):**
```yaml
plugins:
  - type: endpoint-attribute-filter
    name: top-cache-hits
    parameters:
      attributeKey: "cache_hit_rate"
      onMissing: "Fail"
      algorithm:
        type: "topK"
        topK:
          k: 5
          higherIsBetter: true
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: top-cache-hits
```

**Configuration Example (percentile):**
```yaml
plugins:
  - type: endpoint-attribute-filter
    name: least-loaded-quartile
    parameters:
      attributeKey: "waiting_queue"
      onMissing: "Fail"
      fallbackOnEmpty: true
      algorithm:
        type: "percentile"
        percentile:
          percentile: 25
          higherIsBetter: false
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: least-loaded-quartile
```

## See also

The `endpoint-attribute-scorer` plugin ([llm-d/llm-d-router#1620](https://github.com/llm-d/llm-d-router/pull/1620)) is the scoring counterpart of this filter: instead of dropping endpoints, it ranks them by the same kind of configured attribute.
