# Endpoint Attribute Scorer Plugin

**Type:** `endpoint-attribute-scorer`

This plugin scores candidate endpoints by a single configured numeric endpoint attribute.

## What it does

For each scheduling cycle, the plugin reads the configured attribute (`attributeKey`) from each candidate endpoint and computes a linearly normalized score:

\[
\text{score(endpoint)} = \frac{\text{value(endpoint)} - \min}{\max - \min}
\]

With `algorithm.type: linear_lower_is_better` the result is inverted, so the lowest value gets score `1.0` and the highest gets `0.0`. With `linear_higher_is_better` the highest value gets `1.0`.

The `[min, max]` range comes from the configured normalization strategy:

- **`adaptiveRange`** (the default) — the range is computed across the candidate endpoints each scheduling cycle. Suited to open-ended attributes such as queue depth. If all endpoints that have the attribute share the same value, they all receive a neutral score of `1.0`.
- **`fixedRange`** — the range is the configured `min`/`max`. Suited to attributes with known bounds such as kv-cache utilization (`[0, 1]`). Values outside the range are clamped.

In both strategies, endpoints with a missing or non-finite (`NaN`, `+Inf`, `-Inf`) attribute value do not participate in `adaptiveRange` normalization and receive the score selected by `missingScorePolicy`.

### Missing attribute policy

`missingScorePolicy` controls the score assigned when an endpoint lacks the configured attribute or holds a non-finite value. It applies to both `adaptiveRange` and `fixedRange` normalization after score direction inversion:

- **`zero`** (the default) — assigns `0.0`.
- **`neutral`** — assigns `0.5`. Avoids penalizing missing endpoints relative to peers scoring below `0.5`, while still ranking below healthy peers scoring above `0.5`.
- **`observed_mean`** — assigns the arithmetic mean of the post-direction normalized `[0, 1]` scores of unique endpoints with a valid attribute value, clamped to `[0, 1]`. Sums in candidate slice order for deterministic floating-point results, and falls back to `0.5` when no endpoint has a valid value. When there is a single valid peer or all valid peers share the same post-direction score, that exact score is returned without division drift so missing endpoints tie valid peers under `max-score-picker`. When valid peers have distinct scores, for example `0.6` and `0.8`, the mean (`0.7`) is below `0.8`, so `max-score-picker` selects the higher-scoring peer; distinct `float64` scores whose mean rounds to the top score can still tie and rotate under exact comparison.

A genuine numeric value of `0.0` is treated as present and scored normally under every policy. For example, under `fixedRange: {min: 0, max: 1}` with `linear_higher_is_better`, an endpoint reporting `0.0` receives `0.0` and contributes to `observed_mean` (so if it is the sole valid endpoint, `observed_mean` returns `0.0` rather than the `0.5` empty-pool fallback).

The attribute is expected to be a numeric metric produced by the core metrics extractor (see the [metrics extractor](../../../datalayer/extractor/metrics/README.md)), either a built-in scalar metric (`WaitingQueueSize`, `RunningRequestsSize`, `KVCacheUsagePercent`) or a configured `customMetrics` entry, stored as a `ScalarMetricValue` endpoint attribute.

## Scheduling intent

The scorer returns category `Distribution`, helping spread requests according to the configured attribute.

## Inputs consumed

The plugin consumes:

- the configured `attributeKey` (`ScalarMetricValue`)

## Configuration

| Parameter                                    | Required | Description                                                                    |
|----------------------------------------------|----------|--------------------------------------------------------------------------------|
| `attributeKey`                               | yes      | Endpoint attribute to read, e.g. `WaitingQueueSize` or `custom.queue_depth`.   |
| `producer`                                   | no       | Plugin publishing the attribute. Omitted defaults to the core metrics extractor; set to e.g. `dcgm-extractor` to read another producer's attribute, or to `""` for a producer-agnostic attribute. An `attributeKey` containing `/` is rejected unless `producer` is set explicitly. |
| `algorithm.type`                             | yes      | `linear_lower_is_better` or `linear_higher_is_better`.                          |
| `algorithm.normalization`                    | no       | At most one strategy: `adaptiveRange` (the default) or `fixedRange`.            |
| `algorithm.normalization.fixedRange.min/max` | no       | Bounds for `fixedRange` normalization; `min` must be less than `max`.           |
| `missingScorePolicy`                         | no       | Score for missing or non-finite attributes: `zero` (default), `neutral` (`0.5`), or `observed_mean`. Exact string match; unknown values are rejected at startup. |

**Configuration Example (adaptive range):**
```yaml
plugins:
  - type: endpoint-attribute-scorer
    name: queue-depth-attribute
    parameters:
      attributeKey: "custom.queue_depth"
      algorithm:
        type: "linear_lower_is_better"
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: queue-depth-attribute
        weight: 1
```

**Configuration Example (fixed range):**
```yaml
plugins:
  - type: endpoint-attribute-scorer
    name: kv-cache-attribute
    parameters:
      attributeKey: "custom.kv_cache_utilization"
      algorithm:
        type: "linear_lower_is_better"
        normalization:
          fixedRange:
            min: 0.0
            max: 1.0
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: kv-cache-attribute
        weight: 1
```

**Configuration Example (missingScorePolicy: observed_mean):**
```yaml
plugins:
  - type: endpoint-attribute-scorer
    name: kv-cache-observed-mean
    parameters:
      attributeKey: "KVCacheUsagePercent"
      missingScorePolicy: "observed_mean"
      algorithm:
        type: "linear_lower_is_better"
        normalization:
          fixedRange:
            min: 0.0
            max: 1.0
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: kv-cache-observed-mean
        weight: 1
```

Optional or custom attributes (such as speculative acceptance rate) require their corresponding producer to be configured in the same `EndpointPickerConfig`.
