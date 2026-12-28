# KV Cache Utilization Scorer Plugin (Deprecated)

> [!WARNING]
> `kv-cache-utilization-scorer` is deprecated in `v1.2.0` and scheduled for removal in `v1.4.0`. Use [`endpoint-attribute-scorer`](../endpointattribute/README.md) with the configuration below. It scores endpoints the same way as long as `core-metrics-extractor` publishes `KVCacheUsagePercent`:
>
> ```yaml
> - name: kv-cache-utilization-scorer
>   type: endpoint-attribute-scorer
>   parameters:
>     attributeKey: KVCacheUsagePercent
>     algorithm:
>       type: linear_lower_is_better
>       normalization:
>         fixedRange:
>           min: 0
>           max: 1
> ```
>
> `kv-cache-utilization-scorer` declares `KVCacheUsagePercent` as required, so a configuration without `core-metrics-extractor` fails to load. `endpoint-attribute-scorer` declares it as optional: the same configuration loads, logs `optional data key has no producer`, and every endpoint scores 0. The EPP injects `metrics-data-source` and `core-metrics-extractor` by default, but not when `dataLayer.injectDefaults` is `false` or `dataLayer.sources` already lists a `metrics-data-source` or `multicluster-metrics-data-source`; in that case, list `core-metrics-extractor` under the source's `extractors`.

**Type:** `kv-cache-utilization-scorer`

This plugin scores candidate endpoints using each endpoint's current KV-cache utilization.


## What it does

For each candidate endpoint, the plugin computes:

```
  {score(endpoint)} = 1 - {kvCacheUsagePercent}
```

Where `kvCacheUsagePercent` is read from endpoint metrics.

This means:

- lower KV-cache usage -> higher score
- higher KV-cache usage -> lower score

Endpoints whose latest scrape did not report the KV cache usage (nil metrics, never scraped, or a scrape that reported other metrics only) are left unscored.
The scheduler treats an omitted score as a zero contribution from this plugin.
An endpoint that has reported KV-cache usage of 0 still scores 1.0.

## Scheduling intent

The scorer returns category `Distribution`, so it helps spread traffic away from endpoints with high KV-cache pressure.

## Inputs consumed

The plugin consumes:

- `metrics.KVCacheUsagePercentKey` (`ScalarMetricValue`)

## Configuration

This scorer currently has no runtime parameters.

**Configuration Example:**
```yaml
plugins:
  - type: kv-cache-utilization-scorer
    name: kv-cache-util
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: kv-cache-util
        weight: 1
```
## Multi-cluster support

`multicluster-kv-cache-utilization-scorer` is the cluster-scoped variant. The stock per-pod KV field is empty on a cluster-endpoint, so it scores on the `llm-d.ai/multicluster-kv-cache-utilization` attribute. The `multicluster-metrics-data-source` scrapes the peer cluster and the `multicluster-metrics-extractor` writes that attribute from the pool's aggregate KV metric. Configure both in `dataLayer`, otherwise this scorer sees no pool metric and returns no score. A cluster whose `llm-d.ai/multicluster-ready-endpoints` is 0 is left unscored too, since its pool aggregate reads 0 with no pods behind it. See the [wiring example](../../../README.md#example). With [`multicluster-rendezvous-filter`](../../filter/rendezvous/README.md), this scorer picks the cluster for spilled conversations and requests with no session key.
