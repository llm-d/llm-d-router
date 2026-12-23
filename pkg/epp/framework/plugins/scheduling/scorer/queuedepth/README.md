# Queue Depth Scorer Plugin (Deprecated)

> [!WARNING]
> `queue-scorer` is deprecated in `v1.2.0` and scheduled for removal in `v1.4.0`. Use [`endpoint-attribute-scorer`](../endpointattribute/README.md) with the configuration below. It scores endpoints the same way as long as `core-metrics-extractor` publishes `WaitingQueueSize`:
>
> ```yaml
> - name: queue-scorer
>   type: endpoint-attribute-scorer
>   parameters:
>     attributeKey: WaitingQueueSize
>     algorithm:
>       type: linear_lower_is_better
>       normalization:
>         adaptiveRange: {}
> ```
>
> `queue-scorer` declares `WaitingQueueSize` as required, so a configuration without `core-metrics-extractor` fails to load. `endpoint-attribute-scorer` declares it as optional: the same configuration loads, logs `optional data key has no producer`, and every endpoint scores 0. The EPP injects `metrics-data-source` and `core-metrics-extractor` by default, but not when `dataLayer.injectDefaults` is `false` or `dataLayer.sources` already lists a `metrics-data-source` or `multicluster-metrics-data-source`; in that case, list `core-metrics-extractor` under the source's `extractors`.

**Type:** `queue-scorer`

This plugin scores candidate endpoints by current waiting-queue depth.


## What it does

For each scheduling cycle, the plugin reads `WaitingQueueSize` from endpoint metrics and computes a normalized score:

\[
\text{score(endpoint)} = \frac{\maxQueue - \text{queue(endpoint)}}{\maxQueue - \minQueue}
\]

So:

- shortest queue gets score `1.0`
- longest queue gets score `0.0`
- others are linearly scaled between them

If all endpoints that reported the metric have the same queue size (`maxQueue = minQueue`), those endpoints receive a neutral score of `1.0`.

Endpoints whose latest scrape did not report the waiting queue size (nil metrics, never scraped, or a scrape that reported other metrics only) are left unscored and do not participate in the min-max range.
The scheduler treats an omitted score as a zero contribution from this plugin.
An endpoint that has reported a waiting-queue size of 0 still scores as the shortest queue.

## Scheduling intent

The scorer returns category `Distribution`, helping spread requests away from endpoints with deeper backlogs.

## Inputs consumed

The plugin consumes:

- `metrics.WaitingQueueSizeKey` (`ScalarMetricValue`)

## Configuration

This scorer currently has no runtime parameters.

**Configuration Example:**
```yaml
plugins:
  - type: queue-scorer
    name: queue-depth
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: queue-depth
        weight: 1
```

## Multi-cluster support

`multicluster-queue-scorer` is the cluster-scoped variant. The stock per-pod queue field is empty on a cluster-endpoint, so it scores on the `llm-d.ai/multicluster-queue-size` attribute. The `multicluster-metrics-data-source` scrapes the peer cluster and the `multicluster-metrics-extractor` writes that attribute from the pool's aggregate queue metric. Configure both in `dataLayer`, otherwise this scorer sees no pool metric and returns no score. A cluster whose `llm-d.ai/multicluster-ready-endpoints` is 0 is left unscored too, since its pool aggregate reads 0 with no pods behind it. See the [wiring example](../../../README.md#example).
