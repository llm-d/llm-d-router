# Running Requests Size Scorer Plugin (Deprecated)

> [!WARNING]
> `running-requests-size-scorer` is deprecated in `v1.2.0` and scheduled for removal in `v1.4.0`. Use [`endpoint-attribute-scorer`](../endpointattribute/README.md) with the configuration below. It scores endpoints the same way as long as `core-metrics-extractor` publishes `RunningRequestsSize`:
>
> ```yaml
> - name: running-requests-size-scorer
>   type: endpoint-attribute-scorer
>   parameters:
>     attributeKey: RunningRequestsSize
>     algorithm:
>       type: linear_lower_is_better
>       normalization:
>         adaptiveRange: {}
> ```
>
> `running-requests-size-scorer` declares `RunningRequestsSize` as required, so a configuration without `core-metrics-extractor` fails to load. `endpoint-attribute-scorer` declares it as optional: the same configuration loads, logs `optional data key has no producer`, and every endpoint scores 0. The EPP injects `metrics-data-source` and `core-metrics-extractor` by default, but not when `dataLayer.injectDefaults` is `false` or `dataLayer.sources` already lists a `metrics-data-source` or `multicluster-metrics-data-source`; in that case, list `core-metrics-extractor` under the source's `extractors`.

**Type:** `running-requests-size-scorer`

This plugin scores candidate endpoints based on how many requests are currently running on each model server.

## What it does

For each scheduling cycle, the plugin reads `RunningRequestsSize` from endpoint metrics and computes a normalized score:

$$
\text{score(endpoint)} = \frac{\text{maxRunning} - \text{running(endpoint)}}{\text{maxRunning} - \text{minRunning}}
$$

So:

- fewest running requests → score `1.0`
- most running requests → score `0.0`
- others are linearly scaled between them

If all endpoints that reported the metric have the same running request count, those endpoints receive a neutral score of `1.0`.

Endpoints whose latest scrape did not report the running requests size (nil metrics, never scraped, or a scrape that reported other metrics only) are left unscored and do not participate in the min-max range.
The scheduler treats an omitted score as a zero contribution from this plugin.
An endpoint that has reported a running-request count of 0 still scores as the least busy.

## Scheduling intent

The scorer returns category `Distribution`, helping spread requests away from endpoints that are already busy processing the most in-flight requests.

## Inputs consumed

The plugin consumes:

- `metrics.RunningRequestsSizeKey` (`ScalarMetricValue`)

## Configuration

This scorer currently has no runtime parameters.

**Configuration Example:**
```yaml
plugins:
  - type: running-requests-size-scorer
    name: running-requests
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: running-requests
        weight: 1
```
