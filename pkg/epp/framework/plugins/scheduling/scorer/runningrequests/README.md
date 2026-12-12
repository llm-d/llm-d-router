# Running Requests Size Scorer Plugin (Deprecated)

> [!WARNING]
> `running-requests-size-scorer` is deprecated in `v1.2.0` and scheduled for removal in `v1.4.0`. Use [`endpoint-attribute-scorer`](../endpointattribute/README.md) with the configuration below, which scores endpoints the same way:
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

If all endpoints with written metrics have the same running request count, those endpoints receive a neutral score of `1.0`.

Endpoints with no written metrics (nil metrics, or a zero `UpdateTime`) are left unscored and do not participate in the min-max range.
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
