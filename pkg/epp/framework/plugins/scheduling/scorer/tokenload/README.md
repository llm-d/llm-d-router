# Token Load Scorer Plugin

**Type:** `token-load-scorer`

This plugin scores candidate endpoints based on the estimated number of in-flight tokens currently being processed by each model server.

## What it does

For each scheduling cycle, the plugin computes each endpoint's token load from `InFlightLoad.Tokens` (or a fresh engine-reported custom scalar sample when `engineLoadAttributeKey` is configured) plus the incoming request's `UncachedRequestTokens.Tokens`, and normalizes it:

$$
\text{score(endpoint)} = 1.0 - \min\left(1.0, \frac{\text{tokens(endpoint)}}{\text{queueThresholdTokens}}\right)
$$

So:
- 0 tokens in flight → score `1.0`
- `queueThresholdTokens` or more tokens → score `0.0`
- others are linearly scaled between them

This scoring mechanism provides a more granular signal than simple request concurrency by accounting for the size of the prompts being processed.

## Scheduling intent

The scorer returns category `Distribution`, helping spread requests away from endpoints that are processing a high volume of tokens, which often correlates with higher latency and resource utilization.

## Inputs consumed

The plugin consumes:
- `attrconcurrency.InFlightLoadDataKey` (`*attrconcurrency.InFlightLoad`)
- `attrconcurrency.UncachedRequestTokensDataKey` (`*attrconcurrency.UncachedRequestTokens`)
- Optional: `attrmetrics.CustomScalarSampleDataKey(engineLoadAttributeKey)` (`fwkdl.ScalarSample`) when `engineLoadAttributeKey` is set.

## Configuration

The scorer supports the following runtime parameters:

- `queueThresholdTokens` (integer, default: 4194304): The maximum number of in-flight tokens used for score normalization. Endpoints exceeding this threshold will receive a score of `0.0`. The default (4Mi tokens) is equivalent to 128 requests with an average size of 32K tokens.
- `engineLoadAttributeKey` (string, optional): `attributeKey` of a `core-metrics-extractor` `customMetrics` entry carrying engine-reported token load in units comparable to `InFlightLoad.Tokens`. When configured and an endpoint has a finite sample observed within `engineLoadMaxAge`, the scorer substitutes `max(sample.Value, 0)` for `InFlightLoad.Tokens` before adding `UncachedRequestTokens.Tokens`; endpoints with absent or stale samples fall back to `InFlightLoad.Tokens` (and `core-metrics-extractor` leaves the prior sample untouched on failed or non-finite scrapes until `engineLoadMaxAge` elapses). Blank keys, keys with leading/trailing whitespace, and reserved scalar-sample prefixes are rejected. Because this dependency is optional, a key with no matching `customMetrics` entry logs a startup warning and stays on `InFlightLoad.Tokens`. Set `optional: true` on the `customMetrics` entry when rolling out across endpoints that do not yet expose the gauge. Note that while a sample is fresh, requests dispatched since its scrape time are not reflected in the gauge until the next poll, so pair with a fast-updating scorer or keep the scrape interval short under bursty traffic.
- `engineLoadMaxAge` (duration, default: `"2s"` when `engineLoadAttributeKey` is set): Maximum sample age for `engineLoadAttributeKey` before falling back to `InFlightLoad.Tokens`. Must be positive and requires `engineLoadAttributeKey`. Keep it above the metrics data source `interval` plus scrape latency.

**Configuration Example:**
```yaml
plugins:
  - type: token-load-scorer
    name: token-load
    parameters:
      queueThresholdTokens: 4194304
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: token-load
        weight: 1
```
