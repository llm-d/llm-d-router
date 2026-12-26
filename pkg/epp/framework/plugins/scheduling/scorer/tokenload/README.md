# Token Load Scorer Plugin

**Type:** `token-load-scorer`

This plugin scores candidate endpoints based on the estimated number of in-flight tokens currently being processed by each model server.

## What it does

For each scheduling cycle, the plugin reads the `InFlightLoad` and `UncachedRequestTokens` attributes from each endpoint and computes a normalized score based on the endpoint's estimated tokens in flight plus the uncached tokens of the incoming request on that endpoint:

$$
\text{score(endpoint)} = 1.0 - \min\left(1.0, \frac{\text{tokens(endpoint)}}{\text{queueThresholdTokens}}\right)
$$

So:
- 0 tokens → score `1.0`
- `queueThresholdTokens` or more tokens → score `0.0`
- others are linearly scaled between them

This scoring mechanism provides a more granular signal than simple request concurrency by accounting for the size of the prompts being processed.

With `restoreCostFactor` set, the endpoint's tokens also include `restoreCostFactor` times its `RestoreRequestTokens`, the cached prompt tokens the endpoint would load into GPU memory from a lower tier such as CPU RAM. Without it, an endpoint that has to restore a cached prefix is charged the same as one that holds the prefix in GPU memory.

## Scheduling intent

The scorer returns category `Distribution`, helping spread requests away from endpoints that are processing a high volume of tokens, which often correlates with higher latency and resource utilization.

## Inputs consumed

The plugin consumes:
- `attrconcurrency.InFlightLoadDataKey` (`*attrconcurrency.InFlightLoad`)
- `attrconcurrency.UncachedRequestTokensDataKey` (`*attrconcurrency.UncachedRequestTokens`)
- `attrconcurrency.RestoreRequestTokensDataKey` (`*attrconcurrency.RestoreRequestTokens`), optional and read only when `restoreCostFactor` is above 0

## Configuration

The scorer supports the following runtime parameters:

- `queueThresholdTokens` (integer, default: 4194304): The maximum number of in-flight tokens used for score normalization. Endpoints exceeding this threshold will receive a score of `0.0`. The default (4Mi tokens) is equivalent to 128 requests with an average size of 32K tokens.
- `inFlightLoadProducerName` (string, default: empty): Name of the `inflight-load-producer` instance to read `InFlightLoad`, `UncachedRequestTokens` and `RestoreRequestTokens` from. Empty reads the default producer.
- `restoreCostFactor` (float, default: 0): Load added per restore token, as a fraction of an uncached prompt token. Set it to the engine's time to load one cached token into GPU memory divided by its time to prefill one token, measured for the model and hardware. Must be non-negative. It has an effect only when the `inflight-load-producer` reads a `precise-prefix-cache-producer` (see its `prefixMatchInfoProducerName`); other prefix producers report no cache tiers.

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
