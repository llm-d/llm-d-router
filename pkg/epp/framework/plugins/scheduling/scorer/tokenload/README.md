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

## Scheduling intent

The scorer returns category `Distribution`, helping spread requests away from endpoints that are processing a high volume of tokens, which often correlates with higher latency and resource utilization.

## Inputs consumed

The plugin consumes:
- `attrconcurrency.InFlightLoadDataKey` (`*attrconcurrency.InFlightLoad`) and `attrconcurrency.UncachedRequestTokensDataKey` (`*attrconcurrency.UncachedRequestTokens`) when `scoreBy` is `tokens` (default)
- `attrconcurrency.EstimatedTTFTDataKey` (`*attrconcurrency.EstimatedTTFT`) when `scoreBy` is `estimatedTTFT`

## Configuration

The scorer supports the following runtime parameters:

- `queueThresholdTokens` (integer, default: 4194304): The maximum number of in-flight tokens used for score normalization. Endpoints exceeding this threshold will receive a score of `0.0`. The default (4Mi tokens) is equivalent to 128 requests with an average size of 32K tokens.
- `inFlightLoadProducerName` (string, default: empty): Name of the `inflight-load-producer` instance to read `InFlightLoad`, `UncachedRequestTokens`, and `EstimatedTTFT` from. Empty reads the default producer.
- `scoreBy` (string, default: `tokens`): Selects the scoring signal. Set to `estimatedTTFT` to score by `inflight-load-producer`'s `EstimatedTTFT` attribute (requires `ttftEstimator.publishEstimatedTTFT: true` on `inflight-load-producer`) using `1.0 - min(1.0, seconds / queueThresholdSeconds)`.
- `queueThresholdSeconds` (number, default: 60): Normalization threshold in seconds for `scoreBy: estimatedTTFT`. Must be finite and `>= 0` (`0` uses the default).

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
