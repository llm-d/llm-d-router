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
- `attrconcurrency.InFlightLoadDataKey` (`*attrconcurrency.InFlightLoad`)
- `attrconcurrency.UncachedRequestTokensDataKey` (`*attrconcurrency.UncachedRequestTokens`)

## Configuration

The scorer supports the following runtime parameters:

- `queueThresholdTokens` (integer, default: 4194304): The maximum number of in-flight tokens used for score normalization. Endpoints exceeding this threshold will receive a score of `0.0`. The default (4Mi tokens) is equivalent to 128 requests with an average size of 32K tokens.
- `inFlightLoadProducerName` (string, default: empty): Name of the `inflight-load-producer` instance to read `InFlightLoad` and `UncachedRequestTokens` from. Empty reads the default producer.
- `scoreAtPick` (boolean, default: `false`): Score at pick time, inside the pick critical section, so a concurrently scheduled burst is placed as if its requests had been scheduled one at a time. The guarantee holds per EPP replica; across replicas, placement is only as fresh as the cross-replica syncer interval. See the `PickTimeScorer` interface documentation for the full semantics.

  **Throughput note:** the pick critical section serializes scheduling decisions. Its hold time is roughly linear in the endpoint count (~0.5 us per endpoint, including the scorer re-run, the picker's sort and the reservation), so the pick-rate ceiling shrinks as the pool grows (about 6,000 schedules/s at 250 endpoints, ~285 at 5,000). The ceiling counts *scheduling decisions*, not requests: a prefill/decode request runs through two profiles and therefore takes the lock twice, halving the effective per-request ceiling in disaggregated deployments.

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
