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

### Projected KV capacity filter

The optional `kvCapacityShadow` observes full input-block demand with shared
blocks counted once. Enable `publishBlockKeys` on the precise prefix producer
and `trackActiveBlockShadow` on the in-flight producer, with
`syncCrossReplicaState: false`. Configure the token-load scorer with:

```yaml
kvCapacityShadow:
  reservedBlocks: 1
  safetyTokens: 0
  applyToRouting: true
```

`applyToRouting` defaults to false (observation only). When enabled, candidates
with known projected demand at least 100% of usable capacity are removed.
Unknown observations retain the candidate without a U-only fallback. All-excluded
sets fail open. Set `metricsStalenessThreshold` to a positive duration to
override the default `200ms` metrics age limit. Scoring is unchanged. See
[capacity shadow configuration and limitations](../../../../../../../docs/plugin_debug.md#active-input-block-capacity-shadow)
for the formula, required deployment scope, logging, and legacy-key migration.
Capacity observations require the `llm-d.ai/engine-type: vllm` Pod label and
the standard vLLM KV usage metric. Set `reservedBlocks` to at least 1 for the
vLLM null block. Other or missing engine labels return unknown.

Experimental cold-reroute protection can retain ledger-constrained endpoints
when a single in-flight request is predicted to complete before the cold
alternative's TTFT penalty. It is disabled by default. Set
`coldRerouteUsePredictedTTFT: true` inside `kvCapacityShadow` to opt in; see the
linked configuration guide for the decision rule and limitations. Set
`latencyPredictionInfoProducerName` when the predictor uses a custom name.
