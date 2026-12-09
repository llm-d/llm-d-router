# Latency SLO Admitter (`latency-slo-admitter`)

**Type:** `latency-slo-admitter`

Rejects sheddable requests when no endpoint can meet latency SLO constraints.

## Interface

Admitter

## Behavior

Non-sheddable requests (priority >= 0) always bypass admission.

For sheddable requests (priority < 0), the plugin admits if **any** of these conditions
are met:

| Condition | What it checks |
|-----------|---------------|
| **hasValid** | At least one endpoint has valid predictions meeting SLOs |
| **hasIdle** | At least one endpoint has no dispatched requests and no running requests |
| **hasCold** | At least one endpoint has <2% KV cache (predictions unreliable) |

Endpoints whose metrics have never been scraped are skipped, including their predictions, which
were computed from zero-value metrics. When no candidate endpoint has scraped metrics, the request
is admitted.

If none are met, the request is rejected with HTTP 429 and
`x-llm-d-request-dropped-reason: rejected-saturated`, the same response Flow Control gives when it
sheds a request.

## Config

| Parameter | Default | Description |
|-----------|---------|-------------|
| `latencyPredictionInfoProducerName` | `predicted-latency-producer` | Instance name of the `predicted-latency-producer` plugin to read `LatencyPredictionInfo` from. |

The plugin reads prediction validity directly from `LatencyPredictionInfo` endpoint
attributes set by the producer named in `latencyPredictionInfoProducerName`. No `StreamingMode` config needed
because the predictor already neutralizes TPOT for non-streaming mode and prefill endpoints.

## Dependencies

- Requires `predicted-latency-producer` to run first (in Produce) to populate
  `LatencyPredictionInfo` attributes on endpoints.
- Reads `DispatchedRequestCount` from the same attributes for idle detection.
- Reads `RunningRequestsSize` from endpoint metrics for idle detection.
- Reads `KVCacheUsagePercent` from endpoint metrics for cold detection.

**Configuration Example:**
```yaml
plugins:
  - type: latency-slo-admitter
    name: latency-admitter
```

List the plugin under `plugins` only, next to the `predicted-latency-producer` it reads from (see
Dependencies). The EPP registers every configured `Admitter` on its own. Referencing the plugin from
a scheduling profile fails configuration loading with "must implement Filter, Scorer, or Picker".
