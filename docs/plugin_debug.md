# Plugin Debug State

## Active input-block capacity shadow

The precise prefix producer can publish request block identities for a local
input-capacity model. The in-flight producer tracks their reference counts from
dispatch until stream completion or request-state eviction. First-token handling
keeps input blocks registered during decode. Full blocks shared by requests on
the same endpoint are counted once; each partial final block is private. vLLM
requests that skip prefix-cache reads count their entire input as private blocks.

Enable the following parameters on the existing plugin instances:

```yaml
- type: precise-prefix-cache-producer
  parameters:
    publishBlockKeys: true
    # Keep the existing tokenizer, indexer and KV-events configuration.
- type: inflight-load-producer
  parameters:
    trackActiveBlockShadow: true
    syncCrossReplicaState: false
    prefixMatchInfoProducerName: precise-prefix-cache-producer
- type: token-load-scorer
  parameters:
    kvCapacityShadow:
      reservedBlocks: 1
      safetyTokens: 0
      applyToRouting: false
```

`publishBlockKeys` and `trackActiveBlockShadow` default to false. Use one EPP
replica, monolithic single-rank full-attention workers, and matching tokenizer
and engine block sizes for this experiment. Keep existing plugin names and
other parameters when applying the example. Cross-replica block synchronization
is unsupported; enabling tracking requires `syncCrossReplicaState: false`.
Capacity observations require the Pod label `llm-d.ai/engine-type: vllm` and
the standard vLLM KV usage metric. Other or missing engine labels return unknown.
Set `reservedBlocks` to at least 1 to account for the vLLM null block.

With `applyToRouting: false` (the default), scoring emits
`Projected KV active block shadow` without changing filtering or scores.
Set `applyToRouting: true` to exclude candidates whose known shadow estimate
is at least 100%. The `Projected KV capacity filter` log includes each
candidate's `activeBlockShadow`, exclusion decision, and the fixed
`usageThreshold: 1`. Unknown or missing shadow observations retain the candidate
and log `classification: unknown` with a reason; there is no U-only fallback.
If all candidates are excluded, the filter returns its original input candidates
and logs `failOpen: true`. Disabling this capacity filter preserves the configured
native utilization detector, affinity filter, and token-load scorer.

`metricsStalenessThreshold` controls how old the metrics snapshot may be. It
defaults to `200ms` and must be positive. Set it in `kvCapacityShadow` to match
the metrics collection cadence, for example `metricsStalenessThreshold: 1s`.
Longer thresholds increase the risk of routing using outdated capacity data.
KV usage, running requests, and waiting requests must each have a sample within
the threshold. Missing, stale, or future-dated samples return unknown; the
reason identifies the affected metric. Fresh samples need not come from the
same scrape.

Set `logPredictedTTFT: true` in `kvCapacityShadow` to include the predictor's
per-candidate `predictorTTFTMs` and `predictorTTFTStatus` in capacity logs.
TTFT values are in milliseconds. Logging alone does not affect the capacity
decision.
If the producer has a custom name, set `latencyPredictionInfoProducerName` in
`kvCapacityShadow` to that name. Omit it to use the default producer name.

To enable experimental cold-reroute protection, set `applyToRouting: true`
and `coldRerouteUsePredictedTTFT: true`, and configure a latency prediction
producer. Protection is disabled by default.

```yaml
kvCapacityShadow:
  applyToRouting: true
  coldRerouteUsePredictedTTFT: true
```

The filter can retain an otherwise excluded endpoint when sampled usage plus
incoming demand is below capacity but the ledger raises the estimate above it.
Protection is considered only when exactly one tracked dispatched request is
on the hot endpoint (running or waiting) and it has a positive
`MaxOutputTokens` cap. When
the hot candidate has a valid TTFT prediction, every eligible below-capacity
alternative has a valid TTFT prediction, and the sole request has enough
observed stream progress to estimate its output rate, it estimates remaining
completion time from that request's observed stream-event cadence and output
cap. It does not use the incoming request's predicted TPOT to estimate an
already-running request. Stream-event counts are a progress proxy, not
guaranteed token counts; the estimate uses their observed rate and should be
treated as approximate.
The hot candidate is retained if this estimate is no greater than
`(min(alternativeTTFTMs) - hotTTFTMs) / 1000`.
Missing or invalid inputs, including insufficient observed stream progress,
mean no protection. The all-filtered fail-open behavior remains unchanged.
Retention does not force selection or delay dispatch in the EPP; the backend
may still queue the request. The output cap makes this an estimate, not a
bound; requests may finish before reaching their cap.

With `applyToRouting: true`, for candidates at or above the capacity threshold,
the logging option (or the TTFT protection mode) records
`predictorColdReroute`. `applied` indicates whether this decision controls
routing. When `status` is `available`, `remainingTimeComparisonPassed` records
whether estimated remaining completion time is within the cold-vs-hot TTFT
difference; `wouldProtect` follows that comparison. Multiple in-flight
requests, a missing output cap, or insufficient observed stream progress
prevent protection. This can re-include a candidate that the projected
capacity filter classified at or above its threshold; it does not run a second
capacity guard. Missing or invalid predictions and other inapplicable
conditions are reported via `status`, without a `wouldProtect` value. TTFT
prediction accuracy depends on the predictor's training data.

Legacy keys `usageThreshold`, `includePendingKV`, `useActiveBlockShadow`,
`prefixMatchInfoProducerName`, `coldReroutePrefillModel`,
`coldRerouteMaxAgeSeconds`, and `prefillThroughputTokensPerSecond` are rejected
with a configuration error. Configure the prefix producer name on the in-flight
producer, which publishes the shadow observation consumed by the scorer.

The nested fields include:

- `activeInputBlocks`: union of tracked full input blocks, plus private partial
  blocks, before the incoming request.
- `sharedInputBlocks`: incoming full blocks also referenced in the local ledger.
- `cachedNotActiveBlocks`: incoming GPU-cache hits absent from that ledger.
  These are estimated reactivation demand, not measured backend idle blocks.
- `additionalInputBlocks`: incoming input blocks minus `sharedInputBlocks`.
- `projectedUsageEstimate`:
  `(max(scrapedUsedBlocks, activeInputBlocks) + additionalInputBlocks
  + safetyBlocks) / usableBlocks`.

For vLLM, `scrapedUsedBlocks` is KV usage multiplied by total blocks minus one;
`usableBlocks` is total blocks minus `reservedBlocks`.

Scraped usage is a floor for the estimate, rather than an additive term, because
it overlaps the ledger. All dispatched input commitments, including requests
before their first response, are represented by this block ledger.

Unsupported or incomplete prompt identities, speculative/non-GPU cache matches,
mixed block sizes, unknown tracked requests, stale metrics, and more backend
requests than locally tracked requests produce `classification: unknown` with a
reason. Logs contain counts only, without block hashes or prompt tokens.

Dispatched requests may be queued rather than holding KV blocks. Backend
preemption, cancellation delay, EPP restart, unobserved traffic, and event/metric
lag can make the ledger differ from allocation state. Generated output is not
tracked by block identity; it is reflected only in sampled usage. The estimate
is neither a strict capacity bound nor a prediction of queue duration.

## Debug endpoint

The router exposes a plugin state debug endpoint on the metrics/admin server:

```text
/debug/plugins/state
```

The endpoint is intended for on-demand operational debugging. It returns a snapshot of configured plugins and any sanitized internal state exposed through the optional `plugin.StateDumper` interface. Plugins that do not implement `StateDumper` are still listed with a message indicating that state collection is unsupported.

The endpoint is registered on the same metrics/admin server as the metrics endpoint and pprof handlers. Operators should use the existing metrics/admin server exposure and authentication controls to restrict access. When metrics endpoint authentication is enabled, the metrics/admin server authentication and authorization filters apply to this endpoint.

In file-discovery mode, the metrics/admin server does not apply metrics endpoint authentication.

## Response format

```json
{
  "timestamp": "2025-01-01T00:00:00Z",
  "plugins": {
    "inflight-load-producer": {
      "name": "inflight-load-producer",
      "type": "inflight-load-producer",
      "state": {
        "endpoints": [],
        "totalEndpoints": 0,
        "maxEndpoints": 100,
        "truncated": false
      }
    },
    "max-score-picker": {
      "name": "max-score-picker",
      "type": "max-score-picker",
      "message": "plugin does not support state collection"
    }
  }
}
```

Each `plugins` key is the configured plugin name. Entries include the plugin `name`, `type`, and either:

- `state`: plugin-defined JSON state for plugins that implement `StateDumper`.
- `message`: an explanation when a plugin does not implement `StateDumper`, `DumpState` returns an error (`failed to dump plugin state: <err>`), or `DumpState` returns invalid JSON (`plugin returned invalid JSON state`).

## Implementing StateDumper

`StateDumper` implementations return `json.RawMessage` so each plugin owns serialization:

```go
type StateDumper interface {
    DumpState() (json.RawMessage, error)
}
```

Use state dumps for point-in-time debugging information that is hard to understand from metrics alone. Prefer metrics for numeric time series, alerting, dashboards, and aggregation over time.

State dumps must not include request payloads, credentials, tokens, or other sensitive values. Dumps should stay bounded; summarize, cap, or omit large and high-cardinality state.

The `inflight-load-producer` implementation reports the busiest endpoints up to a fixed cap, along with `totalEndpoints`, `maxEndpoints`, and `truncated` fields so operators can tell when the dump is partial.
