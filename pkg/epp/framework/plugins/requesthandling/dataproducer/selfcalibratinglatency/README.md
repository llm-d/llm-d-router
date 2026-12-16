# Self-Calibrating Latency Data Producer

`self-calibrating-latency-producer` (`StabilityAlpha`) is an in-process
`DataProducer`, `PreRequest`, `ResponseBodyProcessor`, and `RequestAbandoned`
plugin that predicts per-endpoint Time-To-First-Token (TTFT) analytically and
publishes `LatencyPredictionInfo` attributes for `slo-headroom-tier-filter`,
`latency-scorer`, `prefix-cache-affinity-filter`, and `latency-slo-admitter`.

Because this plugin is registered at `StabilityAlpha`, enable experimental
plugins on the EPP command line with `--allow-experimental-plugins=true`.

## Analytical Model

For each scraped, prefill-capable endpoint `e` and request `r`:

```text
C_eff(e)            = max(minThroughput, throughputSafetyFactor * C_max(e))
R_req_eff(e)        = max(minRequestRate, throughputSafetyFactor * R_req(e))
decay_age_sec       = 0 if blocked, else min(max(0, now - observed_at), 2 * calibrationInterval, 2s)
backlog_tokens(e)   = max(0, raw_backlog_tokens(e) - decay_age_sec * C_eff(e))
token_queue_sec     = backlog_tokens(e) / C_eff(e)
req_rate_queue_sec  = max(0, waiting_reqs(e) - decay_age_sec * R_req_eff(e)) / R_req_eff(e)
queue_wait_sec      = max(token_queue_sec, req_rate_queue_sec)
self_compute_sec    = uncached_prompt_tokens(e, r) / C_eff(e)
TTFT_pred(e, r)     = T_prep(e) + (queue_wait_sec + self_compute_sec) * 1000ms
TTFT_headroom(e, r) = TTFT_SLO - elapsed_since_received_ms - TTFT_pred(e, r)
```

### Key Properties

- **Additive stage extensibility**: the base formula separates fixed overhead
  (`T_prep`), physical queue wait (`queue_wait_sec`), and per-request compute
  (`self_compute_sec`). Additional physical stages (such as external cache
  prefetch, multimodal encoding, P->D KV transfer, or decode first-step time)
  can be appended as orthogonal additive terms and subtracted from `T_prep`
  residuals as engine counters become available.
- **Pure physical FIFO backpressure**: the producer models physical compute and
  request-rate queue work on each endpoint rather than engine-internal priority
  reordering (such as longest-prefix-match fast-tracking). This keeps routing
  headroom monotonic with true endpoint backlog across both shallow and deep
  queues.
- **Dual-bottleneck queue wait**: `max(token_queue_sec, req_rate_queue_sec)`
  captures both compute-bound queues (long or uncached prompts) and
  request-rate-bound queues (bursts of short or highly cached prompts).
- **Bounded scrape-age decay and opt-in blind-window complement**: scraped
  backlog and waiting counts are decayed by `min(age_sec, 2 * calibrationInterval, 2s)`
  at the endpoint's effective service rate (skipped when the endpoint is
  KV-starved or bootstrap-saturated so a stalled pod cannot decay to zero and
  trigger a thundering herd). By default (`inFlightBlindWindowWeight: 0`),
  predictions rely solely on engine-reported telemetry, which is recommended for
  frequent `/v1/loads` scrapes or pushed telemetry. For slower scrape intervals
  or engines such as vLLM `/metrics` that do not expose waiting uncached prompt
  tokens directly, set `inFlightBlindWindowWeight` in `(0, 1]` alongside
  `inflight-load-producer` (with its default `addEstimatedOutputTokens: false`)
  to take `max(decayed_engine_backlog, inFlightLoad.Tokens * weight)` uniformly
  across all engines.
- **Online `C_max` and `R_req` self-calibration**:
  - **Exact busy-time path** (SGLang `/v1/loads?format=prometheus&include=core,disagg`):
    uses `delta(total_prefill_uncached_tokens) / delta(total_prefill_busy_us)`
    (and `delta(completed_requests) / delta(total_prefill_busy_us)` when a
    monotonic completion counter is configured) over aligned windows with at
    least 1 ms of accumulated busy time, isolating active capacity even at low
    utilization or 100% cache-hit bursts.
  - **Saturated wall-clock path** (SGLang `/metrics` or vLLM `/metrics`):
    uses P85 over a bounded ring buffer, excluding idle intervals, KV-cache
    starvation (95% KV usage), and disaggregated bootstrap handshake stalls
    (bootstrap queue >= 4).
  - **Asymmetric stabilization and cold-pod inheritance**: upward `C_max`
    discoveries take effect immediately while downward shifts are damped on each
    newly admitted sample so transient dips do not collapse capacity while
    sustained workload shifts still converge. Cold endpoints inherit fleet-wide
    P85 `C_max`, fleet-wide P85 `R_req`, and fleet-wide median `T_prep` (or
    the configured `initialPrefillThroughputTokPerSec` prior and built-in
    defaults while the fleet is cold).
- **Low-queue `T_prep` calibration**: `T_prep` updates via a lock-free atomic
  EMA from first-chunk residuals of successful (`2xx`) streaming responses
  dispatched when the endpoint has zero waiting queue and zero estimated queue
  wait, preventing deep-queue backlog noise, blind-window bursts, or fast-fail
  errors from contaminating the fixed overhead baseline.
- **Role-aware P/D handling**: endpoints whose `llm-d.ai/role` label is not
  prefill-capable (for example `decode`) are skipped so prefill TTFT predictions
  are attached only to prefill and aggregated endpoints.

## Multi-DP SGLang Note

On SGLang `/metrics`, tokenizer-level counters (`sglang:prompt_tokens_total`,
`sglang:cached_tokens_total`, `sglang:time_to_first_token_seconds`) are
server-wide and do not carry `dp_rank`. For multi-DP SGLang deployments, scrape
`/v1/loads?format=prometheus&include=core,disagg` (where every metric carries
`dp_rank`) or configure `sglang:realtime_tokens_total{mode="prefill_compute"}`
for per-rank compute progress.

## Configuration Examples

### SGLang with `/v1/loads?format=prometheus&include=core,disagg`

```yaml
plugins:
  - type: metrics-data-source
    parameters:
      path: "/v1/loads?format=prometheus&include=core,disagg"
  - type: core-metrics-extractor
    parameters:
      defaultEngine: sglang
      engineConfigs:
        - name: sglang
          queuedRequestsSpec: "sglang_num_waiting_reqs"
          runningRequestsSpec: "sglang_num_running_reqs"
          kvUsageSpec: "sglang_token_usage"
          rankLabelName: "dp_rank"
          customMetrics:
            - attributeKey: prefill_waiting_uncached_tokens
              metricSpec: sglang_num_waiting_uncached_tokens
              aggregation: sum
              optional: true
            - attributeKey: prefill_unreceived_uncached_tokens
              metricSpec: sglang_num_unreceived_uncached_tokens
              aggregation: sum
              optional: true
            - attributeKey: prefill_uncached_tokens_total
              metricSpec: sglang_total_prefill_uncached_tokens
              aggregation: sum
              optional: true
            - attributeKey: prefill_busy_us_total
              metricSpec: sglang_total_prefill_busy_us
              aggregation: sum
              optional: true
            - attributeKey: sglang_prefill_bootstrap_queue_reqs
              metricSpec: sglang_disagg_prefill_bootstrap_queue_reqs
              aggregation: sum
              optional: true
  - type: token-producer
  - type: approx-prefix-cache-producer
  - name: self-calibrating-latency
    type: self-calibrating-latency-producer
    parameters:
      defaultSLOTTFT: 2s
  - type: slo-headroom-tier-filter
    parameters:
      latencyPredictionInfoProducerName: self-calibrating-latency
  - type: latency-scorer
    parameters:
      latencyPredictionInfoProducerName: self-calibrating-latency
      tpotWeight: 0
```

`sglang_total_received_reqs` on `/v1/loads` is an ingress arrival counter rather
than a completion counter, so it is intentionally omitted from
`prefill_completed_requests_total` above (binding an arrival counter would
inflate `R_req` during queueing bursts). Token-level backlog
(`sglang_num_waiting_uncached_tokens` + `sglang_num_unreceived_uncached_tokens`)
and exact busy-time `C_max` calibration run without it, and `R_req` activates
automatically when an engine exposes a monotonic prefill completion counter.

### vLLM `/metrics` with `inflight-load-producer` blind-window complement

Note that defining an `engineConfigs` entry named `vllm` replaces the built-in
`vllm` mapping, so preserve `cacheInfoSpec`, `deferredRequestsSpec`, and any
other built-in fields your deployment depends on:

```yaml
plugins:
  - type: core-metrics-extractor
    parameters:
      defaultEngine: vllm
      engineConfigs:
        - name: vllm
          queuedRequestsSpec: "vllm:num_requests_waiting"
          deferredRequestsSpec: 'vllm:num_requests_kv_fetch_by_stage{stage="in_progress"}'
          runningRequestsSpec: "vllm:num_requests_running"
          kvUsageSpec: "vllm:kv_cache_usage_perc"
          cacheInfoSpec: "vllm:cache_config_info"
          rankLabelName: "engine"
          customMetrics:
            - attributeKey: prefill_prompt_tokens_total
              metricSpec: vllm:prompt_tokens_total
              aggregation: sum
              optional: true
            - attributeKey: prefill_cached_prompt_tokens_total
              metricSpec: vllm:prompt_tokens_cached_total
              aggregation: sum
              optional: true
            # Reading _count as an untyped scalar relies on metrics-data-source
            # family filtering (all bound extractors implementing FamilyReader).
            - attributeKey: prefill_completed_requests_total
              metricSpec: vllm:time_to_first_token_seconds_count
              aggregation: sum
              optional: true
  - type: token-producer
  - type: approx-prefix-cache-producer
  - type: inflight-load-producer
  - name: self-calibrating-latency
    type: self-calibrating-latency-producer
    parameters:
      inFlightBlindWindowWeight: 1.0
      defaultSLOTTFT: 2s
  - type: slo-headroom-tier-filter
    parameters:
      latencyPredictionInfoProducerName: self-calibrating-latency
  - type: latency-scorer
    parameters:
      latencyPredictionInfoProducerName: self-calibrating-latency
      tpotWeight: 0
```

## Parameters

| Field | Type | Default | Description |
|---|---|---|---|
| `prefixMatchInfoProducerName` | string | `""` | Optional prefix-cache producer instance name. |
| `inFlightLoadProducerName` | string | `""` | Optional `inflight-load-producer` instance name (used when `inFlightBlindWindowWeight > 0`). |
| `metricAttributeKeys` | object | see defaults | Overrides the `customMetrics` attribute keys read from `Endpoint.GetMetrics().CustomScalarSample`. |
| `defaultSLOTTFT` | duration | unset | Fallback TTFT SLO when `x-llm-d-slo-ttft-ms` header is absent. |
| `calibrationInterval` | duration | `"500ms"` | Background calibration loop period. |
| `maxTelemetryAge` | duration | `"10s"` | Maximum age for scraped telemetry samples. |
| `initialPrefillThroughputTokPerSec` | float64 | `10000` | Optional cold-start `C_max` prior (tokens/sec) used before online samples calibrate the fleet. |
| `throughputSafetyFactor` | float64 | `0.90` | Conservative multiplier applied to calibrated `C_max` and `R_req` (`(0, 1]`). |
| `inFlightBlindWindowWeight` | float64 | `0` | Opt-in scaling weight for `InFlightLoad.Tokens` blind-window complement across all engines (`[0, 1]`). Keep `0` for frequent `/v1/loads` scrapes; enable (for example `1.0`) for slow scrapes or vLLM `/metrics` with `addEstimatedOutputTokens: false`. |
| `endpointRoleLabel` | string | `"llm-d.ai/role"` | Pod label inspected to skip Decode-only disaggregated endpoints. |

## Metrics

See [Self-calibrating latency producer](../../../../../../../docs/metrics.md#self-calibrating-latency-producer) for the Prometheus metrics exposed by this plugin.
