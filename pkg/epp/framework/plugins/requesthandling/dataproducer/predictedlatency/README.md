# Predicted Latency Producer (`predicted-latency-producer`)

**Type:** `predicted-latency-producer`

Trains XGBoost models via a sidecar and generates per-endpoint TTFT/TPOT predictions.

## Interfaces

DataProducer, PreRequest, ResponseHeaderProcessor, ResponseBodyProcessor, RequestAbandoned, StateDumper, ProducerPlugin, ConsumerPlugin

## Responsibilities

- Bulk predictions during `Produce` (writes `LatencyPredictionInfo` to endpoint attributes; endpoints whose metrics have never been scraped get none)
- SLO headroom calculation per endpoint: `headroom = SLO - predicted_latency` (used by downstream scorer and admission plugins)
  - TTFT headroom also subtracts the time from the request's arrival at the EPP until its predictions return
  - In streaming mode, a request that sets only one SLO header gets the other dimension valid with headroom 0. With only `x-llm-d-slo-ttft-ms`, TPOT stays bound by the TPOT SLOs of the requests running on the endpoint. With only `x-llm-d-slo-tpot-ms`, only endpoints that serve decode (no role label, or a role `decode-filter` accepts) get the valid TTFT
- TTFT training data collection on first token / EOS
- TPOT training data collection at EOS (streaming mode)
- Per-endpoint running request queue tracking (TPOT SLO priority queue)
- Prefix cache score forwarding from `PrefixCacheMatchInfo` attributes
- Multimodal encoder-cache size forwarding from `EncoderCacheMatchInfo` attributes
  (opt-in via `useEncoderCacheFeatures`)
- TPOT neutralization for prefill endpoints in disaggregated serving
- E2E latency metrics when `streamingMode=false`

## Limitations

The latency predictor does not suit agentic pools with a high prefix cache hit rate.

## Config

| Parameter | Default | Description |
|-----------|---------|-------------|
| `samplingMean` | `1000` | Deprecated and ignored (retained for config compatibility) |
| `maxDecodeTokenSamplesForPrediction` | `0` | Deprecated and ignored (retained for config compatibility) |
| `sloBufferFactor` | `1.0` | Multiplier for TPOT SLO headroom calculation in streaming mode (does not apply to TTFT headroom) |
| `contextTTL` | `5m` | TTL for per-request context in the cache, as a duration string such as `5m` |
| `streamingMode` | `false` | Record TTFT on first chunk (true) vs EOS (false) |
| `endpointRoleLabel` | `""` | Label key for disaggregated serving roles |
| `predictInProduce` | `true` | Enable/disable bulk predictions. Set false for training-only mode |
| `useEncoderCacheFeatures` | `false` | Feed multimodal encoder-cache sizes (`encoder_input_size`, `encoder_matched_size`) to the predictor. Requires (and auto-creates) a multimodal encoder-cache producer |
| `prefixMatchInfoProducerName` | `""` | Prefix cache producer to read `PrefixCacheMatchInfo` from. Empty reads `approx-prefix-cache-producer` (auto-created when absent) |
| `inFlightLoadProducerName` | `""` | `inflight-load-producer` to read the in-flight load from. Empty reads `inflight-load-producer` (auto-created when absent) |
| `encoderCacheMatchInfoProducerName` | `""` | Multimodal encoder-cache producer to read match data from. Empty defaults to the auto-created producer |

## Default Behavior (`streamingMode: false`)

By default, the system assumes no SLO headers and trains for end-to-end request latency.
TTFT is recorded at EOS and represents the full e2e latency (reported as
`llm_d_epp_inference_request_metric` with `type="ttft"` in metrics). TPOT is not trained because there is no
per-token streaming. The scorer routes based on e2e latency predictions only, with TPOT
automatically neutralized.

## Streaming Mode (`streamingMode: true`)

Set this when clients send `"stream": true` and you want to train separate TTFT (time to
first token) and TPOT (time per output token) models. TTFT is recorded on the first
streaming chunk, and request-average TPOT is computed once at EOS from
(time from dispatch to last token minus TTFT) / (output tokens - 1).

## TTFT Measurement

The predicted TTFT, the TTFT training label and the `ttft` gauge count from `PreRequest`, when the
request is dispatched to the endpoint. They exclude the time the request spent in the EPP before
that, such as flow control wait. In streaming mode the `ttft` gauge therefore reads lower than
`llm_d_epp_request_ttft_seconds` for a request that waited.

The TTFT SLO counts from the request's arrival at the EPP, so the TTFT SLO violation metrics add
the time before `PreRequest` to the measured TTFT.

A response with a non-2xx HTTP status or a non-OK gRPC status records no latency metrics and
adds no training data, with one exception. When a streaming 200 response reports an error only
at end of stream (an SSE error event, SGLang gRPC error item, or a non-OK `grpc-status`
trailer), the first chunk still sends TTFT training, and end of stream skips metrics and TPOT
training.

## Disaggregated Serving

Set `endpointRoleLabel` to the label distinguishing prefill from decode pods. TPOT is
automatically neutralized for prefill-only endpoints (`prefill` and `encode-prefill`, setting
`TPOTValid=true` and `TPOTHeadroom=0`), ensuring TPOT doesn't affect scoring, admission, or
tier classification for pods that do not decode.

## Files

| File | Purpose |
|------|---------|
| `plugin.go` | Struct, factory, config, per-request context, queue helpers |
| `requestcontrol_hooks.go` | PreRequest, ResponseHeaderProcessor, ResponseBodyProcessor, RequestAbandoned hooks |
| `dataproducer_hooks.go` | Produce, Produces, Consumes |
| `training.go` | buildTrainingEntry, buildPredictionRequest, bulkPredict |
| `prediction.go` | generatePredictions, validatePrediction, TPOT neutralization |
| `running_request_tpot_slo_queue.go` | Per-pod request priority queue |
| `metrics.go` | Prometheus metric definitions and recording helpers |
| `duration.go` | Duration string JSON unmarshaler |
| `constants/` | Plugin type constant |
