# Model inference health

This opt-in alpha producer checks aggregated vLLM endpoints with small inference requests. It publishes reusable `InferenceHealth` state without changing routing or Pod readiness.

```yaml
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: model-inference-health
  parameters: {inactivityInterval: 10s, requestTimeout: 3s, maxObservationAge: 1m, maxConcurrentProbes: 4}
- type: models-data-source
  parameters: {scheme: http, interval: 10s}
- type: endpoint-health-filter
- type: max-score-picker
dataLayer: {sources: [{pluginRef: models-data-source}]}
schedulingProfiles: [{name: default, plugins: [{pluginRef: endpoint-health-filter}, {pluginRef: max-score-picker}]}]
```

The example shows defaults. Optional `scheme` is `http` or `https` with system certificates. Durations must be positive and at most 24h; evidence age must exceed inactivity plus 10 percent jitter and timeout. Concurrency is 1 to 64 per instance. Configure one instance per EPP. Endpoint notifications and model discovery are resolved automatically. Discovery requires one base model from `/v1/models`, excluding entries with parents. Missing or ambiguous models leave health unknown; model/endpoint replacement invalidates evidence and late results. Configure the model discovery interval on the source under `dataLayer.sources`.

Completed 2xx requests with response bytes postpone idle checks when Envoy identifies the selected address and port as the serving endpoint. Traffic cannot refresh probe evidence. A check sends a non-streaming one-token chat request for the discovered model and requires a successful, bounded chat completion response for that model within the timeout. Redirects and backend authentication are unsupported.

The monitor raises the base interval to at least one minute when requests are running or queued, or the running-request sample is missing or stale. The scheduler checks at intervals of at most one second, with up to 10 percent positive jitter and one outstanding probe per endpoint within the concurrency budget. Failure doubles the retry interval, capped at the greater of 60 seconds and the base interval; success resets backoff. Typed state retains model, known/up, reason, observation time and last success time.

| Metric | Meaning | Labels |
| --- | --- | --- |
| `llm_d_epp_model_inference_up` | 1 after success, 0 after a failed probe; absent for unknown/expired evidence or unavailable models. | `endpoint_name`, `namespace`, `port`, `producer_name`, `target_model_name` |
| `llm_d_epp_model_inference_probes_total` | Completed probes, including superseded results. | `producer_name`, `outcome`, `reason` |

Both metrics use EPP conventions and alpha stability. Outcomes are `success` or `error`; reasons are `success`, `http-error`, `transport-error`, `timeout`, `canceled`, `invalid-request`, `invalid-response`, or `response-too-large`. Model labels use the EPP limiter; endpoint/model removal deletes health series. Account for scrape timing. Unknown evidence is not failure or verified recovery.

Only aggregated endpoints without a role label with rank index zero are supported. The backend must accept the fixed text chat request. PD and multi-EPP coordination require separate support. Failures can reflect queueing, long prefill or connection issues; they do not identify GPU faults or measure throughput/quality.
