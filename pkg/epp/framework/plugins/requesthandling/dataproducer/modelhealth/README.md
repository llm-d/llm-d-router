# Model inference health

Enable one `model-inference-health` instance to monitor aggregated vLLM endpoints independently of routing and Pod readiness. Bind exactly one `models-data-source` with a positive polling interval, even when using `models-responder`. The example sets model discovery to 10s and shows the probe defaults.

```yaml
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: model-inference-health
  parameters: {inactivityInterval: 10s, requestTimeout: 3s, maxObservationAge: 1m, maxConcurrentProbes: 4, scheme: http}
- type: models-data-source
  parameters: {interval: 10s}
- type: max-score-picker
dataLayer: {sources: [{pluginRef: models-data-source}]}
schedulingProfiles: [{name: default, plugins: [{pluginRef: max-score-picker}]}]
```

A naturally completed 2xx response refreshes health for the first selected endpoint when the model matches and the parser reports generated tokens or nonempty completion text. The monitor ignores the response if the proxy reports a different serving address or port. Otherwise the monitor relies on a one-token, non-streaming chat probe. The reply must match the model and contain one choice ending in `stop` or `length` with content or positive completion usage (1 MiB maximum).

Running or queued requests and missing or stale load samples raise the target interval to at least one minute. Each consecutive failure doubles the current load-based interval. The monitor caps the delay before adding up to 10% jitter, reserving one scheduler tick and the request timeout before expiry. Valid output clears the backoff. Each EPP allows 1 to 64 concurrent probes and one per endpoint. Durations must be positive and at most 24h. The observation age must cover the idle interval plus 10% jitter, timeout and one tick.

Endpoints with a role label, rank header or nonzero rank are skipped. Discovery requires one base model ID without surrounding whitespace (1 to 256 bytes). Probes bypass proxies and redirects. When `VLLM_API_KEY` is set, probes use the same Bearer token as model discovery. For `https`, the system must trust the certificate and its IP SAN must match the endpoint.

The [metrics](../../../../../../../docs/metrics.md#plugin-info-and-model-rewrite) omit the health gauge when discovery fails (`model-unavailable`), before the first result (`unobserved`), or after expiry (`stale`), including when all probe slots are occupied. Queueing or transport errors can fail a probe.
