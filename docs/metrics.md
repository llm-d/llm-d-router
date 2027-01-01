# Metrics

The router deployment has three metric sources:

- The router pod runs the EPP. Its registry contains EPP metrics, plugin metrics, and KV-cache
  metrics.
- Model server pods expose engine metrics at `/metrics`. The EPP's `metrics-data-source` plugin
  fetches and parses each endpoint's metrics directly. The `core-metrics-extractor` selects the
  values used by routing plugins.
- The P/D sidecar coordinates disaggregated inference.

## Component overview

| Component | Metrics | Endpoint |
|---|---|---|
| EPP / router pod | EPP metrics, plugin metrics, and KV-cache metrics | EPP `/metrics`, default port `9090` |
| Model server / engine pods | vLLM or other engine metrics | Each model server's `/metrics` |
| P/D sidecar | Disaggregation request, stage latency/error, tool-field outcome, and MoRI-IO DNS metrics | Sidecar `/metrics` on `--metrics-port`, disabled by default |

The EPP sends HTTP or HTTPS requests directly to each model server endpoint, per the
`metrics-data-source` plugin's `scheme` parameter (default `http`).

## Metric naming

The tables in this document show complete metric names.

| Component | Metric prefix | Scope |
|---|---|---|
| EPP / router pod | `llm_d_epp_` | EPP request and latency, in-flight load, pool, scheduler, plugin, data layer, flow control, disaggregation, ext_proc, prefix indexer, multimodal, fairness, predicted latency, model rewrite, and KV-cache metrics. |
| Model server / engine | Engine-specific | Metrics exposed by the model server implementation. |
| P/D sidecar | `llm_d_disagg_sidecar_`, `moriio_dns_` | Disaggregation request, stage latency/error, tool-calling request-field outcome, and MoRI-IO peer DNS re-resolution metrics. |

The model server and sidecar metrics use separate registries and prefixes. See [Deprecated series](#deprecated-series)
for the legacy EPP names that remain available.

## Metric endpoints and flow

### Router pod / EPP

The EPP serves its controller-runtime registry at `/metrics` on the metrics port (default `9090`,
configurable with `--metrics-port`). It listens on all interfaces unless `--metrics-bind-address`
names an IP address such as `127.0.0.1`. Prometheus and the metrics Service reach the pod IP, so a
loopback address hides the endpoint from them. This endpoint contains the EPP metrics and all collectors
registered by EPP plugins, including the embedded KV-cache collectors. Metric authentication is
configurable via `--metrics-endpoint-auth` (default `true`). TLS is a separate setting, configurable
via `--metrics-cert-dir`; mutual TLS additionally requires `--metrics-client-ca-file`.

With authentication enabled, the EPP validates scrapes with a TokenReview and a
SubjectAccessReview. The Helm charts grant the EPP ServiceAccount `create` on both resources through
a ClusterRole when `router.monitoring.prometheus.auth.enabled` is `true`, so installing with that
setting requires permission to create cluster-scoped RBAC. Setting it to `false` serves `/metrics`
without authentication and renders no cluster-scoped RBAC.

A scraper must send a bearer token for an identity that is allowed `get` on the `/metrics`
non-resource URL. To grant that to a scraper ServiceAccount:

```bash
kubectl create clusterrole <release>-metrics-reader --verb=get --non-resource-url=/metrics
kubectl create clusterrolebinding <release>-metrics-reader \
    --clusterrole=<release>-metrics-reader \
    --serviceaccount=<namespace>:<scraper-sa>
```

The charts create this grant themselves for the ServiceMonitor and GMP PodMonitoring they render
when `router.monitoring.prometheus.enabled` is `true`.

### Model server / engine

The `metrics-data-source` plugin sends an HTTP or HTTPS request (`scheme`, default `http`; TLS
options include `caCertPath` and `clientCertPath`/`clientKeyPath` for mTLS) to each model server
endpoint's `/metrics` path (configurable) and parses the response. The `core-metrics-extractor`
selects configured values and stores them on the endpoint for scorers. These are model server
metrics, not EPP metrics. The raw engine metrics remain available at the model server endpoint.

### P/D sidecar

The sidecar serves its controller-runtime registry at `/metrics` on a dedicated port, separate from
the data-plane proxy port, so the model server's own `/metrics` stays reachable through the proxy.
This registry is separate from the router pod's EPP registry and contains the
[P/D sidecar request and stage](#pd-sidecar-request-and-stage-metrics),
[tool-calling request-field](#sidecar-tool-calling-request-fields), and
[MoRI-IO DNS re-resolution](#mori-io-dns-re-resolution) metrics.

The endpoint is disabled by default. Pass `--metrics-port` (e.g. `--metrics-port=9090`) to the
sidecar to enable it; `0` (the default) disables it. The `MORIIO_METRICS_ADDR` env var
(e.g. `:9090`) is a backward-compatible fallback, consulted only when `--metrics-port` is unset.

The endpoint serves plain HTTP by default. Pass `--metrics-cert-dir` with a directory containing
`tls.crt` and `tls.key` to serve it over TLS instead. Missing or invalid files stop the sidecar; the
metrics listener does not fall back to HTTP. The metrics TLS setting is independent of
`--secure-serving` and `--cert-path`, which apply to the sidecar data-plane listener.

The endpoint negotiates OpenMetrics, the only exposition format that can carry exemplars. A
scraper that does not ask for it keeps receiving the classic text format. No series is renamed,
since every sidecar counter already ends in `_total`; see [Exemplars](#exemplars) for what the
format change means for a scrape.

Configuring the metrics listener controls scraping; field checks and trace attributes do not
require that listener.

## Metrics catalog

Names below include the full subsystem prefix. EPP metrics use `llm_d_epp_` and the release stage is
ALPHA. Labels are listed in each metric table.

Client-derived label values are cardinality-bounded on EPP metrics that use them. `model_name` and
`target_model_name` from the request body share a cap of 1000 distinct values. Model names configured
through InferenceModelRewrite rules are pinned and keep their own labels even when the
individual or combination limit is full.

The `fairness_id` label, populated from the `x-llm-d-inference-fairness-id` header, an agent
identity, or their composition `<tenant>/<session>` when `requestHandler.composeFairnessIDs` is
enabled and a request carries both, has a cap that defaults to 1000 distinct values. Configure it with
`--fairness-id-metric-label-limit`; setting it to 0 collapses every `fairness_id` to `other`. Caps
apply over the lifetime of the process. Once a cap is reached, new values are reported as `other`.
A fairness ID longer than 256 bytes is replaced before flow control, metrics and tracing see it: it
keeps a prefix of the ID followed by `~sha256:` and the SHA-256 of the whole ID, 256 bytes in all, and
is then labeled like any other value. A value that is not valid UTF-8 is always reported as `other`.
Unless the fairness ID limit is 0, pinned IDs keep their own label under both limits.
These include `default-flow`, the ID given to requests that have none, and each fairness ID
named in the `flowWeights` table of a configured
`weighted-fair-share-fairness-policy`, except a key named `other` and a key the rule above always
reports as `other` (not valid UTF-8). A key longer than 256 bytes never matches, since a longer
request ID is replaced as described above. These IDs do not count against
the cap: each one adds a label value on top of it. The table is matched on the whole fairness ID,
so a tenant key does not cover composed `<tenant>/<session>` IDs. At startup the EPP logs the
limit and the number of pinned IDs (`pinnedFairnessIDs`).
These bounds apply whether or not the `flowControl` feature gate is enabled. When Flow Control is
enabled, it removes idle series for a `fairness_id` when the corresponding flow is garbage collected.
Composed IDs make the label session-granular for tenant-stamped traffic, so a pool that enables
`requestHandler.composeFairnessIDs` should size the cap for its session churn rather than its
tenant count.

EPP request metrics and the Flow Control queue size, queue bytes and queue duration metrics
share a limit of 1,023 distinct combinations of `model_name`, `target_model_name` and
`fairness_id` across all API surfaces. Enqueue duration uses only the fairness ID limit.
Combinations containing only pinned, empty or `other` values take no slots. Once the limit
fills, new combinations report each unpinned, nonempty model and fairness label as `other`.
Queries that filter on those labels can omit some traffic. All other labels retain their values,
including API surface, priority, outcome, reason and error code.

### Request and latency

These metrics are owned by EPP request and response instrumentation. They record the request
lifecycle handled by the router.

| Full metric name | Type | Labels | Notes |
|---|---|---|---|
| `llm_d_epp_request_total` | Counter | `model_name`, `target_model_name`, `fairness_id`, `priority`, `api_surface` | Requests processed after successful parsing and scheduling. |
| `llm_d_epp_requests_total` | Counter | `priority_class`, `fairness_id` | Requests by priority class (`critical` or `sheddable`). See [Priority class](#priority-class). |
| `llm_d_epp_priority_class_shed_total` | Counter | `priority_class`, `fairness_id` | Sheddable-band requests dropped under load. See [Priority class](#priority-class). |
| `llm_d_epp_priority_class_unknown_total` | Counter | `reason` | Empty, unrecognized, or repeated `x-llm-d-inference-priority-class` headers. `reason` is `invalid`. |
| `llm_d_epp_request_error_total` | Counter | `model_name`, `target_model_name`, `fairness_id`, `priority`, `api_surface`, `error_code` | Errored requests, including early rejections. A request evicted after dispatch is counted with `error_code="ResourceExhausted"`. A model server response with a 5xx status is counted with `error_code="ModelServerError"`, and one with a 4xx status with `error_code="ModelServerClientError"`. Carries a trace exemplar; see [Exemplars](#exemplars). |
| `llm_d_epp_request_outcome_total` | Counter | `model_name`, `target_model_name`, `fairness_id`, `priority`, `api_surface`, `outcome`, `reason` | Requests by how they ended. See [Request outcomes](#request-outcomes). |
| `llm_d_epp_request_duration_seconds` | Histogram | `model_name`, `target_model_name`, `fairness_id`, `priority`, `api_surface` | End-to-end request latency on response completion. Carries a trace exemplar; see [Exemplars](#exemplars). |
| `llm_d_epp_request_size_bytes` | Histogram | `model_name`, `target_model_name`, `fairness_id`, `priority`, `api_surface` | Request body size. |
| `llm_d_epp_request_body_buffered_bytes` | Gauge | None | Buffered request body bytes currently held by the EPP. |
| `llm_d_epp_request_body_budget_rejections_total` | Counter | None | Requests rejected with HTTP 429 because the shared request-body memory budget was full. |
| `llm_d_epp_response_size_bytes` | Histogram | `model_name`, `target_model_name`, `fairness_id`, `priority`, `api_surface` | Response body size. |
| `llm_d_epp_request_input_tokens` | Histogram | `model_name`, `target_model_name`, `fairness_id`, `priority`, `api_surface` | Input token count. |
| `llm_d_epp_request_output_tokens` | Histogram | `model_name`, `target_model_name`, `fairness_id`, `priority`, `api_surface` | Output token count. |
| `llm_d_epp_request_cached_tokens` | Histogram | `model_name`, `target_model_name`, `fairness_id`, `priority`, `api_surface` | Prompt tokens served from cache. |
| `llm_d_epp_request_running` | Gauge | `model_name`, `target_model_name`, `fairness_id`, `priority`, `api_surface` | Requests currently in flight. |
| `llm_d_epp_request_ntpot_seconds` | Histogram | `model_name`, `target_model_name`, `fairness_id`, `priority`, `api_surface` | Normalized time per output token. Carries a trace exemplar; see [Exemplars](#exemplars). |
| `llm_d_epp_request_ttft_seconds` | Histogram | `model_name`, `target_model_name`, `fairness_id`, `priority`, `api_surface`, `streaming` | Time to first token. Carries a trace exemplar; see [Exemplars](#exemplars). |
| `llm_d_epp_request_streaming_tpot_seconds` | Histogram | `model_name`, `target_model_name`, `fairness_id`, `priority`, `api_surface` | Time per output token for streaming. Carries a trace exemplar; see [Exemplars](#exemplars). |
| `llm_d_epp_request_streaming_itl_seconds` | Histogram | `model_name`, `target_model_name`, `fairness_id`, `priority`, `api_surface` | Inter-token latency for streaming. Carries a trace exemplar; see [Exemplars](#exemplars). |
| `llm_d_epp_body_fields_sanitized_total` | Counter | `component`, `route`, `action` | External text requests where EPP stripped or rejected client prompt token IDs, render fingerprints, KV transfer fields, or EC transfer fields. |
| `llm_d_epp_trusted_caller_auth_failures_total` | Counter | `check`, `reason` | Failed trusted caller authentication checks. `check` is `body_fields` for `x-llm-d-trusted-caller-auth` verification of router-owned body fields, or `routing_headers` for `x-llm-d-trusted-routing-auth` verification of protected routing headers. `reason` is `missing`, `malformed`, `expired`, or `invalid`. |

Requests answered locally by a responder, such as `GET /v1/models`, are not counted in
`llm_d_epp_request_total` or `llm_d_epp_request_size_bytes`. A responder error is counted in
`llm_d_epp_request_error_total` with empty `model_name` and `target_model_name` labels.

The `api_surface` label identifies generation APIs with the values `messages`,
`chat_completions`, `completions`, `responses`, `vllm_generate`, and `sglang_generate`.
`vllm_generate` also covers the gRPC methods `vllm.Inference/Generate` and
`vllm.Inference/GenerateStream`, and `sglang_generate` covers `sglang.api.v1.SglangService/Generate`.
Responses item reads (`/v1/responses/{id}`), auxiliary token-count and render routes,
`vllm.grpc.engine.VllmEngine` gRPC methods, Vertex AI paths, and missing or unrecognized paths
use `unknown`. EPP captures the surface from the incoming path before routing can rewrite it.
The corresponding request span carries `llm_d.epp.api_surface`, including requests without
tools and requests rejected during parsing.

Request volume and errors per second can be queried separately by surface:

```promql
sum by (api_surface) (rate(llm_d_epp_request_total[5m]))
sum by (api_surface) (rate(llm_d_epp_request_error_total[5m]))
```

The request counter excludes parsing and scheduling failures; the error counter includes
those failures. Their ratio does not represent the error fraction of all incoming requests.
Latency observations require response completion and exclude interrupted requests.
Token usage is observed once on response completion, including usage accumulated across
Messages streaming events. Input tokens include uncached and cached prompt tokens;
`request_cached_tokens` records the cache-read subset reported by the model server.
Interrupted streams contribute no completed-request token observations. The running-request
gauge releases each request when it completes or its ext_proc stream closes.

`llm_d_epp_request_input_tokens`, `llm_d_epp_request_output_tokens`,
`llm_d_epp_request_cached_tokens`, `llm_d_epp_request_ntpot_seconds`,
`llm_d_epp_request_streaming_tpot_seconds` and the `latency-reporter` plugin's
`llm_d_epp_latency_tpot_seconds` take their token counts from the `usage` block of the response.
vLLM includes `usage` in a chat completions, completions or `/inference/v1/generate` stream only
when the request sets `stream_options.include_usage` or the server runs with
`--enable-force-include-usage`. A stream without it adds no observation to these metrics, but
`llm_d_epp_request_total` and `llm_d_epp_request_ttft_seconds` still count it. To cover every
stream, set `requestHandler.requestStreamUsage: true` in the EndpointPickerConfig. The EPP then
adds `stream_options.include_usage` to a stream that does not ask for usage and removes the final
chunk with an empty `choices` list from the response. In a chat completions or completions stream,
vLLM sends `system_fingerprint` on that chunk instead of the last content chunk when
`include_usage` is set, so the client receives the stream without `system_fingerprint`. A stream is
forwarded unchanged when it sets `stream_options.continuous_usage_stats` to anything other than
null or false, or sets `include_usage` to a non-null value other than a JSON boolean. vLLM coerces
such a value or rejects the request, so the stream reports `usage` only when vLLM reads
`include_usage` as true. Running vLLM with `--enable-force-include-usage` also covers every stream,
but clients then receive `usage` in every chat completions, completions and
`/inference/v1/generate` stream, including that final chunk. Messages and Responses streams carry
`usage` without either setting.

Per-surface p95 latency uses the histogram buckets:

```promql
histogram_quantile(0.95,
  sum by (le, api_surface) (rate(llm_d_epp_request_duration_seconds_bucket[5m]))
)
```

Selectors return a separate series for each surface. Use `sum without (api_surface)`
for counters and histogram buckets to combine surfaces while preserving other labels.
Queries joining these metrics to metrics without `api_surface` need explicit aggregation
or vector matching.

#### Streaming latency buckets

`llm_d_epp_request_streaming_tpot_seconds` and `llm_d_epp_request_streaming_itl_seconds` use
5 ms bucket spacing from 5 ms through 50 ms, the range interactive decoding falls in, and keep
the original edges outside it.

Either ladder can be replaced independently, in the `metrics` section of the EPP
configuration file:

```yaml
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
metrics:
  requestTPOTBuckets: [0.005, 0.01, 0.02]
  requestITLBuckets: [0.005, 0.01]
plugins:
  # ...
schedulingProfiles:
  # ...
```

Both histograms are process-wide and are built once during metric registration, which happens
after the configuration file is parsed, so this is a global setting rather than a plugin
parameter. Edges are in seconds and must be finite, positive and strictly increasing, and a
ladder is limited to 64 edges; the `+Inf` bucket is implicit, and an invalid list fails startup
rather than falling back silently. **A histogram whose key is omitted uses the refined default
edges described above**, and setting one key does not change the other. An explicitly empty
list is rejected, so a typo cannot silently restore the defaults.

Longer ladders increase series cardinality and can affect rolling-upgrade query windows:

- **Cardinality.** Every edge is one more series per label combination, on top of `_sum` and
  `_count`, so the cost scales with the number of distinct
  `model_name`/`target_model_name`/`fairness_id`/`priority`/`api_surface` combinations a deployment produces.
  The 64-edge limit bounds that growth; it leaves room above both default ladders, which have
  25 and 21 edges.
- **Rolling upgrades.** Pods on the old and new layouts expose different `le` sets at the same
  time, so a query window spanning both can combine two bucket layouts until the rollout
  finishes.

### Priority class

`x-llm-d-inference-priority-class` selects the class. `sheddable` is admitted at priority `-1`.
`critical`, a missing header, and an invalid header keep the InferenceObjective priority. Values
are lowercase and matched exactly. An empty, unrecognized, or repeated header is invalid and
increments
`llm_d_epp_priority_class_unknown_total{reason="invalid"}`. The raw header text is not a label.

`llm_d_epp_requests_total` counts each request once. `priority_class` is the class after that
resolution, not the admission priority. `llm_d_epp_priority_class_shed_total` increments when
a negative-priority request returns `rejected-saturated`. This includes immediate saturation
rejections, full-queue rejections, and queued sheddable requests dropped to free shared queue
capacity for a higher-priority request. Queue wait expiry, per-flow limits, missing endpoints,
client disconnects, and internal errors are excluded. A `critical` request that kept a negative
objective priority contributes to the `critical` series.

`fairness_id` uses the same cap as the other EPP series. A request with no fairness id is
`default-flow`. The scheduling span carries `llm_d.epp.priority_class` beside `request_prio`.

For one fairness id, the committed fraction and the excess shed rate are:

```promql
sum by (fairness_id) (rate(llm_d_epp_requests_total{priority_class="critical"}[5m]))
/
sum by (fairness_id) (rate(llm_d_epp_requests_total{priority_class=~"critical|sheddable"}[5m]))

sum by (fairness_id) (rate(llm_d_epp_priority_class_shed_total{priority_class="sheddable"}[5m]))
/
sum by (fairness_id) (rate(llm_d_epp_requests_total{priority_class="sheddable"}[5m]))
```

Admission behavior, the flow-control gate, and the saturation polling window are in
[Configure optimistic scheduling](./optimistic-scheduling.md).

#### Request outcomes

`llm_d_epp_request_outcome_total` counts each request once, when its stream ends. It covers requests
whose body reached the EPP and whose ending the EPP observes.

| `outcome` | Meaning | `reason` |
|---|---|---|
| `completed` | The model server answered with a status below 400 and the response finished without an error event or SGLang gRPC error item. | empty |
| `rejected` | Dropped before it reached a model server. | The `x-llm-d-request-dropped-reason` value sent to the client, for example `rejected-saturated` or `rejected-flow-limit`. |
| `evicted` | Dispatched, then evicted to free capacity. | The dropped-reason value, for example `evicted`. |
| `cancelled` | The stream was torn down before the response finished, usually because the client disconnected, either while queued or after dispatch. In `cmd/router` also when the Coordinator stops reading a response that it cannot use, for example one that is malformed or too large for `force_stream`. | `rejected-context-cancelled` if the client left while queued, otherwise empty. |
| `deferred` | The EPP answered 204 without forwarding the request. The conditional-decode gate does this on a cache miss. Not counted in `llm_d_epp_request_error_total` or `llm_d_epp_request_total`. | Why the EPP answered: `cache_miss` for the conditional-decode gate. |
| `failed` | Any other error, before or after dispatch, including a 4xx or 5xx response status, a gRPC error status in the trailers, or an error event or SGLang gRPC error item in a streamed response, classified by the status it names. | The `error_code` value used by `llm_d_epp_request_error_total`. |

When more than one applies, `evicted` wins over the error that ends the stream, and an error or a
4xx or 5xx status wins over `cancelled`, unless the error only says the client left while queued.

Routes that skip response processing, such as `/render`, are not counted because the EPP stops
observing them once they are routed. `llm_d_epp_request_total` still counts them, but it does not
count requests that fail or are rejected before dispatch, so compare outcomes with each other rather
than with `llm_d_epp_request_total`.

Flow Control uses "evicted" for requests removed from its queue before dispatch. Those requests end
as `rejected` here, with a reason such as `rejected-ttl-expired`, unless the client left while queued,
which ends as `cancelled`.

With the disaggregation coordinator, each phase is a separate EPP request and is counted on its own,
except phases on routes that skip response processing.

#### Per-tenant view

Every request metric carries `fairness_id`, so per-tenant load can be read from existing series.
Scope these queries to one pool, for example by its scrape `job`.

```promql
# Requests in flight per tenant (dispatched, plus queued when Flow Control is enabled).
sum by (fairness_id) (llm_d_epp_request_running)
sum by (fairness_id) (llm_d_epp_flow_control_queue_size)

# Each tenant's share of in-flight requests. Sums across EPP replicas before dividing.
sum by (fairness_id) (llm_d_epp_request_running) / scalar(sum(llm_d_epp_request_running))

# Token rate per tenant. Recorded only when a response reports usage, so cancelled or evicted
# streams may add nothing; a missing observation is not zero usage.
sum by (fairness_id) (rate(llm_d_epp_request_input_tokens_sum[5m]))
sum by (fairness_id) (rate(llm_d_epp_request_output_tokens_sum[5m]))

# How each tenant's requests ended.
sum by (fairness_id, outcome) (rate(llm_d_epp_request_outcome_total[5m]))
```

The recording rule `llm_d:epp_request_running:ratio` (see
[Fairness ID resolution](#fairness-id-resolution)) records the share per pool.

#### Exemplars

Metrics whose notes say they carry a trace exemplar attach the request's trace context
to each observation as a Prometheus exemplar, so a point on a latency graph, or a jump
in the error rate, can be opened as the trace behind it.

| Exemplar label | Present when |
|---|---|
| `trace_id` | The request's trace is sampled. |
| `span_id` | The observing component's tracing is on. With it off, only `trace_id` is attached. |

On the P/D sidecar's stage durations, `span_id` names the sidecar's `forward_request` span,
the parent of its `prefill` and `decode` spans, since not every connector opens a span per
stage. A Mooncake or SGLang prefill that finishes after `forward_request` has ended carries
only `trace_id`.

Two things are needed to see them:

- **Prometheus must store exemplars.** They are dropped unless it runs with
  `--enable-feature=exemplar-storage`.
- **The scrape must use OpenMetrics.** Exemplars have no representation in the classic
  text format. Prometheus requests OpenMetrics by default, so its scrapes switch to
  OpenMetrics with no scrape config change. No series is renamed, since every
  counter already ends in `_total`. On Prometheus 2.x, whole-number histogram bounds are
  ingested as `le="1.0"` rather than `le="1"` (Prometheus 3 normalizes both to `1.0`),
  which only matters to queries matching `le` exactly. Scrapers that do not ask for
  OpenMetrics keep receiving the classic format.

Grafana turns the exemplar into a link to the trace when the Prometheus data source has
an exemplar link configured to a traces backend.

### Tool-calling request integrity

EPP collects tool-calling telemetry when `--enable-tool-calling-telemetry` is set. The
flag defaults to false. Trace export also requires tracing to be enabled.

This counter records observed outcomes for supported tool-calling request fields. It does not
include field values or request content.

Request checks cover Chat Completions (`tools`, `tool_choice`, `parallel_tool_calls`,
`response_format`), Messages (`tools`, `tool_choice`), and Responses (`tools`, `tool_choice`,
`parallel_tool_calls`). Provider-prefixed inference endpoints are supported. For
`component="epp"`, render, count-token, and response-management subpaths are excluded.
Responses structured output (`text.format`) is outside these field checks.

The `component` label distinguishes the EPP inference-request boundary (`epp`) from the
EPP-side HTTP tokenizer client (`tokenizer_http`). The tokenizer compares the serialized
input with the render copy after render-only transformations, once per call across retries.
For HTTP Messages compatibility conversion, the comparison baseline is the original
tool fields translated to Chat Completions format. Tool-choice modes and
`disable_parallel_tool_use` are translated, and spans retain the Messages API summary.
Its counters check local request-field preservation, not render success or template intent.
Warmup calls, absent fields, unavailable endpoints, and failed telemetry capture are excluded.

| Full metric name | Type | Labels | Notes |
|---|---|---|---|
| `llm_d_epp_tool_calling_field_status_total` | Counter | `component`, `direction`, `field`, `status` | Observed request-field preservation, change, drop, or rejection outcomes. |

The `llm_d.tool_calling.present` trace attribute indicates that a supported `tools`,
`tool_choice`, or `parallel_tool_calls` field was supplied, including empty or null values.
Chat Completions `response_format` is compared separately for integrity. Requests containing
only `response_format` report its field status and `present=false`, without tool-choice or
tool-count attributes.

At the EPP inference-request boundary, errors unrelated to tool fields, scheduling failures,
and failures to read fields for telemetry produce no field-status metrics. The trace retains summary metadata, such as tool presence,
tool-choice mode, and a tool-count bucket, when it can be read from the incoming request.
EPP reports `rejected` only for a supported field identified by the parser as causing the
request to fail. This covers invalid JSON types in `tools` for Chat Completions and Messages,
including typed fields within Messages tool definitions. EPP does not add validation rules
for fields the parsers accept.

### Tool-calling response traces

When EPP processes a Chat Completions or Messages response, including provider-prefixed
endpoints, recording request spans receive four boolean attributes if the incoming request
has `llm_d.tool_calling.present=true`. Inspection supports JSON and SSE responses. Presence
covers non-empty Chat Completions `tool_calls` or legacy `function_call` fields and Messages
`tool_use` blocks.

| Trace attribute | Meaning |
|---|---|
| `llm_d.tool_calling.response.upstream_present` | Tool call observed in a completed JSON body or SSE event received by EPP. |
| `llm_d.tool_calling.response.forwarded_present` | Tool call observed in a completed JSON body or SSE event whose body bytes were successfully sent to Envoy. |
| `llm_d.tool_calling.response.upstream_detection_incomplete` | Upstream response interrupted or received content could not be fully inspected. |
| `llm_d.tool_calling.response.forwarded_detection_incomplete` | Forwarding interrupted or sent content could not be fully inspected. |

During inspection, malformed JSON, unfinished SSE data events, and SSE events exceeding the
1 MiB buffer limit set the corresponding incomplete flag. SSE events require a terminating blank line.
A `*_present=false` value with `*_detection_incomplete=true` leaves tool-call presence unknown.
Presence can remain `true` alongside an incomplete flag after an observed event and a later
interruption. Each direction stops inspecting events after detecting presence, so these flags
do not validate all later SSE events or tool arguments.

Forwarded observations confirm successful ext-proc sends to Envoy; application receipt and semantic
preservation of tool calls remain unverified. These attributes contain no response bodies,
tool names, or tool arguments, and do not measure model-server tool-parser quality.

### Baggage trace attributes

`--trace-baggage-keys` takes a comma-separated list of W3C Baggage keys. EPP records each listed
key found in the request's `baggage` headers as an attribute on the request span, named after the
key. Multiple `baggage` headers are merged, and a repeated key keeps its last value. If the
combined headers exceed 8192 bytes, all baggage is dropped. The list is empty by default, which
records none. Values longer than 256 bytes are cut to that length. An attribute EPP sets itself
keeps its value when a baggage key has the same name.
Baggage is set by the client, so list only keys that are safe to export to the tracing backend.

### Inference pool

These metrics are owned by EPP pool aggregation. They summarize model-server endpoint metrics for
an `InferencePool`.

| Full metric name | Type | Labels | Notes |
|---|---|---|---|
| `llm_d_epp_average_kv_cache_utilization` | Gauge | `name` (InferencePool name) | Mean KV-cache utilization across the pool. |
| `llm_d_epp_average_queue_size` | Gauge | `name` (InferencePool name) | Mean queue depth. |
| `llm_d_epp_average_running_requests` | Gauge | `name` (InferencePool name) | Mean in-flight requests. |
| `llm_d_epp_std_dev_kv_cache_utilization` | Gauge | `name` (InferencePool name) | Spread of KV-cache utilization. |
| `llm_d_epp_std_dev_queue_size` | Gauge | `name` (InferencePool name) | Spread of queue depth. |
| `llm_d_epp_std_dev_running_requests` | Gauge | `name` (InferencePool name) | Spread of in-flight requests. |
| `llm_d_epp_ready_endpoints` | Gauge | `name` (InferencePool name) | Ready endpoints in the pool. |
| `llm_d_epp_per_endpoint_queue_size` | Gauge | `name` (InferencePool name), `model_server_endpoint` | Per-endpoint queue depth. |
| `llm_d_epp_per_endpoint_nixl_failed_transfers_total` | Counter | `name` (InferencePool name), `model_server_endpoint` | Per-endpoint failed NIXL KV cache transfers. |
| `llm_d_epp_per_endpoint_nixl_failed_notifications_total` | Counter | `name` (InferencePool name), `model_server_endpoint` | Per-endpoint failed NIXL KV cache notifications. |
| `llm_d_epp_per_endpoint_nixl_kv_expired_requests_total` | Counter | `name` (InferencePool name), `model_server_endpoint` | Per-endpoint requests whose KV cache expired before it was read. |

The `llm_d_epp_per_endpoint_nixl_*` series expose the counters that the
[core metrics extractor](../pkg/epp/framework/plugins/datalayer/extractor/metrics/README.md#attributes-produced)
reads from each endpoint. A series appears once an endpoint reports the counter, and restarts from
zero when the model server restarts. If an endpoint stops reporting the counter while its pod stays
Ready, the series keeps its last value.

### Scheduler

These metrics are owned by EPP scheduler instrumentation. Their declarations in
[`zz_generated.scheduler_metrics.go`](../pkg/epp/metrics/zz_generated.scheduler_metrics.go)
and the table below are generated from
[`scheduler-metrics.yaml`](../pkg/common/observability/semconv/registry/scheduler-metrics.yaml).
Edit the registry and run `make update-telemetry`; `make verify-telemetry` checks for drift.
The registry supplies Prometheus names, histogram boundaries, and positional label order.
Generation requires the `llm_d_epp_` name prefix and unique label positions covering `0..n-1`.
Metric descriptions supply the Prometheus help text and the documentation. The registry's
`unit` and `stability` fields are metadata and are not consumed by these templates. Collectors
retain their `ALPHA` help prefix; unit suffixes come from `metric_name`.
Other sections of this catalog are maintained manually.

<!-- BEGIN GENERATED SCHEDULER METRICS -->

| Full metric name | Type | Labels | Notes |
|---|---|---|---|
| `llm_d_epp_scheduler_attempts_total` | Counter | `status`, `target_model_name`, `endpoint_name`, `namespace`, `port` | Total number of scheduling attempts. |
| `llm_d_epp_scheduler_e2e_duration_seconds` | Histogram | - | End-to-end scheduling latency distribution in seconds. Carries a trace exemplar; see [Exemplars](#exemplars). |
| `llm_d_epp_scheduler_failures_total` | Counter | `reason` | Total number of failed scheduling attempts, by reason. Each attempt counted with `status="failure"` in `llm_d_epp_scheduler_attempts_total` is counted here once. |
| `llm_d_epp_scheduler_filter_eliminated_total` | Counter | `profile`, `plugin_type`, `plugin_name` | Total number of candidate endpoints removed by scheduling filters, by scheduler profile, plugin type and plugin name. Filters after the one that removes the last candidate do not run, so that filter is the last one counted for the run. |

<!-- END GENERATED SCHEDULER METRICS -->

Each scheduler invocation records an attempt and latency, including failures.

`reason` is one of:

| Reason | Meaning |
|---|---|
| `all_filtered` | The filters of at least one scheduler profile removed every candidate, and the profile handler failed the attempt. `llm_d_epp_scheduler_filter_eliminated_total` shows which filter removed them. |
| `no_profile_selected` | The profile handler selected no scheduler profile to run, for example a `header-profile-handler` request whose header names no configured profile. |
| `profile_handler_error` | The profile handler failed the attempt with every profile run succeeding, or wrote a request attribute it does not declare. |
| `plugin_panic` | A filter, scorer, picker or the profile handler panicked. `llm_d_epp_plugin_panics_total` names the plugin. |
| `internal_panic` | A non-plugin panic unwound out of `Scheduler.Schedule`. |

Requests rejected before scheduling, when no endpoint matches the request or screeners remove every
candidate, are not scheduling attempts and are not counted by these metrics.

### EPP processing overhead

These metrics are owned by EPP request and response processing instrumentation.

| Full metric name | Type | Labels | Notes |
|---|---|---|---|
| `llm_d_epp_request_processing_duration_seconds` | Histogram | `api_surface` | Time from request receipt until the request body has been handled. Includes admission control, so with flow control enabled this covers queue wait; `llm_d_epp_flow_control_request_queue_duration_seconds` separates it out. |
| `llm_d_epp_response_processing_duration_seconds` | Histogram | `api_surface` | Sum of the per-chunk handler slices for a streamed response, so model server generation time between chunks is excluded. For a non-streaming response, the interval from response headers to completion. |

Request processing observations include parsing and admission failures. Response processing
observations include interrupted streams that reached the response phase.

### Plugin, info, and model rewrite

These metrics come from EPP plugin instrumentation, EPP build information, and model-rewrite
decisions.

| Full metric name | Type | Labels | Notes |
|---|---|---|---|
| `llm_d_epp_plugin_duration_seconds` | Histogram | `extension_point`, `plugin_type`, `plugin_name` | Per-plugin execution time. |
| `llm_d_epp_plugin_panics_total` | Counter | `extension_point`, `plugin_type`, `plugin_name` | Plugin panics that the EPP recovers at scheduling, `DataProducer`, and request-control wrappers and in `EvictionQueue`. Data-layer extractor panics increment `llm_d_epp_datalayer_extract_errors_total` instead. Each log entry includes the stack trace. Panics in plugins that prepare data, decide on, or schedule a request fail that request with an internal error. Panics in response observation, request cleanup, or eviction policy plugins leave the request running. An eviction policy panic also removes the affected requests from the eviction heap. `ResponseBody` logs once per response, so this counter can exceed the number of log entries. The `ext_proc` stream recovery interceptor logs other synchronous stream panics and returns an internal error without incrementing this counter. |
| `llm_d_epp_info` | Gauge | `commit`, `build_ref` | Build info. |
| `llm_d_epp_model_rewrite_decisions_total` | Counter | `model_rewrite_name`, `model_name`, `target_model` | Model-rewrite decisions. |

### Configuration reload

| Full metric name | Type | Labels | Notes |
|---|---|---|---|
| `llm_d_epp_config_reload_total` | Counter | `result` | Reload activity by result. Values are `success`, `invalid`, `unsupported`, `read_error`, and `watch_error`. `watch_error` includes watcher setup failures and errors reported by a running watcher. |
| `llm_d_epp_config_active_generation` | Gauge | None | Active scheduler generation. Starts at 1 when file watching is enabled and increases on each successful reload. |
| `llm_d_epp_config_last_reload_success_timestamp_seconds` | Gauge | None | Unix timestamp of the last successful reload. Starts at 0. |

### Data layer

These metrics are owned by the EPP data-layer runtime. `source_type` is the data-source plugin
type; no endpoint, pod or plugin-instance labels are emitted.

| Full metric name | Type | Labels | Notes |
|---|---|---|---|
| `llm_d_epp_datalayer_polls_total` | Counter | `source_type`, `outcome` | Polls the collector ran, by outcome. `outcome` is `success`, `error` or `timeout`. |
| `llm_d_epp_datalayer_poll_duration_seconds` | Histogram | `source_type` | Wall-clock time of each `Dispatch` call, from the call to its return. The histogram uses cumulative buckets with finite upper bounds from 0.5 ms to 2.5 s. The per-poll deadline is 1 s. |
| `llm_d_epp_datalayer_poll_errors_total` | Counter | `source_type` | Polls whose `Dispatch` returned an error. |
| `llm_d_epp_datalayer_extract_errors_total` | Counter | `source_type`, `extractor_type` | Extractor failures. |

A poll is one `Dispatch` call on a polling source for one endpoint. Ticks a source skips because
of its configured interval are not polls and are not counted. A poll interrupted by collector
shutdown (the parent context is cancelled) is dropped from `polls_total` and
`poll_duration_seconds` and leaves `poll_errors_total` and the endpoint's `PollStatus` untouched.

`outcome` is decided after `Dispatch` returns:

- `timeout`: the per-poll deadline expired, whatever `Dispatch` returned. A source that returns
  nil after its context expired (for example, a source that stops running extractors once the
  context is done) counts here.
- `error`: the deadline did not expire and `Dispatch` returned a non-nil error, including a
  `context.Canceled` the source produced itself.
- `success`: the deadline did not expire and `Dispatch` returned nil. Extractors run inside
  `Dispatch` may still have failed; those failures are in `extract_errors_total`.

`poll_errors_total` and `PollStatus` follow the returned error alone: a `timeout` with a nil
return increments `polls_total` but not `poll_errors_total`, and does not start a failure run.
`poll_errors_total` is therefore not `error` plus `timeout` in general. For poll-level failures
(the source could not produce data, or ran past its deadline) alert on
`polls_total{outcome!="success"}`. A poll whose extractors failed still counts as `success`,
because `Dispatch` returned nil; those refresh failures are visible only in `extract_errors_total`.

All three `outcome` series and the duration histogram are created at zero when a collector
starts for a source type, so a first `error` or `timeout` after a healthy run is a 0 to 1
increment that `rate()` and `increase()` can see, not a series that first appears at `1`.

### Load snapshot source

These alpha metrics are registered and recorded by `load-snapshot-source` when configured.

| Full metric name | Type | Labels | Notes |
|---|---|---|---|
| `llm_d_epp_load_snapshot_source_active_subscribers` | Gauge | `plugin_name` | Number of endpoints with an active ZMQ load-snapshot subscriber. |
| `llm_d_epp_load_snapshot_source_frames_received_total` | Counter | `plugin_name` | Total valid ZMQ load-snapshot frames received and published. |
| `llm_d_epp_load_snapshot_source_frames_dropped_total` | Counter | `plugin_name`, `reason` | Dropped frames by reason (`decode_error`, `duplicate_sequence`, `conflated`). |
| `llm_d_epp_load_snapshot_source_reconnects_total` | Counter | `plugin_name`, `reason` | Subscriber reconnect attempts by reason (`dial_error`, `recv_error`, `idle_timeout`). |

### Cross-replica state sync

These metrics are emitted only when a cross-replica syncer is configured and at least one
plugin or flow control shares state through it. They describe what this replica publishes to its peers.
`state_key` is the key the state is shared under: for a plugin, for example, the in-flight load of one
`inflight-load-producer` instance; for flow control, `flowcontrol-priorityband-demand:<namespace>/<name>`,
whose values are the queued work of each priority band. No endpoint, band, or pod labels are emitted.

| Full metric name | Type | Labels | Notes |
|---|---|---|---|
| `llm_d_epp_cross_replica_publishes_total` | Counter | `state_key`, `outcome` | Values handed to the syncer, by outcome. `outcome` is `success`, `error` (the syncer refused the write), or `timeout` (the publish deadline expired, including endpoints left unattempted). One publish cycle adds one count per attempted endpoint, or per priority band for the flow control key; an endpoint removed during the cycle is not attempted. |
| `llm_d_epp_cross_replica_last_publish_timestamp_seconds` | Gauge | `state_key` | Unix time of the last clean publish cycle: at least one value published and none failed. A cycle with any failure leaves it unchanged. Absent until the first clean cycle. |
| `llm_d_epp_cross_replica_publish_cycle_duration_seconds` | Histogram | none | Wall-clock time of one publish cycle over every registered endpoint. Buckets run from 0.5 ms to 2.5 s. |

The publish failure log is rate limited to one line every 30 seconds, so during a syncer outage
these counters are the complete record. Every `outcome` series is created at zero when the
publisher starts. A cycle cut short by shutdown is not recorded.

Peers keep using the last value this replica published until the syncer's `stateTTL` expires
it, so the age of the last clean cycle bounds how stale this replica's load can look to them.
Because one failing endpoint stops the clock, this also catches an endpoint that never
publishes while the others do:

```promql
time() - llm_d_epp_cross_replica_last_publish_timestamp_seconds
```

To alert on a syncer that is failing for this replica (`timeout` points at a slow syncer,
`error` at one refusing writes):

```promql
sum by (pod, state_key) (rate(llm_d_epp_cross_replica_publishes_total{outcome=~"error|timeout"}[5m])) > 0
```

A publish cycle that takes longer than `dataLayer.crossReplica.syncInterval` delays the next one, so
peers see older state than the interval suggests. Compare the cycle duration with the interval:

```promql
histogram_quantile(0.99, sum by (le) (rate(llm_d_epp_cross_replica_publish_cycle_duration_seconds_bucket[5m])))
```

These metrics cover the publish side only. How old the peer values a replica reads are depends
on the syncer and is not reported.

#### P2P syncer traffic, drops and links

The Alpha metrics below cover the links from this replica to its peers and what it drops on
receive. `protocol` is `v1` or `v2`. Counters start at zero when the plugin first registers them
and keep their values when the plugin is reloaded in the same process.

| Full metric name | Type | Labels | Notes |
|---|---|---|---|
| `llm_d_epp_p2p_syncer_sent_messages_total` | Counter | `protocol` | Messages sent to peers, including heartbeats, resends and repair pages. The `v2` `Hello` and `Leaving` are not counted. |
| `llm_d_epp_p2p_syncer_sent_bytes_total` | Counter | `protocol` | Bytes of those messages. |
| `llm_d_epp_p2p_syncer_drops_total` | Counter | `protocol`, `reason` | `queue_full`: a message not queued for one peer because its send queue is full. `max_peers`: a message or `v2` stream from a replica beyond the tracked peers. `endpoint_limit`: each endpoint that `maxEntriesPerKey` evicted from a state key, and each snapshot value or sequence page that a full key rejected. One endpoint can count several times, so this is not a number of distinct endpoints. `sequence_window_limit`, `sequence_peer_limit` and `sequence_total_limit`: a received `v2` window over the per-window, per-peer or total memory limit. |
| `llm_d_epp_p2p_syncer_resends_total` | Counter | `protocol` | Attempts to resend the published state to one peer, one each time its link connects. Attempts that fail or have nothing to send count too. |
| `llm_d_epp_p2p_syncer_peer_links` | Gauge | `state` | Links to discovered peers. `state` is `connected` (stream open) or `disconnected`. |
| `llm_d_epp_p2p_syncer_max_peer_queued_bytes` | Gauge | none | Most bytes queued for one peer. On `v2`, this includes retained delete batches and the scheduled frame, counting a scheduled delete fragment only once. Coalesced values count when scheduled. |

The [plugin README](../pkg/epp/framework/plugins/datalayer/cross_plugin/p2p/README.md) lists the
limits. The log line of a drop names the peer, or for `endpoint_limit` the state key.

A full queue does not fail the publish: `llm_d_epp_cross_replica_publishes_total` counts it as
`success`. A disconnected peer can fill its queue with deletes, which survive reconnect.
Read `queue_full` together with `peer_links`.

```promql
sum by (pod, reason) (rate(llm_d_epp_p2p_syncer_drops_total[5m])) > 0
```

#### P2P syncer v2 sequenced lag and repair

The Alpha metrics below cover windows exchanged over links that negotiate
sequenced v2 updates. Only locally registered keys appear in `state_key`.

| Full metric name | Type | Labels | Notes |
|---|---|---|---|
| `llm_d_epp_p2p_syncer_sequenced_lagging_windows` | Gauge | `state_key` | Receive windows awaiting generations advertised by a publisher. |
| `llm_d_epp_p2p_syncer_sequenced_max_generation_lag` | Gauge | `state_key` | Largest gap between the advertised tip and the applied cursor. |
| `llm_d_epp_p2p_syncer_sequenced_repair_duration_seconds` | Histogram | `state_key` | Time from the first request until the cursor catches up. Expired or rejected windows contribute no sample. |
| `llm_d_epp_p2p_syncer_sequenced_repairs_requested_total` | Counter | `state_key`, `kind` | Requested ranges by `initial` or `retry`. |
| `llm_d_epp_p2p_syncer_sequenced_repair_requests_handled_total` | Counter | `outcome` | Incoming ranges by outcome (`accepted`, `suppressed`, `ignored`, `capped`). The repair queue holds up to 256 ranges per link, including the active window. |
| `llm_d_epp_p2p_syncer_sequenced_repair_pages_sent_total` | Counter | none | Repair frames sent successfully. |
| `llm_d_epp_p2p_syncer_sequenced_active_repairs` | Gauge | `state_key` | Pending repair ranges across outbound streams. |
| `llm_d_epp_p2p_syncer_sequenced_max_peer_active_repairs` | Gauge | none | Most pending ranges on one outbound stream. |

Compare the largest generation gap per key with the 99th percentile of completed repair times.

```promql
max by (state_key) (llm_d_epp_p2p_syncer_sequenced_max_generation_lag)
```

```promql
histogram_quantile(0.99, sum by (state_key, le) (rate(llm_d_epp_p2p_syncer_sequenced_repair_duration_seconds_bucket[5m])))
```

### Endpoint health

These metrics belong to `endpoint-health-filter`. They are registered when the filter is configured
and updated when the filter observes a change in an endpoint's health. The `reason` label is
`poll` for failing metric polls, `response` for consecutive failed responses, and `stall` for an
endpoint that returned no response body bytes while requests waited on it.

| Full metric name | Type | Labels | Notes |
|---|---|---|---|
| `llm_d_epp_endpoint_health_excluded_endpoints` | Gauge | `plugin_name` | Endpoints currently excluded from scheduling. |
| `llm_d_epp_endpoint_health_ejections_total` | Counter | `plugin_name`, `reason` | Endpoints marked unhealthy. |
| `llm_d_epp_endpoint_health_readmissions_total` | Counter | `plugin_name`, `reason` | Unhealthy marks cleared. An endpoint is readmitted once no reason marks it. |
| `llm_d_epp_endpoint_health_fail_open_total` | Counter | `plugin_name` | Scheduling cycles in which every candidate was unhealthy and all were kept. Alert on a non-zero rate. |

### Retry avoidance

These metrics belong to `retry-avoidance-filter`. They are registered when the filter is configured.
The `reason` label is `status` for a response status in `failureCodes`, and `disconnect` for a
client disconnect before any response body arrived.

| Full metric name | Type | Labels | Notes |
|---|---|---|---|
| `llm_d_epp_retry_avoidance_failures_total` | Counter | `plugin_name`, `reason` | Failed attempts recorded against the endpoint that served them. |
| `llm_d_epp_retry_avoidance_exclusions_total` | Counter | `plugin_name` | Candidates removed because an earlier attempt of the request failed on them. |
| `llm_d_epp_retry_avoidance_keys_exhausted_total` | Counter | `plugin_name` | Retry keys whose attempts failed on more than `maxExcludedEndpoints` endpoints, after which the filter stopped excluding for them. |
| `llm_d_epp_retry_avoidance_fail_open_total` | Counter | `plugin_name` | Scheduling cycles in which every candidate had failed an earlier attempt of the request and all were kept. |

### Models responder

These metrics belong to `models-responder`. They are registered when the plugin is configured and
updated once per inference request it screens.

| Full metric name | Type | Labels | Notes |
|---|---|---|---|
| `llm_d_epp_models_responder_screen_decisions_total` | Counter | `plugin_name`, `model_name`, `outcome` | Requests screened, by target model and by which endpoints were kept. The outcomes are described in the [plugin README](../pkg/epp/framework/plugins/requesthandling/responder/models/README.md#metrics). |

### Multi-cluster rendezvous

These metrics belong to `multicluster-rendezvous-filter`. They are registered when the plugin is configured on a
multi-cluster hub and updated once per request it routes; `cluster` is the cluster endpoint's name.

| Full metric name | Type | Labels | Notes |
|---|---|---|---|
| `llm_d_epp_multicluster_rendezvous_decisions_total` | Counter | `plugin_name`, `cluster`, `decision` | Requests routed, by decision: `home` (hashed cluster), `pin` (tenant's pinned cluster), `kept` (stays on its spill cluster), `spill` (home full or down, the scorers picked this cluster), `failover` (home down or without ready pods, and no cluster had room). |
| `llm_d_epp_multicluster_rendezvous_moved_entries` | Gauge | `plugin_name` | Entries in the moved table: conversations kept on a cluster other than their home, and moved conversations that went back home. |

### Prefix cache indexer (approximate)

These metrics belong to the `approx-prefix-cache-producer`. They describe its approximate prefix
index and are separate from the precise KV-cache index metrics. The metric families are registered
when the producer is created; observations require prefix lookups.

| Full metric name | Type | Labels | Notes |
|---|---|---|---|
| `llm_d_epp_prefix_indexer_size` | Gauge | `plugin_name`, `plugin_type` | Entries in the approximate prefix index. |
| `llm_d_epp_prefix_indexer_hit_ratio` | Histogram | `plugin_name`, `plugin_type` | Prefix-match hit ratio. |
| `llm_d_epp_prefix_indexer_hit_bytes` | Histogram | `plugin_name`, `plugin_type` | Bytes matched per lookup. |

The hit metrics are recorded for the same endpoint as the [prefix cache prediction](#prefix-cache-prediction).

### Prefix cache prediction

The `approx-prefix-cache-producer` and the `precise-prefix-cache-producer` emit these metrics,
labelled by the producer that observed them. `burst-prefix-cache-producer` also publishes prefix
match data but is not instrumented here. Requests that reach no endpoint are not observed.

| Full metric name | Type | Labels | Notes |
|---|---|---|---|
| `llm_d_epp_prefix_predicted_cached_tokens` | Histogram | `plugin_name`, `plugin_type`, `endpoint_role`, `modality` | Prompt tokens predicted to hit the chosen endpoint's prefix cache. |
| `llm_d_epp_prefix_best_predicted_cached_tokens` | Histogram | `plugin_name`, `plugin_type`, `endpoint_role`, `modality` | Highest such prediction among the endpoints the scheduler selected from. |
| `llm_d_epp_prefix_best_available_cached_tokens` | Histogram | `plugin_name`, `plugin_type`, `endpoint_role`, `modality` | Highest such prediction among the request's candidate endpoints before filtering. |
| `llm_d_epp_prefix_prompt_tokens` | Histogram | `plugin_name`, `plugin_type`, `endpoint_role`, `modality` | Prompt tokens the predictions were measured against. |
| `llm_d_epp_prefix_cache_outcome_requests_total` | Counter | `plugin_name`, `endpoint_role`, `outcome`, `reason`, `recovery` | Requests by prefix placement and P2P recovery. |
| `llm_d_epp_prefix_cache_outcome_tokens_total` | Counter | `plugin_name`, `endpoint_role`, `outcome`, `reason`, `recovery`, `part` | Prompt tokens for the same requests, split by predicted reuse. |
| `llm_d_epp_prefix_gpu_miss_tokens_total` | Counter | `plugin_name`, `plugin_type`, `endpoint_role`, `reason` | Prompt tokens the chosen endpoint does not hold in GPU memory, by where the index holds them. Precise prefix-cache producer only. |
| `llm_d_epp_prefix_mm_predicted_cached_tokens` | Histogram | `plugin_name`, `plugin_type`, `endpoint_role` | Multimodal prompt tokens predicted to hit the chosen endpoint's prefix cache. |
| `llm_d_epp_prefix_mm_prompt_tokens` | Histogram | `plugin_name`, `plugin_type`, `endpoint_role` | Multimodal prompt tokens the multimodal prediction was measured against. |

For a request disaggregated into prefill and decode stages, the prediction is recorded for the
endpoint of the prefill profile the scheduling result names, and `endpoint_role` is `prefill`,
since the sidecar's default `nixlv2` KV connector returns the prefiller's cached-token count. For every other request it is recorded for
the primary profile's endpoint, and `endpoint_role` is `decode`.

The `modality` label holds the modalities the request carries as a comma-joined sorted list (`none`
for text-only), the same value as the `mm.modality` span attribute except that any modality other
than `image`, `audio` or `video` reports as `other`. A token-in request names its own modality keys,
so the label would otherwise add series per key; folded, it takes at most 16 values. Each request is
observed once, so summing over `modality` keeps the all-requests ratio exact. Per-modality breakdowns
filter the label, e.g. `modality=~".*image.*"` covers requests carrying an image.

The modality split applies to the predicted rate only. The delivered pair, `llm_d_epp_request_cached_tokens`
divided by `llm_d_epp_request_input_tokens`, carries no modality label, so a per-modality predicted
rate has no delivered counterpart to compare against.

For the `approx-prefix-cache-producer`, the modality series describes the request mix, not
multimodal hash correlation: that producer hashes token IDs, so on the vLLM render backend two
requests with different images but the same placeholder tokens still match fully and its image
series reads high for that reason. The `estimate` backend hashes the asset content into its
multimodal placeholder tokens, so different images produce different tokens and do not match.

The mm pair covers only requests whose match info carries multimodal attribution, so text-only
requests never enter it and a zero observation means a multimodal request matched no blocks. Only
the `precise-prefix-cache-producer` records it: the approximate producer's match is not
multimodal-tainted. The predicted count sums each feature's tokens inside the matched prefix, so a
feature that starts or ends mid-block contributes only the tokens it holds. Dividing
`llm_d_epp_prefix_mm_predicted_cached_tokens_sum` by `llm_d_epp_prefix_mm_prompt_tokens_sum` gives
the share of the request's multimodal tokens the routing decision served from cache; the
prompt-level pair mixes text and multimodal tokens, so it cannot report that share. The pair
carries no modality label: its predicted count aggregates every modality the request carries.

The prefix hit rate the router predicted is `llm_d_epp_prefix_predicted_cached_tokens_sum` divided
by `llm_d_epp_prefix_prompt_tokens_sum`. All four metrics are observed in one call, so any ratio
among them divides counts taken over the same requests. The rate the model server delivered is a
separate ratio, `llm_d_epp_request_cached_tokens_sum` divided by
`llm_d_epp_request_input_tokens_sum`.

The two maxima locate a shortfall in the prediction. Their endpoint sets narrow into each other:
every candidate the request could have reached, those that survived the scheduler's filters and
reached the picker, and the one the picker chose. Dividing
`llm_d_epp_prefix_predicted_cached_tokens_sum` by `llm_d_epp_prefix_best_predicted_cached_tokens_sum`
gives the share of the reachable reuse the routing decision captured, which is a scoring and picking
question. Dividing `llm_d_epp_prefix_best_predicted_cached_tokens_sum` by
`llm_d_epp_prefix_best_available_cached_tokens_sum` gives the share that survived filtering, which a
filter may be right to reduce when it is shedding load away from a saturated endpoint holding the
prefix. A profile that reports no scored candidates leaves only the chosen endpoint to go on, so both
maxima fall back to the prediction for it and the ratios read as 1.

Each prefix producer counts one outcome per prediction across all cache tiers. A request is
`cold` when the best available prediction is zero. Otherwise it is `best` when the chosen
endpoint is within one block of that prediction, including an exact one-block gap. Both use
`none` for `reason` and `recovery`. A zero block size requires an exact match.

For a larger gap, `outcome="missed_best"` carries the reason the profile missed the best prefix.
A filter that removes the last best holder takes precedence. Otherwise the last affinity gate
in the selected profile supplies the decision. A shared instance reporting `multiple` counts
as `not_picked:other`.

| Reason | Meaning |
|---|---|
| `filtered:<name>` | The named filter removed the last endpoint tied for the best prefix. |
| `not_picked:sticky` | The picker chose a less cached endpoint in the warm set. |
| `not_picked:no_match` | No endpoint met the affinity threshold. |
| `not_picked:load_override` | The TTFT gate reopened the candidate set. |
| `not_picked:other` | All other decisions, including exploration, missing signals and profiles without affinity. |

For a miss, `recovery` reports the matching P2P producer's decision. A requested pull is
`pulled`, a positive lead below the minimum is `below_floor`, and a cost-model rejection is
`declined`. Other decisions with no usable pull count as `no_pullable_lead`. A producer without
a matching P2P decision reports `none`.

The token counter assigns each prompt token to one `part`. The chosen prefix counts as `hit`.
Of the gap to the best available prefix, `pulled` counts the predicted peer lead up to the gap
and `lost` counts the remainder. Tokens beyond the best prefix count as `uncached`. This split
includes gaps within the one-block tolerance. Pulls measure routing intent, so a failed transfer
still counts as a pull.

`llm_d_epp_prefix_gpu_miss_tokens_total` splits the prompt tokens the chosen endpoint lacks in GPU
memory by where the index holds them, so the reasons of a request sum to its prompt minus its GPU
hit. `filtered` tokens were in the GPU memory of an endpoint a filter removed, and `not_picked` tokens
were in the GPU memory of an endpoint that reached the picker and was not chosen. These two are
placement. `lower_tier` tokens were in no endpoint's GPU memory and in a lower tier of the chosen
endpoint, which is eviction the engine restores from. `peer_lower_tier` tokens were only in a lower
tier of another endpoint, and `uncached` tokens were confirmed nowhere, which covers the new part of
a prompt and prefixes every tier has evicted. Read `filtered` only for a producer whose index covers
one role, because a decode pod holding the prefix in a shared index counts as removed by the role
filter.

Comparing these ratios is what the prediction metrics are for, subject to the limits below.

The request cohorts differ. A prediction is recorded before the request is forwarded, while the
request token metrics come from the model server's response, so a request that fails or returns no
usage is counted in the predicted rate and absent from the delivered rate. Do not divide across the
two pairs.

The `prefill` attribution matches the `nixlv2`, `offloading`, and `shared-storage` KV connectors
when the prefill response carries a usage block; without one, the decode pod's count is returned.
Under `offloading` and `shared-storage`, a decode pod that fails to load the prefill blocks and
recomputes the prompt still reports the prefill pod's count. The `sglang` and `mooncake` connectors
return the decoder's usage unchanged, so for a disaggregated request
`llm_d_epp_request_cached_tokens` carries the decode pod's count while the prediction describes the
prefill pod. Under those connectors the gap between the ratios is not index accuracy.

The two maxima are scoped differently from each other for a disaggregated request.
`llm_d_epp_prefix_best_predicted_cached_tokens` covers the prefill profile's scored candidates,
while `llm_d_epp_prefix_best_available_cached_tokens` is taken before the role filters run and so
spans prefill and decode pods together. A decode pod holding the prefix raises the available maximum
while being unreachable by the prefill decision. Read the ratio between the two maxima as a filtering
signal only where prefill and decode are served by the same pods. The decode profile's routing
decision is not measured for a disaggregated request.

Token units follow the tokenizer backend. The vLLM render backend counts the same tokens the model
server reports, and the two ratios are directly comparable. The `estimate` backend, which is the
zero-config default, packs bytes into four-byte pseudo-tokens: the predicted rate stays
self-consistent, but CJK, code, and chat-template-heavy inputs shift it against the server's figure.

`llm_d_epp_kv_cache_index_lookup_hits_total` also reports a best candidate, but not on terms that
compare with these metrics: it counts blocks rather than tokens, only the precise producer feeds it,
and it accumulates once per prompt rather than once per request.

### P2P KV-cache source

The `p2p-source-producer` emits these metrics, labelled by the producer instance. Each request that
reaches its `PreRequest` records one decision.

| Full metric name | Type | Labels | Notes |
|---|---|---|---|
| `llm_d_epp_p2p_source_decisions_total` | Counter | `plugin_name`, `endpoint_role`, `outcome` | One per request, with the outcome the producer's `p2p decision` log line names. |
| `llm_d_epp_p2p_source_predicted_pulled_tokens` | Histogram | `plugin_name`, `endpoint_role` | Prompt tokens the selected source holds beyond the endpoint computing the prefix, per request sent to pull. |
| `llm_d_epp_p2p_source_unpulled_tokens` | Histogram | `plugin_name`, `endpoint_role`, `outcome` | The same gap, per `declined` or `below-floor` request whose source holds more than the computing endpoint. |
| `llm_d_epp_p2p_source_request_ttft_seconds` | Histogram | `plugin_name`, `endpoint_role`, `outcome`, `cost_margin` | Time from request receipt to the first response byte, per streaming request whose stream ends naturally (an HTTP error status delivered in full included), with `ttftByDecision`. |

A request records the first outcome in this table that applies to it.

| `outcome` | Meaning |
|---|---|
| `prefill-port-invalid` | The prefill endpoint's P2P port is outside 1-65535, and the request fails. |
| `no-best-match` | No candidate held a cached prefix to pull. |
| `no-endpoint` | No computing endpoint is available, or the selected endpoint has no metadata. |
| `self` | The best-cached endpoint is one of the endpoints selected to compute the prefix. |
| `no-lead` | The selected peer holds at most as many pullable tokens as the computing endpoint already holds. |
| `below-floor` | The peer leads by at least one token and fewer than `minCachedTokenDelta` tokens. |
| `decode-request` | The body already pulls from a prefill pod (`kv_transfer_params.remote_prefiller`). |
| `declined` | The cost model priced the pull at or above the prefill time it saves. |
| `unparsed-body` | The body was kept as raw bytes and cannot carry the source. |
| `pulled` | The request carries `kv_transfer_params.remote_kv_source` and the source header. |

`endpoint_role` follows the prefix cache prediction metrics: `prefill` for a request whose
scheduling result names a prefill profile with a target, `decode` otherwise when the primary profile
has a target, and empty when neither has one. The name comes from the profile handler that ran the
prefill profile, so a renamed prefill profile is still labelled `prefill`.

The share of prompt tokens the router sent to pull is `llm_d_epp_p2p_source_predicted_pulled_tokens_sum`
divided by `llm_d_epp_prefix_prompt_tokens_sum` of the prefix producer named in
`prefixMatchInfoProducerName`, matched on `endpoint_role`. The share vLLM served from a peer is
`vllm:prompt_tokens_cached_by_source_total{source="p2p"}` divided by `vllm:prompt_tokens_total` on the
endpoints that compute the prefix, the prefill pods under P/D disaggregation. vLLM observes each
promotion job from its P2P tier (`tier=~".*:p2p"`) in `vllm:kv_offload_tiering_promotion_latency_seconds`,
labelled `result="success"` or `result="failure"`. As with the prefix prediction, the cohorts differ:
a pull that fails or falls back to local prefill is counted on the router side only.

`cost_margin` buckets the cost model's gain minus cost: `-inf..-1s`, `-1s..-250ms`, `-250ms..0`,
`0..250ms`, `250ms..1s`, `1s..+inf`, and `none` for a decision the cost model did not price. A
positive margin is the cost model approving a pull; `outcome` records whether the pull was requested,
and an `unparsed-body` decision keeps its margin. The margin also depends on the load of the source
and computing endpoints, so requests in one bucket can differ in cached-token gap, load and prompt
length. TTFT by margin is diagnostic and does not measure the benefit of a pull.
`outcome="pulled"` is the router's request, which the engine may still compute locally.

### Prefix-cache affinity filter and P2P

A `prefix-cache-affinity-filter` with `p2pSourceProducerName` set emits this counter, labelled by the
filter instance. Each request the instance filtered that reaches `PreRequest` records one count.

| Full metric name | Type | Labels | Notes |
|---|---|---|---|
| `llm_d_epp_prefix_cache_affinity_filter_p2p_decisions_total` | Counter | `plugin_name`, `endpoint_role`, `affinity_outcome`, `p2p_outcome` | The filter's outcome for the request, with the decision of the `p2p-source-producer` that `p2pSourceProducerName` names. |

`affinity_outcome` is the filter's outcome, or `multiple` for a request the instance decided more
than once because it runs in more than one scheduling profile. `p2p_outcome` and `endpoint_role` are
the producer's `outcome` and `endpoint_role` (see [P2P KV-cache source](#p2p-kv-cache-source)).
`p2p_outcome="unreported"` marks a request with no published P2P decision, and its `endpoint_role`
is empty. A likely cause is a `p2pSourceProducerName` that names no configured `p2p-source-producer`,
which startup accepts because the dependency is optional.

`self`, `no-lead` and `below-floor` occur whether or not the selected endpoint is in the filter's sticky set,
so `p2p_outcome` does not show whether a `load_override` moved the request off it.

### Token producer render

These metrics belong to the `token-producer` when it uses the vLLM render backend. The metric
families are registered when the plugin is created; observations require render calls made for
requests. The startup warmup probe is not observed.

| Full metric name | Type | Labels | Notes |
|---|---|---|---|
| `llm_d_epp_token_producer_render_duration_seconds` | Histogram | `plugin_type`, `plugin_name`, `backend`, `result` | Duration of one render call, including a retry on an alternate endpoint. Carries a trace exemplar; see [Exemplars](#exemplars). |
| `llm_d_epp_token_producer_render_failures_total` | Counter | `plugin_type`, `plugin_name`, `backend`, `reason` | Failed render calls. |
| `llm_d_epp_token_producer_render_circuit_open` | Gauge | `plugin_type`, `plugin_name`, `path` | 1 while the render circuit breaker of a render path is open or half-open, 0 while it is closed. |
| `llm_d_epp_token_producer_render_circuit_opens_total` | Counter | `plugin_type`, `plugin_name`, `path` | Times the render circuit breaker of a render path opened, including after a failed probe. |
| `llm_d_epp_token_producer_render_skipped_total` | Counter | `plugin_type`, `plugin_name`, `path` | Render calls skipped while the circuit breaker of their render path was open. |

`backend` is `vllm`. `result` is `success`, `timeout`, `canceled` or `error`. A `canceled` call is
one whose caller went away before the render returned, and it is not counted as a failure. `reason`
is one of:

| Reason | Meaning |
|---|---|
| `timeout` | The render budget (`vllm.timeout` for completions, the larger of `vllm.timeout` and `vllm.mmTimeout` otherwise), an `endpointDiscovery.attemptTimeout`, or the caller's deadline expired. |
| `status` | The render endpoint returned a non-2xx status. |
| `connection` | The request could not be sent or the connection failed before a response arrived. |
| `decode` | The response body could not be decoded. |
| `no_endpoints` | Endpoint discovery has no render endpoint to select. |
| `other` | Any other failure. |

For requests with captured tool-field attributes, the `tokenize` span records the render
result in `llm_d.epp.token_producer.result`. A decoded conversation response with no tokens
sets the producer result to `skipped_no_tokens`. The HTTP client span records `http.response.status_code`;
HTTP 4xx rejection is a render error with reason `status`, without inferring which tool
field caused it. Render metrics aggregate tool and non-tool requests. Field preservation
checks and a successful render do not establish template-intent preservation.

A request whose render call fails is routed without a tokenized prompt, so prefix-cache scoring is
skipped for it. A saturated render endpoint shows as a rising `timeout` rate with durations at the
render budget, while a render endpoint that is down shows `connection` failures with short
durations. The plugin also logs render failures at error level with the elapsed time and the
configured timeout, at most once every 10 seconds per plugin instance. Each line carries
`suppressed`, the number of failures since the previous line that were not logged.

The circuit breaker metrics exist only when `vllm.circuitBreaker` is configured, with one series
per render path such as `/v1/chat/completions/render`. A skipped
render call is not observed in `llm_d_epp_token_producer_render_duration_seconds`. A rate of
`llm_d_epp_token_producer_render_circuit_opens_total` that stays above zero while traffic is
steady means the render endpoint recovers while the circuit is open and is overloaded again
when it closes, so it needs more capacity.

### Multimodal encoder cache

These metrics belong to the `mm-embeddings-cache-producer`, not Flow Control. The producer keeps an
EPP-side, reference-aware cache model of multimodal item hashes per endpoint to estimate
model-server encoder-cache locality. It does not report raw encoder metrics from the model server.
The metric families are registered when the producer is created; observations require multimodal
cache lookups.

| Full metric name | Type | Labels | Notes |
|---|---|---|---|
| `llm_d_epp_encoder_cache_queries_total` | Counter | `plugin_type`, `plugin_name`, `modality` | Encoder-cache lookups. |
| `llm_d_epp_encoder_cache_hits_total` | Counter | `plugin_type`, `plugin_name`, `pod`, `modality` | Encoder-cache hits. |
| `llm_d_epp_encoder_cache_hit_ratio` | Histogram | `plugin_type`, `plugin_name` | Hit ratio. |

The `modality` label is `image`, `audio` or `video`, and `other` for any other modality a token-in
request names in its `mm_hashes`.

### Fairness ID resolution

These counters record the fairness ID the EPP resolved for each request and where it came from.
They count when the ID is resolved, before admission, so requests that admission rejects are
included. Requests that fail earlier, such as a body that cannot be parsed, are not.

| Full metric name | Type | Labels | Notes |
|---|---|---|---|
| `llm_d_epp_fairness_id_resolved_total` | Counter | `fairness_id`, `source`, `inference_pool` | Requests by resolved fairness ID and its source. |
| `llm_d_epp_fairness_id_overflow_total` | Counter | `source`, `inference_pool` | Requests whose `fairness_id` label was folded to `other` by the cap. Created at 0 for every source on startup. |

`source` is one of:

- `header`: the `x-llm-d-inference-fairness-id` header, its deprecated name
  `x-gateway-inference-fairness-id`, or the ID derived from it (percent-encoded, and
  composed with the derived program root or the agent identity when present) when
  `requestHandler.composeFairnessIDs` is enabled.
- `derived_root`: no header, and the agent-lineage plugin derived a program root.
- `agent_identity`: no header, and the agent identity plugin supplied an ID.
- `tenant_key`: no header, and a RequestHeaderProcessor produced a tenant through `TenantKey`.
- `default`: none of the above, so the request uses `default-flow`.

`inference_pool` is the pool the EPP serves, the same value as the `name` label on the inference
pool metrics. Flow Control metrics leave `inference_pool` empty when the EPP runs without
`--pool-name`, so the two do not join in that case.

The current header name is read first. An empty value is skipped, so an empty current name falls back
to the deprecated name, and a request with no non-empty value under either name falls back to agent
identity or `default-flow`. A gateway in front of the EPP should set the fairness ID itself and
overwrite any client-supplied value under both header names.

When `requestHandler.composeFairnessIDs` is enabled, a request carrying both the header and an
agent identity is recorded under the composed `<tenant>/<session>` ID with `source="header"`. A
tenant produced through `TenantKey` composes the same way and is recorded with
`source="tenant_key"`. The tenant part is percent-encoded (`%` to `%25`, `/` to `%2F`), so the
first segment is always the whole tenant. On such a pool, `llm_d:epp_named_fairness_ids:count5m`
counts distinct composed IDs, which are sessions rather than tenants,
`llm_d:epp_request_running:ratio` splits a tenant's share across its sessions, and
`llm_d:epp_agent_sessions:count5m` does not count tenant-stamped sessions
because those requests resolve with `source="header"` or `source="tenant_key"`.

The `fairness_id` label uses the shared cap described in [Metrics catalog](#metrics-catalog).
Scheduling and Flow Control always use the original ID; only the label is folded. Per replica:

- `fairness_id` takes at most cap + 2 values (`default-flow` and `other` on top of the cap), plus
  at most one for each distinct fairness ID named in a `flowWeights` table.
  `llm_d_epp_fairness_id_resolved_total` has about cap + 3 series, at most 2 × cap + 5 when the
  same IDs arrive from both the header and agent identity, and one more cap for each further
  source the same IDs arrive from, plus one for each `flowWeights` ID and source it arrives from.
- Cap slots are not freed until the EPP restarts. Short-lived agent session IDs can fill the cap,
  after which new header IDs are folded too.
- A client that sends `default-flow` or `other` as its ID is counted with `source="header"`. A
  literal `other` takes a cap slot like any new ID, and counts as overflow once the cap is full.

```promql
# Share of requests per source. A high default share means callers are not sending an ID.
sum by (inference_pool, source) (rate(llm_d_epp_fairness_id_resolved_total[5m]))
  / ignoring(source) group_left sum by (inference_pool) (rate(llm_d_epp_fairness_id_resolved_total[5m]))

# Requests whose ID was folded by the cap.
sum by (inference_pool, source) (rate(llm_d_epp_fairness_id_overflow_total[5m]))
```

[`rules/fairness-id-rules.yaml`](rules/fairness-id-rules.yaml) has recording rules that count
distinct fairness IDs per pool, deduplicated across EPP replicas, and record each ID's share of
in-flight requests:

| Rule | Value |
|---|---|
| `llm_d:epp_named_fairness_ids:count5m` | Header and `TenantKey` IDs, including composed `<tenant>/<session>` IDs, that sent at least one request in the last 5 minutes. An ID that arrives from both sources counts once. `default-flow` and `other` are excluded. |
| `llm_d:epp_named_fairness_ids:incomplete5m` | 1 when header or `TenantKey` IDs were folded in the same window, so the count is a lower bound; otherwise 0. |
| `llm_d:epp_agent_sessions:count5m` | Agent identity or derived-root IDs that sent at least one request in the last 5 minutes. A lower bound once `llm_d_epp_fairness_id_overflow_total{source=~"agent_identity\|derived_root"}` increases. With `requestHandler.composeFairnessIDs` enabled, tenant-stamped sessions resolve with `source="header"` or `source="tenant_key"` and are not counted here. |
| `llm_d:epp_request_running:ratio` | Each fairness ID's share of `llm_d_epp_request_running` (dispatched, unfinished requests) per pool, summed across EPP replicas before dividing. `other` and `default-flow` count in the total, so the values in a pool sum to 1, and an ID's share is a lower bound while `other` is above 0. Queued requests are not included. While the pool is busy, an ID a replica has served reports 0 when nothing is in flight; an idle pool has no sample. |

The rules group by `namespace` and `inference_pool`, so the scrape must attach a `namespace`
label. Request metrics carry no pool label, so the ratio rule takes `inference_pool` from
`llm_d_epp_fairness_id_overflow_total` on the same `namespace`, `job`, `pod`, and `instance`, using
the newest pool when one target reports two within the lookback window. The ratio rule omits any
replica that does not export that counter. Duplicate scrapes of one EPP pod count its running
requests twice in the pool sum. All four rules aggregate by `namespace` and
`inference_pool` without a cluster label, so each Prometheus must evaluate one cluster. Change `5m`
for a different window. An ID is missed when all of its requests went to a replica that was removed
before Prometheus scraped it. To check the rules after editing them, run
`promtool test rules hack/testdata/fairness-id-rules-test.yaml`.

#### Checking a gateway

To check that a gateway sets the fairness ID and overwrites client values, send three requests
through it and read `llm_d_epp_fairness_id_resolved_total` across the EPP replicas:

1. A request from a known tenant, whose client sends neither header name. The series with that
   tenant's ID and `source="header"` increases.
2. A request from the same tenant, whose client sets both header names to a value no tenant uses.
   The same series increases, and no series with the client's value as `fairness_id` appears.
3. If the gateway admits callers it has no ID for, a request from such a caller with the same
   client value. The request is counted under `default-flow` or under the ID the gateway assigns to
   such callers, and no series with the client's value appears.

Use one client value on every run, because a value that gets through takes a slot under the label
cap.

The steps describe a pool that does not derive agent identities and leaves
`requestHandler.composeFairnessIDs` disabled. They need room under the label cap: if
`llm_d_epp_fairness_id_overflow_total` increases during a step, the ID may have been counted as
`other`, and the step is inconclusive.

### Program-aware fairness

These metrics are owned by the `program-aware-fairness` Flow Control policy. They require the
`flowControl` feature gate and a Flow Control configuration that selects this policy. Enabling Flow
Control alone does not emit them. `program_id` is the request's fairness ID and shares the
`fairness_id` label cap. Programs past the cap are not reported on these gauges.

The `policy` label is the configured plugin instance name.

| Full metric name | Type | Labels | Notes |
|---|---|---|---|
| `llm_d_epp_program_aware_jains_fairness_index` | Gauge | `policy` | Jain's fairness index across programs. |
| `llm_d_epp_program_aware_avg_wait_time_milliseconds` | Gauge | `policy`, `program_id` | Mean wait time. |
| `llm_d_epp_program_aware_attained_service_tokens` | Gauge | `policy`, `program_id` | Attained service. |

### QoS contract

These metrics are owned by the `qos-contract` RequestHeader plugin and are registered only when
it is configured. The `team` label takes only the team IDs in the configuration and the `defaultTeam` ID, so the configuration bounds its cardinality. The plugin defaults to
`mode="report-only"`, where downgrades and rejections are recorded but not applied and each request
keeps its InferenceObjective priority.

| Full metric name | Type | Labels | Notes |
|---|---|---|---|
| `llm_d_epp_qos_contract_decisions_total` | Counter | `team`, `class`, `served_class`, `decision`, `reason`, `mode` | `decision` is `within_contract`, `downgraded`, `rejected_concurrency`, `rejected_size`, `rejected_daily`, `rejected_rate`, `rejected_input_rate` or `rejected_uncached_rate`. `reason` is the limit a downgraded or rejected request exceeded (`size`, `daily`, `concurrency`, `rate`, `input_rate` or `uncached_rate`) and is empty within the contract. `served_class` is empty for rejections. |
| `llm_d_epp_qos_contract_charged_tokens_total` | Counter | `team`, `served_class` | Weighted tokens charged after refunds. |
| `llm_d_epp_qos_contract_inflight_requests` | Gauge | `team` | Requests counted against the concurrency commit. |

### Latency by prompt bucket and path

These metrics are owned by the `latency-reporter` response plugin and are registered only when it
is configured. They add the `prompt_bucket` and prefill/decode `path` dimensions to request latency.
The plugin holds no targets; thresholds are applied in PromQL.

| Full metric name | Type | Labels | Notes |
|---|---|---|---|
| `llm_d_epp_latency_requests_total` | Counter | `priority`, `prompt_bucket`, `path`, `streaming`, `outcome` | `outcome` is `completed`, `evicted`, `cancelled` or `failed`, mirroring [Request outcomes](#request-outcomes) for dispatched requests. `path` is `remote` (prefill on a separate prefill pod) or `local` (prefill on the serving pod, including a declined remote prefill and deployments without P/D). |
| `llm_d_epp_latency_ttft_seconds` | Histogram | `priority`, `prompt_bucket`, `path`, `streaming` | TTFT of completed requests. For `streaming="false"`, it equals end-to-end latency. |
| `llm_d_epp_latency_tpot_seconds` | Histogram | `priority`, `path` | Mean TPOT of completed streaming requests. |

The request counter carries the same labels as the TTFT histogram, because it is the denominator
of attainment ratios over that histogram. `streaming` has the same meaning as on
`llm_d_epp_request_ttft_seconds`. For outcomes by tenant or model, use
`llm_d_epp_request_outcome_total`; the plugin counts only dispatched requests, so its totals are not
expected to match that counter's. The plugin README carries PromQL for percentiles, threshold
fractions and failure ratios.

### Heavy hitters

These metrics are owned by the `heavy-hitter-tracker` response plugin and are registered only when
it is configured. They report the fairness IDs carrying the highest token-weighted load over a
sliding window, per EPP replica.

| Full metric name | Type | Labels | Notes |
|---|---|---|---|
| `llm_d_epp_heavy_hitter_weight` | Gauge | `plugin_name`, `fairness_id` | Estimated windowed load of each reported tracking key: every heavy key when `heavyThreshold` is set, otherwise the heaviest `metricTopK`. |
| `llm_d_epp_heavy_hitter_weight_error` | Gauge | `plugin_name`, `fairness_id` | Lower-bound correction of that load: the true load is at least `weight - error`. And `weight` is within `window total / slots per slice` of the true load. |
| `llm_d_epp_heavy_hitter_window_weight` | Gauge | `plugin_name` | Exact windowed load of all fairness IDs. |
| `llm_d_epp_heavy_hitter_evictions_total` | Counter | `plugin_name` | Cumulative slot takeovers; a nonzero rate means the reported loads are approximate. |

The `fairness_id` label carries the plugin's tracking key, built from the raw identity headers. It
can differ from the `fairness_id` on request and flow-control series, so do not join those series
with these on that label. These series are outside the shared `fairness_id` cap the request and
flow-control families use: their count is bounded by the plugin's own sizing instead, every heavy
key when `heavyThreshold` is set and `metricTopK` otherwise. The plugin README carries the cost
function, accuracy bounds, sizing
guidance, and the PromQL for a key's share of window load.

### Predicted latency and SLO

These metrics are registered and recorded by the `predicted-latency-producer`. They are present
only when that plugin is configured and records the related prediction, observation, or SLO event.

| Full metric name | Type | Labels | Notes |
|---|---|---|---|
| `llm_d_epp_inference_request_metric` | Gauge | `plugin_name`, `plugin_type`, `model_name`, `target_model_name`, `type` | Observed request metric. |
| `llm_d_epp_request_predicted_ttft_seconds` | Histogram | `plugin_name`, `plugin_type`, `model_name`, `target_model_name` | Predicted time to first token. Carries a trace exemplar; see [Exemplars](#exemplars). |
| `llm_d_epp_request_ttft_prediction_duration_seconds` | Histogram | `plugin_name`, `plugin_type`, `model_name`, `target_model_name` | Time spent computing the TTFT prediction. Carries a trace exemplar; see [Exemplars](#exemplars). |
| `llm_d_epp_request_predicted_tpot_seconds` | Histogram | `plugin_name`, `plugin_type`, `model_name`, `target_model_name` | Predicted time per output token. Carries a trace exemplar; see [Exemplars](#exemplars). |
| `llm_d_epp_request_tpot_prediction_duration_seconds` | Histogram | `plugin_name`, `plugin_type`, `model_name`, `target_model_name` | Time spent computing the TPOT prediction. Carries a trace exemplar; see [Exemplars](#exemplars). |
| `llm_d_epp_request_slo_violation_total` | Counter | `plugin_name`, `plugin_type`, `model_name`, `target_model_name`, `type` | SLO violations. |
| `llm_d_epp_request_prediction_failures_total` | Counter | `plugin_name`, `plugin_type`, `reason` | Failed latency prediction attempts (`request_error`, `nil_response`, `length_mismatch`, `predictor_unavailable`). |

`model_name` is the model in the request body and `target_model_name` is the model after any
InferenceModelRewrite. Both share the model label cap described in [Metrics catalog](#metrics-catalog):
the histograms and the violation counter fold names past the cap into `other`, and the
`inference_request_metric` gauges skip them.

### Disaggregation

The EPP disaggregation metrics come from two different plugins.

#### `disagg-profile-handler`

This plugin records the routing decision for each request.

#### `llm_d_epp_disagg_decision_total`

*   **Type:** Counter
*   **Labels:**
    *   `plugin_name`, `plugin_type`: the `disagg-profile-handler` plugin instance recording the
        decision
    *   `model_name`: the target model name, or "unknown" if empty
    *   `decision_type`: one of
        *   `decode-only` - decode-only path (no disaggregation)
        *   `prefill-decode` - split into prefill and decode stages (P/D or EP/D)
        *   `encode-decode` - encode disaggregation with local prefill+decode (E/PD)
        *   `encode-prefill-decode` - full three-stage pipeline (E/P/D)
*   **Description:** Counts requests processed, broken down by the disaggregation routing decision.
    Requests rejected because a required prefill stage found no endpoint are not counted.
*   **Actionability:** Monitor the distribution across decision types to understand engagement per
    disaggregation mode. Sudden ratio changes may indicate configuration issues, workload shifts, or
    problems in the decision logic.

#### `kv-compat-pd-decider`

This Alpha plugin records requests it serves decode-only for KV compatibility.

#### `llm_d_epp_kv_compat_prefill_declined_total`

*   **Type:** Counter
*   **Labels:**
    *   `plugin_name`: the `kv-compat-pd-decider` plugin instance
*   **Description:** Counts requests for which no prefill endpoint could exchange KV with the
    selected decode endpoint, so remote prefill was declined.
*   **Actionability:** A sustained rate means the prefill pool has no endpoint whose
    compatibility key the decode endpoints accept. Check the keys on both pools.

#### `nixl-health-pd-decider`

This Alpha plugin records requests it serves decode-only because NIXL transfers to the decode
endpoint are failing.

#### `llm_d_epp_nixl_health_prefill_declined_total`

*   **Type:** Counter
*   **Labels:**
    *   `plugin_name`: the `nixl-health-pd-decider` plugin instance
*   **Description:** Counts requests for which remote prefill was declined because the selected
    decode endpoint was in a decline period after its engine reported failed NIXL transfers at or
    above the configured threshold.
*   **Actionability:** A sustained rate means KV transfers to one or more decode endpoints keep
    failing. Compare `llm_d_epp_per_endpoint_nixl_failed_transfers_total` across decode endpoints
    and check the NIXL path between the prefill and decode pools.

#### `disaggregatedset-rollout-screener`

This Alpha plugin records revision-match failures and revision-gating state.

#### `llm_d_epp_disaggregatedset_strict_revision_no_match_total`

*   **Type:** Counter
*   **Labels:**
    *   `plugin_type`, `plugin_name`: the `disaggregatedset-rollout-screener` plugin instance
        recording the failure
*   **Description:** Strict revision selections that matched no endpoint and failed closed. A
    request carrying the revision header (`x-llm-d-disagg-revision` by default) filters candidates
    to that revision; when none match, the request has no eligible endpoint, which surfaces as
    HTTP 503 rather than falling back to another endpoint.
*   **Actionability:** A nonzero rate means requests are arriving with a revision header value that
    has no Ready endpoint. Check rollout progress and Pod readiness for the revision the header
    identifies.

#### `llm_d_epp_disaggregatedset_revision_gating_share`

*   **Type:** Gauge
*   **Labels:**
    *   `plugin_type`, `plugin_name`: the `disaggregatedset-rollout-screener` plugin instance
    *   `mode`: `sum` or `max-role` when revision gating is active; empty when
        `revisionGating.mode` is `disabled` (gating is inactive, so the configured mode is not
        recorded)
    *   `revision`: the observed `DisaggregatedSet` revision label
*   **Description:** Current weighted share, from `0` to `1`, of traffic the revision-gating
    algorithm assigns to this revision. A revision missing a required role reports `0`. A
    revision's series is removed once it disappears from the observed Pod set.
*   **Actionability:** Track this alongside rollout progress to confirm traffic shifts toward the
    new revision at the rate expected for the configured gating mode.

### Prefix-cache-aware admitter

The `prefix-cache-aware-admitter` plugin registers these metrics when it is configured. They are Alpha.

| Full metric name | Type | Labels | Notes |
|---|---|---|---|
| `llm_d_epp_prefix_cache_aware_admitter_decisions_total` | Counter | `plugin_name`, `outcome` | One per sheddable `Admit` call. `outcome` is `admitted_below_threshold`, `admitted_hot`, `admitted_sub_block`, `admitted_small_request`, `shed_cold`, or `not_applicable`. A request that is not sheddable and a nil request are not counted. `not_applicable` is an empty candidate list. |
| `llm_d_epp_prefix_cache_aware_admitter_saturation` | Gauge | `plugin_name` | Pool saturation read on the last `Admit` call that had at least one endpoint, including requests that are not sheddable. A nil request and an empty candidate list leave it unchanged. |

### Flow control

Flow Control is disabled by default. These metrics are exposed only when the `flowControl` feature
gate is enabled with `featureGates: ["flowControl"]`.

These metrics are owned by the EPP Flow Control layer.

| Full metric name | Type | Labels | Notes |
|---|---|---|---|
| `llm_d_epp_flow_control_request_queue_duration_seconds` | Histogram | `fairness_id`, `priority`, `outcome`, `inference_pool`, `model_name`, `target_model_name` | Time from queue entry to terminal outcome. Carries a trace exemplar; see [Exemplars](#exemplars). |
| `llm_d_epp_flow_control_dispatch_cycle_duration_seconds` | Histogram | - | Cost of one dispatch cycle. |
| `llm_d_epp_flow_control_request_enqueue_duration_seconds` | Histogram | `fairness_id`, `priority`, `outcome` | Time spent admitting a request to the queue. |
| `llm_d_epp_flow_control_queue_size` | Gauge | `fairness_id`, `priority`, `inference_pool`, `model_name`, `target_model_name` | Requests currently held in the queue. |
| `llm_d_epp_flow_control_queue_bytes` | Gauge | `fairness_id`, `priority`, `inference_pool`, `model_name`, `target_model_name` | Bytes currently held in the queue. |
| `llm_d_epp_flow_control_oldest_queued_request_age_seconds` | Gauge | `priority`, `inference_pool` | Time since the oldest request still queued in the priority band was enqueued, over every flow in the band; 0 when the band holds none. Refreshed once per second. A value that rises while the band keeps dispatching marks a request its fairness or ordering policy keeps passing over. |
| `llm_d_epp_flow_control_peer_queued_requests` | Gauge | `priority`, `inference_pool` | Requests queued per priority band on peer EPP replicas, including dispatched ones not yet on an endpoint, as last read. |
| `llm_d_epp_flow_control_pool_saturation` | Gauge | `inference_pool`, `stage` | Saturation signal used to gate dispatch. |
| `llm_d_epp_flow_control_stale_endpoints` | Gauge | `detector`, `stage` | Candidate endpoints with missing or stale metrics. |
| `llm_d_epp_utilization_detector_filter_fail_open_total` | Counter | `detector` | Utilization detector `Filter` calls that returned their input unchanged because no endpoint passed. |
| `llm_d_epp_concurrency_detector_filter_fail_open_total` | Counter | `detector` | Concurrency detector `Filter` calls that returned all candidates because no endpoint passed. |
| `llm_d_epp_flow_control_detector_saturation` | Gauge | `detector`, `stage` | Saturation reported by each child of a `max-saturation-detector`, from its most recent evaluation. `stage` is `prefill`, `decode`, or empty when the pool has no endpoints. |
| `llm_d_epp_flow_control_detector_capacity` | Gauge | `detector`, `stage`, `unit` | Aggregate capacity of the endpoints a `concurrency-detector` evaluated, from its most recent evaluation: the sum of per-endpoint `maxConcurrency` (`unit="requests"`) or `maxTokenConcurrency` (`unit="tokens"`), with `endpointOverrides` applied. Only the unit(s) the detector's `concurrencyMode` evaluates are exported. `stage` as for `llm_d_epp_flow_control_detector_saturation`. Interleaved (`prefill-decode`) endpoints are in both stage partitions, so their capacity is reported under both `stage="prefill"` and `stage="decode"` and summing across stages double counts them. Defined only when flow control is enabled. With `dynamicBudget`, the `requests` unit sums each endpoint's per-replica share. |
| `llm_d_epp_flow_control_pool_capacity_requests` | Gauge | `inference_pool`, `capacity_source` | Live intake request capacity of the pool, summed across endpoints and grouped by the source of each limit. See `llm_d_epp_flow_control_pool_capacity_tokens` for the bucket semantics. Defined only when flow control is enabled and the active saturation detector reports endpoint capacity. |
| `llm_d_epp_flow_control_pool_capacity_tokens` | Gauge | `inference_pool`, `capacity_source` | Live intake token capacity of the pool, summed across endpoints and grouped by `capacity_source`. `override` is a matched `endpointOverrides` entry, `engine` is the serving engine's own limit (`--max-num-seqs`, request unit only, so always zero here), `config` is the detector's explicitly configured pool-level value, and `default` is the detector's built-in default. A nonzero `config` or `default` series means some endpoints resolved without engine data. Defined only when flow control is enabled and the active saturation detector reports endpoint capacity. |
| `llm_d_epp_flow_control_effective_request_budget` | Gauge | `detector` | Per-endpoint request capacity a `concurrency-detector` with `dynamicBudget` enforces on this replica: `ceil(maxConcurrency / budget_replicas * budgetOversubscription)` for the pool-level `maxConcurrency`. Reported only with `dynamicBudget`. |
| `llm_d_epp_flow_control_budget_replicas` | Gauge | `detector` | EPP replica count, this replica included, a `concurrency-detector` with `dynamicBudget` divides request capacity by when a count or `expectedReplicas` is known. `1` when neither is known (full limit, aggregate load). Reported only with `dynamicBudget`. |
| `llm_d_epp_flow_control_local_inflight_requests` | Gauge | `detector`, `stage` | Requests this replica has in flight on the endpoints a `concurrency-detector` with `dynamicBudget` evaluated, from its most recent evaluation, excluding peer replicas. `stage` as for `llm_d_epp_flow_control_detector_saturation`. Reported only with `dynamicBudget`. |
| `llm_d_epp_flow_control_capacity_utilization_requests` | Gauge | `priority`, `inference_pool` | Per-priority-band request capacity use. |
| `llm_d_epp_flow_control_capacity_utilization_bytes` | Gauge | `priority`, `inference_pool` | Per-priority-band byte capacity use. |
| `llm_d_epp_flow_control_global_capacity_utilization_requests` | Gauge | `inference_pool` | Global request capacity use. |
| `llm_d_epp_flow_control_global_capacity_utilization_bytes` | Gauge | `inference_pool` | Global byte capacity use. |
| `llm_d_epp_flow_control_requests_total` | Counter | `outcome`, `priority`, `inference_pool` | Requests by terminal outcome. |
| `llm_d_epp_flow_control_resumed_queue_size` | Gauge | `priority`, `inference_pool` | Resumed requests currently held in the queue. |
| `llm_d_epp_flow_control_resumed_requests_total` | Counter | `outcome`, `priority`, `inference_pool` | Resumed requests by terminal outcome. |
| `llm_d_epp_flow_control_resumed_request_queue_duration_seconds` | Histogram | `priority`, `outcome`, `inference_pool` | Time resumed requests spend from queue entry to terminal outcome. Carries a trace exemplar; see [Exemplars](#exemplars). |
| `llm_d_epp_flow_control_revocations_issued_total` | Counter | `priority`, `inference_pool` | In-flight revocations issued. |
| `llm_d_epp_flow_control_revocations_total` | Counter | `outcome`, `inference_pool` | In-flight revocations by terminal outcome. |
| `llm_d_epp_flow_control_reclaim_target` | Gauge | `inference_pool` | Last computed reclamation deficit. |
| `llm_d_epp_flow_control_pending_reclaim` | Gauge | `inference_pool` | Outstanding and cooling reclamation debit. |
| `llm_d_epp_flow_control_revocation_confirmation_seconds` | Histogram | `inference_pool` | Time from revocation to confirmed stream termination. |
| `llm_d_epp_flow_control_replicas_queue_size` | Gauge | `priority`, `inference_pool` | Requests held across all EPP replicas of the pool. Exported only when `flowControl.crossReplica` is set; every replica reports the same pool-wide value. |
| `llm_d_epp_flow_control_replicas_recent_wait_seconds` | Gauge | `priority`, `inference_pool` | Mean queue wait of requests that left the queue in the last 30 s, dispatched, expired (`EvictedTTL`) or cancelled while queued (`EvictedContextCancelled`), across all EPP replicas. A band where most requests expire or are cancelled shows a long wait even when a few dispatch fast. Exported only when `flowControl.crossReplica` is set. |
| `llm_d_epp_flow_control_replicas_last_dispatch_timestamp_seconds` | Gauge | `priority`, `inference_pool` | Latest time any EPP replica saw a dispatch from the band, Unix seconds. Exported only when `flowControl.crossReplica` is set. |

#### `llm_d_epp_flow_control_request_queue_duration_seconds`

*   **Type:** Histogram
*   **Labels:** `fairness_id`, `priority`, `outcome` (`Dispatched`, `RejectedCapacity`,
    `RejectedOther`, `EvictedTTL`, `EvictedNoEndpoints`, `EvictedContextCancelled`, `EvictedOther`),
    `inference_pool`, `model_name`, `target_model_name`
*   **Description:** Total time a request spends in the Flow Control layer, from enqueue to final
    outcome.
*   **Usage:** Primary latency signal for flow control. Rising p99 indicates backends are saturated
    or capacity limits are too tight.

#### `llm_d_epp_flow_control_dispatch_cycle_duration_seconds`

*   **Type:** Histogram
*   **Description:** Time taken for each internal dispatch cycle.
*   **Usage:** Measures the overhead of the dispatch loop itself. Rising values indicate increasing
    cost per cycle from saturation detection, priority band iteration, or fairness evaluation.

#### `llm_d_epp_flow_control_request_enqueue_duration_seconds`

*   **Type:** Histogram
*   **Labels:** `fairness_id`, `priority`, `outcome`
*   **Description:** Time taken to enqueue a request into the Flow Control layer.
*   **Usage:** Measures the time spent in capacity checks and queue insertion within the processor.

#### `llm_d_epp_flow_control_queue_size`

*   **Type:** Gauge
*   **Labels:** `fairness_id`, `priority`, `inference_pool`, `model_name`, `target_model_name`
*   **Description:** Current number of requests actively held in the Flow Control queue.
*   **Usage:** Tracks queue depth per priority band and tenant. A steadily growing value indicates
    the dispatch rate is lower than the arrival rate.

#### `llm_d_epp_flow_control_queue_bytes`

*   **Type:** Gauge
*   **Labels:** `fairness_id`, `priority`, `inference_pool`, `model_name`, `target_model_name`
*   **Description:** Current total size in bytes of requests actively held in the Flow Control queue.
*   **Usage:** Tracks memory pressure from queued requests. Compare against the configured `maxBytes`
    capacity to gauge how close a band is to rejecting new requests.

#### `llm_d_epp_flow_control_peer_queued_requests`

*   **Type:** Gauge
*   **Labels:** `priority`, `inference_pool`
*   **Description:** Requests queued per priority band on the other EPP replicas of the pool,
    including requests dispatched and not yet on an endpoint, as last read from the cross-replica syncer. Reported only when `flowControl.crossReplica` is set.
*   **Usage:** Shows which peer bands hold this replica's lower bands. Compare against
    `llm_d_epp_flow_control_queue_size` on the peer.

#### `llm_d_epp_flow_control_pool_saturation`

*   **Type:** Gauge
*   **Labels:** `inference_pool`, `stage`
*   **Description:** Pool saturation signal gating dispatch. The `stage` label partitions by
    pipeline role: `prefill` and `decode` are per-stage signals, `effective` is
    `max(prefill, decode)` and is the value used for gating. In monolithic deployments (no role
    labels) all endpoints land in the decode stage. 1.0 is the gating set point; values above 1.0
    indicate the magnitude of oversubscription past it (deliberately not clamped). An empty pool
    reads as 1.0, and with the default utilization detector, endpoints with missing or stale
    metrics score as fully saturated (fail-closed).
*   **Usage:** When the effective saturation reaches the usage limit threshold, the dispatch cycle
    skips dispatching and requests remain queued. A reading pinned at exactly 1.0 can be
    fail-closed stale-metrics or an empty pool rather than genuine overload (which typically reads
    above 1.0); check `llm_d_epp_flow_control_stale_endpoints` to disambiguate.

#### `llm_d_epp_utilization_detector_filter_fail_open_total`

*   **Type:** Counter
*   **Labels:** `detector`
*   **Description:** Number of `utilization-detector` `Filter` calls in which every candidate endpoint
    was over its limits or had missing or stale metrics, so the filter returned its input unchanged.
    It also counts calls from a `prefix-cache-aware` admitter that references the detector. Recorded
    with flow control on or off; emitted under the `llm_d_epp` prefix only.
*   **Usage:** A rising value means requests are being routed although no candidate had room.

#### `llm_d_epp_concurrency_detector_filter_fail_open_total`

*   **Type:** Counter
*   **Labels:** `detector`
*   **Description:** Number of `concurrency-detector` `Filter` calls in which no candidate endpoint
    passed the configured limits, so the filter returned all candidates. Calls with
    `failOpen: false` are not counted. Recorded with flow control on or off; emitted under the
    `llm_d_epp` prefix only.
*   **Usage:** A rising value means requests reach the filter while no candidate has room. The filter
    runs once per scheduling profile, and a `prefix-cache-aware` admitter that references the
    detector can also call it, so one request can be counted more than once.

#### `llm_d_epp_flow_control_stale_endpoints`

*   **Type:** Gauge
*   **Labels:** `detector`, `stage`
*   **Description:** Number of candidate endpoints whose metrics are missing or older than the
    staleness threshold, as of the most recent saturation evaluation. Recorded by the utilization
    saturation detector; emitted under the `llm_d_epp` prefix only (no deprecated
    `inference_extension_*` twin). `stage` is `prefill` or `decode` when a pipeline stage is
    evaluated separately, in the flow control dispatch cycle or on the default admission path, and
    empty when the detector is evaluated without stage partitioning.
*   **Usage:** A nonzero value during a dispatch stall indicates a model server metrics collection
    problem (endpoint path, port, TLS, or authentication) rather than genuine overload. Check the
    `stage` label to localize the collection problem to one pipeline stage.

#### `llm_d_epp_flow_control_pool_capacity_requests`

*   **Type:** Gauge
*   **Labels:** `inference_pool`, `capacity_source`
*   **Description:** Live intake request capacity of the pool, sampled at startup and on each dispatch
    tick. Each series sums endpoint request capacities by the
    `capacity_source` label. `override` is a matched `endpointOverrides` entry, `engine` is the
    serving engine's own limit (`--max-num-seqs`), `config` is the detector's explicitly
    configured pool-level value, and `default` is the detector's built-in default. An empty
    pool reports zero for every source. Emitted only when the active saturation detector
    reports endpoint capacity, which the concurrency detector does.
*   **Usage:** The denominator behind `llm_d_epp_flow_control_pool_saturation`, readable without
    mirroring the configuration. It tracks replica scaling: the series moves when endpoints are
    added or removed, with no EPP restart. A nonzero `config` or `default` series means some
    endpoints resolved without engine data; alert on it to catch engines whose limits the
    router cannot see.

#### `llm_d_epp_flow_control_pool_capacity_tokens`

*   **Type:** Gauge
*   **Labels:** `inference_pool`, `capacity_source`
*   **Description:** Live intake token capacity of the pool, sampled at startup and on each dispatch
    tick. Each series sums endpoint token capacities by the
    `capacity_source` label, with the same source values as
    `llm_d_epp_flow_control_pool_capacity_requests`. The token limit does not resolve from the
    engine, so the `engine` series is always zero. An empty pool reports zero for every source.
    Emitted only when the active saturation detector reports endpoint capacity, which the
    concurrency detector does.
*   **Usage:** As for the request-count gauge, for token-mode and hybrid-mode pools.

#### `llm_d_epp_flow_control_capacity_utilization_requests`

*   **Type:** Gauge
*   **Labels:** `priority`, `inference_pool`
*   **Description:** Fraction of a priority band's **effective** request-count capacity currently
    occupied (0.0-1.0), aggregated over every flow in the band. This is not a per-flow-queue metric:
    `priority` identifies the band. A band that does not configure `maxRequests` falls back to a
    default denominator, so every configured band reports a series. The all-bands rollup is a
    separate metric, `llm_d_epp_flow_control_global_capacity_utilization_requests`.
*   **Usage:** Lets operators alert on "the band is at N% of its request limit" without joining
    configured `maxRequests` values into the query. Sustained values near 1.0 precede
    `llm_d_epp_flow_control_requests_total{outcome="RejectedCapacity"}` rising. Note the denominator is always
    the band's own capacity: when a global cap sits below the sum of the band caps, admission is
    bounded by the global cap first, so the per-band ratio understates real pressure — read it
    alongside `llm_d_epp_flow_control_global_capacity_utilization_requests`. (Making a band's denominator
    `min(band, global)` would make one band's ratio depend on other bands' configuration, which is
    worse.)

#### `llm_d_epp_flow_control_capacity_utilization_bytes`

*   **Type:** Gauge
*   **Labels:** `priority`, `inference_pool`
*   **Description:** Byte-size counterpart of `llm_d_epp_flow_control_capacity_utilization_requests`: the
    fraction of a priority band's effective byte-size capacity currently occupied (0.0-1.0),
    aggregated over every flow in the band, with the same default-denominator fallback.
*   **Usage:** Memory-pressure equivalent of the request-count ratio; a band can hit its `maxBytes`
    ceiling long before its `maxRequests` one when payloads are large. The same global-cap caveat
    applies — compare against `llm_d_epp_flow_control_global_capacity_utilization_bytes`.

#### `llm_d_epp_flow_control_global_capacity_utilization_requests`

*   **Type:** Gauge
*   **Labels:** `inference_pool`
*   **Description:** Fraction of the global request-count capacity currently occupied across all
    priority bands (0.0-1.0). A global request capacity applies only when `flowControl.maxRequests`
    is configured; without it, the series is absent, not 0.
*   **Usage:** The rollup companion to the per-band ratio. It lives in its own metric family so that
    aggregations over the per-band family (`sum`, `max`, `topk`) do not double count or rank against
    the rollup.

#### `llm_d_epp_flow_control_global_capacity_utilization_bytes`

*   **Type:** Gauge
*   **Labels:** `inference_pool`
*   **Description:** Byte-size counterpart of `llm_d_epp_flow_control_global_capacity_utilization_requests`,
    emitted while a global byte capacity is configured and deleted when it goes away.
*   **Usage:** Shows whether the global byte ceiling, rather than any single band, is what is
    bounding admission.

#### `llm_d_epp_flow_control_requests_total`

*   **Type:** Counter
*   **Labels:**
    *   `outcome`: terminal outcome, one of `Dispatched`, `RejectedCapacity`, `RejectedNoEndpoints`
        (candidate pool had no endpoints at the capacity boundary; surfaces as HTTP 503 rather than
        429), `RejectedOther`, `EvictedTTL`, `EvictedNoEndpoints` (queue-wait budget expired while the
        candidate pool had no endpoints; surfaces as HTTP 503 rather than 429), `EvictedContextCancelled`,
        `EvictedOther`
    *   `priority`, `inference_pool`
*   **Description:** Total requests processed by the Flow Control layer, incremented once per request
    after its terminal outcome is determined.
*   **Usage:** Direct signal for rejection and eviction rates without log parsing. Unlike
    `llm_d_epp_flow_control_request_queue_duration_seconds_count`, this counter also captures controller-level
    early rejections where no queue item is created (e.g. rejection during controller shutdown).
*   **Actionability:**
    *   Rising `outcome="RejectedCapacity"`: queue limits too tight or backends persistently
        saturated - tune `maxBytes`/`maxRequests` or scale backends. Per-flow limit refusals are counted
        here too; split them out with `llm_d_epp_request_outcome_total{reason="rejected-flow-limit"}` and
        tune `maxRequestsPerFlow`/`maxBytesPerFlow`.
    *   Rising `outcome="RejectedNoEndpoints"`: the pool scaled to zero or all endpoints unregistered
        - investigate pool health and scaling.
    *   Rising `outcome="EvictedTTL"`: requests waiting longer than their TTL - investigate backend
        throughput or tighten admission.
    *   Rising `outcome="EvictedNoEndpoints"`: requests waited out `noEndpointRequestTTL` without an
        endpoint appearing - investigate scaling latency, or raise the budget above pod startup.
    *   `outcome="Dispatched"` is the healthy baseline; compare against total request rate for the
        acceptance ratio.

#### `llm_d_epp_flow_control_resumed_queue_size`

*   **Type:** Gauge
*   **Labels:** `priority`, `inference_pool`
*   **Description:** Current number of resumed requests actively held in the Flow Control queue.
*   **Usage:** Tracks backlog in the resumed tier per priority band. Compare against
    `llm_d_epp_flow_control_queue_size` to see how much queued work is waiting to resume.

#### `llm_d_epp_flow_control_resumed_requests_total`

*   **Type:** Counter
*   **Labels:** `outcome` (same values as `llm_d_epp_flow_control_requests_total`), `priority`,
    `inference_pool`
*   **Description:** Total resumed requests processed by the Flow Control layer, incremented once per
    resumed request after its terminal outcome is determined.
*   **Usage:** Measures resume dispatch rate vs. capacity rejections and TTL expiries. Rising
    `outcome="RejectedCapacity"` or `outcome="EvictedTTL"` indicates resumed traffic is saturating
    its band before capacity reopens.

#### `llm_d_epp_flow_control_resumed_request_queue_duration_seconds`

*   **Type:** Histogram
*   **Labels:** `priority`, `outcome`, `inference_pool`
*   **Description:** Total time a resumed request spends in the Flow Control layer, from enqueue to
    final outcome. Carries a trace exemplar when the request span is sampled.
*   **Usage:** Compare against `llm_d_epp_flow_control_request_queue_duration_seconds` to verify
    resumed requests drain faster than fresh arrivals and stay within KV prefix-cache residency
    windows.

### EPP ext_proc streams

Three metrics covering the ext_proc gRPC stream lifecycle. Disabled by default; enable with
`--enable-grpc-stream-metrics`.

These metrics are owned by the EPP ext_proc server.

#### `llm_d_epp_extproc_streams_inflight`

*   **Type:** Gauge
*   **Description:** Number of ext_proc gRPC streams currently open.
*   **Usage:** Sized at one stream per Envoy worker per EPP backend. A persistent increase under
    steady load indicates streams are being opened faster than they close.

#### `llm_d_epp_extproc_stream_duration_seconds`

*   **Type:** Histogram
*   **Description:** Duration an ext_proc gRPC stream stays open, in seconds.
*   **Usage:** Long-lived streams are normal; the histogram surfaces the distribution. A sudden shift
    toward short durations can indicate Envoy reconnecting due to handler errors.

#### `llm_d_epp_extproc_streams_total`

*   **Type:** Counter
*   **Labels:** `code` - the gRPC status code at stream close (`OK`, `Canceled`, `DeadlineExceeded`,
    `Internal`, ...). Bare `context.Canceled` and `context.DeadlineExceeded` are classified to their
    canonical codes rather than collapsing into `Unknown`.
*   **Description:** Total ext_proc gRPC streams completed, by gRPC status code.
*   **Usage:** Rate of `code="OK"` is the healthy completion rate. Rising `code="Internal"` or
    `code="Unknown"` indicates handler errors. `code="Canceled"` is expected on Envoy restarts and
    rolling EPP updates.

### In-flight load

These metrics belong to `inflight-load-producer`. They are registered only when the producer is
configured. The producer updates the per-endpoint gauges when requests are admitted and released.

Endpoint removal prunes its series. Late releases do not recreate deleted series or change the
load reported for a replacement endpoint with the same labels.

| Full metric name | Type | Labels | Notes |
|---|---|---|---|
| `llm_d_epp_inflight_requests` | Gauge | `endpoint_name`, `namespace`, `producer_name`, `fairness_id`, `priority` | Current requests in flight on each endpoint. |
| `llm_d_epp_inflight_tokens` | Gauge | `endpoint_name`, `namespace`, `producer_name`, `fairness_id`, `priority` | Current tokens in flight on each endpoint. |

#### `llm_d_epp_inflight_requests`

*   **Type:** Gauge
*   **Labels:**
    *   `endpoint_name`: string — the target endpoint (pod) name.
    *   `namespace`: string — the endpoint's namespace.
    *   `producer_name`: string — the configured `InFlightLoadProducer` instance name, so multiple producers emit distinct series.
    *   `fairness_id`: string — the flow-control fairness queue identity.
    *   `priority`: string — the request priority.
*   **Release Stage:** ALPHA
*   **Description:** Requests currently in flight on each endpoint (scheduled, not yet completed), as tracked by the in-flight load producer.
*   **Usage:** Per-replica queue depth for load-aware routing and capacity analysis.

#### `llm_d_epp_inflight_tokens`

*   **Type:** Gauge
*   **Labels:**
    *   `endpoint_name`: string — the target endpoint (pod) name.
    *   `namespace`: string — the endpoint's namespace.
    *   `producer_name`: string — the configured `InFlightLoadProducer` instance name.
    *   `fairness_id`: string — the flow-control fairness queue identity.
    *   `priority`: string — the request priority.
*   **Release Stage:** ALPHA
*   **Description:** Tokens currently in flight on each endpoint — uncached prompt tokens, optionally plus estimated output tokens when the producer's `addEstimatedOutputTokens` is set.
*   **Usage:** Per-replica token pressure, a finer load signal than request count when request sizes vary widely.

#### TTFT prediction

Recorded only when `inflight-load-producer` has `ttftPredictionMetrics` configured (see the
[producer README](../pkg/epp/framework/plugins/requesthandling/dataproducer/inflightload/README.md#ttft-prediction-metrics)).
For each streamed request, the producer compares the observed time to first token with the TTFT
predicted at dispatch from the primary target's in-flight tokens `T` and configured
`peakPrefillThroughput` `R`: `estimator="inflight"` is `T / R` and
`estimator="inflight_plus_request"` is `(T + u) / R`, where `u` is the request's uncached prompt
tokens. All labels are bounded: `prompt_bucket` is one of `lt512`, `512-2k`, `2k-8k`, `8k-32k`,
`ge32k`.

| Full metric name | Type | Labels | Notes |
|---|---|---|---|
| `llm_d_epp_ttft_prediction_observed_seconds` | Histogram | `producer_name` | Observed TTFT. |
| `llm_d_epp_ttft_prediction_predicted_seconds` | Histogram | `producer_name`, `estimator` | Predicted TTFT. |
| `llm_d_epp_ttft_prediction_ratio` | Histogram | `producer_name`, `estimator`, `prompt_bucket` | Observed / predicted; requests with a zero prediction are skipped. |
| `llm_d_epp_ttft_prediction_error_seconds` | Histogram | `producer_name`, `estimator`, `prompt_bucket` | Observed minus predicted; negative values indicate overprediction. |
| `llm_d_epp_ttft_prediction_cached_check_prompt_tokens_total` | Counter | `producer_name`, `prompt_bucket` | Prompt tokens reported by the model server for requests in the cached-token check. |
| `llm_d_epp_ttft_prediction_cached_check_predicted_tokens_total` | Counter | `producer_name`, `prompt_bucket` | Cached prefix tokens predicted by the prefix producer at dispatch. |
| `llm_d_epp_ttft_prediction_cached_check_actual_tokens_total` | Counter | `producer_name`, `prompt_bucket` | Cached prompt tokens reported by the model server (`usage.prompt_tokens_details.cached_tokens`). |
| `llm_d_epp_ttft_prediction_cached_check_requests_total` | Counter | `producer_name`, `prompt_bucket`, `outcome` | Requests by outcome: `match` (within 64 tokens), `over`, or `under`. |
| `llm_d_epp_ttft_prediction_cached_fraction_error` | Histogram | `producer_name`, `prompt_bucket` | `(predicted - actual) / prompt_tokens`. |

*   **Release Stage:** ALPHA
*   **Usage:** Prediction-error distribution of the in-flight-token TTFT model by prompt length and
    cache hit, e.g. `histogram_quantile(0.5, sum by (le, estimator, prompt_bucket)
    (rate(llm_d_epp_ttft_prediction_ratio_bucket[5m])))`.
*   **Cached-token check:** At the end of each response whose usage includes
    `prompt_tokens_details.cached_tokens` (vLLM `--enable-prompt-tokens-details`), the producer
    compares the cached prefix predicted at dispatch against the server's count.

### P2P KV cache pulls

These metrics belong to `p2p-source-producer`. They are registered only when the producer sets
`trackInFlightPulls: true`.

Source endpoint removal prunes its series. Late releases do not recreate deleted series or change
the count reported for a replacement endpoint with the same labels.

| Full metric name | Type | Labels | Notes |
|---|---|---|---|
| `llm_d_epp_p2p_inflight_pulls` | Gauge | `endpoint_name`, `namespace`, `producer_name` | Current pulls directed at each source endpoint. |
| `llm_d_epp_p2p_inflight_pull_tokens` | Gauge | `endpoint_name`, `namespace`, `producer_name` | Current prompt tokens in the pulls directed at each source endpoint. |

#### `llm_d_epp_p2p_inflight_pulls`

*   **Type:** Gauge
*   **Labels:**
    *   `endpoint_name`: the source endpoint (pod) name.
    *   `namespace`: the source endpoint's namespace.
    *   `producer_name`: the configured `p2p-source-producer` instance name.
*   **Release Stage:** ALPHA
*   **Description:** P2P KV cache pulls this EPP replica has directed at each source endpoint
    that are still in flight. A pull counts from the request's `PreRequest` until its first
    response chunk, or until its end of stream if the request ends without one. That window
    includes the computing endpoint's queue wait and the rest of prefill, so the gauge is an
    upper bound on the transfers in flight. A source's series stays at 0 when its count
    returns to zero, and is removed when the source endpoint leaves the pool or is replaced.
*   **Usage:** Pull load per source under a shared hot prefix. Sum across EPP replicas for the
    fleet-wide count.

#### `llm_d_epp_p2p_inflight_pull_tokens`

*   **Type:** Gauge
*   **Labels:**
    *   `endpoint_name`: the source endpoint (pod) name.
    *   `namespace`: the source endpoint's namespace.
    *   `producer_name`: the configured `p2p-source-producer` instance name.
*   **Release Stage:** ALPHA
*   **Description:** Sum of the sizes of the pulls counted by `llm_d_epp_p2p_inflight_pulls`. A
    pull's size is the prompt tokens its source holds beyond the computing endpoint, the value
    `llm_d_epp_p2p_source_predicted_pulled_tokens` records for the request. The series stays at 0
    when the source's pull count returns to zero, and is removed when the source endpoint leaves
    the pool or is replaced.
*   **Usage:** Transfer load per source. A source's send time grows with these tokens. Sum across
    EPP replicas for the fleet-wide total.

### KV-cache index

These metrics belong to the precise-prefix-cache pipeline. Set
`indexerConfig.kvBlockIndexConfig.enableMetrics` to `true` on the
`precise-prefix-cache-producer` parameters. The option defaults to `false`, and shipped sample
configs (e.g. [`test/e2e/artifacts/config/sim-epp-kvcache-config.yaml`](../test/e2e/artifacts/config/sim-epp-kvcache-config.yaml))
leave it off, so these series are absent until an operator opts in. The embedded llm-d-kv-cache
index and KV-event pool register these metrics in the router pod's EPP registry, so they are
available from the existing EPP `/metrics` endpoint. Index metrics are unlabeled. KV-event metrics
use the labels shown below.

The memory backend's own series (`llm_d_epp_kv_cache_index_evictions_by_cause_total`,
`llm_d_epp_kv_cache_index_truncated_entries_total`, `llm_d_epp_kv_cache_index_clear_duration_seconds`,
`llm_d_epp_kv_cache_index_resident_keys`, and `llm_d_epp_kv_cache_index_resident_bytes`) are emitted
by the backend directly and the KV-event pool registers their collectors unconditionally, so they
report whether or not `enableMetrics` is set; the other index series stay absent until an operator
opts in.

| Full metric name | Type | Labels | Notes |
|---|---|---|---|
| `llm_d_epp_kv_cache_index_admissions_total` | Counter | - | Blocks admitted to the index. |
| `llm_d_epp_kv_cache_index_evictions_total` | Counter | - | Blocks evicted from the index. |
| `llm_d_epp_kv_cache_index_lookup_requests_total` | Counter | - | Index lookups performed. |
| `llm_d_epp_kv_cache_index_lookup_hits_total` | Counter | - | Contiguous prefix blocks matched by the best pod per lookup. |
| `llm_d_epp_kv_cache_index_max_pod_hit_count_total` | Counter | - | Longest contiguous per-pod prefix chain observed per lookup. |
| `llm_d_epp_kv_cache_index_lookup_latency_seconds` | Histogram | - | Index lookup latency. Carries a trace exemplar; see [Exemplars](#exemplars). |
| `llm_d_epp_kv_cache_events_dedup_removed_hashes_suppressed_total` | Counter | - | Deduplicated removal hashes suppressed. |
| `llm_d_epp_kv_cache_events_dedup_removed_hashes_forwarded_total` | Counter | - | Deduplicated removal hashes forwarded. |
| `llm_d_epp_kv_cache_events_dedup_filter_entries` | Gauge | - | Block hash counts held by the KV-event dedup filters, one per hash and pod scope, summed across filters; updated when a filter changes. |
| `llm_d_epp_kv_cache_events_stores_skipped_total` | Counter | `cache_kind`, `reason` | KV store events skipped before prefix indexing. Shared CPU sources report `hash_only`, `partial_chunk`, `invalid_block_layout`, `lora`, `mm_mask` or `lookahead` for incompatible stores. `unresolved_parent` and `unresolved_blocks` count stores that name a block the index does not map, which happens when the EPP missed the store of that block, for example because the engine started first and serves no snapshot. `index_read_failed` counts stores whose parent or blocks could not be looked up, for example while the Redis server of the index is down. |
| `llm_d_epp_kv_cache_events_removals_skipped_total` | Counter | `cache_kind`, `reason` | KV removal events skipped before prefix indexing. |
| `llm_d_epp_kv_cache_events_unknown_tags_skipped_total` | Counter | `tag` | KV events skipped because the engine adapter does not know their tag. |
| `llm_d_epp_kv_cache_events_active_subscribers` | Gauge | - | ZMQ subscribers currently managed. |
| `llm_d_epp_kv_cache_events_subscriber_reconnections_total` | Counter | `pod_identifier` | ZMQ subscriber reconnection attempts. |
| `llm_d_epp_kv_cache_events_messages_received_total` | Counter | `pod_identifier` | Messages received from ZMQ subscribers. |
| `llm_d_epp_kv_cache_events_zmq_errors_total` | Counter | `pod_identifier`, `operation` | ZMQ subscriber errors. Failed cursor polls, and polls that find the publisher's topic outside the topic filter, are counted with `operation="cursor"`. |
| `llm_d_epp_kv_cache_events_live_only_subscribers` | Gauge | - | ZMQ subscribers indexing from live events only, after a failed snapshot load or while one has to wait, until they follow a complete event sequence again or are removed. The failed load is logged with the pod identifier. |
| `llm_d_epp_kv_cache_events_snapshot_load_duration_seconds` | Histogram | - | Successful snapshot loads, from the request until the batches are queued for indexing. Failed and unavailable snapshots are counted in `llm_d_epp_kv_cache_events_zmq_errors_total` with `operation="snapshot"`. |
| `llm_d_epp_kv_cache_events_pool_queue_depth` | Gauge | - | Messages queued across event-pool workers. |
| `llm_d_epp_kv_cache_events_pool_capacity` | Gauge | - | Event-pool worker capacity. |
| `llm_d_epp_kv_cache_events_sequence_gaps_total` | Counter | `pod_identifier` | Sequence gaps detected on the ZMQ event stream or by a cursor poll that finds the publisher ahead of the stream. Each gap counts once, also when later frames are dropped until a snapshot can load. |
| `llm_d_epp_kv_cache_events_sequence_repeats_total` | Counter | `pod_identifier` | Batches with the same sequence number as the preceding batch on a live stream with reset on loss. Each repeat clears the pool before indexing the batch. |
| `llm_d_epp_kv_cache_events_missed_total` | Counter | `pod_identifier` | Missed KV-event sequence numbers inferred from detected gaps. |
| `llm_d_epp_kv_cache_events_dropped_total` | Counter | `pod_identifier`, `reason` | KV-event messages dropped before indexing (`malformed_frame`, `replay_cooldown`, `decode_error`, `topic_pod_mismatch`: a per-pod subscription received a topic that names an address other than the dialed host, `queue_full`: the worker's queue was at `maxQueueDepth`, or the pod had a sequence gap while the queue was too long to load a snapshot). Batches without events are not counted as `queue_full` or `replay_cooldown`. Decode failures and topic mismatches without a subscriber-bound `PodIdentifier` report `pod_identifier="unknown"`. Shared CPU sources use the pool location (`shared-cpu/<source name>/<node IP>`) for `pod_identifier`. `pool_model_mismatch` counts batches for another model. `pool_store_medium_mismatch`, `pool_removal_medium_mismatch` and `pool_clear_medium_mismatch` count individual events for other media. Stores and removals with no medium also count. A clear without a medium applies to the whole pool. `unsupported_pool_layout` counts once when a subscription is disabled. |
| `llm_d_epp_kv_cache_events_processing_lag_seconds` | Histogram | `engine_type`, `pod_identifier` | Elapsed time from the engine batch timestamp (`EventBatch.Timestamp > 0`) to the indexer applying the batch, which is how far behind the index is for that pod. Observed once per applied batch. A batch whose apply failed, a replayed or snapshot rebuild batch, a batch without a timestamp, and a timestamp from a clock ahead of the router are all left unobserved rather than recorded as zero, so a gap in the series means one of those rather than a fresh index. `engine_type` is bounded by the registered adapters (`vllm`, `sglang`); `pod_identifier` is the subscriber key, the identity whose series are removed with the subscriber, and a batch that arrived without one reports `pod_identifier="unknown"`. This is the router's only per-pod histogram: one pod and engine is 17 series, so the count follows the fleet size. |
| `llm_d_epp_kv_cache_index_evictions_by_cause_total` | Counter | `reason` | Request keys removed by the memory backend's own eviction paths: `capacity` (main-store LRU bound), `clear` (a cleared pod's emptied keys), `empty` (delete-on-empty after an eviction). The series counts request keys; engine mappings are not counted. |
| `llm_d_epp_kv_cache_index_truncated_entries_total` | Counter | - | Pods dropped by the index's per-key pod cap. |
| `llm_d_epp_kv_cache_index_clear_duration_seconds` | Histogram | - | Index Clear call duration. |
| `llm_d_epp_kv_cache_index_resident_keys` | Gauge | - | Request keys resident in the index; refreshed at the end of each mutating call. |
| `llm_d_epp_kv_cache_index_resident_bytes` | Gauge | - | Estimated bytes resident in the index's structures; refreshed at the end of each mutating call. |

A vLLM release can publish an event type that the router's vLLM adapter does not know. The adapter
skips such an event and applies the other events in the same message to the index.
`llm_d_epp_kv_cache_events_unknown_tags_skipped_total` counts each skipped event, whether or not
`enableMetrics` is set. The `tag` label is the event tag as the engine sent it. The label takes at
most 32 distinct tags plus `other`, and the cap rules in [Metrics catalog](#metrics-catalog) apply.
An empty tag is reported as `empty` and does not count toward the 32. A series appears when the
first event with that tag is skipped. The EPP also logs
`Skipping KV events with an unknown tag` at INFO level the first time it skips each `tag` value,
with the pod and model of that event. A rising count for a tag means the engine sends an event type
that this router version ignores.

An engine whose clock runs ahead of the router stamps every batch in the future, which leaves the
lag series empty and the freshness attributes below absent for that pod. The EPP logs
`KV event batch is stamped ahead of this host's clock` at INFO level the first time it sees such a
batch from a pod, with how far ahead the stamp is, so an empty series can be told apart from a pod
that has published nothing.

#### Explaining a routing decision from a trace

`llm_d_epp_kv_cache_events_processing_lag_seconds` reports how far behind the index runs across all
pods. To see what the index looked like for one request, the `match_block_keys` span carries
`llm_d.kv_cache.index.freshness.max_age_seconds`, the age of the newest applied event for the
stalest pod it was asked to match. Every caller reaches the index through that span, including the
EPP request path, which matches block keys without scoring tokens. A `score_tokens` call adds
`llm_d.kv_cache.index.freshness.top_pod_age_seconds` for the pod that scored highest, which is
known only once the scores are in. Either is absent when the pods it covers have applied no event,
which is the state of a router whose engines have not published yet; an age of zero would instead
read as a current index. A batch stamped ahead of the router's clock does not count as applied for
either attribute, on the same terms as for the lag histogram above. These need neither event
tracing nor `enableMetrics`.

With event tracing on (`kvEventsConfig.tracing`), `match_block_keys` also links to the
`events_process` spans that last updated the pods it matched against, and those spans carry
`llm_d.kv_cache.events.apply_lag_seconds`. KV events are not owned by one request, so the relation
is a span link rather than a parent: following it from a request trace in Jaeger or Tempo reaches
the batch that filled the index for that decision. Links are capped per span, and a pod's entry is
dropped when its blocks leave the index.

Engine KV events carry no request ID or `traceparent` today, so an `events_process` span cannot be
linked back to the request that produced the blocks. That direction needs an engine-side change.

### P/D sidecar request and stage metrics

Emitted by the sidecar proxy on its `/metrics` endpoint; see [P/D sidecar](#pd-sidecar) for
enablement and TLS.

| Full metric name | Type | Labels | Notes |
|---|---|---|---|
| `llm_d_disagg_sidecar_info` | Gauge | `commit`, `build_ref` | Build info. Always `1`. |
| `llm_d_disagg_sidecar_requests_total` | Counter | `api_type` | Requests on the intercepted inference API paths. `api_type` is `chat_completions`, `completions`, `messages`, `responses`, `vllm_generate`, or `sglang_generate`. |
| `llm_d_disagg_sidecar_disagg_requests_total` | Counter | `disagg_type` | Requests routed through disaggregation. `disagg_type` is `prefill-decode`, `encode-decode`, or `encode-prefill-decode`. |
| `llm_d_disagg_sidecar_encode_duration_seconds` | Histogram | - | Encode stage latency. Carries a trace exemplar; see [Exemplars](#exemplars). |
| `llm_d_disagg_sidecar_prefill_duration_seconds` | Histogram | - | Prefill stage latency. Carries a trace exemplar; see [Exemplars](#exemplars). |
| `llm_d_disagg_sidecar_decode_duration_seconds` | Histogram | - | Decode stage latency. Not sampled when prefill returns an error status, since decode is then not run or its output is discarded. Carries a trace exemplar; see [Exemplars](#exemplars). |
| `llm_d_disagg_sidecar_request_errors_total` | Counter | `stage` | Stage errors. `stage` is `encode`, `prefill`, or `decode`. |
| `llm_d_disagg_sidecar_tool_calling_field_status_total` | Counter | `component`, `direction`, `field`, `status` | Observed request-field outcomes, once per field and client request. |

#### Sidecar tool-calling request fields

Checks cover Chat Completions (`tools`, `tool_choice`, `parallel_tool_calls`, `response_format`)
and Messages (`tools`, `tool_choice`). Responses, Completions, and native Generate APIs are excluded.
Supported paths include direct/data-parallel forwarding, sequential and parallel NIXL, P2P
prefill/decode and peer/self-source forwarding, Mooncake, SGLang, shared-storage, encoder-to-inference
handoffs, and chunked decode. Per-image encoder priming is outside the full inference-field checks.

| Label | Values |
|---|---|
| `component` | `routing_sidecar` |
| `direction` | `request` |
| `field` | `tools`, `tool_choice`, `parallel_tool_calls`, `response_format`, subject to API support |
| `status` | `preserved`, `changed`, `dropped`; `rejected` is reserved for explicit field-specific rejection |

Comparisons use the client snapshot and the serialized body at each actual inference dispatch.
JSON object key order and equivalent numeric representations do not count as changes; array order
and absent versus null values do. Each observed field contributes one worst outcome across dispatched
stages, retries, and decode chunks: `preserved` < `changed` < `dropped` < `rejected`.
Prepared but unsent requests produce no field outcomes. Generic HTTP errors, network failures, and
cancellation do not establish field rejection; the sidecar has no field-specific rejection signal.
Failed captures produce no guessed outcomes. Direct passthrough checks require complete, valid body
consumption and preserve the forwarded bytes.

Existing `forward_request` spans carry the combined request outcomes. Existing `prefill`, `decode`,
and `chunked_decode` spans carry their own dispatch outcomes. Asynchronous prefill does not delay
request reporting. Tool-field attributes use the shared `llm_d.tool_calling.*` convention:
`api_surface`, `present`, `tool_choice`, `tool_count`, and `field.<field>.status`.
Choice values are `auto`, `none`, `required`, `named`, or `unknown`; nonempty tool arrays use count
buckets `1`, `2-5`, `6-10`, or `11+`. Named choices omit the tool name.

Requests without supported tool fields or observed field outcomes receive no tool attributes or
counters. A Chat Completions request containing only `response_format` retains its field outcome
with `present=false` and no choice/count attributes. Valid client summaries can remain on a trace
when a failure prevents dispatch. Tool-field telemetry omits tool names, schemas, arguments, prompt
content, and content-derived hashes. Response-field integrity is outside these checks.

To compare request-field outcome rates across EPP and sidecar metrics scraped by the same
Prometheus instance:

```promql
sum by (component, field, status) (
  rate({__name__=~"llm_d_(epp|disagg_sidecar)_tool_calling_field_status_total", direction="request"}[5m])
)
```

### MoRI-IO DNS re-resolution

Emitted by the sidecar proxy when MoRI-IO peer host specs are DNS names that are re-resolved on the
request path (see the
[MoRI-IO feature guide](../pkg/sidecar/proxy/MORIIO_README.md)). These metrics are unlabeled and are
served on the sidecar `/metrics` endpoint; see [P/D sidecar](#pd-sidecar) for enablement and TLS.

| Full metric name | Type | Labels | Notes |
|---|---|---|---|
| `moriio_dns_reresolve_total` | Counter | - | Successful request-path re-resolutions of a peer DNS name (counted per actual lookup; concurrent lookups coalesced by singleflight count once). |
| `moriio_dns_ip_changed_total` | Counter | - | Re-resolutions where the peer resolved to a different IP than the cached value (peer pod likely restarted at a new IP). |
| `moriio_dns_lookup_failures_total` | Counter | - | Failed peer DNS lookups on the request path; the resolver then serves the last-known-good IP (or, on cold start, the raw spec). |

## OpenTelemetry GenAI metrics

[`genai-metrics.yaml`](../config/observability/otel-collector/genai-metrics.yaml) is an
OpenTelemetry Collector configuration that scrapes EPP `/metrics` and exports the request metrics a
second time under the
[GenAI client inference metric names](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/client-inference.md#metrics).
The `llm_d_epp_*` metrics pass through unchanged, and the EPP emits no GenAI metric names itself.
The GenAI conventions have Development stability, so names and attributes can change in a later
convention release.

The EPP is reported as a client of the model server it routes to. Each value is what a caller of
the router observes, flow-control queueing and scheduling included. A model server that follows the
conventions reports `gen_ai.server.*` metrics, which keeps the two layers under different names. The
`service.name` resource attribute is `llm-d-router`, the scrape job name.

With the [disaggregation coordinator](coordinator_architecture.md), a client request reaches the EPP
once per phase, so a phase's duration and token values cover one stage and do not add up to a client
request.

| GenAI metric | Type | Source | Measurement |
|---|---|---|---|
| `gen_ai.client.inference.duration` | Histogram, `s` | `llm_d_epp_request_duration_seconds` | Request received by the EPP until the last response body chunk. |
| `gen_ai.client.inference.time_to_first_chunk` | Histogram, `s` | `llm_d_epp_request_ttft_seconds{streaming="true"}` | Request received until the first non-empty response body chunk. Streaming responses only. |
| `gen_ai.client.inference.time_per_output_chunk` | Histogram, `s` | `llm_d_epp_request_streaming_itl_seconds` | Time between consecutive response body chunks of a stream. One chunk can carry several SSE events, and one event several tokens. |
| `gen_ai.client.inference.operation.input_tokens` | Histogram, `{token}` | `llm_d_epp_request_input_tokens` | Prompt tokens per request from the response `usage`, cached tokens included. |
| `gen_ai.client.inference.operation.output_tokens` | Histogram, `{token}` | `llm_d_epp_request_output_tokens` | Completion tokens per request from the response `usage`. |
| `gen_ai.client.inference.usage.input_tokens` | Counter, `{token}` | Sum of `llm_d_epp_request_input_tokens` | |
| `gen_ai.client.inference.usage.output_tokens` | Counter, `{token}` | Sum of `llm_d_epp_request_output_tokens` | |
| `gen_ai.client.inference.usage.cache_read.input_tokens` | Counter, `{token}` | Sum of `llm_d_epp_request_cached_tokens` | Prompt tokens the model server reported as read from its cache. |

| Attribute | Value |
|---|---|
| `gen_ai.operation.name` | `chat` for the `chat_completions`, `responses`, and `messages` API surfaces; `text_completion` for `completions`, `vllm_generate`, and `sglang_generate`. Requests with `api_surface="unknown"`, and audio speech requests (`api_surface="audio_speech"`), for which the conventions define no operation name, are not exported. |
| `gen_ai.provider.name` | The `llm-d.ai/model-server-type` label on the EPP Service, which the chart sets from `router.modelServers.type`. A pool deployed without the chart names its engine in the Collector's `GEN_AI_PROVIDER_NAME` environment variable. With neither, these metrics are not exported, because the conventions require the attribute. |
| `gen_ai.request.model` | `model_name`, the model in the request body. |
| `gen_ai.response.model` | `target_model_name`, the model sent to the model server after any InferenceModelRewrite. |
| `gen_ai.token.modality` | `unknown`, on the usage counters only. The EPP does not split token counts by modality. |

`fairness_id` and `priority` are summed away; the per-tenant view stays on the `llm_d_epp_*`
series. The mapping differs from the conventions in these points:

- The histograms keep the EPP bucket edges instead of the conventions' advisory boundaries, because
  a Collector cannot re-bucket a histogram. `metrics.requestITLBuckets` sets the
  `time_per_output_chunk` edges; see [Streaming latency buckets](#streaming-latency-buckets).
- `error.type` is not set. A model server error response is counted in
  `gen_ai.client.inference.duration` without it. Interrupted requests and requests the EPP rejects
  before dispatch are not recorded.
- A response without `usage` adds no token observation, where the conventions record `0`.
- `server.address` and `server.port` are not set on data points. The Prometheus receiver sets them
  as resource attributes holding the scrape target, which is the EPP.

The configuration needs the Collector contrib distribution, v0.146.0 or later, for its `transform`
and `filter` processors. It exports over OTLP gRPC to `OTLP_ENDPOINT`, with TLS unless
`OTLP_INSECURE` is `true`. It watches EndpointSlices in its own namespace and keeps the Services
carrying the `app.kubernetes.io/name` label the chart puts on every EPP Service, including the GKE
preferred and backup Services, whose names do not end in `-epp`. It scrapes their `http-metrics`
port with the Collector's ServiceAccount token. Run the Collector in the router's namespace, or
override `namespaces.names` in a second config file to scrape several namespaces.

In the router's namespace, the ServiceAccount needs a Role for discovery. While metric
authentication is enabled, it also needs `get` on the `/metrics` non-resource URL, which only a
ClusterRole grants; see [Router pod / EPP](#router-pod--epp).

```yaml
apiVersion: rbac.authorization.k8s.io/v1
kind: Role
metadata:
  name: genai-collector
  namespace: llm-d-router
rules:
  - apiGroups: [""]
    resources: [services, pods]
    verbs: [list, watch]
  - apiGroups: [discovery.k8s.io]
    resources: [endpointslices]
    verbs: [list, watch]
---
apiVersion: rbac.authorization.k8s.io/v1
kind: RoleBinding
metadata:
  name: genai-collector
  namespace: llm-d-router
roleRef:
  apiGroup: rbac.authorization.k8s.io
  kind: Role
  name: genai-collector
subjects:
  - kind: ServiceAccount
    name: genai-collector
    namespace: llm-d-router
---
apiVersion: rbac.authorization.k8s.io/v1
kind: ClusterRole
metadata:
  name: genai-collector-metrics-reader
rules:
  - nonResourceURLs: [/metrics]
    verbs: [get]
---
apiVersion: rbac.authorization.k8s.io/v1
kind: ClusterRoleBinding
metadata:
  name: genai-collector-metrics-reader
roleRef:
  apiGroup: rbac.authorization.k8s.io
  kind: ClusterRole
  name: genai-collector-metrics-reader
subjects:
  - kind: ServiceAccount
    name: genai-collector
    namespace: llm-d-router
```

To run the Collector, put the file in a ConfigMap and start one otelcol-contrib Deployment with it:

```bash
kubectl -n llm-d-router create configmap genai-collector \
  --from-file=genai-metrics.yaml=config/observability/otel-collector/genai-metrics.yaml
```

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: genai-collector
  namespace: llm-d-router
spec:
  replicas: 1
  selector:
    matchLabels:
      app: genai-collector
  template:
    metadata:
      labels:
        app: genai-collector
    spec:
      serviceAccountName: genai-collector
      containers:
        - name: otelcol
          image: otel/opentelemetry-collector-contrib:0.165.0
          args: ["--config=/etc/otel/genai-metrics.yaml"]
          env:
            - name: OTLP_ENDPOINT
              value: otel-gateway.observability.svc:4317
            - name: OTLP_INSECURE
              value: "true"
          volumeMounts:
            - name: config
              mountPath: /etc/otel
      volumes:
        - name: config
          configMap:
            name: genai-collector
```

`genai-collector` is the ServiceAccount the RBAC above names; create it, and the RBAC, before the Deployment.
A later `--config` file overrides the same keys in an earlier one and replaces lists, so a second
file can supply a different scrape target or exporter:

```bash
otelcol-contrib --config=genai-metrics.yaml --config=overrides.yaml
```

## Deprecated series

The legacy series listed here have been deprecated. Prefer the current `llm_d_epp_*` names in new
dashboards and alerts. Series marked "no longer emitted" are removed; the table records their
replacements so dashboards and alerts can be updated.

| Legacy series | Current replacement | Notes |
|---|---|---|
| `llm_d_inference_scheduler_disagg_decision_total` | `llm_d_epp_disagg_decision_total` | Deprecated; no longer emitted. |
| `llm_d_inference_scheduler_datalayer_poll_errors_total`, `llm_d_inference_scheduler_datalayer_extract_errors_total` | `llm_d_epp_datalayer_poll_errors_total`, `llm_d_epp_datalayer_extract_errors_total` | Deprecated; no longer emitted. |
| `inference_extension_scheduler_e2e_duration_seconds` | `llm_d_epp_scheduler_e2e_duration_seconds` | Deprecated; no longer emitted. |
| `inference_extension_scheduler_attempts_total` | `llm_d_epp_scheduler_attempts_total` | Deprecated; no longer emitted. |
| `inference_extension_plugin_duration_seconds` | `llm_d_epp_plugin_duration_seconds` | Deprecated; no longer emitted. |
| `inference_extension_info` | `llm_d_epp_info` | Deprecated; no longer emitted. |
| `inference_extension_model_rewrite_decisions_total` | `llm_d_epp_model_rewrite_decisions_total` | Deprecated; no longer emitted. |
| `inference_extension_flow_control_request_queue_duration_seconds` | `llm_d_epp_flow_control_request_queue_duration_seconds` | Deprecated; no longer emitted. |
| `inference_extension_flow_control_dispatch_cycle_duration_seconds` | `llm_d_epp_flow_control_dispatch_cycle_duration_seconds` | Deprecated; no longer emitted. |
| `inference_extension_flow_control_request_enqueue_duration_seconds` | `llm_d_epp_flow_control_request_enqueue_duration_seconds` | Deprecated; no longer emitted. |
| `inference_extension_flow_control_queue_size` | `llm_d_epp_flow_control_queue_size` | Deprecated; no longer emitted. |
| `inference_extension_flow_control_queue_bytes` | `llm_d_epp_flow_control_queue_bytes` | Deprecated; no longer emitted. |
| `inference_extension_flow_control_pool_saturation` | `llm_d_epp_flow_control_pool_saturation` | Deprecated; no longer emitted. |
| `inference_extension_prefix_indexer_size` | `llm_d_epp_prefix_indexer_size` | Deprecated; no longer emitted. |
| `inference_extension_prefix_indexer_hit_ratio` | `llm_d_epp_prefix_indexer_hit_ratio` | Deprecated; no longer emitted. |
| `inference_extension_prefix_indexer_hit_bytes` | `llm_d_epp_prefix_indexer_hit_bytes` | Deprecated; no longer emitted. |
| `kvcache_index_admissions_total`, `kvcache_index_evictions_total`, `kvcache_index_lookup_requests_total`, `kvcache_index_lookup_hits_total`, `kvcache_index_max_pod_hit_count_total`, `kvcache_index_lookup_latency_seconds` | `llm_d_epp_kv_cache_index_*` | Deprecated; no longer emitted. |
| `kvcache_kvevents_dedup_removed_hashes_suppressed_total`, `kvcache_kvevents_dedup_removed_hashes_forwarded_total` | `llm_d_epp_kv_cache_events_dedup_removed_hashes_suppressed_total`, `llm_d_epp_kv_cache_events_dedup_removed_hashes_forwarded_total` | Deprecated; no longer emitted. |

The historical `llm_d_router_epp_*` prefix is not emitted by the current Go code.

Current-only examples include `llm_d_epp_flow_control_stale_endpoints`, flow-control capacity and
revocation metrics, `llm_d_epp_plugin_data_scope_violations_total`, EPP processing-overhead metrics,
`llm_d_epp_prefix_cache_affinity_filter_decisions_total`, and most KV-event metrics.

## Related work

Broader observability work tracked separately (not part of this document):

- Metrics naming / plugin labels: [#1243](https://github.com/llm-d/llm-d-router/issues/1243)
- Deprecate/remove legacy metrics: [#1070](https://github.com/llm-d/llm-d-router/issues/1070), [#962](https://github.com/llm-d/llm-d-router/issues/962)
- EPP operations guide: [#1291](https://github.com/llm-d/llm-d-router/issues/1291)
- E2E metrics stability: [#1192](https://github.com/llm-d/llm-d-router/issues/1192)
