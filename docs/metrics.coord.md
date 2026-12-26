# Coordinator Metrics

The coordinator exposes Prometheus metrics describing the requests it accepts and the pipeline it
runs to serve them (see [Coordinator Architecture](coordinator_architecture.md)). They are separate
from the Endpoint Picker (EPP) metrics documented in [Metrics](metrics.md): the two components
measure different points in the same request path.

## Subsystem and naming

A metric's full Prometheus name is `<subsystem>_<name>`. The coordinator uses a single subsystem:

| Prefix | Scope |
|---|---|
| `llm_d_coordinator_` | Canonical, coordinator-wide: request, pipeline step and latency, and the remaining coordinator metrics. |

Naming mirrors the EPP request family so PromQL expressions and dashboard panels
translate between the two components. Where a name matches an EPP metric, the
[Relationship to EPP metrics](#relationship-to-epp-metrics) section states what differs.

`model_name` is taken from the request body; an empty or absent model is recorded as `unknown`.

## Scrape topology

### Coordinator metrics endpoint

Every metric on this page is exposed on a single `/metrics` endpoint served by the coordinator
process on the metrics port (default 9090, configurable with `--metrics-port`), separate from the listener
carrying the inference paths and `/healthz` and `/readyz`. A non-positive port disables the
endpoint.

The endpoint serves HTTP when no certificate directory is set. Set `--metrics-cert-dir` or
`server.metrics_cert_dir` to a directory containing `tls.crt` and `tls.key` to serve HTTPS.
If a certificate directory is set, missing or invalid files stop the coordinator. The metrics listener does not fall back to HTTP.
Valid certificate changes take effect without restarting the coordinator.

The endpoint serves the shared controller-runtime registry, so controller-runtime's process
collectors appear alongside the coordinator metrics. It is unauthenticated. Authenticating it costs
RBAC for TokenReview and SubjectAccessReview on the coordinator's ServiceAccount.

### Other scrape targets

All coordinator metrics are self-instrumented: the coordinator counts and times its own work
in-process and scrapes no other component. Two of them describe upstream behavior but are still
measured locally, from the coordinator's side of the call: `upstream_request_duration_seconds` times
each outbound call, and `conditional_decode_probes_total` records how the decode worker answered the
conditional-decode probe.

One client request passes through the coordinator, the EPP behind the gateway, and the vLLM workers,
and each of the three serves its own `/metrics`. Following a request end to end means scraping all
three: what this page does not list is on EPP's endpoint (see [Metrics](metrics.md)) or vLLM's.

## Labels

The `step` and `upstream` labels carry the same values, but measure different boundaries: a step is a pipeline stage, while an upstream is a single outbound call. They diverge where a stage is not one call: the `encode` step fans out one concurrent sub-request per multimodal entry, so a request with six images records one `step="encode"` observation and six `upstream="encode"` observations. async-broker diverges the other way: it makes many Redis calls per request but counts only the enqueue, so its held-wait poll loop does not inflate the counter.

- **`step`**: A stage of the internal pipeline, observed once per request per stage. Covers local work and all outbound calls made by that stage. The label value is the step's registered `Name()` (see `pipeline.Register`), so its cardinality is bounded by the set of registered pipeline steps. Values in the built-in registry: `async-broker`, `epp-split`, `render`, `replace-media-urls`, `encode`, `prefill`, `conditional-decode`, `decode`, and `omni-stage/<profile>`. The omni-stage step names itself per configured stage (for example `omni-stage/thinker`), so its cardinality is bounded by the stages configured in the pipeline rather than by a single registered value. See [Coordinator Architecture](coordinator_architecture.md).
- **`upstream`**: A single outbound call, whatever its destination. Values: `async-broker`, `render`, `replace-media-urls`, `encode`, `prefill`, `conditional-decode`, `decode`, `omni-stage`. A step that gains an outbound call gains a value here. async-broker names its enqueue call to Redis; its result lookups are not counted.
- **`path`**: The sequence of disaggregation phases a request actually executed. Values: `decode-only`, `prefill-decode`, `encode-prefill-decode`. `encode-decode` is intentionally unreachable because encode implies prefill.

## Error classes

The `error_code` label on `request_error_total` and `step_errors_total` uses seven values:

- **`bad_request`**: Client-side errors (e.g., malformed body).
- **`upstream_4xx`**: 4xx errors from upstream (e.g., render, prefill, encode).
- **`upstream_5xx`**: 5xx errors from upstream.
- **`upstream_transport`**: The round trip failed before a response arrived (connection refused, timeout, TCP reset), so no status code was received.
- **`internal`**: All other coordinator-internal faults. Not used for reachability failures, which are `upstream_transport`.
- **`overloaded`**: Recorded on `request_error_total` only, for a request answered with HTTP 503 at `server.loopback.max_inflight`.
- **`prompt_token_mismatch`**: Recorded on `step_errors_total` only, by the decode and conditional-decode steps with `prompt_token_parity: error`, when the worker's prompt token count differed from the expected count. The request itself succeeds. See `prompt_token_mismatch_total`.

**Key behaviors:**
- The conditional-decode probe's cache-miss answer (HTTP 204, or HTTP 412 from a router without a gate plugin) is handled internally and is **not** an error. It is tracked separately by [`conditional_decode_probes_total`](#conditional_decode_probes_total-counter).
- A client disconnect is not counted in `request_error_total` or `step_errors_total`. A step error that does not derive from the disconnect, such as an upstream status received before the client left, keeps its own `error_code`.
- An error response that a pipeline step writes to the client itself counts in `request_error_total` and `step_errors_total`. The `async-broker` step does this for its validation 400s (`bad_request`), a failed enqueue (503, `upstream_transport`), the hold deadline (504, `upstream_5xx`), and every error status it relays from a stored result (`upstream_4xx` / `upstream_5xx` by band, including the 499 it writes for a cancelled result).
- `upstream_4xx`, `upstream_5xx` and `upstream_transport` are recorded for every step that calls out, including `decode` and `conditional-decode`: their reverse proxy captures the upstream status in `ModifyResponse` and transport failures in `ErrorHandler`, and both steps translate a 4xx/5xx or transport error into an `UpstreamStreamedError` before any bytes are forwarded. A transport failure carries no status code, so it classifies as `upstream_transport` instead of by status band. What stays uncountable is a failure that surfaces after streaming has begun, since the 200 and a partial body are already on the wire.

## Metrics catalog

Names below omit the subsystem prefix, which is `llm_d_coordinator_` throughout, and every metric is
ALPHA stage. Each family states the label set its metrics share; a metric that carries an extra label
says so in its own row.

### Build info

| Name | Type | Notes |
|---|---|---|
| `info` | Gauge | Build info. Labels `commit` and `build_ref`; always `1`. |

### Request family

Label set `{model_name}` (the request's model).

Recorded by the request handler. Requests that exit early because they are malformed (body-read
error, 413, invalid JSON) count as `bad_request` with `model_name=unknown`.

| Name | Type | Notes |
|---|---|---|
| `request_total` | Counter | Every inbound client request, including malformed ones. |
| `request_error_total` | Counter | Failed requests; adds label `error_code`. |
| `request_duration_seconds` | Histogram | End-to-end request latency; `GeneralLatencyBuckets` (5 ms to 1 h). |
| `request_ttft_seconds` | Histogram | Time to first token of a streamed request; `GeneralLatencyBuckets` (5 ms to 1 h). |
| `request_size_bytes` | Histogram | Request body size; `RequestSizeBuckets` (64 B to 1 GiB, powers of two). |
| `request_input_tokens` | Histogram | Prompt token count, recorded after the render step; `TokenCountBuckets` (1 to ~1 M). |
| `request_running` | Gauge | Requests in flight. |
| `body_fields_sanitized_total` | Counter | External text requests where the coordinator stripped or rejected client prompt token IDs, render fingerprints, KV transfer fields, or EC transfer fields. Uses labels `component`, `route`, and `action`. |

**Key details:**
*   `request_ttft_seconds` runs from the coordinator receiving the request to the first response body byte it writes to the client, so it covers the body read, every step ahead of decode, and the decode worker's wait for its first token.
*   It is recorded for a request with `stream: true`, a vLLM gRPC `GenerateStream` call, or an SGLang gRPC `Generate` call with `stream: true`, whose response has a 2xx status. SGLang's `Generate` streams its response on the wire for every request, so the request's `stream` field decides. A non-streamed request, an error response, and a stream that ends before its first body byte record no observation, so its count is below `request_total`.
*   The first body byte stands for the first token, as it does for `llm_d_epp_request_ttft_seconds`, and the stream is not parsed. A worker that sends a frame ahead of its first generated token is timed at that frame.
*   It is observed when the request ends, together with `request_duration_seconds`.

### Loopback frontend

#### `render_inflight` (Gauge)
*   **Labels:** none
*   **Description:** Client requests that hold a render slot of the loopback frontend. Recorded with or without `server.loopback.max_inflight`. See [Loopback in-flight limit](coordinator_architecture.md#loopback-in-flight-limit).

#### `callback_unmatched_total` (Counter)

Recorded by the SGLang loopback callback listener. With `engine: vllm`, callbacks are not joined to client requests and are not counted.

*   **Labels:** `reason` (`missing_id` when the callback has no `x-request-id`, or `unknown_id`)
*   **Description:** `POST /generate` callbacks that match no open client request and are answered with HTTP 403. See [Loopback callback join](coordinator_architecture.md#loopback-callback-join).

### Pipeline step family

Label set `{step}` (a stage of the coordinator's internal pipeline, see [Labels](#labels)).

Recorded by the pipeline executor, which brackets every step it runs. This family measures each stage's total wall time (local work, orchestration, and all backend calls made by the stage). It answers where time goes inside the coordinator and which internal stage failed.

| Name | Type | Notes |
|---|---|---|
| `step_duration_seconds` | Histogram | Per-step latency; `GeneralLatencyBuckets` (5 ms to 1 h). Carries a trace exemplar; see [Exemplars](metrics.md#exemplars). |
| `step_errors_total` | Counter | Step failures; adds label `error_code`. |
| `step_reruns_total` | Counter | Re-runs that the step requested after a retryable upstream failure. See [Step re-runs](coordinator_architecture.md#step-re-runs). |
| `step_running` | Gauge | Requests currently executing the step. Saturation rather than latency: `decode` stays in flight for the whole stream, so its value is the number of active streams. |

**Key details:**
*   Only steps that actually executed are recorded. Trailing steps from early exits (e.g., conditional-decode hit) or failures are not emitted.
*   A step that runs again records `step_duration_seconds` for each attempt. A failure that a re-run follows does not count in `step_errors_total`.

### Upstream call family

Label set `{upstream}` (one outbound call, not a pipeline stage, see [Labels](#labels)).

Recorded by every step that calls out: render to the renderer service, replace-media-urls to image URLs, and conditional-decode, encode, prefill, and decode to the gateway. The step family answers where time went in the pipeline; this family answers how many external calls a request made and how slow each one was.

| Name | Type | Notes |
|---|---|---|
| `upstream_request_total` | Counter | Outbound calls, one per call (encode contributes one per image, replace-media-urls one per URL). |
| `upstream_request_duration_seconds` | Histogram | Latency of one call; `GeneralLatencyBuckets` (5 ms to 1 h). Carries a trace exemplar; see [Exemplars](metrics.md#exemplars). |

**Key details:**
*   **Fan-out:** A single client request can result in multiple outbound calls (e.g., three image fetches, one conditional-decode probe, three encode calls, one prefill, one decode). For the fan-out upstreams this is the only per-call latency available, since the step duration covers the whole concurrent batch.
*   **No `upstream_request_error_total`:** A failed call aborts its step and is already counted by `step_errors_total`.
*   **Conditional-decode:** The probe gets its own value rather than counting as `decode`, keeping fan-out ratios accurate.

### Execution path and conditional decode

#### `execution_path_total` (Counter)
*   **Labels:** `model_name`, `path` (`decode-only`, `prefill-decode`, `encode-prefill-decode`)
*   **Description:** Records which set of disaggregation phases actually ran for a client request. `encode-decode` is intentionally unreachable because encode implies prefill in the coordinator. A conditional-decode probe counts as the decode phase unless the probe is a cache miss or the client abandons the probe before the worker answers; in those cases a path is recorded only once the decode step starts.

#### `conditional_decode_probes_total` (Counter)
*   **Labels:** `result` (`served`, `deferred`, `error`, or `transport_error`)
*   **Description:** Counts conditional-decode probes by the answer to the probe. The coordinator sees the status code, not the reason behind it.
    *   `served`: The worker handled the request itself, whether because the prompt was cached or too short to disaggregate. The pipeline stops early (`decode-only`).
    *   `deferred`: The router answered HTTP 204, or HTTP 412 when it has no conditional-decode gate plugin. The pipeline continues to encode/prefill/decode.
    *   `error`: Any other 4xx/5xx status. The step returns an `UpstreamStreamedError` carrying that status, and the request is classified as `upstream_4xx` or `upstream_5xx`.
    *   `transport_error`: No response arrived (connection refused, timeout, TCP reset). The step returns an upstream error with no status code, and the request is classified as `upstream_transport`.
*   A probe the client abandons before the worker answers records no result.
*   A force-streamed probe records the same result for the worker's answer, except that an error frame streamed after the 200 counts as `error`. The pass-through counts `served` when the response headers arrive, before any frame. When a forced probe falls back, only the re-sent probe is counted, so each request records one result.
*   **Note:** Not redundant with `execution_path_total` since a deferred probe does not indicate whether the subsequent path was `prefill-decode` or `encode-prefill-decode`.

#### `prompt_token_mismatch_total` (Counter)
*   **Labels:** `model_name`, `api_type` (`chat_completions`, `completions`, `responses`, `messages`, `vllm_generate`, `sglang_generate`: the values of `APIType.String()` for the routes the coordinator serves), `ids_forwarded` (`true` when the leg's body carried token IDs: on HTTP legs, the rendered token IDs on the generate route, completions with the IDs as the prompt, or `kv_transfer_params.prompt_token_ids` on the chat-shaped routes, and on gRPC legs, client token IDs. `false` when the leg forwarded text)
*   **Description:** Decode responses whose reported prompt token count differed from the expected count. The decode step, and conditional-decode on a served probe, record this counter when `prompt_token_parity` is `warn` (default) or `error`. In `error` mode, the step also records `step_errors_total{error_code="prompt_token_mismatch"}` under its own `step` label. For a rate, divide by `upstream_request_total{upstream="decode"}` plus `conditional_decode_probes_total{result="served"}`: a served probe counts under `upstream="conditional-decode"`, together with deferred probes, so `upstream="decode"` alone undercounts the checked responses.
*   **HTTP worker legs:** The check compares the worker's `usage` prompt token count (`prompt_tokens`, `input_tokens` on Responses, or on Messages `input_tokens` plus `cache_read_input_tokens` and `cache_creation_input_tokens`, since vLLM reports the cached part separately there) with the number of token IDs the `render` step produced. With `ids_forwarded=true`, the worker ignored the IDs. With `false`, the render service and the worker rendered the prompt differently. Either way, the worker computed a prompt other than the rendered one, so a prefilled KV cache did not match it. On HTTP legs, the check needs a `render` step ahead of it: without rendered token IDs, there is nothing to compare and the parameter does nothing. A `/inference/v1/generate` request with `content_parts` is not checked, because the worker expands the media placeholders in its `token_ids`.
*   **gRPC worker legs:** The check needs no `render` step. The reference is the number of token IDs in the client request. When prefill ran, a worker that matches that count is also compared with the prefill worker's count. Some requests have no fixed client token count and keep only the comparison with the prefill worker: a text prompt or a request with media on both engines, a request that sets `truncate_prompt_tokens` on `vllm.Inference`, and a batch on `sglang.api.v1`. The decode step runs the check on both engines. On `vllm.Inference`, a served conditional-decode probe runs it too.

### Force-stream

Recorded by the decode and conditional-decode steps when `pipeline.force_stream` is on, which sends a non-streaming client request upstream with streaming enabled and reassembles the streamed reply into one non-streaming response. The `step` label names the step that recorded the outcome.

#### `force_stream_total` (Counter)
*   **Labels:** `model_name`, `step` (`decode` or `conditional-decode`), `result`
*   **Description:** Counts force-stream candidates, the non-streaming requests on a route the step can reassemble, by outcome. The metric's Help string defines each `result` value. `forced` is a reassembled reply. The `fallback_*` values and `error_ceiling` take the non-forced pass-through. `error_upstream` (an upstream 4xx/5xx, or an error frame streamed after the 200) and `error_transport` fail the request and are also counted by `step_errors_total`. `error_after_commit` is an incremental reply (`pipeline.force_stream_delivery: incremental`) that failed after it began reaching the client; its connection is aborted, as the pass-through's is when its body copy fails, and `step_errors_total` and `request_error_total` count the abort as `internal`.
*   When the forced attempt already consumed a one-shot KV block handoff (`kv-nixl`, `kv-offloading`), the fallback pass-through drops the handoff and the decode worker recomputes the prompt. The request is slower but still served, and is counted under its fallback outcome.
*   A decline or fallback outcome is recorded once the worker answers the pass-through, so a request whose client leaves before then records none.
*   With a vLLM gRPC worker (native vLLM gRPC, or `/inference/v1/generate` with `worker_protocol: grpc`), `error_ceiling` fails the request instead of taking the pass-through, and a forced call that fails for another reason records no outcome here; `step_errors_total` counts it.
*   conditional-decode records an outcome only for a probe the worker serves or fails. A deferred probe (HTTP 204 or 412) records none, including one deferred after a decline or fallback, so a request that continues to decode is counted once, by decode.

#### `force_stream_buffered_bytes` (Gauge)
*   **Labels:** `step` (`decode` or `conditional-decode`)
*   **Description:** Bytes currently reserved against the shared `force_stream_buffer_size` budget by in-flight forced requests of each step. Both steps reserve from one budget, so the sum over `step` is what the budget bounds. A request reserves for its generated reply and, on the Responses API, also its own body size, since the reply echoes the request fields. Under incremental delivery (`pipeline.force_stream_delivery: incremental`), a single-choice chat, completions or generate reply, or a Messages reply, sends its first content as soon as it folds and each further 16KiB as it accumulates, so it reserves one frame and its envelope instead. It returns to 0 when no forced request is in flight. It counts wire bytes, not process memory.

### EPP split

Recorded by the `epp-split` step.

#### `epp_split_total` (Counter)
*   **Labels:** `model_name`, `version`, `source`
*   **Description:** Requests the step sent to each EPP version. `source` is what decided the pick: `route`, `session`, `prefix`, `random`, or `single` (only one version has a share). `version` is bounded by the configured versions.

### Request shape and overhead

Each metric carries its own label.

| Name | Type | Notes |
|---|---|---|
| `encode_subrequests` | Histogram | Encode sub-requests produced by one request; `0` when encode does not run. Label `route`; buckets 0 to 256. |
| `orchestration_overhead_seconds` | Histogram | Coordinator wall time outside request parsing and pipeline steps; `GeneralLatencyBuckets` (5 ms to 1 h). Label `route`. |
| `media_items` | Histogram | Media items of one type in one request. Label `media_type` (`image` or `other`); buckets 0 to 256. |
| `media_download_duration_seconds` | Histogram | One media download attempt, including failed and cancelled ones; `GeneralLatencyBuckets` (5 ms to 1 h). Label `result` (`success`, `error`, `cancelled`). |
| `response_size_bytes` | Histogram | Bytes written to the client, including partial writes on a disconnect; `ResponseSizeBuckets` (16 B to 64 MiB). Label `stream` (`true` or `false`). |

`route` is `chat_completions`, `completions`, `responses`, `messages`, `generate`, or `unknown`.

### Traffic mirroring

Recorded by the `async-broker` step when `mirroring_config` is set. See
[Shadow traffic mirroring](coordinator_async_broker.md#shadow-traffic-mirroring-mirroring_config).

| Name | Type | Notes |
|---|---|---|
| `mirror_requests_total` | Counter | Mirroring decisions. Labels `model_name`, `mode` (`passthrough`, `enqueue`, `wait`), and `status` (`mirrored`, `enqueue_error`, `skipped_streaming`, `skipped_sampling`). |
| `mirror_results_stored_total` | Counter | Responses handled for the evaluation queues. Labels `pool` (`primary` or `shadow`) and `status` (`success`, `upstream_error`, `store_error`, `skipped_oversize`, `skipped_incomplete`). |
| `mirror_shadow_duration_seconds` | Histogram | Time from shadow enqueue to the stored shadow evaluation record; `GeneralLatencyBuckets` (5 ms to 1 h). Label `model_name`. |
| `mirror_eval_evicted_total` | Counter | Unread evaluation records evicted when a queue exceeds `max_entries`. Label `pool`. |
| `mirror_inflight` | Gauge | Mirrored requests queued or in flight for shadow submission. No labels. |

## Relationship to EPP metrics

| Coordinator metric | EPP counterpart | Difference |
|---|---|---|
| Request family (`llm_d_coordinator_request_total`, etc.) | `llm_d_epp_*` (same names) | Coordinator counts single client requests at entry; EPP counts every sub-request reaching the gateway. EPP adds flow-control labels (`fairness_id`, `priority`). |
| `llm_d_coordinator_execution_path_total` | `llm_d_epp_disagg_decision_total` | Coordinator observes the phases that actually ran on the client request; EPP records the routing decision that was made and adds plugin labels. The coordinator's `path` and the EPP's `decision_type` take the same values. |
| `llm_d_coordinator_step_*`, `llm_d_coordinator_upstream_request_*`, `llm_d_coordinator_conditional_decode_probes_total`, `llm_d_coordinator_force_stream_*` | None | Unique to coordinator. |

**EPP-only metrics:** Scheduling, flow control, and pool aggregates have no coordinator counterpart. EPP's token counts and TTFT do, but they are per request: the same prompt reaches EPP on more than one request, and decode-request TTFT starts after render, encode, and prefill have finished, so neither describes a client request. Only the coordinator sees a client request as one request: its `request_ttft_seconds` and `request_input_tokens` describe that request. See [Deliberate omissions](#deliberate-omissions) for what else it could report and why it does not today.

## Deliberate omissions

### Output and cached token counts

The coordinator emits no output or cached token-count metrics. Those values live in the vLLM `usage` block, and reading them means parsing the streamed SSE response. The decode step parses the usage frame only on a disaggregated request, and only to rewrite the cached-token count, in the schema the route documents, to the prefill worker's; every other frame is proxied straight to the client and no count is extracted. A force-streamed request is parsed whole to reassemble it, but its usage block is passed to the client without recording a count. Input tokens are recorded (see [`request_input_tokens`](#request-family)): the renderer returns the token IDs, so the count is in hand after render, with no response parsing and no dependency on EPP.

### Per-request image size

`media_items{media_type="image"}` records the image count of a request. Image size is available but unrecorded: `replace-media-urls` downloads each URL image and base64-encodes it, so every entry, inline or fetched, carries its payload through the coordinator.

*Future candidates:* 
*   `image_bytes`: Histogram of decoded payload size per entry.
*   `image_placeholder_tokens`: Histogram of placeholder length per entry, the token-space counterpart to `image_bytes`.

## Cardinality

`model_name` labels the request family (except `body_fields_sanitized_total`), `execution_path_total`,
`prompt_token_mismatch_total`, `force_stream_total`, `mirror_requests_total`, and
`mirror_shadow_duration_seconds`, which together are every metric that carries it. The handler
takes the value straight from the request body without validation. Each distinct value creates its own set of series, and a histogram multiplies that by
its bucket count, so a client looping over invented model names grows the coordinator's memory
without bound. This is reachable by any client, and it is a mitigation the implementation has to
carry.

Capping the distinct values is the approach that fits: `model_name` is capped at 1000 over the
process lifetime and further values are reported as `other`. The bounded-label helper lives in
[`pkg/common/observability/metrics/cardinality.go`](../pkg/common/observability/metrics/cardinality.go)
(`BoundedLabel`, `OverflowValue = "other"`) and is instantiated with the same cap by both
[`pkg/coordinator/metrics/cardinality.go`](../pkg/coordinator/metrics/cardinality.go) and
[`pkg/epp/metrics/cardinality.go`](../pkg/epp/metrics/cardinality.go), so the two components share
one guard. An allowlist has no source of truth here, since the coordinator's config carries no model
list and the coordinator is otherwise model-agnostic. The overflow value must not be `unknown`,
which already means the request carried no model at all.

## Related documentation

- [Coordinator Architecture](coordinator_architecture.md) - the pipeline and steps these metrics measure
- [Metrics](metrics.md) - EPP metrics
- [Disaggregation](disaggregation.md) - the encode, prefill and decode phases
