# Coordinator Architecture

The coordinator is a Go service that accepts inference requests and drives them through
a configurable pipeline of steps. It currently supports the OpenAI-compatible API
(`/v1/chat/completions`, `/v1/completions`, `/v1/responses`) and the Anthropic
Messages API (`/v1/messages`). The entry layer is
designed to be extended to other inference protocols. Each step performs one unit of
work (download media, tokenize, encode, prefill, decode). The pre-processing steps call
side services directly (media download, and the render service for tokenization); the
encode, prefill, and decode steps forward sub-requests to vLLM worker pools through an
Inference Gateway that conforms to Gateway API Inference Extension (GAIE). An Endpoint
Picker (EPP) behind the gateway selects the concrete pod for each phase, so the
coordinator orchestrates the phases without knowing pod addresses.

The coordinator is stateless: all per-request state lives on a `RequestContext` that
exists only for the lifetime of that request, and nothing is shared or persisted across
requests. Any instance can serve any request, so the service scales horizontally by
running more replicas behind a load balancer with no coordination between them.

The goals the design serves:

- Easy extensibility: steps are self-contained plugins registered by name, so new
  processing stages are added without touching the pipeline or other steps (see
  [Creating a new step](#creating-a-new-step-plugin)).
- Versatile request processing: an ordered pipeline of independent steps that can be
  combined or reordered per deployment.
- Flexible disaggregation: the same steps can run combined (decode alone, or
  prefill+decode on one worker) or fully disaggregated (encode, prefill, decode on
  separate pools), chosen by configuration.
- Request-processing optimization: skip work that does not apply (no media download for
  text-only requests, no encode without multimodal content) and short-circuit when a
  worker can serve directly (the conditional-decode fast path).
- Both deferred and non-deferred vLLM node selection: defer pod selection to the EPP one
  phase at a time, or let a worker serve a request directly when it already holds the
  needed state.
- Tokenize the prompt once (in the render step) and reuse the token IDs across encode,
  prefill, and decode in the tokens-in (`/inference/v1/generate`) format, so workers
  never re-tokenize; the OpenAI-format (`/v1/chat/completions`) fallback re-tokenizes
  on each worker instead.
- Tokens-in / tokens-out operation: steps can exchange token IDs directly instead of
  raw text, cutting per-step tokenization to a single render pass. This is also
  beneficial for reinforcement learning (RL), where the training loop works in token
  space and avoids the detokenize/re-tokenize round-trips a text-only interface forces.
- Pluggable KV and EC data transfer: select push- or pull-based transfer protocols
  (NIXL, SGLang, shared storage) per deployment without changing the steps.

This is a non-exhaustive list; the pipeline/step and connector abstractions are meant to
absorb further processing modes as they are added.

## Table of Contents

- [High-level picture](#high-level-picture)
- [Components](#components)
- [Request lifecycle](#request-lifecycle)
  - [RequestContext](#requestcontext)
  - [x-llm-d-epp-profile routing](#x-llm-d-epp-profile-routing)
- [EPP integration](#epp-integration)
  - [Caller fields](#caller-fields)
  - [Per-phase scheduling profiles](#per-phase-scheduling-profiles)
  - [Decode disaggregation deciders](#decode-disaggregation-deciders)
  - [Conditional decode handshake](#conditional-decode-handshake)
  - [KV and EC transfer protocols](#kv-and-ec-transfer-protocols)
  - [Cross-phase metadata](#cross-phase-metadata)
- [Coordinator vs. the llm-d-router sidecar model](#coordinator-vs-the-llm-d-router-sidecar-model)
  - [The sidecar model (llm-d-router)](#the-sidecar-model-llm-d-router)
  - [The coordinator model](#the-coordinator-model)
  - [Side by side](#side-by-side)
- [Creating a new step (plugin)](#creating-a-new-step-plugin)
  - [The Step contract](#the-step-contract)
  - [Steps over five points](#steps-over-five-points)
  - [Example](#example)
  - [Parameter parsing notes](#parameter-parsing-notes)
  - [Dependency injection](#dependency-injection)
  - [Using a connector from a step](#using-a-connector-from-a-step)
  - [Tests](#tests)
- [Configuring the pipeline](#configuring-the-pipeline)
  - [Top-level structure](#top-level-structure)
  - [Environment overrides](#environment-overrides)
  - [Connector selection](#connector-selection)
  - [Should the coordinator use the tokens-in format?](#should-the-coordinator-use-the-tokens-in-format)
  - [Worker protocol for `/inference/v1/generate`](#worker-protocol-for-inferencev1generate)
  - [Step re-runs](#step-re-runs)
  - [The built-in steps](#the-built-in-steps)
  - [Adding a step to the pipeline](#adding-a-step-to-the-pipeline)
- [References](#references)

## High-level picture

A client sends an inference request to the coordinator. The coordinator pre-processes the
request (media download, tokenization) against side services, then makes one inference
call per phase to the Inference Gateway. The Gateway consults a single EPP that covers
one InferencePool spanning all three worker roles; the EPP runs the scheduling profile
named by the call's phase and picks a vLLM pod from that role. State that must survive
across phases (token IDs, multimodal hashes, KV/EC transfer descriptors) lives on a
per-request context held by the coordinator, not in a sidecar on the decode pod.

```
        Client
          |
          |  inference request (OpenAI-compatible API)
          v
     Inference Gateway  --- no x-llm-d-epp-profile header: default route to coordinator
          |
          v
   Coordinator Service  ------------>  side services
          |                            (media download, render / tokenize)
          |
          |  one call per phase, tagged x-llm-d-epp-profile: encode | prefill | decode
          |  (re-enters the same Inference Gateway)
          v
     Inference Gateway  <-- endpoint picker protocol --> EPP
          |                            (single endpoint picker, one scheduling
          |                             profile per phase, selected by x-llm-d-epp-profile)
          |
          v
          +-------------------+-------------------+
          v                   v                   v
      Encode vLLM         Prefill vLLM        Decode vLLM   (one InferencePool)
        worker              workers              workers
```


The client opens a single connection through the Inference Gateway to the coordinator
(the gateway's default route, taken when a request carries no `x-llm-d-epp-profile` header).
Behind it, the coordinator issues several requests back to that same Gateway and
consumes each response before issuing the next: it is an active client of the Gateway,
not a one-shot proxy. A single step
can also fan out into several parallel requests: `replace-media-urls` downloads media
concurrently (to the source URLs), and `encode` issues one Gateway request per
multimodal item in parallel. The number and shape of these requests depend on the input
(how many multimodal entries it carries) and on the coordinator configuration (which
steps are enabled and how they are parameterized); text-only requests need no media
download or encode at all. Across phases the coordinator sequences the round-trips
(prefill and decode are one each), threading state from each response into the next
request. Each Gateway call routes it by the `x-llm-d-epp-profile` header to the EPP, which runs
the matching scheduling profile and picks a pod matching that phase's role.

Every call the Coordinator makes for a phase (`conditional-decode`, `encode`, `prefill`,
`decode`) goes through the same Gateway and the same EPP, which picks the pod for that
phase via the [Endpoint Picker protocol](https://github.com/kubernetes-sigs/gateway-api-inference-extension/tree/main/docs/proposals/004-endpoint-picker-protocol)
(`ext_proc`). `conditional-decode` tries decode first, optimistically, before running
encode or prefill at all: if the chosen decode pod already has what it needs (e.g. the
prompt is already cached), it serves the request directly and the full pipeline never
runs. Only if the answer is a cache miss (see
[communication.md](communication.md#response-handling)) does the Coordinator fall back
to the full `encode → prefill → decode` cascade — which is also how a request with
multiple multimedia entries fans encode out in parallel, one call per entry.

```mermaid
sequenceDiagram
    participant Client
    participant Gateway
    participant Coordinator
    participant EPP
    participant Media as External Media Service
    participant Render as Render (side service)
    participant Encode as Encode pool
    participant Prefill as Prefill pool
    participant Decode as Decode pool

    Client->>Gateway: Request
    Gateway->>Coordinator: Forward request

    opt replace-media-urls step configured and request has media entries
        par one call per media entry
            Coordinator->>Media: Fetch / cache media URL
            Media-->>Coordinator: Resolved reference
        end
    end

    opt render step configured
        Coordinator->>Render: Normalize multimodal input
        Render-->>Coordinator: Normalized tensors
    end

    Note over Coordinator,Decode: conditional-decode — try decode alone first
    Coordinator->>Gateway: Call (x-llm-d-epp-profile: decode)
    Gateway->>EPP: ext_proc: pick pod (profile=decode)

    alt Decode can serve the request
        EPP-->>Gateway: Chosen decode pod
        Gateway->>Decode: Forward request
        Decode-->>Gateway: 200 OK (tokens)
        Gateway-->>Coordinator: Response
        Coordinator-->>Client: Final response
    else Decode cannot serve it (e.g. no KV cache for this prompt)
        EPP-->>Gateway: 204 No Content, request not forwarded
        Gateway-->>Coordinator: 204
        Note over Coordinator: Fall back to the full pipeline

        opt request has multimodal entries
            par one call per media entry
                Coordinator->>Gateway: Call (x-llm-d-epp-profile: encode)
                Gateway->>EPP: ext_proc: pick pod (profile=encode)
                EPP-->>Gateway: Chosen encode pod
                Gateway->>Encode: Forward request
                Encode-->>Gateway: Embeddings
                Gateway-->>Coordinator: Embeddings
            end
        end

        Note over Prefill,Decode: Shown here: kv-nixl. Other KV connectors (kv-shared-storage,<br/>kv-sglang, kv-offloading) transfer KV differently - see KV and EC transfer protocols.
        Coordinator->>Gateway: Call (x-llm-d-epp-profile: prefill)
        Gateway->>EPP: ext_proc: pick pod (profile=prefill)
        EPP-->>Gateway: Chosen prefill pod
        Gateway->>Prefill: Forward request
        Prefill-->>Gateway: KV transfer descriptor
        Gateway-->>Coordinator: Response

        Coordinator->>Gateway: Call (x-llm-d-epp-profile: decode)
        Gateway->>EPP: ext_proc: pick pod (profile=decode)
        EPP-->>Gateway: Chosen decode pod
        Gateway->>Decode: Forward request (pulls KV via NIXL)
        Decode-->>Gateway: 200 OK (tokens)
        Gateway-->>Coordinator: Response
        Coordinator-->>Client: Final response
    end
```

Steps are skipped at runtime when they do not apply (for example, `encode` is a no-op
when the request has no multimodal entries, and `render` short-circuits when the
completions prompt is already a token array). See
[communication.md](communication.md) for the per-endpoint flow variants.

## Components

| Component | Path | Responsibility |
| :---- | :---- | :---- |
| Entry server | [pkg/coordinator/server/](../pkg/coordinator/server/) | chi server, TLS unless `secure_serving` is false. Accepts `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`, `/inference/v1/generate`, `/sglang.api.v1.SglangService/Generate`, `/vllm.Inference/Generate`, and `/vllm.Inference/GenerateStream`. It builds the `RequestContext`, runs the pipeline, exposes `/healthz` and `/readyz`, and forwards [allowed passthrough paths](api-routing.md#client-http-paths) to the gateway. |
| Pipeline | [pkg/coordinator/pipeline/](../pkg/coordinator/pipeline/) | The `Step` abstraction, the ordered executor, the step registry, and the `RequestContext`. |
| Steps | [pkg/coordinator/steps/](../pkg/coordinator/steps/) | The built-in steps. Each registers itself with the pipeline registry in an `init()` function. |
| Gateway client | [pkg/coordinator/gateway/](../pkg/coordinator/gateway/) | HTTP client with a keep-alive pool to the configured Inference Gateway, request signing, empty-5xx detection, log redaction, and the `x-llm-d-epp-profile` header constants. |
| Connectors | [pkg/coordinator/connectors/](../pkg/coordinator/connectors/) | KV and EC transfer protocols. Selected by name at config time; control the `kv_transfer_params` / `ec_transfer_params` wire shapes. |
| Config | [pkg/coordinator/config/](../pkg/coordinator/config/) | Viper-backed YAML + env loader. |
| Entrypoint | [cmd/coordinator/](../cmd/coordinator/) | Wires config to the pipeline: builds each step, merges connector defaults, injects the gateway client. |

### Native SGLang HTTP prefill and decode

For `POST /generate`, use HTTP workers and configure a single `prefill` step
immediately followed by a single terminal `decode` step. Both steps must use
`kv-sglang`. Once the prefill response headers arrive, decode uses the selected
prefill host, bootstrap room, port, and optional data-parallel rank. The
coordinator drains the prefill stream concurrently and cancels decode if
prefill fails.

When the `render` step sets a positive `max_total_tokens`, send a flat, nonempty `input_ids`
array. The render step cannot enforce this limit for text, embeddings, or batches.

### Pod-local SGLang frontend

Set `server.loopback.engine: sglang` and `pipeline.worker_protocol: http`.
Run `sgl-router` as a separate frontend in the same pod and configure it to
use the coordinator callback listener as its worker. Use distinct nonzero
ports on `127.0.0.1` for the frontend
(`frontend_addr`) and its [HTTP callback](api-routing.md#client-http-paths)
(`callback_addr`). Only public requests increment request counters.
Configure [native SGLang HTTP prefill and decode](#native-sglang-http-prefill-and-decode)
for generation.

Run every SGLang decode worker with `--incremental-streaming-output`.
Do not mix flag values within a pool. At startup, `sgl-router` reads the
setting once from one decode worker and applies it to every stream. A
different value on another worker causes streamed text to be lost or
repeated. With the flag off on all workers, each frame repeats all earlier
text, so streamed bytes grow quadratically with output length.

The gateway must route `/model_info`, `/server_info`, and `/health_generate`
to an HTTP decode worker. The worker must return a nonempty `served_model_name`
in `/model_info` and a boolean `incremental_streaming_output` in `/server_info`.

**Media URLs.** Requests containing recognized media parts enter the
coordinator pipeline directly. Configure `replace-media-urls` before `render`
to validate media and inline remote URLs.

**Cancellation.** `POST /abort_request` cancels only matching callbacks
already registered with the coordinator. An abort that arrives while the
`POST /generate` body is still uploading returns HTTP 200 without affecting
that request. To cancel the upload, the frontend must close the callback
connection.

### Loopback callback join

With `engine: sglang`, the coordinator sends each request to the frontend with
a unique correlation ID in `x-request-id`, and logs it as `correlationID` next
to the client request ID. `sgl-router` forwards `x-request-id` unchanged on
`POST /generate`, so the callback joins the client request with that ID. One
client request can have several callbacks, for example when `sgl-router`
retries on another worker. For a joined callback:

- The client headers and request ID replace the callback headers on worker
  calls. `rid` keeps the value the frontend set.
- `x-data-parallel-rank` comes from the callback, not from the client. As on
  other requests, it is dropped unless `server.body_fields_sanitization_policy`
  is `trustCaller`.
- The mode header of the [`async-broker` step](coordinator_async_broker.md) is
  dropped, so the step does not apply to text requests that go through the
  frontend. They are served synchronously, without its quota classification.
- The callback span is a child of the client request span.
- Worker calls are cancelled when the client request ends.

The client response carries the client request ID in the `x-request-id` header.
Response bodies are not rewritten.

A `POST /generate` callback with a missing or unknown correlation ID is
answered with HTTP 403 before any EPP or worker call, and increments
`llm_d_coordinator_callback_unmatched_total`.

### Loopback in-flight limit

`server.loopback.max_inflight` bounds the text requests that the frontend
renders at once. The default, `0`, sets no limit. A request takes a render slot
before the coordinator forwards it, and `llm_d_coordinator_render_inflight`
counts the slots in use. A request that finds no free slot is not queued: it is
answered with HTTP 503 and `Retry-After: 1`. Requests that do not go through
the frontend take no slot.

- `engine: sglang`: the slot is released when the first callback joins the
  request, or when the request ends.
- `engine: vllm`: the slot is released when the request ends, because callbacks
  are not joined. The limit covers generation time, so set it to the number of
  concurrent text requests that one coordinator pod serves.

### Pod-local vLLM frontend

With `server.loopback.engine: vllm`, `pipeline.worker_protocol: grpc`, and at
least one entry in `pipeline.steps`,
the coordinator validates and sanitizes text requests to `/v1/chat/completions`,
`/v1/completions`, `/v1/responses` and `/v1/messages` before forwarding them
to the [vLLM Rust frontend](../config/manifests/vllm/patch-vllm-frontend.yaml)
at `frontend_addr`. The frontend tokenizes the prompt
and formats the HTTP response. Media requests, token-array completions,
`/inference/v1/generate` and native gRPC requests enter the pipeline directly.

#### Media requests through the vLLM frontend

`server.loopback.forward_media` lists the media modalities whose requests also
go through the frontend. Only `image` is supported, and only with
`server.loopback.engine: vllm`. A request goes through the frontend when all of
its media parts are images; a request with video or audio, alone or mixed with
images, enters the pipeline directly. `pipeline.steps` must contain a
`replace-media-urls` step: the coordinator runs it, with its parameters, on the
request before forwarding. It downloads every media URL in the request, under
`allowed_domains`, the private-address block, the MIME allowlists, the size
limits and `download_timeout`, and forwards the body with each URL replaced by a
data URI. The frontend and the workers then fetch no external URL. The step
fetches a URL once for each part that names it. A forwarded media request takes
its [`max_inflight`](#loopback-in-flight-limit) slot after its media is
fetched, so `max_inflight` bounds frontend work only.

Media that fails these checks, or a 4xx from the media host, is answered with
HTTP 400 before the frontend sees the request. A 5xx from the media host, a
timeout or a transport failure is answered with HTTP 502, as on the direct
pipeline. The error message echoes neither the URL nor the media host's
response. `llm_d_coordinator_request_error_total` counts the failure under
`bad_request`, `upstream_4xx`, `upstream_5xx` or `upstream_transport`, and the
step is observed in `llm_d_coordinator_step_duration_seconds` and
`llm_d_coordinator_step_errors_total` under `step="replace-media-urls"`.

The default, an empty list, keeps media requests on the direct pipeline. Set
it only with a frontend build that accepts images
([vllm#73098](https://github.com/vllm-project/vllm/pull/73098)). The frontend
sends each image on the generation callback as `MediaItem.expanded` (raw
bytes, placeholder range and `mm_hash`), and the callback runs the configured
`pipeline.steps`. `encode` receives those images unchanged. When the EC
connector covers every image, the EC consumer (`prefill`, or `decode` without
`prefill`) receives the encoder's metadata-only media and no image bytes; when
it covers only some, the consumer receives every image. After `prefill`,
`decode` receives metadata-only media only with `kv-nixl` remote blocks that
leave the last prompt token outside the images. EPP prefix scoring does not
hash expanded images
([#3988](https://github.com/llm-d/llm-d-router/issues/3988) item 8).

```yaml
server:
  loopback:
    engine: vllm
    frontend_addr: "127.0.0.1:8000"
    callback_addr: "127.0.0.1:8081"
    forward_media: [image]
pipeline:
  worker_protocol: grpc
  steps:
    - type: replace-media-urls
      params:
        download_timeout: 10s
        allowed_domains: [images.example.com]
        max_image_download_size: 10
    - type: decode
```

Remote generation requires [vLLM v0.35.0](https://github.com/vllm-project/vllm/pull/70224)
or later. `/v1/messages` requires a frontend build that includes
[vllm#64998](https://github.com/vllm-project/vllm/pull/64998).

`gateway.timeout` (60s by default) also limits how long the coordinator waits
for frontend response headers. For non-streaming requests, this includes
generation time.

Both addresses use distinct ports on `127.0.0.1`. Set the frontend's
`--remote-generation-url` to `http://<callback_addr>`. This private listener
runs `vllm.Inference/Generate` and `GenerateStream` through the pipeline.
Only the public request contributes to request metrics.

The coordinator does not associate the callback with the original HTTP
request, because `GrpcLlm` does not send `x-request-id`. Callers cannot rely on
the client request ID, fairness and priority headers, or trace context reaching
the worker. See
[#4829](https://github.com/llm-d/llm-d-router/issues/4829).

The gateway must route both methods to the workers over HTTP/2 gRPC.
Point the `InferencePool` at the workers' gRPC listener. For prefix-aware
scheduling, the EPP needs `vllminference-parser` to extract token IDs from
generation requests. Allowlisting the methods alone permits passthrough
without parsing the payload.

The coordinator's `/readyz` calls the frontend's `/health_generate` and returns
503 unless it answers 200 within 1 second. `/healthz` does not check the
frontend. `/health_generate` watches `vllm.Inference` through gRPC
`Health/Watch`. The callback stays available until public requests finish
draining.

## Request lifecycle

1. [pkg/coordinator/server/handlers.go](../pkg/coordinator/server/handlers.go) reads and size-limits the body,
   parses it into a `map[string]any`, extracts `model` and `stream`, assigns or reuses
   the request ID, and constructs a `RequestContext`. Malformed input is rejected before
   the pipeline runs: an unreadable body or invalid JSON returns `400 Bad Request`, and a
   body exceeding `server.max_request_body_size` (default 64 MB) returns `413 Request Entity Too Large`.
2. The server calls `pipeline.Execute(ctx, reqCtx)`.
3. [pkg/coordinator/pipeline/pipeline.go](../pkg/coordinator/pipeline/pipeline.go) runs each step in order. A
   step returning an error aborts the request, and the server maps the error to a
   client status (`classifyPipelineError`):
   - a step error wrapping `ErrBadRequest` (invalid client input) returns `400 Bad Request`;
   - an `UpstreamError` carrying a `4xx` from an upstream service (render or a worker via
     the Gateway) is forwarded with that same `4xx`, since the request was the root cause;
   - an `UpstreamError` carrying `503` (a service or worker did not take the request, a
     gRPC worker answered `UNAVAILABLE`, or an HTTP `prefill` leg with `kv-nixl` finished as
     `abort` without a KV handoff; see [Step re-runs](#step-re-runs)), and a step error
     wrapping `ErrServiceUnavailable` (the `render` step could not connect to the render
     service), return `503 Service Unavailable` with a message that names the step's service;
   - any other error, including any other upstream `5xx`, returns `502 Bad Gateway`.

   A client disconnect is logged at verbosity `VERBOSE`, not as an error.

   Upstream response bodies are logged server-side only and never returned to the client.
   A step returning `ErrPipelineDone` instead stops the pipeline and reports success, used
   by `conditional-decode` when the decode worker serves the request directly. A step that
   answers the client with an error status itself returns a `ResponseWrittenError`: the
   pipeline and server record it under the `error_code` of its `Cause`, and the server
   writes nothing further (used by `async-broker`).
4. The final `decode` step proxies the worker response straight back to the client
   through `RequestContext.ResponseWriter`, passing both a streaming SSE response and a
   non-streaming (buffered JSON) response through unchanged. The worker decides which
   based on the request's `stream` flag.

### RequestContext

[pkg/coordinator/pipeline/context.go](../pkg/coordinator/pipeline/context.go) defines the per-request state that
steps read and mutate. The load-bearing fields:

| Field | Set by | Used by |
| :---- | :---- | :---- |
| `Body` | server (parsed JSON) | every step; mutated in place as the request is enriched |
| `OriginalPath`, `OriginalHeaders`, `OriginalBody` | server | format detection, header forwarding |
| `Model`, `Stream` | server | request construction, response handling |
| `RevisionDecisionID` | pipeline | EPP revision coordination across parallel and sequential phase requests |
| `TokenIDs` | `render` | `conditional-decode`, `encode`, `prefill`, `decode` |
| `MultimodalEntries` | `replace-media-urls` (seeded), `render` (enriched) | `encode`, `prefill`, `decode` |
| `ECTransferParams` | `encode` (via the EC connector) | `prefill`, `decode` (when no prefill step runs) |
| `KVTransferParams` | `prefill` (via the KV connector) | `decode` |
| `PrefillCachedTokens` | `prefill` (from the prefill response `usage` block) | `decode` |
| Downstream headers | `render`, `encode`, and `prefill` responses | later upstream requests |
| `ResponseWriter` | server | `conditional-decode`, `decode` |

`RequestContext.ForwardedHeaders()` returns the inbound headers with hop-by-hop headers,
`Host`, `Content-Length`, `Content-Type`, and `Accept-Encoding` removed, normalized to
lowercase. Steps use it as the base header set, then stamp the request ID and
`x-llm-d-epp-profile`. The
pipeline generates a coordinator-owned `x-llm-d-revision-decision-id` for every
request. Client-provided values of the coordinator-owned headers are discarded: EPP
routes on `x-llm-d-epp-profile`, `x-llm-d-revision-decision-id`,
`x-llm-d-peer-topology`, `x-llm-d-mm-placeholder-spans`, and `x-llm-d-pin-host-port`
(see [endpoint-pin-screener](../pkg/epp/framework/plugins/requesthandling/screener/endpointpin/README.md)),
and can answer `Prefer: if-available`, the `conditional-decode` step's signal, without
forwarding the request on any leg. The same headers are removed from the upstream response before it
reaches the client. Both apply on the pipeline and on the passthrough.
The inference routes parse the body and drop client copies of router-owned fields.
The coordinator drops a client-provided `kv_transfer_params` or `ec_transfer_params` on
every inference route, and the top-level `bootstrap_host`, `bootstrap_port`,
`bootstrap_room`, `routed_dp_rank`, `data_parallel_rank`, and `disagg_prefill_dp_rank`
that an SGLang decode worker reads. The fields name the pod a model
server pulls KV blocks or encoder outputs from, and `p2p-source-producer` treats a request
that carries `remote_prefiller` as a decode request.
A vLLM worker reads `kv_transfer_params`, `ec_transfer_params`, and
`kv_cache_report_mode` from `vllm_xargs`, `sampling_params.extra_args`, and
`sampling_params.vllm_xargs`, so the coordinator drops those copies too.
On native `vllm.Inference` gRPC routes, the coordinator also drops client-supplied
`kv_hints` alongside `kv.kv_transfer_params`, `kv.ec_transfer_params`,
`kv.kv_transfer_params_json`, and `kv.ec_transfer_params_json`.
On the text routes (`/v1/chat/completions`, string `/v1/completions`, `/v1/messages`,
`/v1/responses`) the coordinator also drops `prompt_token_ids`,
`prompt_render_fingerprint`, `render_fingerprint`, and `input_ids`, because a worker uses
client token IDs in place of the chat template.
With `server.body_fields_sanitization_policy: reject`, a text request that carries one of
these fields gets HTTP 400 (the default is `strip`). Setting `trustCaller` preserves
caller-supplied fields when a trusted ingress sits in front of the coordinator. The token
routes keep client token IDs under `strip` and `reject`.

The coordinator strips `x-data-parallel-rank` from HTTP inference and passthrough
requests under `strip` and `reject`. It preserves the header under `trustCaller`.
This policy leaves gRPC rank metadata unchanged.

Under `strip` and `reject`, the passthrough forwards the body verbatim and sets
`x-llm-d-unsanitized-body: true`. That header instructs EPP to sanitize passthrough
requests even when EPP sets `requestHandler.bodyFieldsSanitizationPolicy: trustCaller`,
and EPP removes the header before forwarding to the worker.
[Caller fields](#caller-fields) describes the EPP setting for pipeline calls.
A model server serves admin RPCs on its generation port (`vllm.Control`, and `Abort` on
`sglang.api.v1.SglangService`). The passthrough treats a request as gRPC when it carries a
gRPC `content-type`, or `te: trailers` on a `/package.Service/Method` path suffix. It forwards a
gRPC call only for a health check (`/grpc.health.v1.Health/Check`,
`/grpc.health.v1.Health/Watch`, `/sglang.api.v1.SglangService/HealthCheck`,
`/vllm.grpc.engine.VllmEngine/HealthCheck`) or a method in `server.grpc_allowed_methods`,
and answers every other gRPC method with `PERMISSION_DENIED`. Passthrough traffic routes
through the gateway to the EPP, so each method in `server.grpc_allowed_methods` must also
appear in `requestHandler.grpcAllowedMethods` on the EPP unless an EPP parser claims it.

The pipeline can allowlist response headers with `forward_response_headers`;
values returned by any response-producing step are stored on the request context
for later requests. A fan-out step selects the most frequent value for each
configured header independently. Configured names are reserved for this relay,
so client-provided values are not sent upstream.

### x-llm-d-epp-profile routing

Every coordinator-to-worker call carries an `x-llm-d-epp-profile` header (`encode`, `prefill`, or
`decode`) so the EPP can run the matching scheduling profile and pick the correct pod. The constants live in
[pkg/coordinator/gateway/paths.go](../pkg/coordinator/gateway/paths.go). For encode and prefill, the request
path is either the client's original API path or the internal `/inference/v1/generate` path, depending on
`worker_format` (see [Configuring the pipeline](#configuring-the-pipeline)). Decode and conditional-decode
always forward on the client's original path regardless of that setting. Other
paths can be added later as new protocols are supported.

## EPP integration

The Endpoint Picker (EPP) selects the concrete vLLM pod for a request through the GAIE
[endpoint picker protocol](https://github.com/kubernetes-sigs/gateway-api-inference-extension/tree/main/docs/proposals/004-endpoint-picker-protocol). The coordinator never addresses pods directly: it sends each
phase call to the configured gateway, and the EPP picks the pod for that phase.

### Caller fields

The coordinator writes `kv_transfer_params` into the prefill and decode requests that it
sends through the gateway, and `ec_transfer_params` for a multimodal request. On gRPC
workers it writes the same data as `kv.kv_transfer_params` and `kv.ec_transfer_params`
on `vllm.Inference`, and as `bootstrap_host`, `bootstrap_port`, `bootstrap_room`,
`routed_dp_rank`, and `disagg_prefill_dp_rank` on `sglang.api.v1`. With
`forward_prompt_token_ids`, a request also carries
`kv_transfer_params.prompt_token_ids`. By default, an EPP treats each caller as
an external client and drops these fields (along with `kv.kv_transfer_params_json`,
`kv.ec_transfer_params_json`, and `kv_hints` on `vllm.Inference`).

Configure a shared HMAC-SHA256 secret on both components so the EPP preserves
Coordinator-written fields while continuing to sanitize direct client requests
and passthrough traffic.

On the Coordinator, set `gateway.auth_secret_file` (or `gateway.auth_secret_env`):

```yaml
gateway:
  auth_secret_file: /etc/llm-d/caller-auth/secret
```

On the EPP, set `requestHandler.trustedCallerAuth` to read the same secret:

```yaml
requestHandler:
  bodyFieldsSanitizationPolicy: strip
  trustedCallerAuth:
    secretFile: /etc/llm-d/caller-auth/secret
    # maxClockSkew: 60s
```

The Coordinator signs HTTP pipeline phase calls and transfer-bearing gRPC legs
(`prefill` and `decode`) with `x-llm-d-trusted-caller-auth`. The signature covers
the timestamp, `x-llm-d-epp-profile`, and the SHA-256 digest of the wire body.
Passthrough requests, gRPC `encode` legs, and gRPC `conditional-decode` probes
omit the body-fields signature. The EPP verifies that signature only when
router-owned fields appear in the body and removes the header before forwarding
upstream. Because the EPP strips `x-llm-d-trusted-caller-auth` on egress, a
downstream cluster EPP in a Coordinator to hub EPP to cluster EPP topology
cannot verify the Coordinator signature. The EPP verifies HTTP, Vertex AI, and
native gRPC (`vllm.Inference`, `sglang.api.v1`) routes.

Use printable keys of at least 32 bytes, for example from
`openssl rand -base64 32` or `openssl rand -hex 32`. Do not use raw random bytes,
because both components split the secret on newlines and trim whitespace on each
line.

Both components read the secret once at startup. They accept newline-separated
keys: the first line signs, and each line verifies. To rotate a key without
downtime, run these steps in order and wait for each rollout to become ready
before the next Secret edit:

1. Append the new key as the second line, then roll out the EPPs.
2. Move the new key to the first line, then roll out the Coordinators.
3. Remove the old key, then roll out the EPPs.

When only the Coordinator can send requests to the gateway or standalone proxy
in front of this EPP, set `requestHandler.bodyFieldsSanitizationPolicy` to
`trustCaller`. This mode needs no shared secret:

```yaml
requestHandler:
  bodyFieldsSanitizationPolicy: trustCaller
```

With a built-in config of the Helm charts, the chart value
`router.epp.bodyFieldsSanitizationPolicy: trustCaller` writes this setting.

Without `trustedCallerAuth` or `trustCaller`, the EPP drops or rejects the fields
before the request reaches the worker and logs a one-time warning per distinct
failure reason on Coordinator-profile transfer drops. When `trustedCallerAuth`
is configured, `llm_d_epp_trusted_caller_auth_failures_total` counts each failed
verification by `check` and `reason`. `check` is `body_fields` for
`x-llm-d-trusted-caller-auth` and `routing_headers` for
`x-llm-d-trusted-routing-auth`. `reason` is `missing`, `malformed`, `expired`,
or `invalid`.
Passthrough requests carry `x-llm-d-unsanitized-body: true`, so the EPP
sanitizes them under both modes.

### Rollout revision proofs

When a phase relays values captured through `pipeline.forward_response_headers`
and Coordinator signing is configured, the Coordinator sends
`x-llm-d-trusted-routing-auth`. The proof covers the forwarded header names and
values, the request profile, and the SHA-256 digest of the wire body. An unsigned
gRPC leg, such as encode or a conditional-decode probe, still hashes its entire
wire body when it attaches a routing proof. It continues to omit the
body-fields signature.

The proof also covers `x-llm-d-mm-placeholder-spans`, which the Coordinator sets on
`content_parts` requests
([Communication](communication.md#stage-4-encode-fan-out-one-per-media-entry)). The
EPP keeps that header under the same conditions as the revision pin.

On shared ingress, the EPP preserves the rollout revision pin only when
`requestHandler.trustedCallerAuth` verifies a proof covering the configured
revision header and value. Under `strip` and `reject`, a missing verifier or
missing or invalid proof makes the Director drop the revision header and leave
revision selection to the screener. For a dedicated ingress that external
clients cannot reach, `trustCaller` preserves the revision pin without a proof.
The Director strips the pin from requests marked as unsanitized passthrough in
either mode.

Upgrade the Coordinator first to preserve pins during the rollout. Older EPPs
continue to use the forwarded revision header and can also pass the new proof
metadata through to workers if the downstream path leaves the proof header
intact. The upgraded EPP strips that proof before forwarding upstream,
including when it acts as a hub for another EPP.

If the EPP upgrades first, it drops pins from older Coordinators on shared
ingress until the Coordinators send valid proofs. This can leave prefill and
decode on different revisions. For a rollback, roll back the EPPs that receive
phase calls first, then the Coordinators. During that interval, older EPPs can
again forward proof metadata to workers.

### Per-phase scheduling profiles

One EPP instance and one InferencePool cover all three worker roles (encode, prefill,
decode); the pods differ only by their `llm-d.ai/role` label. The Gateway routes every
coordinator-to-worker call to that EPP, which runs the scheduling profile named by the
call's `x-llm-d-epp-profile` header (see [x-llm-d-epp-profile routing](#x-llm-d-epp-profile-routing)) via the
`header-profile-handler` plugin. The coordinator drives the cascade across phases;
each EPP call is single-phase scheduling.

| Phase | Scheduling profile | Role |
| :---- | :---- | :---- |
| `decode` | `decode` | Selects a decode pod. Also evaluates whether the request needs disaggregation (encode and/or prefill). |
| `prefill` | `prefill` | Selects a prefill pod. |
| `encode` | `encode` | Load-balances across encoder pods. |

Each profile filters the shared pod pool down to its own role with a role
filter (`encode-filter`/`prefill-filter`/`decode-filter`), the same
`schedulingProfiles`/role-filter pattern used in
[test/e2e/artifacts/config/sim-e-p-d-epp-config.yaml](../test/e2e/artifacts/config/sim-e-p-d-epp-config.yaml).
That file targets the sidecar model, though, so it picks profiles via
`disagg-profile-handler` deciders rather than the `x-llm-d-epp-profile` header; header-based
selection swaps in `header-profile-handler` for that one plugin.

This is an alternative to the sidecar-based orchestration in llm-d-router; see
[Coordinator vs. the llm-d-router sidecar model](#coordinator-vs-the-llm-d-router-sidecar-model)
for the comparison.

### Cross-phase scheduling headers

An EPP plugin can stamp scheduling metadata from a selected endpoint onto its
response. The coordinator forwards `x-llm-d-disagg-revision` by default. Set
`forward_response_headers` to replace that default and carry selected headers
through every later phase:

```yaml
pipeline:
  forward_response_headers:
    - x-llm-d-disagg-revision
    - x-disagg-slice
```

Only listed response headers are carried, and client-provided values for those
names are discarded. Encode requests run in parallel. After the fan-out completes,
each response contributes its first value for each configured header. The most
frequent value is forwarded to later phases; missing values are ignored, and ties
use the value from the lowest encode index. This lets prefill prefer the slice that
handled the largest number of encoded items. A later single-response phase can
replace the carried value, so decode can prefer the prefill slice.

Aggregation happens after the fan-out and cannot constrain sibling encode requests.
Strict constraints shared by those requests, such as revision selection, require
coordination before the fan-out begins.

### Revision coordination

The coordinator sends the same revision decision ID to every phase. A
revision-aware EPP plugin can use an atomic cross-replica operation to choose
one revision for parallel encode requests and reuse it for prefill and decode.
The decision ID is independent of `x-request-id`, so a client cannot pin a
revision by supplying a request ID. The default response-header forwarding then
carries the selected `x-llm-d-disagg-revision` to later phases as a strict
constraint.

### Decode disaggregation deciders

The `decode` profile runs a scheduling cycle that, in addition to picking a decode pod,
decides whether the request can be served by decode alone or needs earlier phases. The
decision is made by decider plugins (EPP-side configuration):

| Decider | Stage | Logic |
| :---- | :---- | :---- |
| `always-disagg-multimodal-decider` | Encode | Disaggregate to encode if the request contains any `image_url`, `video_url`, or `input_audio` content block. |
| `always-disagg-pd-decider` | Prefill | Always disaggregate prefill from decode. |
| `prefix-based-pd-decider` | Prefill | Disaggregate prefill when `(inputTokens - hitPrefixTokens) >= nonCachedTokens`. `nonCachedTokens = 0` disables it. |

The order matters: the prefill deciders inspect the chosen decode endpoint, so the decode
pod is selected first. The encode pod is selected last, when the pod that reads its
output is known.

### Conditional decode handshake

The coordinator's `conditional-decode` step is the implemented mechanism for the "can
decode serve this directly" question. The step sends the decode request with the HTTP
`Prefer: if-available` header:

- The decode worker serves the request directly when the router's gate allows it, for
  example because the prompt is cached or too short to disaggregate; the worker computes
  any missing prefill itself. The response (SSE or JSON) is streamed back to the client
  and the pipeline stops.
- Otherwise the router answers `204 No Content` and forwards nothing. The coordinator
  treats the 204 as a cache miss, swallows it, and continues the pipeline to encode,
  prefill, and decode.

The coordinator captures the 204 response headers listed in `forward_response_headers`
and sends them on the later phases, as it does for encode and prefill responses.

The 204 is answered router-side by the `prefix-based-pd-decider` plugin's conditional-decode
gate when configured. The router does not count it as an error: the request ends with
`outcome="deferred"`, `reason="cache_miss"` in `llm_d_epp_request_outcome_total`, stays out of
`llm_d_epp_request_error_total`, and its span status is not set to Error.

When no gate plugin is configured, the router returns `412 Precondition Failed` for any
`Prefer: if-available` request and counts it as an error, because the configuration is
wrong. The coordinator also treats that 412 as a cache miss, so the request runs the full
pipeline instead of a silent forward, and it logs a warning for each such probe. See
[disaggregation.md](disaggregation.md#prefix-based-pd-decider) for configuration.

**Upgrade the coordinator before the router.** A coordinator whose `conditional-decode`
step accepts only 412 as a cache miss handles the 204 as a served response: it returns an
empty response to the client and does not run the full pipeline. Coordinator releases up
to and including v1.1.0 accept only 412.

`conditional-decode` is not supported with `kv-sglang`. The step sends the decode
request without bootstrap fields, and an SGLang decode server rejects such a request
with HTTP 400 instead of serving it. When the router forwards the request (the gate
does not answer 204), the client gets that error. The coordinator does not reject the
combination at startup. When `kv_connector` is `kv-sglang`, leave the step out and keep
the `prefill` step. Every request then runs remote prefill and a KV transfer, including
short or already-cached prompts.

On `POST /sglang.api.v1.SglangService/Generate`, `conditional-decode` does nothing and
the pipeline continues to the next step. A pipeline that includes the step for HTTP
requests therefore runs `prefill` and `decode` on every gRPC Generate request. The
`render`, `replace-media-urls`, `encode`, and `async-broker` steps also do nothing on this path.

On `POST /vllm.Inference/Generate` and `POST /vllm.Inference/GenerateStream`, the
coordinator runs `conditional-decode`, `encode`, `prefill`, and `decode` in sequence
over HTTP/2 gRPC. `encode` and `prefill` call the worker's unary `Generate`.
`conditional-decode` and `decode` call `GenerateStream` for streaming clients. For a
client that asks for one response, they call `Generate`, unless the pipeline sets
`force_stream`: then they call `GenerateStream` and merge the stream frames into one
`GenerateResponse` before replying. The merge reserves bytes from
`force_stream_buffer_size`, sized from `max_new_tokens` and `num_sequences` and capped by
`force_stream_max_request_size`; a request that does not fit, or whose response options
ask for prompt token ids, logprobs, or candidates, calls `Generate`. A merge that outgrows
its reservation fails the request. On `conditional-decode`, the coordinator sends `Prefer: if-available`
to decode. The router's cache-miss answer (HTTP 204, or 412 without a gate plugin) reaches a
gRPC request as the gRPC status `FAILED_PRECONDITION`. The coordinator treats that status,
or a bare HTTP cache-miss status (see
[communication.md](communication.md#response-handling)), as a deferral. On a
deferral, the pipeline continues through `encode`, `prefill`, and `decode`. The `encode`
step runs only when the request carries `media` items. The `render`,
`replace-media-urls`, and `async-broker` steps do nothing on native `vllm.Inference`
gRPC paths.

### KV and EC transfer protocols

Because the coordinator builds the prefill and decode request bodies itself, it must
emit the `kv_transfer_params` / `ec_transfer_params` shape the vLLM pods expect. That
shape is owned by the configured connectors ([pkg/coordinator/connectors/](../pkg/coordinator/connectors/)),
selected deployment-wide and required to match the connector configured on the pods.

KV connector protocols ([pkg/coordinator/connectors/kv/](../pkg/coordinator/connectors/kv/)):

| Connector | llm-d-router sidecar equivalent | Protocol |
| :---- | :---- | :---- |
| `kv-nixl` | `nixlv2` | NIXL P2P RDMA: prefill stores KV for remote decode; decode pulls it via `remote_engine_id` / `remote_block_ids` / `remote_host` / `remote_port`. |
| `kv-sglang` | `sglang` | SGLang bootstrap: `bootstrap_host`, `bootstrap_port`, `bootstrap_room`, and optional `disagg_prefill_dp_rank`. |
| `kv-shared-storage` | `shared-storage` | Shared filesystem / object store: prefill writes KV, decode reads it; no transfer descriptor on the wire. |
| `kv-offloading` | `offloading` | vLLM `OffloadingConnector` P2P tier: prefill stores KV in its P2P tier under `remote_decoder.kv_request_id`; decode pulls it with `remote_prefiller` (`kv_request_id`, `remote_host`, `remote_port`). |
| `kv-none` | none | No KV transfer, for non-disaggregated deployments such as `steps: [render, decode]`: decode sends `do_remote_decode: false` and `do_remote_prefill: false`, plus `prompt_token_ids` when `forward_prompt_token_ids` is set. |

The `kv-sglang` `bootstrap_port` advertised to prefill pods is set by
`pipeline.kv_connector_params.bootstrap_port`, an optionally quoted integer in 1-65535. Any other value or
an unknown key under `kv_connector_params` fails startup. The other connectors take no
parameters and fail startup on a non-empty `kv_connector_params` (an empty or null map is
accepted). It is a pipeline setting, one port per pipeline: a step that sets
`kv_connector_params` in its `params` fails startup, and a step that overrides
`kv_connector` builds its connector without the pipeline's params. When the key is unset, the
`SGLANG_BOOTSTRAP_PORT` environment variable is read when the pipeline is built; a
non-integer value there is rejected in favor of the default 8998 and logged at error
level. Under `SGLANG_RUST_SERVER=1`, SGLang serves the KV bootstrap registry on its API
HTTP port instead of 8998, so set `bootstrap_port` (or `SGLANG_BOOTSTRAP_PORT`) to
match `--port`.

On `POST /sglang.api.v1.SglangService/Generate`, `GenerateResponse` carries no bootstrap
host field, so the prefill EPP reports the prefill pod on the prefill response instead.
Configure the prefill EPP with `header-profile-handler` and set `reportPrefillEndpoint:
true`, and `prefillProfileName` when the prefill profile is not named `prefill`. When
that profile ran, the handler adds
`x-llm-d-prefiller-host-port` to the response with the endpoint the proxy reports it
served, or the picked endpoint when the proxy reports none. The EPP `ext_proc` filter
needs `response_header_mode: SEND`. This needs no gateway route rule and works on any
gateway that runs the EPP, including Gateway API `HTTPRoute` deployments. A role-scoped
prefill EPP that runs one profile can use `header-profile-handler` too: with a single
configured profile it runs that profile for every request.

```yaml
plugins:
- type: header-profile-handler
  parameters:
    reportPrefillEndpoint: true
```

For multi-rank SGLang prefill pools (port-per-rank on `sglang-server`), set
`SGLANG_DISAGGREGATION_FORCE_QUERY_PREFILL_DP_RANK=1` on SGLang prefill pods. That setting
makes each prefill rank register its `bootstrap_room` on the bootstrap server instead of
rejecting requests whose room does not match `bootstrap_room % dp_size`. The coordinator
sets `bootstrap_host` to `127.0.0.1` on the prefill leg so SGLang accepts the disaggregated
request and reaches its local bootstrap server on single-node IPv4 pods, then sets the
real prefill pod IP on decode from `x-llm-d-prefiller-host-port`. Set
`reportPrefillRank: true` on `header-profile-handler` so the prefill EPP echoes
`x-llm-d-prefiller-data-parallel-rank`. The coordinator forwards that rank as
`disagg_prefill_dp_rank` on the decode request so decode skips the bootstrap lookup.

The `prefill` step reads the header, strips it from client responses, and fails the
request before decode is sent when a prefill response omits it. See the
[header-profile-handler README](../pkg/epp/framework/plugins/scheduling/profilehandler/headerprofile/README.md#reporting-the-prefill-pod-to-the-coordinator).
The SGLang worker must send its response headers before its first frame, so that
prefill headers arrive before decode starts. The `sglang-server` gRPC server does this
for both `stream: true` and `stream: false`: `Generate` returns its response stream once
the request is admitted, and a `stream: false` request is a one-frame stream. This
differs from HTTP `/generate`, where a non-streaming response sends its headers with the
body after generation.

`kv-offloading` has no setting of its own. The prefill EPP computes every P2P tier port:
its `p2p-source-producer` sets the prefill pod's P2P tier address on the
`x-llm-d-kv-cache-prefill-p2p-host-port` request header, and its
`request-header-copy-handler` copies it onto the prefill response, which needs
`response_header_mode: SEND` on the EPP `ext_proc` filter. The `prefill` step reads it,
and the decode request names the prefill pod with it. A prefill response without the
header, or with a value that is not a `host:port` with a TCP port, fails the request
before decode is sent.

`p2p-source-producer` writes the prefill pod's P2P address only when the prefill profile
name it resolves (its `prefillProfileName` parameter, else the name in the scheduling
result, else `prefill`) names the profile the prefill EPP ran,
which `header-profile-handler` picks from `x-llm-d-epp-profile: prefill`. See
[Prefill profile name](../pkg/epp/framework/plugins/requesthandling/dataproducer/p2psource/README.md#prefill-profile-name).

A cached-prefix pull from a third pod is written by the same EPP plugin into
the prefill request body, so the coordinator never handles it; on a decode request it
writes nothing next to `remote_prefiller`. A pipeline without a `prefill` step sends an
empty `kv_transfer_params`, which the plugin may fill with a cached-prefix source on the
decode request. See the
[plugin README](../pkg/epp/framework/plugins/requesthandling/dataproducer/p2psource/README.md)
and the [header copy README](../pkg/epp/framework/plugins/requesthandling/responsereceived/headercopy/README.md).

EC connector protocols ([pkg/coordinator/connectors/ec/](../pkg/coordinator/connectors/ec/)) ship encoder
embeddings from encode pods to the prefill pod (or decode pod when no prefill step runs):

| Connector | llm-d-router sidecar equivalent | Protocol |
| :---- | :---- | :---- |
| `ec-nixl` | `ec-nixl` | Encoder registers embeddings in NIXL-mapped memory and returns a per-`mm_hash` descriptor (`peer_host`, `peer_port`, `size_bytes`, `nixl_agent_metadata_b64`); the coordinator merges these and forwards them as `ec_transfer_params` on the prefill request, or on the decode request when no prefill step runs. |
| `ec-shared-storage` | `ec-example` | Encoder writes embeddings to shared storage keyed by `mm_hash`; the prefill pod reads them back; no descriptor on the wire. |

The KV and EC selections are independent. The exact request and response bodies for each
phase and format are in [communication.md](communication.md).

On `vllm.Inference` gRPC legs, the coordinator supports `kv-nixl`, `kv-shared-storage`,
`kv-offloading`, `ec-nixl`, and `ec-shared-storage`. Wire helpers in
[pkg/common/grpc/vllm/vllmwire](../pkg/common/grpc/vllm/vllmwire) drop client
`kv_transfer_params` and `ec_transfer_params` and preserve `cache_salt` and
`bypass_prefix_cache`. Both `encode` and `prefill` call unary `Generate` with
`max_new_tokens=1` and `min_new_tokens=0` and read transfer descriptors from
`FinishInfo`. When prefill reports cached tokens, the coordinator overwrites
`FinishInfo.num_cached_tokens` on the terminal decode frame.

`encode` receives the client prompt and full media and requests the prepared
prompt: expanded `PromptInfo.token_ids` and `PromptInfo.media` with CPU-only
kwargs. When the encoder returns both, `prefill` and `decode` receive them
without `media_io_kwargs`, except as listed below. Otherwise they receive the
client prompt and full media. Each fallback logs at `V(DEFAULT)`.

- The leg that loads the encoder cache (`prefill`, or `decode` without
  prefill) falls back with `ec-nixl` when a media item has no descriptor under
  its `features.identifier`, and still sends the descriptors it has.
- After prefill, `decode` loads KV and never receives `ec_transfer_params`.
  With `kv-shared-storage` and `kv-offloading`, which transfer whole blocks
  only and leave the prompt tail for decode to compute, it receives the client
  prompt and full media. With `kv-nixl`, whose remote blocks cover the whole
  prompt, it receives the prepared prompt and falls back when prefill returns
  no `remote_block_ids` or when the last prompt token, which decode
  recomputes, is a media embedding position.

Decode workers started with `--language-model-only --enable-mm-embeds` reject
full media, so every fallback above fails on them. Behind `prefill` they need
`kv-nixl`. `conditional-decode` sends full media and must not run ahead of
`encode` for such pools. The coordinator chooses the prepared prompt from the
`encode` response alone, so `prefill` and `decode` workers must run a vLLM
version at least as new as the `encode` workers; during an upgrade, upgrade
them before `encode`.

### Cross-phase metadata

State produced by one phase and consumed by a later one is carried on the
`RequestContext` (see [RequestContext](#requestcontext)):

| Produced by | Field | Consumed by |
| :---- | :---- | :---- |
| `render` | `TokenIDs`, multimodal hashes/placeholders | encode, prefill, decode (EPP uses token IDs for prefix matching) |
| `encode` | `ECTransferParams` (merged per `mm_hash`) | prefill, decode (when no prefill step runs) |
| `prefill` | `KVTransferParams` (from the response body), `PrefillCachedTokens` (from its `usage` block) | decode |

A decode worker counts the KV blocks transferred from prefill as prompt-cache hits
of its own, so the cached-token count it reports describes the handoff rather than
the prompt cache. The `decode` step substitutes the prefill worker's count into the
usage block it streams to the client, in the single JSON document or in the SSE usage
frame, so a disaggregated request reports the cache hits a single-worker request
would. The count is written to the field the route documents:
`prompt_tokens_details`, or `input_tokens_details` on the Responses routes. Where no
prefill measurement applies, the decode worker's own count reaches the client
unchanged; `PrefillCachedTokens` documents those cases. The rewriting lives in
[pkg/common/usage](../pkg/common/usage) and is shared with the routing sidecar.

## Coordinator vs. the llm-d-router sidecar model

The coordinator is an alternative to the disaggregation orchestration in
[llm-d-router](https://github.com/llm-d/llm-d-router). Both route inference through the
same Inference Gateway and the same EPP scheduling machinery; they differ in
**where disaggregation is orchestrated** and **where tokenization happens**.

### The sidecar model (llm-d-router)

In llm-d-router, orchestration lives in a **vLLM sidecar that runs only on the decode
worker**. No sidecar or coordination logic runs on the prefill or encode nodes. The flow:

1. A request reaches the Inference Gateway and the EPP runs its
   `disagg-profile-handler` plugin. In a **single scheduling cycle** it selects pods for
   every phase the request needs, in a fixed order: decode (always), then prefill (if
   the P/D decider judges it beneficial), then encode (if multimodal content is
   detected).
2. The EPP communicates the selected pods to the decode sidecar as **request headers**:
   `x-llm-d-prefiller-host-port` (the selected prefill worker) and `x-llm-d-encoder-hosts-ports` (one
   or more encode workers). The gateway then forwards the request to the decode pod.
3. The sidecar orchestrates the cascade: it dispatches multimodal content to the encode
   workers, sends a remote prefill request (`max_tokens=1`) to the prefill worker,
   collects the returned KV parameters, and finally launches the local decode, which
   reads the KV cache from the prefill pod and streams the response back.

Tokenization happens on the workers (the sidecar forwards prompts, not token IDs). The
KV connector protocol is selected on the sidecar with `--kv-connector` (`nixlv2`,
`shared-storage`, `sglang`, `mooncake`) and must match the vLLM-side `kv_connector`.

### The coordinator model

The coordinator removes the sidecar entirely and pulls orchestration out to a standalone
service in front of the Inference Gateway:

1. The client request reaches the **coordinator**.
2. The coordinator tokenizes once via the render service, then makes **one
   EPP-mediated call per phase** to the gateway, tagging each with the `x-llm-d-epp-profile` header.
   Each EPP call is single-phase scheduling, not a one-cycle selection of all phases.
3. Cross-phase state (token IDs, multimodal hashes, EC and KV transfer descriptors)
   lives on the coordinator's per-request `RequestContext`, not in headers handed to a
   sidecar. The coordinator builds the prefill and decode request bodies itself,
   emitting the `kv_transfer_params` / `ec_transfer_params` shape via its configured
   connectors.

### Side by side

| Dimension | llm-d-router (sidecar) | Coordinator |
| :---- | :---- | :---- |
| Orchestration location | vLLM sidecar on the decode pod | Standalone coordinator service in front of the Inference Gateway |
| Sidecar required | Yes (decode pod only) | No |
| Pipeline versatility | Fixed E/P/D orchestration baked into the sidecar | Configurable pipeline of independent, reorderable plugin steps; new stages added without touching existing ones |
| EPP scheduling | One cycle selects all phases (`disagg-profile-handler`) | One EPP call per phase, coordinator drives the cascade |
| vLLM pod selection | All phase pods chosen up front in one scheduling cycle | Deferred per phase: each pod is selected only when that phase's call is made, at the point its destination becomes relevant |
| Phase selection signal | EPP request headers `x-llm-d-prefiller-host-port`, `x-llm-d-encoder-hosts-ports` read by the sidecar | `x-llm-d-epp-profile` header per call; the EPP runs the matching profile and picks the pod |
| Tokenization | On the workers | Once, in the coordinator's render step; token IDs reused downstream (experimental path) |
| Cross-phase state | Held by the sidecar | Held on the coordinator `RequestContext` |

---

## Creating a new step (plugin)

A step is the unit of extension. The pipeline knows nothing about concrete steps; it
calls the `Step` interface and looks steps up by name in a registry. To add behavior,
write a step, register it under a type name, and reference that name via the `type`
field in the config.

Before writing a new step, read the closest existing one. [render.go](../pkg/coordinator/steps/render.go)
is the reference for calling a side service; [encode.go](../pkg/coordinator/steps/encode.go) is the
reference for parallel fan-out to workers; [decode.go](../pkg/coordinator/steps/decode.go) and
[conditional_decode.go](../pkg/coordinator/steps/conditional_decode.go) are the reference for
proxying a streaming response back to the client. Follow the structure and naming of
whichever is closest to your task.

### The Step contract

A step implements [pkg/coordinator/pipeline/step.go](../pkg/coordinator/pipeline/step.go):

```go
type Step interface {
    Name() string
    Execute(ctx context.Context, reqCtx *RequestContext) error
}
```

- `Name()` returns the step's type name. Use the same constant you register under.
- `Execute` does the work: it reads and mutates `reqCtx`, and returns an error to abort
  the request or `nil` to continue. Return `pipeline.ErrPipelineDone` to stop the
  pipeline early and report success (the response must already have been written to
  `reqCtx.ResponseWriter`, or the client is gone). A step that has written an error
  response itself returns a `pipeline.ResponseWrittenError` instead, so the request still
  counts as failed.
- A step that gets a retryable upstream failure can ask the pipeline to run it again.
  While `reqCtx.CanRerunStep()` is true, and before the step writes to
  `reqCtx.ResponseWriter`, it returns a `pipeline.StepRerunError`. See
  [Step re-runs](#step-re-runs).
- A response-producing step writes the client response to `reqCtx.ResponseWriter`,
  typically by proxying the upstream response with `httputil.ReverseProxy` set to
  `FlushInterval: -1`, which forwards each write immediately (SSE chunks stream through; a
  non-streaming JSON response passes through as one body). A terminal step like `decode`
  returns `nil`, since it is the last step; a non-terminal step that has fully served the
  response returns `ErrPipelineDone` to skip the remaining steps (a served
  `conditional-decode` probe). `decode` and `conditional-decode` are the reference implementations.

A step is constructed by a `StepFactory`:

```go
type StepFactory func(gwClient *gateway.Client, params map[string]any) (Step, error)
```

`gwClient` is the shared gateway HTTP client; a step that does not call the gateway
ignores it. `params` is the `params:` block from the step's config entry. The factory
validates and typed-extracts the parameters it needs and returns the constructed step, or
an error that aborts startup. It rejects a key that it does not read, so that a misspelled
key does not leave its setting on the default without notice.

### Steps over five points

1. Pick a type name and declare it as a constant.
2. Register the factory in `init()`.
3. Implement the constructor (`StepFactory`): take `gwClient` and `params`, validate,
   build the step. If the step does not connect to the gateway, take `gwClient` as `_`
   and ignore it.
4. Implement `Name()` and `Execute()`.
5. If the step needs the gateway client, keep the `gwClient` the factory receives
   (see [Dependency injection](#dependency-injection)).

### Example

```go
package steps

import (
    "context"
    "fmt"

    "github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
    "github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

const ExampleStepName = "example"

func init() {
    pipeline.Register(ExampleStepName, NewExampleStep)
}

type ExampleStep struct {
    threshold int
    gwClient  *gateway.Client
}

func NewExampleStep(gwClient *gateway.Client, params map[string]any) (pipeline.Step, error) {
    if err := rejectUnknownParams(ExampleStepName, params, "threshold"); err != nil {
        return nil, err
    }
    threshold := 0
    if v, ok := params["threshold"].(int); ok {
        if v < 0 {
            return nil, fmt.Errorf("threshold must be non-negative, got %d", v)
        }
        threshold = v
    }
    return &ExampleStep{threshold: threshold, gwClient: gwClient}, nil
}

func (s *ExampleStep) Name() string { return ExampleStepName }

func (s *ExampleStep) Execute(ctx context.Context, reqCtx *pipeline.RequestContext) error {
    // read/mutate reqCtx; call s.gwClient as needed.
    return nil
}
```

Because the file lives in `pkg/coordinator/steps`, its `init()` runs whenever the binary
imports the package (the entrypoint `cmd/coordinator/main.go` already does, via
`pkg/coordinator/pipeline/builder`). No central list to edit: registration is the only
wiring step.

### Parameter parsing notes

- Config values arrive as `map[string]any` decoded by viper. Integers decode as `int`,
  booleans as `bool`, durations as `string` (parse with `time.ParseDuration`), strings
  as `string`. Type-assert defensively and supply a default when the key is absent.
- Connector names (`kv_connector`, `ec_connector`) are injected into every step's
  `params` by the builder before the factory runs, and `worker_format` is injected
  into `encode` and `prefill` params when unset. The connector constants are
  `steps.ParamKVConnector` and `steps.ParamECConnector`, and the format constant is
  `config.ParamWorkerFormat`.
- Shared parsing helpers live in [pkg/coordinator/steps/utils.go](../pkg/coordinator/steps/utils.go)
  (`parseWorkerFormat`, `resolveFormat`, `buildPrefillMMFeatures`, `copyBody`,
  `coerceParamsMap`). Reuse them rather than re-implementing.

### Dependency injection

The registry passes the shared gateway client to every `StepFactory` alongside its
`params`, so a step receives its gateway dependency directly at construction:

```go
func Build(typeName string, gwClient *gateway.Client, params map[string]any) (Step, error)
```

The five Gateway-facing steps (`encode`, `prefill`, `decode`, `conditional-decode`,
`omni-stage`) keep the `gwClient` and reject a nil client; a step that does not call
the gateway (`async-broker`, `render`, `replace-media-urls`) takes the argument as `_`
and ignores it. Any other dependency that is not config is resolved inside the factory
(for example, KV/EC connectors are looked up by name; see [Using a connector from a step](#using-a-connector-from-a-step)).

### Using a connector from a step

KV and EC transfer formats are pluggable independently of steps. A step that builds
prefill or decode bodies obtains a connector by name in its factory and calls the
connector interface during `Execute`:

```go
kvConn, err := buildKVConnector(params)
ecConn, err := buildECConnector(params)
```

- `kv.Connector` ([pkg/coordinator/connectors/kv/kv.go](../pkg/coordinator/connectors/kv/kv.go)) shapes the
  `kv_transfer_params` written into the prefill and decode request bodies.
- `ec.Connector` ([pkg/coordinator/connectors/ec/ec.go](../pkg/coordinator/connectors/ec/ec.go)) merges encode
  responses and shapes `ec_transfer_params` for prefill (or decode when no prefill step runs).

To add a connector protocol, add a name constant and a case in the relevant `Build`
switch; the decode/prefill/encode steps pick it up by name with no further change.

### Tests

Tests in `pkg/coordinator/steps` describe each step's contract. Add a table-driven test next to the
new step covering its parameter validation and its `Execute` behavior, mirroring the
existing `*_test.go` files. Run `make presubmit` (or the targeted package test) and
confirm the output before claiming the step works.

---

## Configuring the pipeline

Configuration is a YAML file passed with `--config` (default `config/coordinator/coordinator.yaml`).
[config/coordinator/coordinator.yaml](../config/coordinator/coordinator.yaml) is the annotated canonical
example: every recognized key is present, required keys uncommented, optional keys shown
commented with their defaults. The loader is [pkg/coordinator/config/config.go](../pkg/coordinator/config/config.go).

A key that the loader does not know fails startup, with or without a value, for example with
`unknown config keys: pipeline.decode_headers_timeout`. What stands under a step's `params` is
left to the step.

To check a file before deploying it, add `--validate-config`. The coordinator then loads the
file, builds the pipeline as a real start does, logs the result and exits with code 0 when the
configuration is valid or 1 when it is not. It starts no server and does not read the secret of
`gateway.auth_secret_env` or `gateway.auth_secret_file`, so it runs anywhere the binary does.
Only a file with an `async-broker` step needs its Redis within reach, because that step connects
when it is built.

```bash
coordinator --validate-config --config config/coordinator/coordinator.yaml
```

### Top-level structure

```yaml
log_level: 2          # 1=warn 2=info 3=verbose 4=debug 5=trace; CLI -v overrides

server:               # inbound listener; TLS unless secure_serving is false
  listen_addr: ":8080"
  read_timeout: 30s

gateway:              # outbound client to the Inference Gateway
  address: "http://inference-gateway:80"
  max_idle_conns_per_host: 100
  idle_conn_timeout: 90s
  timeout: 60s

pipeline:             # connector defaults, force-stream settings + ordered steps
  kv_connector: kv-shared-storage
  ec_connector: ec-shared-storage
  worker_format: passthrough
  worker_protocol: http
  force_stream: false                   # decode and conditional-decode; see coordinator.yaml
  force_stream_buffer_size: 1GiB
  force_stream_max_request_size: 256KiB
  force_stream_delivery: buffered
  decode_header_timeout: 0s             # decode and conditional-decode; see coordinator.yaml
  steps:
    - type: <step-type>
      params: { ... }
```

`pipeline.steps` is an ordered list. Steps run top to bottom, exactly as written. The
order in the file is the execution order; there is no implicit reordering.

With `steps: []`, the coordinator registers no inference or
gRPC route. Every request except `/healthz` and `/readyz` goes to the
[passthrough](api-routing.md#client-http-paths), which applies the client path allowlist and
the gRPC method allowlist (`server.grpc_allowed_methods`). The gRPC inference methods
(`/vllm.Inference/Generate`, `/vllm.Inference/GenerateStream`,
`/sglang.api.v1.SglangService/Generate`) are not in the default allowlist, so a gRPC
deployment must list them there. Startup rejects `server.loopback` when `pipeline.steps`
is empty. Use at least one step (such as `decode` with `kv-none`) instead.

### Environment overrides

Any key can be overridden by an environment variable prefixed `COORDINATOR_`, with `.`
replaced by `_` (viper `AutomaticEnv`). The env value wins over the YAML value. The
documented example is `COORDINATOR_PIPELINE_WORKER_FORMAT`. The CLI flag `-v` overrides
`log_level`.

### Connector selection

`pipeline.kv_connector` and `pipeline.ec_connector` are deployment-wide defaults. The
entrypoint injects them into every step's `params` so each step constructs the matching
connector. They must agree with the connector configured on the vLLM pods.

| Key | Values | Default |
| :---- | :---- | :---- |
| `kv_connector` | `kv-nixl`, `kv-shared-storage`, `kv-sglang`, `kv-offloading`, `kv-none` | `kv-shared-storage` |
| `kv_connector_params.bootstrap_port` | 1-65535, `kv-sglang` only | `SGLANG_BOOTSTRAP_PORT`, then 8998 |
| `ec_connector` | `ec-nixl`, `ec-shared-storage` | `ec-shared-storage` |

KV and EC are independent: `ec-nixl` can pair with `kv-shared-storage`, and so on. A
single step may override the default in its own `params` (`kv_connector:` /
`ec_connector:`), which is rarely needed. Startup fails when an override
makes a step drop the `kv-nixl`, `kv-offloading` or `ec-nixl` transfer params of an
earlier step, for example `kv-nixl` on prefill with `kv-shared-storage` on decode.

On HTTP worker requests, `kv-sglang` decode can forward the params from
`kv-nixl` prefill. If prefill uses `kv-sglang` and decode uses a different
connector, the coordinator forwards native HTTP `/generate` directly to
the gateway. On `/v1/completions`, that decoder drops the SGLang
bootstrap fields.

With `worker_protocol: grpc`, startup rejects `kv-nixl` prefill with
`kv-sglang` decode. The coordinator translates HTTP `/inference/v1/generate`
to vLLM gRPC under this setting.
vLLM gRPC rejects `kv-sglang` on both prefill and decode.
Even if the pipeline starts with `kv-sglang` on both steps, the request
fails. For NIXL workers, use `kv-nixl` on both steps.

Native SGLang gRPC uses `/sglang.api.v1.SglangService/Generate` regardless
of `worker_protocol`. Use `kv-sglang` on both steps for a KV handoff on
that route. Native SGLang gRPC skips the `encode` step.

After an `ec-nixl` encode, use `ec-nixl` on the consuming prefill or on
decode if the pipeline has no prefill. A second encode with
`ec-shared-storage` would erase pending descriptors. If encode runs after
prefill, another prefill must consume the new `ec-nixl` descriptors because
decode skips the encoder cache once prefill has run.

### Should the coordinator use the tokens-in format?

`pipeline.worker_format` selects the wire format for the `encode` and `prefill` steps.
Decode and conditional-decode always forward on the client's original path and ignore
this setting.

- `passthrough` (default): forward on the client's original path (`/v1/chat/completions`,
  `/v1/completions`, `/v1/responses`, `/v1/messages`).
- `tokens`: rewrite to the internal `/inference/v1/generate` token-array endpoint and
  send `token_ids` and `features` (including `kwargs_data`) in the body.

`encode` and `prefill` can override the pipeline value with `worker_format` in their own
`params`. The legacy boolean key `use_openai_format` (`true` maps to `passthrough`,
`false` maps to `tokens`) is deprecated and remains accepted as a compatibility alias.
See [communication.md](communication.md) for the exact bodies per format.

`tokens` requires a `render` step in the pipeline. The `render` step produces the token
IDs that the tokens-in format sends, so the coordinator fails to start when `tokens` is
configured without a `render` step.

The tokens-in path (`tokens`) is **experimental**. It is the intended direction (a native
tokens-in endpoint, no re-tokenization), but the `/inference/v1/generate` endpoint is
relatively new and, as shown in [Format tradeoff](#format-tradeoff), its request bodies
carry the full preprocessor output and grow sharply with image resolution. The
`passthrough` path remains the tested default until those limitations are addressed.

#### Format tradeoff

The choice trades request size against worker recompute. The recompute half applies
to every request, multimodal or not: in the generate format, the added `token_ids`
field prevents re-tokenization on the worker; the chat-completions format carries no
equivalent field, so the worker re-tokenizes there regardless. The request-size half
matters only for multimodal requests, where the two formats differ in how the image
is carried.

- `/v1/chat/completions` carries the image as a raw `data:` URL. The body stays small,
  but the worker re-runs the vision preprocessor from the image bytes.
- `/inference/v1/generate` carries the preprocessor output (`kwargs_data`: a
  msgpack blob of `pixel_values` + `image_grid_thw`). The worker consumes it directly
  with no preprocessing, but the body is dominated by that tensor blob.

For a single 200x300 JPEG (12,082 B on disk), the resulting bodies and their parts:

| Carrier | Size | Contents |
| :---- | :---- | :---- |
| `/v1/chat/completions` body | ~16 KB | `data:` URL: the JPEG plus base64 inflation (4/3) |
| `/inference/v1/generate` body | ~1.1 MB | `kwargs_data["image"][0]`: ~1.15 MB base64 (~860 KB decoded tensor) |

The `generate` body scales with pixel count, not file size, so it grows sharply with
resolution while the `chat/completions` body tracks the compressed image. `mm_placeholders`
length (the number of image placeholder tokens) grows with resolution in both formats:

| Image | JPEG (typical) | `/v1/chat/completions` body | `/inference/v1/generate` body | `mm_placeholders` length |
| :---- | :---- | :---- | :---- | :---- |
| 200x300 | ~12 KB | ~16 KB | ~1.1 MB | 70 |
| 720p (1280x720) | ~80-200 KB | ~110-270 KB | ~20 MB (clamped at `max_pixels`) | ~1,160 |
| 1080p (1920x1080) | ~200-500 KB | ~270-670 KB | ~21 MB (clamped at `max_pixels`) | ~1,280 |
| 4K (3840x2160) | ~1-4 MB | ~1.3-5.4 MB | ~21 MB (clamped at `max_pixels`) | ~1,280 |
| 1080p, `max_pixels`=1.8MP | same | same | ~38 MB | ~2,304 |

The `ec_transfer_params` shape and `size_bytes` are identical between the two formats;
only the request carrier differs.

### Worker protocol for `/inference/v1/generate`

`pipeline.worker_protocol` selects how the coordinator sends HTTP
`POST /inference/v1/generate` requests to workers. The default value `http` forwards
JSON requests to `/inference/v1/generate` on workers. When you set `worker_protocol` to
`grpc`, the coordinator translates HTTP `/inference/v1/generate` JSON and SSE streams
to `vllm.Inference` gRPC calls. It maps guided decoding, `logit_bias`, `bad_words`
token sequences, `logprobs`, `top_logprobs`, `truncate_prompt_tokens`, and
`allowed_token_ids`, and rejects unknown `sampling_params` keys with HTTP `400`.
`sampling_params.stream_interval` maps to `GenerateRequest.stream_interval` and must be a positive
32-bit unsigned integer. An omitted or null interval leaves the worker default in effect.
For text vLLM render bodies, `reasoning_ended` and `reasoning_parser_kwargs.chat_template_kwargs`
set the engine reasoning gate. Template arguments always use `Struct` (field 2).
Numbers have the same float64 precision as on vLLM v0.35.0, so large integers may lose precision.
Multimodal render bodies carrying `features.mm_metadata` return HTTP `400`.

`sampling_params.extra_args` accepts an object or null. The coordinator removes router-owned
fields and maps cache settings to `kv`. It leaves `GenerateRequest.extra_args_json` (field 21)
unset if the object is empty or no custom entries remain after filtering.
Numbers in custom entries are decoded as float64 before re-encoding, so integers above 2^53 may
lose precision.
Forwarding custom entries requires a gRPC worker newer than v0.35.0.
Workers running v0.35.0 ignore field 21 without error.

The coordinator uses the first nonempty `cache_salt` from `sampling_params.vllm_xargs`,
the top level, then `sampling_params.extra_args`. Workers bypass the prefix cache if
`sampling_params.skip_reading_prefix_cache` or any `bypass_prefix_cache` flag is true.
Native gRPC routes always call upstream gRPC methods regardless of `worker_protocol`.

With [loopback](#pod-local-vllm-frontend) enabled, eligible text requests use
the frontend's gRPC generation callback. Media requests on the text routes
(unless [`server.loopback.forward_media`](#media-requests-through-the-vllm-frontend)
lists their modalities) and `/v1/completions` requests with token-array prompts bypass the frontend and
still require an HTTP route to the workers. The coordinator requires a `render`
step when `worker_format` is `tokens`.

### Step re-runs

`pipeline.max_step_reruns` sets how many times one request can run a failed step again.
The default value `0` disables re-runs.

The pipeline runs a step again when no response byte reached the client and one of these
conditions is true:

- A `vllm.Inference` gRPC `prefill` or `decode` leg returns the gRPC status `UNAVAILABLE`.
- In `cmd/router`, a vLLM HTTP `prefill` or `decode` call fails before any response header,
  such as on a refused connection. A header timeout does not count, since a second attempt
  can wait as long again.
- An `sglang.api.v1` gRPC `prefill` or `decode` leg sends a `GenerateStreamItem.error`
  with `retryable: true`.
- With `kv-nixl`, a vLLM HTTP `prefill` leg returns `200` with a choice whose
  `finish_reason` is `abort` and no `kv_transfer_params.remote_block_ids`.

`cmd/router` sends each call to the worker pod itself, so a failed HTTP call is a failure of
the pod, and the re-run follows the `vllm.Inference` rows below. Behind a gateway, the
coordinator cannot tell a failure of the pod from one of the gateway, so it does not run the
step again.

vLLM returns `UNAVAILABLE` for an error that the engine marks as retryable.
[vllm-project/vllm#67430](https://github.com/vllm-project/vllm/issues/67430) proposes to
add a failed load of the KV blocks or of the encoder cache to these errors. SGLang
reports retryable KV transfer and internal stream failures in `GenerateStreamItem.error`
with `retryable: true` while the gRPC status stays `OK`. On SGLang, the coordinator
cancels the peer leg and starts both `prefill` and `decode` again with a new
`bootstrap_room`.

A vLLM engine that drains for shutdown answers a new request `503`
([vllm-project/vllm#75328](https://github.com/vllm-project/vllm/pull/75328)) and finishes a
request still running at the deadline as `abort`, with HTTP `200` and no KV handoff.
The coordinator does not re-run an HTTP leg on `503` or another `5xx`: a Gateway that
sheds load answers `5xx` too, and the coordinator cannot tell that from a worker's `5xx`.
The client gets the `503`. SGLang's native `/generate` leg, which also carries
`/v1/completions` with [loopback](#pod-local-sglang-frontend) and `kv-sglang`, never runs
again.

The failed step cannot use the output of the step before it, so the re-run starts at
that earlier step:

| Engine | Failed step | Steps that run again |
| :---- | :---- | :---- |
| `vllm.Inference` | `decode` | `prefill`, `decode` |
| `vllm.Inference` | `decode`, when `prefill` did not run | `encode`, `decode` |
| `vllm.Inference` | `prefill` | `encode`, `prefill` |
| `sglang.api.v1` | `prefill` or `decode` | `prefill`, `decode` |
| vLLM HTTP, `kv-nixl` | `prefill` | `encode`, `prefill` |

When the earlier step did not run for the request, only the failed step runs again. The
gateway schedules each leg of a re-run, so a leg can reach a different worker. A re-run
does not relay response headers from the failed attempt it replaces. After the last
re-run, the client gets the error of the worker. An aborted HTTP `prefill` leg answers
the client `503`, also when re-runs are disabled. The `step_reruns_total` metric counts
the re-runs.

A gateway that sheds load can also return `UNAVAILABLE` on vLLM routes. Each re-run then
adds load, so use a small value.

The EPP can send a re-run to the worker that just failed. In `cmd/router`,
[`retry-avoidance-filter`](../pkg/epp/framework/plugins/scheduling/filter/retryavoidance/README.md)
in the scheduling profile prevents that. Give it the header `x-request-id` as a source: all
legs of a request carry the same value. A call that fails before the response headers counts
as `503`, which is in the filter's default `failureCodes`.

### The built-in steps

| `type` | Purpose | Key params |
| :---- | :---- | :---- |
| `async-broker` | Optional, first when enabled. Bridge to the [llm-d-async](https://github.com/llm-d/llm-d-async) broker: requests carrying the mode header are labeled and passed through (`passthrough`) or queued (`enqueue`, `wait`); requests without it are untouched. Also registers `GET/DELETE /v1/requests/{id}` on the listener. Full doc: [coordinator_async_broker.md](coordinator_async_broker.md). | `redis_url` (required), `routes`, `objectives`, `quota`, `wait_cap_seconds` |
| `epp-split` | Optional, first (or right after `async-broker`). Picks the EPP version of a request, sticky per session, and sets `x-llm-d-epp-version` on every gateway hop so the gateway routes all phases to one EPP version. See [EPP rollout](#epp-rollout-epp-split). | `percent`, `routes`, `default`, `session_headers` |
| `replace-media-urls` | Download `image_url`, `audio_url`, and `video_url` references (chat completions), `input_image` references (Responses), or `image` blocks (Anthropic Messages) and accept inline `input_audio`, inline each as a base64 `data:` URI, seed one `MultimodalEntries` item per part tagged with its modality. Required ahead of `render` when chat completions, Responses or Messages requests can carry media; `render` rejects such requests if media has not been registered by this step. | `download_timeout`, `max_concurrent_downloads`, `max_multimodal_entries`, `max_download_size`, `max_image_download_size`, `max_audio_download_size`, `max_video_download_size`, `allowed_image_content_types`, `allowed_audio_content_types`, `allowed_video_content_types`, `allow_private_networks`, `allowed_domains` |
| `render` | Tokenize via the render service; populate `TokenIDs` and each entry's hash/placeholder/kwargs from the per-modality `mm_hashes` / `mm_placeholders` / `kwargs_data` maps. | `address` (required), `timeout`, `max_total_tokens`, `max_total_placeholder_tokens`, `mm_payload` |
| `conditional-decode` | Optional fast path: attempt decode with `Prefer: if-available`; on a cache miss continue, otherwise stream the response and stop. With `pipeline.force_stream`, a non-streaming request's served probe is reassembled into one reply, as on `decode`. A served probe runs the same prompt-token parity check as `decode`. Optionally sends the rendered token IDs, as on `decode` (`forward_prompt_token_ids`). | `prompt_token_parity`, `forward_prompt_token_ids` |
| `encode` | Parallel fan-out, one request per multimodal entry; merge EC descriptors. | `max_parallel`, `worker_format`, `ec_connector` |
| `prefill` | Single prefill call with tokens + EC/KV hints; capture `kv_transfer_params`. Optionally sends the rendered token IDs, as on `decode` (`forward_prompt_token_ids`). | `worker_format`, `kv_connector`, `ec_connector`, `forward_prompt_token_ids` |
| `decode` | Stream the final completion to the client. With `pipeline.force_stream`, a non-streaming request is streamed upstream and reassembled into one reply. Checks that the worker's prompt token count matches the rendered one (`prompt_token_parity`). Optionally sends the rendered token IDs in `kv_transfer_params.prompt_token_ids` so the worker skips tokenization (`forward_prompt_token_ids`). | `kv_connector`, `ec_connector`, `prompt_token_parity`, `forward_prompt_token_ids` |
| `omni-stage` | Drive one stage of a multi-stage Omni pipeline via `POST /v1/run` over the gateway (`x-llm-d-epp-profile`); stage 0 sends the request body and later stages thread the `stage_input` handoff token until a stage returns the final output. | `stage_id` (required), `profile` (required), `terminal` |

Parameter semantics and defaults are documented inline in
[config/coordinator/coordinator.yaml](../config/coordinator/coordinator.yaml). The wire formats each step
produces are in [communication.md](communication.md).

#### EPP rollout (`epp-split`)

Sends a share of conversations to a canary EPP, to compare it with the current EPP on live traffic and roll it
back. The step picks a version once per request and sets `x-llm-d-epp-version` on every gateway hop, so
encode, prefill and decode reach the same EPP. It gives control over:

- Which tenants go to the canary.
- What percent of everyone else goes to it.

Sessions keep their version while the split is unchanged, so one EPP keeps their prefix-affinity state.

```yaml
- type: epp-split                   # first step, or right after async-broker
  params:
    routes:
    - to: canary                    # canary EPP version
      header: x-llm-d-inference-fairness-id   # default
      values: [team-a, team-b]      # these tenants go to the canary
    percent:
      canary: 5                     # optional: 5% of everyone else
```

- Version names are free text, lowercased. Everything not routed or covered by `percent` goes to `default`
  (`stable`).
- `routes`: a request whose `header` value is in `values` goes to `to`; the first match wins.
- `percent`: a fixed share per version, summing to at most 100. No `percent`: everyone goes to `default`.
- A session keeps its version by `session_headers` (default `x-session-id`), else by its conversation up to the
  first user message. Requests with neither (gRPC, completions, generate) are drawn per request.
- A caller can pick its route by setting `routes[].header`: set or strip that header at the gateway. The
  Coordinator strips a client-sent `x-llm-d-epp-version` on every path.
- Paths without a pipeline (`/v1/embeddings`, `/v1/models`, allowlisted gRPC) are not split: they reach stable.
- Not supported with `server.loopback`: the callback lacks the client headers.
- Not for looser shared limits or pool-wide effects such as KV balance. For new vLLM versions, use the
  rollout screener.
- Change the split by editing `coordinator.yaml` and restarting the Coordinator. Rollback: set its percent to 0
  and remove the routes that name it.

Gateway and canary EPPs:

- Envoy already routes each hop on `x-llm-d-epp-profile` (prefill or decode). On the listener the Coordinator
  calls (not the client listener), add canary routes that also match the version header, ahead of the stable
  routes. A version without a route reaches stable.
- Put the canary EPPs in the stable EPPs' `k8s-peer-discovery` selector, with admission limits no looser
  than stable's.

### Adding a step to the pipeline

After registering a step (see [Creating a new step](#creating-a-new-step-plugin)), enable
it by adding an entry under `pipeline.steps` at the position where it should run:

```yaml
pipeline:
  steps:
    - type: render
      params:
        address: "http://rendering-service:8080"
    - type: example       # the new step
      params:
        threshold: 16
    - type: decode
```

An unknown `type` fails startup with `unknown step type: <type>` from the registry. A
factory that rejects its `params` fails startup with the factory's error. A key that the
step does not read fails startup with `<type>: unknown params: <keys>`, or, for
`async-broker`, with `async-broker: invalid params: json: unknown field "<key>"`. Some
pipeline settings have an error message of their own when a step sets them:
`kv_connector_params` under any step, and `worker_format`, `use_openai_format` and the
`force_stream` keys under `decode` and `conditional-decode`.

## References

- [communication.md](communication.md): the per-stage wire-format reference, with exact
  request and response JSON for every step and both request formats.
- [llm-d](https://github.com/llm-d/llm-d): the umbrella project, covering overall goals,
  components, and deployment.
- [llm-d-router architecture](https://github.com/llm-d/llm-d-router/blob/main/docs/architecture.md):
  the Inference Gateway, the EPP, and the sidecar-based disaggregation model the
  coordinator is an alternative to.
- [llm-d-inference-scheduler](https://github.com/llm-d/llm-d-inference-scheduler): the
  EPP scheduling implementation (profile handlers, filters, scorers, deciders).
