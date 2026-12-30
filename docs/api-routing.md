# Inference API Routing

This document lists, per HTTP method and path, how the sidecar and the
coordinator handle a request: serve it, pass it through unparsed, or answer it
itself.

## Layers

1. The gateway HTTPRoute selects the backend, the coordinator or the
   InferencePool, before any llm-d code runs. It is deployment configuration.
   [Chart-generated routes](../config/charts/README.md#client-facing-http-paths)
   restrict requests to explicitly configured paths at the client ingress.
   [httproutes.yaml](../test/e2e/artifacts/components/inference-gateway/httproutes.yaml)
   sends every path to the InferencePool. The
   [coord-disaggregation guide](https://github.com/llm-d/llm-d/tree/main/guides/coord-disaggregation)
   sends `/v1/completions`, `/v1/chat/completions` and `/inference/v1/generate`
   to the coordinator with `Exact` matches and every other path, including
   `/v1/responses` and `/v1/messages`, to the InferencePool.
2. The [agentic-api](https://github.com/vllm-project/agentic-api) gateway, when
   deployed in front of llm-d, holds Responses and Conversations state. It
   answers stateful requests itself and forwards the rest to the router.
3. The sidecar and coordinator route tables. They apply whether or not the
   agentic-api gateway is deployed.

## Outcomes

- **served**: the route's handler runs. Both components refuse a Responses
  body that `RejectStatefulResponsesFields` in
  [tokens.go](../pkg/common/request/tokens.go) rejects with a 400. The sidecar
  runs disaggregated prefill when EPP set `x-llm-d-prefiller-host-port`, and
  disaggregated encode when EPP set `x-llm-d-encoder-hosts-ports` and an
  encoder connector is configured. Without either, the sidecar may forward the
  body to its decoder unread; it always reads a Responses body for the check.
  The coordinator parses the body and runs its pipeline. An optional
  [pod-local vLLM frontend](coordinator_architecture.md#pod-local-vllm-frontend)
  handles text requests and calls the pipeline for generation.
- **passthrough**: the request is forwarded with its body unread. The sidecar
  forwards to its decoder. The coordinator forwards to the gateway with
  `x-llm-d-epp-profile: decode`, so the request reaches a decode pod's sidecar,
  which applies its own table.
- **405**: the coordinator answers `405 Method Not Allowed` with an `Allow`
  header listing the route's methods and an empty body, from chi's default
  handler. chi answers a method it does not know, such as `PROPFIND`, with a 405
  and no `Allow` header on every path.
- **answered**: the component answers the request itself, without a backend.

The EPP reads the body of a routed request before the sidecar does. On HTTP
paths claimed by one of its parsers, it decodes a body sent with one `gzip` or
`deflate` content coding and forwards the plain body without `Content-Encoding`.
It answers any other coding except `identity`, and a stacked or repeated one,
with a 415 whose `Accept-Encoding` header lists the supported codings. A body
that does not decode gets a 400. Bodies handled by `passthrough-parser` and gRPC
requests are forwarded as sent.

When the sidecar reads a request body and refuses it, it answers in the error
envelope of the request's API: Anthropic errors for `/v1/messages`, OpenAI
errors for the other HTTP paths. On `/sglang.api.v1.SglangService/Generate`,
`/vllm.Inference/Generate`, and `/vllm.Inference/GenerateStream`, the sidecar
answers errors with gRPC status trailers. The coordinator answers in the error
envelope of the request's API. It returns Anthropic errors for `/v1/messages`,
gRPC status trailers for gRPC routes, and OpenAI errors for the other HTTP
paths. On a passthrough path, the coordinator's own errors use that envelope
when the path is `/v1/messages`, one of the OpenAI paths `/v1/chat/completions`,
`/v1/completions`, `/v1/responses`, `/v1/conversations`, `/v1/models`,
`/v1/embeddings`, `/v1/audio/speech`, `/v1/audio/generate`,
`/v1/images/generations`, `/v1/images/edits` and `/v1/videos`, or a path below
one of them, such as `/v1/messages/count_tokens`. These errors are a 413 for an
oversized body and a 502 when the gateway fails or answers an empty 5xx to a
request other than `HEAD`. On any
other passthrough path, such as `/generate` or `/v1/files`, the HTTP 413 and
502 have an empty body and an empty 5xx from the gateway is forwarded unchanged.
When the EPP rejects a gRPC request, it sets the gRPC status that matches the
HTTP status: `INVALID_ARGUMENT` for 400, `UNAUTHENTICATED` for 401,
`PERMISSION_DENIED` for 403, `NOT_FOUND` for 404, `DEADLINE_EXCEEDED` for 408,
`FAILED_PRECONDITION` for 412, `RESOURCE_EXHAUSTED` for 413 and 429, `INTERNAL`
for 500, and `UNAVAILABLE` for 503.

## Client HTTP paths

The Coordinator passthrough and EPP accept the [built-in HTTP paths](../pkg/common/request/http_paths.go).
Resource IDs occupy one path segment, including in `/v1/videos/{id}` and
`/v1/videos/{id}/content`. The EPP also accepts literal paths claimed by its
active parsers. A passthrough parser does not claim paths.

A request outside this list gets HTTP 403 before either component forwards
it. This applies to bodyless requests and WebSocket upgrades too. Standalone
Envoy returns a local 404 when no route matches. Registered Coordinator
routes and local EPP responders can answer requests without passthrough.

To forward a custom client path, add the exact path to the Coordinator's
`server.http_allowed_paths` and the EPP's `requestHandler.httpAllowedPaths`
on the components that receive it. Engine paths outside the built-in list,
such as `/tokenize`, `/detokenize`, `/v2/embed` and `/invocations`, need the
same configuration. See [chart configuration](../config/charts/README.md#client-facing-http-paths)
for the generated routes.

## Path forms

Paths are case-sensitive. The coordinator runs before EPP and the sidecar runs
after it, so they accept different forms of the six inference API paths:
`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`,
`/inference/v1/generate` and `/generate`. Both components also serve the gRPC
paths `/sglang.api.v1.SglangService/Generate` (on the sidecar, when
`--kv-connector=sglang`), `/vllm.Inference/Generate`, and
`/vllm.Inference/GenerateStream`.

The coordinator cleans the path of a POST request with Go's `path.Clean`. When
the result is an inference API path it serves, the request is routed, checked
and sent upstream under that path, so a trailing slash, repeated slashes, dot
segments or an encoded slash do not change the outcome. The 405 in the table
applies to the exact path only. The passthrough merges repeated slashes and
resolves dot segments in every other request path and keeps a trailing slash,
as Envoy's `merge_slashes` and `normalize_path` do. It answers an HTTP request
whose path has an encoded slash, an encoded backslash or a literal backslash
with a 307 redirect to the decoded, cleaned path, as Envoy's
`UNESCAPE_AND_REDIRECT` does, so the follow-up request passes the client path
allowlist like any other. gRPC clients do not follow redirects, so a gRPC
request with such a path is not redirected, and the gRPC method allowlist
rejects it with `PERMISSION_DENIED`.

EPP picks its request parser by matching the end of the raw path and ignores a
trailing slash. The sidecar therefore serves a POST to its served paths with or
without a trailing slash, and no other form of them. It answers a POST to a
percent-encoded form of its served paths with a 307 redirect to the decoded
path, for example `/v1%2Fresponses` to `/v1/responses`. Its `ServeMux` redirects a
path with repeated slashes or dot segments to the cleaned path, for example
`//v1/responses` to `/v1/responses`, with the status Go's `net/http` uses for
that redirect. Either redirect sends the client back through EPP with the clean
path. The sidecar forwards any other request to the decoder as sent.

A gateway can normalize repeated slashes, dot segments and encoded slashes
before the HTTPRoute, EPP and both components see the path. In Envoy these are
the `merge_slashes`, `normalize_path` and `path_with_escaped_slashes_action`
settings. [envoy.yaml](../test/e2e/artifacts/environments/dev/coordinator-e2e-infra/envoy.yaml)
sets all three for the coordinator e2e environment, with `UNESCAPE_AND_REDIRECT`
answering an encoded slash with a redirect. Whether a gateway applies them
depends on its configuration, and none of them removes a trailing slash.

The coord-disaggregation guide's `Exact` matches see the path before the
coordinator cleans it. A request such as `POST /v1/completions/` matches the
guide's catch-all rule and is served by the sidecar without the coordinator
pipeline. In that topology, clients must send the exact path form.

## Routes

The agentic-api column reflects the gateway's route table at
`vllm-project/agentic-api@d162633`. "no route" means the path is not in that
table.

| Method | Path | Sidecar | Coordinator | agentic-api gateway |
|---|---|---|---|---|
| POST | `/v1/chat/completions` | served | served | forwards |
| POST | `/v1/completions` | served | served | forwards |
| POST | `/inference/v1/generate` | served | served [5] | no route |
| POST | `/v1/responses` | served | served | forwards a stateless request |
| POST | `/v1/messages` | served | served | forwards |
| POST | `/generate` | served | served for native SGLang HTTP or SGLang Loopback [1], otherwise passthrough | no route |
| POST | `/sglang.api.v1.SglangService/Generate` | served when `--kv-connector=sglang`, otherwise passthrough | served | no route |
| POST | `/sglang.api.v1.SglangService/{other}` | passthrough | passthrough [6] | no route |
| POST | `/vllm.Inference/Generate`, `/vllm.Inference/GenerateStream` | served | served | no route |
| POST | `/vllm.Inference/{other}`, `/vllm.Control/{any}` | passthrough | passthrough [6] | no route |
| not POST | `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`, `/inference/v1/generate`, `/sglang.api.v1.SglangService/Generate`, `/vllm.Inference/Generate`, `/vllm.Inference/GenerateStream` | passthrough [3] | 405 | terminates `GET /v1/responses` (WebSocket) |
| not POST | `/generate` | passthrough [3] | 405 or passthrough [1] | no route |
| POST | `/v1/messages/count_tokens` | passthrough | passthrough | forwards |
| POST | `/v1/conversations` | passthrough | passthrough | forwards |
| GET | `/v1/models` | passthrough [4] | passthrough [4] | forwards |
| POST | `/v1/responses/compact` | passthrough | passthrough | terminates |
| GET | `/v1/responses/{response_id}` | passthrough [2] | passthrough [2] | terminates |
| GET, POST, DELETE | `/v1/conversations/{id}`, `/v1/conversations/{id}/items`, `/v1/conversations/{id}/items/{item_id}` | passthrough [2] | passthrough [2] | terminates |
| POST | `/v1/responses/input_tokens` | passthrough | passthrough | no route |
| DELETE | `/v1/responses/{response_id}` | passthrough [2] | passthrough [2] | no route |
| POST | `/v1/responses/{response_id}/cancel` | passthrough [2] | passthrough [2] | no route |
| GET | `/v1/responses/{response_id}/input_items` | passthrough [2] | passthrough [2] | no route |
| POST | `/v1/chat/completions/render`, `/v1/completions/render` | passthrough | passthrough | no route |
| GET, POST, DELETE | `/v1/chat/completions/{id}`, `/v1/chat/completions/{id}/messages` | passthrough [2] | passthrough [2] | no route |
| GET, POST, DELETE | `/v1/messages/batches` and its sub-paths | passthrough [2] | passthrough [2] | no route |
| GET, HEAD | `/health` | answered; passthrough when `--health-path` is set to another path, which the sidecar answers instead | passthrough | terminates |
| any | `/healthz`, `/readyz` | passthrough | answered for GET; 405 for other methods | no route |
| GET, DELETE | `/v1/requests/{id}` | passthrough | answered by the `async-broker` step when enabled, which answers other methods with 405; otherwise passthrough | no route |
| any method chi recognizes | `/v1/files`, `/v1/files/{id}`, `/v1/files/{id}/content`, `/v1/embeddings`, `/rerank`, `/v1/rerank`, `/v2/rerank`, `/score`, `/v1/score`, `/pooling`, `/classify`, `/v1/classify` | passthrough | passthrough | no route |
| GET | `/v1/videos/{id}`, `/v1/videos/{id}/content` | passthrough | passthrough | no route |
| any method chi recognizes | unregistered HTTP paths outside the client list | passthrough | 403 | no route |

1. With SGLang Loopback enabled, the coordinator sends text-only chat completions,
   completions with a string or batch of strings, text-only Messages, and
   stateless text-only Responses to the local `sgl-router` after ingress validation.
   Requests containing [recognized media parts](coordinator_architecture.md#pod-local-sglang-frontend),
   token-array completions, gRPC Generate, and public and callback
   `POST /generate` requests go directly to the existing pipeline steps.
   Other methods on `/generate` return 405. Without SGLang Loopback,
   when using [native SGLang HTTP prefill and decode](coordinator_architecture.md#native-sglang-http-prefill-and-decode),
   the coordinator serves `POST /generate` and returns 405 for other methods.
   With neither configuration, the request passes through to the decode pod's sidecar.
   With SGLang Loopback, callback `POST /generate` returns 403 unless it
   [matches an open client request](coordinator_architecture.md#loopback-callback-join).
   For HTTP worker pools, the loopback callback listener serves only
   `POST /generate`, `POST /abort_request`, and GET requests to
   `/server_info`, `/model_info`, `/health`, and `/health_generate`.
   The gateway must route `/server_info`, `/model_info`, and `/health_generate`
   to an HTTP worker. The callback returns only `served_model_name` from
   `/model_info` and `incremental_streaming_output` from `/server_info`.
2. Stateful. Without the agentic-api gateway, the request reaches whichever
   decode pod EPP selects, and any state the engine keeps exists on that pod
   only. The router does not support these requests without the gateway.
3. The engine answers by its own routes: vLLM and SGLang answer 405 for most
   methods, their CORS middleware answers `OPTIONS` preflights, and SGLang
   serves `PUT /generate`.
4. When EPP runs the `models-responder` plugin, it answers `GET /v1/models`
   with the pool's model list, and the request does not reach a pod.
5. When `pipeline.worker_protocol` is `grpc`, the coordinator translates HTTP
   `POST /inference/v1/generate` requests and responses to `vllm.Inference` gRPC
   calls. The default `http` protocol forwards HTTP JSON to workers.
6. The coordinator forwards a gRPC call only for a health check
   (`/grpc.health.v1.Health/Check`, `/grpc.health.v1.Health/Watch`,
   `/sglang.api.v1.SglangService/HealthCheck`,
   `/vllm.grpc.engine.VllmEngine/HealthCheck`) or a method in
   `server.grpc_allowed_methods`, and answers every other gRPC method with
   `PERMISSION_DENIED`. EPP applies the same rule to a method that no parser
   claims, with `requestHandler.grpcAllowedMethods`.
