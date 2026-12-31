# Tokenize Once at Ingress

## 1. Summary

By default today, `llm-d` renders and tokenizes every text prompt twice. On ingress, EPP's `token-producer` plugin or Coordinator's `render` step tokenizes the prompt to score prefix-cache affinity. Before inference, the GPU worker renders and tokenizes the same prompt again. Duplicate tokenization wastes CPU, adds time-to-first-token (TTFT) latency on long multi-turn contexts, and lets router and worker token IDs drift.

This proposal tokenizes every prompt **at most once, at ingress**, across **vLLM** and **SGLang** over **`Tokens -> Tokens` model servers**:

1. **Coordinator + EPP (default deployment):** In `Coord-Text-Tok` (text client, token-out worker), each pod runs a local Rust engine frontend sidecar (`vllm-rs` over `GrpcLlm`, or `sgl-router`) in **`Loopback`** mode ([Section 3.5](#35-frontend-loopback-and-rejected-alternatives)). Coordinator forwards text requests to the frontend sidecar, which tokenizes each prompt once and sends a token `Generate` callback to Coordinator. Coordinator runs worker stages (`conditional-decode` on vLLM, `encode`, `prefill`, `decode`) over gRPC (`vllm.Inference` or `sglang.api.v1.SglangService`) with token IDs. Workers return output token IDs, and the frontend sidecar formats the client response. In `Coord-Tok-Tok` (token client, token-out worker), Coordinator forwards client token IDs over gRPC without sidecar calls. EPP reads token IDs from the gRPC payload and skips its tokenizer.
2. **EPP alone (`EPP-Tok-Tok`):** For pre-tokenized requests on vLLM and SGLang, EPP scores prefix-cache affinity from client token IDs, drops client transfer and rank fields, and forwards the token payload. Single tokenization for text clients in `EPP alone` mode stays out of scope ([Section 3.2](#32-decision-focus-on-tokens---tokens-model-servers)).

Execution progress, open upstream gaps, and milestone checklists live in the tracking issues ([Section 6](#6-execution-and-tracking)).

---

## 2. Goals and Non-Goals

### 2.1 Goals

- **Single tokenization:** Ingress renders and tokenizes each text request once in `Coordinator + EPP`. Pre-tokenized client requests run zero tokenizers in `llm-d` and workers.
- **Zero router-worker skew:** Prefill, decode, and EPP cache affinity use one token-ID array. Orchestrator-stamped revision labels and prompt-token parity metrics verify alignment.
- **Full API parity:** Support Chat (`/v1/chat/completions`), Completions (`/v1/completions`), Messages (`/v1/messages`), stateless Responses (`/v1/responses`), and token APIs (`/inference/v1/generate`, `/generate`, `vllm.Inference`, `sglang.api.v1`). Cover non-streaming and SSE (streaming) responses, tool calls, reasoning parsers, structured outputs, `logprobs`, vLLM LoRA adapters, and multimodal inputs. Parity targets the feature set of each engine's Rust frontend.
- **Sub-millisecond sidecar hop:** Keep local sidecar overhead below `< 0.5 ms` per request and `< 50 us` per token chunk over loopback TCP (or optional Unix sockets). Avoid external `/derender` round trips.
- **No pixel tensors on gateway links:** Send token placeholders, content hashes (`mm_hashes`), grid metadata, and compressed media (or encoder-cache keys) instead of pixel tensors.

### 2.2 Non-Goals

- **Protocol translation in standalone EPP:** Without Coordinator, EPP never rewrites paths, translates HTTP to gRPC, or modifies responses.
- **`Tokens -> Text` server modes in the Northstar:** Worker-derendered text modes (`Coord-Text-Text` and `EPP-Text-Text`) stay out of scope ([Section 3.2](#32-decision-focus-on-tokens---tokens-model-servers)). Tactical HTTP prompt-token forwarding proceeds independently as a near-term bridge.
- **Stateful Responses or Conversations in `llm-d`:** The upstream [agentic-api](https://github.com/vllm-project/agentic-api) gateway owns conversation history and `previous_response_id` state in front of `llm-d` ([`docs/api-routing.md`](api-routing.md)). Coordinator and its sidecars stay stateless.
- **Non-LLM media endpoints:** Audio and image routes (`/v1/audio/*`, `/v1/images/*`) pass through over HTTP and use EPP's `estimate` backend for load estimates.

---

## 3. Design Space and Architectural Modes

### 3.1 Dimensions and Design Principles

Four binary dimensions define sixteen combinations (`2^4 = 16`) under six design principles:

| Dimension | Options | Principles |
| :--- | :--- | :--- |
| **Engine** | `vLLM`, `SGLang` | **P1 (Upstream first):** Use upstream vLLM and SGLang capabilities, and close engine gaps upstream. |
| **Deployment** | `Coordinator + EPP`, `EPP alone` | **P2 (Coordinator gRPC):** Coordinator runs generation stages (`conditional-decode`, `encode`, `prefill`, `decode`) over gRPC only. Non-generation passthrough routes keep the worker HTTP path.<br>**P3 (Coordinator sidecars):** Coordinator can use a pod-local engine frontend sidecar.<br>**P4 (No EPP translation):** Standalone EPP mutates request fields only.<br>**P5 (EPP advises Envoy):** EPP never proxies worker traffic, though it can call a render service. |
| **Server** | `Tokens -> Tokens`, `Tokens -> Text` | **P6 (Token output rule):** A client that requests output token IDs runs only on a server that returns them. `llm-d` never re-tokenizes generated text. |
| **Client** | `Text -> Text`, `Tokens -> Tokens` | No principle of its own. Both options apply across HTTP and gRPC ingress routes (`Input -> Output`). Token-array `/v1/completions` is an explicit `Tokens -> Text` exception: it sends token IDs and expects a Completions text envelope back. |

### 3.2 Decision: Focus on `Tokens -> Tokens` Model Servers

As `llm-d` adopts `Coordinator + EPP` as its default deployment, this proposal scopes the Northstar to **`Tokens -> Tokens` model servers** on both engines. A `Tokens -> Tokens` server is the token gRPC API of an engine (`vllm.Inference`, or the `Generate` RPC of `sglang.api.v1`). It takes token IDs and returns output token IDs with or without decoded text. It runs no chat template and no output parser. That choice defers all eight `Tokens -> Text` combinations, including worker-derendered Coordinator mode (`Coord-Text-Text`) and standalone EPP token injection (`EPP-Text-Text`).

**Pros:**

- **One architecture across vLLM and SGLang:** Both engines share one `Tokens -> Tokens` gRPC worker boundary. GPU workers run inference and match stop strings, while CPU frontend sidecars own chat templates, prompt tokenization, and output parsers.
- **No response-envelope state machines in Go:** Engine sidecars (`vllm-rs` and `sgl-router`) emit JSON and SSE events for Chat, Completions, Messages, and Responses. Coordinator does not maintain four separate response schemas in Go.
- **Smaller security and feature surface:** Drops HTTP text token injection (`--enable-prompt-token-ids`), `pd-sidecar` `kv_transfer_params.prompt_token_ids` merges, multimodal injection gates, and worker `output_mode: derender` from the Northstar.

**Cons:**

- **No single tokenization in `EPP alone` text deployments:** Standalone EPP text pools still render prompts on the worker unless they use tactical HTTP token forwarding.
- **Sidecar round trip per token chunk:** In `Coord-Text-Tok`, each output frame crosses two pod-local streams (`client <-> Coordinator <-> sidecar <-> Coordinator <-> worker`). Non-streaming requests take the same streaming path, so EPP reads the first output frame of every request ([Section 4.1](#41-coordinator--epp)).
- **Remote generation client surface upstream:** Each engine frontend needs a remote token gRPC client (`GrpcLlm` in `vllm-rs`, and `sglang.api.v1` forwarding in `sgl-router`).
- **Output decode on workers:** Workers load a tokenizer to match stop strings in the engine. SGLang decodes every stream, while vLLM decodes only requests with stop strings because its frontend decodes token IDs itself ([Section 5.4](#54-skew-detection-parity-and-pool-topology)).

**Fallback:** The phased delivery order limits risk when upstream dependencies lag. Passthrough modes need no frontend sidecar. Any API or pool without `Loopback` support stays on the existing HTTP worker path (outside **P2**) until its upstream dependencies land.

**Unsupported options:** Strict lowering rejects any request option that the `Loopback` frontend cannot lower to token gRPC. No worker generates for a rejected request.

### 3.3 Pruning Remaining Combinations

Of the eight `Tokens -> Tokens` combinations, Principles **P4** and **P5** exclude two (`Text -> Text` client with `EPP alone` and `Tokens -> Tokens` server). Raw token IDs cannot satisfy an OpenAI, Messages, or Responses client without response translation, which standalone EPP never performs. If `Tokens -> Text` servers ever return to scope, **P6** keeps `Coord-Tok-Text` and `EPP-Tok-Text` invalid because re-tokenizing generated text breaks single tokenization and can drift from the sampled token IDs.

### 3.4 Valid Architectural Matrix

The remaining six combinations form three `<Router>-<Client>-<ServerOut>` modes across vLLM and SGLang. Here, `Coord` denotes `Coordinator + EPP`, `EPP` denotes `EPP alone`, `Text` denotes text API, and `Tok` denotes token API.

| Mode | Deployment | Client | Server | Worker and Frontend Path |
| :--- | :--- | :--- | :--- | :--- |
| **`Coord-Text-Tok`** (`Loopback`) | [`Coordinator + EPP`](#41-coordinator--epp) | `Text -> Text` | `Tokens -> Tokens` | Coordinator forwards text requests to a pod-local Rust frontend sidecar (`vllm-rs` or `sgl-router`), receives token gRPC callbacks, and disaggregates worker calls over `vllm.Inference` or `sglang.api.v1`. |
| **`Coord-Tok-Tok`** *(passthrough)* | [`Coordinator + EPP`](#41-coordinator--epp) | `Tokens -> Tokens` | `Tokens -> Tokens` | Coordinator bypasses the frontend sidecar and disaggregates client token requests directly over gRPC. |
| **`EPP-Tok-Tok`** *(passthrough)* | [`EPP alone`](#42-epp-alone) | `Tokens -> Tokens` | `Tokens -> Tokens` | EPP scores prefix-cache affinity from client token IDs, drops client transfer and rank fields, and forwards the token payload to workers or `pd-sidecar`. |

Frontend policy across these six combinations:

- **`Coord-*` (`vLLM` and `SGLang`):** Rust-only end to end (`vllm.Inference` workers with the `vllm-rs` frontend sidecar on vLLM, and `sglang-server` workers with `sgl-router` on SGLang). In the end state, token-array `/v1/completions` runs through `Coord-Text-Tok` (`Loopback`) for response formatting without prompt tokenization ([Section 4.1.4](#414-ingress-routes)).
- **`EPP-Tok-Tok` (`vLLM` and `SGLang`):** Supports Rust and Python token endpoints (`/inference/v1/generate`, `/generate`, Completions token arrays, `vllm.Inference`, and `sglang.api.v1`).
- **External HTTP `/v1/*/derender`:** Never used in any mode.

### 3.5 Frontend `Loopback` and Rejected Alternatives

In `Coord-Text-Tok`, `llm-d` uses **`Loopback`** mode. The upstream engine frontend runs as a pod-local sidecar and owns the client HTTP protocol, chat templates, tokenization, output parsers, error bodies, and SSE envelopes. Coordinator forwards validated text requests to the sidecar over loopback TCP (`127.0.0.1` default, with optional Unix sockets). The sidecar sends token `Generate` callbacks to Coordinator, which disaggregates worker stages over gRPC ([Section 4.1.1](#411-frontend-loopback-contract)):

- **vLLM:** Runs `vllm-rs` with `--remote-generation-url` (`GrpcLlm`). It serves Chat, Completions, Messages, and stateless Responses and calls `vllm.Inference/GenerateStream` on Coordinator's callback listener.
- **SGLang:** Runs `sgl-router` in strict lowering mode (no fallback to worker text routes). It serves Chat, Completions, Messages, and stateless Responses and calls `sglang.api.v1.SglangService/Generate` (`stream = true`) on Coordinator's callback listener.

**Rejected alternatives:**

- **`StageRPC` (`vllm.Render` and `SglangRender` `Lower`/`Respond` over UDS):** Calling separate `Render` and `Derender` RPCs forced both engines to maintain a second RPC surface across four APIs. It also required serializing parser state across RPCs. Both upstream communities chose `Loopback` instead and removed or closed the separate render RPC path.
- **Worker derender (`output_mode: derender`):** Running output parsers on decode workers avoids the sidecar round trip per token frame, but neither `vllm.Inference` nor `sglang.api.v1` supports it. Worker derender also returns Chat deltas rather than native envelopes for all four client APIs.

---

## 4. Topology and Runtime Sequence

EPP placement is the same in every mode. Envoy calls EPP over `ext_proc` for each request to the `InferencePool`. EPP sees `Generate` calls only, because prompt rendering and response formatting stay inside the Coordinator pod.

### 4.1 Coordinator + EPP

In `Coordinator + EPP` deployments, each Coordinator pod runs one Rust frontend sidecar (`vllm-rs` over `GrpcLlm`, or `sgl-router`) on loopback TCP (`127.0.0.1`, or optional Unix sockets). Coordinator sends worker calls through Envoy and EPP as HTTP/2 (`h2c` or TLS `h2`) gRPC streams. Each call carries `x-llm-d-epp-profile` (`encode`, `prefill`, or `decode`) in gRPC metadata. Each sidecar loads one tokenizer and chat template, so one Coordinator deployment serves one model. Gateways that front several models run one Coordinator deployment per model.

This split matches how each component scales. EPP tracks pool-wide cache blocks and endpoint load, which bounds EPP replica count or requires state sync across replicas. Coordinator pods hold state only for active requests, so Coordinator and its frontend sidecar scale horizontally without cross-replica coordination.

![Coordinator + EPP Pod Topology](images/tokenize-once-topology.svg)

In `Coord-Text-Tok`, a text request runs through the pod-local `Loopback` frontend sidecar:

```mermaid
sequenceDiagram
    participant C as Client
    participant Co as Coordinator
    participant F as "Frontend Sidecar"
    participant G as "Proxy + EPP"
    participant S as "Model Server"

    C->>Co: Text request (Chat, Completions, Messages, or Responses)
    Co->>F: Forward validated request on loopback TCP (127.0.0.1)
    Note over F: Frontend renders, tokenizes, and lowers the request
    F->>Co: Streaming gRPC Generate(token_ids) on callback listener
    Co->>G: Streaming gRPC Generate(token_ids, profile metadata)
    Note over G: EPP reads token_ids from gRPC payload and scores prefix cache
    G->>S: Forward gRPC stream to selected worker
    loop Per streamed output frame
        S-->>Co: Output token_ids and optional text
        Co-->>F: Output frame on callback call
        F-->>Co: Client SSE event or JSON body
        Co-->>C: Response bytes
    end
```

- **Disaggregated P/D:** Coordinator reuses the callback `token_ids` slice across stages. On vLLM, EPP returns gRPC `FAILED_PRECONDITION` before any worker call when `conditional-decode` (`Prefer: if-available`) misses the prefix cache. Coordinator then runs vLLM `encode -> prefill -> decode` via `GenerateRequest.kv`. On SGLang, Coordinator runs `prefill` and `decode` concurrently over `sglang.api.v1` (`prefill` calls `--encoder-urls` in EPD).
- **Stop strings:** Workers match stop strings on their decoded output and end the stream themselves ([Section 4.1.2](#412-generate-stage-rpc-requirements-vllminference-sglangapiv1-on-workers)).
- **Worker stream:** The frontend sidecar calls the streaming `Generate` RPC (`vllm.Inference/GenerateStream`, or `sglang.api.v1` with `stream = true`) for every request, including non-streaming clients (`stream: false`). EPP then reads the first output frame of every request so `inflight-load-producer`, `latency-observer-producer-hub`, and TTFT/TPOT metrics observe prefill completion.
- **Stream cancellation:** When a client disconnects, Coordinator cancels active worker gRPC streams directly through the correlation-ID join ([Section 4.1.3](#413-stream-cancellation)).
- **Token passthrough (`Coord-Tok-Tok`):** Token clients bypass the frontend sidecar. Coordinator runs `Generate(token_ids)` directly and can stream unary token calls and merge frames in Coordinator.
- **One stage implementation per engine:** In the modes of this proposal, every client route becomes a token request before worker stages run. Text routes pass through the frontend sidecar, vLLM HTTP `/inference/v1/generate` maps to gRPC under `worker_protocol: grpc`, and gRPC token routes arrive in that form. `encode`, `prefill`, and `decode` then run the gRPC implementation of the engine for every route.
- **Ingress tokenizer routes:** Coordinator can forward `/tokenize`, `/detokenize`, and `/v1/messages/count_tokens` to the local `Loopback` sidecar on pools that target only worker gRPC ports ([Section 4.1.4](#414-ingress-routes)).

#### 4.1.1 Frontend `Loopback` Contract

In `Loopback`, the link between Coordinator and the frontend sidecar is pod-local and configured through a shared `server.loopback` block (`engine`, `frontend_addr`, `callback_addr`). Both engines default to loopback TCP (`127.0.0.1`), with Unix domain sockets on a shared volume as an optional alternative.

The table below defines the contract of each side for **Chat** (`/v1/chat/completions`), **Completions** (`/v1/completions`), **Messages** (`/v1/messages`), and **stateless Responses** (`/v1/responses`):

| Area | Side | Requirements |
| :--- | :--- | :--- |
| **Client APIs** | Frontend | Serve Chat, Completions, Messages, and stateless Responses on `127.0.0.1` (or optional UDS). Return validation errors in the client error format of the engine before any `Generate` call. |
| **Token request** | Frontend | Send the token `Generate` calls of each request to the callback listener as streams (`vllm.Inference/GenerateStream`, or `sglang.api.v1` with `stream = true`). Carry every lowered parameter of the client APIs. Reject requests that cannot be lowered without falling back to worker text routes. |
| **Stop strings & output** | Frontend | Send stop strings with the token request so the worker matches them ([Section 4.1.2](#412-generate-stage-rpc-requirements-vllminference-sglangapiv1-on-workers)). Build the client SSE or JSON response from worker frames and end at the stop reason that the worker reports. |
| **Media** | Frontend | Read media from the `data:` URIs of the forwarded request. Send each item with its `mm_hash` and placeholder span, as a metadata-only item or with raw bytes, and send no pixel tensors. |
| **Request context** | Frontend | Return the `x-request-id` correlation ID and trace headers with each callback call. Optionally forward a configured list of client headers as call metadata. End the callback call when the client disconnects. |
| **Skew & LoRA** | Frontend | Run under the same pinned compatibility revision label as its target workers ([Section 5.4](#54-skew-detection-parity-and-pool-topology)). Accept vLLM adapter names without a local engine. |
| **Ingress steps** | Coordinator | Before forwarding, strip client token and transfer fields ([Section 5.2](#52-security-and-trust-boundaries)) and reject stateful Responses fields ([Section 5.3](#53-stateful-responses-and-conversations)). Validate the client `x-request-id`, mint a unique per-request correlation ID to send to the frontend in `x-request-id`, strip internal headers, and inline media URLs as `data:` URIs ([Section 5.1](#51-multimodal-requests)). |
| **Callback listener** | Coordinator | Serve the worker contract of the frontend on `127.0.0.1` (or optional UDS): token `Generate` methods, health, aborts, and model metadata. Reject un-lowered text routes. Run each call through `conditional-decode`, `encode`, `prefill`, and `decode`. |
| **Request join** | Coordinator | Join each callback call to its client request by the minted correlation ID. Restore the validated client `x-request-id` in outbound worker metadata headers and client responses, and keep `GenerateRequest.request_id` and `GenerateRequest.rid` unique. Forward client headers to EPP and keep one trace. Cancel worker streams directly when the client disconnects, and reject unmatched callback calls. |

The request context reaches the callback call in two ways. The frontend can forward a configured list of client headers as call metadata, which needs no state in Coordinator but covers listed headers only. The correlation-ID join needs only the minted `x-request-id` from the frontend, prevents collisions when concurrent clients send the same `x-request-id`, and covers every client header. It also rejects unmatched local calls on `127.0.0.1` and lets Coordinator cancel worker streams directly.

Token clients bypass the frontend sidecar. Coordinator serves `Coord-Tok-Tok` routes directly ([Section 4.1.4](#414-ingress-routes)).

#### 4.1.2 `Generate` Stage RPC Requirements (`vllm.Inference`, `sglang.api.v1` on Workers)

| Area | APIs | RPC Service Requirements |
| :--- | :--- | :--- |
| **Token input, token and text output** | All 4 | Accept `token_ids` and stream delta `output_ids` (`output_token_ids = true` on vLLM, `--incremental-streaming-output` on SGLang). Add decoded text when requested (`output_text = true` on vLLM, default on SGLang). Run zero chat templates or output parsers on workers. |
| **Sampling, stops & `n > 1`** | All 4 *(stop strings on 3, `n > 1` on 2, logprobs on 3)* | Apply lowered sampling params, `stop_token_ids`, model/tokenizer EOS IDs, and vLLM `bad_words_token_ids`. On vLLM, resolve omitted sampling values from `generation_config.json`, as HTTP routes do. Match stop strings (`stop` on Chat and Completions, `stop_sequences` on Messages) on decoded output. Hold back partial matches, cut the matched string unless `include_stop_str_in_output` (vLLM) or `no_stop_trim` (SGLang) is set, end the stream at a match, and report the matched string in the finish frame. Emit candidate logprob IDs (Chat, Completions, Responses) and indexed `n > 1` streams from one prefill (Chat, Completions). |
| **Grammars & reasoning gate** | All 4 *(gate on 3)* | Enforce `json_schema`, `regex`, `ebnf`, or `structural_tag` logit masks on workers. Gate grammar masks behind `--reasoning-parser` until reasoning ends (Chat, Messages, Responses). SGLang applies that gate to requests that set `require_reasoning`. |
| **Disaggregated P/D & media** | All 4 *(media on 3)* | Support KV transfer (`KVConnector`, `bootstrap_*`) across all APIs. Support EC transfer, metadata-only and mixed `raw_bytes` media, media kwargs, `mm_routing_labels` KV events, and retryable load errors (Chat, Messages, Responses). |
| **Routing, skew & cancel** | All 4 | Honor vLLM `lora_name` and DP rank metadata. Abort generation on stream cancel, report prompt/cached/output token counts, and serve `grpc.health.v1`. |

#### 4.1.3 Stream Cancellation

The table below lists each trigger that ends a worker gRPC stream early in `Coord-Text-Tok`:

| Trigger | Coordinator Action | Client Result |
| :--- | :--- | :--- |
| **Client disconnect** | Cancel every open worker gRPC stream of the request (`encode`, `prefill`, `decode`) when the joined client request ends or the frontend ends the callback call. | None. |
| **Sidecar crash mid-stream** | Cancel worker gRPC streams of every open `Coord-Text-Tok` request ([Section 5.5](#55-sidecar-health-and-failure-modes)). | The response ends with an error. |
| **Retryable KV or EC load failure before the first output token** (vLLM `UNAVAILABLE`, or an SGLang stream error with `retryable = true`), or a vLLM `prefill` that ends as `ABORTED` without a KV handoff | Re-run that stage and the stage before it (or both P/D legs on SGLang) with bounded attempts ([Section 5.1](#51-multimodal-requests)). After the last attempt, apply the next row. | None when a re-run succeeds. |
| **Other worker error or abort** | Cancel the other open worker gRPC streams of the request and end the callback call. Do not re-run a stage. | The response ends with the error or abort finish reason. |

Workers abort generation when Coordinator cancels their gRPC stream ([Section 4.1.2](#412-generate-stage-rpc-requirements-vllminference-sglangapiv1-on-workers)). Coordinator sends each cancel immediately on the trigger event, with no timer and no wait for the next token frame. `Coord-Tok-Tok` follows the same rows without the sidecar steps.

A stop string is not a cancel trigger. The worker matches it and ends the stream with a finish frame naming the stop string, so EPP reads complete token counts. Workers without a tokenizer (`--skip-tokenizer-init`) reject stop strings and serve passthrough modes only.

#### 4.1.4 Ingress Routes

The table below names the owner of each client route in `Coordinator + EPP`. [`docs/api-routing.md`](api-routing.md) lists the outcome per HTTP method and path on HTTP pools.

| Route | Owner | Behavior |
| :--- | :--- | :--- |
| `POST /v1/chat/completions`, string `/v1/completions`, `/v1/messages`, `/v1/responses` | Coordinator | Run pre-forward ingress checks and forward the request to the `Loopback` frontend sidecar (`Coord-Text-Tok`). Reject stateful Responses fields with `400` ([Section 5.3](#53-stateful-responses-and-conversations)). |
| Token-array `POST /v1/completions` | Coordinator | Treat as a token route for ingress trust ([Section 5.2](#52-security-and-trust-boundaries)). For gRPC-only pools, forward it to the `Loopback` frontend sidecar without re-tokenizing the prompt. The sidecar formats the Completions text envelope, including `echo` and `logprobs`. As an interim in the initial vLLM `Loopback` implementation, it skips the frontend and uses the worker HTTP `/v1/completions` path (outside **P2**). |
| `POST /inference/v1/generate`, `/generate`, and gRPC `Generate` methods | Coordinator | Bypass the frontend sidecar and run `Generate` directly (`Coord-Tok-Tok`). Raw-text `Generate` requests (such as SGLang `/generate` or `sglang.api.v1` with `text`) also bypass the sidecar and pass straight to workers. Those requests do not use ingress tokenization. Workers tokenize the text (or reject it under `--skip-tokenizer-init`), and tokenizer-free EPP skips prefix-cache scoring. |
| Other gRPC methods | Gateway route, EPP, Coordinator | Allow claimed generate methods, health checks, and explicitly configured methods. Reject all other gRPC methods with `PERMISSION_DENIED` ([Section 5.2](#52-security-and-trust-boundaries)). |
| `POST /tokenize`, `/detokenize`, `/v1/messages/count_tokens` | Coordinator | Forward to the local `Loopback` sidecar on pools that target only worker gRPC ports, or proxy to decode pods on HTTP pools. `vllm-rs` serves `/tokenize` and `/detokenize`, while `sgl-router` serves `/v1/tokenize` and `/v1/detokenize`, so Coordinator applies a per-engine path mapping on SGLang. |
| `GET /healthz`, `/readyz` | Coordinator | Answer without a worker call. `/readyz` fails while the sidecar is unhealthy ([Section 5.5](#55-sidecar-health-and-failure-modes)). |
| Stateful routes (`/v1/conversations`, `/v1/responses/{id}`) | `agentic-api` | Terminate in `agentic-api` ([Section 5.3](#53-stateful-responses-and-conversations)). Without `agentic-api`, `llm-d` does not support them. |
| Every other path (for example `/v1/models`, `/health`, `/metrics`, `/v1/embeddings`, `/v1/audio/*`) | Worker HTTP port | Coordinator proxies the request unread to a decode pod. Pools that target only worker gRPC ports need a worker HTTP route or Coordinator gRPC handlers for these paths. |

Coordinator serves its own Prometheus metrics on a separate port (`--metrics-port`). In `EPP alone`, Envoy sends every path to the `InferencePool`, where `pd-sidecar` or the worker applies its own routes.

### 4.2 EPP Alone

Without Coordinator, Envoy routes pre-tokenized client traffic directly to the `InferencePool` (aggregated workers or decode pods with `pd-sidecar`) and calls EPP over `ext_proc`. Under Principles **P4** and **P5**, EPP never changes the request path or wire protocol and never proxies worker calls:

- **Token passthrough (`EPP-Tok-Tok`):** EPP extracts client token IDs and `mm_hashes`, skips `token-producer`, scores prefix-cache affinity, drops client transfer and rank fields ([Section 5.2](#52-security-and-trust-boundaries)), and forwards the token payload.
- **Disaggregated P/D (`pd-sidecar`):** When EPP selects a prefill endpoint, Envoy sends the token request to `pd-sidecar` with `x-llm-d-prefiller-host-port`. `pd-sidecar` then runs prefill and decode in token space.

---

## 5. Cross-Cutting Design and Operations

### 5.1 Multimodal Requests

Multimodal requests preserve single tokenization without sending 2 to 38 MB pixel tensors (`kwargs_data`) over gateway links:

- **Media fetch policy (`Loopback` pre-forward):** Coordinator runs `replace-media-urls` before forwarding text requests to the `Loopback` frontend sidecar. Each external URL is downloaded once in Go under domain allowlists, private-network SSRF guards, MIME checks, per-modality size caps, and timeouts. The forwarded request carries `data:` URIs, so neither the frontend sidecar nor GPU workers fetch external URLs.
- **Frontend metadata and worker handoff:** The frontend sidecar computes content hashes (`mm_hashes`), retains grid metadata (`image_grid_thw` or `video_grid_thw`), and expands placeholder tokens. It then sends media on the callback gRPC call without pixel tensors. On SGLang, caller hashes do not set worker cache identity. Coordinator sends each hash as a routing label (`mm_routing_labels`), workers report those labels in `dynamo`-format KV events, and EPP's `sglang_adapter` indexes them. SGLang scopes a multimodal request's prefix cache to its ordered media set, so requests with different media share no prefix.
  - *Encode and prefill inputs:* On vLLM, Coordinator sends `MediaItem.raw_bytes` per item to `encode`. When every item has an EC descriptor, `prefill` receives expanded `token_ids`, metadata-only `MediaItem` entries, and `ec_transfer_params`. Without `encode` or on a partial EC miss, each uncovered item travels as `MediaItem.raw_bytes` with its placeholder metadata next to metadata-only entries. The worker then preprocesses only missing items without re-tokenizing the prompt. On SGLang, `prefill` receives `data:` URIs in `MediaInput`, `mm_routing_labels`, and placeholder tokens in `input_ids`, and encodes inline or dispatches to `--encoder-urls` in EPD.
  - *Decode inputs:* Decode workers receive KV blocks without pixel bytes. vLLM sends metadata-only `MediaItem` entries, and SGLang uses metadata-only `MediaRef` entries or a prefill-to-decode image metadata transfer alongside KV.
  - *KV and EC failures:* SGLang `decode` aborts on KV-transfer errors and reports an error item (`retryable = true`) with gRPC status `OK`. vLLM multimodal decode pools keep `kv_load_failure_policy: fail`, and workers surface KV and EC load failures as retryable gRPC `UNAVAILABLE`. A metadata-only item that no EC or KV transfer covers fails its request cleanly and leaves the worker alive. Before the first output token, Coordinator re-runs failed stages with bounded attempts.
  - *Processor overrides:* Per-request image options (OpenAI `detail`, vLLM `mm_processor_kwargs`, `media_io_kwargs`, and SGLang `MediaRef` hints like `max_pixels`) change placeholder expansion. In the target contract, the frontend forwards effective options with each media item on `Generate`, and `encode` and `prefill` apply them. Both `mm_hash` and worker cache keys cover those options so EPP routing and KV events agree. Until both sides support an option, strict lowering ([Section 3.2](#32-decision-focus-on-tokens---tokens-model-servers)) rejects requests that set it. Today, `vllm-rs` rejects `mm_processor_kwargs` and `media_io_kwargs` (`--trust-request-mm-kwargs` applies to Python only). The SGLang Rust server drops image hints other than `fps`. The tracking issues ([Section 6](#6-execution-and-tracking)) cover closing those gaps upstream.
- **Avoiding buffered media in Envoy and EPP:** Media-heavy gRPC calls (such as multi-MB `raw_bytes` on vLLM `encode`) use Envoy `ext_proc` body skipping with bounded `mm_hashes` gRPC metadata. EPP then routes requests without buffering media bytes in Envoy or EPP memory.

### 5.2 Security and Trust Boundaries

Untrusted token IDs on Chat, Messages, or Responses let callers bypass system prompts, chat templates, and safety rules:

- **Ingress sanitization and trusted caller auth:** On text routes (`/v1/chat/completions`, string `/v1/completions`, `/v1/messages`, `/v1/responses`), Coordinator and EPP strip or reject client-supplied routing fields. That set covers `prompt_token_ids`, `prompt_render_fingerprint`, `render_fingerprint`, `input_ids`, `kv_transfer_params`, `ec_transfer_params`, SGLang bootstrap fields, and nested `vllm_xargs` or `sampling_params` copies. In `Loopback`, Coordinator runs these checks before forwarding to the frontend sidecar. Coordinator signs outbound worker calls with `x-llm-d-trusted-caller-auth` (HMAC-SHA256) so EPP preserves Coordinator-written transfer and token fields without blanket `trustCaller`.
- **Token routes:** Dedicated token routes (`/inference/v1/generate`, `/generate`, token-array `/v1/completions`, and native gRPC `Generate` services) accept client token IDs and drop client transfer and rank fields. In `Coord-Tok-Tok`, Coordinator drops those client fields on ingress before it builds and signs outbound worker calls, so EPP keeps Coordinator-written fields. In `EPP-Tok-Tok`, EPP drops those fields directly. On `vllm.Inference`, that set is `kv.kv_transfer_params`, `kv.ec_transfer_params`, `kv.kv_transfer_params_json`, and `kv.ec_transfer_params_json`. On `sglang.api.v1`, that set is `bootstrap_host`, `bootstrap_port`, `bootstrap_room`, `routed_dp_rank`, and `disagg_prefill_dp_rank`.
- **Cluster-internal worker gRPC:** Kubernetes `NetworkPolicy` or service-mesh mTLS restricts worker gRPC ports (`vllm.Inference` and `sglang.api.v1`) to Envoy, Coordinator, and `pd-sidecar`. Network isolation blocks direct external access and unauthenticated admin calls.
- **Client gRPC routes:** Worker gRPC ports serve admin RPCs next to generation (`vllm.Control` on vLLM, and `Abort`, weight updates, `SetInternalState`, and text RPCs on `sglang.api.v1`). EPP and Coordinator passthrough allow only claimed generate methods, health checks (`/grpc.health.v1.Health/Check`, `/grpc.health.v1.Health/Watch`, `/sglang.api.v1.SglangService/HealthCheck`, `/vllm.grpc.engine.VllmEngine/HealthCheck`), and configured methods. Both answer all other gRPC calls (matching gRPC `content-type` or `te: trailers`) with `PERMISSION_DENIED`.
- **Media URLs on token routes:** `replace-media-urls` does not apply in `Coord-Tok-Tok` and `EPP-Tok-Tok`. Workers fetch client media URLs directly and rely on worker-side private-IP blocking and domain allowlists.
- **Callback listener (`Loopback`):** The callback listener binds pod-local `127.0.0.1` (or an optional Unix socket) and enforces an explicit route allowlist that rejects un-lowered text routes. Coordinator uses the correlation-ID join to reject unmatched local calls.

### 5.3 Stateful Responses and Conversations

Coordinator and frontend sidecars hold no cross-request or persisted state:

- When [vllm-project/agentic-api](https://github.com/vllm-project/agentic-api) sits in front of `llm-d`, it terminates `/v1/conversations` and stateful `/v1/responses` (`previous_response_id`, `store: true`, `background: true`). It expands prior turns into a stateless `/v1/responses` input, forwards that request to `llm-d`, and stores the output ([`docs/api-routing.md`](api-routing.md)).
- Without `agentic-api`, Coordinator and `pd-sidecar` reject `previous_response_id`, `conversation`, `background`, and `file_id` with `400 Bad Request` (`RejectStatefulResponsesFields`). They allow `store: true` without persistence and avoid router database state. In `Loopback`, Coordinator runs that check before forwarding.

Within one streamed response in `Coord-Text-Tok`, the `Loopback` frontend sidecar holds output-parser state in memory for its open client request. The worker holds the detokenizer state of the request, and the vLLM sidecar holds a second one. For a non-streaming client, the sidecar holds the response until the last frame. Coordinator holds only active request state, and GPU workers hold no output-parser state.

### 5.4 Skew Detection, Parity, and Pool Topology

In `Loopback`, the frontend sidecar and workers must share the same engine family, engine release, model revision, tokenizer files, chat template, processor config, and `--reasoning-parser`. Only the sidecar runs `--tool-call-parser`. Both vLLM and SGLang dropped engine-side `render_fingerprint` checks in favor of orchestrator-stamped immutable revision labels. Helm stamps the same revision label on matching Coordinator and worker pods from a compatibility tuple. Using a tuple instead of the worker image digest alone keeps standalone frontend images (`vllm-rs` and `sgl-router`) compatible. The tuple covers engine family, engine release, pinned model revision (commit SHA), and shared tokenizer, processor, and reasoning flags. Deployments pin model revisions and image digests so equal labels imply equal tokenizer and processor files.

During a worker rolling update, one pool holds two revision labels. Coordinator passes its revision label to EPP. EPP screens worker endpoints per request against that label, following `disaggregatedset-rollout-screener`. Both revisions keep serving while Coordinators roll to the matching sidecar. At startup, Coordinator checks that `server.loopback.engine` matches the worker gRPC service, and the frontend can read worker model metadata to catch out-of-band flag overrides. At runtime, Coordinator tracks `prompt_token_mismatch_total` across ingress, `prefill`, and `decode` prompt token counts to alert on any skew.

In `Coord-Text-Tok`, SGLang workers return decoded text with output token IDs by default and enable `--incremental-streaming-output` to emit delta frames. vLLM workers return output token IDs (`ResponseOptions.output_token_ids = true`), and decoded text (`output_text = true`) only for requests with stop strings. Token clients select token-only output with `output_text = false` on vLLM and `GenerateRequest.skip_detokenize` on SGLang. `Coord-Text-Tok` pools load the worker tokenizer on both engines so workers preserve stop strings and structured-output grammars, whereas `--skip-tokenizer-init` fits unconstrained passthrough pools only.

On vLLM, EPP namespaces LoRA KV-cache blocks by `TargetModel`, and `vllminference-parser` maps `lora_name` to `TargetModel`. In `Loopback`, the vLLM frontend sidecar accepts runtime-loaded adapter names without a local engine, setting `GenerateRequest.lora_name` while keeping the base model on `GenerateRequest.model`. SGLang LoRA stays out of initial scope because `sglang-server` refuses `--enable-lora` and `--lora-paths` in Rust mode.

### 5.5 Sidecar Health and Failure Modes

In `Coord-Text-Tok`, workers run no chat template and no output parser, so the local `Loopback` frontend sidecar handles prompt rendering, validation errors, and response formatting. Helm runs the frontend as a Kubernetes native sidecar container in the Coordinator pod:

- **Health gating:** Coordinator gates `/readyz` on the frontend sidecar's HTTP readiness endpoint (`/health_generate` on `vllm-rs`, `/readyz` on `sgl-router`) and handles startup ordering before traffic arrives.
- **Crash recovery:** When the sidecar crashes, Coordinator fails `/readyz` until kubelet restarts it (see [Section 4.1.3](#413-stream-cancellation) for active streams).
- **Admission control:** `server.loopback.max_inflight` bounds in-flight requests per sidecar. Coordinator sheds excess with `503` and `Retry-After` without queueing it, and exports the `render_inflight` metric. See [Loopback in-flight limit](coordinator_architecture.md#loopback-in-flight-limit).

### 5.6 Helm, Capacity, and Rollout

Go Coordinator is network I/O bound (~1 to 2 vCPU per replica). The Rust `Loopback` frontend sidecar runs Jinja, BPE, multimodal preprocessing, and output parsers (~2 to 8 vCPU). It holds tokenizer files, templates, and multimodal processors in memory (hundreds of MiB to a few GiB). A shared pod lets one HorizontalPodAutoscaler scale Coordinator and frontend capacity together without cross-pod session affinity. The HPA targets the sidecar container through a `ContainerResource` metric because pod-average CPU hides sidecar saturation.

Deployments pass one shared `model` values block into worker releases and Coordinator sidecar templates (`router.coordinator.*`). Both workers and sidecars then share matching CLI flags, pinned image digests, and the stamped revision label ([Section 5.4](#54-skew-detection-parity-and-pool-topology)). Under `router.modelServers.protocol: grpc`, Helm wires the engine gRPC parser, Envoy HTTP/2 clusters, `grpc.health.v1` checks, and worker gRPC `NetworkPolicy`. CI verifies parity against a shared `Loopback` corpus, sidecar latency benchmarks, and gRPC P/D end-to-end tests from one Helm values file.

---

## 6. Execution and Tracking

Live progress, open gaps, PR links, and milestone checklists are maintained in the GitHub tracking issues rather than in this proposal:

| Track | Scope | `llm-d` Tracker | Upstream Tracker |
| :--- | :--- | :--- | :--- |
| **Index** | Overall proposal and links across tracks | [llm-d-router#3991](https://github.com/llm-d/llm-d-router/issues/3991) | None |
| **Phase 1: Token passthrough** | `Coord-Tok-Tok` and `EPP-Tok-Tok` foundation (gRPC parsers, disaggregation, ingress security, DP ranks, retryable load errors, health checks) | [llm-d-router#4837](https://github.com/llm-d/llm-d-router/issues/4837) | None |
| **Phase 2a: vLLM `Loopback`** | vLLM `Coord-Text-Tok` (`vllm-rs` over `GrpcLlm`), from text MVP (M0) and agentic parity (M1) through multimodal/EPD (M2) and production hardening (M3) | [llm-d-router#4838](https://github.com/llm-d/llm-d-router/issues/4838) | [vllm#71356](https://github.com/vllm-project/vllm/issues/71356) |
| **Phase 2b: SGLang `Loopback`** | SGLang `Coord-Text-Tok` (`sgl-router` over `sglang.api.v1`), from text MVP (M0) and gRPC parity (M1) through multimodal/EPD (M2 and M3) and production hardening (M4) | [llm-d-router#4839](https://github.com/llm-d/llm-d-router/issues/4839) | [sglang#55024](https://github.com/sgl-project/sglang/issues/55024) |

Delivery proceeds in order:

1. **Token passthrough (`#4837`):** Establishes the shared `vllm.Inference` and `sglang.api.v1` gRPC worker path, ingress sanitization, and security boundaries with no frontend sidecar dependency.
2. **Engine `Loopback` tracks (`#4838`, `#4839`):** Roll out per engine in milestones from text MVP (M0) and agentic parity (M1) through multimodal/EPD (M2 and M3). Finish with rollout skew protection, native sidecar Helm templates, and CI benchmarks (M3 and M4).
