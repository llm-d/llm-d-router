# Token Producer Plugin

**Type:** `token-producer`

`DataProducer` plugin that tokenizes the request prompt and publishes
`TokenIDs` (and a flat sorted `MultiModalFeatures` list) on
`InferenceRequestBody.TokenizedRequest` for downstream consumers (scorers,
filters, other data producers).

Implements `requesthandling.DataProducer` (and `requesthandling.ResponseBodyProcessor`
with `ResponseBodyEndOfStreamOnly` only when `estimate.calibratePromptTokens` is `true`). By default it runs after screeners,
before admission, filters, and scorers. It runs during request handling,
before screeners, when listed under `requestHandler.dataProducers` or when a
screener or another request handling producer consumes `TokenizedPrompt`, for
example an `approx-prefix-cache-producer` that feeds
`disaggregatedset-rollout-screener`; see
[Request Control](../../../../../../../docs/architecture.md#request-control).
The plugin is idempotent: if
`InferenceRequestBody.TokenizedRequest` is already populated by an earlier
producer, tokenization is skipped. A request that already carries prompt token
IDs is not rendered either. This covers a token-array Completions `prompt`
without a non-null `truncate_prompt_tokens`, and
`kv_transfer_params.prompt_token_ids` on a text-only Chat Completions,
Messages, or Responses request, which vLLM's chat path consumes in place of
templating and tokenizing the messages. The EPP drops a client-supplied
`kv_transfer_params` before this plugin runs unless
`requestHandler.bodyFieldsSanitizationPolicy` is `trustCaller`, so only a
trusted caller or an EPP plugin supplies these IDs. A request with media content
or `echo` set skips the supplied IDs, since vLLM then ignores the field; for media,
the render also supplies the multimodal features. So does a chat completions or
Responses request whose `return_prompt_text` vLLM v0.34.1rc0 and later render;
chat completions parse the field as a pydantic bool, so false, `0`, and their
spellings are unset, while a Responses request treats any value but false or
null as set. Renderer and workers must run the same side of that version. When
the IDs are skipped, the configured backend renders, estimates, or publishes no
tokens. The supplied IDs are stored in
`TokenizedRequest` as sent, so other engine-side preprocessing such as
`add_special_tokens` is not reflected. Multi-modal features are flattened into the upstream
list shape, sorted by placeholder offset.

## Backend

Backend selection:

- **`backend`**: names the backend explicitly (`estimate`, `passthrough`, or `vllm`).
  It must agree with the configuration. `backend: vllm` requires `modelName` and
  rejects `estimate`. `backend: estimate` rejects `vllm` and `modelName`.
  `backend: passthrough` rejects `vllm`, `modelName`, and `estimate`.
  Set it in deployments that want the backend visible in the configuration
  rather than inferred.
- **`estimate`** (default): tokenizer-free byte-packing, with no model and no service.
  EPP selects `estimate` when no backend is set, and creates it automatically when
  plugins consume `TokenizedPrompt` without declaring a `token-producer`.
  A request whose parser reports `truncate_prompt_tokens` (including a Responses
  `truncation` other than `"disabled"`) gets no estimated token IDs, since only
  a render yields the tokens vLLM keeps; its multimodal features are kept.
- **`passthrough`**: passes through exact token IDs already carried by the request
  (pre-tokenized Generate, Embeddings, token-array Completions, and
  `kv_transfer_params.prompt_token_ids`). It requires no model name and no render
  service. Text prompts without token IDs produce no `TokenizedRequest`, so
  pseudo-tokens never reach exact-token consumers. Use `passthrough` for
  token-only pools paired with `precise-prefix-cache-producer`.
- **`vllm`** (or `modelName`): forwards requests to vLLM's native
  `/v1/completions/render`, `/v1/chat/completions/render`,
  `/v1/messages/render`, and `/v1/responses/render` endpoints over HTTP or
  HTTPS. Messages and Responses endpoint selection are controlled by
  `vllm.messagesRenderMode` and `vllm.responsesRenderMode` respectively. TLS
  is driven by the URL scheme (`https://`). For in-cluster endpoints using
  self-signed or private CA certificates, configure `vllm.caCertPath` to
  trust the CA, and optionally `vllm.clientCertPath`/`vllm.clientKeyPath` for
  mTLS. The HTTP renderer uses either one configured URL or endpoints
  supplied by data-layer discovery.

## Messages rendering

`vllm.messagesRenderMode: auto` probes `/v1/messages/render` with a small text
request using `modelName`. A successful probe selects native pass-through. A
404 or 405 selects legacy conversion only if the same probe succeeds at
`/v1/chat/completions/render`. Other discovery errors leave the mode unresolved.
Discovery runs during warmup and, if unresolved, on the next Messages request
using its Authorization header. User-request errors do not change the mode.

The selection is cached for the plugin lifetime. The configured renderer URL
must serve a consistent vLLM version and accept `modelName`. Restart EPP to
rediscover capabilities after a renderer upgrade. Explicit `native` and
`legacy` modes bypass discovery. Neither mode uses `/tokenize` or falls back
to estimation when rendering fails.

Legacy conversion uses the configured `modelName` and logs a deprecation
warning once per plugin instance. Conversion does not guarantee token parity
with inference. The forwarded request is unchanged.

The compatibility implementation and tests are contained in
`legacy_messages.go` and `legacy_messages_test.go`. Its integration points are
the `MessagesRenderMode` configuration field, `configureLegacyMessages` in the
plugin constructor, and `legacyMessages` in warmup and Messages dispatch.
The native rendering and token production implementations do not use
legacy conversion helpers or wire types. Helpers required by estimation are
owned by `estimate.go`.

## Responses rendering

`vllm.responsesRenderMode: auto` probes `/v1/responses/render` with a small
text request using `modelName`. A successful probe selects native
pass-through. A 404, 405, or 501 selects legacy conversion only if the same
probe succeeds at `/v1/chat/completions/render`; vLLM answers a registered
route with no Responses render handler for the model with 501, not 404/405.
Other discovery errors leave the mode unresolved. Discovery runs during
warmup and, if unresolved, on the next Responses request using its
Authorization header. User-request errors do not change the mode.

The selection is cached for the plugin lifetime. The configured renderer URL
must serve a consistent vLLM version and accept `modelName`. Restart EPP to
rediscover capabilities after a renderer upgrade. Explicit `native` and
`legacy` modes bypass discovery. Neither mode uses `/tokenize` or falls back
to estimation when rendering fails.

Legacy conversion uses the configured `modelName` and logs a deprecation
warning once per plugin instance. It reshapes string Input, Input items that
are `{role, content}` messages, `function_call`, `function_call_output` and
`reasoning` items, and Instructions as a leading system message. Items fold
into chat messages the way vLLM's Responses serving folds them: a
`function_call` joins the `tool_calls` of the assistant message before it, a
`reasoning` item or an assistant message fills the reasoning or content that
message still lacks, and a `function_call_output` becomes a `tool` message.
`input_text`/`output_text` and `input_image` content parts convert, the
latter carrying its URL as a bare string rather than chat completions'
nested `{"image_url": {"url": ...}}` shape. An Input item or content part it
cannot represent this way fails the conversion rather than tokenizing a
prompt shorter than the one vLLM serves: `input_audio` parts, `reasoning`
items with `encrypted_content` or without text, namespaced `function_call`
items, and item types such as `web_search_call`. The forwarded request is
unchanged.

The compatibility implementation and tests are contained in `responses.go`
and `responses_test.go`. Its integration points are the
`ResponsesRenderMode` configuration field, `configureLegacyResponses` in the
plugin constructor, and `legacyResponses` in warmup and Responses dispatch.
The native rendering and token production implementations do not use legacy
conversion helpers or wire types.

## Native render contract

Completions and Chat Completions use native rendering. Messages and
Responses use this contract when native rendering is selected.

The renderer sends the original HTTP JSON body when EPP has not mutated it.
It does not substitute the model, translate protocols, rewrite messages or
tools, or reconstruct content from routing projections. Model rewrites happen
before token production and apply to both rendering and forwarding.
`vllm.prefillOnly` rewrites only the output budget fields of the render copy;
see [Render-only output budget](#render-only-output-budget). `vllm.omitMMKwargs`
adds two fields to the render copy; see
[Render responses without multimodal tensors](#render-responses-without-multimodal-tensors).

The parsed payload keeps nested objects, arrays, Completions `prompt`, and
Messages `system` as `json.RawMessage`.
Envelope mutations can therefore change routing fields without reordering
tool schemas or other nested content. Plugins use the typed protocol
projections to read content. Prompt-affecting mutations must finish before
token production; metadata added afterward must not affect tokenization.

Native Generate requests carry final tokens and bypass
rendering. A Generate request that carries its media as `content_parts` holds
one token per media item instead. The Coordinator sends such requests with
`mm_payload: none`, unless complete encoder cache metadata lets prefill send
`features` with the expanded prompt. The plugin expands them from the
`x-llm-d-mm-placeholder-spans` header, which the EPP keeps only from a
trusted caller. Direct requests to the three `/render` endpoints retain model
routing and pass through without local token
production or response parsing.

Native gRPC text has no HTTP JSON envelope. Its compatibility path submits
the text to Completions rendering with the configured `modelName`; this does
not establish native gRPC token parity. Pretokenized gRPC requests use their
parser-provided tokens without rendering. This exception does not apply to
HTTP requests or the HTTP JSON embedded in Vertex AI gRPC requests.

Chat, Messages, and Responses requests use the larger of `vllm.timeout` and
`vllm.mmTimeout`, including text-only requests. The default is 30 seconds.
The renderer does not inspect content to select a timeout. Set both values
to `5s` for a five-second render budget on all endpoints; multimodal requests
share that limit. An earlier caller deadline takes precedence.

Token parity requires matching render/serve model, tokenizer, template,
processor, and parser configuration, plus deterministic upstream rendering.
The serving path must preserve the effective request after EPP. Sidecar
prefill/decode mutations and coordinator rendering are separate paths; this
EPP contract does not establish parity for them.

> [!WARNING]
> The `estimate` backend approximates token boundaries (about 4 bytes per token).
> Its token IDs do not match engine tokens. `precise-prefix-cache-producer` requires
> exact tokens and rejects `estimate` at startup. Configure `backend: vllm` for text
> pools or `backend: passthrough` for pre-tokenized pools.

## Config

| Parameter                  | Default                 | Description                                                                  |
| -------------------------- | ----------------------- | ---------------------------------------------------------------------------- |
| `backend`                  | - (inferred)            | Selects the backend explicitly: `estimate`, `passthrough`, or `vllm`. `vllm` requires `modelName` and rejects `estimate`. `estimate` rejects `vllm` and `modelName`. `passthrough` rejects `vllm`, `modelName`, and `estimate`. Without `backend`, EPP infers `vllm` or `estimate` from `modelName`, `vllm`, and `estimate`. |
| `modelName`                | - (required for `vllm`) | Model for startup probes, model-limit discovery, native gRPC text, and legacy Messages/Responses conversion. Native HTTP rendering retains the effective request model. |
| `vllm.messagesRenderMode`  | `auto`                 | Discover Messages rendering, or force `native` (pass-through) or `legacy` (deprecated conversion). |
| `vllm.responsesRenderMode` | `auto`                 | Discover Responses rendering, or force `native` (pass-through) or `legacy` (deprecated conversion). |
| `vllm.url`                 | `http://localhost:8000` | Base URL of one vLLM render endpoint. Mutually exclusive with `endpointDiscovery`. |
| `vllm.endpointDiscovery`   | unset                   | Use endpoints published by data-layer discovery.                              |
| `vllm.endpointDiscovery.portRules` | empty             | Optional render port mappings; see [Endpoint discovery](#endpoint-discovery). |
| `vllm.endpointDiscovery.loadBalancer.type` | `round-robin` | Selection algorithm: `round-robin` or `session-affinity`. |
| `vllm.endpointDiscovery.loadBalancer.sources` | `[{header: x-session-id}]` | Ordered session ID sources for `session-affinity`. Each entry sets either `header` or `attribute`. Set `producer` for an attribute published under a plugin instance name. |
| `vllm.endpointDiscovery.attemptTimeout` | unset         | Optional positive duration limiting each render attempt, e.g. `1s`. |
| `vllm.endpointDiscovery.discoverModelLimits` | `false` | Probe model context capacity; see [Context limits](#context-limits). |
| `vllm.endpointDiscovery.minModelLen` | `0` | Minimum eligible renderer context capacity. |
| `vllm.endpointDiscovery.contextLimitLabel` | unset | Label supplying a positive context capacity, optionally bounded by probes. |
| `vllm.prefillOnly` | `false` | Use a one-token output budget only for rendering; see [Render-only output budget](#render-only-output-budget). |
| `vllm.omitMMKwargs` | `false` | Ask vLLM to leave processed multimodal tensors out of render responses; see [Render responses without multimodal tensors](#render-responses-without-multimodal-tensors). |
| `vllm.timeout`             | `5s`                    | Completions timeout and minimum Chat/Messages/Responses timeout. Must be a positive duration. |
| `vllm.mmTimeout`           | `30s`                   | Chat/Messages/Responses timeout budget, including multimodal processing. Must be a positive duration. |
| `vllm.caCertPath`          | system CA pool          | PEM CA bundle for verifying the render endpoint when using `https://`.       |
| `vllm.clientCertPath`      | –                       | Client certificate for mTLS with the render endpoint; requires `clientKeyPath`. |
| `vllm.clientKeyPath`       | –                       | Client private key for mTLS; requires `clientCertPath`.                      |
| `vllm.insecureSkipVerify`  | `false`                 | Skip server certificate verification when using `https://`; `caCertPath` is ignored when set. |
| `vllm.circuitBreaker`      | unset                   | Alpha. Skip rendering after consecutive render timeouts; see [Render circuit breaker](#render-circuit-breaker). |
| `vllm.circuitBreaker.consecutiveTimeouts` | `5`      | Consecutive timed-out render calls that open the circuit.                    |
| `vllm.circuitBreaker.openDuration` | `10s`           | Open duration each time the circuit opens from closed.                       |
| `vllm.circuitBreaker.maxOpenDuration` | `2m`         | Cap on the open duration, which doubles on each failed probe.                |

The `estimate` backend tunes multimodal placeholder estimation and optional
online prompt-token calibration (empty uses the defaults below):

| Parameter                          | Default   | Description                                                                |
| ---------------------------------- | --------- | -------------------------------------------------------------------------- |
| `estimate.calibratePromptTokens`   | `false`   | Enable online prompt token-count calibration from completed response usage; see below. |
| `estimate.maxMultimodalTokens`     | `32768`   | Placeholder budget for all multimodal assets in one request (0 = default, negative rejected at startup, hard ceiling `1048576`). |
| `estimate.image.mode`              | `dynamic` | `dynamic` (width×height/factor) or `static` (a constant per-image count).  |
| `estimate.image.defaultResolution` | 640×360   | Dynamic-mode fallback when an image's dimensions can't be decoded.         |
| `estimate.image.dynamic.factor`    | `1024`    | Dynamic-mode pixels-per-placeholder-token divisor.                         |
| `estimate.image.static.staticToken`| –         | Static-mode per-image placeholder count.                                   |

Video estimation is `min(frames × tokensPerFrame, maxVideoTokens)`. The per-frame
token count and the frame count are configured independently, so the two common
model shapes are mode combinations: qwen3 is `tokensPerFrame.mode=dynamic` +
`frames.mode=sampled`; gemma4 is `tokensPerFrame.mode=static` +
`frames.mode=strided`. Video duration, resolution, and source FPS come from the
`x-llm-d-video-*` request headers below when present; otherwise each falls back to
its config value and then the built-in default. Headers are request-level, so they
apply to every video in the request.

| Request header                  | Format          | Description                                     |
| ------------------------------- | --------------- | ----------------------------------------------- |
| `x-llm-d-video-duration-seconds`| float seconds   | Video length; overrides `defaultDuration`.      |
| `x-llm-d-video-resolution`      | `WIDTHxHEIGHT`  | Frame resolution; overrides `defaultResolution`.|
| `x-llm-d-video-fps`             | float           | Source frame rate; overrides `frames.strided.defaultSourceFPS` (strided mode). |

| Parameter                             | Default   | Description                                                                                                                                                 |
| ------------------------------------- | --------- |-------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `estimate.video.tokensPerFrame.mode`  | `dynamic` | `dynamic` (width×height/factor) or `static` (a constant per-frame count).                                                                                   |
| `estimate.video.tokensPerFrame.dynamic.factor`| `1024` | Dynamic-mode pixels-per-placeholder-token divisor.                                                                                                          |
| `estimate.video.tokensPerFrame.static.numTokensPerFrame` | – | Static-mode per-frame placeholder count.                                                                                                                    |
| `estimate.video.frames.mode`          | `sampled` | `sampled` (clamp(duration×sampleFPS, minFrames, maxFrames) / temporalPatchSize) or `strided` (clamp(duration×sourceFPS/frameStride, minFrames, maxFrames)). |
| `estimate.video.frames.minFrames`     | –         | Sampled/strided frame floor (0 = none). Models a processor's minimum frames.                                                                                |
| `estimate.video.frames.maxFrames`     | –         | Sampled/strided frame cap (0 = uncapped).                                                                                                                   |
| `estimate.video.frames.sampled.sampleFPS`     | `2`       | Sampled-mode sampling rate.                                                                                                                                 |
| `estimate.video.frames.sampled.temporalPatchSize` | –     | Sampled-mode: merge every N sampled frames into one token group (qwen3-vl = 2; <2 = no merge).                                                              |
| `estimate.video.frames.strided.defaultSourceFPS` | `24`   | Strided-mode source frame rate; fallback for the `x-llm-d-video-fps` header.                                                                                |
| `estimate.video.frames.strided.frameStride`   | `1`       | Strided-mode divisor: keep every Nth source frame.                                                                                                          |
| `estimate.video.defaultResolution`    | 640×360   | Per-frame resolution for dynamic tokens-per-frame; fallback for the `x-llm-d-video-resolution` header.                                                      |
| `estimate.video.defaultDuration`      | `10`      | Video length in seconds for frame counting; fallback for the `x-llm-d-video-duration-seconds` header.                                                       |
| `estimate.video.maxVideoTokens`       | –         | Overall placeholder cap for a video (0 = no per-video cap; negative rejected at startup; `estimate.maxMultimodalTokens` still bounds the request).                                                                                                         |

Audio estimation is `min(duration × tokensPerSecond, maxAudioTokens) +
overheadTokens`. Audio towers turn a clip into encoder frames at a fixed rate and
pool them into tokens, so the count follows the clip's length rather than its
payload size. Duration is resolved per clip: the `x-llm-d-audio-duration-seconds`
header wins, then the payload itself — exact for PCM WAV, whose header declares a
byte rate, and payload bytes ÷ the byte rate for anything else — then
`defaultDuration`, which is what a clip carried by reference falls back to.
The rate is the one knob a new tower needs: gemma4's mel front end emits a token
per 40ms of audio (`tokensPerSecond: 25`), Qwen3-Omni's encoder 13 per 1s chunk
(`tokensPerSecond: 13`), and both wrap a clip in begin/end markers
(`overheadTokens: 2`).

| Request header                    | Format        | Description                                                                          |
| --------------------------------- | ------------- | ------------------------------------------------------------------------------------ |
| `x-llm-d-audio-duration-seconds`  | float seconds | Clip length; overrides the payload and `defaultDuration`.                             |
| `x-llm-d-audio-bytes-per-second`  | integer       | Byte rate of this clip's payload; overrides `defaultBytesPerSecond`. Ignored when the payload is PCM WAV or the duration header is set. |

| Parameter                                       | Default   | Description                                                                  |
| ----------------------------------------------- | --------- | ---------------------------------------------------------------------------- |
| `estimate.audio.tokensPerSecond`                | `13`      | The audio tower's placeholder tokens per second of audio.                     |
| `estimate.audio.overheadTokens`                 | `14`      | Constant added to every clip, modeling the prompt template and per-clip markers. |
| `estimate.audio.defaultBytesPerSecond`          | `16000`   | Byte rate used for a non-WAV payload when the request does not declare one (~128kbps). |
| `estimate.audio.defaultDuration`                | `10`      | Clip length in seconds when neither the header nor a payload supplies one.    |
| `estimate.audio.maxAudioTokens`                 | –         | Cap on the tower's tokens for a clip, before `overheadTokens`; use the model's own limit, e.g. 750 for gemma4 (0 = no per-clip cap; negative rejected at startup; `estimate.maxMultimodalTokens` still bounds the request). |

Image sizes and the video and audio headers are declared by the client, so the
backend bounds what they can add. Placeholders stop growing a request once its
multimodal assets reach `estimate.maxMultimodalTokens` (32768 by default), and
any further image, video, or audio part keeps a single placeholder. This bound
applies after the per-modality caps above. Independently, the estimated stream
never grows past 1,048,576 (2^20) tokens, which bounds the memory the placeholder
tokens themselves occupy.

When `estimate.calibratePromptTokens` is `true`, the plugin learns a per-plugin,
per-EPP-replica scale factor (not cross-replica synced; resets on restart, so
cross-replica load sums may briefly mix scales across replicas while warming up
or adapting to workload shifts) as a
token-weighted running average (warmup 10 samples, window 100, per-sample weight
capped at 4096 pseudo-tokens) from naturally completed, successful, single-prompt
text-only LLM responses whose raw byte-packed prompt is at least 64 pseudo-tokens
and whose response reports positive prompt token usage with an actual-to-estimated
ratio in `[0.5, 4.0]` (ratios outside that range are dropped). It publishes the
learned factor on `TokenizedRequest.PromptTokenScale` while leaving `TokenIDs`
and prefix-hash block boundaries unchanged. `inflight-load-producer` applies the
scale to uncached prompt tokens (including `KVGrowthTokens`, so thresholds such as
`maxTokenConcurrency` and `queueThresholdTokens` operate in calibrated engine-token
units); other consumers (`context-length-aware`, `disagg-profile-handler`,
`latency-reporter`, `weighted-fair-share`, `program-aware-fairness`,
`heavy-hitter-tracker`, `predicted-latency-producer`) keep reading unscaled
`TokenCount()`. Pre-tokenized inputs, multimodal requests, multi-prompt completions,
non-LLM endpoints, and requests with omitted or server-side prompt fields
(`documents`, `prompt_embeds`, `truncate_prompt_tokens`, chat
`reasoning`/`reasoning_content`, Responses `previous_response_id`/`conversation`/
`truncation` other than `"disabled"`/unpacked `reasoning` content, or unknown
block types) are excluded from both observation and scaling. Streaming pools need
response usage enabled (for example via `requestHandler.requestStreamUsage: true`
or the engine's forced-usage flag) for streamed requests to contribute samples;
without usage, the scale remains `1.0`. Pools mixing models with different
tokenizers share one scale per plugin instance.

## Failure mode

Per-request errors are returned to the Director, which logs and continues;
downstream scorers fall back to their own paths. A missing selected render
endpoint, render error, or empty token result does not publish token IDs.
Neither Messages mode falls back to the other mode or to estimation.

### Render circuit breaker

A render endpoint that receives more requests than it can render queues them
until every request waits for the full render budget: `vllm.timeout` for
completions and the larger of `vllm.timeout` and `vllm.mmTimeout` (30 seconds
by default) for Chat, Messages, and Responses. Each of those requests then
routes without token IDs.

Set `vllm.circuitBreaker: {}` to skip rendering instead of waiting. Each
render path (completions, Chat, Messages, and Responses) has its own breaker
per plugin instance, because the paths have different render budgets. A
breaker counts render calls after the retry on an alternate discovered
endpoint:

- `consecutiveTimeouts` timed-out render calls in a row open the circuit. A
  successful render call resets the count. Other failures and caller
  cancellations neither count nor reset it, because they return without
  waiting for the budget.
- While the circuit is open, `Produce` skips rendering and returns without
  token IDs and without an error, so producers that require the tokenized
  prompt still run and take their no-token path.
- After the open duration, one request renders with its normal budget while
  the others keep skipping. A timeout opens the circuit again with twice the
  open duration, up to `maxOpenDuration`. Caller cancellation keeps the
  circuit half-open so the next admitted request probes. Any other outcome
  closes it, and the next trip opens it for `openDuration` again. The probe is
  a real request because it carries the client's `Authorization` header.
- A render call admitted before the last state change, such as one in flight
  when the circuit opened, does not change the circuit when it completes.

Warmup and render-mode discovery probes bypass the breaker. The breaker bounds
the latency that an overloaded render endpoint adds; it does not add render
capacity. While it is open, those requests are scored without token IDs.

```yaml
vllm:
  circuitBreaker:
    consecutiveTimeouts: 5
    openDuration: 10s
    maxOpenDuration: 2m
```

## Deployment

Use a vLLM build exposing the render endpoints selected by the configuration.
Native Messages rendering requires [native `/v1/messages/render` support](https://github.com/vllm-project/vllm/pull/45803).
Native Responses rendering requires [native `/v1/responses/render` support](https://github.com/vllm-project/vllm/pull/50195).
The deprecated `legacy` mode uses `/v1/chat/completions/render` for Messages and Responses.
`vllm launch render <model>` exposes render endpoints without a GPU.
The standalone Rust renderer `vllm-rs render <model>` exposes Completions
and Chat Completions rendering.
For `vllm serve <model>`, set `VLLM_ENABLE_SCALE_OUT_ENDPOINTS=1`.

The renderer can run beside EPP or behind a dedicated Service. Native HTTP
rendering requires it to accept the effective inference model, including
configured served-model aliases and adapters. `modelName` does not replace
those names in native render requests. When the inbound request carries an
`Authorization` header, it is forwarded verbatim on render requests, so an
endpoint started with `--api-key` accepts them; a bad token then fails at
render, the same way it fails at inference.

The startup warmup probe has no inbound request to borrow a credential
from. When `VLLM_API_KEY` is set on the EPP container, the probe sends
`Authorization: Bearer $VLLM_API_KEY`. Request paths do not use the variable;
they keep forwarding the client's `Authorization` header.

```yaml
# EPP pod spec (Python renderer)
containers:
- name: vllm-render
  image: vllm/vllm-openai:latest          # any image shipping `vllm launch render`
  command: ["vllm", "launch", "render"]
  args: ["${MODEL_NAME}", "--port=8000"]
  ports: [{name: render-http, containerPort: 8000}]
  readinessProbe: {httpGet: {path: /health, port: 8000}, periodSeconds: 5}

# EPP pod spec (Rust renderer, ~40x lighter image)
- name: vllm-render
  image: vllm/vllm-rs:latest              # image shipping `vllm-rs render`
  command: ["vllm-rs", "render"]
  args: ["${MODEL_NAME}", "--port=8000"]
  ports: [{name: render-http, containerPort: 8000}]
  readinessProbe: {httpGet: {path: /health, port: 8000}, periodSeconds: 5}
```

Plugin config — sidecar (loopback):

```yaml
- type: token-producer
  parameters:
    modelName: "${MODEL_NAME}"
    vllm:
      url: "http://localhost:8000"       # optional; this is the default
      messagesRenderMode: native
```

Plugin config — dedicated render Service:

```yaml
- type: token-producer
  parameters:
    modelName: "${MODEL_NAME}"
    vllm:
      url: "http://vllm-render.default.svc.cluster.local:8000"
      messagesRenderMode: native
```

Plugin config — dedicated render Service with TLS:

```yaml
- type: token-producer
  parameters:
    modelName: "${MODEL_NAME}"
    vllm:
      url: "https://vllm-render.default.svc.cluster.local:8000"
      messagesRenderMode: native
      caCertPath: "/path/to/ca.crt"
```

The render endpoint must also be serving TLS. When using `vllm launch render`,
pass `--ssl-certfile` and `--ssl-keyfile` so the process listens over HTTPS:

```yaml
containers:
- name: vllm-render
  command: ["vllm", "launch", "render"]
  args:
    - "${MODEL_NAME}"
    - "--port=8000"
    - "--ssl-certfile=/path/to/tls.crt"
    - "--ssl-keyfile=/path/to/tls.key"
```

When the render endpoint requires a key — a `vllm launch render` endpoint
or a `vllm serve` instance started with `--api-key` — start the render
container with the key and expose it to the EPP container via
`VLLM_API_KEY` so the warmup probe authenticates:

```yaml
# vllm-api-key is the same Secret the endpoint reads its --api-key from
containers:
- name: epp
  env:
  - name: VLLM_API_KEY
    valueFrom:
      secretKeyRef:
        name: vllm-api-key
        key: api-key
- name: vllm-render
  image: vllm/vllm-openai:latest
  command: ["vllm", "launch", "render"]
  args:
    - "${MODEL_NAME}"
    - "--port=8000"
    - "--api-key=$(VLLM_API_KEY)"
  env:
  - name: VLLM_API_KEY
    valueFrom:
      secretKeyRef:
        name: vllm-api-key
        key: api-key
```

### Endpoint discovery

Set `vllm.endpointDiscovery: {}` to use discovered inference addresses and
ports with round-robin balancing. Omitted or empty `portRules` keeps each
endpoint's inference port. Use this when `/v1/*/render` is served on the same
listener as inference.

Set `vllm.endpointDiscovery.loadBalancer.type: session-affinity` to keep
requests with the same target model and session ID on the same render
endpoint. Renderers with a tokenizer segment cache can reuse entries across turns.
The picker uses rendezvous hashing over eligible render URLs, so EPP replicas
with the same endpoints agree without sharing session state. A retry selects
the next highest-ranked eligible URL. The first source with a nonblank value
supplies the session ID. If all sources are missing or blank, the picker uses
round-robin. A hot session can concentrate work on one renderer.

To use the same session ID for rendering and scheduling, configure the same
sources on the token producer and the [session affinity scorer](../../../scheduling/scorer/sessionaffinity/README.md).
This example prefers the `x-conversation-id` header and falls back to the
`llm-d-session` cookie extracted by the [session ID producer](../sessionid/README.md).

```yaml
plugins:
  - type: session-id-producer
    parameters:
      cookieName: llm-d-session
  - type: token-producer
    parameters:
      modelName: "${MODEL_NAME}"
      vllm:
        endpointDiscovery:
          loadBalancer:
            type: session-affinity
            sources: &sessionSources
              - header: x-conversation-id
              - attribute: SessionIDDataKey
                producer: session-id-producer
  - type: session-affinity-scorer
    parameters:
      strategy: session_id
      sessionIdConfig:
        sources: *sessionSources
```

When render uses a different listener, configure ordered `portRules`. The
first matching Kubernetes label selector resolves the port as
`basePort` plus the endpoint's zero-based position in the `InferencePool`'s
`targetPorts`, not a port-number difference. For example, a decode endpoint at
index 3 uses render port `8203` with `basePort: 8200`, even when its inference
port is `8003`. When a pod serves several data-parallel ranks behind its port, every rank of a
pod uses the render port of the pod's single target port.

This configuration maps prefill and decode endpoints to separate render port
ranges:

```yaml
- type: token-producer
  parameters:
    modelName: "${MODEL_NAME}"
    vllm:
      endpointDiscovery:
        portRules:
          - selector:
              matchLabels:
                llm-d.ai/role: prefill
            basePort: 8000
          - selector:
              matchLabels:
                llm-d.ai/role: decode
            basePort: 8200
        loadBalancer:
          type: round-robin
```

The Kubernetes discovery path supplies Ready `InferencePool` endpoints and
removes endpoints when their pods become unready or leave the pool. Port rules
map these endpoints; they do not discover extra pods or ranks. Other discovery
plugins feed the same renderer path; `file-discovery`, for example, can supply
explicit render addresses and ports. All selected endpoints must serve the
configured model and expose the render routes. Discovered URLs use HTTP;
nonempty `caCertPath`, `clientCertPath`, or `clientKeyPath`, or
`insecureSkipVerify: true`, are rejected with `endpointDiscovery` at startup.
Use `vllm.url` for an HTTPS endpoint.

Each rule's `basePort` is required and must be between 1 and 65535. An empty or
omitted `selector` matches all endpoints, so a final catch-all rule can provide
a default base port. Nonempty rule lists have no inference-port fallback:
unmatched endpoints and endpoints whose resolved ports are out of range are
excluded, and the data layer logs the error. Invalid selectors and base ports
reject plugin configuration at startup.

Transport failures, attempt timeouts, HTTP 408, HTTP 429, and HTTP 5xx permit
one retry on a different discovered URL. Other HTTP errors return immediately.
Both attempts share the request's render timeout, capped by the caller's
deadline. By default, each attempt can use the full remaining request budget.
Set `vllm.endpointDiscovery.attemptTimeout` to opt into a shorter deadline on
each attempt, including retries. For example, `attemptTimeout: 1s` with
`timeout: 5s` permits retrying a slow endpoint after one second; the alternate
also has at most one second. Choose an attempt timeout that accommodates normal
render latency, including multimodal processing. Without an attempt timeout,
a slow endpoint can consume the request budget and leave no time for a retry.

With no eligible discovered endpoints, rendering returns an error. Render
failures do not remove URLs from subsequent requests. The
[render circuit breaker](#render-circuit-breaker) acts on the renderer as a
whole, not on individual URLs. Retry exclusions preserve round-robin cursor progression
across the eligible endpoint list.

Each named token producer maintains its own endpoint set and balancing state.
Its HTTP/1.1 transport retains up to 16 idle connections per endpoint, with no
global idle-connection cap; idle connections expire after 4 seconds.
Alternative algorithms can be implemented in the tokenizer package through
`endpointLoadBalancer` and registered in `endpointLoadBalancerFactories`.
The picker supplies an independent snapshot without holding its endpoint lock;
algorithms must support concurrent calls to `Pick` and skip excluded URLs.

#### Context limits

Set `vllm.endpointDiscovery.discoverModelLimits: true` to verify each target's
configured model and `max_model_len` through `GET /v1/models`. Unknown targets,
failed probes, and observations older than 90 seconds are excluded. Probes run
every 30 seconds with at most four concurrent requests and a two-second timeout
per target. New endpoints can wait until the next probe cycle. Probes use
`VLLM_API_KEY` when set; they do not use an incoming request's credentials.
The models endpoint verifies model metadata, not render-route availability.

`vllm.endpointDiscovery.minModelLen` sets a nonnegative minimum context capacity
for the renderer pool. It requires model-limit discovery or
`vllm.endpointDiscovery.contextLimitLabel`, which names a metadata label holding
a positive integer capacity. With both sources configured, the smaller limit
applies. Missing or invalid labels exclude the endpoint.

```yaml
vllm:
  endpointDiscovery:
    discoverModelLimits: true
    minModelLen: 265088
    contextLimitLabel: llm-d.ai/render-context-limit
```

These options are unset by default. They select a renderer pool with a known
minimum capacity; they do not route by each request's token count, truncate
prompts, or validate the inference endpoint's capacity. Rendering errors retain
the existing token-producer error behavior.

#### Render-only output budget

Set `vllm.prefillOnly: true` when the renderer should validate the full prompt
without reserving the client's generation budget. The render copy uses
`max_tokens: 1`, caps `max_completion_tokens` and `max_output_tokens` at one
when present, and sets `min_tokens` to zero when present. A Messages render
copy also drops a `thinking` of type `enabled`: vLLM requires its
`budget_tokens` to be less than `max_tokens` and applies it only during
sampling, so the rendered prompt is unchanged. Other `thinking` types stay.
The inference payload, prompt, and requested generation budget are unchanged.
The render copy re-serializes the JSON envelope; nested content such as
messages and tool schemas keeps its key order. This option is false by default
and also works with `vllm.url`.

This avoids rejecting a prompt solely because its requested output would
exceed the renderer's context capacity. The prompt itself must still fit;
this option does not enable partial matching or extend inference context limits.

Requests with a non-null `truncate_prompt_tokens` retain their original output
budget because automatic truncation depends on it. Responses requests with a
`truncation` value other than `"disabled"`, including `null`, retain their
`max_output_tokens` for the same reason.

#### Render responses without multimodal tensors

The producer reads token IDs, `mm_hashes`, and `mm_placeholders` from a render
response. By default vLLM also returns the processed multimodal tensors in
`features.kwargs_data`, which the producer discards and which can reach tens of
megabytes per request. Set `vllm.omitMMKwargs: true` to add
`"return_mm_kwargs": false` and `"mm_payload": "none"` to the render copy, so
vLLM leaves the tensors out and skips serializing them. The inference payload
is unchanged. vLLM v0.32 reads `return_mm_kwargs`; versions with
vllm-project/vllm#61427 read `mm_payload`, which takes precedence. Values the
client sent for either field are overridden. vLLM versions without these fields
ignore them and return the tensors. The option is false by default and works
with `vllm.url` and `vllm.endpointDiscovery`.

A deployment-shaped config that pairs this with `precise-prefix-cache-producer` and `prefix-cache-scorer` is at [`test/e2e/artifacts/config/epp-precise-prefix-cache-config.yaml`](../../../../../../../test/e2e/artifacts/config/epp-precise-prefix-cache-config.yaml); the producer subscribes to each discovered endpoint's KV-event socket.

## Live verification

The live tests use the actual parsers and token producer with a running vLLM
endpoint. They are opt-in and do not call `/tokenize`. Configure
`VLLM_RENDER_TEST_URL`, `VLLM_RENDER_TEST_MODEL`, and `VLLM_RENDER_TEST_ALIAS`.
Use two accepted names for the same model to exercise alias rewrites. Set
`VLLM_RENDER_TEST_AUTHORIZATION` to the full Authorization header when required.
Tool cases require the renderer's tool-choice and tool-parser configuration.

Run the appropriate tests in the builder with these variables forwarded:

- `TestNativeRenderLive`: all three native endpoints, content cases, model
  rewrites, direct render bypass, and exact token comparison after repackaging.
- `TestRenderLiveProtocolHandoff`: real renderer tokens through SGLang, vLLM
  HTTP and gRPC parsers; vLLM gRPC text and Vertex AI Chat rendering. This does
  not contact SGLang or gRPC serving endpoints.
- `TestMessagesDiscoveryLive`: native selection, simulated Chat-only support,
  authentication retry, and model errors. Requires native Messages rendering.
- `TestLegacyMessagesRenderLive`: automatic selection against a Chat-only
  renderer, with text, system, structured text, and tool-schema fixtures.
- `TestRenderServingLive`: set `VLLM_RENDER_TEST_SERVE=1` and point the URL at a
  server supporting both rendering and inference. Five Chat/Completions cases
  compare exact serving prompt IDs. Generate checks supplied IDs and serving
  token counts. Inference is serial and limited to one output token per prompt.

Render-only comparisons do not establish serving parity. These tests do not
cover loaded LoRA adapters, multimodal serving, or a deployed EPP/sidecar path.

---

## Related Documentation
- [Precise Prefix Cache Producer](../preciseprefixcache/README.md)
- [Prefix Cache Scorer](../../../scheduling/scorer/prefix/README.md)
- [Context Length Aware Scorer](../../../scheduling/scorer/contextlengthaware/README.md)
