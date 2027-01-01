# Parsers

This directory contains parser plugins used to parse and understand the payloads of requests and responses. This understanding is key for empowering features like prefix-cache aware request scheduling and response usage tracking.

## Supported Parsers

*   **`openai-parser`**: A parser supporting the [OpenAI API](https://developers.openai.com/api/reference/overview). Along with `anthropic-parser`, `vllmhttp-parser`, `systemone-parser`, and `passthrough-parser`, it is registered by default if no parsers are explicitly specified.
    *   **Drawback**: For the [Decisions API](https://developers.openai.com/api/docs/guides/decisions), `POST /v1/decisions`, the engine renders the prompts, so prefix-cache-aware scorers get no signal for these requests.
    *   **Drawback**: For async video generation, `POST /v1/videos`, the status and content requests (`GET /v1/videos/{id}`, `GET /v1/videos/{id}/content`) carry no body and are routed to a random endpoint, so a pool with more than one vLLM-Omni replica needs session affinity. `POST /v1/videos/sync` is unaffected.
    *   **Note**: SGLang serves its own request format on `/v1/decisions`. The parser forwards it unchanged, so all backends serving this path in a pool must run the same engine.
*   **`anthropic-parser`**: A parser designed to handle requests for the [Anthropic Messages API](https://docs.anthropic.com/en/api/messages). It supports both standard JSON and streaming SSE responses.
*   **`vllminference-parser`**: Parses requests and responses for the upstream vLLM gRPC service (`vllm.Inference/Generate` and `vllm.Inference/GenerateStream`) in `EPP-Text-Text` and `EPP-Tok-Tok` modes. With `passthrough-parser` configured after `vllminference-parser`, the EPP forwards `grpc.health.v1.Health` RPCs automatically, and forwards `vllm.Control` RPCs listed by full method name in `requestHandler.grpcAllowedMethods` without payload inspection.
*   **`vllmgrpc-parser`** *(Deprecated in `v1.1.0`, scheduled for removal in `v1.3.0`)*: A parser for the Python [vLLM gRPC API](https://docs.vllm.ai/en/latest/api/vllm/entrypoints/grpc_server/) (`vllm.grpc.engine.VllmEngine`). Use `vllminference-parser` (`vllm.Inference`) instead.
*   **`vllmhttp-parser`**: A parser for vLLM HTTP endpoints that are not part of the OpenAI-compatible API surface — specifically `/inference/v1/generate` (which accepts pre-tokenized prompts and multimodal features). Because it only handles this path, you must also configure `openai-parser` if you want to support OpenAI-compatible paths on the same route.
*   **`systemone-parser`**: A parser for the [System One API](https://docs.typesafe.ai/api), `POST /v1/systemone`.
    *   **Drawback**: The engine renders the prompts, so prefix-cache-aware scorers get no signal for these requests.
*   **`sglanggrpc-parser`**: Parses SGLang's native gRPC `/sglang.api.v1.SglangService/Generate` method. It accepts one prompt per request (`input_ids` or `text`) and rejects batched requests with HTTP 400. Add `passthrough-parser` last in `requestHandler.parsers` to forward other `SglangService` RPCs such as `HealthCheck`.
*   **`sglanghttp-parser`**: Parses SGLang's native HTTP `/generate` endpoint. It parses one prompt per request as `input_ids` or `text`. It validates a batch of prompts (`text` as an array of non-empty strings, or `input_ids` as an array of token-ID arrays) and forwards it without prefix-cache routing or tokenization. Model and priority rewrites and transfer-field sanitization apply to a batch, and per-prompt `cache_salt` and `extra_key` lists are forwarded to SGLang. For a single prompt, it rejects batched media arrays, batched `mm_hashes`, and batched `mm_routing_labels` with HTTP 400. For KV-cache prefix routing, it pairs `mm_routing_labels` with `mm_placeholders`, an llm-d field in expanded engine token positions that SGLang ignores. `mm_placeholders` accepts either a flat array in image, video, audio label order or an object keyed by modality (`image`, `video`, `audio`), with each entry `{"offset": int, "length": int}`. It forwards `mm_hashes` without placeholders for encoder-cache affinity. Configure `openai-parser` alongside it to handle OpenAI-compatible paths on the same route.
*   **`vertexai-parser`**: A parser designed to handle requests for the Vertex AI gRPC API, specifically supporting [PredictionService/ChatCompletions](https://github.com/googleapis/googleapis/blob/89c3153888201c9e80bc5ec78d6ffca0debe6b52/google/cloud/aiplatform/v1beta1/prediction_service.proto#L235), `PredictionService/StreamRawPredict`, and `PredictionService/RawPredict`. Other Vertex AI gRPC methods are not claimed by `vertexai-parser`; the EPP rejects them with `PERMISSION_DENIED` unless each full method name is listed in `requestHandler.grpcAllowedMethods` and `passthrough-parser` is configured as the fallback.
*   **`vertexai-rest-parser`** (alpha): The HTTP counterpart of `vertexai-parser`, for the Vertex AI prediction REST API as a Vertex AI dedicated endpoint forwards it: `:predict`, `:rawPredict`, `:streamRawPredict`, `/chat/completions`, and the path segment `invoke` (Vertex AI invoke forwards an arbitrary, container-defined sub-path). Requests identified as OpenAI API calls are parsed (and rejected if invalid); any other request is forwarded unchanged as an opaque response, so it is still load-balanced on in-flight load. It serves `http` pools only; use `vertexai-parser` for gRPC on `kubernetes.io/h2c` pools.
*   **`passthrough-parser`**: A model-agnostic parser that supports any request format by passing the request body through without interpretation. It claims no paths, so it acts as the fallback for unmatched traffic and is included last in the default parser list. It takes a gRPC call only for a health check or a method in `requestHandler.grpcAllowedMethods`, and the EPP answers every other unmatched gRPC method with `PERMISSION_DENIED`.
    *   **Drawback**: EPP cannot parse the payload, so payload-related scheduling scorers (e.g., `prefix-cache-scorer`) are not supported.

### Serving mixed vLLM-specific and OpenAI-compatible traffic

`vllmhttp-parser` only parses the `/inference/v1/generate` path. To serve both vLLM-specific and OpenAI-compatible traffic on the same route, configure both `vllmhttp-parser` and `openai-parser` under the `requestHandler.parsers` list.

## Configuration

Parsers are configured via the `requestHandler.parsers` list in the `EndpointPickerConfig` YAML file. You must first instantiate the parser plugin in the `plugins` section, and then reference its name in the `requestHandler.parsers` list.

The EPP resolves each incoming request path to a parser from the parsers' claims, in a fixed order:

1. **Path segments.** A parser can claim a path segment (`Claims.PathSegments`, e.g. `invoke`), which matches any path containing `/<segment>/` followed by anything. Use it for APIs that forward an arbitrary, caller-defined sub-path, where a suffix carries no meaning. A segment claim owns every path below it, so it is checked before any suffix claim; if segments of several parsers match, the one that occurs first in the path wins.
2. **Path suffixes.** Otherwise the longest matching suffix claim (`Claims.Paths`) wins, regardless of registration order.
3. **Fallback.** If no claim matches, a parser that claims neither paths nor segments acts as the fallback.

The EPP logs a warning at startup when two parsers make the identical claim, since only the first registered of them can ever match it.

Registration stops at the first parser claiming no paths or segments. Any parser listed after it is skipped, so a fallback belongs last.

If no parsers are specified, `openai-parser`, `anthropic-parser`, `vllmhttp-parser`, `systemone-parser`, and `passthrough-parser` are used by default. The trailing `passthrough-parser` forwards unmatched HTTP paths in the built-in client route allowlist or `requestHandler.httpAllowedPaths` and unmatched gRPC methods in the built-in health checks or `requestHandler.grpcAllowedMethods` without payload-derived signals; unlisted HTTP paths are rejected with `403` and unlisted gRPC methods with `PERMISSION_DENIED`.

An explicit `requestHandler.parsers` list is used as given. It gains no fallback, so a path no listed parser claims is rejected. Add `passthrough-parser` as the last entry (and list non-default HTTP paths or gRPC methods in `requestHandler.httpAllowedPaths` or `requestHandler.grpcAllowedMethods`) to forward that traffic instead.

Here is an example configuration using `vllminference-parser` with `passthrough-parser` for `/vllm.Control/GetModelInfo` and health RPCs:

```yaml
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: maxScore
  type: max-score-picker
- name: vllmInferenceParser
  type: vllminference-parser
- name: passthroughParser
  type: passthrough-parser
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: maxScore
requestHandler:
  parsers:
  - pluginRef: vllmInferenceParser
  - pluginRef: passthroughParser
  grpcAllowedMethods:
  - /vllm.Control/GetModelInfo
```

Configuration using both `vllmhttp-parser` and `openai-parser` (enables `/inference/v1/generate` while keeping OpenAI-compatible paths working):

```yaml
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: maxScore
  type: max-score-picker
- name: vllmhttpParser
  type: vllmhttp-parser
- name: openaiParser
  type: openai-parser
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: maxScore
requestHandler:
  parsers:
  - pluginRef: vllmhttpParser
  - pluginRef: openaiParser
```

Configuration with multiple parsers (e.g. OpenAI and Anthropic API support on the same route):

```yaml
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: maxScore
  type: max-score-picker
- name: openaiParser
  type: openai-parser
- name: anthropicParser
  type: anthropic-parser
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: maxScore
requestHandler:
  parsers:
  - pluginRef: openaiParser
  - pluginRef: anthropicParser
```
