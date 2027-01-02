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
*   **`kservev2-parser`** *(Alpha; requires `--allow-experimental-plugins`)*: Parses KServe v2 gRPC inference RPCs (`inference.GRPCInferenceService/ModelInfer` and single-request half-close decoupled `inference.GRPCInferenceService/ModelStreamInfer`) at the protobuf wire level, defaulting to Triton TensorRT-LLM tensor names (`input_ids`, `text_input`, `input_lengths`, `request_output_len`). Populates `TokenizedRequest` directly from `input_ids` to bypass re-tokenization, exposes `text_input` via `Generate.Text`, maps `request_output_len` to `MaxOutputTokens`, and counts non-error decoupled stream frames in `StreamedEvents`. Pair with a trailing `passthrough-parser` and `requestHandler.grpcAllowedMethods` for unclaimed KServe/Triton health and metadata RPCs.
*   **`passthrough-parser`**: A model-agnostic parser that supports any request format by passing the request body through without interpretation. It claims no paths, so it acts as the fallback for unmatched traffic and is included last in the default parser list. It takes a gRPC call only for a health check or a method in `requestHandler.grpcAllowedMethods`, and the EPP answers every other unmatched gRPC method with `PERMISSION_DENIED`.
    *   **Drawback**: EPP cannot parse the payload, so payload-related scheduling scorers (e.g., `prefix-cache-scorer`) are not supported.

### Serving mixed vLLM-specific and OpenAI-compatible traffic

`vllmhttp-parser` only parses the `/inference/v1/generate` path. To serve both vLLM-specific and OpenAI-compatible traffic on the same route, configure both `vllmhttp-parser` and `openai-parser` under the `requestHandler.parsers` list.

## Configuration

Parsers are configured via the `requestHandler.parsers` list in the `EndpointPickerConfig` YAML file. You must first instantiate the parser plugin in the `plugins` section, and then reference its name in the `requestHandler.parsers` list.

The EPP resolves incoming request paths to the matching parser using longest-suffix matching. Suffixes are defined by each parser plugin's claims. If a parser does not define specific paths, it acts as a fallback for any unmatched traffic.

Registration stops at the first parser claiming no paths. Any parser listed after it is skipped, so a fallback belongs last.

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
