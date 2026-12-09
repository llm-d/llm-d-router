# Parsers

This directory contains parser plugins used to parse and understand the payloads of requests and responses. This understanding is key for empowering features like prefix-cache aware request scheduling and response usage tracking.

## Supported Parsers

*   **`openai-parser`**: A parser supporting the [OpenAI API](https://developers.openai.com/api/reference/overview). Along with `anthropic-parser`, `vllmhttp-parser` and `systemone-parser`, it is registered by default if no parsers are explicitly specified.
    *   **Note**: For the [Decisions API](https://developers.openai.com/api/docs/guides/decisions), `POST /v1/decisions`, see [Structured Decisions routing](#structured-decisions-routing-v1decisions-and-v1systemone). SGLang serves its own request format on `/v1/decisions`; the parser forwards it unchanged (and extracts `input` and `questions` when present), so all backends serving this path in a pool must run the same engine.
    *   **Drawback**: For async video generation, `POST /v1/videos`, the status and content requests (`GET /v1/videos/{id}`, `GET /v1/videos/{id}/content`) carry no body and are routed to a random endpoint, so a pool with more than one vLLM-Omni replica needs session affinity. `POST /v1/videos/sync` is unaffected.
*   **`anthropic-parser`**: A parser designed to handle requests for the [Anthropic Messages API](https://docs.anthropic.com/en/api/messages). It supports both standard JSON and streaming SSE responses.
*   **`vllminference-parser`**: Parses requests and responses for the upstream vLLM gRPC service (`vllm.Inference/Generate` and `vllm.Inference/GenerateStream`) in `EPP-Text-Text` and `EPP-Tok-Tok` modes. To forward `vllm.Control` and `grpc.health.v1.Health` RPCs without payload inspection, configure `passthrough-parser` after `vllminference-parser`.
*   **`vllmgrpc-parser`** *(Deprecated in `v1.1.0`, scheduled for removal in `v1.3.0`)*: A parser for the Python [vLLM gRPC API](https://docs.vllm.ai/en/latest/api/vllm/entrypoints/grpc_server/) (`vllm.grpc.engine.VllmEngine`). Use `vllminference-parser` (`vllm.Inference`) instead.
*   **`vllmhttp-parser`**: A parser for vLLM HTTP endpoints that are not part of the OpenAI-compatible API surface — specifically `/inference/v1/generate` (which accepts pre-tokenized prompts and multimodal features). Because it only handles this path, you must also configure `openai-parser` if you want to support OpenAI-compatible paths on the same route.
*   **`systemone-parser`**: A parser for the [System One API](https://docs.typesafe.ai/api), `POST /v1/systemone`.
    *   **Note**: See [Structured Decisions routing](#structured-decisions-routing-v1decisions-and-v1systemone) for prefix-cache and workload-estimation behavior.
*   **`sglanggrpc-parser`**: Parses SGLang's native gRPC `/sglang.api.v1.SglangService/Generate` method. It accepts one prompt per request (`input_ids` or `text`) and rejects batched requests with HTTP 400. Add `passthrough-parser` last in `requestHandler.parsers` to forward other `SglangService` RPCs such as `HealthCheck`.
*   **`sglanghttp-parser`**: Parses SGLang's native HTTP `/generate` endpoint. It accepts one prompt per request as `input_ids` or `text`. It rejects batched prompts, batched media arrays, batched `mm_hashes`, and batched `mm_routing_labels` with HTTP 400. For KV-cache prefix routing, it pairs `mm_routing_labels` with `mm_placeholders`, an llm-d field in expanded engine token positions that SGLang ignores. `mm_placeholders` accepts either a flat array in image, video, audio label order or an object keyed by modality (`image`, `video`, `audio`), with each entry `{"offset": int, "length": int}`. It forwards `mm_hashes` without placeholders for encoder-cache affinity. Configure `openai-parser` alongside it to handle OpenAI-compatible paths on the same route.
*   **`vertexai-parser`**: A parser designed to handle requests for the Vertex AI gRPC API, specifically supporting [PredictionService/ChatCompletions](https://github.com/googleapis/googleapis/blob/89c3153888201c9e80bc5ec78d6ffca0debe6b52/google/cloud/aiplatform/v1beta1/prediction_service.proto#L235). For unsupported Vertex AI APIs, it skips parsing and lets the request pass through without interpretation resulting in routing to a random endpoint.
*   **`passthrough-parser`**: A model-agnostic parser that supports any request format by passing the request body through without interpretation. It claims no paths, so it acts as the fallback for unmatched traffic and is included last in the default parser list. It takes a gRPC call only for a health check or a method in `requestHandler.grpcAllowedMethods`, and the EPP answers every other unmatched gRPC method with `PERMISSION_DENIED`.
    *   **Drawback**: EPP cannot parse the payload, so payload-related scheduling scorers (e.g., `prefix-cache-scorer`) are not supported.

### Structured Decisions routing (`/v1/decisions` and `/v1/systemone`)

*   **Approximate prefix-cache & workload estimation**: Under the default `estimate` `token-producer` backend, approximate prefix-cache scoring hashes the canonicalized shared `input` (`/v1/decisions`) or `state` (`/v1/systemone`), isolated by endpoint protocol, `chat_template_kwargs`, and client `cache_salt`. `inflight-load-producer` estimates prefill cost from the shared context plus per-question `questions` payload bytes and estimates output work from the question count (1 scored label token per question, capped).
*   **Drawback**: Precise prefix-cache routing is not supported: token production is skipped under both the `vllm` `/render` and `passthrough` backends because the engine renders one prompt per question (`inflight-load-producer` still estimates load from payload sizes). Approximate prefix-cache affinity also assumes a causal decoder whose prompt template places the shared `input`/`state` ahead of per-question suffixes; non-causal/bidirectional classifier models or templates placing questions before the shared context do not benefit from cross-request KV prefix reuse.

### Serving mixed vLLM-specific and OpenAI-compatible traffic

`vllmhttp-parser` only parses the `/inference/v1/generate` path. To serve both vLLM-specific and OpenAI-compatible traffic on the same route, configure both `vllmhttp-parser` and `openai-parser` under the `requestHandler.parsers` list.

## Configuration

Parsers are configured via the `requestHandler.parsers` list in the `EndpointPickerConfig` YAML file. You must first instantiate the parser plugin in the `plugins` section, and then reference its name in the `requestHandler.parsers` list.

The EPP resolves incoming request paths to the matching parser using longest-suffix matching. Suffixes are defined by each parser plugin's claims. If a parser does not define specific paths, it acts as a fallback for any unmatched traffic.

Registration stops at the first parser claiming no paths. Any parser listed after it is skipped, so a fallback belongs last.

If no parsers are specified, `openai-parser`, `anthropic-parser`, `vllmhttp-parser`, `systemone-parser`, and `passthrough-parser` are used by default. The trailing `passthrough-parser` means a path none of the others claim is forwarded to the model server without interpretation, and is scheduled without payload-derived signals, rather than rejected with `400`.

An explicit `requestHandler.parsers` list is used as given. It gains no fallback, so a path no listed parser claims is rejected. Add `passthrough-parser` as the last entry to forward that traffic instead.

Here is an example configuration using `vllminference-parser` with `passthrough-parser` for `vllm.Control` and health RPCs:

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
