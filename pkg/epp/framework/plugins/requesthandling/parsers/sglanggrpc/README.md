# SGLang gRPC Parser

`sglanggrpc-parser` parses requests and responses for SGLang's native gRPC service (`sglang.api.v1.SglangService`).

## Claimed Paths and Protocols

* Path suffix: `sglang.api.v1.SglangService/Generate`
* Protocol: `kubernetes.io/h2c`

Other `sglang.api.v1.SglangService` RPCs (`HealthCheck`, `GetModelInfo`, `GetServerInfo`, `ListModels`, `Detokenize`, `Abort`, and HiCache control RPCs) are not claimed by `sglanggrpc-parser`; configure `passthrough-parser` after `sglanggrpc-parser` so unmatched gRPC methods pass through without interpretation.

## Request and Response Behavior

* Accepts single-prompt `GenerateRequest` messages carrying `input_ids.one` or `text.one`. Batched `many` variants return `400`.
* Composes `(extra_key, cache_salt)` identically to `sglanghttp-parser` for prefix-cache isolation.
* Extracts `mm_hashes.one` for multimodal encoder-cache affinity and `sampling_params.one.max_new_tokens` for output-token estimation.
* The parser reads `x-llm-d-mm-hashes` metadata to populate `MultiModalFeatures` when `mm_hashes.one` is absent. When `mm_hashes.one` is present, inline body hashes take precedence. The parser adopts metadata modalities and placeholder spans only when metadata hashes match `mm_hashes.one` in order and every item carries a span. The parser ignores malformed or oversized values.
* Implements `PriorityRewriter` to stamp `GenerateRequest.priority` when `propagatePriority` is enabled.
* Extracts `prompt_tokens`, `completion_tokens`, and `cached_tokens` from terminal `GenerateStreamItem` frames (`meta_info.finish_reason` set). A request with `sampling_params.n > 1` ends with one terminal frame per index; the parser reports the usage of the last terminal frame it sees, so output tokens of the other indexes are not counted.
* Reads requests and response frames at the protobuf wire level: it never decodes a full `GenerateRequest` or `GenerateStreamItem`, so media and token IDs are not copied, the original request bytes are forwarded, and a streamed token frame costs one allocation. A priority rewrite drops any client `priority` field and appends the EPP value in one copy of the request.
