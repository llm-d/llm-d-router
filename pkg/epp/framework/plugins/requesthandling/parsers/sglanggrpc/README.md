# SGLang gRPC Parser

`sglanggrpc-parser` parses requests and responses for SGLang's native gRPC service (`sglang.api.v1.SglangService`).

## Claimed Paths and Protocols

* Path suffix: `sglang.api.v1.SglangService/Generate`
* Protocol: `kubernetes.io/h2c`

Other `sglang.api.v1.SglangService` RPCs (`HealthCheck`, `GetModelInfo`, `GetServerInfo`, `ListModels`, `Detokenize`, `Abort`, and HiCache control RPCs) are not claimed by `sglanggrpc-parser`. With `passthrough-parser` after `sglanggrpc-parser`, the EPP forwards `HealthCheck` and each method in `requestHandler.grpcAllowedMethods` without interpretation, and answers the others with `PERMISSION_DENIED`.

The EPP drops the client's `bootstrap_host`, `bootstrap_port`, `bootstrap_room`, `routed_dp_rank`, and `disagg_prefill_dp_rank` fields, which name the prefill worker or pin a data-parallel rank, and `kv_hints`, which carries KV cache actions for the worker. The EPP keeps them when the request carries a valid `x-llm-d-trusted-caller-auth` signature, or when `requestHandler.bodyFieldsSanitizationPolicy` is `trustCaller` without `x-llm-d-unsanitized-body: true`.

## Request and Response Behavior

* Accepts single-prompt `GenerateRequest` messages carrying `input_ids.one` or `text.one`. Batched `many` variants return `400`.
* Composes `(extra_key, cache_salt)` identically to `sglanghttp-parser` for prefix-cache isolation.
* Extracts `mm_hashes.one` for multimodal encoder-cache affinity and `sampling_params.one.max_new_tokens` for output-token estimation.
* Implements `PriorityRewriter` to stamp `GenerateRequest.priority` when `propagatePriority` is enabled.
* Extracts `prompt_tokens`, `completion_tokens`, and `cached_tokens` from terminal `GenerateStreamItem` frames (`meta_info.finish_reason` set). For `sampling_params.n > 1`, `ParseResponse` records each finished sample index in `ParsedResponse.SampleCompletionTokens` so the EPP response handler sums completion tokens across chunks.
* Reads requests and response frames at the protobuf wire level: it never decodes a full `GenerateRequest` or `GenerateStreamItem`, so media and token IDs are not copied, the original request bytes are forwarded, and a streamed token frame costs one allocation. A priority rewrite drops any client `priority` field and appends the EPP value in one copy of the request.
