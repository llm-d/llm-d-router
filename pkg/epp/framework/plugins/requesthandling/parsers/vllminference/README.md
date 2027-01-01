# vLLM Inference gRPC Parser

`vllminference-parser` parses requests and responses for the upstream vLLM gRPC service (`vllm.Inference`).

## Claimed Paths and Protocols

* Path suffixes: `vllm.Inference/Generate`, `vllm.Inference/GenerateStream`
* Protocol: `kubernetes.io/h2c`

`vllminference-parser` does not claim `vllm.Control` RPCs (`GetModelInfo`, `GetServerInfo`, `ListLoras`) or `grpc.health.v1.Health` checks. With `passthrough-parser` after `vllminference-parser`, the EPP forwards the health checks and each method in `requestHandler.grpcAllowedMethods` without payload inspection, and answers the others with `PERMISSION_DENIED`.

## Request and Response Behavior

* The parser accepts single-sequence `GenerateRequest` messages that set `text` or `token_ids`. Requests with `sampling.num_sequences > 1` return `400`.
* On text prompts, the parser operates in `EPP-Text-Text` mode ([#3993](https://github.com/llm-d/llm-d-router/issues/3993)). The tokenizer tokenizes `text` for prefix-cache scoring only. The parser forwards `text` unchanged, does not rewrite `text` to `token_ids`, and does not inject a render fingerprint.
* The EPP drops the client's `kv.kv_transfer_params`, `kv.ec_transfer_params`, `kv.kv_transfer_params_json`, and `kv.ec_transfer_params_json` fields, which name the pod that a worker pulls KV blocks or encoder outputs from, and `kv_hints`, whose actions name a peer the engine connects to ([#4194](https://github.com/llm-d/llm-d-router/issues/4194)). The EPP keeps them when the request carries a valid `x-llm-d-trusted-caller-auth` signature, or when `requestHandler.bodyFieldsSanitizationPolicy` is `trustCaller` without `x-llm-d-unsanitized-body: true`.
* The parser extracts `kv.cache_salt`, `stopping.max_new_tokens`, `PreprocessedMediaFeatures` (`identifier`, `mm_hash`, `offset`, `length`, `modality`), and raw `MediaItem.uuid` values for cache scoring. A modality gets placeholder ranges only when every hashed item of that modality carries `PreprocessedMediaFeatures`.
* When the proxy sends the body of an `encode` call straight to the worker, the parser reads the media hashes from `x-llm-d-mm-hashes` and the model from `x-llm-d-request-model` instead. The EPP accepts both headers only from a trusted caller ([Encode calls without the body](../../../../../../../docs/coordinator_architecture.md#encode-calls-without-the-body)).
* A request with `lora_name` set is routed and scored by the adapter name. A model rewrite targets `lora_name` and leaves `GenerateRequest.model` as the base model. A rewrite to the base model clears `lora_name`.
* The `baseModels` parameter names the pool's base models. With it, a model-rewrite target outside the list is a LoRA adapter: the rewrite sets `lora_name` to the adapter and keeps `GenerateRequest.model` as the base model, which vLLM's gRPC server requires. A request whose `model` is an alias rather than a base model is rewritten to the single configured base model; with several base models and no match, the request fails. A request that sets only `lora_name` keeps its empty `model`, which vLLM accepts. A target in the list rewrites `model` and clears `lora_name`. Without the parameter, a request without `lora_name` always has its `model` field rewritten, which vLLM's gRPC server rejects when the target is an adapter.
* A body with bytes after the single gRPC frame returns `400`.
