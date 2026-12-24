---
type: Open Question
title: "Multimodal E/P/D failure recovery and M-RoPE decode metadata"
description: "How multimodal E/P/D pipelines in Coordinator recover from KV load, EC load, and receiver-cache miss errors and supply M-RoPE grid metadata to decode when vLLM forbids mixing features with raw sources."
tags: ["project-direction", "coordinator", "multimodal"]
status: draft
sources:
  - { id: "pr-3992-rev-5814392451", resource: "https://github.com/llm-d/llm-d-router/pull/3992#pullrequestreview-5814392451", author: "human:roytman", last_modified: "2026-11-08T08:06:27Z" }
  - { id: "pr-5070-r4849248313", resource: "https://github.com/llm-d/llm-d-router/pull/5070#discussion_r4849248313", author: "human:nilig", last_modified: "2026-12-08T23:24:12Z" }
  - { id: "pr-5070-r4888811503", resource: "https://github.com/llm-d/llm-d-router/pull/5070#discussion_r4888811503", author: "human:roytman", last_modified: "2026-12-11T14:08:44Z" }
  - { id: "pr-5590-rev-6426497304", resource: "https://github.com/llm-d/llm-d-router/pull/5590#pullrequestreview-6426497304", author: "human:ahg-g", last_modified: "2026-12-19T21:39:51Z" }
  - { id: "pr-5705-rev-6466874898", resource: "https://github.com/llm-d/llm-d-router/pull/5705#pullrequestreview-6466874898", author: "human:roytman", last_modified: "2026-12-22T19:18:33Z" }
  - { id: "pr-5859-rev-6487158948", resource: "https://github.com/llm-d/llm-d-router/pull/5859#pullrequestreview-6487158948", author: "human:ahg-g", last_modified: "2026-12-23T21:22:41Z" }
---

# Question

How multimodal E/P/D pipelines in Coordinator recover from KV load failures (`kv_load_failure_policy: recompute` or force-stream retry dropping `kv_transfer_params`), EC load failures, and receiver-cache misses (`multimodal_cache_miss`), and supply M-RoPE grid metadata on decode when `vllm.Inference` and `/inference/v1/generate` forbid mixing `features` with raw or `content_parts` sources.[^pr-3992-rev-5814392451]

# Context

Disaggregated multimodal pipelines withhold raw pixel payloads from decode workers (and sometimes prefill workers) on the happy path. When a KV transfer, EC transfer, or processor-cache lookup fails, any downstream stage that attempts local recomputation lacks the media inputs or `mm_processor_kwargs`/`media_io_kwargs` needed to match render's hashes and placeholder lengths, and M-RoPE models require per-item grid metadata on decode even when KV transfer succeeds (`vllm#64997`).[^pr-3992-rev-5814392451]

Inspection of upstream vLLM's Rust gRPC frontend (`rust/src/server/src/grpc/media.rs` and `inference.rs`) during #5070 established that `media.rs` rejects `features` items without `kwargs` (`"cache-only features are unsupported"`) and items without `source`, invalidating metadata-only `MediaItem` frames while `inference.rs` drops `ec_transfer_params` when `do_remote_prefill` is set.[^pr-5070-r4849248313][^pr-5070-r4888811503] Subsequent merged PRs closed the happy-path forwarding gaps on `main`: #5590 forwards `ec_transfer_params` on HTTP `encode -> decode` in `pkg/coordinator/steps/decode.go`;[^pr-5590-rev-6426497304] #5705 removed `vllmwire.MediaMetadataOnly` from `pkg/common/grpc/vllm/vllmwire/frame.go` and switched every `pkg/coordinator/steps/vllm_grpc.go` stage (`conditional-decode`, `encode`, `prefill`, `decode`) and sidecar vLLM gRPC call to send full or `PreparedPrompt` media (and #5899 then removed the unused `MediaMode` selector from `vllmwire`), forwarding encoder `PromptInfo.media` (`ec_items`) with expanded token IDs to downstream stages and falling back to full media when descriptors or remote blocks are incomplete or the last prompt token needs media;[^pr-5705-rev-6466874898] and #5859 added the `x-llm-d-mm-placeholder-spans` header format, parser, and ingress/EPP stripping (`pkg/common/request/mm_placeholder_spans.go`) for Coordinator to pass collapsed multimodal placeholder spans to EPP on `/inference/v1/generate` calls carrying raw media.[^pr-5859-rev-6487158948] Recovery from KV/EC load failures and receiver-cache misses, per-request `mm_processor_kwargs`/`media_io_kwargs` propagation (`vllm#65841`), and M-RoPE decode grid metadata (`vllm#64997`) remain open.[^pr-3992-rev-5814392451]

# Positions

- **Position A**: Require `kv_load_failure_policy: fail` on multimodal pools and have the Coordinator restart the pipeline from `encode` on retryable KV, EC, or receiver-cache miss errors.[^pr-3992-rev-5814392451]
- **Position B**: Pass fallback EC handles or tensors (along with `mm_processor_kwargs` and `media_io_kwargs`, `vllm#65841`, plus `ec_items` alongside media on E/P/D decode) to stages that may recompute or prepare prompts locally.[^pr-3992-rev-5814392451][^pr-5070-r4888811503]
- **Position C**: Carry a `"source"` byte rider keyed by `mm_hash` that workers read only on a miss (`vllm#46722`, `#53169`), paired with metadata-only `MediaItem` grids for M-RoPE decode (`vllm#64997`), contingent on upstream vLLM's Rust frontend accepting metadata-only grids without requiring `features.kwargs` and `source` (the incompatibility that caused #5705 to delete `vllmwire.MediaMetadataOnly` and #5899 to remove `MediaMode`).[^pr-3992-rev-5814392451][^pr-5070-r4888811503][^pr-5705-rev-6466874898]

# Resolution criteria

Record the supported per-stage recovery contract, `mm_processor_kwargs`/`media_io_kwargs` propagation, and M-RoPE decode metadata shape across Coordinator and upstream vLLM (covering both `encode -> prefill` and `encode -> prefill -> decode`), then graduate this file to `decisions/`.

[^pr-3992-rev-5814392451]: [#3992](https://github.com/llm-d/llm-d-router/pull/3992#pullrequestreview-5814392451) (human:roytman)
[^pr-5070-r4849248313]: [#5070](https://github.com/llm-d/llm-d-router/pull/5070#discussion_r4849248313) (human:nilig)
[^pr-5070-r4888811503]: [#5070](https://github.com/llm-d/llm-d-router/pull/5070#discussion_r4888811503) (human:roytman)
[^pr-5590-rev-6426497304]: [#5590](https://github.com/llm-d/llm-d-router/pull/5590#pullrequestreview-6426497304) (human:ahg-g)
[^pr-5705-rev-6466874898]: [#5705](https://github.com/llm-d/llm-d-router/pull/5705#pullrequestreview-6466874898) (human:roytman)
[^pr-5859-rev-6487158948]: [#5859](https://github.com/llm-d/llm-d-router/pull/5859#pullrequestreview-6487158948) (human:ahg-g)
