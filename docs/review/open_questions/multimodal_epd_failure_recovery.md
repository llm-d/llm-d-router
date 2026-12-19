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
---

# Question

How multimodal E/P/D pipelines in Coordinator recover from KV load failures (`kv_load_failure_policy: recompute` or force-stream retry dropping `kv_transfer_params`), EC load failures, and receiver-cache misses (`multimodal_cache_miss`), and supply M-RoPE grid metadata on decode when `vllm.Inference` and `/inference/v1/generate` forbid mixing `features` with raw or `content_parts` sources.[^pr-3992-rev-5814392451]

# Context

Disaggregated multimodal pipelines withhold raw pixel payloads from decode workers (and sometimes prefill workers) on the happy path. When a KV transfer, EC transfer, or processor-cache lookup fails, any downstream stage that attempts local recomputation lacks the media inputs or `mm_processor_kwargs`/`media_io_kwargs` needed to match render's hashes and placeholder lengths, and M-RoPE models require per-item grid metadata on decode even when KV transfer succeeds (`vllm#64997`).[^pr-3992-rev-5814392451]

Merged PR #5070 fixed P/D decode after prefill (without encode) by sending `MediaAll`, while leaving decode after encode and prefill on `MediaNone` as a tracked gap.[^pr-5070-r4849248313][^pr-5070-r4888811503] Inspection of upstream vLLM's Rust gRPC frontend (`rust/src/server/src/grpc/media.rs` and `inference.rs`) shows that `media.rs` rejects `features` items without `kwargs` (`"cache-only features are unsupported"`) and items without `source`, both of which `vllmwire.MediaMetadataOnly` produces.[^pr-5070-r4849248313][^pr-5070-r4888811503] That invalidates `MediaMetadataOnly` for both decode after E/P and prefill after encode (which currently sends `MediaMetadataOnly`), while `inference.rs` uses EC metadata to prepare the prompt on decode and drops `ec_transfer_params` when `do_remote_prefill` is set, pointing toward sending media plus `ec_items` instead of `MediaNone` or `MediaMetadataOnly`.[^pr-5070-r4888811503]

# Positions

- **Position A**: Require `kv_load_failure_policy: fail` on multimodal pools and have the Coordinator restart the pipeline from `encode` on retryable KV, EC, or receiver-cache miss errors.[^pr-3992-rev-5814392451]
- **Position B**: Pass fallback EC handles or tensors (along with `mm_processor_kwargs` and `media_io_kwargs`, `vllm#65841`, plus `ec_items` alongside media on E/P/D decode) to stages that may recompute or prepare prompts locally.[^pr-3992-rev-5814392451][^pr-5070-r4888811503]
- **Position C**: Carry a `"source"` byte rider keyed by `mm_hash` that workers read only on a miss (`vllm#46722`, `#53169`), paired with metadata-only `MediaItem` grids for M-RoPE decode (`vllm#64997`), noting that `vllmwire.MediaMetadataOnly` as currently shaped is rejected by vLLM's Rust frontend for lacking `features.kwargs` and `source`.[^pr-3992-rev-5814392451][^pr-5070-r4888811503]

# Resolution criteria

Record the supported per-stage recovery contract and M-RoPE decode metadata shape across Coordinator and upstream vLLM (covering both `encode -> prefill` and `encode -> prefill -> decode`), then graduate this file to `decisions/`.

[^pr-3992-rev-5814392451]: [#3992](https://github.com/llm-d/llm-d-router/pull/3992#pullrequestreview-5814392451) (human:roytman)
[^pr-5070-r4849248313]: [#5070](https://github.com/llm-d/llm-d-router/pull/5070#discussion_r4849248313) (human:nilig)
[^pr-5070-r4888811503]: [#5070](https://github.com/llm-d/llm-d-router/pull/5070#discussion_r4888811503) (human:roytman)
