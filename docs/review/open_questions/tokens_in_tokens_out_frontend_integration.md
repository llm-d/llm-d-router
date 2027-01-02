---
type: Open Question
title: "Tokens-in/tokens-out engine frontend deployment topology and parity"
description: "Co-located native sidecar deployment in the Coordinator pod settled; remaining open questions cover token-array /v1/completions routing, per-request multimodal processor overrides, SGLang LoRA, and multi-model frontend cardinality."
tags: ["project-direction", "coordinator", "tokenization"]
status: draft
sources:
  - { id: "issue-3617-ic-6561705466", resource: "https://github.com/llm-d/llm-d-router/issues/3617#issuecomment-6561705466", author: "human:ahg-g", last_modified: "2026-11-01T17:57:12Z" }
  - { id: "issue-3617-ic-7131341022", resource: "https://github.com/llm-d/llm-d-router/issues/3617#issuecomment-7131341022", author: "human:elevran", last_modified: "2026-11-24T12:22:09Z" }
  - { id: "issue-3617-ic-7379452951", resource: "https://github.com/llm-d/llm-d-router/issues/3617#issuecomment-7379452951", author: "human:hickeyma", last_modified: "2026-12-03T13:11:43Z" }
  - { id: "pr-3992-rev-6413316348", resource: "https://github.com/llm-d/llm-d-router/pull/3992#pullrequestreview-6413316348", author: "human:roytman", last_modified: "2026-12-18T21:20:25Z" }
  - { id: "pr-5039-rev-6479313873", resource: "https://github.com/llm-d/llm-d-router/pull/5039#pullrequestreview-6479313873", author: "human:ahg-g", last_modified: "2026-12-23T12:37:40Z" }
---

# Question

How remaining tokenize-once-at-ingress (`Coord-Text-Tok` / `Loopback`) parity gaps resolve across vLLM and SGLang (#3991, #4838, #4839): routing token-array `POST /v1/completions` through `Loopback` vs worker HTTP, propagating per-request multimodal processor overrides, SGLang LoRA support, and multi-model frontend cardinality.[^issue-3617-ic-7379452951][^pr-3992-rev-6413316348]

# Context

RFC #3617 closed (2026-12-16) and merged PRs #3992 (`docs/tokenize-once-at-ingress.md`), #4347 (vLLM Loopback), #5106 (SGLang Loopback M0), and #5039 (Kubernetes native sidecar Helm support) settled Position A's co-located deployment over loopback TCP (`127.0.0.1`), scaling Coordinator and sidecar together via `ContainerResource` HPA, and settled revision-label skew protection over dropped `render_fingerprint` (see also [vLLM Coord-Text-Tok Loopback frontend over dropped StageRPC UDS path](../decisions/vllm_coord_text_tok_loopback_over_stage_rpc.md)).[^issue-3617-ic-6561705466][^issue-3617-ic-7131341022][^pr-5039-rev-6479313873] Remaining parity questions under #3991, #4838, and #4839 cover whether token-array `POST /v1/completions` stays an interim worker HTTP route (#4347) or routes through `Loopback` for gRPC-only pools, per-request multimodal processor overrides (`mm_processor_kwargs`, `media_io_kwargs`, SGLang `MediaRef` hints) rejected by `vllm-rs` and dropped by SGLang Rust, and per-engine `/tokenize` vs `/v1/tokenize` mapping, SGLang LoRA, and multi-model frontend cardinality.[^pr-3992-rev-6413316348]

# Positions

- **Position A**: Route token-array `POST /v1/completions` through `Loopback` (enabling gRPC-only worker pools without HTTP ports) and carry per-request multimodal processor overrides on `Generate` calls with strict lowering until frontends support them.[^pr-3992-rev-6413316348]
- **Position B**: Keep interim worker HTTP routes for token-array `/v1/completions` (#4347) and per-engine path mappings while upstream `vllm-rs` and `sgl-router` parity closes under #4838 and #4839.[^pr-3992-rev-6413316348]

# Resolution criteria

Settle token-array `/v1/completions` gRPC-pool routing, multimodal kwargs propagation, and SGLang LoRA/multi-model scope in #3991, #4838, and #4839, then graduate this file to `decisions/`.

[^issue-3617-ic-6561705466]: [#3617](https://github.com/llm-d/llm-d-router/issues/3617#issuecomment-6561705466) (human:ahg-g)
[^issue-3617-ic-7131341022]: [#3617](https://github.com/llm-d/llm-d-router/issues/3617#issuecomment-7131341022) (human:elevran)
[^issue-3617-ic-7379452951]: [#3617](https://github.com/llm-d/llm-d-router/issues/3617#issuecomment-7379452951) (human:hickeyma)
[^pr-3992-rev-6413316348]: [#3992](https://github.com/llm-d/llm-d-router/pull/3992#pullrequestreview-6413316348) (human:roytman)
[^pr-5039-rev-6479313873]: [#5039](https://github.com/llm-d/llm-d-router/pull/5039#pullrequestreview-6479313873) (human:ahg-g)
