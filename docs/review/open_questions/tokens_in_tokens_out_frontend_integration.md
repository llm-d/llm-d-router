---
type: Open Question
title: "Tokens-in/tokens-out engine frontend deployment topology and parity"
description: "Whether native tokens-in/tokens-out engine Rust frontends deploy co-located in the Coordinator pod or as an independently scalable service, alongside multi-model topology and vLLM/SGLang parity."
tags: ["project-direction", "coordinator", "tokenization"]
status: draft
sources:
  - { id: "issue-3617-ic-6561705466", resource: "https://github.com/llm-d/llm-d-router/issues/3617#issuecomment-6561705466", author: "human:ahg-g", last_modified: "2026-11-01T17:57:12Z" }
  - { id: "issue-3617-ic-7131341022", resource: "https://github.com/llm-d/llm-d-router/issues/3617#issuecomment-7131341022", author: "human:elevran", last_modified: "2026-11-24T12:22:09Z" }
  - { id: "issue-3617-ic-7379452951", resource: "https://github.com/llm-d/llm-d-router/issues/3617#issuecomment-7379452951", author: "human:hickeyma", last_modified: "2026-12-03T13:11:43Z" }
---

# Question

How native tokens-in/tokens-out (tokenize-once at ingress) deploys, isolates, and scales engine Rust frontends with the Coordinator across vLLM and SGLang, including single-pod co-location versus independent frontend scaling and multi-model frontend cardinality.[^issue-3617-ic-6561705466][^issue-3617-ic-7131341022][^issue-3617-ic-7379452951]

# Context

While vLLM protocol mode settled on Loopback over dropped StageRPC (see [vLLM Coord-Text-Tok Loopback frontend over dropped StageRPC UDS path](../decisions/vllm_coord_text_tok_loopback_over_stage_rpc.md)), RFC #3617 remains open across both vLLM and SGLang (tracked with #3991, #4838, and #4839) on deployment topology, loopback port isolation, multi-model frontend mapping, and upstream vLLM/SGLang parity.[^issue-3617-ic-7379452951]

# Positions

- **Position A**: Co-locate the Rust frontend inside the Coordinator pod (sidecar over loopback or UDS, or linked via cgo) so per-request parser state stays local in memory keyed by request ID without operating a second service or cross-pod sync.[^issue-3617-ic-6561705466]
- **Position B**: Support deploying the Rust frontend as an independent Kubernetes Deployment when tokenization and parsing load scales differently from the Coordinator, accepting an extra network hop and cross-pod request state sync via external storage or gRPC metadata headers.[^issue-3617-ic-7131341022]

# Resolution criteria

Settle deployment topology, scaling boundaries, and multi-model handling in RFC #3617 (and tracking issues #4838/#4839), then graduate this file to `decisions/`.

[^issue-3617-ic-6561705466]: [#3617](https://github.com/llm-d/llm-d-router/issues/3617#issuecomment-6561705466) (human:ahg-g)
[^issue-3617-ic-7131341022]: [#3617](https://github.com/llm-d/llm-d-router/issues/3617#issuecomment-7131341022) (human:elevran)
[^issue-3617-ic-7379452951]: [#3617](https://github.com/llm-d/llm-d-router/issues/3617#issuecomment-7379452951) (human:hickeyma)
