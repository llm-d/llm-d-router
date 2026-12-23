---
type: Decision
title: "In-process cmd/router fast paths preserve remote-gateway routing parity"
description: "In-process Coordinator+EPP fast paths in cmd/router must produce identical scheduling and routing decisions to remote-gateway mode across all token-producer backends and multimodal/passthrough modes."
tags: ["project-direction", "coordinator", "epp", "cmd-router"]
status: stable
verified: { by: "human:ahg-g", at: "2026-12-20T12:55:00Z" }
sources:
  - { id: "pr-5622-r4992118339", resource: "https://github.com/llm-d/llm-d-router/pull/5622#discussion_r4992118339", author: "human:nilig", last_modified: "2026-12-20T12:55:00Z" }
---

# Context

Phase 3 optimization work (#5621, PR #5622) passes pre-tokenized prompts from Coordinator steps to `token-producer` over `context.Context` (`PreTokenizedPromptFromContext`) when running linked in-process (`cmd/router`). Unconstrained context sharing diverged from remote-gateway routing on `mm_payload: none` `content_parts` fallbacks (collapsed placeholders on wire vs expanded tokens in context), `encode` `worker_format: passthrough`, and non-`vllm` `token-producer` backends (`estimate`, `passthrough`).[^pr-5622-r4992118339]

# Positions considered

- **Position A**: Allow `cmd/router` in-process shortcuts to diverge from remote-gateway routing by always injecting full rendered prompts regardless of wire body format or `token-producer` backend.[^pr-5622-r4992118339]
- **Position B**: Require strict routing parity between linked `cmd/router` and remote-gateway mode; restrict `PreTokenizedPromptFromContext` reuse to `BackendVLLM` and to wire payloads carrying matching expanded `token_ids` and `features` (`worker_format: tokens` with tensors), pinned by `TestPreTokenizedRoutingParity`.[^pr-5622-r4992118339]

# Outcome

Position B, settled in merged PR #5622 (with expanded-token exposure on `mm_payload: none` tracked separately for both modes in #5642). New `cmd/router` fast paths under #5621 must preserve identical routing outcomes to remote-gateway mode.[^pr-5622-r4992118339]

[^pr-5622-r4992118339]: [#5622](https://github.com/llm-d/llm-d-router/pull/5622#discussion_r4992118339) (human:nilig)
