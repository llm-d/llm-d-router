---
type: Decision
title: "In-process prompt reuse preserves remote-gateway routing"
description: "Only the vLLM token producer reuses prompts from context in cmd/router. The conditions for sharing a prompt depend on the pipeline stage."
tags: ["project-direction", "coordinator", "epp", "cmd-router"]
status: stable
verified: { by: "human:ahg-g", at: "2026-12-20T12:55:00Z" }
sources:
  - { id: "pr-5622-r4992118339", resource: "https://github.com/llm-d/llm-d-router/pull/5622#discussion_r4992118339", author: "human:nilig", last_modified: "2026-12-20T08:39:02Z" }
  - { id: "pr-5622-r4992733299", resource: "https://github.com/llm-d/llm-d-router/pull/5622#discussion_r4992733299", author: "human:ahg-g", last_modified: "2026-12-20T11:33:56Z" }
  - { id: "pr-5622-r4993046241", resource: "https://github.com/llm-d/llm-d-router/pull/5622#discussion_r4993046241", author: "human:ahg-g", last_modified: "2026-12-20T12:55:00Z" }
  - { id: "pr-5859", resource: "https://github.com/llm-d/llm-d-router/pull/5859", author: "human:sohom-cs", last_modified: "2026-12-23T21:40:21Z" }
  - { id: "pr-5972", resource: "https://github.com/llm-d/llm-d-router/pull/5972", author: "human:sohom-cs", last_modified: "2026-12-27T20:27:03Z" }
---

# Context

In `cmd/router`, Coordinator can share rendered prompts with EPP through the request context. With `mm_payload: none`, a `content_parts` body can carry collapsed placeholders while the shared prompt contains expanded tokens. The difference changes which endpoints pass the context-length filter.[^pr-5622-r4992118339]

# Positions considered

- **Position A**: Use the expanded prompt whenever available, even when a remote gateway would select different endpoints.[^pr-5622-r4992118339]
- **Position B**: Preserve remote-gateway scheduling and routing decisions across all stages and token-producer backends.[^pr-5622-r4992733299][^pr-5622-r4993046241]

# Outcome

Position B. The [token producer](../../../pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer/tokenizer.go#L582-L598) reuses prompts from context only for `BackendVLLM`. The `estimate` and `passthrough` backends retain their remote-gateway behavior.[^pr-5622-r4993046241]

[Coordinator shares prompts by stage](../../../pkg/coordinator/steps/pretokenized.go#L79-L137):

- Only encode requires matching expanded `token_ids` and `features` in the wire body (`worker_format: tokens` with tensors). It skips `content_parts` and `passthrough`.[^pr-5622-r4992733299]
- Prefill shares the full rendered prompt unless the wire body uses `content_parts`.[^pr-5622-r4992733299]
- Decode can [reuse the cached prefill prompt](../../../pkg/coordinator/steps/pretokenized_test.go#L211-L249) even when Coordinator does not forward token IDs.

[TestPreTokenizedRoutingParity](../../../pkg/epp/framework/plugins/scheduling/scorer/contextlengthaware/pretokenized_parity_test.go) compares routing in both modes. [#5859](https://github.com/llm-d/llm-d-router/pull/5859) added the `x-llm-d-mm-placeholder-spans` header format and parser, and [#5972](https://github.com/llm-d/llm-d-router/pull/5972) wired Coordinator emission and `token-producer` expansion so `token-producer` reconstructs expanded tokens for `mm_payload: none` in both modes (#5642).[^pr-5622-r4992733299][^pr-5859][^pr-5972]

[^pr-5622-r4992118339]: [#5622](https://github.com/llm-d/llm-d-router/pull/5622#discussion_r4992118339) (human:nilig)
[^pr-5622-r4992733299]: [#5622](https://github.com/llm-d/llm-d-router/pull/5622#discussion_r4992733299) (human:ahg-g)
[^pr-5622-r4993046241]: [#5622](https://github.com/llm-d/llm-d-router/pull/5622#discussion_r4993046241) (human:ahg-g)
[^pr-5859]: [#5859](https://github.com/llm-d/llm-d-router/pull/5859) (human:sohom-cs)
[^pr-5972]: [#5972](https://github.com/llm-d/llm-d-router/pull/5972) (human:sohom-cs)
