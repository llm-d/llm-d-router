---
type: Open Question
title: "Sidecar chunked decode removal vs continued vLLM parity fixes"
description: "Whether to deprecate and remove sidecar chunked decode (--decode-chunk-size) rather than chasing vLLM semantic mismatches while vLLM develops engine-side chunking."
tags: ["project-direction", "sidecar", "configuration-helm-and-compatibility"]
status: draft
sources:
  - { id: "issue-3868-ic-6596554116", resource: "https://github.com/llm-d/llm-d-router/issues/3868#issuecomment-6596554116", author: "human:shiv4289", last_modified: "2026-11-03T05:53:50Z" }
  - { id: "issue-3868-ic-6603498071", resource: "https://github.com/llm-d/llm-d-router/issues/3868#issuecomment-6603498071", author: "human:elevran", last_modified: "2026-11-03T12:13:49Z" }
---

# Question

Whether to deprecate and remove sidecar chunked decode (`--decode-chunk-size`) rather than continuing to add special-case fixes for vLLM semantic mismatches while upstream vLLM explores engine-side chunking.[^issue-3868-ic-6596554116][^issue-3868-ic-6603498071]

# Context

Comparing direct vLLM execution against sidecar `--decode-chunk-size` uncovered mismatches across `stop`, `bad_words`, `repetition_detection`, `truncate_prompt_tokens`, `frequency_penalty`, non-streaming `logprobs`, `return_token_ids`, and `prompt_logprobs` because vLLM inspects only the current chunk and the sidecar returns only the final chunk response.[^issue-3868-ic-6596554116] Interim review posture is to decline new PRs adding chunked-decode special cases unless real community usage is demonstrated.[^issue-3868-ic-6603498071]

# Positions

- **Position A**: Keep sidecar chunked decode during the deprecation window and merge parity fixes for mismatched vLLM request and response fields.[^issue-3868-ic-6596554116]
- **Position B**: Gather community usage feedback and drop sidecar chunked decode if no active usage is demonstrated, delegating chunking to the vLLM engine rather than chasing corner cases in the sidecar.[^issue-3868-ic-6603498071]

# Resolution criteria

Confirm community usage status on #3868, either start N+2 deprecation and removal of `--decode-chunk-size` or define its supported contract, and graduate this file to `decisions/`.

[^issue-3868-ic-6596554116]: [#3868](https://github.com/llm-d/llm-d-router/issues/3868#issuecomment-6596554116) (human:shiv4289)
[^issue-3868-ic-6603498071]: [#3868](https://github.com/llm-d/llm-d-router/issues/3868#issuecomment-6603498071) (human:elevran)
