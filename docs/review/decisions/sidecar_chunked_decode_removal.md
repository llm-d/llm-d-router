---
type: Decision
title: "Deprecate and remove sidecar chunked decode"
description: "The pd-sidecar deprecates --decode-chunk-size under the N+2 policy and removes chunked decode rather than adding vLLM parity fixes, leaving chunking to the engine."
tags: ["project-direction", "sidecar", "configuration-helm-and-compatibility"]
status: stable
verified: { by: "human:ahg-g", at: "2026-11-28T08:31:59Z" }
sources:
  - { id: "issue-3868-ic-6596554116", resource: "https://github.com/llm-d/llm-d-router/issues/3868#issuecomment-6596554116", author: "human:shiv4289", last_modified: "2026-11-03T05:53:50Z" }
  - { id: "issue-3868-ic-6603498071", resource: "https://github.com/llm-d/llm-d-router/issues/3868#issuecomment-6603498071", author: "human:elevran", last_modified: "2026-11-03T12:13:49Z" }
  - { id: "pr-4607", resource: "https://github.com/llm-d/llm-d-router/pull/4607", author: "human:elevran", last_modified: "2026-11-28T08:40:23Z" }
  - { id: "pr-4607-rev-6096773308", resource: "https://github.com/llm-d/llm-d-router/pull/4607#pullrequestreview-6096773308", author: "human:ahg-g", last_modified: "2026-11-28T08:31:59Z" }
---

# Context

Comparing direct vLLM execution against sidecar `--decode-chunk-size` uncovered mismatches across `stop`, `bad_words`, `repetition_detection`, `truncate_prompt_tokens`, `frequency_penalty`, non-streaming `logprobs`, `return_token_ids`, and `prompt_logprobs` because vLLM inspects only the current chunk and the sidecar returns only the final chunk response.[^issue-3868-ic-6596554116]

# Tradeoff

Keeping chunked decode requires a stream of special-case parity fixes for vLLM request and response fields, while removing it drops a feature with no demonstrated community usage and leaves chunking to engine-side work in vLLM.[^issue-3868-ic-6603498071]

# Outcome

Sidecar chunked decode is deprecated under the N+2 policy and is removed in a later release.[^pr-4607][^pr-4607-rev-6096773308] `--decode-chunk-size` is marked deprecated in the flag help and `docs/architecture.md`, and the sidecar logs a deprecation warning at startup when chunked decode is enabled from the command line or YAML configuration. The deprecation shipped in v1.1.0, so v1.3 is the earliest removal release (tracked in #3868). Reviewers decline new pull requests that add chunked-decode parity fixes or features (such as #3737) during the deprecation window.[^issue-3868-ic-6603498071]

[^issue-3868-ic-6596554116]: [#3868](https://github.com/llm-d/llm-d-router/issues/3868#issuecomment-6596554116) (human:shiv4289)
[^issue-3868-ic-6603498071]: [#3868](https://github.com/llm-d/llm-d-router/issues/3868#issuecomment-6603498071) (human:elevran)
[^pr-4607]: [#4607](https://github.com/llm-d/llm-d-router/pull/4607) (human:elevran)
[^pr-4607-rev-6096773308]: [#4607](https://github.com/llm-d/llm-d-router/pull/4607#pullrequestreview-6096773308) (human:ahg-g)
