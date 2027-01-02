---
type: Decision
title: "Coordinator step reruns scoped to engine handoff failures rather than Gateway HTTP 5xx retries"
description: "Coordinator max_step_reruns stays scoped to engine-signaled retryable handoff errors (plus in-process cmd/router pre-header HTTP transport failures), leaving Gateway HTTP 5xx and transport retries to Gateway retry policy."
tags: ["project-direction", "coordinator", "gateway"]
status: stable
verified: { by: "human:ahg-g", at: "2026-12-31T18:32:24Z" }
sources:
  - { id: "issue-3156-ic-7496179705", resource: "https://github.com/llm-d/llm-d-router/issues/3156#issuecomment-7496179705", author: "human:chalshik", last_modified: "2026-12-07T21:08:31Z" }
  - { id: "issue-3156-ic-7520369042", resource: "https://github.com/llm-d/llm-d-router/issues/3156#issuecomment-7520369042", author: "human:roytman", last_modified: "2026-12-08T14:38:05Z" }
  - { id: "issue-3156-ic-7551527158", resource: "https://github.com/llm-d/llm-d-router/issues/3156#issuecomment-7551527158", author: "human:chalshik", last_modified: "2026-12-09T12:49:15Z" }
  - { id: "pr-5873", resource: "https://github.com/llm-d/llm-d-router/pull/5873", author: "human:sohom-cs", last_modified: "2026-12-24T14:43:23Z" }
  - { id: "pr-5962", resource: "https://github.com/llm-d/llm-d-router/pull/5962", author: "human:sohom-cs", last_modified: "2026-12-31T18:42:52Z" }
---

# Context

The decode sidecar retries HTTP 502, 503, 504, and timed-out prefill attempts (`--prefill-max-retries`), whereas Coordinator `PrefillStep` (`pkg/coordinator/steps/prefill.go`) leaves Gateway HTTP `5xx` and transport retries out of `StepRerunError`: `StepRerunError` (`pipeline.max_step_reruns`) runs only on engine-signaled handoff failures (gRPC vLLM `UNAVAILABLE` and SGLang `retryable: true`, plus `#5873` HTTP `kv-nixl` `prefill` `200` `finish_reason: "abort"` without `kv_transfer_params.remote_block_ids`, which re-runs from `encode` when `encode` ran and returns `503` via `&pipeline.UpstreamError` (`StatusCode: http.StatusServiceUnavailable`) once reruns are exhausted or disabled), while HTTP `prefill` `503` passes through as `503` without re-running.[^issue-3156-ic-7520369042][^pr-5873] Issue #3156 evaluated mirroring the sidecar's 502/503/504/transport retries in HTTP `PrefillStep` (and pre-first-byte HTTP decode).[^issue-3156-ic-7496179705][^issue-3156-ic-7520369042]

# Positions considered

- **Position A**: Trigger `StepRerunError` on Gateway HTTP 502/503/504 and transport failures in `PrefillStep` (and pre-first-byte decode) using `max_step_reruns`.[^issue-3156-ic-7496179705][^issue-3156-ic-7520369042]
- **Position B**: Keep `max_step_reruns` restricted to engine-classified retryable phase handoff failures, leaving HTTP worker transport and 5xx retries to the Gateway's retry policy unless an HTTP worker explicitly signals a retryable handoff failure in its error body.[^issue-3156-ic-7520369042][^issue-3156-ic-7551527158]

# Outcome

Position B. The sidecar talks to a fixed EPP-selected pod where retrying a 502/503/504 mitigates a full accept queue, whereas the Coordinator talks only to the Gateway and cannot tell a worker 5xx from Envoy errors or Gateway load-shedding.[^issue-3156-ic-7520369042] Re-running from the Coordinator on Gateway 5xx would amplify shedding load; behind a Gateway `max_step_reruns` remains scoped to repairing failed phase handoffs signaled by the engine (gRPC `UNAVAILABLE`/`retryable: true` and HTTP `kv-nixl` aborted prefill without `remote_block_ids`), and transport and HTTP `5xx` retries belong in Gateway policy.[^issue-3156-ic-7520369042][^issue-3156-ic-7551527158] In `cmd/router` (`gwClient.IsInProcess()`, where Coordinator dials worker pods directly), `#5962` also triggers `StepRerunError` when a non-SGLang HTTP `prefill` or non-SGLang `decode` call fails before response headers (excluding header timeouts).[^pr-5962]

[^issue-3156-ic-7496179705]: [#3156](https://github.com/llm-d/llm-d-router/issues/3156#issuecomment-7496179705) (human:chalshik)
[^issue-3156-ic-7520369042]: [#3156](https://github.com/llm-d/llm-d-router/issues/3156#issuecomment-7520369042) (human:roytman)
[^issue-3156-ic-7551527158]: [#3156](https://github.com/llm-d/llm-d-router/issues/3156#issuecomment-7551527158) (human:chalshik)
[^pr-5873]: [#5873](https://github.com/llm-d/llm-d-router/pull/5873) (human:sohom-cs)
[^pr-5962]: [#5962](https://github.com/llm-d/llm-d-router/pull/5962) (human:sohom-cs)
