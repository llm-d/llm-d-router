---
type: Decision
title: "Coordinator step reruns scoped to engine hand-off failures rather than Gateway HTTP 5xx retries"
description: "Coordinator max_step_reruns stays scoped to engine-signaled retryable hand-off errors on gRPC routes, leaving HTTP 502/503/504 and transport retries to Gateway retry policy."
tags: ["project-direction", "coordinator", "gateway"]
status: stable
verified: { by: "human:roytman", at: "2026-12-08T14:38:05Z" }
sources:
  - { id: "issue-3156-ic-7496179705", resource: "https://github.com/llm-d/llm-d-router/issues/3156#issuecomment-7496179705", author: "human:chalshik", last_modified: "2026-12-07T21:08:31Z" }
  - { id: "issue-3156-ic-7520369042", resource: "https://github.com/llm-d/llm-d-router/issues/3156#issuecomment-7520369042", author: "human:roytman", last_modified: "2026-12-08T14:38:05Z" }
  - { id: "issue-3156-ic-7551527158", resource: "https://github.com/llm-d/llm-d-router/issues/3156#issuecomment-7551527158", author: "human:chalshik", last_modified: "2026-12-09T12:49:15Z" }
---

# Context

The decode sidecar retries HTTP 502, 503, 504, and timed-out prefill attempts (`--prefill-max-retries`), whereas Coordinator `PrefillStep` (`pkg/coordinator/steps/prefill.go`) returns HTTP `UpstreamError` directly and limits `pipeline.max_step_reruns` (`StepRerunError`) to gRPC routes (vLLM `UNAVAILABLE`, SGLang `retryable: true`).[^issue-3156-ic-7520369042] Issue #3156 evaluated mirroring the sidecar's 502/503/504/transport retries in HTTP `PrefillStep` (and pre-first-byte HTTP decode).[^issue-3156-ic-7496179705][^issue-3156-ic-7520369042]

# Positions considered

- **Position A**: Trigger `StepRerunError` on Gateway HTTP 502/503/504 and transport failures in `PrefillStep` (and pre-first-byte decode) using `max_step_reruns`.[^issue-3156-ic-7496179705][^issue-3156-ic-7520369042]
- **Position B**: Keep `max_step_reruns` restricted to engine-classified retryable phase hand-off failures, leaving HTTP worker transport and 5xx retries to the Gateway's retry policy unless an HTTP worker explicitly signals a retryable hand-off failure in its error body.[^issue-3156-ic-7520369042][^issue-3156-ic-7551527158]

# Outcome

Position B. The sidecar talks to a fixed EPP-selected pod where retrying a 502/503/504 mitigates a full accept queue, whereas the Coordinator talks only to the Gateway and cannot tell a worker 5xx from Envoy errors or Gateway load-shedding.[^issue-3156-ic-7520369042] Re-running from the Coordinator on Gateway 5xx would amplify shedding load; `max_step_reruns` remains scoped to repairing failed phase hand-offs signaled by the engine, and transport retries belong in Gateway policy.[^issue-3156-ic-7520369042][^issue-3156-ic-7551527158]

[^issue-3156-ic-7496179705]: [#3156](https://github.com/llm-d/llm-d-router/issues/3156#issuecomment-7496179705) (human:chalshik)
[^issue-3156-ic-7520369042]: [#3156](https://github.com/llm-d/llm-d-router/issues/3156#issuecomment-7520369042) (human:roytman)
[^issue-3156-ic-7551527158]: [#3156](https://github.com/llm-d/llm-d-router/issues/3156#issuecomment-7551527158) (human:chalshik)
