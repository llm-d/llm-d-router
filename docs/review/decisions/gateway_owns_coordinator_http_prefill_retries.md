---
type: Decision
title: "Gateway retry policy owns Coordinator HTTP prefill retries"
description: "The Coordinator does not re-run the HTTP prefill stage on 502, 503, or 504; retries toward workers belong in the Gateway retry policy, unlike the pod-pinned P/D sidecar."
tags: ["coordinator", "disaggregation", "retries"]
status: stable
verified: { by: "human:roytman", at: "2026-12-08T14:38:05Z" }
sources:
  - { id: "issue-3156-ic-7496179705", resource: "https://github.com/llm-d/llm-d-router/issues/3156#issuecomment-7496179705", author: "human:chalshik", last_modified: "2026-12-07T21:08:31Z" }
  - { id: "issue-3156-ic-7520369042", resource: "https://github.com/llm-d/llm-d-router/issues/3156#issuecomment-7520369042", author: "human:roytman", last_modified: "2026-12-08T14:38:05Z" }
---

# Context

The P/D sidecar retries its prefill stage on 502, 503, 504, and timed-out attempts (`--prefill-max-retries`), and the Coordinator re-runs prefill and decode only for retryable gRPC stream errors (`pipeline.max_step_reruns`). A proposal asked the Coordinator HTTP prefill stage to match the sidecar.[^issue-3156-ic-7496179705]

# Tradeoff

The sidecar prefill target is a fixed pod named by the EPP, so retrying the same host after a short backoff is the only remedy it has. The Coordinator sends every stage through the Gateway, where a 502, 503, or 504 can come from the worker, from Envoy, or from the EPP, and the Coordinator cannot tell them apart.[^issue-3156-ic-7520369042]

# Outcome

The Coordinator HTTP prefill stage returns upstream 5xx and transport errors to the client without re-running. Retries toward workers belong in the Gateway retry policy.[^issue-3156-ic-7520369042] A Coordinator re-run needs an explicit retryable hand-off signal from the worker, such as the gRPC `UNAVAILABLE` and SGLang `retryable` stream errors that `pipeline.max_step_reruns` already handles.

[^issue-3156-ic-7496179705]: [#3156](https://github.com/llm-d/llm-d-router/issues/3156#issuecomment-7496179705) (human:chalshik)
[^issue-3156-ic-7520369042]: [#3156](https://github.com/llm-d/llm-d-router/issues/3156#issuecomment-7520369042) (human:roytman)
