---
type: Decision
title: "Single-attempt EPP proxy with retries through Coordinator step reruns"
description: "The in-process router keeps pkg/epp/proxy single-attempt, reports failed pod calls to response plugins, and retries only through Coordinator pipeline.max_step_reruns so the EPP selects the pod again."
tags: ["project-direction", "coordinator", "error-handling-and-boundaries"]
status: stable
verified: { by: "human:ahg-g", at: "2026-12-25T09:05:44Z" }
sources:
  - { id: "issue-5570-ic-7983043860", resource: "https://github.com/llm-d/llm-d-router/issues/5570#issuecomment-7983043860", author: "human:ahg-g", last_modified: "2026-12-23T06:58:10Z" }
  - { id: "issue-5986-ic-8061799811", resource: "https://github.com/llm-d/llm-d-router/issues/5986#issuecomment-8061799811", author: "human:ahg-g", last_modified: "2026-12-25T09:05:44Z" }
  - { id: "pr-5962-r5067396090", resource: "https://github.com/llm-d/llm-d-router/pull/5962#discussion_r5067396090", author: "human:ahg-g", last_modified: "2026-12-27T16:49:37Z" }
---

# Context

The in-process router (`cmd/router`) sees per-pod connection failures that a remote Gateway hides. Proposals added a multi-target retry inside `pkg/epp/proxy` so that a dial error moves the request to the next scheduled endpoint. A second retry budget beside the Coordinator's step reruns would pin request bodies after they are sent and could repeat a KV handoff that a worker already consumed.[^issue-5570-ic-7983043860][^issue-5986-ic-8061799811] The Coordinator behind a remote Gateway follows the same direction: its step reruns cover the KV handoff and it does not retry Gateway `5xx` responses.

Related rule: [Cluster orchestration in pkg/coordinator and pod proxy in pkg/sidecar](../rules/settled_architectural_boundaries.md#cluster-orchestration-in-pkgcoordinator-and-pod-proxy-in-pkgsidecar).

# Positions considered

- **Position A**: Let the `pkg/epp/proxy` round tripper try the next scheduled target when a connection fails.[^issue-5986-ic-8061799811]
- **Position B**: Keep `pkg/epp/proxy` single-attempt, report the failed pod call to response plugins as a synthetic `503`, and re-run the step in the Coordinator under `pipeline.max_step_reruns` so the EPP selects a pod again.[^issue-5570-ic-7983043860][^issue-5986-ic-8061799811]

# Outcome

Position B.[^issue-5570-ic-7983043860][^issue-5986-ic-8061799811] There is one retry mechanism, and request bodies are not pinned past `MarkRequestSent()`. A refused decode connection retries only decode while the KV handoff is still valid and unused; when an earlier attempt could have consumed the handoff, prefill runs again before decode; a connection reset counts as possibly delivered. A response-header timeout is not retried, including one wrapped in `*url.Error`.[^pr-5962-r5067396090] In passthrough mode (`pipeline.steps: []`), the caller owns retries, and the failed-pod report steers them away from the failed pod.

[^issue-5570-ic-7983043860]: [#5570](https://github.com/llm-d/llm-d-router/issues/5570#issuecomment-7983043860) (human:ahg-g)
[^issue-5986-ic-8061799811]: [#5986](https://github.com/llm-d/llm-d-router/issues/5986#issuecomment-8061799811) (human:ahg-g)
[^pr-5962-r5067396090]: [#5962](https://github.com/llm-d/llm-d-router/pull/5962#discussion_r5067396090) (human:ahg-g)
