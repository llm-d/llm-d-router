---
type: Decision
title: "Single-pool multi-role disaggregation for one homogeneous base model"
description: "An InferencePool and its EPP may serve encode, prefill, and decode roles of one homogeneous base model partitioned by llm-d.ai/role via header-profile-handler and role filters, while distinct base models remain in separate pools."
tags: ["project-direction", "disaggregation", "coordinator"]
status: stable
verified: { by: "human:ahg-g", at: "2026-12-20T20:25:00Z" }
sources:
  - { id: "pr-2134", resource: "https://github.com/llm-d/llm-d-router/pull/2134", author: "human:roytman", last_modified: "2026-07-28T06:08:28Z" }
  - { id: "pr-5098-r4993210280", resource: "https://github.com/llm-d/llm-d-router/pull/5098#discussion_r4993210280", author: "human:elevran", last_modified: "2026-12-20T13:40:18Z" }
---

# Context

The settled pool boundary scopes each `InferencePool` and EPP to one homogeneous base model and role, while [docs/coordinator_architecture.md](../../coordinator_architecture.md) documents one `InferencePool` spanning `encode`, `prefill`, and `decode` roles as the Coordinator default ([#2134](https://github.com/llm-d/llm-d-router/pull/2134)).[^pr-2134] Linking one `pkg/epp/engine` into `cmd/router` ([docs/proposals/epp-linked-coordinator.md](../../proposals/epp-linked-coordinator.md)) relies on that single-pool layout and surfaced the conflict with the review bundle.[^pr-5098-r4993210280]

Related rule: [Homogeneous base model and role per InferencePool](../rules/settled_architectural_boundaries.md#homogeneous-base-model-and-role-per-inferencepool).

# Positions considered

- **Position A**: Accept serving `encode`, `prefill`, and `decode` roles of one homogeneous base model in one `InferencePool` partitioned by `llm-d.ai/role` via `header-profile-handler`, role filters, and `partitionEndpoints`, while keeping distinct base models in separate pools and preserving `3epp` for independent per-role pools.[^pr-2134][^pr-5098-r4993210280]
- **Position B**: Keep one role per `InferencePool` strictly without exception and defer reconciliation of the Coordinator default and `cmd/router` to a separate issue.[^pr-5098-r4993210280]

# Outcome

Position A. Serving disaggregated `encode`, `prefill`, and `decode` pods of one homogeneous base model from one `InferencePool` is an accepted exception under the homogeneous pool boundary. Each scheduling profile selects one role with a role filter (`encode-filter`, `prefill-filter`, or `decode-filter`) via `header-profile-handler`, and flow control partitions saturation by role (`partitionEndpoints`). Distinct base models still route to separate `InferencePool`s via Gateway `HTTPRoute`, and deployments needing separate per-role pools stay on the `3epp` topology.

[^pr-2134]: [#2134](https://github.com/llm-d/llm-d-router/pull/2134) (human:roytman)
[^pr-5098-r4993210280]: [#5098](https://github.com/llm-d/llm-d-router/pull/5098#discussion_r4993210280) (human:elevran)
