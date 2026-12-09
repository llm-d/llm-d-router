---
type: Decision
title: "Non-Kubernetes InferenceObjective file schema"
description: "Standalone file-discovery deployments load priority objectives via --objectives-file using a minimal strict YAML schema (objectives: [{name, priority}]) rather than Kubernetes CRD manifests."
tags: ["project-direction", "configuration-helm-and-compatibility", "unr-12"]
status: stable
verified: { by: "human:elevran", at: "2026-10-27T21:36:35Z" }
sources:
  - { id: "pr-3502", resource: "https://github.com/llm-d/llm-d-router/pull/3502", author: "human:aistackdev", last_modified: "2026-10-19T04:45:22Z" }
  - { id: "pr-3502-rev-5649007338", resource: "https://github.com/llm-d/llm-d-router/pull/3502#pullrequestreview-5649007338", author: "human:elevran", last_modified: "2026-10-26T08:45:37Z" }
  - { id: "pr-3502-rev-5674725945", resource: "https://github.com/llm-d/llm-d-router/pull/3502#pullrequestreview-5674725945", author: "human:elevran", last_modified: "2026-10-27T21:36:35Z" }
---

# Context

Bare-metal and Slurm deployments without Kubernetes discover endpoints from static files and need a file-based path to configure per-tenant priority objectives.[^pr-3502][^pr-3502-rev-5649007338]

Surfaced in conflict audit `UNR-12`. Related rule: [Homogeneous base model and role per InferencePool](../rules/settled_architectural_boundaries.md#homogeneous-base-model-and-role-per-inferencepool).

# Positions considered

- **Position A**: Parse standard Kubernetes `InferenceObjective` YAML manifests via `--objectives-file` and ignore Kubernetes-only fields such as `poolRef` so operators reuse one schema.[^pr-3502]
- **Position B**: Define a minimal orchestrator-neutral YAML schema decoded strictly so silent field-ignoring does not mask typos.[^pr-3502-rev-5649007338]

# Outcome

Position B. File-discovery mode loads `--objectives-file` using a minimal orchestrator-neutral YAML schema (`objectives: [{name, priority}]`) decoded strictly via `sigs.k8s.io/yaml.UnmarshalStrict` (enforcing `DisallowUnknownFields`) with a 1 MiB `io.LimitReader` cap in [objectives_file.go](../../../cmd/epp/runner/objectives_file.go).[^pr-3502][^pr-3502-rev-5649007338][^pr-3502-rev-5674725945] Startup fails on missing or duplicate names, converts each entry into an internal `apixv1.InferenceObjective`, and provisions priority bands synchronously before serving via `provisionObjectiveBands`.

[^pr-3502]: [#3502](https://github.com/llm-d/llm-d-router/pull/3502) (human:aistackdev)
[^pr-3502-rev-5649007338]: [#3502](https://github.com/llm-d/llm-d-router/pull/3502#pullrequestreview-5649007338) (human:elevran)
[^pr-3502-rev-5674725945]: [#3502](https://github.com/llm-d/llm-d-router/pull/3502#pullrequestreview-5674725945) (human:elevran)
