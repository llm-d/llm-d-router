---
type: Decision
title: "Model-server calibration jobs in umbrella llm-d recipes rather than router Helm hooks"
description: "Model-server calibration jobs such as peakPrefillThroughput and prefillSteps profiling belong in umbrella llm-d/llm-d deployment recipes rather than llm-d-router Helm post-install hooks."
tags: ["project-direction", "configuration-helm-and-compatibility", "helm"]
status: stable
sources:
  - { id: "issue-2068-ic-7128525080", resource: "https://github.com/llm-d/llm-d-router/issues/2068#issuecomment-7128525080", author: "human:hickeyma", last_modified: "2026-11-24T10:15:14Z" }
  - { id: "issue-2068-ic-7285763961", resource: "https://github.com/llm-d/llm-d-router/issues/2068#issuecomment-7285763961", author: "human:hickeyma", last_modified: "2026-11-30T17:07:47Z" }
---

# Context

Automating calibration of model-server parameters such as `peakPrefillThroughput` and `ttftSource: prefillSteps` profiled parameters (#4298) raised whether calibration belongs inside an `llm-d-router` Helm chart hook or in umbrella `llm-d/llm-d` deployment recipes.[^issue-2068-ic-7128525080][^issue-2068-ic-7285763961]

Related rule: [Helm charts in config/charts/ and local Kustomize in test/e2e/artifacts/](../rules/governance_and_compatibility_policy.md#helm-charts-in-configcharts-and-local-kustomize-in-teste2eartifacts).

# Positions considered

- **Position A**: Run a post-install hook Job from the `llm-d-router` Helm chart to probe model servers, patch the EPP `ConfigMap`, and restart the EPP `Deployment`.[^issue-2068-ic-7128525080]
- **Position B**: Place model-server calibration Jobs in the umbrella `llm-d/llm-d` calibration recipe where live model servers are orchestrated, without expanding `llm-d-router` Helm chart RBAC.[^issue-2068-ic-7128525080]

# Outcome

Position B. Model-server calibration Jobs belong in umbrella `llm-d/llm-d` deployment recipes rather than `llm-d-router` Helm post-install hooks.[^issue-2068-ic-7128525080] A router chart hook runs before model-serving pods are ready and would require granting the router chart RBAC permissions to patch the EPP `ConfigMap` and restart the `Deployment`. Any separate per-plugin parameter override mechanism for whole-file EPP configs is tracked independently of router chart hooks.[^issue-2068-ic-7285763961]

[^issue-2068-ic-7128525080]: [#2068](https://github.com/llm-d/llm-d-router/issues/2068#issuecomment-7128525080) (human:hickeyma)
[^issue-2068-ic-7285763961]: [#2068](https://github.com/llm-d/llm-d-router/issues/2068#issuecomment-7285763961) (human:hickeyma)
