---
type: Open Question
title: "Model-server calibration jobs in umbrella llm-d recipes vs router Helm hooks"
description: "Whether model-server calibration jobs such as peakPrefillThroughput and proposed prefillSteps profiling belong in umbrella llm-d/llm-d deployment recipes rather than llm-d-router Helm post-install hooks."
tags: ["project-direction", "configuration-helm-and-compatibility", "helm"]
status: draft
sources:
  - { id: "issue-2068-ic-7128525080", resource: "https://github.com/llm-d/llm-d-router/issues/2068#issuecomment-7128525080", author: "human:hickeyma", last_modified: "2026-11-24T10:15:14Z" }
  - { id: "issue-2068-ic-7285763961", resource: "https://github.com/llm-d/llm-d-router/issues/2068#issuecomment-7285763961", author: "human:hickeyma", last_modified: "2026-11-30T17:07:47Z" }
---

# Question

Whether model-server calibration jobs for parameters such as `peakPrefillThroughput` and proposed `ttftSource: prefillSteps` profiling (#4298) belong inside an `llm-d-router` Helm chart post-install hook or in umbrella `llm-d/llm-d` deployment recipes.[^issue-2068-ic-7128525080][^issue-2068-ic-7285763961]

# Context

Issue #2068 remains open with `needs-triage` on automating calibration of model-server parameters such as `peakPrefillThroughput` (and the proposed `ttftSource: prefillSteps` option in open PR #4298; `main` currently accepts `prefillThroughput` and `latencyPredictor` in `prefixcacheaffinity`).[^issue-2068-ic-7128525080][^issue-2068-ic-7285763961] A router chart hook runs before model-serving pods are ready and would require granting the router chart RBAC permissions to patch the EPP `ConfigMap` and restart the `Deployment`.[^issue-2068-ic-7128525080]

Related rule: [Helm charts in config/charts/ and local Kustomize in test/e2e/artifacts/](../rules/governance_and_compatibility_policy.md#helm-charts-in-configcharts-and-local-kustomize-in-teste2eartifacts).

# Positions

- **Position A**: Run a post-install hook Job from the `llm-d-router` Helm chart to probe model servers, patch the EPP `ConfigMap`, and restart the EPP `Deployment`.[^issue-2068-ic-7128525080]
- **Position B**: Place model-server calibration Jobs in the umbrella `llm-d/llm-d` calibration recipe where live model servers are orchestrated, keeping `llm-d-router` Helm chart RBAC minimal and tracking any per-plugin config override mechanism separately.[^issue-2068-ic-7128525080][^issue-2068-ic-7285763961]

# Resolution criteria

Reach maintainer consensus and close #2068 on where calibration Jobs and any per-plugin override surface live, then graduate this file to `decisions/`.

[^issue-2068-ic-7128525080]: [#2068](https://github.com/llm-d/llm-d-router/issues/2068#issuecomment-7128525080) (human:hickeyma)
[^issue-2068-ic-7285763961]: [#2068](https://github.com/llm-d/llm-d-router/issues/2068#issuecomment-7285763961) (human:hickeyma)
