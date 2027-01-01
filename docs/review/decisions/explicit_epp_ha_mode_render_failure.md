---
type: Decision
title: "Explicit EPP HA mode enforced by a Helm render failure instead of N and N+1 warnings"
description: "Multi-replica EPP charts require one explicit router.epp.haMode value and fail render immediately, naming the replacement, rather than phasing out the implicit leader-election default through render-time warnings."
tags: ["project-direction", "configuration-helm-and-compatibility", "helm"]
status: stable
verified: { by: "human:ahg-g", at: "2026-12-26T08:35:59Z" }
sources:
  - { id: "issue-5829-ic-7986209068", resource: "https://github.com/llm-d/llm-d-router/issues/5829#issuecomment-7986209068", author: "human:ahg-g", last_modified: "2026-12-23T08:53:02Z" }
  - { id: "issue-5829-ic-8088798310", resource: "https://github.com/llm-d/llm-d-router/issues/5829#issuecomment-8088798310", author: "human:ahg-g", last_modified: "2026-12-26T08:35:59Z" }
  - { id: "pr-5921-r5038539832", resource: "https://github.com/llm-d/llm-d-router/pull/5921#discussion_r5038539832", author: "human:ahg-g", last_modified: "2026-12-23T20:59:00Z" }
---

# Context

The router charts derived EPP high availability from an implicit leader-election default for multi-replica EPP, so the effective HA behavior depended on the proxy mode and other values. The original RFC planned `N` and `N+1` render-time warnings followed by a required `router.proxy.mode` at `N+2`. Testing showed that `helm upgrade --reuse-values` carries the stored release values forward, so warnings keyed on chart defaults never fire for those upgrades.[^issue-5829-ic-7986209068]

Related rule: [N+2 deprecation for shipped surfaces and zero shims for unshipped surfaces](../rules/governance_and_compatibility_policy.md#n2-deprecation-for-shipped-surfaces-and-zero-shims-for-unshipped-surfaces).

# Positions considered

- **Position A**: Emit warnings in releases `N` and `N+1`, then require an explicit `router.proxy.mode` at `N+2`.[^issue-5829-ic-7986209068]
- **Position B**: Replace the implicit default with one explicit `router.epp.haMode` enum (`none`, `leader-elected`, `all-active`, `priority-routing`, `gke-preferred-backends`) and fail render immediately on incompatible values, with a paired `llm-d/llm-d` guides change and a breaking release note.[^issue-5829-ic-7986209068][^issue-5829-ic-8088798310]

# Outcome

Position B.[^issue-5829-ic-7986209068][^issue-5829-ic-8088798310] Each `router.epp.haMode` value has one fixed meaning and validates `replicas`, `autoscaling.enabled`, and `flags.ha-enable-leader-election`; `crossReplica.enabled`, `autoscaling.enabled`, and `proxy.mode` stay orthogonal and never change the mode; `router.proxy.mode: sidecar` stays the standalone default; the check applies to the standalone and gateway charts, including each role EPP under `eppTopology: perRole`. Legacy keys (`router.proxy.priorityRouting.enabled`, `provider.gke.preferredBackends.enabled`) set to `true` fail render under every mode with a message that names the replacement, so stale keys do not stay in stored release values.[^pr-5921-r5038539832] The immediate render failure is a recorded exception to the `N+2` policy, chosen because `--reuse-values` upgrades would not see warnings keyed on chart defaults.[^issue-5829-ic-7986209068]

[^issue-5829-ic-7986209068]: [#5829](https://github.com/llm-d/llm-d-router/issues/5829#issuecomment-7986209068) (human:ahg-g)
[^issue-5829-ic-8088798310]: [#5829](https://github.com/llm-d/llm-d-router/issues/5829#issuecomment-8088798310) (human:ahg-g)
[^pr-5921-r5038539832]: [#5921](https://github.com/llm-d/llm-d-router/pull/5921#discussion_r5038539832) (human:ahg-g)
