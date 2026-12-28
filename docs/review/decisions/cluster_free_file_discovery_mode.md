---
type: Decision
title: "Cluster-free file-discovery run mode without Kubernetes API watches"
description: "RunModeNonK8s (file-discovery and multicluster-file-discovery) runs without a controller manager or Kubernetes API RBAC, so cross-replica state uses redis-syncer, a single replica, or cluster-free peer discovery plugins."
tags: ["project-direction", "session-state", "configuration-helm-and-compatibility"]
status: stable
verified: { by: "human:ahg-g", at: "2026-12-26T21:06:41Z" }
sources:
  - { id: "issue-5217-ic-7956801382", resource: "https://github.com/llm-d/llm-d-router/issues/5217#issuecomment-7956801382", author: "human:ahg-g", last_modified: "2026-12-22T15:29:59Z" }
  - { id: "issue-5217-ic-8103280260", resource: "https://github.com/llm-d/llm-d-router/issues/5217#issuecomment-8103280260", author: "human:ahg-g", last_modified: "2026-12-26T21:06:41Z" }
  - { id: "issue-5217-ic-8151041765", resource: "https://github.com/llm-d/llm-d-router/issues/5217#issuecomment-8151041765", author: "human:ahg-g", last_modified: "2026-12-28T13:00:16Z" }
---

# Context

`k8s-peer-discovery` finds no peers when the EPP runs in `file-discovery` mode, because that mode has no Pod watch. Proposals added a controller manager inside `cmd/epp/runner` for non-Kubernetes modes so peer-consuming syncers such as `p2p-syncer` could work there.[^issue-5217-ic-7956801382]

Related rule: [External conversation history vs bounded routing state](../rules/settled_architectural_boundaries.md#external-conversation-history-vs-bounded-routing-state).

# Positions considered

- **Position A**: Run a Kubernetes Pod watch (a controller manager) inside `RunModeNonK8s` so `k8s-peer-discovery` works in file-discovery modes.[^issue-5217-ic-7956801382]
- **Position B**: Keep `RunModeNonK8s` (`file-discovery`, `multicluster-file-discovery`) free of a controller manager and Kubernetes API RBAC, reject peer-consuming syncers that need the Pod watch, and use `redis-syncer`, active-passive or a single replica, or cluster-free `PeerDiscovery` plugins.[^issue-5217-ic-7956801382][^issue-5217-ic-8103280260]

# Outcome

Position B.[^issue-5217-ic-8103280260] File-discovery modes stay free of the Kubernetes API in both `cmd/epp` and `cmd/router`; `ValidateConfig` and startup reject `PeerConsumer` syncers that depend on Kubernetes peer discovery. Cross-replica state uses `redis-syncer`, active-passive or a single replica, or cluster-free peer plugins: `dns-peer-discovery` is registered at `Alpha` and `file-peer-discovery` is the second planned plugin.[^issue-5217-ic-8151041765] File-mode wiring shared by both binaries stays in one place.[^issue-5217-ic-8103280260]

[^issue-5217-ic-7956801382]: [#5217](https://github.com/llm-d/llm-d-router/issues/5217#issuecomment-7956801382) (human:ahg-g)
[^issue-5217-ic-8103280260]: [#5217](https://github.com/llm-d/llm-d-router/issues/5217#issuecomment-8103280260) (human:ahg-g)
[^issue-5217-ic-8151041765]: [#5217](https://github.com/llm-d/llm-d-router/issues/5217#issuecomment-8151041765) (human:ahg-g)
