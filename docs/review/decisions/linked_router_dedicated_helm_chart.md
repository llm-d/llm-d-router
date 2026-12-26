---
type: Decision
title: "Dedicated llm-d-router-linked Helm chart for cmd/router"
description: "Linked Coordinator-plus-EPP deployments (cmd/router) ship via a dedicated llm-d-router-linked Helm chart built on routerlib covering all three pipeline modes rather than a mode inside llm-d-router-standalone."
tags: ["project-direction", "configuration-helm-and-compatibility", "helm", "coordinator"]
status: stable
verified: { by: "human:ahg-g", at: "2026-12-22T10:15:52Z" }
sources:
  - { id: "issue-5559-ic-7945636434", resource: "https://github.com/llm-d/llm-d-router/issues/5559#issuecomment-7945636434", author: "human:revit13", last_modified: "2026-12-22T09:37:04Z" }
  - { id: "issue-5559-ic-7946816175", resource: "https://github.com/llm-d/llm-d-router/issues/5559#issuecomment-7946816175", author: "human:ahg-g", last_modified: "2026-12-22T10:15:52Z" }
  - { id: "pr-5878", resource: "https://github.com/llm-d/llm-d-router/pull/5878", author: "human:revit13", last_modified: "2026-12-23T11:13:21Z" }
---

# Context

Phase 2 (#5559) merged `cmd/router` (#5722), linking `pkg/epp/engine` directly into the Coordinator HTTP server. Packaging its Helm chart evaluated adding a linked mode to `llm-d-router-standalone` versus introducing a dedicated chart layered on `routerlib`.[^issue-5559-ic-7945636434][^issue-5559-ic-7946816175]

# Positions considered

- **Position A**: Add a linked mode inside `llm-d-router-standalone` (or name a new chart `llm-d-router`), sharing values alongside Envoy/Agentgateway proxy settings.[^issue-5559-ic-7945636434][^issue-5559-ic-7946816175]
- **Position B**: Add a dedicated `config/charts/llm-d-router-linked` chart layered on `routerlib` covering all three `cmd/router` pipeline modes (`passthrough`, `tokenize-once`, `disaggregated`), omitting Envoy, Agentgateway, `ext_proc`, `router.callerAuth`, leader election, and `server.loopback` (which `cmd/router` rejects).[^issue-5559-ic-7945636434][^issue-5559-ic-7946816175][^pr-5878]

# Outcome

Position B. One dedicated `llm-d-router-linked` chart (#5878) avoids inert Envoy/proxy/leader-election knobs in `llm-d-router-standalone`, avoids confusion with an umbrella chart or the `ghcr.io/llm-d/llm-d-router` image name, and selects among the three linked topologies via `router.linked.mode` and `pipeline` config without `server.loopback`.[^issue-5559-ic-7946816175][^pr-5878]

[^issue-5559-ic-7945636434]: [#5559](https://github.com/llm-d/llm-d-router/issues/5559#issuecomment-7945636434) (human:revit13)
[^issue-5559-ic-7946816175]: [#5559](https://github.com/llm-d/llm-d-router/issues/5559#issuecomment-7946816175) (human:ahg-g)
[^pr-5878]: [#5878](https://github.com/llm-d/llm-d-router/pull/5878) (human:revit13)
