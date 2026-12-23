---
type: Decision
title: "Claimed parsers handle sub-variants internally without passthrough fallback"
description: "Parsers claiming a route handle or reject all valid request variants internally (using PayloadMap and OpaqueResponse when un-tokenizable) rather than returning an ErrNotHandled sentinel to delegate to passthrough-parser."
tags: ["project-direction", "parsers", "security"]
status: stable
verified: { by: "human:ahg-g", at: "2026-12-15T03:16:49Z" }
sources:
  - { id: "pr-5067-r4911131635", resource: "https://github.com/llm-d/llm-d-router/pull/5067#discussion_r4911131635", author: "human:ahg-g", last_modified: "2026-12-15T03:16:49Z" }
---

# Context

Batched `/generate` requests on `sglanghttp-parser` (#5067, #5035) could not be tokenized by `GenerateRequest`, and an initial proposal added an `ErrNotHandled` sentinel to `pkg/epp/framework/interface/requesthandling/parser.go` so claimed parsers could fall back to `passthrough-parser`.[^pr-5067-r4911131635]

# Positions considered

- **Position A**: Add `ErrNotHandled` to the parser interface and route unmatched request shapes from claimed parsers through `passthrough-parser`.[^pr-5067-r4911131635]
- **Position B**: Keep `ErrNotHandled` out of the parser interface and handle all valid variants (such as batched `/generate` via `PayloadMap` and `OpaqueResponse: true` with an empty `GenerateRequest`) inside the claiming parser.[^pr-5067-r4911131635]

# Outcome

Position B (PR #5067 merged 2026-12-16). Coupling valid sub-variants of a claimed route to `passthrough-parser` breaks deployments that omit `passthrough-parser` in `requestHandler.parsers` to reject unclaimed paths, and `ParserRegistry.AllowsGRPCMethod` relies on claimed parsers owning their matched paths so an `ErrNotHandled` deferral on a gRPC parser would bypass `requestHandler.grpcAllowedMethods`. Claimed parsers must handle or reject variants on their routes internally.[^pr-5067-r4911131635]

[^pr-5067-r4911131635]: [#5067](https://github.com/llm-d/llm-d-router/pull/5067#discussion_r4911131635) (human:ahg-g)
