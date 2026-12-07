---
type: Decision
title: "Engine-specific wire schemas stay private to parsers and decoupled from handlers salvage"
description: "pkg/epp/framework/common/request/ holds engine-agnostic framework types only, while parser packages own engine wire schemas and opt into oversized-SSE usage salvage through SSEUsageSalvager."
tags: ["plugin-framework-contracts", "parsers", "sse"]
status: stable
sources:
  - { id: "pr-4680-r4732719887", resource: "https://github.com/llm-d/llm-d-router/pull/4680#discussion_r4732719887", author: "human:ahg-g", last_modified: "2026-11-29T18:59:51Z" }
---

# Context

Recovering SGLang token usage (`meta_info`) from dropped oversized SSE lines in `pkg/epp/handlers/usage_salvage.go` initially moved SGLang wire structs (`SGLangMetaInfo`, `SGLangMetaInfoKey`) into `pkg/epp/framework/common/request/` to share decoding between the parser and the handler.[^pr-4680-r4732719887]

Related rule: [SSE chunk boundaries, usage folding, and ResponseWriter Unwrap](../rules/unencoded_runtime_hazards.md#sse-chunk-boundaries-usage-folding-and-responsewriter-unwrap).

# Positions considered

- **Position A**: Export engine-specific wire structs such as `SGLangMetaInfo` in `pkg/epp/framework/common/request/` so `pkg/epp/handlers/` can decode them directly.[^pr-4680-r4732719887]
- **Position B**: Keep `pkg/epp/framework/common/request/` strictly engine-agnostic, keep engine wire structs private inside `parsers/*`, and expose an optional salvage hook on `fwkrh.Parser` (or generic `map[string]any` decoding in `usage_salvage.go`).[^pr-4680-r4732719887]

# Outcome

Position B. PR #4680 keeps `SGLangMetaInfo` private to `parsers/sglanghttp/` and defines the optional `SSEUsageSalvager` interface in [parser.go](../../../pkg/epp/framework/interface/requesthandling/parser.go) so [usage_salvage.go](../../../pkg/epp/handlers/usage_salvage.go) delegates field selection and bounded object decoding to the selected response parser without engine-specific branches in shared framework or handler packages.[^pr-4680-r4732719887]

[^pr-4680-r4732719887]: [#4680](https://github.com/llm-d/llm-d-router/pull/4680#discussion_r4732719887) (human:ahg-g)
