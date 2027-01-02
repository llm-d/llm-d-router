---
type: Reference
title: Failure classes and section taxonomy
description: "Taxonomy of the 4 Stage-1 review playbook sections (External wire and engine contracts, Unencoded runtime hazards, Governance and compatibility policy, and Settled architectural boundaries) with 21 non-code rules."
tags: [taxonomy, "failure-classes", reference]
status: stable
---

# Section taxonomy

The 4 Stage-1 files contain 21 `When:`-triggered rules. They exclude contracts reviewers can infer from repository code, [AGENTS.md](../../../AGENTS.md), [docs/architecture.md](../../architecture.md), `.golangci.yml`, and `Makefile`.

[Historical counts](../provenance.json) for `2026-04-26` through `2026-12-28` cover 3,441 PRs (12,487 maintainer review items) and 1,607 issues (3,113 maintainer issue items). See the [update log](../log.md) for per-window details.

| Order | Section | Kind | Entries | Bundle file | Defect and review focus |
| ---: | --- | --- | ---: | --- | --- |
| 1 | External wire and engine contracts | `failure-class` | 6 | [`rules/external_wire_and_engine_contracts.md`](../rules/external_wire_and_engine_contracts.md) | Anthropic additive cache tokens, vLLM `continuous_usage_stats`, JSON passthrough and Python parser differentials, `Content-Length`/`GetBody` invalidation, RFC 9110 `Connection: upgrade`, `grpcio` `te: trailers` with package-qualified path, multi-line header scanning, client `Accept-Encoding` forwarding, pooled idle timeouts under the vLLM keep-alive, native engine `/render` passthrough, vLLM `prompt_token_ids` reuse conditions, stateful `/v1/responses` rejection, router-built P/D transfer params, ZMQ KV-event sequence recovery, and vLLM and SGLang prefix-cache hit caps and hybrid residency. |
| 2 | Unencoded runtime hazards | `failure-class` | 6 | [`rules/unencoded_runtime_hazards.md`](../rules/unencoded_runtime_hazards.md) | Unjoined timed-out `DataProducer` goroutines and `sync.Pool` buffer lifetimes, Envoy `ext_proc` early header-skip latency metrics, `SkipResponseProcessing`, and decode-pod filtering, SSE chunk-boundary carry and last-usage folding with `ResponseWriter` `Unwrap`, `(host, port, rank)` endpoint keys and rank-header fallback trimming, bounded metric labels and series cleanup, and no locks across network calls (including `EndpointExtractor.Extract`). |
| 3 | Governance and compatibility policy | `process` | 4 | [`rules/governance_and_compatibility_policy.md`](../rules/governance_and_compatibility_policy.md) | `N+2` deprecation shims for shipped surfaces vs zero shims for unshipped surfaces, plugin `Alpha`/`Beta`/`Stable` graduation (`v1` fields, optional interfaces, and `beta_maturity.yaml`) and frozen `v1` fixtures, holding PRs and temporary config workarounds coupled to unmerged engine contracts, versioned GIE CRDs, and `config/charts/` Helm vs `test/e2e/artifacts/` Kustomize. |
| 4 | Settled architectural boundaries | `direction` | 5 | [`rules/settled_architectural_boundaries.md`](../rules/settled_architectural_boundaries.md) | Overload shedding in `SaturationDetector`/`AdmissionPlugin`, single base model and role per `InferencePool` (with Coordinator/`cmd/router` multi-role disaggregation exception), external conversation history vs bounded routing state, `pkg/coordinator` vs `pkg/sidecar` responsibilities, and ingress-only header and P/D field sanitization (including non-text `StripTransferParams`, `x-override-*`/SGLang rank parity, and decoder-only sidecar SGLang `bootstrap_*`). |

# Section kinds

- **`failure-class` (2 sections, 12 rules)**: External wire contracts and non-local runtime execution hazards that cannot be inferred from local Go signatures alone.
- **`process` (1 section, 4 rules)**: Release compatibility windows, plugin tier graduation, upstream coupling policy, and shipped Helm packaging boundaries.
- **`direction` (1 section, 5 statements)**: Maintainer-settled architectural boundaries, explicit `- Accept:` exceptions, and `- Open:` fault lines across router components.
