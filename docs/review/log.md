# Update Log

## 2027-01-02

* **Update**: Reconciled `origin/main` (`#6178`, `#5962`) into the `2026-12-23` refresh branch: preserved [Flow control remains opt-in by default until standalone default-on graduation](decisions/flow_control_opt_in_feature_gate_posture.md) (`#6178`) and [decisions/index.md](decisions/index.md) from `origin/main`, updated [coordinator_step_reruns_handoff_only_no_gateway_5xx_retry.md](decisions/coordinator_step_reruns_handoff_only_no_gateway_5xx_retry.md) for `#5962`, updated shifted Go line anchors in [coordinator_sglang_pd_streaming_abort.md](decisions/coordinator_sglang_pd_streaming_abort.md) and [disaggregated_flow_control_stage_modeling.md](open_questions/disaggregated_flow_control_stage_modeling.md), and regenerated [`docs/review_playbook.md`](../review_playbook.md).

## 2026-12-31

* **Update**: Merged `origin/main` into the `2026-12-23` refresh branch: kept [Isolate per-request plugin panics and fail-stop on shared loops](decisions/plugin_panic_isolation.md) (`#6302`) and the updated ZMQ KV-events forward-gap rule (`#6188`) from `origin/main`, updated shifted Go line anchors in [coordinator_sglang_pd_streaming_abort.md](decisions/coordinator_sglang_pd_streaming_abort.md) and [p2p_syncer_v2_incremental_and_ttl_expiry.md](decisions/p2p_syncer_v2_incremental_and_ttl_expiry.md), updated [in_process_router_remote_gateway_parity.md](decisions/in_process_router_remote_gateway_parity.md) for `#5972` and [kvevents_tier_scoped_clear_and_offload_tier_names.md](open_questions/kvevents_tier_scoped_clear_and_offload_tier_names.md) for merged `#5910`, and regenerated [`docs/review_playbook.md`](../review_playbook.md).

## 2026-12-29

* **Update**: Recorded in [flow_control_opt_in_feature_gate_posture.md](decisions/flow_control_opt_in_feature_gate_posture.md) and [decisions/index.md](decisions/index.md) that the `flowControl` gate is on by default (`#6178`).

## 2026-12-28

* **Update**: Revised [Isolate per-request plugin panics and fail-stop on shared loops](decisions/plugin_panic_isolation.md), [decisions/index.md](decisions/index.md), and `pkg/epp/flowcontrol/doc.go` to Position C (Hybrid: named wrappers on core per-request and data-layer hooks, `EvictionQueue` panic isolation for `EvictionFilterPolicy` and `EvictionOrderingPolicy`, `streamRecoveryInterceptor` on the `ext_proc` gRPC server with failure recording in `StreamingServer.Process` before `Session.Close`, and fail-stop for processor-loop flow-control, health-probe, and startup hooks), reverted the waiting-queue half of `#5902`, and verified [`docs/review_playbook.md`](../review_playbook.md) (`#6302`, `#5567`).
* **Update**: Changed the ZMQ KV-events rule in [external_wire_and_engine_contracts.md](rules/external_wire_and_engine_contracts.md) to keep pod state on a forward gap until a snapshot loads, updated its consequence and first example in [`provenance.json`](provenance.json), and regenerated [`docs/review_playbook.md`](../review_playbook.md) (`#6188`).

## 2026-12-24

* **Update**: Dropped the `llm-d.ai/v1` migration clause from the N+2 deprecation rule in [governance_and_compatibility_policy.md](rules/governance_and_compatibility_policy.md) and the `v1alpha1` test clause from its consequence in [`provenance.json`](provenance.json), and regenerated [`docs/review_playbook.md`](../review_playbook.md) when removing the `llm-d.ai/v1alpha1` EndpointPickerConfig apiVersion (`#5723`).
* **Update**: Reconciled stale `v1alpha1/` references in [governance_and_compatibility_policy.md](rules/governance_and_compatibility_policy.md), [`provenance.json`](provenance.json), and [failure_classes.md](references/failure_classes.md) (`#5723`), updated [coordinator_step_reruns_handoff_only_no_gateway_5xx_retry.md](decisions/coordinator_step_reruns_handoff_only_no_gateway_5xx_retry.md) (`#5873`), [multimodal_epd_failure_recovery.md](open_questions/multimodal_epd_failure_recovery.md) (`#5899`), and [plugin_panic_isolation.md](decisions/plugin_panic_isolation.md) (`#5872`) against `origin/main`, and regenerated [`docs/review_playbook.md`](../review_playbook.md).

## 2026-12-23

* **Activity from 2026-12-07 through 2026-12-23**: 515 PRs had review activity: 1,537 new or updated inline threads and 781 top-level reviews. Of those PRs, 340 had new inline threads. The window also included 594 comments on 171 issues.
* **Counts**: The window overlaps the historical counts through `2026-12-07`. For example, both include [#4988](https://github.com/llm-d/llm-d-router/pull/4988#discussion_r4816345199) and [#4928](https://github.com/llm-d/llm-d-router/pull/4928#pullrequestreview-6220996514). Without a complete list of historical IDs, we cannot deduplicate the two windows.
* **Update**: Refined 6 existing Stage-1 rules and reinforced 2 across `rules/*.md` (21 rules total): [Client JSON passthrough, Content-Length, and Connection upgrade](rules/external_wire_and_engine_contracts.md#client-json-passthrough-content-length-and-connection-upgrade), [No locks held across network calls](rules/unencoded_runtime_hazards.md#no-locks-held-across-network-calls), [Bounded metric labels and series cleanup](rules/unencoded_runtime_hazards.md#bounded-metric-labels-and-series-cleanup), [N+2 deprecation for shipped surfaces and zero shims for unshipped surfaces](rules/governance_and_compatibility_policy.md#n2-deprecation-for-shipped-surfaces-and-zero-shims-for-unshipped-surfaces), [Plugin Alpha, Beta, and Stable graduation and frozen v1 fixtures](rules/governance_and_compatibility_policy.md#plugin-alpha-beta-and-stable-graduation-and-frozen-v1-fixtures), [Unmerged upstream engine contracts and versioned GIE CRDs](rules/governance_and_compatibility_policy.md#unmerged-upstream-engine-contracts-and-versioned-gie-crds), [Homogeneous base model and role per InferencePool](rules/settled_architectural_boundaries.md#homogeneous-base-model-and-role-per-inferencepool), and [Ingress-only header stripping](rules/settled_architectural_boundaries.md#ingress-only-header-stripping). Graduated [Deprecate and remove sidecar chunked decode](decisions/sidecar_chunked_decode_removal.md) and [Coordinator SGLang HTTP /generate P/D scoping, bootstrap_port, and prefill abort telemetry](decisions/coordinator_sglang_pd_streaming_abort.md) from `open_questions/` to `decisions/` and added 8 decisions (49 total in [decisions/index.md](decisions/index.md), retaining [Plugin panics recovered at the call, failing the affected request](decisions/plugin_panic_isolation.md) from `#5893`). Added 8 open questions and updated 5 ([Multimodal E/P/D failure recovery and M-RoPE decode metadata](open_questions/multimodal_epd_failure_recovery.md), [Disaggregated serving stage modeling in EPP flow control](open_questions/disaggregated_flow_control_stage_modeling.md), [Prefix-cache affinity decode hotspot release formula](open_questions/prefix_cache_affinity_hotspot_release.md), [Tokens-in/tokens-out engine frontend deployment topology and parity](open_questions/tokens_in_tokens_out_frontend_integration.md), and [Design proposal storage in repository vs issues](open_questions/design_proposals_location.md); 21 total in [open_questions/index.md](open_questions/index.md)). Advanced [`provenance.json`](provenance.json) watermarks (`mined_through_pr` `3691`, `mined_through_issue` `5926`, `mined_through_date` `2026-12-23`) and `stale_after` timestamps to `2027-06-23T00:00:00Z`, and regenerated [`docs/review_playbook.md`](../review_playbook.md).

## 2026-12-22

* **Update**: Settled [Plugin panics recovered at the call, failing the affected request](decisions/plugin_panic_isolation.md) with Position A, as decided in `#5567`: moved it from `open_questions/` to `decisions/` and updated [unencoded_runtime_hazards.md](rules/unencoded_runtime_hazards.md), [open_questions/index.md](open_questions/index.md) and [decisions/index.md](decisions/index.md) (`#2105`).

## 2026-12-21

* **Update**: Routed `cmd/router/**` in [review_a_pull_request.md](playbooks/review_a_pull_request.md) alongside `cmd/epp/**` and `cmd/coordinator/**` when adding the `cmd/router` binary (`#5559`).

## 2026-12-20

* **Update**: Routed `pkg/epp/proxy/**` in [review_a_pull_request.md](playbooks/review_a_pull_request.md) alongside `pkg/epp/handlers/**` when adding the in-process proxy adapter over `engine.Session` (`#5559`).

## 2026-12-19

* **Update**: Updated `objectives_file.go` references in [non_kubernetes_objectives_schema.md](decisions/non_kubernetes_objectives_schema.md) to `pkg/epp/engine/objectives.go` when moving objectives file loading into `pkg/epp/engine` (`#5196`).
* **Update**: Updated `usage_salvage.go` references in [parser_owned_wire_schemas_and_salvage_boundary.md](decisions/parser_owned_wire_schemas_and_salvage_boundary.md) from `pkg/epp/handlers/` to `pkg/epp/engine/` when introducing `engine.Session` (`#5196`).
* **Update**: Routed `pkg/epp/engine/**` in [review_a_pull_request.md](playbooks/review_a_pull_request.md) alongside `pkg/epp/server/**` and `pkg/epp/controller/**` when splitting transport-neutral EPP options out of `pkg/epp/server` (`#5196`).

## 2026-12-16

* **Update**: Codified Phase 1 plugin graduation criteria (`Alpha` -> `Beta` micro-benchmark, user guide, behavioral test, config example; `Beta` -> `Stable` frozen v1 fixtures; existing plugin micro-benchmark regression checks) in [Plugin graduation path across Alpha, Beta, and Stable tiers](decisions/plugin_graduation_tiers.md), [governance_and_compatibility_policy.md](rules/governance_and_compatibility_policy.md), and [prepare_a_pull_request.md](playbooks/prepare_a_pull_request.md); routed `test/testdata/plugins/**` in [review_a_pull_request.md](playbooks/review_a_pull_request.md) and [`provenance.json`](provenance.json); and regenerated [`docs/review_playbook.md`](../review_playbook.md).

## 2026-12-07

* **Update**: Mined maintainer review threads and issues from `2026-10-30` through `2026-12-07` (917 pull requests, 2586 public review items, 232 issues, 566 issue comments). Added 1 Stage-1 rule ([vLLM and SGLang prefix-cache hit caps and hybrid residency](rules/external_wire_and_engine_contracts.md#vllm-and-sglang-prefix-cache-hit-caps-and-hybrid-residency)), refined 18 existing Stage-1 rules, and reinforced 2 across `rules/*.md` (21 rules total). Graduated [Non-Kubernetes InferenceObjective file schema](decisions/non_kubernetes_objectives_schema.md) from `open_questions/` to `decisions/` (`#3502`), added 8 decisions (38 total in [decisions/index.md](decisions/index.md)), added 6 open questions and updated [Prefix-cache affinity decode hotspot release formula](open_questions/prefix_cache_affinity_hotspot_release.md) (16 total in [open_questions/index.md](open_questions/index.md)), advanced [`provenance.json`](provenance.json) watermarks (`mined_through_pr` `3587`, `mined_through_issue` `5035`, `mined_through_date` `2026-12-07`) and `stale_after` timestamps to `2027-06-07T00:00:00Z`, and regenerated [`docs/review_playbook.md`](../review_playbook.md).

## 2026-11-27

* **Update**: Settled [Sub-agent wire identity for concurrent KV session accounting](decisions/sub_agent_wire_identity.md) with Position B in `#4159`: moved it from `open_questions/` to `decisions/` and updated [open_questions/index.md](open_questions/index.md) and [decisions/index.md](decisions/index.md).

## 2026-11-26

* **Update**: Routed two packages that had no row in [review_a_pull_request.md](playbooks/review_a_pull_request.md): `pkg/epp/framework/common/duration/**` (`#4375`) to `None (AGENTS.md and repo search only)`, and `pkg/epp/framework/plugins/requesthandling/forwardtokens/**` (`#3706`) with the engine wire contracts and the compatibility policy, because it writes token IDs into the request body sent to vLLM and registers a configurable plugin type. A `review-playbook` job in the `CI - Lint` workflow runs `python3 hack/render_playbook.py --check`, so a pull request that adds an unrouted production Go file fails there. [AGENTS.md](../../AGENTS.md) and [maintain_review_bundle.md](playbooks/maintain_review_bundle.md) list adding a package as a case that updates the routing table.

## 2026-11-21

* **Update**: Added `Testing` guidelines and test review checks to [AGENTS.md](../../AGENTS.md#testing), clarified that `make presubmit` runs no Go tests, and updated [prepare_a_pull_request.md](playbooks/prepare_a_pull_request.md) to run targeted `-race` tests (including `make -f Makefile.coord.mk test-unit` for coordinator code) alongside `make presubmit`.

## 2026-11-07

* **Update**: Added a first step to [review_a_pull_request.md](playbooks/review_a_pull_request.md) and a matching bullet to [AGENTS.md](../../AGENTS.md): a reviewer fetches the pull request's base branch and reads the instruction files and routed rule files from the base tip, because a checked-out pull request branch can carry a copy from before a refresh (`#4028` added routing for `pkg/common/grpc/**` and three rules that a review of `#4008` from its merge base did not see).

## 2026-11-05

* **Update**: Mined maintainer review threads and issues for pull requests `#3512` to `#3744` with comments through `2026-10-30T14:00:00Z` (59 pull requests, 85 review threads, 35 issues). Added 3 Stage-1 rules (router-built P/D `kv_transfer_params`, bounded metric labels and series cleanup, no locks held across network calls), refined the SSE chunk-boundary usage rule, the client header passthrough rule (`Accept-Encoding`), and the ingress stripping rule (every client entry point), dropped the constant-location sentence already covered by [AGENTS.md](../../AGENTS.md), routed `pkg/*/metrics/**` and observability packages to [unencoded_runtime_hazards.md](rules/unencoded_runtime_hazards.md), and recorded `corpus.mined_through_pr` `3534` (below the lowest pull request still open on `2026-10-30`, `#3535`) in [`provenance.json`](provenance.json).
* **Update**: Matched routing globs and rule paths to the current tree: `pkg/epp/framework/plugins/requesthandling/**` replaces the merged `requestcontrol` plugin and interface packages (`#3830`), `pkg/common/grpc/**` routes with the engine wire contracts, and `test/e2e/artifacts/` replaces the removed `deploy/` Kustomize tree (`#3034`). Raised the documented Stage-1 budget in [maintain_review_bundle.md](playbooks/maintain_review_bundle.md) to `9,500` bytes and linked the `refresh-review-playbook` skill under `.agents/skills/`.

## 2026-11-03

* **Update**: Pruned Stage-1 `rules/*.md` from 12 files (53 rules) to 4 files (17 `When:`-triggered non-code rules) by removing contracts inferable from repository code search and `AGENTS.md`, removed broad `- Accept:` nit-suppression waivers, updated `AGENTS.md` and [review_a_pull_request.md](playbooks/review_a_pull_request.md) to the two-pass additive review protocol (`0` to `2` rule files per diff with explicit `None (AGENTS.md and repo search only)` routing rows), updated `hack/render_playbook.py` and [`provenance.json`](provenance.json), and regenerated [`docs/review_playbook.md`](../review_playbook.md).
* **Update**: Expanded diff-path routing in [review_a_pull_request.md](playbooks/review_a_pull_request.md) to cover all non-test Go packages under `cmd/`, `pkg/`, and `internal/`, added production Go routing coverage, unified `rules/index.md` section discovery, code-span-safe link validation, and `provenance.json` schema validation to `hack/render_playbook.py`, and removed duplicate verbosity-guard prose from `rules/observability.md`.

## 2026-11-02

* **Update**: Refactored the review bundle into a two-stage workflow: stripped YAML frontmatter, `sources:`, and `[^id]` footnotes from Stage-1 `rules/*.md`, removed 5 rules duplicating `AGENTS.md` and CI linters (58 to 53 rules), moved all citation provenance, `stale_after` timestamps, recurrence counts, and per-rule consequences into [`provenance.json`](provenance.json), compiled a human-readable [`docs/review_playbook.md`](../review_playbook.md) via `hack/render_playbook.py`, restricted path existence validation to routing-table globs in [review_a_pull_request.md](playbooks/review_a_pull_request.md), and moved `stale_after` expiration enforcement into opt-in `--check-staleness`.
* **Update**: Added `stale_after` freshness, `Applies to` glob, diff-path routing table glob, and backticked repository path existence checks to `hack/render_playbook.py`, and expanded [Maintain the review knowledge bundle](playbooks/maintain_review_bundle.md) with the same-PR, rule-authoring, and periodic audit loops.

## 2026-11-01

* **Update**: Capped per-rule representative citations at three threads across `rules/`, compacted `sources:` entries to single-line YAML flow mappings, added unused-source validation to `hack/render_playbook.py`, and recorded context-bounded loading guidance in [Review a pull request](playbooks/review_a_pull_request.md).

## 2026-10-29

* **Creation**: Imported 12 `Review Rule Set` concepts (58 rules) under `rules/`, 28 `Decision` concepts under `decisions/` (including 5 human-verified maintainer decisions by `human:liu-cong`), 12 `Open Question` concepts under `open_questions/`, 3 `Reference` concepts under `references/`, and 3 `Playbook` concepts under `playbooks/` from commit `c50f49e7` and the `2026-04-26` to `2026-10-26` GitHub review dump.
