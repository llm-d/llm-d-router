# Review Playbook

<!-- Generated from docs/review/ by hack/render_playbook.py. Do not edit directly; regenerate with: python3 hack/render_playbook.py -->

> **Two-stage workflow:** This file is the compiled human-readable review guide for contributors and maintainers, combining targeted non-code review rules with rationale, accepted exceptions, open questions, and representative pull request threads. Coding and review agents must not load `docs/review_playbook.md` or `docs/review/provenance.json`; agents inspect code and search the repository first, then route changed paths through [review_a_pull_request.md](review/playbooks/review_a_pull_request.md) to load at most `0` to `2` matching rule files under `docs/review/rules/`. See [AGENTS.md](../AGENTS.md) for repository-wide coding, prose, logging, constant-reuse, and pull request rules.

## Contents

- [External wire and engine contracts](#external-wire-and-engine-contracts) (6 rules)
- [Unencoded runtime hazards](#unencoded-runtime-hazards) (6 rules)
- [Governance and compatibility policy](#governance-and-compatibility-policy) (4 rules)
- [Settled architectural boundaries](#settled-architectural-boundaries) (5 rules)

## External wire and engine contracts

External API token semantics, engine streaming and render wire contracts, HTTP header invariants and engine keep-alive, vLLM prompt_token_ids reuse conditions, router-built P/D transfer params, ZMQ KV-event sequence recovery, and prefix-cache hit caps and hybrid residency not visible in router Go structs.

### Anthropic split prompt tokens and vLLM streaming usage flags

When mapping usage or `stream_options`: sum Anthropic `/v1/messages` prompt as `input_tokens + cache_read_input_tokens + cache_creation_input_tokens` (no `total_tokens`/`input_tokens_details`); keep vLLM `continuous_usage_stats` apart from `include_usage`.

- **Why it matters:** Ignoring Anthropic cache token fields undercounts prompt tokens, assuming OpenAI Responses fields like total_tokens or input_tokens_details breaks Anthropic usage rewriting, and injecting include_usage alongside continuous_usage_stats alters vLLM stream shape.
- **Examples:** Observed in 65 PRs: [#4206](https://github.com/llm-d/llm-d-router/pull/4206#discussion_r4765206205), [#2391](https://github.com/llm-d/llm-d-router/pull/2391#discussion_r3798712574), [#848](https://github.com/llm-d/llm-d-router/issues/848)

### Client JSON passthrough, Content-Length, and Connection upgrade

When decoding JSON/headers or in engine HTTP pools: decode inspected keys only (`kv_transfer_params` raw), reject unparsed bodies naming stripped keys or non-bool `stream` (Python takes BOM/UTF-16, coerces `stream`), update `Content-Length`/`GetBody` on rewrite, drop `Accept-Encoding` on decode, keep idle timeout `<5s` (vLLM keep-alive), and scan `Connection`/`te`/`content-type` lines (`upgrade`; `grpcio` `te: trailers`+pkg path).

- **Why it matters:** Go encoding/json vs Python json.loads/Pydantic differentials let BOM/UTF-16/duplicate keys or non-bool stream bypass sanitization or misroute streaming, map[string]any boxes large prompt_token_ids arrays, stale Content-Length/GetBody corrupts rewrites/retries, forwarding Accept-Encoding breaks router decoding, pooled connections idling past vLLM's 5s keep-alive fail with EOF or 502, and gating gRPC detection on single-map content-type alone lets grpcio (te: trailers without content-type) and duplicate header lines bypass allowlists or response guards.
- **Settled decisions:** [Opt-in backend request priority rewrite via PriorityRewriter interface](review/decisions/opt_in_backend_priority_rewrite.md), [Claimed parsers handle sub-variants internally without passthrough fallback](review/decisions/claimed_parsers_handle_variants_without_passthrough_fallback.md).
- **Examples:** Observed in 67 PRs: [#5158](https://github.com/llm-d/llm-d-router/pull/5158#discussion_r4977697927), [#5657](https://github.com/llm-d/llm-d-router/pull/5657#discussion_r4994147823), [#4813](https://github.com/llm-d/llm-d-router/pull/4813#discussion_r4761258377)

### Native engine render passthrough and stateful Responses rejection

When integrating APIs, `/v1/responses`, or reusing `prompt_token_ids`: forward raw bodies to engine `/render` (envelopes stay in engine). Reuse IDs only per vLLM (chat re-renders on `echo`, non-text parts, truthy coerced `return_prompt_text`). Reject Responses `previous_response_id`, `conversation`, `background`, `file_id` (no external hydrate); allow `store: true`.

- **Why it matters:** Router-side prompt or response-envelope translation drifts from backend templates, ignoring background/file_id or delegating external hydration violates the stateless router boundary, rejecting store: true breaks stateless clients, and reusing prompt_token_ids where vLLM re-renders (or the reverse) diverges routed tokens from the worker's and drops prompt_text.
- **Reviewers accept:** Interim translation while engine lacks `/render` ([#1896](https://github.com/llm-d/llm-d-router/pull/1896#issuecomment-4924616643), [#1896](https://github.com/llm-d/llm-d-router/pull/1896#pullrequestreview-4657668118)).
- **Settled decision:** [In-process prompt reuse preserves remote-gateway routing](review/decisions/in_process_router_remote_gateway_parity.md).
- **Examples:** Observed in 29 PRs: [#2596](https://github.com/llm-d/llm-d-router/issues/2596#issuecomment-6806972531), [#3992](https://github.com/llm-d/llm-d-router/pull/3992#discussion_r4505293227), [#5739](https://github.com/llm-d/llm-d-router/pull/5739#discussion_r5059133562)

### Router-built P/D transfer params

When building P/D transfer params: set required keys (vLLM NIXL: `remote_request_id`, gate `do_remote_prefill` on `remote_block_ids`; SGLang 1.0 prefill: `bootstrap_host`), offset P2P `remote_port` by DP rank, fresh MoRI-IO `transfer_id` UUID, never mix engine keys, drop `ec_transfer_params` on decode.

- **Why it matters:** Setting do_remote_prefill without remote_block_ids crashes vLLM NIXL, omitting SGLang 1.0 bootstrap_host or P2P DP-rank port offsets breaks KV transfer, and reusing x-request-id for MoRI-IO transfer_id overwrites in-flight mappings.
- **Settled decision:** [SGLang HTTP /generate routing, bootstrap port, and decode aborts](review/decisions/coordinator_sglang_pd_streaming_abort.md).
- **Examples:** Observed in 7 PRs: [#4734](https://github.com/llm-d/llm-d-router/pull/4734#discussion_r4780018274), [#4533](https://github.com/llm-d/llm-d-router/pull/4533#discussion_r4761230314), [#4181](https://github.com/llm-d/llm-d-router/pull/4181#pullrequestreview-5859643295)

### ZMQ KV-events sequence gaps and worker epoch resets

When consuming ZMQ KV-events: purge pod on epoch resets (`seq < lastSeq`); on forward gaps (`seq > lastSeq && seq-lastSeq > 1`) keep pod state until snapshot loads, purging before its batches. Skip unknown msgpack tags per event with signal.

- **Why it matters:** Purging on a forward PUB/SUB gap before a snapshot loads wipes warm prefix indexes and shared consumers if the load fails, keeping pod state after an epoch reset scores blocks of the old process, lastSeq+1 overflows uint64, and dropping whole batches on unknown msgpack tags breaks forward compatibility.
- **Settled decision:** [DataLayer extractor validation and typed KV-event consumer registration](review/decisions/datalayer_validation_and_typed_kv_event_consumers.md).
- **Examples:** Observed in 36 PRs: [#6188](https://github.com/llm-d/llm-d-router/pull/6188#issuecomment-8149194798), [#4942](https://github.com/llm-d/llm-d-router/pull/4942#discussion_r4810516528), [#1887](https://github.com/llm-d/llm-d-router/pull/1887#discussion_r3684757376)

### vLLM and SGLang prefix-cache hit caps and hybrid residency

When computing prefix matches or P/D residency: apply `prompt_len - 1` (before EAGLE bigrams) on match without truncating seeding; use `CacheBlockSize` for hybrid SWA/Mamba; index decode pods by default.

- **Why it matters:** Truncating index seeding instead of match-time lookup loses valid prefixes, reading prefix_match_unit outside align mode miscomputes hybrid SWA/Mamba blocks, and excluding decode pods by default breaks standard-attention P/D cache affinity.
- **Settled decision:** [Fixed 4-byte prefixhash packing and vllm tokenizer over configurable bytesPerToken presets](review/decisions/fixed_prefixhash_packing_over_bytes_per_token_knobs.md).
- **Examples:** Observed in 4 PRs: [#3912](https://github.com/llm-d/llm-d-router/pull/3912#discussion_r4670386392), [#4525](https://github.com/llm-d/llm-d-router/pull/4525#discussion_r4691739739), [#3760](https://github.com/llm-d/llm-d-router/pull/3760#discussion_r4435738983)

## Unencoded runtime hazards

Non-local concurrency, Envoy ext_proc skip-path, SSE chunk-boundary accumulation, ResponseWriter wrapper, multi-worker DP endpoint-key, metric cardinality, and lock-across-network hazards not visible in local function signatures.

### Unjoined timed-out DataProducer goroutines and buffer lifetimes

When writing `DataProducer` plugins around `dataProducerPluginsWithTimeout`: timeout does not join the producer, so check `ctx.Err()` before writes, replace structs instead of mutating shared `*InferenceRequestBody` or `TokenizedRequest` slices in place, and never recycle aliased `sync.Pool` buffers.

- **Why it matters:** Mutating shared *InferenceRequestBody fields or shallow-copied TokenizedRequest slices after DataProducer timeout causes data races with unjoined producer goroutines.
- **Settled decision:** [Isolate per-request plugin panics and fail-stop on shared loops](review/decisions/plugin_panic_isolation.md).
- **Examples:** Observed in 46 PRs: [#4732](https://github.com/llm-d/llm-d-router/pull/4732#discussion_r4736740625), [#3884](https://github.com/llm-d/llm-d-router/pull/3884#discussion_r4451933613), [#822](https://github.com/llm-d/llm-d-router/pull/822#discussion_r3182740756)

### Envoy ext_proc early header-skip metrics and decode-pod filtering

When changing Envoy `ext_proc` handlers or `SkipResponseProcessing`: record latency and one outcome on early-skip exits, restrict disaggregated fallbacks to decode pods, keep `SkipResponseProcessing: false` when hooks track in-flight load, echo unmodified bodies under `FULL_DUPLEX_STREAMED`, and return typed `errcommon.Error`.

- **Why it matters:** SkipResponseProcessing releases InFlightLoadProducer at dispatch, skipping unmodified body echoes under FULL_DUPLEX_STREAMED sends empty bodies upstream, and unmapped Go errors abort ext_proc and fail open under failure_mode_allow.
- **Examples:** Observed in 43 PRs: [#4463](https://github.com/llm-d/llm-d-router/pull/4463#discussion_r4694293201), [#4193](https://github.com/llm-d/llm-d-router/pull/4193#discussion_r4548968813), [#3964](https://github.com/llm-d/llm-d-router/pull/3964#discussion_r4519395325)

### SSE chunk boundaries, usage folding, and ResponseWriter Unwrap

When parsing streams, folding usage, or wrapping `http.ResponseWriter`: `ext_proc` splits SSE at any byte and coalesces frames, so carry partial lines capping every line, keep `ParseResponse` stateless (never key by `context.Context`), merge non-zero usage without zeros overwriting counts, and implement `Unwrap()` for `http.Flusher`.

- **Why it matters:** Keying stream parser state by context.Context leaks request bodies on aborted streams, uncapped single-chunk lines allow unbounded memory growth, and overwriting usage across coalesced gRPC/SSE frames drops token counts.
- **Settled decisions:** [Engine-specific wire schemas stay private to parsers and decoupled from handlers salvage](review/decisions/parser_owned_wire_schemas_and_salvage_boundary.md), [Endpoint health stall detection measures transport liveness without SSE parsing](review/decisions/endpoint_health_transport_liveness_without_sse_parsing.md).
- **Examples:** Observed in 20 PRs: [#4189](https://github.com/llm-d/llm-d-router/pull/4189#discussion_r4575189054), [#4030](https://github.com/llm-d/llm-d-router/pull/4030#discussion_r4503817243), [#3650](https://github.com/llm-d/llm-d-router/pull/3650#pullrequestreview-5684616751)

### Multi-worker DP endpoint keys by host, port, and rank

When keying per-endpoint maps, prefix indexes, ZMQ sockets, allowlists, or DP routing: key by `(host, port, rank)` (ranks share a pod IP), and omit fallbacks under `x-data-parallel-rank`.

- **Why it matters:** Keying per-endpoint maps or KV-event watches by Address:Port collides across DP ranks sharing a pod IP, and Envoy applies a single x-data-parallel-rank header to every fallback destination.
- **Settled decision:** [Explicit per-rank endpoints for SGLang internal DP/DEP disaggregation](review/decisions/sglang_dp_rank_explicit_endpoints.md).
- **Examples:** Observed in 16 PRs: [#3820](https://github.com/llm-d/llm-d-router/pull/3820#discussion_r4691044085), [#3761](https://github.com/llm-d/llm-d-router/pull/3761#discussion_r4427523726), [#2831](https://github.com/llm-d/llm-d-router/pull/2831#discussion_r4033597903)

### Bounded metric labels and series cleanup

When adding Prometheus `*Vec` labels or buckets: wrap caller-controlled values (`model_name`, `fairness_id`) in `BoundedLabel` everywhere, `Pin` known constants at init, skip `GaugeVec` writes on overflow, avoid per-pod `GaugeVec` labels, delete removed series, and cap buckets.

- **Why it matters:** Unpinned constants collapse into other under cap exhaustion, GaugeVec overflow corrupts shared other gauges, skipping writes without DeleteLabelValues when global capacity drops to zero leaves stale GaugeVec samples, and per-pod GaugeVec labels churn remote TSDB indexes across rollouts even with DeleteLabelValues.
- **Examples:** Observed in 12 PRs: [#5564](https://github.com/llm-d/llm-d-router/pull/5564#discussion_r4988484509), [#4711](https://github.com/llm-d/llm-d-router/pull/4711#discussion_r4732628607), [#3694](https://github.com/llm-d/llm-d-router/pull/3694#discussion_r4395951470)

### No locks held across network calls

When holding a scheduling-path mutex (including TTL-expiry callbacks) or writing `EndpointExtractor.Extract`: never run synchronous Redis, HTTP, gRPC, or polymorphic `kvblock.Index` network I/O (`Extract` runs under the datastore lock); copy state or run async with a bounded or plugin context.

- **Why it matters:** Holding a shared scheduling mutex in TTL-expiry callbacks, inside EndpointExtractor.Extract under the datastore lock, or across polymorphic kvblock.Index calls stalls request readers behind Redis or network round trips.
- **Examples:** Observed in 3 PRs: [#4392](https://github.com/llm-d/llm-d-router/pull/4392#discussion_r4856735450), [#3701](https://github.com/llm-d/llm-d-router/pull/3701#discussion_r4453079679), [#3701](https://github.com/llm-d/llm-d-router/pull/3701#discussion_r4414852205)

## Governance and compatibility policy

Release deprecation policy, plugin graduation tiers and frozen Stable v1 fixtures, upstream engine and GIE CRD coupling rules, and shipped Helm vs local Kustomize boundaries.

### N+2 deprecation for shipped surfaces and zero shims for unshipped surfaces

When adding, renaming, or removing CLI flags, config APIs/fields, plugin types, headers, or metrics: keep `N+2` shims and startup warnings on shipped surfaces (check Viper `IsSet`), pair `llm-d/llm-d` `main` default changes with a guide PR, and drop unshipped shims.

- **Why it matters:** Removing struct fields under non-strict Viper silently drops operator configs without N+2 warnings, and uncoordinated default changes break llm-d/llm-d main guides.
- **Reviewers accept:** Failing closed behind an opt-in flag for a shipped security exposure ([#4106](https://github.com/llm-d/llm-d-router/pull/4106#discussion_r4516280144), [#4106](https://github.com/llm-d/llm-d-router/pull/4106#discussion_r4614940274)).
- **Settled decisions:** [Two-release deprecation shims required even during pre-1.0 config refactors](review/decisions/two_release_deprecation_shims_for_pre_v1_config.md), [Delete stranded deprecation helpers in the removal pull request](review/decisions/delete_stranded_deprecation_helpers_immediately.md), [Deprecate and remove sidecar chunked decode](review/decisions/sidecar_chunked_decode_removal.md), [Explicit EPP HA mode enforced by a Helm render failure instead of N and N+1 warnings](review/decisions/explicit_epp_ha_mode_render_failure.md).
- **Examples:** Observed in 78 PRs: [#5887](https://github.com/llm-d/llm-d-router/pull/5887#discussion_r5029584551), [#5060](https://github.com/llm-d/llm-d-router/pull/5060#discussion_r4925458293), [#4676](https://github.com/llm-d/llm-d-router/pull/4676#discussion_r4810159731)

### Plugin Alpha, Beta, and Stable graduation and frozen v1 fixtures

When registering plugins, changing params/interfaces, or editing `apix/config/` or `test/testdata/plugins/`: start at `Alpha`, keep unsettled fields out of `apix/config/v1/`, hold `Beta` two minors (defer no-op params; extend Beta/Stable interfaces via optional interfaces), promote replacements before switching defaults, and freeze `Stable` fixtures. Non-grandfathered `Beta` registrations (incl. direct-to-`Beta` parsers) require [graduation artifacts](review/decisions/plugin_graduation_tiers.md) in `beta_maturity.yaml`, and plugin edits need regression-free micro-benchmarks.

- **Why it matters:** Putting Alpha fields in apix/config/v1/, shipping no-op params or missing beta_maturity.yaml artifacts for Beta plugins, or adding required methods to Beta/Stable interfaces causes premature N+2 lock-in or breaks out-of-tree implementations, while demanding Alpha for sibling parsers causes false-positive review friction.
- **Reviewers accept:** Parameterless or sibling parsers registered at `Beta` matching `Beta` parsers or default charts (still requires `beta_maturity.yaml`) ([#3904](https://github.com/llm-d/llm-d-router/pull/3904#discussion_r4486242071), [#4008](https://github.com/llm-d/llm-d-router/pull/4008#discussion_r4500491355)).
- **Settled decisions:** [Plugin graduation path across Alpha, Beta, and Stable tiers](review/decisions/plugin_graduation_tiers.md), [Offline doctor replay first with in-process shadow scheduling profiles on hold](review/decisions/shadow_scheduling_profiles_vs_offline_replay.md).
- **Examples:** Observed in 21 PRs: [#5155](https://github.com/llm-d/llm-d-router/pull/5155#discussion_r4890241412), [#5055](https://github.com/llm-d/llm-d-router/pull/5055#discussion_r4842737438), [#4298](https://github.com/llm-d/llm-d-router/pull/4298#discussion_r4785852877)

### Unmerged upstream engine contracts and versioned GIE CRDs

When targeting engine flags, endpoints, transports, or wire formats, or updating GIE CRDs/protos: hold or split changes coupled to unmerged upstream contracts (no temporary config workarounds), and use versioned GIE CRDs/protos without vendoring (`test/e2e/artifacts/components/crds-istio` is the sole local-dev exception).

- **Why it matters:** Merging router code against unmerged upstream engine transports or wire formats creates dead or incompatible wire behavior when upstream changes before merge, and temporary config-parameter workarounds add N+2 deprecation debt.
- **Settled decisions:** [Remote buf generation without vendoring upstream engine proto trees](review/decisions/remote_buf_proto_generation_without_vendoring.md), [vLLM Coord-Text-Tok Loopback frontend over dropped StageRPC UDS path](review/decisions/vllm_coord_text_tok_loopback_over_stage_rpc.md), [Orchestrator-stamped revision labels over engine render_fingerprint for Loopback skew protection](review/decisions/revision_label_skew_protection_over_render_fingerprint.md).
- **Open question:** Whether unmodified upstream CRDs used by tests are fetched from GitHub on every run ([#1482](https://github.com/llm-d/llm-d-router/pull/1482#issuecomment-4633716490)) or cached in the repository to avoid rate-limited fetch failures ([#1482](https://github.com/llm-d/llm-d-router/pull/1482#issuecomment-4661288603)) ([details](review/open_questions/upstream_test_crd_caching.md)).
- **Examples:** Observed in 26 PRs: [#4831](https://github.com/llm-d/llm-d-router/issues/4831#issuecomment-7657913608), [#4828](https://github.com/llm-d/llm-d-router/issues/4828#issuecomment-7488601113), [#4566](https://github.com/llm-d/llm-d-router/pull/4566#pullrequestreview-6070012567)

### Helm charts in config/charts/ and local Kustomize in test/e2e/artifacts/

When changing manifests or flags under `config/charts/` or `test/e2e/artifacts/`: ship end-user surfaces only via `config/charts/` Helm charts and structured config; `test/e2e/artifacts/` Kustomize is for local kind/E2E only.

- **Why it matters:** Shipping production flags only in test/e2e/artifacts/ Kustomize overlays leaves Helm chart installations missing supported configuration.
- **Reviewers accept:** Kustomize updates for local kind/E2E ([Helm charts for end-user releases and test/e2e/artifacts Kustomize manifests for local kind and E2E](review/decisions/helm_release_charts_with_dev_kustomize_manifests.md), [#1177](https://github.com/llm-d/llm-d-router/issues/1177#issuecomment-4478503514), [#2048](https://github.com/llm-d/llm-d-router/pull/2048#discussion_r3596786577)).
- **Settled decision:** [Dedicated llm-d-router-linked Helm chart for cmd/router](review/decisions/linked_router_dedicated_helm_chart.md).
- **Examples:** Observed in 31 PRs: [#3804](https://github.com/llm-d/llm-d-router/pull/3804#discussion_r4433555812), [#1550](https://github.com/llm-d/llm-d-router/pull/1550#issuecomment-4656209920), [#634](https://github.com/llm-d/llm-d-router/issues/634)

## Settled architectural boundaries

Maintainer-settled subsystem boundaries across overload shedding, pool homogeneity, session state, coordinator vs sidecar responsibilities, and ingress trust boundaries.

### Capacity shedding in SaturationDetector or AdmissionPlugin

When shedding overload or filtering: place shedding in `SaturationDetector`, `AdmissionPlugin` (`Admitter`), or Flow Control capacity checks rather than `Filter` or dispatch-gate holdbacks.

- **Why it matters:** Filter shedding turns admitted requests into HTTP 503, and Flow Control dispatch-gate holdback plugins split queues and break fairness policies.
- **Settled decisions:** [Scorer-internal fallback over scheduler fallback profiles](review/decisions/scorer_internal_fallback_over_fallback_profiles.md), [Pre-admission header attribute extraction via dedicated plugin extension point](review/decisions/request_header_extractor_before_admission.md), [Drop endpoint subsetting under N+2 deprecation over flow-control subset gating](review/decisions/drop_endpoint_subsetting_over_flow_control_gating.md), [Per-endpoint utilization limits in utilization-detector over endpoint-attribute-filter](review/decisions/utilization_consolidation_filter_vs_saturation.md).
- **Examples:** Observed in 39 PRs: [#4161](https://github.com/llm-d/llm-d-router/pull/4161#pullrequestreview-5949622134), [#545](https://github.com/llm-d/llm-d-router/issues/545#issuecomment-5194281537), [#837](https://github.com/llm-d/llm-d-router/issues/837)

### Homogeneous base model and role per InferencePool

When routing models/roles in an `InferencePool`/EPP: scope each pool/EPP to one homogeneous base model and role; route distinct base models via Gateway `HTTPRoute`.

- **Why it matters:** Mixing heterogeneous base models or roles in one InferencePool breaks capacity accounting, KV-cache compatibility, and scheduling assumptions.
- **Reviewers accept:** Unioning LoRA models in `models-responder` (`GET /v1/models`), and `encode`/`prefill`/`decode` roles of one base model in one pool via `llm-d.ai/role`, `header-profile-handler`, and role filters (Coordinator/`cmd/router`) ([Pool-wide /v1/models aggregation via generic Responder plugin interface](review/decisions/models_responder_generic_extension_point.md), [#5722](https://github.com/llm-d/llm-d-router/pull/5722), [#5098](https://github.com/llm-d/llm-d-router/pull/5098#discussion_r4993210280), [#2308](https://github.com/llm-d/llm-d-router/pull/2308#pullrequestreview-5483618104)).
- **Settled decision:** [Non-Kubernetes InferenceObjective file schema](review/decisions/non_kubernetes_objectives_schema.md).
- **Examples:** Observed in 8 PRs: [#1878](https://github.com/llm-d/llm-d-router/issues/1878#issuecomment-4864624197), [#2333](https://github.com/llm-d/llm-d-router/pull/2333#issuecomment-5935642884), [#2692](https://github.com/llm-d/llm-d-router/pull/2692#issuecomment-5626620151)

### External conversation history vs bounded routing state

When adding multi-turn/stateful routing: never store client conversation history in the router; cap routing/session state and prune on endpoint delete.

- **Why it matters:** Storing client conversation history turns the stateless router into a stateful data store, while unbounded routing caches leak memory on pod churn.
- **Settled decisions:** [Session affinity as a shared stateless helper package](review/decisions/session_affinity_shared_helper.md), [SessionStateRegistry owns factual session state while flow-control plugins own policy state](review/decisions/session_state_registry_facts_vs_plugin_policy.md), [Cluster-free file-discovery run mode without Kubernetes API watches](review/decisions/cluster_free_file_discovery_mode.md), [p2p-syncer v2 rollout and expiry of values after dropped deletes](review/decisions/p2p_syncer_v2_incremental_and_ttl_expiry.md).
- **Examples:** Observed in 27 PRs: [#896](https://github.com/llm-d/llm-d-router/issues/896#issuecomment-5923079423), [#707](https://github.com/llm-d/llm-d-router/pull/707#discussion_r3190233226), [#1004](https://github.com/llm-d/llm-d-router/pull/1004#discussion_r3202130559)

### Cluster orchestration in pkg/coordinator and pod proxy in pkg/sidecar

When splitting logic across `pkg/coordinator` and `pkg/sidecar`: keep cluster orchestration in `pkg/coordinator` and `pkg/sidecar` scoped to the pod-local proxy.

- **Why it matters:** Placing cluster-wide stage orchestration inside the pod-local sidecar couples worker proxies to cluster routing state and control-plane watches.
- **Settled decisions:** [Shared opt-in server.loopback config and stateless sgl-router callback contract](review/decisions/coordinator_loopback_shared_config_and_stateless_sgl_router.md), [Coordinator step reruns scoped to engine handoff failures rather than Gateway HTTP 5xx retries](review/decisions/coordinator_step_reruns_handoff_only_no_gateway_5xx_retry.md), [Single-attempt EPP proxy with retries through Coordinator step reruns](review/decisions/single_attempt_epp_proxy_with_coordinator_reruns.md).
- **Open question:** Whether the disaggregation sidecar should watch `InferencePool` and `Pod` objects from every decode pod to build its SSRF allowlist ([#1145](https://github.com/llm-d/llm-d-router/pull/1145#issuecomment-4479522771)) or avoid API-server watches from workload pods ([#1145](https://github.com/llm-d/llm-d-router/pull/1145#issuecomment-4489027953)) ([details](review/open_questions/sidecar_ssrf_allowlist_watches.md)).
- **Examples:** Observed in 14 PRs: [#1653](https://github.com/llm-d/llm-d-router/pull/1653#discussion_r3412845630), [#1145](https://github.com/llm-d/llm-d-router/pull/1145#issuecomment-4489027953), [#1104](https://github.com/llm-d/llm-d-router/issues/1104#issuecomment-4449848790)

### Ingress-only header stripping

When adding internal headers or sanitizing P/D fields: prefix `x-llm-d-` headers and list internal/`x-override-*` headers in `InternalRoutingHeaders` and Coordinator ingress; strip spoofing/override headers, `kv_transfer_params`/`ec_transfer_params`, SGLang `bootstrap_*`/rank fields, and `prompt_token_ids` at external HTTP/gRPC entries (`StripTransferParams` on non-text routes; mark `trustCaller` passthrough `x-llm-d-unsanitized-body`). Trust internal hops; sidecar strips only `do_remote_*` and decoder-only HTTP SGLang `bootstrap_*` (incl. `trustCaller`).

- **Why it matters:** Leaving x-override-* headers, SGLang bootstrap_* or rank fields, or prompt_token_ids unsanitized at external text or non-text Coordinator/EPP HTTP/gRPC entries or decoder-only sidecars under trustCaller enables SSRF, rank spoofing, or guardrail bypass, omitting x-llm-d-unsanitized-body leaves trustCaller passthrough unsanitized, and broad sidecar stripping clobbers EPP-populated kv_transfer_params.
- **Reviewers accept:** Preserving `x-data-parallel-rank` at Coordinator ingress and forwarding caller lineage headers ([#3818](https://github.com/llm-d/llm-d-router/pull/3818#discussion_r4690879408), [#3939](https://github.com/llm-d/llm-d-router/pull/3939#discussion_r4476464970)).
- **Open question:** Whether session affinity should be carried by a standard `Set-Cookie` response ([#28](https://github.com/llm-d/llm-d-router/issues/28)) or by a request header such as `x-session-token` ([#600](https://github.com/llm-d/llm-d-router/pull/600#discussion_r3156539950)) ([details](review/open_questions/session_affinity_cookie_vs_header.md)).
- **Examples:** Observed in 53 PRs: [#5463](https://github.com/llm-d/llm-d-router/pull/5463#discussion_r4961638589), [#5576](https://github.com/llm-d/llm-d-router/pull/5576), [#4843](https://github.com/llm-d/llm-d-router/pull/4843#discussion_r4806133561)
