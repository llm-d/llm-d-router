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

When parsing or rewriting usage and `stream_options`: sum Anthropic `/v1/messages` prompt tokens as `input_tokens + cache_read_input_tokens + cache_creation_input_tokens` (no `total_tokens`/`input_tokens_details`), and keep vLLM `continuous_usage_stats` separate from `include_usage`.

- **Why it matters:** Ignoring Anthropic cache token fields undercounts prompt tokens, assuming OpenAI Responses fields like total_tokens or input_tokens_details breaks Anthropic usage rewriting, and injecting include_usage alongside continuous_usage_stats alters vLLM stream shape.
- **Examples:** Observed in 65 PRs: [#4206](https://github.com/llm-d/llm-d-router/pull/4206#discussion_r4765206205), [#2391](https://github.com/llm-d/llm-d-router/pull/2391#discussion_r3798712574), [#848](https://github.com/llm-d/llm-d-router/issues/848)

### Client JSON passthrough, Content-Length, and Connection upgrade

When decoding JSON, forwarding headers, or pooling engine connections: unmarshal only inspected keys (keep `kv_transfer_params` raw), reject undecodable bodies naming stripped keys and non-bool `stream` (Python accepts BOM/UTF-16, coerces `stream`), update `Content-Length`/`GetBody` on rewrite, scan `Connection` for `upgrade`, drop `Accept-Encoding` when decoding, and keep idle timeouts under vLLM's 5s keep-alive.

- **Why it matters:** Go encoding/json vs Python json.loads/Pydantic differentials let BOM/UTF-16/duplicate keys or non-bool stream bypass sanitization or misroute streaming, map[string]any boxes large prompt_token_ids arrays, stale Content-Length/GetBody corrupts rewrites/retries, and forwarding Accept-Encoding breaks router decoding, and pooled connections idling past vLLM's 5s keep-alive race the server close and fail with EOF or 502.
- **Settled decision:** [Opt-in backend request priority rewrite via PriorityRewriter interface](review/decisions/opt_in_backend_priority_rewrite.md).
- **Examples:** Observed in 64 PRs: [#4988](https://github.com/llm-d/llm-d-router/pull/4988#discussion_r4816345199), [#4813](https://github.com/llm-d/llm-d-router/pull/4813#discussion_r4761258377), [#4508](https://github.com/llm-d/llm-d-router/pull/4508#discussion_r4691940170)

### Native engine render passthrough and stateful Responses rejection

When integrating APIs, `/v1/responses`, or reusing `prompt_token_ids`: forward raw payloads to engine `/render`; envelopes stay in the engine. Reuse IDs only as vLLM does (chat re-renders on `echo`, non-text parts, truthy coerced `return_prompt_text`). Reject Responses `previous_response_id`, `conversation`, `background`, `file_id` (no external hydration); allow `store: true`.

- **Why it matters:** Router-side prompt or response-envelope translation drifts from backend templates, ignoring background/file_id or delegating external hydration violates the stateless router boundary, and rejecting store: true breaks stateless clients, and reusing prompt_token_ids where vLLM re-renders (or the reverse) diverges routed tokens from the worker's and drops prompt_text.
- **Reviewers accept:** Interim translation while an engine lacks `/render` ([#1896](https://github.com/llm-d/llm-d-router/pull/1896#issuecomment-4924616643), [#1896](https://github.com/llm-d/llm-d-router/pull/1896#pullrequestreview-4657668118)).
- **Examples:** Observed in 29 PRs: [#2596](https://github.com/llm-d/llm-d-router/issues/2596#issuecomment-6806972531), [#3992](https://github.com/llm-d/llm-d-router/pull/3992#discussion_r4505293227), [#5739](https://github.com/llm-d/llm-d-router/pull/5739#discussion_r5059133562)

### Router-built P/D transfer params

When building P/D transfer params: set required keys (vLLM NIXL: `remote_request_id`, gate `do_remote_prefill` on non-empty `remote_block_ids`; SGLang 1.0 prefill: `bootstrap_host`), offset P2P `remote_port` by DP rank, use a fresh MoRI-IO `transfer_id` UUID, never mix engine keys, and drop `ec_transfer_params` on decode.

- **Why it matters:** Setting do_remote_prefill without remote_block_ids crashes vLLM NIXL, omitting SGLang 1.0 bootstrap_host or P2P DP-rank port offsets breaks KV transfer, and reusing x-request-id for MoRI-IO transfer_id overwrites in-flight mappings.
- **Examples:** Observed in 7 PRs: [#4734](https://github.com/llm-d/llm-d-router/pull/4734#discussion_r4780018274), [#4533](https://github.com/llm-d/llm-d-router/pull/4533#discussion_r4761230314), [#4181](https://github.com/llm-d/llm-d-router/pull/4181#pullrequestreview-5859643295)

### ZMQ KV-events sequence gaps and worker epoch resets

When consuming ZMQ KV-events: purge the pod at once on epoch resets (`seq < lastSeq`); on forward gaps (`seq > lastSeq && seq-lastSeq > 1`) keep pod state until a snapshot loads, then purge right before its batches. Skip unknown msgpack tags per event with a signal.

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
- **Settled decision:** [Plugin panics recovered at the call, failing the affected request](review/decisions/plugin_panic_isolation.md).
- **Examples:** Observed in 46 PRs: [#4732](https://github.com/llm-d/llm-d-router/pull/4732#discussion_r4736740625), [#3884](https://github.com/llm-d/llm-d-router/pull/3884#discussion_r4451933613), [#822](https://github.com/llm-d/llm-d-router/pull/822#discussion_r3182740756)

### Envoy ext_proc early header-skip metrics and decode-pod filtering

When changing Envoy `ext_proc` handlers or `SkipResponseProcessing`: record latency and one outcome on early-skip exits, restrict disaggregated fallbacks to decode pods, keep `SkipResponseProcessing: false` when hooks track in-flight load, echo unmodified bodies under `FULL_DUPLEX_STREAMED`, and return typed `errcommon.Error`.

- **Why it matters:** SkipResponseProcessing releases InFlightLoadProducer at dispatch, skipping unmodified body echoes under FULL_DUPLEX_STREAMED sends empty bodies upstream, and unmapped Go errors abort ext_proc and fail open under failure_mode_allow.
- **Examples:** Observed in 43 PRs: [#4463](https://github.com/llm-d/llm-d-router/pull/4463#discussion_r4694293201), [#4193](https://github.com/llm-d/llm-d-router/pull/4193#discussion_r4548968813), [#3964](https://github.com/llm-d/llm-d-router/pull/3964#discussion_r4519395325)

### SSE chunk boundaries, usage folding, and ResponseWriter Unwrap

When parsing streams, folding usage, or wrapping `http.ResponseWriter`: `ext_proc` splits SSE at any byte and coalesces frames, so carry partial lines capping every line, keep `ParseResponse` stateless (never key by `context.Context`), merge non-zero usage without zeros overwriting counts, and implement `Unwrap()` for `http.Flusher`.

- **Why it matters:** Keying stream parser state by context.Context leaks request bodies on aborted streams, uncapped single-chunk lines allow unbounded memory growth, and overwriting usage across coalesced gRPC/SSE frames drops token counts.
- **Settled decision:** [Engine-specific wire schemas stay private to parsers and decoupled from handlers salvage](review/decisions/parser_owned_wire_schemas_and_salvage_boundary.md).
- **Examples:** Observed in 20 PRs: [#4189](https://github.com/llm-d/llm-d-router/pull/4189#discussion_r4575189054), [#4030](https://github.com/llm-d/llm-d-router/pull/4030#discussion_r4503817243), [#3650](https://github.com/llm-d/llm-d-router/pull/3650#pullrequestreview-5684616751)

### Multi-worker DP endpoint keys by host, port, and rank

When keying per-endpoint maps, prefix indexes, ZMQ sockets, allowlists, or DP routing: key by `(host, port, rank)` (ranks share a pod IP), and omit fallbacks under `x-data-parallel-rank`.

- **Why it matters:** Keying per-endpoint maps or KV-event watches by Address:Port collides across DP ranks sharing a pod IP, and Envoy applies a single x-data-parallel-rank header to every fallback destination.
- **Settled decision:** [Explicit per-rank endpoints for SGLang internal DP/DEP disaggregation](review/decisions/sglang_dp_rank_explicit_endpoints.md).
- **Examples:** Observed in 16 PRs: [#3820](https://github.com/llm-d/llm-d-router/pull/3820#discussion_r4691044085), [#3761](https://github.com/llm-d/llm-d-router/pull/3761#discussion_r4427523726), [#2831](https://github.com/llm-d/llm-d-router/pull/2831#discussion_r4033597903)

### Bounded metric labels and series cleanup

When adding Prometheus `*Vec` labels or buckets: wrap caller-controlled values (`model_name`, `fairness_id`) in `BoundedLabel` everywhere, `Pin` known constants at init, skip `GaugeVec` writes on overflow, avoid per-pod `GaugeVec` labels, delete removed series, and cap buckets.

- **Why it matters:** Unpinned constants collapse into other under cap exhaustion, GaugeVec overflow corrupts shared other gauges, and per-pod GaugeVec labels churn remote TSDB indexes across rollouts even with DeleteLabelValues.
- **Examples:** Observed in 11 PRs: [#4711](https://github.com/llm-d/llm-d-router/pull/4711#discussion_r4732628607), [#3694](https://github.com/llm-d/llm-d-router/pull/3694#discussion_r4395951470), [#4185](https://github.com/llm-d/llm-d-router/pull/4185#pullrequestreview-5872510390)

### No locks held across network calls

When a mutex guards scheduling-path state (including TTL-expiry callbacks): never hold it across Redis, HTTP, gRPC, or polymorphic calls (`kvblock.Index`) doing network I/O; copy state under the lock and call after release with a bounded context.

- **Why it matters:** Holding a shared scheduling mutex in TTL-expiry callbacks or across polymorphic kvblock.Index calls stalls request readers behind Redis network round trips.
- **Examples:** Observed in 2 PRs: [#3701](https://github.com/llm-d/llm-d-router/pull/3701#discussion_r4453079679), [#3701](https://github.com/llm-d/llm-d-router/pull/3701#discussion_r4414852205), [#2837](https://github.com/llm-d/llm-d-router/pull/2837#discussion_r4225473471)

## Governance and compatibility policy

Release deprecation policy, plugin graduation tiers and frozen Stable v1 fixtures, upstream engine and GIE CRD coupling rules, and shipped Helm vs local Kustomize boundaries.

### N+2 deprecation for shipped surfaces and zero shims for unshipped surfaces

When adding, renaming, or removing CLI flags, config API versions, fields, plugin types, headers, or metrics: keep `N+2` shims with startup warnings for shipped surfaces (check `IsSet` under Viper), pair `llm-d/llm-d` `main` default changes with a guide PR, and change unshipped surfaces with zero shim.

- **Why it matters:** Removing struct fields under non-strict Viper silently drops operator configs without N+2 warnings, and uncoordinated default changes break llm-d/llm-d main guides.
- **Reviewers accept:** Failing closed behind an opt-in flag for a shipped security exposure ([#4106](https://github.com/llm-d/llm-d-router/pull/4106#discussion_r4516280144), [#4106](https://github.com/llm-d/llm-d-router/pull/4106#discussion_r4614940274)).
- **Settled decisions:** [Two-release deprecation shims required even during pre-1.0 config refactors](review/decisions/two_release_deprecation_shims_for_pre_v1_config.md), [Delete stranded deprecation helpers in the removal pull request](review/decisions/delete_stranded_deprecation_helpers_immediately.md), [Explicit EPP HA mode enforced by a Helm render failure instead of N and N+1 warnings](review/decisions/explicit_epp_ha_mode_render_failure.md).
- **Examples:** Observed in 76 PRs: [#4676](https://github.com/llm-d/llm-d-router/pull/4676#discussion_r4810159731), [#4583](https://github.com/llm-d/llm-d-router/pull/4583#discussion_r4744035343), [#3535](https://github.com/llm-d/llm-d-router/pull/3535#discussion_r4427213643)

### Plugin Alpha, Beta, and Stable graduation and frozen v1 fixtures

When registering plugins, changing params, or editing `apix/config/v1/` or `test/testdata/plugins/`: start plugins at `Alpha`, keep unsettled fields out of `apix/config/v1/`, hold `Beta` for two minors (defer no-op params), promote replacements before switching defaults, and freeze `Stable` fixtures. Require [graduation artifacts](review/decisions/plugin_graduation_tiers.md) in `beta_maturity.yaml` for non-grandfathered `Beta` registrations and regression-free micro-benchmarks on plugin edits.

- **Why it matters:** Putting Alpha fields in apix/config/v1/ or shipping no-op params on Beta plugins creates premature N+2 lock-in, and demanding Alpha for sibling parsers causes false-positive review friction.
- **Reviewers accept:** Parameterless or sibling parsers registered directly at `Beta` matching `Beta` parsers or default charts (still requires `beta_maturity.yaml`) ([#3904](https://github.com/llm-d/llm-d-router/pull/3904#discussion_r4486242071), [#4008](https://github.com/llm-d/llm-d-router/pull/4008#discussion_r4500491355)).
- **Settled decision:** [Plugin graduation path across Alpha, Beta, and Stable tiers](review/decisions/plugin_graduation_tiers.md).
- **Examples:** Observed in 19 PRs: [#4298](https://github.com/llm-d/llm-d-router/pull/4298#discussion_r4785852877), [#2059](https://github.com/llm-d/llm-d-router/issues/2059#issuecomment-7336991308), [#905](https://github.com/llm-d/llm-d-router/pull/905#issuecomment-4351689606)

### Unmerged upstream engine contracts and versioned GIE CRDs

When targeting engine flags, endpoints, transports, or wire formats, or updating GIE CRDs/protos: hold or split router changes coupled to unmerged upstream contracts, and consume versioned GIE CRDs/protos without vendoring (`test/e2e/artifacts/components/crds-istio` is the sole local-dev exception).

- **Why it matters:** Merging router code against unmerged upstream engine transports or wire formats creates dead or incompatible wire behavior when upstream changes before merge.
- **Settled decisions:** [Remote buf generation without vendoring upstream engine proto trees](review/decisions/remote_buf_proto_generation_without_vendoring.md), [vLLM Coord-Text-Tok Loopback frontend over dropped StageRPC UDS path](review/decisions/vllm_coord_text_tok_loopback_over_stage_rpc.md).
- **Open question:** Whether unmodified upstream CRDs used by tests are fetched from GitHub on every run ([#1482](https://github.com/llm-d/llm-d-router/pull/1482#issuecomment-4633716490)) or cached in the repository to avoid rate-limited fetch failures ([#1482](https://github.com/llm-d/llm-d-router/pull/1482#issuecomment-4661288603)) ([details](review/open_questions/upstream_test_crd_caching.md)).
- **Examples:** Observed in 26 PRs: [#4828](https://github.com/llm-d/llm-d-router/issues/4828#issuecomment-7488601113), [#4566](https://github.com/llm-d/llm-d-router/pull/4566#pullrequestreview-6070012567), [#1035](https://github.com/llm-d/llm-d-router/pull/1035#discussion_r3244818645)

### Helm charts in config/charts/ and local Kustomize in test/e2e/artifacts/

When changing manifests or flags under `config/charts/` or `test/e2e/artifacts/`: ship end-user surfaces only via `config/charts/` Helm charts and structured config; `test/e2e/artifacts/` Kustomize is for local kind and E2E only.

- **Why it matters:** Shipping production flags only in test/e2e/artifacts/ Kustomize overlays leaves Helm chart installations missing supported configuration.
- **Reviewers accept:** Kustomize updates for local kind and E2E suites ([Helm charts for end-user releases and test/e2e/artifacts Kustomize manifests for local kind and E2E](review/decisions/helm_release_charts_with_dev_kustomize_manifests.md), [#1177](https://github.com/llm-d/llm-d-router/issues/1177#issuecomment-4478503514), [#2048](https://github.com/llm-d/llm-d-router/pull/2048#discussion_r3596786577)).
- **Examples:** Observed in 31 PRs: [#3804](https://github.com/llm-d/llm-d-router/pull/3804#discussion_r4433555812), [#1550](https://github.com/llm-d/llm-d-router/pull/1550#issuecomment-4656209920), [#634](https://github.com/llm-d/llm-d-router/issues/634)

## Settled architectural boundaries

Maintainer-settled subsystem boundaries across overload shedding, pool homogeneity, session state, coordinator vs sidecar responsibilities, and ingress trust boundaries.

### Capacity shedding in SaturationDetector or AdmissionPlugin

When implementing overload shedding or scheduling filters: place shedding in `SaturationDetector`, `AdmissionPlugin` (`Admitter`), or core Flow Control capacity checks rather than `Filter` plugins or Flow Control dispatch-gate holdback plugins.

- **Why it matters:** Filter shedding turns admitted requests into HTTP 503, and Flow Control dispatch-gate holdback plugins split queues and break fairness policies.
- **Settled decisions:** [Scorer-internal fallback over scheduler fallback profiles](review/decisions/scorer_internal_fallback_over_fallback_profiles.md), [Pre-admission header attribute extraction via dedicated plugin extension point](review/decisions/request_header_extractor_before_admission.md), [Drop endpoint subsetting under N+2 deprecation over flow-control subset gating](review/decisions/drop_endpoint_subsetting_over_flow_control_gating.md).
- **Examples:** Observed in 39 PRs: [#4161](https://github.com/llm-d/llm-d-router/pull/4161#pullrequestreview-5949622134), [#545](https://github.com/llm-d/llm-d-router/issues/545#issuecomment-5194281537), [#837](https://github.com/llm-d/llm-d-router/issues/837)

### Homogeneous base model and role per InferencePool

When routing across models or disaggregated roles in an `InferencePool` or EPP: scope each pool and EPP to one homogeneous base model and role, routing distinct base models to separate pools via Gateway `HTTPRoute`.

- **Why it matters:** Mixing heterogeneous base models or roles in one InferencePool breaks capacity accounting, KV-cache compatibility, and scheduling assumptions.
- **Reviewers accept:** Unioning endpoint model lists in `models-responder` on `GET /v1/models` for subset-loaded LoRA adapters ([Pool-wide /v1/models aggregation via generic Responder plugin interface](review/decisions/models_responder_generic_extension_point.md), [#2308](https://github.com/llm-d/llm-d-router/pull/2308#pullrequestreview-5453802061), [#2308](https://github.com/llm-d/llm-d-router/pull/2308#pullrequestreview-5483618104)).
- **Settled decision:** [Non-Kubernetes InferenceObjective file schema](review/decisions/non_kubernetes_objectives_schema.md).
- **Examples:** Observed in 8 PRs: [#1878](https://github.com/llm-d/llm-d-router/issues/1878#issuecomment-4864624197), [#2333](https://github.com/llm-d/llm-d-router/pull/2333#issuecomment-5935642884), [#2692](https://github.com/llm-d/llm-d-router/pull/2692#issuecomment-5626620151)

### External conversation history vs bounded routing state

When adding multi-turn session handling or stateful routing plugins: never store client conversation history in the router, while allowing bounded in-memory routing and session state with capacity caps and endpoint-deletion cleanup.

- **Why it matters:** Storing client conversation history turns the stateless router into a stateful data store, while unbounded routing caches leak memory on pod churn.
- **Settled decisions:** [Session affinity as a shared stateless helper package](review/decisions/session_affinity_shared_helper.md), [SessionStateRegistry owns factual session state while flow-control plugins own policy state](review/decisions/session_state_registry_facts_vs_plugin_policy.md), [Cluster-free file-discovery run mode without Kubernetes API watches](review/decisions/cluster_free_file_discovery_mode.md).
- **Examples:** Observed in 27 PRs: [#896](https://github.com/llm-d/llm-d-router/issues/896#issuecomment-5923079423), [#707](https://github.com/llm-d/llm-d-router/pull/707#discussion_r3190233226), [#1004](https://github.com/llm-d/llm-d-router/pull/1004#discussion_r3202130559)

### Cluster orchestration in pkg/coordinator and pod proxy in pkg/sidecar

When placing disaggregated multi-stage logic across `pkg/coordinator` and `pkg/sidecar`: keep cluster multi-stage orchestration in `pkg/coordinator` and keep `pkg/sidecar` scoped to the pod-local worker proxy.

- **Why it matters:** Placing cluster-wide stage orchestration inside the pod-local sidecar couples worker proxies to cluster routing state and control-plane watches.
- **Settled decision:** [Single-attempt EPP proxy with retries through Coordinator step reruns](review/decisions/single_attempt_epp_proxy_with_coordinator_reruns.md).
- **Open question:** Whether the disaggregation sidecar should watch `InferencePool` and `Pod` objects from every decode pod to build its SSRF allowlist ([#1145](https://github.com/llm-d/llm-d-router/pull/1145#issuecomment-4479522771)) or avoid API-server watches from workload pods ([#1145](https://github.com/llm-d/llm-d-router/pull/1145#issuecomment-4489027953)) ([details](review/open_questions/sidecar_ssrf_allowlist_watches.md)).
- **Examples:** Observed in 14 PRs: [#1653](https://github.com/llm-d/llm-d-router/pull/1653#discussion_r3412845630), [#1145](https://github.com/llm-d/llm-d-router/pull/1145#issuecomment-4489027953), [#1104](https://github.com/llm-d/llm-d-router/issues/1104#issuecomment-4449848790)

### Ingress-only header stripping

When adding internal headers or sanitizing P/D fields: prefix EPP-to-sidecar headers `x-llm-d-` in `InternalRoutingHeaders`; strip spoofing headers, `kv_transfer_params`/`ec_transfer_params`, SGLang `bootstrap_*`, and `prompt_token_ids` at every external HTTP/gRPC entry (mark `trustCaller` passthrough `x-llm-d-unsanitized-body`). Trust internal hops; scope sidecar strips to `do_remote_*`.

- **Why it matters:** Leaving SGLang bootstrap_* or prompt_token_ids unsanitized at external HTTP/gRPC entries enables SSRF or guardrail bypass, omitting x-llm-d-unsanitized-body leaves trustCaller passthrough unsanitized, and broad sidecar stripping clobbers EPP-populated kv_transfer_params.
- **Reviewers accept:** Preserving `x-data-parallel-rank` at Coordinator ingress and forwarding caller lineage headers ([#3818](https://github.com/llm-d/llm-d-router/pull/3818#discussion_r4690879408), [#3939](https://github.com/llm-d/llm-d-router/pull/3939#discussion_r4476464970)).
- **Open question:** Whether session affinity should be carried by a standard `Set-Cookie` response ([#28](https://github.com/llm-d/llm-d-router/issues/28)) or by a request header such as `x-session-token` ([#600](https://github.com/llm-d/llm-d-router/pull/600#discussion_r3156539950)) ([details](review/open_questions/session_affinity_cookie_vs_header.md)).
- **Examples:** Observed in 51 PRs: [#4843](https://github.com/llm-d/llm-d-router/pull/4843#pullrequestreview-6197035412), [#4347](https://github.com/llm-d/llm-d-router/pull/4347#discussion_r4767381289), [#4533](https://github.com/llm-d/llm-d-router/pull/4533#discussion_r4761230301)
