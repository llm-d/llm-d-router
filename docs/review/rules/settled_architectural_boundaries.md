# Settled architectural boundaries

## Capacity shedding in SaturationDetector or AdmissionPlugin
When implementing overload shedding or scheduling filters: place shedding in `SaturationDetector`, `AdmissionPlugin` (`Admitter`), or core Flow Control capacity checks rather than `Filter` plugins or Flow Control dispatch-gate holdback plugins.

## Homogeneous base model and role per InferencePool
When routing across models or disaggregated roles in an `InferencePool` or EPP: scope each pool and EPP to one homogeneous base model and role, routing distinct base models to separate pools via Gateway `HTTPRoute`.
- Accept: Unioning endpoint model lists in `models-responder` on `GET /v1/models` for subset-loaded LoRA adapters, and serving disaggregated `encode`, `prefill`, and `decode` roles of one homogeneous base model in one `InferencePool` partitioned by `llm-d.ai/role` via `header-profile-handler` and role filters (Coordinator default and `cmd/router`).

## External conversation history vs bounded routing state
When adding multi-turn session handling or stateful routing plugins: never store client conversation history in the router, while allowing bounded in-memory routing and session state with capacity caps and endpoint-deletion cleanup.

## Cluster orchestration in pkg/coordinator and pod proxy in pkg/sidecar
When placing disaggregated multi-stage logic across `pkg/coordinator` and `pkg/sidecar`: keep cluster multi-stage orchestration in `pkg/coordinator` and keep `pkg/sidecar` scoped to the pod-local worker proxy.
- Open: Whether decode-pod sidecars should watch `InferencePool` and `Pod` objects for SSRF allowlists or avoid workload-pod API watches.

## Ingress-only header stripping
When adding internal headers or sanitizing P/D fields: prefix EPP-to-sidecar headers `x-llm-d-` in `InternalRoutingHeaders`; strip spoofing headers, `kv_transfer_params`/`ec_transfer_params`, SGLang `bootstrap_*`, and `prompt_token_ids` at every external HTTP/gRPC entry (mark `trustCaller` passthrough `x-llm-d-unsanitized-body`). Trust internal hops; scope sidecar strips to `do_remote_*`.
- Accept: Preserving `x-data-parallel-rank` at Coordinator ingress and forwarding caller lineage headers.
- Open: Whether session affinity uses `Set-Cookie` or `x-session-token`.
