# Settled architectural boundaries

## Capacity shedding in SaturationDetector or AdmissionPlugin
When shedding overload or filtering: place shedding in `SaturationDetector`, `AdmissionPlugin` (`Admitter`), or Flow Control capacity checks rather than `Filter` or dispatch-gate holdbacks.

## Homogeneous base model and role per InferencePool
When routing models/roles in an `InferencePool`/EPP: scope each pool/EPP to one homogeneous base model and role; route distinct base models via Gateway `HTTPRoute`.
- Accept: Unioning LoRA models in `models-responder` (`GET /v1/models`), and `encode`/`prefill`/`decode` roles of one base model in one pool via `llm-d.ai/role`, `header-profile-handler`, and role filters (Coordinator/`cmd/router`).

## External conversation history vs bounded routing state
When adding multi-turn/stateful routing: never store client conversation history in the router; cap routing/session state and prune on endpoint delete.

## Cluster orchestration in pkg/coordinator and pod proxy in pkg/sidecar
When splitting logic across `pkg/coordinator` and `pkg/sidecar`: keep cluster orchestration in `pkg/coordinator` and `pkg/sidecar` scoped to the pod-local proxy.
- Open: Whether decode sidecars watch `InferencePool`/`Pod` for SSRF allowlists or avoid workload-pod API watches.

## Ingress-only header stripping
When adding internal headers or sanitizing P/D fields: prefix `x-llm-d-` headers and list internal/`x-override-*` headers in `InternalRoutingHeaders` and Coordinator ingress; strip spoofing/override headers, `kv_transfer_params`/`ec_transfer_params`, SGLang `bootstrap_*`/rank fields, and `prompt_token_ids` at external HTTP/gRPC entries (`StripTransferParams` on non-text routes; mark `trustCaller` passthrough `x-llm-d-unsanitized-body`). Trust internal hops; sidecar strips only `do_remote_*` and decoder-only HTTP SGLang `bootstrap_*` (incl. `trustCaller`).
- Accept: Preserving `x-data-parallel-rank` at Coordinator ingress and forwarding caller lineage headers.
- Open: Whether session affinity uses `Set-Cookie` or `x-session-token`.
