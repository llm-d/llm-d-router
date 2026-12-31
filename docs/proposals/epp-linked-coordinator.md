# Design Proposal: Linking EPP Directly to the Coordinator Proxy

**Status:** In progress (Phase 1 complete in [#5196](https://github.com/llm-d/llm-d-router/issues/5196), Phases 2 and 3 tracked in [#5559](https://github.com/llm-d/llm-d-router/issues/5559) and [#5621](https://github.com/llm-d/llm-d-router/issues/5621), Phase 4 open items in Section 11)  
**Repository:** `llm-d/llm-d-router`  
**Code reference:** `upstream/main` at `8e5158eee` (2026-12-20)  
**Scope:** Refactor `pkg/epp` into an embeddable engine and add `cmd/router`, which links `pkg/coordinator` directly to one in-process EPP engine.

## 1. Summary

A disaggregated Encode/Prefill/Decode (E/P/D) deployment with the Coordinator runs three components: the Coordinator, a gateway such as Envoy, and the Endpoint Picker (EPP). The Coordinator sends several worker calls for one client request, for example one for prefill and one for decode. Every worker call leaves the Coordinator and enters Envoy. Envoy opens an External Processing (`ext_proc`) gRPC stream to EPP, receives a routing decision, and dials a worker pod.

This proposal turns that routing tier into one component. It refactors EPP into a transport-agnostic Go library (`pkg/epp/engine`) and adds an in-process HTTP proxy adapter (`pkg/epp/proxy`). A new `cmd/router` binary links `pkg/coordinator` to one `pkg/epp/engine` instance and dials worker pods directly, with no Envoy and no `ext_proc`. Standalone `cmd/epp` (`ext_proc`) and `cmd/coordinator` (remote gateway) remain intact. That includes the `3epp` topology, which runs one `InferencePool` and one EPP for each role (encode, prefill, and decode).

The primary goals are operational simplicity and shorter request paths for a deployment pattern that is becoming common. In the three-component topology, large multimodal requests cross multiple network and `ext_proc` hops, which can increase TTFT. The first `cmd/router` release keeps the request behavior of the Coordinator, Envoy, and EPP topology. Sections 1 to 3 cover the motivation and high-level design. Sections 4 to 11 provide implementation details, migration phases, and resolved decisions.

## 2. Motivation and Goals

### Problems with the Current Architecture

1. **Operational complexity of separate components.** Operators maintain a Coordinator, a proxy or gateway, and EPP (or one EPP for each role in `3epp`).
   - **Separate runtime lifecycles.** Even with one Helm chart, operators upgrade, monitor, and debug separate runtime components.
   - **Gateway glue configuration.** The gateway needs routing rules on `x-llm-d-epp-profile` and `ext_proc` settings only to link the Coordinator to EPP. That link also adds failure modes, such as empty `5xx` replies when `ext_proc` fails.
   - **Shared caller secret.** EPP removes router-owned body fields, such as `kv_transfer_params`, from untrusted callers. Operators share an HMAC secret across both components (with a three-rollout rotation), or isolate EPP and set `trustCaller`.
   - **External store for rollout coordination.** Parallel `encode` calls of one request can reach different EPP replicas. `disaggregatedset-rollout-screener` then needs atomic `GetOrSet`, which `p2p-syncer` does not support, so multi-replica deployments need `redis-syncer`.
2. **Extra hops and duplicate work for each worker call.** One request makes a gateway call for `conditional-decode`, for each `encode` entry, for `prefill`, and for `decode`. Each call opens a full-duplex `ext_proc` stream that carries bodies in `62,000`-byte (`62 KB`) chunks. Large multimodal requests send inline images or rendered tensors across these hops, which can increase TTFT. EPP also parses bytes that the Coordinator marshaled, and it returns phase state in HTTP headers. The repository has no measurement of this TTFT cost, and Phase 2 adds one (Section 10).

### Goals

1. **Simplify operations to one runtime component** (addresses Problem 1).
   - **One routing binary and release.** Link `pkg/coordinator` and one EPP engine into `cmd/router`, and deploy the routing tier as one Helm release. Serve encode, prefill, and decode pods from one `InferencePool` with the `llm-d.ai/role` label. With the HTTP `render` step on `upstream/main`, `cmd/router` calls an external render Service. Under tokenize-once ([PR #3992](https://github.com/llm-d/llm-d-router/pull/3992)), rendering moves to a pod-local Rust frontend sidecar inside the `cmd/router` pod (`Loopback` mode), with no separate render Service.
   - **No internal gateway glue.** Dial worker pods directly from `cmd/router`. Remove the `x-llm-d-epp-profile` gateway route, `ext_proc` configuration, and `ext_proc` failure modes between the Coordinator and workers.
   - **No shared caller secret.** Pass caller trust in process between the Coordinator and EPP. Remove the shared HMAC secret and its rotation rollouts.
   - **No external store for rollout coordination.** Run multiple replicas in Active-Active mode with `p2p-syncer`. Keep `disaggregatedset-rollout-screener` decisions local to the replica, because one engine handles every worker call of a request.
2. **Remove extra hops and cut duplicate work** (addresses Problem 2).
   - **Direct in-process routing.** Route every worker call through an in-process `http.RoundTripper` (`pkg/epp/proxy`) and dial worker pods directly. Large multimodal requests skip the Envoy hop and `62 KB` `ext_proc` chunking, which can reduce TTFT.
   - **Follow-on fast paths.** Define a follow-on phase (Phase 3) to share rendered tokens, reuse parsed bodies, and skip redundant response scans in process.
3. **Preserve compatibility and coverage.**
   - **Behavior parity.** Keep the request behavior of the Coordinator, Envoy, and EPP topology in the first `cmd/router` release. Support all Coordinator routes and protocols (OpenAI, Anthropic, vLLM HTTP and gRPC, SGLang gRPC, `GET /v1/models`, and WebSockets).
   - **Non-disaggregated modes.** Support single-pool non-disaggregated deployments with tokenize-once (`steps: [render, decode]`) and pure passthrough (`steps: []`) in the same binary.
   - **Single EPP core.** Extract a transport-agnostic `pkg/epp/engine` with zero imports of `envoyproxy/go-control-plane` or gRPC `ext_proc`. Keep standalone `cmd/epp` on the same engine with no duplicated request logic.
   - **Plugin compatibility.** Keep `pkg/epp/framework/interface/**` unchanged in Phases 1 to 3 so existing plugins need no code changes.

### Non-Goals

- Do not remove Envoy, `ext_proc`, or `cmd/coordinator` from `llm-d-router`.
- Do not host multiple `engine.Engine` instances inside one `cmd/router` process. The `3epp` topology (one `InferencePool` and one EPP for each role) stays on standalone `cmd/coordinator`, Envoy, and three `cmd/epp` services. Deployments that need independent per-phase flow-control pools also stay on `3epp`.
- Do not support a leader-elected EPP in `cmd/router`. Deployments that need one active EPP, for example for global flow-control queues, stay on Envoy and `cmd/epp`.
- Do not change flow-control admission in Phases 1 to 3. Phase 4 adds an admission gate for disaggregated requests (Section 5.5).
- Do not add connect failover or retries to `pkg/epp/proxy`.
- Do not turn `cmd/router` into a general L7 Gateway API controller. Multi-pool `HTTPRoute` splitting, JWT authentication, and WAF stay in an ingress LB or Gateway in front of `cmd/router`.
- Do not change the Gateway API Inference Extension (`InferencePool`) specification.
- Do not add a C ABI, a WebAssembly binding, or a new language-neutral wire RPC (such as `pick`/`end`/`evict`) for non-Go gateways in this proposal. Phase 1's transport-agnostic `pkg/epp/engine` lets a follow-on proposal add a third wire adapter with no engine change.

### Prior Proxy Proposals and What Changed

Earlier designs placed EPP behind an external gateway over `ext_proc`. They reused mature L7 proxies instead of a custom proxy ([GAIE 004](https://github.com/kubernetes-sigs/gateway-api-inference-extension/tree/main/docs/proposals/004-endpoint-picker-protocol), [GAIE 0683](https://github.com/kubernetes-sigs/gateway-api-inference-extension/tree/main/docs/proposals/0683-epp-architecture-proposal), [llm-d proxy architecture](https://github.com/llm-d/llm-d/blob/main/docs/architecture/router/proxy.md)). The Standalone EPP effort ([GAIE #1838](https://github.com/kubernetes-sigs/gateway-api-inference-extension/issues/1838)) and its proxy replacement study ([GAIE #1778](https://github.com/kubernetes-sigs/gateway-api-inference-extension/issues/1778)) kept that split. That effort ran Envoy as a sidecar ([GAIE #1821](https://github.com/kubernetes-sigs/gateway-api-inference-extension/pull/1821)) and later added Agentgateway ([GAIE #2883](https://github.com/kubernetes-sigs/gateway-api-inference-extension/issues/2883)) and a separate proxy service ([issue #1556](https://github.com/llm-d/llm-d-router/issues/1556)).

Other efforts explored direct forwarding without `ext_proc`. An earlier proposal ([EPP as an Explicit Next Hop Proxy](https://docs.google.com/document/d/1Jru-uZKDjJtpGQJooFRykYPAuAm_1TgRum66aQazcsE/edit?tab=t.0)) outlined an optional HTTP proxy inside EPP to remove `ext_proc` hops and simplify disaggregation. A closed pull request ([GAIE #2404](https://github.com/kubernetes-sigs/gateway-api-inference-extension/pull/2404)) explored a split of `ext_proc` state from `RequestContext`. Mistral also shared related design and performance results from its in-process proxy mode ([Mistral Proxy Mode](https://docs.google.com/document/d/1SAZ0fnvhdBs3hIG2AhyVTW7WKXEooKPKKWg8dUGM1ms/edit?usp=sharing)).

These repository changes make in-process linking practical:

- **A Go proxy already sits on the path.** Earlier proxy-replacement ideas meant a new standalone proxy for EPP alone. [PR #1872](https://github.com/llm-d/llm-d-router/pull/1872) moved the Coordinator into `llm-d-router`. Disaggregated serving and tokenize-once ([issue #3991](https://github.com/llm-d/llm-d-router/issues/3991)) already run that Go HTTP and gRPC reverse proxy.
- **EPP lives outside the GAIE specification repository.** [GAIE #2430](https://github.com/kubernetes-sigs/gateway-api-inference-extension/issues/2430) moved EPP into `llm-d-router`. `InferencePool` and the `ext_proc` conformance contract stayed in Kubernetes GAIE, so `llm-d-router` can add `cmd/router` with no change to that specification.
- **One multi-role EPP is the Coordinator default.** Earlier Coordinator setups ran three separate EPPs (`3epp`). [PR #2134](https://github.com/llm-d/llm-d-router/pull/2134) unified encode, prefill, and decode under one EPP via `header-profile-handler`, so `cmd/router` hosts one `engine.Engine`.
- **Active-Active EPP and storeless sync exist.** Earlier standalone designs ran Active-Passive EPP and separated the scaled proxy from the single leader ([issue #1556](https://github.com/llm-d/llm-d-router/issues/1556)). Active-Active mode ([issue #1946](https://github.com/llm-d/llm-d-router/issues/1946), [PR #3431](https://github.com/llm-d/llm-d-router/pull/3431)), prefix-cache sync ([PR #3365](https://github.com/llm-d/llm-d-router/pull/3365)), and `p2p-syncer` ([PR #4077](https://github.com/llm-d/llm-d-router/pull/4077)) run active engines with no external store.
- **Gateway-free endpoint discovery exists.** Pod-selector discovery ([GAIE #1833](https://github.com/kubernetes-sigs/gateway-api-inference-extension/pull/1833)) and file-based discovery let `pkg/epp/engine` run without Gateway API CRDs or a Kubernetes controller manager.
- **Internal `ext_proc` costs grew in practice.** Disaggregated deployments added shared-secret caller authentication ([PR #4960](https://github.com/llm-d/llm-d-router/pull/4960)) and large multimodal payloads over extra hops. They also hit Envoy-to-`ext_proc` lifecycle bugs ([#4166](https://github.com/llm-d/llm-d-router/issues/4166), [#4202](https://github.com/llm-d/llm-d-router/issues/4202), [#4203](https://github.com/llm-d/llm-d-router/issues/4203), [#4849](https://github.com/llm-d/llm-d-router/issues/4849)) and per-call flow-control stalls ([#4208](https://github.com/llm-d/llm-d-router/issues/4208)).

## 3. High-Level Design

### 3.1 Design in Brief

EPP has two layers. The decision layer selects an endpoint, applies flow control, and observes the response. The transport layer speaks Envoy `ext_proc`. Only the transport layer depends on Envoy.

The design separates the two layers and puts a small contract between them:

- **One engine.** `pkg/epp/engine` holds the decision layer. For each worker call, it creates a `Session` that receives five events and returns actions.
- **Two adapters.** An adapter converts one transport into those events and applies the actions. `pkg/epp/handlers` is the adapter for Envoy `ext_proc`. `pkg/epp/proxy` is the adapter for a Go HTTP client, in the form of an `http.RoundTripper`.
- **One linked binary.** `cmd/router` runs the Coordinator and one engine in one process. The Coordinator sends every worker call through the `http.RoundTripper`, which gets a target pod from the engine and dials that pod.

![One EPP engine with two transport adapters](./images/epp-linked-coordinator-05-design-overview.svg)

The contract has five events:

| Event | Work in the engine | Action for the adapter |
|---|---|---|
| Request headers | Run responders and decide if the body is necessary | Reply locally, route, or send the body |
| Request body | Parse the body, admit the call, and select endpoints | Route to target pods with header and body mutations, or reply locally |
| Response headers | Run the response plugins | Apply header mutations |
| Response body chunk | Read usage and rewrite the model name when necessary | Forward the returned chunk |
| Response end | Release in-flight load and record metrics | None |

### 3.2 Request Flow in `cmd/router`

The topology diagram compares the Envoy path with the `cmd/router` path.

![Deployment topology comparison between current ext_proc and linked Coordinator with EPP](./images/epp-linked-coordinator-01-topology-comparison.svg)

A disaggregated request follows these steps:

1. The client sends the request to `cmd/router`, and the Coordinator server parses it.
2. The pipeline runs. Each worker phase (`conditional-decode`, `encode`, `prefill`, `decode`) makes its calls through `gateway.Client`.
3. For each call, the `http.RoundTripper` opens a `Session`. The engine admits the call, runs the scheduling profile for that phase, and returns a target pod.
4. The `http.RoundTripper` dials the pod over HTTP/1.1 or `h2c`. It passes the response through the `Session`, so the engine sees status, usage, and stream end.
5. The Coordinator builds the next call from each phase response and streams the decode response to the client.

A non-disaggregated request follows the same steps with one phase. Section 6 shows the full sequence.

### 3.3 Why the Design Works

Six facts about the code base make the design possible. Each fact has a detail section.

1. **The decision layer does not depend on Envoy.** Scheduling, flow control, the datalayer, and the plugins import no Envoy package. Envoy types live only in the four `ext_proc` transport packages (`cmd/epp/runner`, `pkg/common/envoy`, `pkg/epp/handlers`, and `pkg/epp/server`). Phase 1 extracted `pkg/epp/engine` without changing decision logic (Section 4).
2. **An HTTP client call produces the same events as `ext_proc`.** Envoy sends EPP the request before it selects an upstream, and the response after. An `http.RoundTripper` sees the same moments in the same order. Both adapters therefore drive the same `Session` (Sections 5.2 and 5.3).
3. **All Coordinator worker calls pass through one client.** Every worker-pool step (`conditional-decode`, `encode`, `prefill`, `decode`) and the passthrough route send through `gateway.Client`. The HTTP `render` step keeps its own direct client to a render Service. Under [PR #3992](https://github.com/llm-d/llm-d-router/pull/3992), a pod-local `Loopback` sidecar replaces that Service. A new transport in `gateway.Client` routes every worker call through the engine, and no step changes (Section 4.5).
4. **Plugins see the same inputs from both adapters.** Plugins read pseudo-headers and two metadata keys that Envoy supplies. The `Session` supplies the same values, so `pkg/epp/framework/interface/**` and the plugins do not change (Section 4.3).
5. **The engine can trust its only caller.** No client reaches the engine except through the Coordinator in the same process. The adapter states that trust, so `cmd/router` needs no shared secret (Section 5.4).
6. **Each `cmd/router` replica is an Active-Active EPP replica.** EPP supports and documents that mode, and `p2p-syncer` shares replica state with no external store. All worker calls of one request also reach one engine, which the Envoy topology does not guarantee (Section 7.4).

The table shows how each adapter produces the events and applies the actions:

| Event or action | `ext_proc` adapter | `proxy.RoundTripper` |
|---|---|---|
| Request headers | `RequestHeaders` message | Start of `RoundTrip` |
| Request body | `RequestBody` messages, buffered | Body of the outbound request |
| Caller trust | HMAC signature in `x-llm-d-trusted-caller-auth` | An in-process token that `gateway.Client` stamps on each pipeline call |
| Route | Header mutation that names the pod. Envoy dials the pod | The adapter dials the pod |
| Local reply | `ImmediateResponse` | Synthetic `*http.Response` |
| Response headers | `ResponseHeaders` message | Response from the pod transport |
| Response body chunk | `ResponseBody` message | Each `Read` of the response body |
| Response end | End of stream or trailers | `io.EOF` or `Close` |
| Eviction | `ImmediateResponse` with `429` | The session context cancels the upstream request |

Standalone `cmd/epp` uses the same engine through the `ext_proc` adapter. The `ext_proc` test suites verify that its behavior does not change (Section 10).

Linking does not change admission in Phase 2. The engine admits every worker call, as EPP does behind Envoy. Section 5.5 describes that behavior and the gate that Phase 4 adds.

### 3.4 Existing vs. Proposed Architecture

The table compares the architectural pros and cons of the separate-component topology against `cmd/router`.

| Dimension | Existing (Coordinator + Gateway + EPP) | Proposed (`cmd/router`) |
|---|---|---|
| **Runtime footprint** | ![Con](./images/epp-linked-coordinator-badge-con.svg) Multiple separate components to upgrade, monitor, and debug. | ![Pro](./images/epp-linked-coordinator-badge-pro.svg) One binary and one process for each replica. |
| **Internal gateway boundary** | ![Con](./images/epp-linked-coordinator-badge-con.svg) Needs gateway phase routes, `ext_proc` protocol wiring, and handling for `ext_proc` failures. | ![Pro](./images/epp-linked-coordinator-badge-pro.svg) No gateway or `ext_proc` between the Coordinator and worker pods. |
| **Trust boundary** | ![Con](./images/epp-linked-coordinator-badge-con.svg) Crosses a network hop, so EPP must authenticate callers with a shared secret or network isolation. | ![Pro](./images/epp-linked-coordinator-badge-pro.svg) Shares one process boundary, so caller trust passes in process with no shared secret. |
| **Request path and memory** | ![Con](./images/epp-linked-coordinator-badge-con.svg) Every worker call crosses the network and `ext_proc`, which copies and chunks payloads (including large multimodal bodies). | ![Pro](./images/epp-linked-coordinator-badge-pro.svg) Uses in-process calls and direct pod dialing. Allows shared memory for parsed bodies and tokens. |
| **Per-request locality** | ![Con](./images/epp-linked-coordinator-badge-con.svg) Parallel worker calls can reach different EPP replicas, so atomic per-request coordination needs an external store. | ![Pro](./images/epp-linked-coordinator-badge-pro.svg) One engine handles every worker call of a request, so per-request state stays local in memory. |
| **Independent scaling** | ![Pro](./images/epp-linked-coordinator-badge-pro.svg) Scales Coordinator and EPP independently to match their resource needs. | ![Con](./images/epp-linked-coordinator-badge-con.svg) Couples scaling 1-to-1. Every replica adds one Coordinator, one engine, and its endpoint metric polls. |
| **HA and global state** | ![Pro](./images/epp-linked-coordinator-badge-pro.svg) Supports one active leader-elected EPP for global flow-control queues and fairness. | ![Con](./images/epp-linked-coordinator-badge-con.svg) Requires Active-Active replicas, so flow-control queues and fairness stay local to each replica. |
| **Fault isolation and RBAC** | ![Pro](./images/epp-linked-coordinator-badge-pro.svg) Isolates crashes across components and keeps Kubernetes API RBAC off the ingress-facing Coordinator. | ![Con](./images/epp-linked-coordinator-badge-con.svg) One crash restarts both components. With Kubernetes discovery, the combined pod holds EPP read RBAC. |
| **L7 proxy reuse** | ![Pro](./images/epp-linked-coordinator-badge-pro.svg) Delegates worker proxying and L7 gateway features to a dedicated proxy such as Envoy. | ![Con](./images/epp-linked-coordinator-badge-con.svg) Owns worker proxying in Go and relies on an external ingress LB or Gateway for L7 features. |

### 3.5 What Changes

| Component | Change |
|---|---|
| EPP scheduling, flow control, and datalayer | None |
| EPP plugins | Added `localCoordination` on `disaggregatedset-rollout-screener` ([PR #5584](https://github.com/llm-d/llm-d-router/pull/5584), Section 7.4). No other change |
| `pkg/epp/framework/interface/**` | None in Phases 1 to 3. Phase 4 adds one optional interface in `flowcontrol` (Section 5.5) |
| `pkg/epp/requestcontrol` | Completed in Phase 1 ([#5196](https://github.com/llm-d/llm-d-router/issues/5196)): owns `RequestContext`, reads caller trust from the `Session`, and holds `ParserRegistry` in `pkg/epp/requestcontrol/parsing` ([PR #5362](https://github.com/llm-d/llm-d-router/pull/5362)) |
| `pkg/epp/handlers` | Completed in Phase 1 ([#5196](https://github.com/llm-d/llm-d-router/issues/5196)): thin `ext_proc` adapter over `pkg/epp/engine` |
| `pkg/common/error` | Completed in Phase 1 ([PR #5202](https://github.com/llm-d/llm-d-router/pull/5202)): dropped its Envoy import and moved `BuildErrResponse` to `pkg/common/envoy` |
| `cmd/epp` | Completed in Phase 1 ([PR #5602](https://github.com/llm-d/llm-d-router/pull/5602), [PR #5610](https://github.com/llm-d/llm-d-router/pull/5610)): same flags and behavior, using `engine.New` while keeping the manager, leader lease, health server, and drain sequence |
| `pkg/epp/engine` and `pkg/epp/proxy` | `pkg/epp/engine` landed in Phase 1 ([#5196](https://github.com/llm-d/llm-d-router/issues/5196)). `pkg/epp/proxy` landed in Phase 2 ([PR #5657](https://github.com/llm-d/llm-d-router/pull/5657)) |
| Coordinator pipeline steps | None in Phase 2. Phase 3 attaches optional pre-tokenized prompt metadata on `req.Context()` ([PR #5622](https://github.com/llm-d/llm-d-router/pull/5622)) |
| `pkg/coordinator/connectors/kv` | Added `kv-none` for non-disaggregated deployments ([PR #5575](https://github.com/llm-d/llm-d-router/pull/5575)) |
| `pkg/coordinator/gateway` and `pkg/coordinator/server` | Added `NewWithRoundTripper` ([PR #5581](https://github.com/llm-d/llm-d-router/pull/5581)), passthrough mode with path canonicalization ([PR #5583](https://github.com/llm-d/llm-d-router/pull/5583), [PR #5655](https://github.com/llm-d/llm-d-router/pull/5655)), `WithRealIP`, and `WithReadinessCheck` ([PR #5583](https://github.com/llm-d/llm-d-router/pull/5583)) |
| `cmd/coordinator` | None |
| `cmd/router` | New binary with a chart |

### 3.6 Scope, Phases, and Open Items

`cmd/router` serves one `InferencePool` in Active-Active mode, for disaggregated and non-disaggregated deployments. Deployments with one `InferencePool` and one EPP for each role (`3epp`), or with a leader-elected EPP, stay on Envoy and `cmd/epp`.

The work has four phases. Section 10 gives the steps and the verification for each phase.

| Phase | Tracker | Content | Contract |
|---|---|---|---|
| 1 | [#5196](https://github.com/llm-d/llm-d-router/issues/5196) (complete) | Extract `pkg/epp/engine` | No behavior change in `cmd/epp` |
| 2 | [#5559](https://github.com/llm-d/llm-d-router/issues/5559) | Add `pkg/epp/proxy`, `cmd/router`, and its chart | Behavior parity with the Coordinator, Envoy, and EPP topology |
| 3 | [#5621](https://github.com/llm-d/llm-d-router/issues/5621) | Optional in-process fast paths | Same behavior with less duplicate work |
| 4 | Open | Run-ahead admission gate | New admission behavior for disaggregated requests, and one additive framework interface |

Section 11 lists the open items. All of them belong to Phase 4. A parallel Active-Active workstream ([RFC #1946](https://github.com/llm-d/llm-d-router/issues/1946)) tracks `p2p-syncer` production readiness and cross-replica plugin sync without stalling `cmd/router`.

---

> [!NOTE]
> **Detailed Design Reference.** Sections 4 to 11 cover implementation details, API contracts, operational specifics, migration phases, and resolved decisions. Readers who want only the high-level design can stop here.

## 4. Pre-Phase-1 Coupling Audit

Phase 1 ([#5196](https://github.com/llm-d/llm-d-router/issues/5196)) resolved the transport coupling below on `upstream/main` and reduced Envoy-dependent packages from 28 to 5: the four `ext_proc` transport packages, and `cmd/epp`, which imports `cmd/epp/runner`. This section records the baseline coupling that motivated the extraction.

The scheduling, flow-control, datalayer, and plugin packages in `pkg/epp` contain no Envoy imports. Before Phase 1, coupling to `ext_proc` and a standalone process model lived in five areas.

### 4.1 Merged Lifecycle and `ext_proc` Loop in `pkg/epp/handlers`

`StreamingServer.Process` in `pkg/epp/handlers/server.go`, along with `request.go`, `response.go`, and `responder.go`, mixes two separate responsibilities:

- **Transport-agnostic request lifecycle:** This layer assigns request IDs, creates OpenTelemetry spans, and serves `Responder` local replies. It sanitizes headers (`InternalRoutingHeaders` and `eppOwnedHeaders`), dispatches `ParserRegistry`, and calls `Director`. It enforces the body size limit and the shared memory budget for bodies. On responses, it frames SSE and gRPC streams, merges usage, and rewrites model names. It also handles requests with no body and WebSocket upgrades, records metrics and tool-calling telemetry, tracks eviction, and releases aborted requests.
- **Envoy `ext_proc` wire protocol:** This layer runs the `ExternalProcessor_ProcessServer` gRPC loop and the `streamRequestState` ordering machine. It splits payloads into `62 KB` chunks with `pkg/common/envoy/chunking.go` and builds `HeaderMutation`, `ImmediateResponse`, and `structpb.Struct` metadata. It also closes the gRPC stream early to skip response processing.

### 4.2 Inverted Package Dependencies

In the pre-Phase-1 baseline, three core packages pulled Envoy protobuf types down the dependency tree:

| Package | Baseline dependency | Phase 1 resolution |
|---|---|---|
| `pkg/epp/requestcontrol` | Imported `pkg/epp/handlers` for `*handlers.RequestContext`, which held `*extProcPb.ProcessingResponse` fields. | Resolved in [PR #5562](https://github.com/llm-d/llm-d-router/pull/5562): moved transport-neutral `RequestContext`, `Request`, and `Response` into `pkg/epp/requestcontrol`. |
| `pkg/epp/config` and `pkg/epp/config/loader` | Imported `pkg/epp/handlers` for `ParserRegistry`. | Resolved in [PR #5362](https://github.com/llm-d/llm-d-router/pull/5362): moved `ParserRegistry` to the leaf package `pkg/epp/requestcontrol/parsing`. |
| `pkg/common/error` | Imported Envoy protobuf types in `BuildErrResponse`. | Resolved in [PR #5202](https://github.com/llm-d/llm-d-router/pull/5202): moved `BuildErrResponse` to `pkg/common/envoy/error.go` and added `FormatError` returning `Response` with HTTP and gRPC status. |

### 4.3 Envoy Conventions in Plugins and Interfaces

Existing plugins rely on three Envoy wire conventions:

1. **HTTP/2 pseudo-headers in header maps.** Plugins read `":path"` through `pkg/epp/framework/common/request/headers.go` and in the `vertexai` and `vllmgrpc` parsers. `headerstamp` and `vertexai` write `":path"`. Seven plugins read `":status"`: `approximateprefix`, `preciseprefixcache`, `qoscontract`, `endpointhealth`, `latencyreporter`, `loraresidency`, and `thunderagent`.
2. **Filter metadata namespaces from Envoy.** `DatastoreEndpointCandidates.Locate` in `pkg/epp/requestcontrol/candidates.go` reads `envoy.lb.subset_hint` and `x-gateway-destination-endpoint-subset`. `metadata.ServedEndpoint` in `pkg/epp/metadata/consts.go` reads `envoy.lb` and `x-gateway-destination-endpoint-served` from `Response.ReqMetadata`.
3. **Protobuf dynamic metadata.** `fwkrh.Response.DynamicMetadata` in `pkg/epp/framework/interface/requesthandling/types.go` uses `*structpb.Struct`. Only `request-attribute-reporter` writes this field.

### 4.4 Standalone Assembly and Process-Global State

All EPP wiring lives in `cmd/epp/runner/runner.go`. That package binds flags to `pflag.CommandLine`, initializes global logging and tracing, starts `ExtProcServerRunner`, and runs a gRPC health server. The existing `runWithFileDiscovery` path proves that EPP core components already run without a Kubernetes `ctrl.Manager`.

The following process-global state assumes one EPP instance per process:

| Symbol | File | Multi-instance impact |
|---|---|---|
| Package-level collectors and `registerMetrics` | `pkg/epp/metrics/metrics.go` | Registers once into `ctrlmetrics.Registry`. Request metrics omit a pool label, so two instances merge series. |
| `modelLabelLimiter` | `pkg/epp/metrics/cardinality.go` | Shares one 1000-model cardinality cap across all instances. |
| `scopeSpecs` map | `pkg/epp/datalayer/endpoint_scope.go` | Keys plugin data scopes by `TypedName` globally, so same-named plugins across instances overwrite entries. |
| `Registry` and `DefaultProducerRegistry` | `pkg/epp/framework/interface/plugin/registry.go` | Uses unguarded global maps that startup code populates. |
| `defaultStalenessThreshold` and `registeredFeatureGates` | `pkg/epp/framework/interface/plugin/plugin_state.go`, `pkg/epp/config/loader/configloader.go` | Applies one process-wide staleness threshold and feature-gate table. |
| Default controller names | `pkg/epp/controller/*_reconciler.go` | Registers each reconciler under its default name. `controller-runtime` rejects a second controller with the same name in one process. |
| Plugin collectors | Plugin packages, for example `tokenizer/metrics.go`, `program-aware/plugin.go`, and `weightedfairshare/weightedfairshare.go` | Most plugins register package-level collectors once, so two instances merge series. `program-aware` and `weightedfairshare` register collectors with a `policy` label, so a second engine with the same plugin name fails registration. |

### 4.5 Coordinator Coupling Point

Every outbound worker call in the Coordinator flows through `gateway.Client` in `pkg/coordinator/gateway/client.go`:

- `encode` and `prefill` call `gwClient.PostSegments`, or `gwClient.StreamGRPC` for gRPC.
- `conditional-decode` and `decode` build an `httputil.ReverseProxy` with `gwClient.Transport()`. They also call `gwClient.PostSegments` for `force-stream` and `gwClient.StreamGRPC` for gRPC.
- `passthroughHandler` in `pkg/coordinator/server/passthrough.go` builds an `httputil.ReverseProxy` with `gwClient.BaseURL()` and `gwClient.Transport()`.

`gateway.NewWithTransport` accepts concrete `*http.Transport` instead of the `http.RoundTripper` interface. If `gateway.Client` accepts `http.RoundTripper`, the Coordinator replaces Envoy with an in-process EPP proxy. All pipeline steps stay unchanged.

## 5. Component Design

The package graph places `pkg/epp/engine` beneath both transport adapters and removes all Envoy imports from EPP core packages.

![Package dependency graph before and after extracting pkg/epp/engine](./images/epp-linked-coordinator-02-package-architecture.svg)

### 5.1 Transport-Agnostic EPP Engine (`pkg/epp/engine`)

#### Package Moves (Completed in Phase 1, [#5196](https://github.com/llm-d/llm-d-router/issues/5196))

1. Moved `ParserRegistry` to the leaf package `pkg/epp/requestcontrol/parsing` ([PR #5362](https://github.com/llm-d/llm-d-router/pull/5362)). That avoids an import cycle and keeps `pkg/epp/config` decoupled from `pkg/epp/requestcontrol`.
2. Moved the transport-neutral fields of `RequestContext`, `Request`, and `Response` from `pkg/epp/handlers` into `pkg/epp/requestcontrol` ([PR #5562](https://github.com/llm-d/llm-d-router/pull/5562)). The `*extProcPb.ProcessingResponse` fields and `streamRequestState` stay in `pkg/epp/handlers`.
3. Reused `errcommon.FormatError` (split from `pkg/common/envoy.BuildErrResponse` in [PR #5202](https://github.com/llm-d/llm-d-router/pull/5202)) inside `engine.Session`. `FormatError` returns `errcommon.Response` with `StatusCode`, `GRPCCode`, `Headers`, and `Body`.
4. Moved `controller_config.go` and `controller_manager.go` from `pkg/epp/server` to `pkg/epp/controller` ([PR #5563](https://github.com/llm-d/llm-d-router/pull/5563)) so `pkg/epp/engine` sets up reconcilers with no dependency on Envoy or `pkg/epp/handlers`.

#### Engine Lifecycle API

Phase 1 moved assembly logic from `cmd/epp/runner/runner.go` into `pkg/epp/engine` ([PR #5595](https://github.com/llm-d/llm-d-router/pull/5595), [PR #5602](https://github.com/llm-d/llm-d-router/pull/5602), [PR #5608](https://github.com/llm-d/llm-d-router/pull/5608), [PR #5610](https://github.com/llm-d/llm-d-router/pull/5610)). The engine reads structured configuration and never calls `pflag.Parse`. One environment variable read remains in `pkg/epp/engine`: when `WatchConfigFile` is true, `readWatchedStartupConfig` (`pkg/epp/engine/config_load.go`) reads `EPP_STARTUP_CONFIG_REVISION` so startup waits for the matching ConfigMap revision header. In `cmd/router`, a chart that enables `watch_config_file` with revision pinning sets `EPP_STARTUP_CONFIG_REVISION` on the pod, as the `cmd/epp` chart does. When that variable is unset, `readWatchedStartupConfig` uses `config.ReadWatchedConfigFile` directly. `engine.Config` holds the transport-neutral fields of `runserver.Options`. The listing shows the merged API surface, and the table after it assigns every field.

```go
package engine

type Config struct {
	// Configuration source.
	ConfigFile               string
	ConfigText               string
	WatchConfigFile          bool   // reload scheduling profiles when ConfigFile changes
	StartupConfigRevision    string // expected ConfigFile revision at startup (for example from EPP_STARTUP_CONFIG_REVISION)
	ObjectivesFile           string
	FeatureGates             []string
	AllowExperimentalPlugins bool

	// InferencePool, or an endpoint selector in lieu of a pool.
	PoolGroup                   string
	PoolNamespace               string
	PoolName                    string
	PodName                     string // running Pod name (for example from POD_NAME)
	EndpointSelector            labels.Selector
	EndpointTargetPorts         []int
	DataParallelStartRankLabel  string
	DisableEndpointSubsetFilter bool

	// Datalayer and plugin state.
	RefreshMetricsInterval           time.Duration
	RefreshPrometheusMetricsInterval time.Duration
	MetricsStalenessThreshold        time.Duration
	PluginStateStalenessThreshold    time.Duration

	// Request handling.
	MaxRequestBodySize              int
	RequestBodyMemoryLimit          int64
	EmitEndpointScores              bool
	EnableToolCallingTelemetry      bool
	TraceBaggageKeys                []string
	EnableRequestIDResponseHeader   bool
	EnableTraceparentResponseHeader bool
	FairnessIDMetricLabelLimit      int
}

func DefaultConfig() Config
func (c *Config) Validate() error

type Option func(*newOptions)

// Optional dependencies injected by the host process.
func WithEndpointDiscovery(disc fwkdl.EndpointDiscovery) Option
func WithLogger(logger logr.Logger) Option
func WithRawConfig(raw *RawConfigResult) Option
func WithRequestControlConfig(rcCfg *requestcontrol.Config) Option
func WithDecisionRecorder(recorder *decisionhistory.Recorder) Option

type Engine struct { /* datastore, director, dlRuntime, parserRegistry, evictionLookup, ... */ }

func New(ctx context.Context, cfg Config, opts ...Option) (*Engine, error)
func ValidateConfig(ctx context.Context, cfg Config, opts ...Option) error

// NotificationCacheOverride returns a ctrl.Options mutator for scoped notification sources.
func (e *Engine) NotificationCacheOverride() func(*ctrl.Options)

// SetupWithManager binds discovery, starts the data layer and syncers, and registers
// reconcilers and runnables on mgr. The binary calls it with Kubernetes discovery only.
func (e *Engine) SetupWithManager(mgr ctrl.Manager, controllerCfg controller.ControllerConfig) error

// Start runs the serving components and blocks until ctx ends. It returns the
// first component error.
func (e *Engine) Start(ctx context.Context) error
func (e *Engine) Ready() error
func (e *Engine) CheckLiveness() error

// AdminHandlers returns /debug/plugins/state, /v1/endpoints, and /debug/scheduling/recent,
// keyed by URL path for whichever backing components are configured.
func (e *Engine) AdminHandlers() map[string]http.Handler
func (e *Engine) RequestBodyBudget() *RequestBodyBudget
func (e *Engine) NewSession(ctx context.Context) *Session
```

Phase 1 assigns every exported field of `runserver.Options` and every duty of `ExtProcServerRunner` to one owner:

| Owner | Fields and duties |
|---|---|
| `engine.Config` | Configuration source: `ConfigFile`, `ConfigText`, `WatchConfigFile`, `StartupConfigRevision`, `FeatureGates`, `AllowExperimentalPlugins`, `ObjectivesFile`. Pool: `PoolGroup`, `PoolNamespace`, `PoolName`, `PodName`, `EndpointSelector`, `EndpointTargetPorts`, `DataParallelStartRankLabel`, `DisableEndpointSubsetFilter`. Datalayer: `RefreshMetricsInterval`, `RefreshPrometheusMetricsInterval`, `MetricsStalenessThreshold`, `PluginStateStalenessThreshold`. Request handling: `MaxRequestBodySize`, `RequestBodyMemoryLimit`, `EmitEndpointScores`, `EnableToolCallingTelemetry`, `TraceBaggageKeys`, `EnableRequestIDResponseHeader`, `EnableTraceparentResponseHeader`, `FairnessIDMetricLabelLimit`. |
| Engine duties | The `InferenceObjective` and `InferenceModelRewrite` reconcilers (`SetupWithManager`). The pool gauges (`StartMetricsLogger`). Shared request-body size and budget checks (`CheckRequestBodyHeaderLimits`, `CheckRequestBodySize`, `ReserveRequestBodyChunk`). |
| `cmd/epp` only | The `ext_proc` server: `GRPCPort`, `GRPCMaxRecvMsgSize`, `GRPCMaxSendMsgSize`, `GRPCMaxRecvMsgSizeStr`, `GRPCMaxSendMsgSizeStr`, `RequestBodyTimeout`, `EnableGRPCStreamMetrics`. CLI size strings and deprecated flags: `MaxRequestBodySizeStr`, `RequestBodyMemoryLimitStr`, and the five deprecated metric-name flags. The gRPC health server: `GRPCHealthPort`, `HealthChecking`. Leader election: `EnableLeaderElection`, `LeaseName`, `LeaseDuration`, `RenewDeadline`, `RetryPeriod`. |
| Each binary | The manager and `DrainTimeout`. Listener TLS: `SecureServing`, `CertPath`, `EnableCertReload`, `ClientCAFile`, `TLSMinVersion`, `TLSCipherSuites`. The metrics and admin server: `MetricsPort`, `MetricsBindAddress`, `MetricsEndpointAuth`, `MetricsClientCAFile`, `MetricsCertDir`, `EnablePprof`, `EnableEndpointsAPI`. Scheduling decision history: `SchedulingDecisionsHistory` and `SchedulingDecisionsTopEndpoints` (each binary creates `decisionhistory.NewRecorder` and passes `engine.WithDecisionRecorder` to serve `/debug/scheduling/recent`). Process setup: `LoggingOptions`, `Tracing`, `ValidateConfig`, reading `POD_NAME`, `NAMESPACE`, and `EPP_STARTUP_CONFIG_REVISION` into config. |

The binary owns the controller manager, the leader lease, and all listeners. With Kubernetes discovery, the binary builds `controller.ControllerConfig` once and passes it to `controller.NewDefaultManager` and `SetupWithManager`. `NewDefaultManager` keeps the Pod cache scope. `SetupWithManager` registers the reconcilers, the notification sources, and peer discovery into that manager. File discovery needs no manager, and the binary skips that call.

`Engine.Start` takes one serving context and blocks until that context ends. It returns the first component error, so the binary can drain and exit. `cmd/epp` keeps `serveWithDrain` in `cmd/epp/runner/runner.go` with no change. It stops its manager at `SIGTERM` to release the lease, tracks `mgr.Elected()` for readiness, and cancels the serving context after the drain. `cmd/router` holds no lease and stops its manager after its HTTP server stops (Section 7.1).

`Engine.Ready` combines the readiness checks from `cmd/epp/runner/health.go`. It checks datastore pool sync and every plugin that implements `fwkplugin.ReadinessChecker`. With Kubernetes discovery, it also checks datalayer `Runtime.CheckReady()`. File discovery starts no notification source, so the engine skips that check, as the runner does. It also checks that a configured parser supports the pool `AppProtocol`. `Engine.Ready` returns an error until the `EndpointDiscovery.Ready()` channel closes, as the file-discovery path in `runner.go` gates its servers.

`Engine.Ready` reports the state of the engine only. `cmd/epp` adds the leader state and the drain state in its health server.

When `WatchConfigFile` is true, the engine watches `ConfigFile` and replaces the scheduling profiles through `ReloadableScheduler`. That logic moved from `cmd/epp/runner/config_reload.go` with no change. The engine starts no listener. `AdminHandlers` returns the handlers for `/debug/plugins/state`, `/v1/endpoints`, and `/debug/scheduling/recent`, and the binary mounts the paths it exposes on its metrics and admin server (Section 7.3).

#### Session API

`Engine.NewSession` returns a state machine for one worker call. It encapsulates all request-control, parsing, framing, telemetry, and metric logic from `pkg/epp/handlers`.

```go
type RequestHeadersInput struct {
	Method        string
	Path          string            // raw path including query string
	Headers       map[string]string // lowercase keys, one value for each key
	TraceHeaders  http.Header       // optional multi-value traceparent/tracestate/baggage headers
	Duplicates    sets.Set[string]  // optional lowercased keys that appeared more than once
	Metadata      map[string]any    // optional subset filter metadata (e.g. from Envoy)
	HasBody       bool
	IsWebSocket   bool // takes precedence over HasBody == false
	IsGRPC        bool // true when the transport detected a gRPC request
	TrustedCaller bool // the adapter vouches for router-owned body fields
}

type HeaderAction struct {
	NeedBody bool
	Decision *RoutingDecision // non-nil when NeedBody is false
}

type LocalReply struct {
	StatusCode int
	GRPCCode   codes.Code // codes.OK derives the status from StatusCode on gRPC calls
	Headers    map[string]string
	Body       []byte
}

type EndpointTarget struct {
	HostPort string
	Metadata *fwkdl.EndpointMetadata
}

type HeaderMutations struct {
	Set    map[string]string
	Remove []string
}

type DecisionKind int

const (
	DecisionRoute DecisionKind = iota
	DecisionLocalReply
)

type RoutingDecision struct {
	Kind                   DecisionKind
	LocalReply             *LocalReply // set when Kind == DecisionLocalReply
	Targets                []EndpointTarget
	EndpointScores         map[string]float64
	HeaderMutations        HeaderMutations
	MutatedBody            []byte // nil when the body did not change
	SkipResponseProcessing bool
	DynamicMetadata        *structpb.Struct // protobuf type, no Envoy import
}

type ResponseHeadersInput struct {
	StatusCode     int
	Headers        map[string]string
	Duplicates     sets.Set[string] // optional keys that appeared more than once
	GRPCStatus     string           // first grpc-status header value when HasGRPCStatus is true
	HasGRPCStatus  bool
	ServedEndpoint string // actual host:port dialed by the proxy
	Metadata       map[string]any
	EndOfStream    bool // the transport reports that no body follows
}

type BodyMode int

const (
	BodyModeStream BodyMode = iota // process each chunk (SSE, gRPC)
	BodyModeBuffer                 // engine buffers chunks until endOfStream; adapter holds output only when LengthChanges is true
	BodyModeOpaque                 // forward with no copy and no parse
)

type ResponseHeaderAction struct {
	Mutations       HeaderMutations
	BodyMode        BodyMode
	LengthChanges   bool // the engine rewrites the body, so Content-Length is stale
	DynamicMetadata *structpb.Struct
}

func (s *Session) OnRequestHeaders(ctx context.Context, in RequestHeadersInput) (HeaderAction, error)
func (s *Session) OnRequestBody(ctx context.Context, body []byte, metadata map[string]any) (RoutingDecision, error)
func (s *Session) OnResponseHeaders(ctx context.Context, in ResponseHeadersInput) ResponseHeaderAction
func (s *Session) OnResponseBodyChunk(ctx context.Context, chunk []byte, endOfStream bool) (out []byte, dynMeta *structpb.Struct)
// OnResponseTrailers records the trailers. It does not end the response.
func (s *Session) OnResponseTrailers(ctx context.Context, trailers map[string]string)

// Outcome and error helpers for adapters that answer or fail before response end.
func (s *Session) MarkAnswered()
func (s *Session) MarkRequestSent()
func (s *Session) RecordError(err error)

// Context returns the session context. The engine cancels it on eviction.
func (s *Session) Context() context.Context

// EvictionReply returns the reply for an evicted call. It returns nil when the
// call has no eviction or its response is already complete.
func (s *Session) EvictionReply() *LocalReply
func (s *Session) Close(ctx context.Context)
```

Key contract details for `Session`:

- **One caller goroutine.** Only one goroutine at a time calls a `Session`, as the `Process` loop does in `pkg/epp/handlers`. The engine writes no session state from another goroutine.
- **Eviction.** `Context` derives from the context that `NewSession` receives, and `RequestEvictor.PreRequest` calls `EvictionRegistry.Register` before `queue.Track`. After scheduling, the engine binds its cancel function to that entry under a per-entry lock. The evictor calls that function when it closes `item.EvictCh`, or the bind call invokes it if `item.EvictCh` is already closed. The adapter reads `Context().Done()` and calls `EvictionReply`, which returns `429` with `x-llm-d-request-dropped-reason`, or `RESOURCE_EXHAUSTED` for gRPC. `Close` reads the eviction state from the registry and records `Evicted`, and `pkg/epp/framework/interface/**` does not change.
- **Framework interface compatibility.** `OnRequestHeaders` populates `":method"` and `":path"` in the internal request header map. `OnResponseHeaders` populates `":status"` in the response header map. It also maps `ServedEndpoint` into `envoy.lb/x-gateway-destination-endpoint-served` when `in.Metadata` omits that key. Plugins in `pkg/epp/framework/plugins/**` need no code changes.
- **Header maps.** Header and trailer maps use lowercase keys with one value for each key, as the `ext_proc` handler builds them. The last value of a repeated header wins. The maps are the view of the engine, and an adapter forwards the original header values.
- **Pass-through without a second marshal.** If no rewriter or `PreRequest` plugin mutates the request body, `RoutingDecision.MutatedBody` stays `nil`. The proxy then sends the original bytes and does not marshal the body again. Similarly, `OnResponseBodyChunk` returns the input slice unchanged when the engine rewrites nothing. The engine rewrites a model name, and it removes a usage frame that the director requested.
- **Response body mode.** `OnResponseHeaders` returns the body mode, and both adapters follow it. The engine selects the mode from the request `stream` flag, the response content type, and the opaque flag of the parser. `LengthChanges` tells the adapter to drop `Content-Length`.
- **Response end.** `OnResponseBodyChunk(nil, true)` is the only signal that ends a response. It returns the bytes that the engine holds and the final dynamic metadata. An adapter calls `OnResponseTrailers` before that signal. `ResponseHeadersInput.EndOfStream` carries the transport flag for a response with no body, so the engine applies the handler rule for that case.
- **Guaranteed cleanup.** `Session.Close` is idempotent. If `TargetPod != nil` and the response did not reach `endOfStream`, `Close` sets `TerminationCause` (`ClientDisconnect`, `Evicted`, `NotObserved`, or `Error`). `Close` then calls `Director.HandleResponseBody` with a background context that holds the request logger. `Close` also decrements `llmdRunningRequests`, records outcome metrics, clears eviction state, and ends the OpenTelemetry span.
- **Admission.** `OnRequestBody` calls `admissionController.Admit` for every `Session`, as `Director.HandleRequest` does for every `ext_proc` stream. Phases 1 to 3 do not change that call.
- **Caller trust.** `TrustedCaller` tells the engine that the adapter vouches for the router-owned body fields. The engine keeps those fields for a trusted `Session`, unless the request carries `x-llm-d-unsanitized-body: true`. The `ext_proc` adapter leaves the field false, and the engine then verifies the `x-llm-d-trusted-caller-auth` signature. The proxy adapter sets the field only for a request that the pipeline signed (Section 5.4).
- **Body limits.** The engine owns the body size limit and the shared memory budget for bodies. Each adapter reserves from that budget for the bytes that it buffers. Each adapter releases those bytes and the reservation once the upstream has the request body. A response stream holds no body charge.
- **Request identity.** `Engine.NewSession` assigns a new UUID to each session, as `StreamingServer.Process` does for each `ext_proc` stream. Reservations, `PluginState`, and `EvictionRegistry` use that UUID, so worker calls that share one `x-request-id` do not collide.
- **Dynamic metadata.** `DynamicMetadata` stays `*structpb.Struct`, a protobuf type that adds no Envoy import. The `ext_proc` adapter returns it to Envoy. `cmd/router` has no consumer for it, so `request-attribute-reporter` has no effect there.
- **WebSocket upgrade.** `IsWebSocket` takes precedence over `HasBody == false`. The engine then selects a decode-capable pod and sets `SkipResponseProcessing`, as the handler does for an upgrade.

### 5.2 Thin `ext_proc` Adapter (`pkg/epp/handlers`)

`StreamingServer` in `pkg/epp/handlers` becomes a thin translation layer over `engine.Engine` and `engine.Session`:

- `Process(srv)` opens `sess := s.engine.NewSession(ctx)` and defers `sess.Close(ctx)`.
- `ProcessingRequest_RequestHeaders` translates Envoy headers into `RequestHeadersInput` and calls `sess.OnRequestHeaders`.
- `ProcessingRequest_RequestBody` and `RequestTrailers` buffer chunks up to `MaxRequestBodySize` in the existing `sync.Pool`, then call `sess.OnRequestBody`. The adapter releases the body and its reservation after it sends the body responses, as the handler does.
- `RoutingDecision` maps to `extProcPb.ProcessingResponse` messages: `HeaderMutation` (including `x-gateway-destination-endpoint`), `envoy.lb` `structpb.Struct` `DynamicMetadata`, and `62 KB` chunked `BodyMutation` responses.
- `LocalReply` translates directly into `extProcPb.ImmediateResponse` and sets `GrpcStatus` when `GRPCCode != codes.OK`.
- `Process` selects on `sess.Context().Done()`. When `sess.EvictionReply()` is not nil, it sends that reply as an `ImmediateResponse`.
- `ResponseHeaders`, `ResponseBody`, and `ResponseTrailers` call the matching `Session` methods and convert `ResponseHeaderAction` and `dynMeta` back to Envoy protobuf responses. `ResponseHeaders` passes the Envoy `end_of_stream` flag as `EndOfStream`.
- On `ResponseTrailers`, the adapter calls `OnResponseTrailers` and then `OnResponseBodyChunk(nil, true)`. It sends the returned bytes and the final dynamic metadata on the trailers response.

The `ext_proc` unit, integration, and e2e tests verify that behavior does not regress.

### 5.3 In-Process Proxy Adapter (`pkg/epp/proxy`)

`pkg/epp/proxy` implements an `http.RoundTripper` that runs `engine.Session` around an upstream pod transport. Any Go HTTP proxy or `httputil.ReverseProxy` can use it directly.

```go
package proxy

type Config struct {
	PodTransport  http.RoundTripper // dials worker pods over HTTP/1.1 and h2c
	BackendScheme string            // "http" (default) or "https"
	HeaderTimeout time.Duration     // response header timer, from RoundTrip entry
	TrustToken    string            // a request with this token comes from the pipeline
}

type RoundTripper struct {
	engine *engine.Engine
	cfg    Config
}

func NewRoundTripper(eng *engine.Engine, cfg Config) *RoundTripper
func (rt *RoundTripper) RoundTrip(req *http.Request) (*http.Response, error)
```

#### Step-by-Step Execution in `RoundTrip`

1. **Start session.** Create `sess := rt.engine.NewSession(req.Context())`. Register cleanup so every early return closes the session. Start the response header timer at this point, so it also covers admission and the queue wait (Section 7.2).
2. **Headers phase.** Build `RequestHeadersInput` from the request. Call `sess.OnRequestHeaders`. When `action.NeedBody` is false, use `*action.Decision`.
   - Lowercase each `http.Header` key, and keep the last value of a repeated header. Add `content-length` from `req.ContentLength`, so the early size and budget checks of the engine run.
   - Set `TrustedCaller` when `x-llm-d-trusted-caller-auth` holds `cfg.TrustToken`, and remove that header.
   - Set `IsWebSocket` for an upgrade request. `httputil.ReverseProxy` sends that request with a nil body.
3. **Request body phase.** When `action.NeedBody` is true, read `req.Body` and call `sess.OnRequestBody`.
   - Read at most `MaxRequestBodySize + 1` bytes, and reserve those bytes from the shared memory budget for bodies.
   - When `decision.Kind == DecisionLocalReply`, close the session and return a synthetic `*http.Response` from `decision.LocalReply`. On `application/grpc` calls, return a trailers-only HTTP `200` response with `grpc-status`, `grpc-message`, and `LocalReply.Headers`. That preserves Coordinator `rerunOnUnavailable`, conditional-decode misses (HTTP `204` on a gate miss and HTTP `412` when no gate claims the request, with both mapping to gRPC `FAILED_PRECONDITION`), and passthrough gRPC errors.
4. **Build outbound pod request.** Select `decision.Targets[0]`. Set `outReq.URL.Scheme` to `cfg.BackendScheme` and `outReq.URL.Host` to `target.HostPort`. Clear `outReq.Host`, so the pod does not receive the synthetic `epp.local` host.
   - Apply `HeaderMutations.Remove` and `HeaderMutations.Set`, and skip HTTP/2 pseudo-headers. Parse any `":path"` rewrite with `url.ParseRequestURI` into `outReq.URL.Path`, `outReq.URL.RawPath`, and `outReq.URL.RawQuery`. Remove `x-gateway-destination-endpoint` because the proxy dials the pod directly.
   - When `decision.MutatedBody != nil`, attach it.
   - When the body did not change and `req.GetBody` is set, attach the caller's own body from `req.GetBody()`. Coordinator pipeline calls take this path, because their bodies are in-memory segments. Release the copy from step 3 and its reservation before the send.
   - Otherwise, attach the bytes from step 3. A streamed passthrough body takes this path.
   - Set `outReq.ContentLength` to the length of the attached body, and set `outReq.GetBody` so the transport can replay the body. `GetBody` reads from a holder, and a release clears that holder, so `outReq` pins no bytes. A `Content-Length` header mutation has no effect here, because `net/http` ignores that header on client requests.
5. **Bind the session context.** Build `outReq` with `sess.Context()`. The engine cancels that context on eviction, and a client disconnect cancels it through `req.Context()`. `RoundTrip` starts no watcher goroutine.
   - When eviction fires before response headers arrive, the transport returns an error. Return `sess.EvictionReply()` as a synthetic `429` `*http.Response` with `x-llm-d-request-dropped-reason`. On `application/grpc` calls, return it as trailers-only `ResourceExhausted`.
   - When eviction fires mid-stream, the context cancel resets the HTTP/2 stream or closes the TCP socket. The model server then frees KV cache immediately, and the next `Read` of the caller returns the error.
6. **Send the request.** Send `outReq` through `cfg.PodTransport`. `RoundTrip` dials the first target only and never retries.
   - Tie release of the buffered or mutated body and its reservation to `outReq.Body.Close()`. Over HTTP/2, `cfg.PodTransport.RoundTrip` can return while the transport still reads `outReq.Body`. This rule tracks upload bytes while the transport uses them and frees them when the upload finishes. A long decode stream then holds no body charge.
   - When the transport returns an error with no eviction, close the session with cause `Error`. On HTTP calls or a canceled context, return the error so the Coordinator answers `502`. On live `application/grpc` calls, return a trailers-only `grpc-status: 14` (`UNAVAILABLE`) response so `pipeline.max_step_reruns` and gRPC clients match Envoy.
   - The engine sees no response for that call. The README of `endpoint-health-filter` describes the same result for a connection that a proxy does not open.
   - Poll health in `endpoint-health-filter` removes a pod that refuses connections from the candidates.
7. **Skip-response fast path.** When `decision.SkipResponseProcessing` is true, keep the session alive until `io.EOF` or `resp.Body.Close()`. When eviction is enabled, an early `sess.Close(ctx)` cancels `sess.Context()` and aborts active response reads. Wrap `resp.Body` only to close the session on `io.EOF` or `Close`. Preserve `io.ReadWriteCloser` for WebSocket `101` upgrades so `httputil.ReverseProxy` can hijack the connection.
8. **Response headers phase.** Call `sess.OnResponseHeaders` with `resp.StatusCode`, the lowercase header map of `resp.Header`, and the dialed `host:port` as `ServedEndpoint`. Set `EndOfStream` when the response has no body. Apply `Mutations.Remove` to strip `x-llm-d-failed-stage` from `resp.Header`. Apply `Mutations.Set` to write `x-llm-d-flow-queue-duration-ms`, `x-llm-d-prefiller-host-port`, `x-llm-d-peer-topology`, and `x-llm-d-disagg-revision`.
   - When `action.LengthChanges` is true, set `resp.ContentLength = -1` and delete the `Content-Length` header. The rewrite changes the body length, and the caller reads the headers before the body.
9. **Wrap response body.** Replace `resp.Body` with `eppResponseBody` (`io.ReadCloser`), which follows `action.BodyMode`, and return `resp`.

Every response that `RoundTrip` returns sets `resp.Request` to the caller's request, including a synthetic reply, because `passthroughHandler` reads `resp.Request.URL.Path`. `RoundTrip` returns a body read error with `%w`, so `passthroughHandler` still maps `*http.MaxBytesError` to `413`.

#### `eppResponseBody` Streaming Contract

`eppResponseBody` bridges Go's pull-based `io.ReadCloser` interface to the chunk and trailer hooks on `Session`:

- **`BodyModeStream` (SSE and gRPC):** Each `Read(p)` pulls bytes from the upstream body and passes them to `sess.OnResponseBodyChunk(ctx, chunk, false)`. When the engine rewrites nothing, no copy occurs. With a rewrite, the output length can differ from the input length, because the engine carries a partial frame to the next chunk. `eppResponseBody` stores bytes beyond `len(p)` in an overflow slice, and the next `Read` drains that slice.
- **`BodyModeBuffer` (non-streaming responses):** `eppResponseBody` passes each upstream chunk to `sess.OnResponseBodyChunk(ctx, data, false)`, and the `Session` buffers those chunks until `endOfStream`. When `LengthChanges` is false, `eppResponseBody` returns each chunk to the caller immediately and discards the final body slice returned at `io.EOF`. When `LengthChanges` is true, `eppResponseBody` withholds output until `io.EOF` and returns the rewritten bytes from `OnResponseBodyChunk(ctx, nil, true)`. Step 8 removes the stale `Content-Length` before the caller reads the body.
- **`BodyModeOpaque` (a parser with an opaque response, for example `passthrough-parser`):** `eppResponseBody` forwards the bytes with no copy and no parse. It still signals the end of the response.
- **Trailers on `io.EOF`:** Go's `http.Transport` populates `resp.Trailer` after `resp.Body.Read` returns `io.EOF`. On `io.EOF`, `eppResponseBody` reads `resp.Trailer`, or reads `resp.Header` for trailers-only gRPC responses. It then calls `sess.OnResponseTrailers`, calls `sess.OnResponseBodyChunk(ctx, nil, true)`, and closes the session.
- **Close before `io.EOF`:** Some callers close the body before they read `io.EOF`. `prefill` and `encode` decode one JSON value, and `force-stream` stops at `data: [DONE]`. `Close` therefore drains the upstream to `io.EOF` under a small byte and time limit. When the drain reaches `io.EOF`, `Close` signals the end of the response, and the engine records a complete call.
- **Early close or disconnect:** When the drain hits a limit or an error, `eppResponseBody.Close()` closes the upstream body and calls `sess.Close(ctx)`. This ensures client disconnects, evictions, and aborted prefill streams always release in-flight load and eviction tracking.
- **One goroutine:** `Read` and `Close` run on the caller goroutine. `eppResponseBody` starts no goroutine of its own.

### 5.4 Coordinator Integration (`pkg/coordinator`)

Coordinator integration uses small, localized hooks. Most of these hooks merged in Phase 2 preparation PRs, and `cmd/router` wires them together:

1. **`gateway.Client` accepts `http.RoundTripper` (merged in [PR #5581](https://github.com/llm-d/llm-d-router/pull/5581)).** `gateway.NewWithRoundTripper(rt http.RoundTripper, baseURL string, opts ...Option) *Client` sits in `pkg/coordinator/gateway/client.go`, while `New` and `NewWithTransport` stay unchanged for remote-gateway mode. Remaining `cmd/router` wiring adds a pod-transport builder for the `backend` settings (Section 7.2 and Section 9).
2. **Caller trust and routing headers with no shared secret (pending for `cmd/router`).** `cmd/router` installs an in-process trust-token option on `gateway.Client` and sets no HMAC secret. In remote-gateway mode, `SignRequest` sets both `x-llm-d-trusted-caller-auth` and the `x-llm-d-trusted-routing-auth` proof for `PhaseRequestHeaders`. `StreamGRPCUnsigned` also signs `x-llm-d-trusted-routing-auth`, so `vllm.Inference` gRPC `encode` calls keep captured revision pins after `conditional-decode` misses. With an in-process token and no HMAC key, `signRoutingHeaders` deletes `x-llm-d-trusted-routing-auth`. `gateway.Client` stamps the process token on `x-llm-d-trusted-caller-auth` for every pipeline call, including `StreamGRPCUnsigned`, so `proxy.RoundTripper` sets `TrustedCaller` on every pipeline leg. In `Director.sanitizeRoutingHeaders` (`pkg/epp/requestcontrol/director.go`), `TrustedCaller` skips proof checks and keeps protected routing headers such as `x-llm-d-disagg-revision`.
   - The Coordinator removes router-owned fields from HTTP inference bodies (`server.body_fields_sanitization_policy`, default `strip`) and drops client transfer fields on `vllm.Inference` gRPC ingress in `scanVLLMGenerate` ([PR #5507](https://github.com/llm-d/llm-d-router/pull/5507)). Stamping the in-process token on `StreamGRPCUnsigned` preserves routing pins with zero body hashing and no sanitization regression.
   - The passthrough route calls no `gateway.Client` signing method, forwards bodies with no parse, and sets `x-llm-d-unsanitized-body: true`. The engine keeps `TrustedCaller` false and removes both router-owned body fields and protected routing headers.
   - Both ingress sanitization rules exist on `upstream/main`. `cmd/router` adds only the in-process trust-token option on `gateway.Client`.
3. **Trace span placement (merged in [PR #5581](https://github.com/llm-d/llm-d-router/pull/5581)).** In remote-gateway mode, `otelhttp.NewTransport` wraps the Envoy transport. In `cmd/router`, `gateway.NewWithRoundTripper` uses `rt` directly with no `otelhttp.NewTransport` wrapper. Instead, `otelhttp.NewTransport` wraps the inner pod transport inside `proxy.RoundTripper`. Each worker call then records one outbound client span with the target pod address.
4. **Synthetic base URL.** `cmd/router` passes a synthetic base URL such as `http://epp.local` to `gateway.NewWithRoundTripper`. Both `newPassthroughHandler` (`pkg/coordinator/server/passthrough.go`) and `newDecodeProxyRequest` (`pkg/coordinator/steps/decode_proxy.go`) parse `BaseURL()`. `proxy.RoundTripper` then rewrites `req.URL.Scheme` and `req.URL.Host` to the selected pod.
5. **Readiness check (merged in [PR #5583](https://github.com/llm-d/llm-d-router/pull/5583)).** `server.WithReadinessCheck` registers `engine.Ready` on `/readyz` (Section 7.1).
6. **No-op KV connector (`kv-none`, merged in [PR #5575](https://github.com/llm-d/llm-d-router/pull/5575)).** `kv-none` lives in `pkg/coordinator/connectors/kv/none.go`. Its `PrepareDecodeKVParams` returns `do_remote_decode: false` and `do_remote_prefill: false`, so a decode call requests no remote prefill. This lets non-disaggregated deployments run `steps: [render, decode]` (tokenize once).
   - `kv-shared-storage`, the default connector, sets `do_remote_prefill: true` on every decode request.
   - `kv-nixl` and `kv-offloading` return an empty map when no prefill ran. The proposal does not reuse them, because their names describe a transfer that this deployment does not have.
   - The `decode` step can send the rendered token IDs (`forward_prompt_token_ids`), as in a disaggregated deployment.
7. **Pure-passthrough mode (`steps: []`, merged in [PR #5583](https://github.com/llm-d/llm-d-router/pull/5583) and [PR #5655](https://github.com/llm-d/llm-d-router/pull/5655)).** When `pipeline.steps` is empty, `server.New` registers no inference route and no gRPC route. All non-probe traffic then reaches `passthroughHandler`, `proxy.RoundTripper`, and `engine.Session`.
   - `passthroughHandler` canonicalizes the path of every request and preserves literal paths that need no cleanup, replacing Envoy `normalize_path` in front.
   - With no gRPC route, `cmd/router` adds the Generate methods of the pool protocol to `server.grpc_allowed_methods`. The default allowlist holds only health checks.
   - Every EPP parser then works, and the engine applies its sanitization policy to each body.
8. **Zero changes to pipeline steps.** All existing steps (`conditional-decode`, `encode`, `prefill`, `decode`, `force-stream`, SGLang gRPC, vLLM gRPC) work with no changes.
9. **Forwarded-IP headers (merged in [PR #5583](https://github.com/llm-d/llm-d-router/pull/5583)).** `server.WithRealIP` controls `middleware.RealIP`, which trusts `X-Forwarded-For` and `X-Real-IP`. `cmd/router` enables it only with `server.trust_forwarded_headers`, for a trusted L7 hop in front. Behind an L4 load balancer, a client sets those headers itself.

### 5.5 Flow Control and Eviction in Single-Pool E/P/D

EPP's `FlowController` supports one pool with several roles in `pkg/epp/flowcontrol/controller/internal/processor.go`. `partitionEndpoints` splits pool pods by `llm-d.ai/role` into `prefill`, `decode`, and `interleaved` buckets and excludes `encode`-only pods. With `max-saturation-detector` (`pkg/epp/framework/plugins/flowcontrol/saturationdetector/composite`), operators can attach separate detectors to the `prefill` and `decode` stages. The dispatch loop takes the maximum of the two stage saturations and gates each priority band on that value. The `flowControl` feature gate is off by default.

Each `cmd/router` replica runs its own flow controller. Queues and fairness accounting are per replica, as in every Active-Active EPP deployment (Section 7.4).

#### Phase 2: Admission for Each Worker Call

The engine admits every worker call in `Director.HandleRequest`, as EPP does behind Envoy. `cmd/router` adds no admission logic, which keeps the parity contract of Phase 2. With the `flowControl` gate on, the behavior has these limits. The Envoy topology has the same limits:

- **A `decode` call can wait on prefill.** The gate uses the maximum of both stages for every call. A `decode` call therefore waits while prefill has no room, after `prefill` stored KV for that request.
- **One request enters the queue several times.** Each worker call enters the flow-control queue with a queue TTL of its own. Queue metrics count worker calls and not client requests.
- **A rejection can arrive late.** `render` and `encode` run before the later worker calls, so a `429` at `prefill` or `decode` wastes that work.
- **Encode-only pods do not affect admission.** `partitionEndpoints` excludes `encode`-only pods from both saturation stages. Encode calls therefore wait on prefill and decode saturation, and encode pod load adds no backpressure.

Eviction applies to each worker call. `RequestEvictor` tracks an active call from `PreRequest`. When the engine evicts a call during `prefill`, the session context cancels the call, and `proxy.RoundTripper` returns `429`, which stops the pipeline. When the engine evicts a call during `decode`, the session context resets the upstream stream, so the worker frees KV cache immediately.

#### Phase 4: Run-Ahead Admission Gate

Phase 4 replaces the admission of each worker call with one gate for each client request. The gate balances two costs. An idle phase wastes capacity, and an overloaded phase adds latency.

Phase 4 avoids independent per-stage queuing inside one engine. Gating each call on its own stage still lets a request hold prefill KV cache and later receive a `429` before decode. Per-stage gating or an encode saturation bucket in `FlowController` can still land separately and benefit both Envoy and `cmd/router`.

The design has four parts:

- **One gate at the entrance.** The gate applies to the first worker call of a client request. Later worker calls of that request skip the queue.
- **Admission rule.** Admit a request when prefill has room and `decoding + ahead < decode limit + run-ahead limit`. `decoding` counts the requests in decode. `ahead` counts the requests that passed the gate and did not start decode.
- **Bounded overload.** Decode can exceed its limit by at most the run-ahead limit. Prefill does not stay idle because decode is full.
- **Request scope in process.** `cmd/router` opens one scope for each client request before the first worker call, and it closes the scope when the request ends. The scope carries the admission state, so parallel `encode` calls admit one time. `scope.Close` releases each hold on every exit path, also when a request ends before `decode`. The Envoy topology needs a signed header to carry the same state.

The scope is explicit because the worker calls of one request share no Go context. `encode` runs parallel calls on an `errgroup` context, and SGLang prefill runs on a context that the request does not cancel.

```go
scope := eng.NewRequestScope()            // one for each client request
ctx = engine.WithRequestScope(ctx, scope) // every worker call finds it
defer scope.Close()                       // releases each hold
```

A `Session` with no scope in its context gets a scope of its own, which is the `ext_proc` case.

The run-ahead limit selects a point between two simpler gates. A limit of zero holds one decode slot for each admitted request, which leaves prefill idle when decode is full. A very large limit gates on prefill only, so requests can arrive at a full decode stage. A natural start value is the number of decode slots that become free during one prefill. That number is about `decode limit * prefill time / decode time`.

> [!IMPORTANT]
> Phase 4 changes `pkg/epp/framework/interface/**`. The change is additive: one new optional interface in `pkg/epp/framework/interface/flowcontrol` for a hold on one stage. `DispatchReservationTracker` cannot express that hold, because its contract makes each reservation pool-wide. `concurrency-detector` implements the new interface, and `max-saturation-detector` forwards the hold to its decode-stage detector. Existing plugins compile and run with no change.

Phase 4 has these limits:

- **The count is local to a replica.** N replicas can together run ahead by N times the limit. `flowControl.crossReplica` publishes pool-wide dispatch counts, but no count for one stage. The parallel Active-Active workstream ([RFC #1946](https://github.com/llm-d/llm-d-router/issues/1946)) tracks an optional stage-scoped peer demand interface.
- **Metric-based detectors do not see a hold.** `utilization-detector` reads model server metrics, and those metrics do not include a hold.
- **A cache hit still waits on prefill.** A request that `conditional-decode` serves needs no prefill. The gate cannot know that at the entrance, so the request waits while prefill has no room.
- **Encode-only pods stay outside saturation.** `partitionEndpoints` excludes `encode`-only pods, so encode-bound multimodal traffic gets no encode-stage backpressure.

Section 11 lists the open items for Phase 4.

## 6. End-to-End Request Lifecycle

The diagram below traces a disaggregated request through `cmd/router`. It covers a `conditional-decode` `204` gate miss (`412` when unclaimed), direct prefill and streaming decode calls, and in-flight eviction.

![End-to-end request lifecycle in cmd/router](./images/epp-linked-coordinator-03-request-lifecycle.svg)

## 7. Operational and Runtime Model

### 7.1 Startup, Readiness, and Graceful Shutdown

Coordinator and EPP share one process lifecycle. Coordinator must not serve traffic before EPP finishes its initial endpoint sync. EPP must stay active until Coordinator drains all active requests.

![Startup readiness gating and graceful shutdown order](./images/epp-linked-coordinator-04-shutdown-lifecycle.svg)

- **Readiness (`/readyz`):** `Server.handleReady` in `pkg/coordinator/server/handlers.go` runs optional checks registered via `WithReadinessCheck(engine.Ready)` ([PR #5583](https://github.com/llm-d/llm-d-router/pull/5583)). `/readyz` returns `503 Service Unavailable` when the server drains or when `engine.Ready()` returns an error.
- **Shutdown order on `SIGTERM`:**
  1. Call `srv.StartDrain()` so `/readyz` returns `503` and responses send `Connection: close` or HTTP/2 `GOAWAY`.
  2. Wait for `DrainTimeout`, then run `srv.Shutdown(ShutdownTimeout)`. Kubernetes watches stay active, so requests in the drain window schedule on current endpoints.
  3. Stop the manager and `engine.Start` together. With Kubernetes discovery, the metrics and admin server stops with the manager. With file discovery, the metrics and admin listener stops in this step. `cmd/router` holds no leader lease, so no earlier stop is necessary.
  4. Cancel the engine context. This stops datalayer pollers, cross-replica syncers, flow control, and cleanup goroutines for plugin state.
  5. Flush OpenTelemetry spans.
- **Component failure:** When the manager or `engine.Start` returns an error before `SIGTERM`, `cmd/router` runs the same shutdown order. It then exits with a non-zero code.

### 7.2 Backend Transport and TLS

In remote-gateway mode, `gateway.Client` opens connections to one gateway host. In `cmd/router`, `proxy.RoundTripper` dials ready worker pods directly:

- **HTTP/1.1, `h2c`, and TLS HTTP/2:** `cmd/router` builds the pod transport and passes it to `proxy.Config`, so `pkg/epp/proxy` imports no Coordinator package. `gateway.NewWithRoundTripper` uses `proxy.RoundTripper` directly and adds no `h2c` wrapper. When `backend.scheme` is `http`, `cmd/router` wraps the pod transport with `grpcframe.NewH2CAwareTransport` so `application/grpc` calls use `h2c`. When `backend.scheme` is `https`, `cmd/router` skips that wrapper and relies on `ForceAttemptHTTP2` so gRPC calls negotiate HTTP/2 over TLS (`h2`).
- **Bounded pod transport settings:** The pod transport reads the `backend` block. This block keeps the timeout keys of the Coordinator `gateway` block and adds a global cap on idle connections. Coordinator's remote-gateway defaults (`max_idle_conns_per_host: 100` with `MaxIdleConns` unset) target one gateway host and would allow up to `100 x E` idle HTTP/1.1 sockets per replica. `cmd/router` keeps `max_idle_conns_per_host: 100`, so calls to a busy pod reuse its connections. The global cap is `max_idle_conns` (default `1000`, mapped to `http.Transport.MaxIdleConns`), and `idle_conn_timeout` stays at `90s`. `timeout` (default `60s`) stays the response header timeout. `proxy.RoundTripper` starts that timer at `RoundTrip` entry, so it also covers admission and the flow-control queue wait, as behind Envoy. `cmd/router` rejects a `gateway` block at startup.
- **No retry and no failover:** A dial error fails the worker call with no proxy retry (Section 5.3, step 6). HTTP calls return `502`, and live gRPC calls return trailers-only `UNAVAILABLE` so `pipeline.max_step_reruns` matches Envoy. The worker route in the e2e Envoy manifest has no retry policy either.
- **Optional backend TLS:** The default is plaintext `http` and `h2c`. With `backend.scheme: https`, the settings follow `metrics-data-source`. The proxy does not verify the server certificate by default. A CA bundle path turns verification on, and a client certificate with its key turns mTLS on.

### 7.3 Observability

- **Metrics and admin server:** `cmd/router` owns one metrics and admin server and follows the two paths of the EPP runner. With Kubernetes discovery, it uses the metrics server of its manager, and `MetricsEndpointAuth` turns authentication and authorization on by default. With file discovery, it serves `/metrics` on a plain listener without that filter. The server also serves the handlers from `engine.AdminHandlers()`: `/debug/plugins/state`, `/debug/scheduling/recent` (when configured), and the optional `GET /v1/endpoints`. The pprof handlers are off by default in `cmd/router`, because `PprofHandlers` sets the mutex and block profile rates to 1 for the full process.
- **Metrics:** Coordinator metrics (`llm_d_coordinator`) and EPP metrics (`llm_d_epp`) register into `sigs.k8s.io/controller-runtime/pkg/metrics.Registry`. That server exposes both metric families with zero name collisions. `cmd/router` registers EPP metrics as `cmd/epp` does: configured histogram buckets, the `InferencePool` collector, fairness ID resolution metrics, and build info. The Coordinator metrics server does not start in `cmd/router`. Standalone Coordinator serves `/metrics` without authentication, so existing scrapers for `llm_d_coordinator` need a bearer token (or `MetricsEndpointAuth` off) under Kubernetes discovery.
- **Logging:** Both components share `pkg/common/observability/logging` (`ctrl.Log` with zap). The combined binary initializes logging once at startup.
- **Tracing:** Both components share `pkg/common/observability/tracing`. In linked mode, `engine.Session` and `Director.HandleRequest` (`request_orchestration`) both start spans with `trace.SpanKindInternal` instead of `trace.SpanKindServer`. Those spans become children of the Coordinator step span. Standalone `ext_proc` mode keeps `trace.SpanKindServer` for Phase 1 parity.

### 7.4 Replicas, Shared State, and RBAC

- **Active-Active replica model:** `cmd/router` runs EPP in the documented Active-Active mode (`router.epp.haMode: all-active` in the EPP charts). Every replica serves traffic behind an L4 or L7 load balancer, and leader election is off.
- **Scaling couples both components:** Each `cmd/router` replica adds one Coordinator and one engine. Each engine polls every endpoint for metrics, every 50 ms by default, and runs a flow controller of its own. A deployment that must scale the Coordinator and EPP separately stays on the Envoy topology.
- **Cost of each replica:** For `R` replicas and `E` endpoints, the pool sees `20 x R x E` metric polls each second at the default interval. Track 4 ([#5569](https://github.com/llm-d/llm-d-router/issues/5569)) shards metrics scraping across replicas to move pool scrape load from `O(R x E)` to `O(E)`. For backend traffic, each replica holds up to `min(max_idle_conns, max_idle_conns_per_host x E)` idle HTTP/1.1 sockets and one multiplexed connection per pod over `h2c` or HTTP/2. With the defaults, the socket limit is `1,000` for 10 or more pods, and `100 x E` for a smaller pool. Raise `max_idle_conns` and the pod file-descriptor limit when pools have hundreds of HTTP/1.1 pods. With `kv-events-source`, the pool also sees `R x E` subscriptions, and `p2p-syncer` holds `R x (R - 1)` links. The replicas together queue up to `R` times each flow-control limit. The replica count follows Coordinator load, so size these costs for the peak count.
- **Shared state with no external store:** Cross-replica sync is off by default, as in the EPP charts. For several replicas, `p2p-syncer` with `k8s-peer-discovery` shares in-flight load and approximate prefix state directly between the replicas. `redis-syncer` is the alternative with an external store. Peer discovery needs Kubernetes discovery, because `k8s-peer-discovery` is the only `PeerDiscovery` plugin. With file discovery, `cmd/router` rejects a syncer that needs peers at startup.
- **Requirements of `p2p-syncer`:** The plugin has Alpha stability and needs `AllowExperimentalPlugins`. Each replica listens on one TCP port for peer state, and one replica holds state from at most 64 peers. The link has no encryption and no authentication, so a NetworkPolicy must limit that port to `cmd/router` pods. The `cmd/router` pods must run in the pool namespace, because `k8s-peer-discovery` reads the Pod cache of that namespace. A parallel Active-Active workstream ([RFC #1946](https://github.com/llm-d/llm-d-router/issues/1946)) tracks TLS, wire scaling, metrics, Beta graduation, and unsynced plugins.
- **Revision coordination:** `p2p-syncer` does not support `GetOrSet`, and EPP fails at startup when `disaggregatedset-rollout-screener` requires it. In `cmd/router`, all worker calls of one request reach one engine, so a local decision is sufficient. The proposal adds a parameter to the screener, for example `revisionGating.localCoordination`. With that parameter, the screener keeps revision decisions in its local store while a syncer is active, and `RequiresCoordination` returns false. The `cmd/router` chart sets the parameter. The parameter is not correct for EPP behind Envoy with several replicas, and the plugin README must state that condition.
- **Flow control:** Queues and fairness accounting stay per replica. To bound total dispatch with `concurrency-detector`, use synced in-flight load or a fixed share for each replica.
- **Kubernetes RBAC:** Standalone Coordinator requires no Kubernetes API permissions. With Kubernetes discovery, the combined pod's ServiceAccount needs read access to `Pod`, `InferencePool`, `InferenceObjective`, and `InferenceModelRewrite`. When `MetricsEndpointAuth` stays on, it also needs a `ClusterRole` granting `create` on `tokenreviews` and `subjectaccessreviews`. With file discovery (`dataLayer.discovery.endpoints`), the pod needs no Kubernetes RBAC.

### 7.5 Single-Engine Scope and `3epp` Deployments

`cmd/router` hosts one `engine.Engine` instance per process. That single engine serves one `InferencePool` that holds encode, prefill, and decode pods, through `header-profile-handler`. This layout keeps cross-role plugins such as `disaggregatedset-rollout-screener` in one engine, and it needs no change to the process-global state of EPP.

One pool for all roles is the default Coordinator layout in `docs/coordinator_architecture.md` ([PR #2134](https://github.com/llm-d/llm-d-router/pull/2134)). All pods in that pool serve one homogeneous base model. Each scheduling profile selects one role with a role filter (`encode-filter`, `prefill-filter`, or `decode-filter`). Flow control partitions saturation by role (`partitionEndpoints`). The review bundle records this layout as an accepted exception under the homogeneous pool boundary (`docs/review/rules/settled_architectural_boundaries.md` and `docs/review/decisions/single_pool_multi_role_disaggregation.md`). Distinct base models still use separate `InferencePool`s.

Deployments that need `3epp` (three separate `InferencePool`s for encode, prefill, and decode) continue using standalone `cmd/coordinator`, Envoy, and three standalone `cmd/epp` services.

If future work adds multi-engine support to `cmd/router`, it will require these changes to the process-global state in Section 4.4:

1. Name controllers per pool (`Named(poolName + "-pod")`) and share one `ctrl.Manager` so `controller-runtime` avoids name collisions and duplicate Pod watches.
2. Scope `datalayer.scopeSpecs` to a per-engine `ScopeRegistry` struct.
3. Guard `fwkplugin.Registry` registration with `sync.Once` and pass `PluginState` staleness via `WithStalenessThreshold`.
4. Add an `inference_pool` label to EPP request metrics in `pkg/epp/metrics/llm_d_router_metrics.go`.
5. Give plugin collectors a label for the engine, in the plugin packages that register package-level Prometheus collectors.

## 8. Follow-On In-Process Fast Paths (Phase 3)

After `cmd/router` reaches parity on the `http.RoundTripper` boundary, three optional in-process optimizations (tracked in [#5621](https://github.com/llm-d/llm-d-router/issues/5621)) remove redundant CPU work and keep remote-gateway mode intact:

1. **Share rendered tokens from `render` ([PR #5622](https://github.com/llm-d/llm-d-router/pull/5622)).** Coordinator's `render` step computes `reqCtx.TokenIDs` and `MultimodalEntries` (hashes and placeholder spans). `PromptTokens` and `MultiModalFeature` live in `pkg/common/request`, with type aliases in `pkg/epp/framework/common/request`. The Coordinator attaches an immutable `*reqcommon.PromptTokens` with `WithPreTokenizedPrompt` on `req.Context()`, so `cmd/coordinator` adds no `pkg/epp` or `pkg/kvcache` imports. It caches the full prompt on `pipeline.RequestContext.PreTokenized` for `conditional-decode`, `prefill`, and `decode`, and slices tokens per entry for `encode`. `token-producer` reads `PreTokenizedPromptFromContext(ctx)` before `clientPromptTokenIDs` and backend calls. It wraps the read-only `*PromptTokens` in a per-call `TokenizedRequest` and preserves `CacheSaltFromBody`.
2. **Avoid body copies and duplicate JSON unmarshaling.** The Coordinator installs each call body as segments with `reqcommon.SetSegmentedBody` and keeps the decoded top-level `map[string]any` in `reqCtx.Body`. Large raw fields stay as zero-copy `json.RawMessage` slices. A read-only segment accessor lets `pkg/epp/proxy` pass single-segment bodies with no copy and no duplicate body-budget reservation. That accessor preserves the `bytes.NewReader` HTTP/1.1 combined-write optimization for `cmd/coordinator`. An optional `Session.OnParsedRequest` reuses a shallow-cloned top-level map when `TrustedCaller` is true and a supported built-in JSON parser is active. Passthrough (`steps: []`), custom `Parser` plugins, `ToolCallingTelemetryEnabled`, and plugins that read decoded typed structs (`multimodal`, `outlenbucket`, `forwardtokens`) continue to use `Session.OnRequestBody`.
3. **Deduplicate SSE response-body scanning (strict metric parity).** Default EPP configurations register `ResponseBodyProcessor` plugins, and normal streaming `decode` does not scan SSE in the Coordinator. When Coordinator already parses SSE (`prompt_token_parity` and `force-stream`), share observed `Usage` and mid-stream error status with `engine.Session`. Normal streaming `decode` keeps EPP response observation. That preserves full parity with `cmd/epp` for token metrics, TPOT, OTel usage attributes, fairness policies, and mid-stream error classification. Coordinate with [#4940](https://github.com/llm-d/llm-d-router/issues/4940) to remove per-stream `responseBodyQueue` goroutines for end-of-stream plugins.

## 9. Packaging and Configuration (`cmd/router`)

**Decision:** Package linked mode as a new **`cmd/router`** binary (Option B).

- `cmd/coordinator` stays slim and needs no Kubernetes API access, for remote-gateway and `3epp` deployments.
- `cmd/epp` stays focused on the Envoy `ext_proc` gRPC server.
- `cmd/router` links `pkg/coordinator`, `pkg/epp/proxy`, and one `pkg/epp/engine` instance behind one unified YAML configuration file.
- A new chart deploys `cmd/router` as one release. No chart in `config/charts` deploys the Coordinator.

Example `cmd/router` configuration layout:

```yaml
server:
  listen_addr: ":8080"
  metrics_port: 9090 # the metrics and admin server of cmd/router
  metrics_endpoint_auth: true # applies with Kubernetes discovery
  enable_pprof: false
  trust_forwarded_headers: false # true only behind a trusted L7 hop
  drain_timeout: 15s
  shutdown_timeout: 25s

backend: # transport to worker pods. cmd/router rejects a gateway block.
  scheme: http # or https
  timeout: 60s # response header timeout, from RoundTrip entry
  max_idle_conns: 1000 # global idle HTTP/1.1 socket cap across all pods
  max_idle_conns_per_host: 100 # per worker pod
  idle_conn_timeout: 90s
  insecure_skip_verify: true
  ca_cert_path: ""
  client_cert_path: ""
  client_key_path: ""

pipeline:
  kv_connector: kv-nixl
  steps:
    - type: replace-media-urls # required before render for requests that can carry media
    - type: render
      params:
        address: http://vllm-render.default.svc:8000 # external render Service on main; Loopback sidecar replaces it under PR #3992
    - type: conditional-decode
    - type: encode
    - type: prefill
    - type: decode

epp: # maps YAML keys onto engine.Config
  pool_namespace: default
  pool_name: vllm-pool
  config_file: /etc/llm-d/epp-config.yaml # EndpointPickerConfig
  allow_experimental_plugins: true # the E/P/D plugins have Alpha stability
  # request_body_memory_limit: "256Mi" # optional quantity string or byte count; unset uses GOMEMLIMIT/16 or 256 MiB
```

The `server` block holds the settings of the binary, and the `backend` block holds the pod transport. The `epp` block maps YAML keys onto `engine.Config` fields (Section 5.1). Size keys such as `epp.request_body_memory_limit` accept a Kubernetes resource quantity string (such as `"256Mi"`) or a plain byte count. `cmd/router` parses those values with `resource.ParseQuantity` into `engine.Config.RequestBodyMemoryLimit` (`int64`), matching `cmd/epp` `--request-body-memory-limit`. `cmd/router` starts from `engine.DefaultConfig()`, so omitting `epp.request_body_memory_limit` or leaving it empty maps to `engine.DefaultRequestBodyMemoryLimit()` (`GOMEMLIMIT/16` or `256 MiB`). By contrast, `server.max_request_body_size` keeps Coordinator's integer megabytes unit (default `64`, meaning `64 MiB`). The example E/P/D layout needs `allow_experimental_plugins`, because `disaggregatedset-rollout-screener`, `header-profile-handler`, and `p2p-syncer` have Alpha stability.

The HTTP `render` step calls `params.address` directly through its own `http.Client`, not through `gateway.Client`. On `upstream/main`, that address targets a separate render Service (such as `vllm-render`). Under the tokenize-once north star ([PR #3992](https://github.com/llm-d/llm-d-router/pull/3992)), a pod-local Rust frontend sidecar (`vllm-rs` or `sgl-router`) in `Loopback` mode replaces that Service inside the `cmd/router` pod. That layout keeps one deployment per pool.

The default body limits differ on `upstream/main`: `64 MiB` (`BytesPerMB = 1024 * 1024`) in the Coordinator and `32 MiB` in EPP. EPP also enforces a shared body memory budget (`RequestBodyMemoryLimit`, default `GOMEMLIMIT/16` or `256 MiB`) and rejects any per-request cap above that budget. `cmd/router` uses one default for both layers:

- When `server.max_request_body_size` stays unset, `cmd/router` clamps the default for both layers to `min(64 MiB, RequestBodyMemoryLimit/2)`. Small pods under `1 GiB` then start cleanly.
- When an operator sets `server.max_request_body_size`, the Coordinator applies it to every client body. `replace-media-urls` can then inline media, so a worker call can be larger than the client body. A value below the default therefore leaves the engine limit at the default, and a value above the default raises it.
- When an operator sets `server.max_request_body_size` above `RequestBodyMemoryLimit`, startup validation fails. The operator then raises pod memory (`GOMEMLIMIT`) or sets `epp.request_body_memory_limit`.

In Phase 2, a pipeline body stays in memory twice only until the engine returns its decision. That period includes the flow-control queue wait. The proxy then sends the Coordinator segments and releases the engine copy with its reservation (Section 5.3, step 4). Size pod memory for twice the peak body bytes of calls in admission, and allocate at least `2 GiB` to keep the full `64 MiB` default. Phase 3 removes the duplicate copy.

The same `cmd/router` binary supports three single-pool deployment modes through `pipeline`:

| Mode | `pipeline.steps` | `kv_connector` | Behavior |
|---|---|---|---|
| **Disaggregated E/P/D** | `[replace-media-urls, render, conditional-decode, encode, prefill, decode]` | `kv-nixl`, `kv-sglang`, `kv-offloading`, or `kv-shared-storage` | Each phase call routes through `header-profile-handler`. The engine admits each call. |
| **Non-disaggregated + tokenize once** | `[render, decode]` (optional `replace-media-urls`) | `kv-none` | `decode` sends the request to a worker with `do_remote_prefill: false`. It can send the rendered token IDs. |
| **Non-disaggregated pure proxy** | `[]` | omitted | All non-probe traffic flows through `passthroughHandler` to `proxy.RoundTripper` and `engine.Session`. The engine removes router-owned fields from client bodies. |

### Alternatives Considered

| Alternative | Description | Why not selected |
|---|---|---|
| **One-release chart** | One chart deploys the Coordinator, an Envoy sidecar, and EPP. No Go code changes. | Removes the install work only. Envoy stays at runtime with its configuration, its `ext_proc` failure modes, and its upgrades. Worker calls still cross Envoy and `ext_proc`. The shared secret and the external store for several replicas also stay. |
| **`ext_proc` client in the Coordinator** | The Coordinator calls EPP over `ext_proc` and dials the worker pod. | Removes Envoy but keeps two deployments, the `ext_proc` protocol, and the shared secret. The Coordinator must also implement the Envoy side of `ext_proc`. |
| **In-process `ext_proc` loopback** | `cmd/router` links `pkg/epp/handlers` and calls `StreamingServer.Process` with an in-memory stream. No refactor of EPP. | Reaches one binary early with the same handler code and no shared secret (`trustCaller` policy). It keeps Envoy types, the `ext_proc` message order, and `62 KB` chunks on every worker call. It also needs an adapter that plays the Envoy side, which Phase 1 later discards. Phases 3 and 4 need the engine API in any case. |
| **Option A: Mode on `cmd/coordinator`** | Embed EPP into `cmd/coordinator` behind `gateway.mode: embedded`. | Adds Kubernetes controllers, CEL, ZMQ, and Redis dependencies and Kubernetes RBAC to the slim Coordinator binary. |
| **Option C: Frontend on `cmd/epp`** | Embed Coordinator into `cmd/epp` behind `--mode=proxy`. | Creates an awkward CLI surface because EPP flags target `ext_proc` gRPC ports rather than HTTP/gRPC ingress. |

The one-release chart is the baseline alternative, because it needs the least work. It is a valid first step for operators that keep Envoy. It does not reach the goal of one component. The in-process loopback is the closest alternative. It stays an option to ship `cmd/router` early if Phase 1 takes too long.

## 10. Phased Migration Plan and Verification

### Phase 1: Extract `pkg/epp/engine` (Complete in [#5196](https://github.com/llm-d/llm-d-router/issues/5196))

All 17 steps in [#5196](https://github.com/llm-d/llm-d-router/issues/5196) merged on `upstream/main` with no behavior change in `cmd/epp`:

1. Moved `ParserRegistry` to `pkg/epp/requestcontrol/parsing` ([PR #5362](https://github.com/llm-d/llm-d-router/pull/5362)), transport-neutral `RequestContext` to `pkg/epp/requestcontrol` ([PR #5562](https://github.com/llm-d/llm-d-router/pull/5562)), and `controller_config.go` and `controller_manager.go` to `pkg/epp/controller` ([PR #5563](https://github.com/llm-d/llm-d-router/pull/5563)).
2. Reused `errcommon.FormatError` ([PR #5202](https://github.com/llm-d/llm-d-router/pull/5202)) inside `engine.Session` so `pkg/common/error` stays free of `envoyproxy/go-control-plane`.
3. Extracted `engine.Engine` and `engine.Session` from `cmd/epp/runner` and `pkg/epp/handlers` ([PR #5577](https://github.com/llm-d/llm-d-router/pull/5577), [PR #5582](https://github.com/llm-d/llm-d-router/pull/5582), [PR #5595](https://github.com/llm-d/llm-d-router/pull/5595), [PR #5602](https://github.com/llm-d/llm-d-router/pull/5602), [PR #5608](https://github.com/llm-d/llm-d-router/pull/5608), [PR #5609](https://github.com/llm-d/llm-d-router/pull/5609), [PR #5610](https://github.com/llm-d/llm-d-router/pull/5610)). The manager, leader lease, health server, and `serveWithDrain` stay in `cmd/epp`.
4. Rewrote `pkg/epp/handlers.StreamingServer` as a thin `ext_proc` adapter over `engine.Session` ([PR #5588](https://github.com/llm-d/llm-d-router/pull/5588), [PR #5589](https://github.com/llm-d/llm-d-router/pull/5589), [PR #5611](https://github.com/llm-d/llm-d-router/pull/5611)).
5. **Verification:** `TestEnvoyDependencyBoundary` and `TestEngineTransportNeutralDependencies` enforce the boundary (5 Envoy-dependent packages remain, all in the `ext_proc` transport). Unit, hermetic integration, e2e suites, and handler benchmarks (`BenchmarkProcessInFlightRetainedHeap`, `BenchmarkHandleResponseBody`) show no regression.

### Phase 2: Add `pkg/epp/proxy` and `cmd/router` (Tracked in [#5559](https://github.com/llm-d/llm-d-router/issues/5559))

1. Implement `pkg/epp/proxy.RoundTripper` and `eppResponseBody` (done in [PR #5657](https://github.com/llm-d/llm-d-router/pull/5657)). Run these unit tests with the race detector:
   - Local replies over HTTP and trailers-only gRPC: `GET /v1/models`, conditional decode `204` (gate miss) and `412` (unclaimed) over HTTP with separate gRPC `FAILED_PRECONDITION` checks, `429`, and `503`/`UNAVAILABLE`.
   - Header conversion, header mutations, chunk-boundary rewrites, the three body modes, and dial errors.
   - `SkipResponseProcessing` session lifetime until `io.EOF` or body close when eviction is enabled (preserving `io.ReadWriteCloser` for WebSocket `101` upgrades), gRPC trailers, client disconnect cleanup, and caller trust for signed and unsigned calls.
   - Eviction before and after response headers.
   - Upload body memory reservation tied to `outReq.Body.Close()` over HTTP/2, with no body reservation held on a long decode stream.
   - A JSON call over HTTP/2 that closes before `io.EOF` and still counts as complete.
   - The response header timer with a call that waits in the flow-control queue.
2. Add `gateway.NewWithRoundTripper` to `pkg/coordinator/gateway` (done in [PR #5581](https://github.com/llm-d/llm-d-router/pull/5581)) and `kv-none` to `pkg/coordinator/connectors/kv` (done in [PR #5575](https://github.com/llm-d/llm-d-router/pull/5575)). Add the `steps: []` passthrough mode, path canonicalization in `passthroughHandler`, the `RealIP` option, and `WithReadinessCheck` to `pkg/coordinator/server` (done in [PR #5583](https://github.com/llm-d/llm-d-router/pull/5583)).
3. Add the local coordination parameter to `disaggregatedset-rollout-screener` (done in [PR #5584](https://github.com/llm-d/llm-d-router/pull/5584)).
4. Build `cmd/router` and its container image. Wire one engine with `trace.SpanKindInternal` on `Session` and `Director` (Section 7.3), and register EPP metrics (configured histogram buckets, `InferencePool` collector, fairness ID resolution metrics, and build info). Build the controller manager with CRD reconciler selection by discovery type and the `PopulateNonLeaderDatastore` feature gate. Wire the metrics and admin server, `/readyz`, and the graceful shutdown drain order.
5. Add a chart for `cmd/router`. The chart covers the three deployment modes, the `p2p-syncer` values with a NetworkPolicy, and the local coordination parameter.
6. **Verification:** Run the Coordinator e2e suite (`test/coordinator/e2e/coordinator`) against `cmd/router` with no gateway. The suite selects its topology with `E2E_GATEWAY`, and `cmd/router` becomes a third value next to `envoy` and `agentgateway`. The same suite on the Envoy topology is the parity reference. Add cases for tokenize-once (`[render, decode]` with `kv-none`), pure passthrough (`steps: []`), and `pipeline.max_step_reruns > 0`. Compare p50 and p99 TTFT and ITL with the Envoy topology as a no-regression check.
7. **Verification (replicas and cost):** Add a case with two replicas, `p2p-syncer`, `localCoordination`, the `flowControl` gate, and a rolling restart. Parity holds against an all-active Envoy deployment with the same replica count. Add a benchmark with large multimodal bodies (`1 MiB`, `16 MiB`, and `64 MiB`) on both topologies. Report TTFT, CPU, and allocations for each request.

Parity in Phase 2 has four known exceptions:

- **HTTP dial failure:** The Coordinator answers `502`, whereas Envoy answers a failed connection itself. Live gRPC dial errors return trailers-only `UNAVAILABLE`, matching Envoy and `pipeline.max_step_reruns`.
- **Dynamic metadata:** `cmd/router` has no consumer for dynamic metadata, so `request-attribute-reporter` has no effect.
- **Gateway observability:** Envoy access logs and Envoy metrics do not exist. The Coordinator and EPP metrics and traces cover the request.
- **Caller trust and routing proofs:** The engine trusts every in-process pipeline call (including `StreamGRPCUnsigned`) via the process token, and it verifies neither `x-llm-d-trusted-caller-auth` nor `x-llm-d-trusted-routing-auth` HMAC signatures. `TrustedCaller` preserves both router-owned body fields and forwarded routing headers such as `x-llm-d-disagg-revision`, while passthrough calls stay untrusted.

### Phase 3: Optional In-Process Fast Paths (Tracked in [#5621](https://github.com/llm-d/llm-d-router/issues/5621))

1. Add context-carried `*reqcommon.PromptTokens` sharing between Coordinator `render` and EPP `token-producer` ([PR #5622](https://github.com/llm-d/llm-d-router/pull/5622)).
2. Add the zero-copy body segment accessor and optional parsed-payload reuse (`Session.OnParsedRequest`) with fallback to `Session.OnRequestBody`.
3. Deduplicate SSE response-body scanning in `prompt_token_parity` and `force-stream` modes while keeping full EPP parity on normal streaming `decode`. Coordinate with [#4940](https://github.com/llm-d/llm-d-router/issues/4940) for end-of-stream plugins.

### Phase 4: Run-Ahead Admission Gate

1. Close the open items in Section 11, and write the detail design for the gate.
2. Add the optional interface for a hold on one stage to `pkg/epp/framework/interface/flowcontrol`.
3. Implement the interface in `concurrency-detector`, and forward the hold in `max-saturation-detector`.
4. Add the request scope to `pkg/epp/engine`. Open and close it for each client request in `cmd/router`.
5. **Verification:** Test the admission rule and the release of each hold on every exit path. Measure TTFT and throughput with a saturated prefill stage and with a saturated decode stage, against Phase 2.

Phases 3 and 4 do not depend on each other.

## 11. Design Decisions and Open Items

### Resolved Decisions

1. **Primary driver:** Build `cmd/router` for operational simplicity and fewer hops. Large multimodal requests cross multiple hops in the three-component topology, which can increase TTFT.
2. **Binary packaging:** Ship linked mode as a new `cmd/router` binary (Option B). Keep `cmd/coordinator` and `cmd/epp` intact.
3. **Engine cardinality:** Run one `engine.Engine` per `cmd/router` process for single-pool deployments. Keep `3epp` on standalone `cmd/coordinator`, Envoy, and three `cmd/epp` services.
4. **Pool model:** Serve all roles of one homogeneous base model from one `InferencePool`, and distinguish the roles by the `llm-d.ai/role` pod label.
5. **Parity in Phase 2:** Keep the admission of each worker call, as in the Envoy topology. The Coordinator e2e suite on both topologies verifies parity.
6. **Admission gate in Phase 4:** Use one gate at the entrance with a run-ahead limit. Do not hold a decode slot from admission, because that gate leaves prefill idle.
7. **No connect failover:** `proxy.RoundTripper` dials the first endpoint and never retries. HTTP dial errors return `502`, and live gRPC dial errors return trailers-only `UNAVAILABLE`.
8. **Caller trust:** The adapter states caller trust for every in-process pipeline call (including `StreamGRPCUnsigned`), so `cmd/router` needs no shared secret for body fields or forwarded routing headers. The engine sanitizes passthrough bodies and routing headers.
9. **Replica model:** Run EPP in the documented Active-Active mode. Share replica state through `p2p-syncer`, and keep revision decisions local to each engine.
10. **Non-disaggregated support:** Support and chart `cmd/router` as a single-pool router with no Envoy. Cover tokenize-once (`[render, decode]` with `kv-none`) and pure passthrough (`steps: []`).
11. **External gateway features:** Keep multi-pool `HTTPRoute`, authentication, and WAF in an external ingress LB or Gateway.
12. **Operations defaults:** Follow the EPP defaults for the metrics and admin server, keep the `60s` response header timeout, and cap idle pod sockets (`max_idle_conns: 1000`, `max_idle_conns_per_host: 100`). Backend TLS follows `metrics-data-source`, and cross-replica sync is opt-in.
13. **Lifecycle ownership:** The binary owns the controller manager, the leader lease, and all listeners. The engine registers into that manager and returns its admin handlers.
14. **Session contract:** One goroutine at a time calls a `Session`. The engine signals eviction through the session context, and it builds the eviction reply.
15. **Body lifetime:** An adapter releases the buffered body and its reservation once the upstream has the request body. A response stream holds no body charge.
16. **Response header timeout:** One timer runs from `RoundTrip` entry to the response headers. It covers admission, the queue wait, the dial, and the pod, as behind Envoy.
17. **Configuration blocks:** `server` holds the settings of the binary, and `backend` holds the pod transport. `epp` maps YAML keys onto `engine.Config` and parses byte-size strings with `resource.ParseQuantity`.
18. **Response contract:** The engine returns the body mode, and `OnResponseBodyChunk(nil, true)` is the only end-of-response signal.

### Open Items

All open items belong to Phase 4.

1. **Run-ahead limit:** Which setting carries the limit, and what is its default? A fixed count is simple. A value derived from the decode limit follows the pool size.
2. **Entrance position:** The design assumes that the entrance is the first worker call of a client request. Should the gate run before `render`, so a rejection costs no render work? The gate must run after `async-broker`, which sets the objective and fairness headers.
3. **Count across replicas:** Should `flowControl.crossReplica` publish the `ahead` count, or should each replica get a fixed share of the limit?
4. **Detector support:** Should the gate require `concurrency-detector` on the decode stage, because metric-based detectors do not see a hold?
5. **Encode-stage saturation:** Should `FlowController` add an encode saturation stage in `partitionEndpoints` so encode-bound multimodal workloads trigger admission backpressure?
