---
type: Decision
title: "Isolate per-request plugin panics and fail-stop on shared loops"
description: "Named wrappers isolate panics on core scheduling, request-control, eviction-queue, and data-layer hooks, and an ext_proc stream recovery interceptor catches other synchronous stream panics. Other processor-loop flow-control, health-probe, and startup hooks fail-stop so the process exits and restarts cleanly."
tags: ["error-handling-and-boundaries", "unr-06"]
status: stable
verified: { by: "human:ahg-g", at: "2026-12-31T06:35:55Z" }
sources:
  - { id: "pr-6302", resource: "https://github.com/llm-d/llm-d-router/pull/6302", author: "human:ahg-g", last_modified: "2026-12-31T06:35:55Z" }
  - { id: "issue-5567-ic-7881559724", resource: "https://github.com/llm-d/llm-d-router/issues/5567#issuecomment-7881559724", author: "human:ahg-g", last_modified: "2026-12-20T06:01:04Z" }
  - { id: "issue-2105", resource: "https://github.com/llm-d/llm-d-router/issues/2105", author: "human:LukeAVanDrie", last_modified: "2026-07-21T00:25:41Z" }
  - { id: "issue-2098-ic-5032265086", resource: "https://github.com/llm-d/llm-d-router/issues/2098#issuecomment-5032265086", author: "human:shmuelk", last_modified: "2026-07-21T09:21:03Z" }
  - { id: "issue-2098-ic-5028980468", resource: "https://github.com/llm-d/llm-d-router/issues/2098#issuecomment-5028980468", author: "human:LukeAVanDrie", last_modified: "2026-07-21T00:57:58Z" }
---

# Context

How the framework handles a panic in a plugin. A nil dereference or slice bounds fault that nothing recovers in a filter, scorer, data producer, or flow-control policy terminates the EPP process and resets all in-flight requests. (Conflict audit ID: `UNR-06`.)

Related rule: [Unjoined timed-out DataProducer goroutines and buffer lifetimes](../rules/unencoded_runtime_hazards.md#unjoined-timed-out-dataproducer-goroutines-and-buffer-lifetimes).

# Positions considered

- **Position A**: Wrap plugin invocations (or shared background processor goroutines) in `recover()`, increment a `plugin_panics_total` counter labeled by extension point and plugin, and fail only the affected request.[^issue-2105]
- **Position B**: Let panics crash the process so Kubernetes restarts the replica into a clean initial state rather than continuing execution after a panic unwinds locks mid-mutation and leaves shared accounting corrupt, while converting recoverable domain faults into explicit `error` returns.[^issue-2098-ic-5032265086][^issue-2098-ic-5028980468]
- **Position C (Hybrid)**: Isolate panics at per-request and per-endpoint boundaries, and keep shared-loop, control-plane, health-probe, and startup hooks fail-stop.

# Outcome

Position C.[^pr-6302] Named wrappers guard core scheduling, `DataProducer`, request-control, and data-layer extractor hooks. Each wrapper logs the stack trace, records `llm_d_epp_plugin_panics_total` (or the data-layer extract-error counter), and fails the affected request with an internal error. Response observation and cleanup hooks keep the request running. Never skip a deciding plugin, because skipping a filter, screener, or admitter fails open.[^issue-5567-ic-7881559724]

`EvictionQueue` isolates `EvictionFilterPolicy` and `EvictionOrderingPolicy` panics because `RequestEvictor` calls it on the request stream and in `context.AfterFunc`. `EvictN` also calls `PopIfBelow` and `Track` on the processor loop, so the same queue isolation covers those calls. It logs the stack trace, increments `llm_d_epp_plugin_panics_total`, removes the affected entries from the eviction heap, and restores heap order. Those requests stay in flight and are no longer evictable.

On the `ext_proc` gRPC server, `streamRecoveryInterceptor` catches all other synchronous stream panics, including unguarded stream-goroutine calls such as `WithConnection` and `DispatchReservationTracker.ReleaseDispatch`. The interceptor logs the stack trace and returns `codes.Internal` on that stream alone. `StreamingServer.Process` records an internal error before `Session.Close` runs so metrics and spans report failure. Any goroutine spawned to call a plugin must recover its own panics.

Other flow-control hooks on the processor loop stay unguarded and fail-stop. Those hooks include `OrderingPolicy`, `FairnessPolicy`, `SaturationDetector`, `UsageLimitPolicy`, and `BandSelectionPolicy`. `FairnessPolicy.NewState`, health-probe hooks (`Claims`, `CheckReady`, `EndpointsAPIReady`), and startup hooks also stay unguarded and fail-stop. A panic in those hooks exits the process so Kubernetes restarts the replica or fails over the leader lease. That avoids silent stalled dispatch, half-applied state, or a held lease while not ready.

[^pr-6302]: [#6302](https://github.com/llm-d/llm-d-router/pull/6302) (human:ahg-g)

[^issue-5567-ic-7881559724]: [#5567](https://github.com/llm-d/llm-d-router/issues/5567#issuecomment-7881559724) (human:ahg-g)
[^issue-2105]: [#2105](https://github.com/llm-d/llm-d-router/issues/2105) (human:LukeAVanDrie)
[^issue-2098-ic-5032265086]: [#2098](https://github.com/llm-d/llm-d-router/issues/2098#issuecomment-5032265086) (human:shmuelk)
[^issue-2098-ic-5028980468]: [#2098](https://github.com/llm-d/llm-d-router/issues/2098#issuecomment-5028980468) (human:LukeAVanDrie)
