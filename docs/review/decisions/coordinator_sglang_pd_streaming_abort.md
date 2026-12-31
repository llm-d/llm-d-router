---
type: Decision
title: "SGLang HTTP /generate routing, bootstrap port, and decode aborts"
description: "Coordinator cancels decode on SGLang prefill failure. The direct HTTP handler counts an abort after response commitment as an internal error."
tags: ["project-direction", "coordinator", "sglang", "disaggregation"]
status: stable
verified: { by: "human:ahg-g", at: "2026-12-22T09:30:37Z" }
sources:
  - { id: "pr-3511", resource: "https://github.com/llm-d/llm-d-router/pull/3511", author: "human:sagearc", last_modified: "2026-10-19T14:33:13Z" }
  - { id: "pr-3511-r4377231436", resource: "https://github.com/llm-d/llm-d-router/pull/3511#discussion_r4377231436", author: "human:roytman", last_modified: "2026-10-26T12:32:59Z" }
  - { id: "pr-5470-rev-6456970661", resource: "https://github.com/llm-d/llm-d-router/pull/5470#pullrequestreview-6456970661", author: "human:ahg-g", last_modified: "2026-12-22T09:30:37Z" }
  - { id: "pr-5470-r5017186880", resource: "https://github.com/llm-d/llm-d-router/pull/5470#discussion_r5017186880", author: "human:notpad", last_modified: "2026-12-22T12:36:02Z" }
---

# Context

SGLang workers expose `/generate` directly, so intercepting every request would break passthrough. Prefill can fail after decode starts streaming, when Coordinator can no longer change the HTTP status.[^pr-3511][^pr-3511-r4377231436]

# Positions considered

- **Position A**: Unconditionally intercept `/generate` in Coordinator and abort decode with bare `panic(http.ErrAbortHandler)` on prefill stream errors.[^pr-3511]
- **Position B**: Check the resolved pipeline before registering `POST /generate`. Log prefill stream failures and cancel decode with a `*pipeline.UpstreamError` as the cause.[^pr-5470-r5017186880][^pr-5470-rev-6456970661]

# Outcome

Position B. [Coordinator registers the route](../../../pkg/coordinator/server/server.go#L380-L382) for compatible HTTP pipelines ending in `kv-sglang` prefill and decode, or for SGLang Loopback. Other pipelines keep passthrough.[^pr-5470-r5017186880] The [bootstrap port](../../coordinator_architecture.md#connector-selection) comes from `pipeline.kv_connector_params.bootstrap_port`, then `SGLANG_BOOTSTRAP_PORT`, then `8998`.

[Prefill logs the stream error](../../../pkg/coordinator/steps/prefill.go#L351-L363) and signals decode. The direct HTTP path has two outcomes:

- If `serveDecode` returns normally with `out.Cancelled` and the client request remains active, [DecodeStep returns the prefill cause](../../../pkg/coordinator/steps/decode.go#L229-L231) via `context.Cause(ctx)`.
- If the proxy aborts a committed response because prefill failed, [serveDecode re-panics](../../../pkg/coordinator/steps/decode_proxy.go#L225-L239) with `http.ErrAbortHandler`. This bypasses the cancellation return. The [pipeline](../../../pkg/coordinator/pipeline/pipeline.go#L370-L377) and [direct HTTP handler](../../../pkg/coordinator/server/handlers.go#L86-L100) count the step and request errors as `internal`.

[^pr-3511]: [#3511](https://github.com/llm-d/llm-d-router/pull/3511) (human:sagearc)
[^pr-3511-r4377231436]: [#3511](https://github.com/llm-d/llm-d-router/pull/3511#discussion_r4377231436) (human:roytman)
[^pr-5470-rev-6456970661]: [#5470](https://github.com/llm-d/llm-d-router/pull/5470#pullrequestreview-6456970661) (human:ahg-g)
[^pr-5470-r5017186880]: [#5470](https://github.com/llm-d/llm-d-router/pull/5470#discussion_r5017186880) (human:notpad)
