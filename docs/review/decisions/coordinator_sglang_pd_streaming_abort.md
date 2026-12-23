---
type: Decision
title: "Coordinator SGLang HTTP /generate P/D scoping, bootstrap_port, and prefill abort telemetry"
description: "Coordinator serves POST /generate only when an HTTP pipeline ends in kv-sglang prefill->decode, resolves bootstrap_port from config/SGLANG_BOOTSTRAP_PORT/8998, and preserves upstream error telemetry when aborting failed decode streams."
tags: ["project-direction", "coordinator", "sglang", "disaggregation"]
status: stable
verified: { by: "human:ahg-g", at: "2026-12-22T09:30:37Z" }
sources:
  - { id: "pr-3511", resource: "https://github.com/llm-d/llm-d-router/pull/3511", author: "human:sagearc", last_modified: "2026-10-19T14:33:13Z" }
  - { id: "pr-3511-r4377231436", resource: "https://github.com/llm-d/llm-d-router/pull/3511#discussion_r4377231436", author: "human:roytman", last_modified: "2026-10-26T12:32:59Z" }
  - { id: "pr-5470-rev-6456970661", resource: "https://github.com/llm-d/llm-d-router/pull/5470#pullrequestreview-6456970661", author: "human:ahg-g", last_modified: "2026-12-22T09:30:37Z" }
---

# Context

PR #3511 (closed without merging on 2026-12-17) raised three unresolved design questions for Coordinator SGLang HTTP P/D support: scoping `/generate` interception without breaking passthrough, `bootstrap_port` configuration across SGLang frontends, and aborting mid-stream decode on prefill failure without `http.ErrAbortHandler` losing upstream error telemetry.[^pr-3511][^pr-3511-r4377231436]

# Positions considered

- **Position A**: Unconditionally intercept `/generate` in Coordinator and abort decode with bare `panic(http.ErrAbortHandler)` on prefill stream errors.[^pr-3511]
- **Position B**: Scope `POST /generate` interception strictly via `SupportsSGLangHTTPGenerate` to HTTP pipelines ending in `kv-sglang` `prefill -> decode` (or active SGLang Loopback), resolve `bootstrap_port` via `pipeline.kv_connector_params.bootstrap_port` -> `SGLANG_BOOTSTRAP_PORT` -> `8998`, and cancel decode via `context.WithCancelCause` carrying `*pipeline.UpstreamError` so `serveDecode` re-panics `http.ErrAbortHandler` when headers are committed while `DecodeStep` returns `context.Cause(ctx)` and prefill logs the stream error.[^pr-3511-r4377231436][^pr-5470-rev-6456970661]

# Outcome

Position B, shipped in merged PR #5470. `SupportsSGLangHTTPGenerate` keeps non-matching pipelines on passthrough, `kv-sglang` resolves `bootstrap_port` with env override and 8998 default, and `PrefillStep` / `DecodeStep` propagate `*pipeline.UpstreamError` across `SGLangHTTPPrefillStream` and `context.WithCancelCause` so `serveInference` records telemetry when prefill aborts decode mid-stream.[^pr-5470-rev-6456970661]

[^pr-3511]: [#3511](https://github.com/llm-d/llm-d-router/pull/3511) (human:sagearc)
[^pr-3511-r4377231436]: [#3511](https://github.com/llm-d/llm-d-router/pull/3511#discussion_r4377231436) (human:roytman)
[^pr-5470-rev-6456970661]: [#5470](https://github.com/llm-d/llm-d-router/pull/5470#pullrequestreview-6456970661) (human:ahg-g)
