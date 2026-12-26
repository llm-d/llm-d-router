---
type: Decision
title: "Plugin panics recovered at the call, failing the affected request"
description: "The EPP plugin framework recovers a plugin panic at the call into the plugin, logs it with its stack, counts it in plugin_panics_total, and fails the affected request or cycle without skipping the plugin."
tags: ["error-handling-and-boundaries", "unr-06"]
status: stable
verified: { by: "human:ahg-g", at: "2026-12-20T06:01:04Z" }
sources:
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

# Outcome

Position A.[^issue-5567-ic-7881559724] Recover the panic at the call into the plugin, log it with its stack, increment `plugin_panics_total`, and fail the affected request or cycle visibly. Do not skip or disable the plugin: a request that skips a filter, screener, admitter, or ordering policy fails open. `runRecoveredExtractor` in the data layer is the pattern; scheduling hooks (`Filter`, `Scorer`, `Picker`, and `ProfileHandler` via `guardPlugin` in `pkg/epp/scheduling/plugin_panic.go`) and `DataProducer` (`produce` in `pkg/epp/requestcontrol/plugin_executor.go`) implement this recovery (`#5872`), and any remaining extension points are tracked in [#5567](https://github.com/llm-d/llm-d-router/issues/5567).

[^issue-5567-ic-7881559724]: [#5567](https://github.com/llm-d/llm-d-router/issues/5567#issuecomment-7881559724) (human:ahg-g)
[^issue-2105]: [#2105](https://github.com/llm-d/llm-d-router/issues/2105) (human:LukeAVanDrie)
[^issue-2098-ic-5032265086]: [#2098](https://github.com/llm-d/llm-d-router/issues/2098#issuecomment-5032265086) (human:shmuelk)
[^issue-2098-ic-5028980468]: [#2098](https://github.com/llm-d/llm-d-router/issues/2098#issuecomment-5028980468) (human:LukeAVanDrie)
