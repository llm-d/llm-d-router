---
type: Open Question
title: "Unify backend engine-type defaults across metrics and priority propagation"
description: "Whether to unify unlabeled and non-vllm/sglang backend engine-type defaults at the pool config level so core-metrics-extractor and priority propagation agree without breaking unlabeled SGLang pools."
tags: ["project-direction", "scheduling", "metrics", "priority"]
status: draft
sources:
  - { id: "pr-5762-rev-6465952573", resource: "https://github.com/llm-d/llm-d-router/pull/5762#pullrequestreview-6465952573", author: "human:LukeAVanDrie", last_modified: "2026-12-22T18:25:46Z" }
---

# Question

Whether to unify backend engine-type defaults at the pool configuration level rather than maintaining conflicting per-plugin fallbacks between `core-metrics-extractor` and `parsers.RewritePriority`.[^pr-5762-rev-6465952573]

# Context

On `main`, `core-metrics-extractor` defaults pods lacking `llm-d.ai/engine-type` to `vllm`, whereas `parsers.RewritePriority` defaults unlabeled pods (and non-`vllm` engine labels) to positive SGLang priority semantics (`isVLLMTarget` negates only when the label is `vllm`).[^pr-5762-rev-6465952573] Switching `RewritePriority` to default unlabeled pods to `vllm` would silently invert priority ordering on existing unlabeled SGLang pools, so PR #5762 retains the current default with a warning while tracking long-term unification under #3030 and #5761.[^pr-5762-rev-6465952573]

# Positions

- **Position A**: Keep the current per-plugin unlabeled defaults (`vllm` in `core-metrics-extractor`, positive SGLang priority with a missing-label warning in `RewritePriority`) in the short term so unlabeled SGLang pools do not flip silently.[^pr-5762-rev-6465952573]
- **Position B**: Unify backend engine-type defaults at the pool config level under #3030 so metrics extraction and priority propagation share one engine resolution contract.[^pr-5762-rev-6465952573]

# Resolution criteria

Settle pool-level engine-type defaulting in #3030 and #5761 (and the priority sign contract for other built-in engine labels), then graduate this file to `decisions/`.

[^pr-5762-rev-6465952573]: [#5762](https://github.com/llm-d/llm-d-router/pull/5762#pullrequestreview-6465952573) (human:LukeAVanDrie)
