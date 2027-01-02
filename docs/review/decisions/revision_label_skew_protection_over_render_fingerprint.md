---
type: Decision
title: "Orchestrator-stamped revision labels over engine render_fingerprint for Loopback skew protection"
description: "Loopback skew protection drops unmerged engine-side render_fingerprint verification in favor of orchestrator-stamped immutable revision labels screened per request plus prompt_token_mismatch_total metrics."
tags: ["project-direction", "coordinator", "tokenization", "rollout"]
status: stable
verified: { by: "human:roytman", at: "2026-12-18T17:03:37Z" }
sources:
  - { id: "pr-3992-r4980640239", resource: "https://github.com/llm-d/llm-d-router/pull/3992#discussion_r4980640239", author: "human:roytman", last_modified: "2026-12-18T17:03:37Z" }
  - { id: "issue-3984-ic-7802632394", resource: "https://github.com/llm-d/llm-d-router/issues/3984#issuecomment-7802632394", author: "human:ahg-g", last_modified: "2026-12-17T10:15:15Z" }
  - { id: "pr-5464", resource: "https://github.com/llm-d/llm-d-router/pull/5464", author: "human:chalshik", last_modified: "2026-12-22T07:36:25Z" }
---

# Context

`Loopback` (`Coord-Text-Tok`) requires frontend sidecars and backend workers to agree on engine family, engine release, model revision, tokenizer files, chat template, processor config, and `--reasoning-parser`. Early tokenize-once drafts relied on engine-side `x-render-fingerprint` headers, `RENDER_FINGERPRINT_MISMATCH` 409 responses, and a worker digest info metric.[^pr-3992-r4980640239]

# Positions considered

- **Position A**: Enforce skew protection in workers via `x-render-fingerprint` propagation, `RENDER_FINGERPRINT_MISMATCH` checks, and worker digest metrics (`vllm#67653`, `vllm#68940`, `sglang#51315`, `sglang#52594`).[^pr-3992-r4980640239]
- **Position B**: Drop engine-side `render_fingerprint` verification and `x-render-fingerprint` propagation in favor of orchestrator-stamped immutable revision labels (from the shared compatibility tuple) screened per request following `disaggregatedset-rollout-screener`, paired with Coordinator startup checks and runtime `prompt_token_mismatch_total` telemetry.[^pr-3992-r4980640239][^issue-3984-ic-7802632394][^pr-5464]

# Outcome

Position B, merged in PR #3992 (`docs/tokenize-once-at-ingress.md` Section 5.4) and PR #5464 after upstream vLLM (`vllm#67653`, `#74743`) and SGLang (`sglang#51315`, `#52594`) closed engine-side `render_fingerprint` PRs without merging.[^pr-3992-r4980640239][^pr-5464] Reviewers reject new router code assuming worker `render_fingerprint` validation, `x-render-fingerprint` propagation, or digest info metrics, while external text ingress keeps stripping client-supplied JSON `render_fingerprint` and `prompt_render_fingerprint` fields.[^issue-3984-ic-7802632394][^pr-5464]

[^pr-3992-r4980640239]: [#3992](https://github.com/llm-d/llm-d-router/pull/3992#discussion_r4980640239) (human:roytman)
[^issue-3984-ic-7802632394]: [#3984](https://github.com/llm-d/llm-d-router/issues/3984#issuecomment-7802632394) (human:ahg-g)
[^pr-5464]: [#5464](https://github.com/llm-d/llm-d-router/pull/5464) (human:chalshik)
