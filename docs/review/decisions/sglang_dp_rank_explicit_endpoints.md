---
type: Decision
title: "Explicit per-rank endpoints for SGLang internal DP/DEP disaggregation"
description: "SGLang internal data-parallel ranks are modeled as explicit per-rank endpoints rather than virtual listeners or a prefill-side proxy."
tags: ["project-direction", "data-parallel", "sglang"]
status: stable
sources:
  - { id: "issue-2598-ic-7154288274", resource: "https://github.com/llm-d/llm-d-router/issues/2598#issuecomment-7154288274", author: "human:ahg-g", last_modified: "2026-11-25T05:56:45Z" }
  - { id: "issue-2598-ic-7159975186", resource: "https://github.com/llm-d/llm-d-router/issues/2598#issuecomment-7159975186", author: "human:ahg-g", last_modified: "2026-11-25T10:38:35Z" }
  - { id: "issue-5571-ic-7883164378", resource: "https://github.com/llm-d/llm-d-router/issues/5571#issuecomment-7883164378", author: "human:ahg-g", last_modified: "2026-12-20T08:12:13Z" }
  - { id: "issue-5571-ic-7886482046", resource: "https://github.com/llm-d/llm-d-router/issues/5571#issuecomment-7886482046", author: "human:ahg-g", last_modified: "2026-12-20T12:13:31Z" }
  - { id: "issue-5571-ic-7889941979", resource: "https://github.com/llm-d/llm-d-router/issues/5571#issuecomment-7889941979", author: "human:ahg-g", last_modified: "2026-12-20T16:05:28Z" }
---

# Context

SGLang data-parallel (DP/DEP) deployments expose multiple workers per pod either behind one shared port (Python server) or across port-per-rank listeners (`sglang-server` Rust gRPC/HTTP). Routing disaggregated prefill and decode across ranks requires tracking per-rank metrics, prefix-cache entries, and P/D rank hints without misrouting requests.[^issue-2598-ic-7154288274][^issue-2598-ic-7159975186]

Related rule: [Multi-worker DP endpoint keys by host, port, and rank](../rules/unencoded_runtime_hazards.md#multi-worker-dp-endpoint-keys-by-host-port-and-rank).

# Positions considered

- **Position A**: Introduce virtual listeners or a dedicated prefill-side proxy to multiplex internal SGLang DP/DEP ranks.[^issue-2598-ic-7154288274]
- **Position B**: Model each DP rank as a first-class endpoint in discovery, metrics, prefix-cache indexing, and P/D rank propagation.[^issue-2598-ic-7154288274][^issue-2598-ic-7159975186]

# Outcome

Position B. EPP represents internal DP/DEP ranks as explicit per-rank endpoints (merged across #3817, #3818, #3819, #3820, #3821, and #4533).[^issue-2598-ic-7154288274][^issue-2598-ic-7159975186] For `RankByHeader` endpoints (multiple ranks behind a shared port), `Director.prepareRequest` trims fallback destinations and stamps `x-data-parallel-rank` and, unless the request carries a P/D sidecar prefill or encoder header, `x-override-routed-dp-rank` (read by SGLang's native `/generate`), so a sidecar that copies headers onto the prefill leg cannot send it the decode rank, and the P/D sidecar removes the header once at dispatch from any request with a prefill or encode stage. For `sglang.api.v1` gRPC, which reads only the body, a parser implementing `DataParallelRankRewriter` writes the rank into `routed_dp_rank` under the same sidecar check and keeps `bootstrap_*` and `disagg_prefill_dp_rank` on trusted Coordinator legs,[^issue-5571-ic-7883164378][^issue-5571-ic-7886482046][^issue-5571-ic-7889941979] while port-per-rank endpoints such as Rust `sglang-server` set `RankByHeader` to `false` and keep fallback destinations. For Rust `sglang-server` where rank 0 serves `/metrics` for all local ranks, `core-metrics-extractor` pairs opt-in `filterByRank: true` with a shared rank-0 `metrics-data-source` port, `metrics-data-source` preserves query strings for `/v1/loads?format=prometheus`, and external ingress strips client `disagg_prefill_dp_rank` and internal `x-llm-d-prefiller-data-parallel-rank`.

[^issue-2598-ic-7154288274]: [#2598](https://github.com/llm-d/llm-d-router/issues/2598#issuecomment-7154288274) (human:ahg-g)
[^issue-2598-ic-7159975186]: [#2598](https://github.com/llm-d/llm-d-router/issues/2598#issuecomment-7159975186) (human:ahg-g)
[^issue-5571-ic-7883164378]: [#5571](https://github.com/llm-d/llm-d-router/issues/5571#issuecomment-7883164378) (human:ahg-g)
[^issue-5571-ic-7886482046]: [#5571](https://github.com/llm-d/llm-d-router/issues/5571#issuecomment-7886482046) (human:ahg-g)
[^issue-5571-ic-7889941979]: [#5571](https://github.com/llm-d/llm-d-router/issues/5571#issuecomment-7889941979) (human:ahg-g)
