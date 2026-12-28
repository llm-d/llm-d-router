---
type: Open Question
title: "Data-parallel rank space across EPP, sidecar, and vLLM frontends"
description: "How the EPP, disaggregation sidecar, and vLLM Python and Rust frontends agree on whether a data-parallel rank is global or pod-local."
tags: ["project-direction", "open-question", "data-parallel", "vllm"]
status: draft
sources:
  - { id: "pr-4937-r4802124593", resource: "https://github.com/llm-d/llm-d-router/pull/4937#discussion_r4802124593", author: "human:paolo-perrone", last_modified: "2026-12-04T15:50:12Z" }
  - { id: "pr-4937-r4838508914", resource: "https://github.com/llm-d/llm-d-router/pull/4937#discussion_r4838508914", author: "human:paolo-perrone", last_modified: "2026-12-08T09:22:08Z" }
  - { id: "pr-4937-r4987975898", resource: "https://github.com/llm-d/llm-d-router/pull/4937#discussion_r4987975898", author: "human:nilig", last_modified: "2026-12-19T13:05:54Z" }
  - { id: "issue-6027-ic-8075703393", resource: "https://github.com/llm-d/llm-d-router/issues/6027#issuecomment-8075703393", author: "human:LinQi0777", last_modified: "2026-12-25T20:27:33Z" }
---

# Question

How the EPP, the disaggregation sidecar, and vLLM frontends agree on the rank space of a data-parallel rank: global engine rank or pod-local rank.[^pr-4937-r4987975898][^issue-6027-ic-8075703393]

# Context

The EPP rank is global only when `--data-parallel-start-rank-label` is set; otherwise each pod numbers its ranks from `0`, and the EPP does not tell the sidecar which space it used. Under hybrid or external load balancing, the vLLM Python frontend validates `X-data-parallel-rank` against pod-local ranks (`dp_local_size` with `local_engines_only`), while the Rust frontend validates it against global engine ranks.[^pr-4937-r4802124593][^pr-4937-r4838508914] A rank sent in the wrong space either fails with `400` or runs prefill on an engine that decode does not pull from, and decode waits until the KV transfer times out.[^pr-4937-r4802124593][^pr-4937-r4987975898]

Related rule: [Multi-worker DP endpoint keys by host, port, and rank](../rules/unencoded_runtime_hazards.md#multi-worker-dp-endpoint-keys-by-host-port-and-rank).

# Positions

- **Position A**: Configure the outgoing rank-header space on the sidecar with a flag, defaulting to pod-local ranks.[^pr-4937-r4838508914]
- **Position B**: Have the EPP emit an explicit rank-space header or attribute with each rank and refuse pools whose pods carry inconsistent start-rank labels.[^issue-6027-ic-8075703393]
- **Position C**: Document that sidecar rank lookup assumes global ranks.[^pr-4937-r4987975898]

# Resolution criteria

Record a maintainer decision on the tracking issue, move this file from `open_questions/` to `decisions/`, update `type` to `Decision` and `status` to `stable`, add `# Outcome` and `verified`, append an entry to `log.md`, and run `python3 hack/render_playbook.py`.

[^pr-4937-r4802124593]: [#4937](https://github.com/llm-d/llm-d-router/pull/4937#discussion_r4802124593) (human:paolo-perrone)
[^pr-4937-r4838508914]: [#4937](https://github.com/llm-d/llm-d-router/pull/4937#discussion_r4838508914) (human:paolo-perrone)
[^pr-4937-r4987975898]: [#4937](https://github.com/llm-d/llm-d-router/pull/4937#discussion_r4987975898) (human:nilig)
[^issue-6027-ic-8075703393]: [#6027](https://github.com/llm-d/llm-d-router/issues/6027#issuecomment-8075703393) (human:LinQi0777)
