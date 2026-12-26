---
type: Open Question
title: "Unified white-box TTFT estimator architecture and shared calibration layer"
description: "How prefillSteps (#4298), estimatedTTFT (#5211), push/pull self-calibrating backlog (#5393/#5396), and predicted-latency-producer converge into one shared TTFT estimator framework."
tags: ["project-direction", "scheduling", "latency-prediction"]
status: draft
sources:
  - { id: "issue-5393-ic-7932610405", resource: "https://github.com/llm-d/llm-d-router/issues/5393#issuecomment-7932610405", author: "human:kaushikmitr", last_modified: "2026-12-22T01:09:12Z" }
  - { id: "issue-5393-ic-7943356495", resource: "https://github.com/llm-d/llm-d-router/issues/5393#issuecomment-7943356495", author: "human:kachidoki", last_modified: "2026-12-22T08:29:34Z" }
  - { id: "issue-5393-ic-7952530037", resource: "https://github.com/llm-d/llm-d-router/issues/5393#issuecomment-7952530037", author: "human:kachidoki", last_modified: "2026-12-22T13:22:30Z" }
  - { id: "issue-5771-ic-7965515212", resource: "https://github.com/llm-d/llm-d-router/issues/5771#issuecomment-7965515212", author: "human:sohom-cs", last_modified: "2026-12-22T19:55:27Z" }
---

# Question

Whether the router should converge `prefillSteps` (#4298), `estimatedTTFT` (#5211), self-calibrating ZMQ `LoadStat` (#5393/#5396), and `predicted-latency-producer` onto one shared white-box producer pipeline by composing modular queue and calibration parts, and which queue and calibration parts are adopted (#5771, #5393).[^issue-5393-ic-7932610405][^issue-5771-ic-7965515212]

# Context

Code owner `kaushikmitr` held line-by-line adoption of competing TTFT estimator PRs (#4298, #5396) pending side-by-side comparison over shared workload data without routing selection bias (`doctor ttft` / #5135 scheduling capture, noting that an estimator used for routing reads 20-26% low on selected endpoints).[^issue-5393-ic-7932610405][^issue-5771-ic-7965515212] `load-snapshot-source` (#5397) merged at Alpha as an estimator-agnostic DataLayer push source, while the shared producer design remains open.[^issue-5393-ic-7943356495][^issue-5393-ic-7952530037]

# Positions

- **Position A (Queue model)**: Router-local FCFS remaining-work ledger / slot wait (#5211) vs request-count step model (#4298) vs engine-reported uncached waiting-token/request backlog via pull or ZMQ push (#5393).[^issue-5393-ic-7943356495]
- **Position B (Calibration)**: Online white-box self-calibration from live engine counters and low-queue residuals (feeding linear terms of #4298/#5211) vs offline-profiled multi-knot latency curves with optional learned residual correction (`predicted-latency-producer`).[^issue-5393-ic-7932610405][^issue-5393-ic-7943356495]

# Resolution criteria

Compare the candidate parts on common traces (median/p90 TTFT error, paired cross-endpoint sign accuracy, and SLO headroom error) in #5771 and graduate the settled shared-producer design to `decisions/`.

[^issue-5393-ic-7932610405]: [#5393](https://github.com/llm-d/llm-d-router/issues/5393#issuecomment-7932610405) (human:kaushikmitr)
[^issue-5393-ic-7943356495]: [#5393](https://github.com/llm-d/llm-d-router/issues/5393#issuecomment-7943356495) (human:kachidoki)
[^issue-5393-ic-7952530037]: [#5393](https://github.com/llm-d/llm-d-router/issues/5393#issuecomment-7952530037) (human:kachidoki)
[^issue-5771-ic-7965515212]: [#5771](https://github.com/llm-d/llm-d-router/issues/5771#issuecomment-7965515212) (human:sohom-cs)
