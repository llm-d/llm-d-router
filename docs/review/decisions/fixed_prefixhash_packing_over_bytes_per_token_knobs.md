---
type: Decision
title: "Fixed 4-byte prefixhash packing and vllm tokenizer over configurable bytesPerToken presets"
description: "prefixhash keeps fixed 4-byte block packing without configurable bytesPerToken or language presets; workloads needing accurate non-ASCII prompt lengths use the vllm tokenizer backend."
tags: ["project-direction", "prefix-cache", "tokenization"]
status: stable
sources:
  - { id: "issue-1711-ic-6559181354", resource: "https://github.com/llm-d/llm-d-router/issues/1711#issuecomment-6559181354", author: "human:ahg-g", last_modified: "2026-11-01T14:19:19Z" }
---

# Context

Contributors proposed adding a configurable `bytesPerToken` parameter or language-specific byte-estimator presets to approximate prefix hashing to address multi-byte UTF-8 and CJK prompt workloads.[^issue-1711-ic-6559181354]

# Positions considered

- **Position A**: Expose configurable `bytesPerToken` ratios or language presets on `prefixhash` to adjust block packing for CJK and other multi-byte scripts.[^issue-1711-ic-6559181354]
- **Position B**: Keep fixed 4-byte packing in `prefixhash` and direct workloads sensitive to CJK byte-count estimation to the `vllm` tokenizer backend.[^issue-1711-ic-6559181354]

# Outcome

Position B. Issue #1711 was closed alongside #2329. Because `prefixhash` chains block hashes from block 0 and matches contiguous prefixes, fixed 4-byte packing preserves every complete block hash ahead of an edit even when multi-byte UTF-8 characters cross 4-byte boundaries.[^issue-1711-ic-6559181354] Workloads where `len/4` byte estimation undercounts prompt length for admission or P/D thresholds configure the `vllm` tokenizer backend instead of heuristic byte-estimator knobs.

[^issue-1711-ic-6559181354]: [#1711](https://github.com/llm-d/llm-d-router/issues/1711#issuecomment-6559181354) (human:ahg-g)
