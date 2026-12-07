---
type: Decision
title: "Remote buf generation without vendoring upstream engine proto trees"
description: "Upstream vLLM and SGLang protobuf Go bindings are generated via buf against pinned remote git refs, committing only generated .pb.go files rather than vendoring upstream .proto trees."
tags: ["project-direction", "configuration-helm-and-compatibility", "protobuf"]
status: stable
sources:
  - { id: "pr-3903-rev-5766794124", resource: "https://github.com/llm-d/llm-d-router/pull/3903#pullrequestreview-5766794124", author: "human:elevran", last_modified: "2026-11-04T10:27:06Z" }
---

# Context

Integrating upstream SGLang (`sglang.api.v1`, `sglang.json.v1`) and vLLM (`vllm.Inference`, `vllm.Control`) gRPC contracts required a repeatable code-generation policy for third-party protobuf schemas without drifting from upstream or breaking offline Docker and Go module builds.[^pr-3903-rev-5766794124]

Related rule: [Unmerged upstream engine contracts and versioned GIE CRDs](../rules/governance_and_compatibility_policy.md#unmerged-upstream-engine-contracts-and-versioned-gie-crds).

# Positions considered

- **Position A**: Vendor copied upstream `.proto` files in-repo alongside a hardcoded file list, a downloaded `protoc` binary, and a curl sync script.[^pr-3903-rev-5766794124]
- **Position B**: Run `buf generate` against pinned upstream git refs (`VLLM_REF`, `SGLANG_REF`) with directory-level `--path` filters and commit only the generated `.pb.go` files.[^pr-3903-rev-5766794124]

# Outcome

Position B. [Makefile.gen.mk](../../../Makefile.gen.mk) generates Go bindings for upstream `vllm-project/vllm` (`rust/proto`: `inference.proto`, `control.proto`) and `sgl-project/sglang` (`sglang/api/v1`, `sglang/json/v1`) directly from pinned remote git refs via `buf generate`, committing only the resulting `.pb.go` files needed by offline container builds and Go module consumers (#3903, #4007, #4009, #4093, #4596, #4754, #4980).[^pr-3903-rev-5766794124] Only the legacy Python `VllmEngine` `.proto`, which has no authoritative upstream repository to pin, stays vendored.

[^pr-3903-rev-5766794124]: [#3903](https://github.com/llm-d/llm-d-router/pull/3903#pullrequestreview-5766794124) (human:elevran)
