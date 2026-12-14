---
type: Decision
title: "vLLM Coord-Text-Tok Loopback frontend over dropped StageRPC UDS path"
description: "vLLM Coord-Text-Tok integration targets the pod-local Loopback frontend (GrpcLlm) rather than StageRPC UDS (vllm.Render/DerenderStream), while pre-tokenized Coord-Tok-Tok gRPC calls bypass the frontend sidecar."
tags: ["project-direction", "coordinator", "vllm"]
status: stable
sources:
  - { id: "issue-4111-ic-7458981709", resource: "https://github.com/llm-d/llm-d-router/issues/4111#issuecomment-7458981709", author: "human:ahg-g", last_modified: "2026-12-06T14:25:34Z" }
  - { id: "pr-4347-r4767381261", resource: "https://github.com/llm-d/llm-d-router/pull/4347#discussion_r4767381261", author: "human:ahg-g", last_modified: "2026-12-02T09:28:26Z" }
---

# Context

Coordinator tokenize-once integration with vLLM evaluated two protocol modes for `Coord-Text-Tok` (`StageRPC` over UDS `vllm.Render`/`DerenderStream` versus a pod-local `Loopback` `GrpcLlm` frontend) and the routing boundary for pre-tokenized `vllm.Inference` gRPC callers (`Coord-Tok-Tok`).[^issue-4111-ic-7458981709][^pr-4347-r4767381261]

# Positions considered

- **Position A**: Implement `StageRPC` clients calling UDS `vllm.Render` and `DerenderStream`, and proxy `vllm.Inference/Generate` and `GenerateStream` through `frontend-grpc.sock`.[^issue-4111-ic-7458981709][^pr-4347-r4767381261]
- **Position B**: Target vLLM `Loopback` mode (`GrpcLlm`) for `Coord-Text-Tok` and route pre-tokenized `vllm.Inference` gRPC calls (`Coord-Tok-Tok`) directly through the Coordinator pipeline without a frontend sidecar hop.[^issue-4111-ic-7458981709][^pr-4347-r4767381261]

# Outcome

Position B. Issue #4111 was closed as `not_planned` in alignment with upstream vLLM closing `vllm-project/vllm#65503`, `#67652`, `#68943` and removing `vllm.Render` in `vllm-project/vllm#71801`.[^issue-4111-ic-7458981709] vLLM `Coord-Text-Tok` work targets `Loopback` mode (`GrpcLlm`, tracked in #3617, PR #4347, and #4838). Pre-tokenized `vllm.Inference/Generate` and `GenerateStream` calls (`Coord-Tok-Tok`) bypass `frontend-grpc.sock` and enter the direct Coordinator pipeline (#4830).[^pr-4347-r4767381261]

[^issue-4111-ic-7458981709]: [#4111](https://github.com/llm-d/llm-d-router/issues/4111#issuecomment-7458981709) (human:ahg-g)
[^pr-4347-r4767381261]: [#4347](https://github.com/llm-d/llm-d-router/pull/4347#discussion_r4767381261) (human:ahg-g)
