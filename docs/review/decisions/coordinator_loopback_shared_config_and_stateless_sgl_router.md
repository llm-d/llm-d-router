---
type: Decision
title: "Shared opt-in server.loopback config and stateless sgl-router callback contract"
description: "Coordinator Loopback defaults to off behind a shared engine-neutral server.loopback full-address block across SGLang (sidecar) and vLLM (grpc), keeps recognized media on the direct pipeline, and narrows /server_info to incremental_streaming_output."
tags: ["project-direction", "coordinator", "sglang", "vllm"]
status: stable
verified: { by: "human:ahg-g", at: "2026-12-18T07:29:07Z" }
sources:
  - { id: "issue-4828-ic-7488601113", resource: "https://github.com/llm-d/llm-d-router/issues/4828#issuecomment-7488601113", author: "human:ahg-g", last_modified: "2026-12-07T16:25:17Z" }
  - { id: "issue-4828-ic-7519155103", resource: "https://github.com/llm-d/llm-d-router/issues/4828#issuecomment-7519155103", author: "human:ahg-g", last_modified: "2026-12-08T13:54:24Z" }
  - { id: "pr-4347-r4934999491", resource: "https://github.com/llm-d/llm-d-router/pull/4347#discussion_r4934999491", author: "human:ahg-g", last_modified: "2026-12-15T22:11:38Z" }
  - { id: "pr-5106-r4916256110", resource: "https://github.com/llm-d/llm-d-router/pull/5106#discussion_r4916256110", author: "human:ahg-g", last_modified: "2026-12-14T16:21:07Z" }
  - { id: "pr-5106-r4964995811", resource: "https://github.com/llm-d/llm-d-router/pull/5106#discussion_r4964995811", author: "human:sagearc", last_modified: "2026-12-18T00:02:43Z" }
  - { id: "pr-5106-r4974033683", resource: "https://github.com/llm-d/llm-d-router/pull/5106#discussion_r4974033683", author: "human:ahg-g", last_modified: "2026-12-18T07:29:07Z" }
  - { id: "pr-5039-rev-6479313873", resource: "https://github.com/llm-d/llm-d-router/pull/5039#pullrequestreview-6479313873", author: "human:ahg-g", last_modified: "2026-12-23T12:37:40Z" }
---

# Context

Milestone 0 of vLLM (#4347, merged 2026-12-16) and SGLang (#4828, #5106, merged 2026-12-22) Loopback modes plus Kubernetes native sidecar Helm support (#5039, merged 2026-12-23) needed a unified Coordinator config surface, safe defaults, media SSRF boundary preservation, and a minimal stateless callback contract for `sgl-router`.[^issue-4828-ic-7488601113][^issue-4828-ic-7519155103]

# Positions considered

- **Position A**: Add engine-specific flags or ports (`VLLMFrontend`, `sgl_router_port` defaulting on), have Coordinator launch `sgl-router`, mirror full worker `/server_info` and `/model_info`, or forward SGLang media chat directly to `sgl-router`.[^issue-4828-ic-7519155103][^pr-5106-r4964995811]
- **Position B**: Use a shared, opt-in `server.loopback` block (`engine`, `frontend_addr`, `callback_addr`) defaulting to empty (off), validated all-empty or all-set with `127.0.0.1` binding (`vllm` requires `pipeline.worker_protocol: grpc`; `sglang` uses `http`), run the frontend as a separate pod sidecar rather than Coordinator-launched (#5039), keep recognized media requests on the direct pipeline until `#3988` URL inlining lands, and narrow callback `/server_info` to `incremental_streaming_output` and `/model_info` to `served_model_name`.[^issue-4828-ic-7488601113][^issue-4828-ic-7519155103][^pr-4347-r4934999491][^pr-5106-r4916256110][^pr-5106-r4964995811][^pr-5106-r4974033683][^pr-5039-rev-6479313873]

# Outcome

Position B. Loopback defaults to off so existing deployments do not divert text traffic, `sgl-router` runs as a pod sidecar alongside Coordinator rather than as a Coordinator-launched child process, and both engines keep recognized media requests on the direct pipeline so `replace-media-urls` SSRF validation and download limits are not bypassed.[^pr-5106-r4974033683][^pr-5039-rev-6479313873] SGLang Loopback projects only `incremental_streaming_output` on `/server_info` (required by `sgl-router` `--strict-openai-lowering`) and `served_model_name` on `/model_info`, avoiding mirroring backend OpenAI settings in Coordinator.[^pr-5106-r4916256110][^pr-5106-r4964995811]

[^issue-4828-ic-7488601113]: [#4828](https://github.com/llm-d/llm-d-router/issues/4828#issuecomment-7488601113) (human:ahg-g)
[^issue-4828-ic-7519155103]: [#4828](https://github.com/llm-d/llm-d-router/issues/4828#issuecomment-7519155103) (human:ahg-g)
[^pr-4347-r4934999491]: [#4347](https://github.com/llm-d/llm-d-router/pull/4347#discussion_r4934999491) (human:ahg-g)
[^pr-5106-r4916256110]: [#5106](https://github.com/llm-d/llm-d-router/pull/5106#discussion_r4916256110) (human:ahg-g)
[^pr-5106-r4964995811]: [#5106](https://github.com/llm-d/llm-d-router/pull/5106#discussion_r4964995811) (human:sagearc)
[^pr-5106-r4974033683]: [#5106](https://github.com/llm-d/llm-d-router/pull/5106#discussion_r4974033683) (human:ahg-g)
[^pr-5039-rev-6479313873]: [#5039](https://github.com/llm-d/llm-d-router/pull/5039#pullrequestreview-6479313873) (human:ahg-g)
