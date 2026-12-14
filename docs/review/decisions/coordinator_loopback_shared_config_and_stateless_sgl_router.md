---
type: Decision
title: "Shared opt-in server.loopback config and stateless sgl-router callback contract"
description: "Coordinator Loopback defaults to off behind a shared engine-neutral server.loopback full-address block across SGLang and vLLM, and SGLang Loopback runs sgl-router statelessly with /server_info omitting KV-event publisher fields."
tags: ["project-direction", "coordinator", "sglang", "vllm"]
status: stable
sources:
  - { id: "issue-4828-ic-7488601113", resource: "https://github.com/llm-d/llm-d-router/issues/4828#issuecomment-7488601113", author: "human:ahg-g", last_modified: "2026-12-07T16:25:17Z" }
  - { id: "issue-4828-ic-7519155103", resource: "https://github.com/llm-d/llm-d-router/issues/4828#issuecomment-7519155103", author: "human:ahg-g", last_modified: "2026-12-08T13:54:24Z" }
---

# Context

Milestone 0 of SGLang Loopback mode (#4828) needed an aligned Coordinator configuration surface with vLLM Loopback (#4347), safe defaults for existing Coordinator deployments, and a stateless sidecar contract for `sgl-router` over the Coordinator callback listener.[^issue-4828-ic-7488601113][^issue-4828-ic-7519155103]

# Positions considered

- **Position A**: Add SGLang-specific fields or integer-only port settings under `server:` (such as `sgl_router_port` / `callback_listen_port`) defaulting to on (`127.0.0.1:30000`).[^issue-4828-ic-7519155103]
- **Position B**: Use a shared, opt-in `server.loopback` block (`engine`, `frontend_addr`, `callback_addr`) with full addresses defaulting to empty (off), validated all-empty or all-set with `127.0.0.1` binding and `COORDINATOR_SERVER_LOOPBACK_*` env defaults, reusing `server.drain_timeout` and running `sgl-router` statelessly with KV-event publisher fields omitted from `/server_info`.[^issue-4828-ic-7488601113][^issue-4828-ic-7519155103]

# Outcome

Position B. Loopback defaults to off so existing deployments do not divert text traffic, and full addresses in the engine-neutral `server.loopback` block match `server.listen_addr` while leaving room for future `unix://` sockets across SGLang (#4828) and vLLM (#4347).[^issue-4828-ic-7519155103] SGLang Loopback launches `sgl-router` statelessly (`--host 127.0.0.1 --policy round_robin --disable-circuit-breaker --strict-openai-lowering`) and omits KV-event publisher fields from the Coordinator callback `/server_info` response.[^issue-4828-ic-7488601113]

[^issue-4828-ic-7488601113]: [#4828](https://github.com/llm-d/llm-d-router/issues/4828#issuecomment-7488601113) (human:ahg-g)
[^issue-4828-ic-7519155103]: [#4828](https://github.com/llm-d/llm-d-router/issues/4828#issuecomment-7519155103) (human:ahg-g)
