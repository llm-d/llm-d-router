---
type: Decision
title: "DataLayer extractor validation and typed KV-event consumer registration"
description: "DataLayer EndpointSource and EndpointExtractor contracts remain scoped to validated endpoint attribute extraction, while shared KV-event consumers register via a typed AddConsumer method."
tags: ["plugin-framework-contracts", "datalayer", "kv-events"]
status: stable
sources:
  - { id: "pr-3911-r4488776887", resource: "https://github.com/llm-d/llm-d-router/pull/3911#discussion_r4488776887", author: "human:liu-cong", last_modified: "2026-11-06T03:38:50Z" }
  - { id: "pr-3911-r4616184668", resource: "https://github.com/llm-d/llm-d-router/pull/3911#discussion_r4616184668", author: "human:vMaroon", last_modified: "2026-11-18T15:10:51Z" }
---

# Context

Sharing decoded ZMQ KV-cache events across multiple router plugins raised the question of whether `kv-events-source` should implement `EndpointSource` with a validation-bypass interface (`ExtractorBinder`) to bind non-extractor consumers through the DataLayer runtime.[^pr-3911-r4488776887]

# Positions considered

- **Position A**: Add an `ExtractorBinder` bypass in `pkg/epp/datalayer/runtime.go` to skip `validateSourceExtractors` so `kv-events-source` can act as a generic pub/sub broker inside `dataLayer.sources`.[^pr-3911-r4488776887]
- **Position B**: Keep DataLayer `EndpointSource` and `EndpointExtractor` strictly scoped to validated endpoint attribute extraction, consume endpoint lifecycle updates as a plain extractor of `endpoint-notification-source`, and register shared KV-event consumers through a typed `AddConsumer` method on the source.[^pr-3911-r4488776887][^pr-3911-r4616184668]

# Outcome

Position B. PR #3911 dropped `ExtractorBinder` and the `validateSourceExtractors` bypass, keeping DataLayer validation intact. The KV-event source subscribes to endpoint lifecycle notifications as a plain extractor of `endpoint-notification-source` and binds consumers through a typed `AddConsumer` method.[^pr-3911-r4488776887][^pr-3911-r4616184668]

[^pr-3911-r4488776887]: [#3911](https://github.com/llm-d/llm-d-router/pull/3911#discussion_r4488776887) (human:liu-cong)
[^pr-3911-r4616184668]: [#3911](https://github.com/llm-d/llm-d-router/pull/3911#discussion_r4616184668) (human:vMaroon)
