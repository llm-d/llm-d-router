# Request-Control Data Producer Plugins

Data producer plugins run in two phases of the request-control pipeline (`DataProducerPhaseRequestHandling` before `Screener` plugins, and `DataProducerPhaseScheduling` after `Screener` plugins and before `Admitter` plugins, filters, and scorers). Each plugin implements `requesthandling.DataProducer` and writes typed attributes onto endpoints or the `InferenceRequest` itself. Downstream plugins (screeners, admission controllers, filters, scorers) read these attributes without re-doing the computation.

The following diagram shows how producers are connected to the request control and scheduling plugins:
![alt text](image.png)

Producers may also implement additional lifecycle hooks:

- `PreRequest` — called after a routing decision is made; used to persist bookkeeping state (e.g., update a cache index, increment an in-flight counter).
- `ResponseHeader` / `ResponseBody` — called as response data arrives; used to collect training data or release in-flight counters.

## Choosing between ProducerPlugin and DataProducer

[`plugin.ProducerPlugin`](../../../interface/plugin/plugins.go) declares the data keys a plugin writes, through `Produces()`. [`requesthandling.DataProducer`](../../../interface/requesthandling/plugins.go) embeds it and adds `Produce()`, which the director calls on every request.

The framework reads `Produces()` and `Consumes()` at startup ([`data_graph.go`](../../../../datalayer/data_graph.go)). Startup fails when a producer and a consumer of the same key declare different types, or when the producer belongs to a later layer (flow control, request control, scheduling) than its consumer. A `Required` key that no configured plugin produces gets the default producer registered for that key; with no registered default, startup fails with `ErrNoDefaultProducer`.

The same declarations limit the endpoint attributes a plugin reaches at request time ([`endpoint_scope.go`](../../../../datalayer/endpoint_scope.go)). A plugin writes only the keys in its `Produces()` and reads only the keys in its `Consumes()` or `Produces()`. A write to an undeclared key is dropped and returned as that producer's error, which the director logs. A read of an undeclared key finds nothing. A `DataProducer` with an empty `Produces()` writes no endpoint attributes and adds no DAG edges as a producer; it still reads the keys in its `Consumes()`.

A plugin that only extracts data from model servers, such as the [models extractor](../../datalayer/extractor/models/extractor.go), implements `ProducerPlugin` and a datalayer extractor interface, without `DataProducer`. Extractors write to the datastore endpoint directly, outside the request-time scope. The [Data Layer](https://github.com/llm-d/llm-d/blob/main/docs/architecture/router/datalayer.md) doc describes extractors.

`Produce()` runs in `DataProducerPhaseRequestHandling` (before `Screener` plugins, when listed under `requestHandler.dataProducers` or consumed by a screener or request-handling producer) or in `DataProducerPhaseScheduling` (after `Screener` plugins and before `Admitter` plugins). Each candidate endpoint wraps the shared base attribute map in a lazily allocated copy-on-write overlay (`NewOverlayAttributes` via `NewEndpointFromSnapshot`). Reads (`Get`) check the local overlay and fall through to the base map without cloning the map, resolving any `DynamicAttribute` getter and cloning the returned value. `Put` clones non-nil values into the local overlay, allocating the overlay on the first non-nil cloned write so per-request values stay isolated to that request ([`attributemap.go`](../../../interface/datalayer/attributemap.go), [`types.go`](../../../interface/scheduling/types.go)). A value about the request as a whole goes in `InferenceRequest.PutAttribute`, with its key still declared in `Produces()` so that consumers are ordered after the producer, as in [`sessionid`](sessionid/producer.go).

Per-endpoint state shared across requests lives in the plugin. In [`inflightload`](inflightload/producer.go), `Extract` (an `EndpointExtractor`) puts a `DynamicAttribute` over the plugin's counters on each datastore endpoint, `PreRequest` and `ResponseBody` update the counters, and `Produce` writes only the per-request `UncachedRequestTokens`.

The DAG order applies to every request-control hook (`PreRequest`, `ResponseBody` and the rest). Plugins outside the DAG run after the ordered ones, sorted by name ([`request_control_config.go`](../../../../requestcontrol/request_control_config.go)).

| What the data is | What to implement |
|---|---|
| Data scraped from model servers | `ProducerPlugin` with a datalayer extractor, as in the models extractor |
| A value per candidate endpoint for this request | `DataProducer` that puts the value on the endpoints, as in `approx-prefix-cache-producer` |
| A value for the request as a whole | `DataProducer` that calls `PutAttribute`, as in `session-id-producer` |
| Per-endpoint state shared across requests | `EndpointExtractor` with a `DynamicAttribute` over state updated in `PreRequest` and `ResponseBody`, as in `inflight-load-producer` |

## Available Producers

| Plugin type | Package | Produces | Summary |
|---|---|---|---|
| `token-producer` | [`tokenizer`](tokenizer/) | `TokenizedPrompt` | Tokenizes the request prompt via vLLM `/render`; required by precise-prefix-cache-producer and context-length-aware scorers. |
| `approx-prefix-cache-producer` | [`approximateprefix`](approximateprefix/) | `PrefixCacheMatchInfo` | Hashes the prompt into blocks and matches against a per-pod LRU index for approximate prefix-cache affinity. |
| `precise-prefix-cache-producer` | [`preciseprefixcache`](preciseprefixcache/) | `PrefixCacheMatchInfo` | Maintains a precise KV-block index by subscribing to vLLM KV-events; requires `token-producer` upstream. |
| `burst-prefix-cache-producer` | [`burstprefix`](burstprefix/) | `PrefixCacheMatchInfo` | Batches requests within a time window and co-locates prompt-sharing samples (e.g. RL rollout groups) onto shared replicas; requires `token-producer` upstream. |
| `inflight-load-producer` | [`inflightload`](inflightload/) | `InFlightLoad` | Tracks real-time in-flight request and token counts per endpoint across the full request lifecycle. |
| `predicted-latency-producer` | [`predictedlatency`](predictedlatency/) | `LatencyPredictionInfo` | Trains XGBoost models via a sidecar and generates per-endpoint TTFT/TPOT predictions. |
| `latency-observer-producer-hub` | [`latencyobserver`](latencyobserver/) | `TTFTPercentiles` | Measures each request's actual time-to-first-token and publishes per-endpoint percentile anchors for `latency-observation-scorer-hub`. Needs nothing from the endpoint but its response. |
| `session-id-producer` | [`sessionid`](sessionid/) | `SessionID` | Extracts a session identifier from a request header or cookie and publishes it for affinity-aware plugins. |
| `session-state-producer` | [`sessionstate`](sessionstate/) | `SessionState` | Tracks per-EPP session history for `agent-identity` sessions and publishes it before flow control for flow-control and scheduling plugins. |
| `mm-embeddings-cache-producer` | [`multimodal`](multimodal/) | `EncoderCacheMatchInfo` | Tracks which pods recently processed each multimodal input hash and scores encoder-cache affinity. |
| `p2p-source-producer` | [`p2psource`](p2psource/) | `ReusablePrefixTokens` | Samples a P2P source, publishes a reusable-prefix floor for scheduling, and sets the source header after the computing pod is selected. |
| `lmcache-residency-producer` | [`lmcacheresidency`](lmcacheresidency/) | _(none; adds tiers to `PrefixCacheMatchInfo`)_ | Keeps the LMCache chunk placements from the LMCache coordinator in the KV-block index of a `precise-prefix-cache-producer`, which publishes the cached prefix of each LMCache tier in `CachedBlocksByTier`. |

## Plugin ordering and dependencies

The framework resolves a DAG from each plugin's `Produces` and `Consumes` declarations and runs producers in dependency order. Explicit dependencies to be aware of:

- `precise-prefix-cache-producer` **requires** `token-producer` upstream (it consumes `TokenizedPrompt`).
- `burst-prefix-cache-producer` **requires** `token-producer` upstream (it consumes `TokenizedPrompt`).
- `mm-embeddings-cache-producer` **optionally** consumes `TokenizedPrompt`; configure `token-producer` first when multimodal features need tokenizer-derived hashes.
- `inflight-load-producer` **optionally** consumes `PrefixCacheMatchInfo` from an approx or precise prefix producer; prefix-discounting is applied automatically when the attribute is present.
- `p2p-source-producer` **requires** `PrefixCacheMatchInfo` from a prefix producer; set `prefixMatchInfoProducerName` to select a non-default producer instance. Omitting it binds the default key, which auto-wires the approximate producer (no error). Set it explicitly for precise-only deployments. `prefillProfileName` is unset by default and follows the prefill profile the scheduling result
names; set it only to pin a name the result does not carry.
- `context-length-aware` can require the name-bound `ReusablePrefixTokens` output by setting `reusableTokensProducerName` to the `p2p-source-producer` instance name. See [P2P cache-aware prefill work](../../scheduling/scorer/contextlengthaware/README.md#p2p-cache-aware-prefill-work) for the profile and label requirements.
- `lmcache-residency-producer` **requires** a `precise-prefix-cache-producer`, named in `sharedIndexProducerRef` and defined before it. It declares no data of its own: it runs inside that producer.
- `precise-prefix-cache-producer` **optionally** consumes `Topology` from `topology-extractor`; set `topologyProducerName` to select a non-default instance. A tier source such as `lmcache-residency-producer` uses it to find the node of each endpoint.
- `predicted-latency-producer` **requires** `PrefixCacheMatchInfo` (auto-wiring `approx-prefix-cache-producer` when absent and `prefixMatchInfoProducerName` is unset); set `prefixMatchInfoProducerName` in its config to select a specific prefix producer instance.
- `latency-observer-producer-hub` **requires** `InFlightLoad`, so `inflight-load-producer` is ordered ahead of it and auto-created when absent. It must itself be listed under `dataLayer.sources`; auto-creation from `latency-observation-scorer-hub`'s required data key only wires the attribute, not the periodic tick that publishes it. See the [producer README](latencyobserver/README.md#configuration).

## Related documentation

- [Approximate Prefix Cache Producer](approximateprefix/README.md)
- [Precise Prefix Cache Producer](preciseprefixcache/README.md)
- [Burst Prefix Cache Producer](burstprefix/README.md)
- [Token Producer](tokenizer/README.md)
- [In-Flight Load Producer](inflightload/README.md)
- [Predicted Latency Producer](predictedlatency/README.md)
- [Latency Observer Producer](latencyobserver/README.md)
- [Session ID Producer](sessionid/README.md)
- [Session State Producer](sessionstate/README.md)
- [Multimodal Embeddings Cache Producer](multimodal/README.md)
