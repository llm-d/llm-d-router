# Precise Prefix Cache Producer

**Type:** `precise-prefix-cache-producer`

DataProducer that owns the precise KV-block index and publishes
per-endpoint `PrefixCacheMatchInfo`. Pairs with the generic
[`prefix-cache-scorer`](../../../scheduling/scorer/prefix/) and the other
consumers of that data.

When it is the only plugin in `plugins:` that produces `PrefixCacheMatchInfo`
and a consumer reads the default name, `approx-prefix-cache-producer`, it also
publishes under that name. Consumers then read it without naming it, and the EPP
does not create an approximate producer. A consumer that names
`approx-prefix-cache-producer` explicitly reads it too. A startup log line
reports the second name.

To run the approximate producer beside it, list `approx-prefix-cache-producer`
in `plugins:`. With a second producer of `PrefixCacheMatchInfo` in the
configuration, consumers must reference this one by name:

```yaml
- type: prefix-cache-scorer
  parameters:
    prefixMatchInfoProducerName: precise-prefix-cache-producer
```

Pipeline per request:
- Consume `TokenizedPrompt` from `token-producer`.
- Hash tokens → KV-block keys → `kvblock.Index.Lookup`.
- Write `PrefixCacheMatchInfo(matchBlocks, totalBlocks, blockSizeTokens)` per endpoint, including the unweighted cached-block count and its per-device-tier breakdown.
- (`PreRequest`) Hint the request's block keys as held by the selected endpoint(s) for `speculativeTTL`.
- (`EndpointExtractor`) Per-pod ZMQ subscriber lifecycle on add/delete.

Requires `TokenizedPrompt` on the request from a `token-producer` that emits exact
engine tokens (`exact_tokens: "true"`). Configure `backend: vllm` for text pools or
`backend: passthrough` for pre-tokenized pools. EPP rejects `backend: estimate` at
startup so byte-packed pseudo-tokens never enter the KV-block index. A request with
no `TokenizedPrompt` is a no-op.

## Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `tokenProcessorConfig` | object | `kvblock.DefaultTokenProcessorConfig()` | KV-block hashing for the EPP-recomputed keys (block size, hash seed). |
| `indexerConfig` | object | `kvcache.NewDefaultConfig()` | `kvcache.Indexer` config. |
| `kvEventsConfig` | object | `kvevents.DefaultConfig()` | KV-events pool config. |
| `baseModels` | list of strings | _(none)_ | The served names of the pool's base model. See [Base model names](#base-model-names). |
| `kvEventsSourceRef` | string | _(none)_ | Name of a `kv-events-source` whose decoded batches this producer indexes. The producer then opens no subscribers of its own, and `kvEventsConfig` is rejected. |
| `sharedCPUEventsSourceRef` | string | _(none)_ | Name of a [`shared-cpu-events-source`](../../../datalayer/source/kvevents/README.md#shared-cpu-event-publishers). Pool hits extend a reader's confirmed GPU prefix. Incompatible with `indexerConfig.kvBlockIndexConfig.redisConfig` because Redis retains subscription IDs after the EPP exits. The `node_cpu` tier has default weight 0.8 and stays separate from private `cpu` hits used for P2P. An explicit `indexerConfig.kvCacheBackendConfigs` list must include `node_cpu` with positive weight. |
| `speculativeIndexing` | bool | `false` | Hint the selected endpoint(s) as holding the request's blocks on routing decisions, so a same-prefix request matches them before the engine's KV-events arrive. A hint scores as the `speculative` tier and covers only whole engine blocks of the block size the endpoint reports in its metrics. An endpoint that reports none gets every router block. Hints are held in EPP memory next to the KV-block index, so they are not shared between EPP replicas. With `sharedCPUEventsSourceRef`, the factory rejects hints when `minLoadTokens` exceeds one router block. |
| `speculativeTTL` | duration | `2s` | Lifetime of a hint. A request routed to the same endpoint with the same blocks renews it. |
| `speculativeLifecycleRelease` | bool | `false` | Release a request's speculative hints immediately when the request is abandoned, returns an HTTP 4xx/5xx or non-zero gRPC error status, terminates abnormally before the first token, or is answered by the EPP without forwarding (a conditional-decode cache miss), while keeping `speculativeTTL` on successful natural completions and mid-decode aborts after the first token so engine KV-event flushes are not raced. Registers no response-body hook unless both `speculativeIndexing` and `speculativeLifecycleRelease` are `true`. |
| `seedDecodeWhenDisaggregated` | bool | `false` | Also hint a disaggregated request's decode endpoint. By default only the prefill endpoint is hinted: the decode endpoint holds no KV until the P/D transfer lands, so a same-prefix request inside the TTL would see a full hit there, `prefix-based-pd-decider` would skip prefill, and the decode endpoint would recompute the whole prompt. Decode-side affinity for those requests comes from confirmed KV events. |

Set `kvEventsConfig.engineType` to `sglang` for SGLang KV-events. It defaults
to `vllm` when omitted. SGLang publishes the configured `topic` verbatim without
a model suffix, except that a storage backend publishing under a cache owner
appends `/owner/<sha256 hex>`, which the SGLang adapter removes from the model
name. SGLang publishes under a cache owner only with `"format": "dynamo"` and a
publisher bound to a reachable TCP endpoint, so use pod discovery for these
publishers. In SGLang's `--kv-events-config`, set `topic` to
`kv@<model-name>` for pod discovery, or `kv@<pod-id>@<model-name>` for
`zmqEndpoint`. Keep `kvEventsConfig.topicFilter` at `kv@`. Without
`@<model-name>`, the adapter records an empty model name and lookups miss
stored blocks unless `baseModels` is set.

The producer subscribes to each discovered endpoint's event socket and
attributes events to the endpoint it dialed. `kvEventsConfig.zmqEndpoint` is a
deprecated alternative that binds one socket every engine publishes to. A
bound socket cannot tell publishers apart, so it takes the pod identity from
the topic, and any peer that reaches the socket can publish events under any
pod's identity. The EPP refuses to bind a `zmqEndpoint` on a non-loopback
address unless `kvEventsConfig.allowUntrustedPublishers` is `true`. Set it only
when a network policy limits who can reach the port, and prefer per-pod
subscriptions.

SGLang EAGLE/MTP events describe cached positions as overlapping token pairs.
The index preserves their trailing lookahead and learns each pod's page size.
Request matching hashes complete bigram pages using the same format.
A page of `P` cached positions requires `P+1` matching request tokens.
Bigram endpoints report `PrefixCacheMatchInfo` in token-sized blocks.
This preserves cache-tier weights and exact cached-token counts across page sizes.
Plain-token workers use `tokenProcessorConfig.blockSizeTokens`.

Set `kvEventsConfig.tracing` to `true` to emit OpenTelemetry spans for the
KV-event pipeline (`events_receive`, `events_process`, `events_decode`) and for
the index writes the events cause (`index_add`, `index_evict`). The Redis index
writes the events of a message in batches: `index_add` and `index_evict` then
cover queueing the writes, `index_flush` each batch sent to Redis, and
`index_resolve` each read of engine key mappings. The field defaults to
`false`: KV events arrive at many times the inference request rate,
so with a shared head sampler always-on event spans crowd request traces out of
the exported volume. With `kvEventsSourceRef`, the `tracing` field of that
`kv-events-source` decides instead. The EPP `--tracing` flag gates tracing as a
whole, so this field has no effect while that is off.

Set `kvEventsConfig.indexSlidingWindowGroups` to `true` to index the
sliding-window KV cache groups of hybrid models (for example gpt-oss) once a
group's events report its window size, and the Mamba groups of models with
recurrent layers. Their stores and removals go to a separate in-memory window
index, keyed by group, which scoring does not read. A Mamba group has an entry
only at the blocks where the engine saved a state, the positions it can resume
from. The option defaults to `false`, and these stores are then skipped. With it on,
a store whose engine blocks are larger than `blockSizeTokens` is skipped too,
since the prefix index resolves such a block to only its last canonical block.
`kvEventsConfig.windowIndexConfig` sizes the window index (`size` and
`podCacheSize`, as in `inMemoryConfig`); it defaults to
`indexerConfig.kvBlockIndexConfig.inMemoryConfig`. The residency
gauges (`llm_d_epp_kv_cache_index_resident_keys` and
`llm_d_epp_kv_cache_index_resident_bytes`) keep describing the prefix index;
the memory backend's counters include the window index.

Set `kvEventsConfig.podDiscoveryConfig.snapshotSocketPort` to the port where
the engine serves KV-event snapshots (offset by data-parallel rank like
`socketPort`) to warm a pod's index from its current cache state. This is
experimental: it requires an SGLang build that includes
[sgl-project/sglang#54706](https://github.com/sgl-project/sglang/pull/54706) or
a vLLM build with
[vllm-project/vllm#57789](https://github.com/vllm-project/vllm/pull/57789),
whose wire format can still change.

When a pod serves several data-parallel ranks behind its port (see
[Data-parallel ranks behind one port](../../../../../../../docs/data-parallel-ranks.md)), each rank of the pod
is its own endpoint on the pod's address and port. With pod discovery, each
rank's events reach the index under `<address>:<port>/rank-<RankIndex>`, so the
ranks of one pod are scored separately. Without pod discovery, the index learns
a pod's identity from the event topic, and all ranks of a pod share one score.

A rank endpoint's subscriber dials `socketPort` plus the endpoint's
data-parallel rank, as vLLM and SGLang offset each engine's publisher and
snapshot ports.

For SGLang global rank discovery, set `kvEventsConfig.podDiscoveryConfig.grpcBasePort`.
When using `kvEventsSourceRef`, configure it on the referenced source instead.
See [KV-event discovery](../../../../../../../docs/discovery.md#per-worker-kv-events).

A subscriber that joins mid-stream, sees the engine restart, or sees a gap in
the event sequence loads the snapshot, then follows live events after the
snapshot's sequence number. A restart shows as a sequence that moves backwards
or as a new publisher identity, which a vLLM or SGLang publisher that serves
snapshots sends with every batch and snapshot. While the snapshot fails, is
unavailable or comes from another publisher identity, the pod is indexed from
live events alone and the load is retried after a 30-second cooldown. An SGLang
publisher that reports a failed state is asked again only after it restarts
with a new identity, and one that reports it is busy is asked again within the
same load. A restart clears the pod's indexed state before the load. After a gap,
the pod keeps its indexed state until a snapshot loads and replaces it. Once an
SGLang publisher has reported a failed state, no load follows a gap.
`replaySocketPort` is deprecated and ignored.

An SGLang subscriber loads the snapshot as soon as it connects. Once the live
stream has been silent for 5 seconds, the subscriber also asks the snapshot
port every 5 seconds for the engine's last sequence number and publisher
identity, so it sees a restart or a gap while the engine is idle. A sequence
number that keeps moving while no live frame arrives
means the connection delivers nothing, so the subscriber reconnects and loads
the snapshot on connect. The pod keeps its indexed state through the reconnect.
If that load fails and its reply does not show a restart, the state stays, with
live events added to it, until a later load replaces it.

Every SGLang reply names the engine's topic. When the topic does not start with
`topicFilter`, which drops all of that engine's live events, the subscriber logs
an error with both values and does not load the snapshot. It keeps asking for
the sequence number, and loads a snapshot once the engine restarts with a
matching topic.

`kvEventsConfig.maxQueueDepth` bounds the events queued for each worker. See
[KV-Events](../../../../../../kvevents/README.md#how-it-works).

`kvEventsConfig.podDiscoveryConfig.maxConcurrentReplays` (default 8) bounds
the snapshot loads in flight across all pods. Pods beyond it wait
for a slot, and a snapshot's timeout starts once it holds one.

See [llm-d-kv-cache/docs/configuration.md](https://github.com/llm-d/llm-d-kv-cache/blob/main/docs/configuration.md)
for nested parameter details.

## Base model names

The model name is part of every block key. An engine publishes its events under
the one model name in its topic, and blocks of a LoRA adapter under the adapter
name. A request is looked up under its target model. Without `baseModels`, these
requests match no blocks, although the engine shares its prefix cache with them:

- requests for a second served name (vLLM `--served-model-name a b`)
- requests without a model, which are native generate requests and gRPC requests
  whose parser sets none

Set `baseModels` to every name clients use for the base model:

```yaml
- type: precise-prefix-cache-producer
  parameters:
    baseModels: ["qwen-main", "qwen-alias"]
```

Requests for a listed name and requests without a model then match the blocks
stored without a LoRA name, whatever model name the topic carries. A request for
any other name is a LoRA adapter request and matches only the blocks of that
adapter. The producer logs a topic model name that is not in the list once,
because requests for that name do not match.

All base-model blocks are hashed under the first name in the list. EPP replicas
that share a Redis index need the same first name. Listing the topic's model name
first keeps the keys of an existing Redis index valid.

## Engine compatibility

Block keys are recomputed by the EPP from `TokenizedPrompt` (tokens, model,
multimodal features, cache salt) on both the lookup path and the KV-event
ingestion path, using this plugin's `tokenProcessorConfig`. The engine's own
block hashes serve only as opaque keys for the engine-to-request mapping, so
`blockSizeTokens`/`hashSeed` need not match the engine.

The cross-engine requirement is that the engine emits, in its KV-events, the
hash-affecting inputs the EPP hashes: `token_ids`, and `extra_keys` carrying
multimodal identifiers and `cache_salt`. An input the engine omits from
`extra_keys` is absent on the event side, so requests carrying it do not
correlate.

| Engine | `extra_keys` in KV-events | `cache_salt` |
|--------|---------------------------|--------------|
| vLLM | emitted | in block-0 `extra_keys`; salted prefixes isolated and precise-routed |
| SGLang | `mm_routing_spans` with `"format": "dynamo"` | emitted as `cache_salt` and `request_cache_salt`. Salted text prefixes and media-scoped multimodal prefixes are isolated and precise-routed |

Salt isolation is enforced by the engine regardless. The table above covers
routing accuracy.

A prompt that ends on a block boundary is matched without its last block:
vLLM caps a prefix hit at `prompt_len - 1` tokens because it computes the last
prompt token's logits, so it never serves that block from cache. SGLang caps the
match at `prompt_len - 1` raw tokens before taking the bigram view, so with
bigram keys (EAGLE) the last key is also left out whenever `prompt_len - 1` is a
whole number of blocks. The prediction matches the engine when the router and
engine block sizes are equal; with a smaller router block size the engine's
coarser block granularity still shows up as a gap, which retrieval spans handle
(see [#2899](https://github.com/llm-d/llm-d-router/pull/2899)).

### SGLang multimodal routing

Configure `"format": "dynamo"` in SGLang `--kv-events-config` so `BlockStored`
events carry `mm_routing_spans` and `request_cache_salt`. SGLang builds from
`main` at or after `d41c86fbca` emit `request_cache_salt`. Earlier builds,
including `v1.0.0`, omit `request_cache_salt`. On those builds, events carrying
`sglang-mm-v1:<digest>` keep the opaque engine salt and multimodal lookups miss.

SGLang uses two salt modes for multimodal requests. With the default radix cache
and causal media (no disaggregation, no session, and no `input_embeds`), SGLang
keeps the caller's plain `cache_salt`, so a plain salt matches without a scoped
salt. Under disaggregation, sessions, `input_embeds`, or caches without media
prefix support, SGLang namespaces the full request under `sglang-mm-v1:<digest>`.

When an event carries `sglang-mm-v1:<digest>`, the adapter swaps to
`request_cache_salt` only when the caller sends a media-scoped salt with prefix
`llm-d-mm-v1:` and a 64-character lowercase hexadecimal SHA-256 digest:

```text
cache_salt = "llm-d-mm-v1:" + lowercase_hex(SHA-256(
    "llm-d-mm-v1:" || u64le(len(salt)) || salt ||
    u64le(len(labels)) || for each label: u64le(len(label)) || label))
```

`kvblock.ComposeSGLangMMCacheSalt` implements this layout. No llm-d component
computes or rewrites this salt on incoming requests, so callers that expect
prefix hits under `sglang-mm-v1:<digest>` must send it directly. Without it, the
adapter keeps the opaque engine salt so leading text cannot alias text-only or
different-media branches on lookup or eviction.

SGLang replaces multimodal placeholder tokens with 62-bit pad sentinels in
`BlockStored.token_ids`. The adapter replaces tokens inside labeled
`mm_routing_spans` with `kvblock.CanonicalMMToken` and sets
`CacheFormat.MaskMMTokens` on non-bigram events. Request hashing masks labeled
`mm_placeholders` to the same canonical value for those pods without altering
vLLM pods.

Both `input_ids` and `mm_placeholders` must use SGLang's expanded engine token
positions. `mm_placeholders` is an llm-d `/generate` routing field that SGLang
ignores. SGLang keeps caller `input_ids` only for preprocessed media. For raw
media, SGLang decodes `input_ids` to text and runs the model processor again,
which changes token positions and causes cache misses from the first media block.

Known SGLang limits:

- **Speculative decoding (EAGLE/MTP):** Bigram events omit `mm_routing_spans`,
  so the adapter leaves `MaskMMTokens` off and multimodal blocks do not match.
- **Adjacent identical labels:** SGLang collapses two copies of one item with no
  separating token into one span run, so lookups miss from that block.
- **Content-based labels:** SGLang keeps the first label for a repeated pad
  value, so callers must derive deterministic labels from media content.

### Cache tiers

Each KV event names the medium that holds its blocks. The index stores the
medium lowercased as the block's device tier, and
`indexerConfig.kvCacheBackendConfigs` sets each tier's scoring weight. A tier
with no configured weight scores 0. A configured list replaces the defaults in
`kvcache.DefaultKVCacheBackendConfig()`.

SGLang publishes these media:

| SGLang medium | Device tier | Blocks |
|---------------|-------------|--------|
| `GPU` | `gpu` | device memory |
| `CPU_PINNED` | `cpu_pinned` | HiCache host memory |
| `EXTERNAL` | `external` | HiCache storage, for every `--hicache-storage-backend`; requires an SGLang build with [sgl-project/sglang#50154](https://github.com/sgl-project/sglang/pull/50154) |
| `DISK` | `disk` | defined by SGLang but not published |

A `kvCacheBackendConfigs` for SGLang pods lists `cpu_pinned` to score
host-memory blocks; a `cpu` entry does not match them.

### Shared event input

Set `kvEventsSourceRef` to the name of a
[`kv-events-source`](../../../datalayer/source/kvevents/README.md) to index the
decoded batches it shares with other consumers. The source owns the subscriptions
and their recovery. Startup fails when the name matches no plugin, when the named
plugin is of another type, or when `kvEventsConfig` is set alongside the reference.

### SGLang disaggregated decode

An SGLang decode worker (`--disaggregation-mode decode`) disables its radix
cache by default and publishes no KV events. Start decode workers with
`--disaggregation-decode-enable-radix-cache` and
`--kv-events-config '{"publisher":"zmq","endpoint":"tcp://*:<socketPort>","topic":"kv@<model-name>"}'`
(using `kv@<pod-id>@<model-name>` for `zmqEndpoint`) so transferred prefixes
enter the decode radix tree and emit `BlockStored` and `BlockRemoved` events,
and set `engineType: sglang` on the `kv-events-source` (or
`kvEventsConfig.engineType: sglang` when the producer manages its own
subscriptions). See the
[SGLang server arguments reference](https://docs.sglang.io/docs/advanced_features/server_arguments)
for current `--disaggregation-decode-enable-radix-cache` compatibility limits
and `--kv-events-config` options.

Decode radix caching lets a matched decode worker skip re-transferring cached
prefix pages from prefill, while SGLang decode workers reject requests that
carry no bootstrap room id with HTTP 400. Keep `always-disagg-pd-decider` for
SGLang P/D pools (see
[disaggregation.md](../../../../../../../docs/disaggregation.md#prefix-based-pd-decider))
and leave `seedDecodeWhenDisaggregated` at `false`.
