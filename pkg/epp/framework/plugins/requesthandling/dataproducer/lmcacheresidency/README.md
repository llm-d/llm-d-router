# LMCache Residency Producer Plugin

**Type:** `lmcache-residency-producer`

Gives `precise-prefix-cache-producer` the chunks of the prompt that each
[LMCache](https://github.com/LMCache/LMCache) location holds, and the locations that each
candidate endpoint reads. The plugin is for LMCache in multiprocess mode: one LMCache server on each node,
shared by the vLLM pods of the node, and one coordinator that holds the directory of all
chunk keys.

The plugin has no index of its own and publishes no attribute. It keeps the chunk
placements in the KV-block index of the `precise-prefix-cache-producer` that
`sharedIndexProducerRef` names. Each placement is one entry of that index with a scope,
which says which pods can read it:

| LMCache location | Entry identifier | Device tier (default) | Readers |
|---|---|---|---|
| Memory (L1) of the server `S` | `node:S` | `node_cpu` | Pods on the node of `S` |
| L2 adapter `B` of the server `S`, not shared | `node:S#B` | `storage` | Pods on the node of `S` |
| L2 adapter `B`, shared | `pool:B` | `shared_storage` | All pods of the pool |

The memory of an LMCache server has the tier name `node_cpu`, not `cpu`.
`p2p-source-producer` reads `cpu` as the CPU cache of the pod itself, which the pod can
serve to a peer. A pod that reads the memory of an LMCache server cannot serve it to a peer.

An index can limit the number of entries of one key (`podCacheSize` of the in-memory
index, default 10) and remove the oldest entry above the limit. The plugin thus puts at
most `entriesPerKey` placements of a chunk into one index key. A chunk with more
placements uses more index keys, and a lookup reads them.

For each request, `precise-prefix-cache-producer` calls the plugin, and the plugin does
these steps:

1. It reads the token IDs of the request, which `token-producer` supplies.
2. It splits the tokens into chunks of `chunkSize` and hashes them with the LMCache chained
   blake3 hash. The result is the chunk keys that LMCache uses.
3. It finds the node of each endpoint from the `Topology` attribute, and the LMCache server
   that registered for that node. `precise-prefix-cache-producer` declares the attribute as
   an optional input. Without a `Topology` attribute the plugin uses the server whose IP is
   the node address of the endpoint.
4. It reads the keys in the index. A chunk is in a location when the location has the keys
   of all ranks and all object groups of the chunk.
5. It returns the placements and the readers (see the next section).

An endpoint with no LMCache server, or with a server that is stale, is not a reader and
gets no value from the plugin.

## Placements and readers

The result of the plugin has two parts.

**Placements.** A placement is a range of prompt tokens in one location. The list is
sparse: a chunk is in the result when a location holds it, also when no location holds the
chunk before it. Each placement has these fields:

| Field | Value |
|---|---|
| Location ID | `lmcache/<server>/l1`, `lmcache/<server>/l2/<backend>` or `lmcache/shared/<backend>` |
| Generation | The `incarnation` of the server, for its memory and for its own L2 backends. Empty for a shared backend. |
| Tier | The device tier name of the location |
| Token range | Start and end, in tokens of the prompt. Chunks that follow each other in one location make one range. |

The contents of a shared backend stay when a server starts again, so its generation does
not follow the server. The directory has no signal for a shared backend that was emptied
or replaced, so the plugin gives no generation for it.

**Readers.** For each endpoint, the plugin gives the locations that the LMCache server of
its node reads, in the read order of the server: the memory, then the L2 backends in the
order of `l2Order`. Without `l2Order` the plugin does not know the order of the server and
uses the order of the backend names. A server reads a shared backend when `GET
/instances/usage` lists the backend for the server. A server for which the coordinator
gives no modules reads every shared backend.

`precise-prefix-cache-producer` matches the placements for each endpoint:

1. It starts at the end of the prefix that the endpoint has on GPU.
2. It takes the first location of the read order that holds the token at this position, and
   moves the position to the end of that placement.
3. It stops at the first token that no location of the endpoint holds.

Example: the prompt has 512 tokens, the endpoint has 272 tokens on GPU, and the memory of
the server holds only the second chunk (tokens 256 to 512). The position starts at 272,
which is in the placement, and moves to 512. With nothing on GPU, the position starts at 0,
which no location holds, and the endpoint gets no value.

For each tier, the value in `PrefixCacheMatchInfo.CachedBlocksByTier` is the number of
blocks from the first block of the prompt until the position that the tier reached. With
a prefix that goes from GPU (to token 272) to the memory (to token 512) to a shared L2 (to
token 1024), `node_cpu` gets the blocks of 512 tokens and `shared_storage` the blocks of
1024 tokens.

`precise-prefix-cache-producer` can have a value for the same tier name of the same
endpoint, from the KV events of the engine. It keeps the larger of the two values, so the
plugin does not decrease or erase a value from a different source.

The plugin makes one call of the index for each request, plus one call for each chunk key
that has no entry, because a lookup of the index stops at the first key with no entry. It
holds no lock during these calls. A snapshot makes its calls of the index in batches of keys, and it does not stop the
lookups of the requests.

The lookup cost does not depend on the number of keys in the index. It depends on the
number of chunks in the prompt and on the number of LMCache servers.

## Feed

The index has one feed: the directory snapshot. `GET /directory/keys` and `GET /instances`
on the coordinator give all keys and all registered servers. `GET /instances/usage` gives
the backends of each server, and the plugin keeps the last answer when this call fails. The plugin reads the first
snapshot in the background at start, and then one snapshot at each `pollInterval`. After a
snapshot, the index has the placements of that snapshot. The plugin writes only the
changes: it adds the placements that are new and removes the placements that are gone. A
chunk with no change gets no call of the index. At each `fullWriteInterval`, the plugin
writes all placements again, because the index can evict a key when it is full.

If the coordinator is not available at start, the EPP starts. Until a snapshot is
successful, the plugin gives no tier data.

## Parameters

- `sharedIndexProducerRef` (string, required): Name of the `precise-prefix-cache-producer`
  instance that holds the index and publishes the result. That instance must be before
  this plugin in the configuration.
- `tierNames` (object, optional, default: `l1: node_cpu`, `l2: storage`,
  `sharedL2: shared_storage`): Device tier names of the LMCache tiers in the index and in
  `CachedBlocksByTier`.
- `coordinatorURL` (string, required): URL of the LMCache coordinator.
- `pollInterval` (duration, optional, default: `1s`): Time between snapshots. `0` stops
  polling after the first snapshot.
- `chunkSize` (int, optional, default: `256`): Tokens per chunk. Must be equal to the
  chunk size of the LMCache servers.
- `hashAlgorithm` (string, optional, default: `blake3`): Only `blake3` is accepted.
- `modelName` (string, optional): Model name in the LMCache keys, used for all requests.
  LMCache uses the model path of the engine.
- `modelNames` (map, optional): Model name in the LMCache keys for each target model of a
  request. An entry has precedence over `modelName`.
- `worldSize`, `localWorldSize` (int, optional, default: `1`): Parallel layout of the
  engines. A chunk counts only when the index holds the key of each rank.
- `objectGroups` (int, optional, default: `1`): Object groups per chunk.
- `l2Order` (list of strings, optional): L2 adapters in the order the LMCache server reads
  them. Empty accepts all L2 placements. A placement on an adapter that is not in the list
  is not counted.
- `staleAfter` (duration, optional, default: three times `pollInterval`): Time without a
  snapshot that has the server, after which the placements of the server are not used. `0`
  sets no limit.
- `lookupTimeout` (duration, optional, default: `50ms`): Time limit of the index lookup of
  one request. The lookup also ends when the request ends. After the limit, the plugin
  gives no tier data for that request.
- `entriesPerKey` (int, optional, default: `8`): Maximum number of placements in one index
  key. It must not be more than the limit of entries for each key of the index
  (`podCacheSize` of the in-memory index, default `10`).
- `fullWriteInterval` (duration, optional, default: `1m`): Time between two full writes of
  the placements into the index.

The plugin rejects a parameter that it does not know.

## Configuration

```yaml
plugins:
  - type: token-producer
    parameters:
      modelName: model-name
      vllm:
        url: http://render:8000
  - type: topology-extractor
  - type: precise-prefix-cache-producer
    name: prefix
  - type: lmcache-residency-producer
    parameters:
      sharedIndexProducerRef: prefix
      coordinatorURL: http://lmcache-coordinator.lmcache.svc.cluster.local:9300
      modelNames:
        model-name: /models/model-name
      l2Order: [fs_native]
```

## Deployment Requirements

- LMCache 0.5.9 or later, on the engines, the LMCache servers and the coordinator. The
  match gives credit for a placement that starts after the prefix on GPU and does not start
  at the first token of the prompt. With LMCache 0.5.9 and vLLM 0.34.0 the engine loads
  such a placement. With LMCache 0.5.6 and vLLM 0.31.0 the engine loads nothing from it,
  so the match gives credit for tokens that the engine computes. Versions 0.5.7 and 0.5.8
  are not tested.
- `token-producer` must render tokens exactly as the serving model does. The plugin
  requires exact tokens and gives no result for an estimate.
- The EPP must reach the coordinator.
- Each LMCache server must register the name of its node, or have an ID that ends with the
  node name, or have the node address as its IP.
- `chunkSize` and the model names must be equal to the values of the LMCache servers. A
  model name or an `l2Order` entry that the last snapshot does not contain is logged and
  counted in `llm_d_epp_lmcache_residency_config_missing`.

## Limits

The plugin is `Alpha`.

- The chunk keys use the size limit and the eviction of the index of
  `precise-prefix-cache-producer`. An entry that the index evicts comes back with the next
  full write (`fullWriteInterval`).
- The match needs the GPU prefix of the endpoint, which `precise-prefix-cache-producer`
  has from the KV events of the engine. Without it, the match starts at the first token.
- The match does not apply a minimum number of tokens to a load.
- The router does not check the cache salt, the chunk size and the hash algorithm of each
  engine against its server. They come from the configuration of the plugin.
- The memory of an LMCache server on a different node (P2P) is not a tier.
- A server that is not in the registry and has no placement for 10 minutes is removed from
  the state of the plugin. When two servers are on one node, the plugin uses the server
  that it saw last.
- Each `pollInterval` is a full read of the directory. The read time increases with the
  number of keys. The index can be older than the directory by one `pollInterval` plus the
  read time. The plugin does not read the cache events of LMCache.

 The evidence for the plugin comes from a pool of 8 pods on 2 nodes with 2 LMCache
servers and up to 50,000 keys.

## Metrics

- `llm_d_epp_lmcache_residency_produce_duration_seconds`: time to hash the prompt and read
  the index, per request.
- `llm_d_epp_lmcache_residency_tier_prefix_requests_total`: requests by `result` (`hit`,
  `miss`, `no_data`, `error`).
- `llm_d_epp_lmcache_residency_placement_chunks_total`,
  `llm_d_epp_lmcache_residency_placement_sparse_chunks_total`: chunks in the placements,
  and the part of them in a run that does not start at the first chunk of the prompt.
- `llm_d_epp_lmcache_residency_skips_total`: lookups with no result, by `reason`
  (`no_model`, `no_server`, `unknown_server`).
- `llm_d_epp_lmcache_residency_index_keys`, `llm_d_epp_lmcache_residency_index_servers`:
  size of the index.
- `llm_d_epp_lmcache_residency_config_missing`: configured names that the last snapshot
  does not contain, by `kind` (`model`, `l2_adapter`).

See [LMCache residency](../../../../../../../docs/metrics.md#lmcache-residency).

## Related Documentation

- [Precise Prefix Cache Producer](../preciseprefixcache/README.md)
