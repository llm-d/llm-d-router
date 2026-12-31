# LMCache Residency Producer Plugin

**Type:** `lmcache-residency-producer`

Gives `precise-prefix-cache-producer` the prefix of the prompt that
[LMCache](https://github.com/LMCache/LMCache) can supply to each candidate endpoint, tier by
tier. The plugin is for LMCache in multiprocess mode: one LMCache server on each node,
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
4. It reads the keys in the index. For each tier, it counts the chunks from the first chunk
   until the first chunk that the endpoint cannot read from that tier.
5. It returns the count of each tier in tokens. `precise-prefix-cache-producer` writes
   them into `PrefixCacheMatchInfo.CachedBlocksByTier`, in blocks of its own block size.

`precise-prefix-cache-producer` can have a value for the same tier name of the same
endpoint, from the KV events of the engine. It keeps the larger of the two values, so the
plugin does not decrease or erase a value from a different source. An endpoint with no
LMCache server, or with a server that is stale, gets no value from the plugin.

The plugin makes one call of the index for each request, and it holds no lock during that
call. A snapshot makes its calls of the index in batches of keys, and it does not stop the
lookups of the requests.

The lookup cost does not depend on the number of keys in the index. It depends on the
number of chunks in the prompt and on the number of LMCache servers.

## Feed

The index has one feed: the directory snapshot. `GET /directory/keys` and `GET /instances`
on the coordinator give all keys and all registered servers. The plugin reads the first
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
- A prefix that changes tier in the middle is longer than the prefix of each tier. The
  counter `llm_d_epp_lmcache_residency_tier_prefix_lost_chunks_total` counts the chunks
  that no tier prefix covers.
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
- `llm_d_epp_lmcache_residency_tier_prefix_read_chunks_total`,
  `llm_d_epp_lmcache_residency_tier_prefix_lost_chunks_total`,
  `llm_d_epp_lmcache_residency_tier_prefix_lost_endpoints_total`: chunks that LMCache can
  read, and the part of them that no tier prefix covers.
- `llm_d_epp_lmcache_residency_skips_total`: lookups with no result, by `reason`
  (`no_model`, `no_server`, `unknown_server`).
- `llm_d_epp_lmcache_residency_index_keys`, `llm_d_epp_lmcache_residency_index_servers`:
  size of the index.
- `llm_d_epp_lmcache_residency_config_missing`: configured names that the last snapshot
  does not contain, by `kind` (`model`, `l2_adapter`).

See [LMCache residency](../../../../../../../docs/metrics.md#lmcache-residency).

## Related Documentation

- [Precise Prefix Cache Producer](../preciseprefixcache/README.md)
- [Tier TTFT Scorer](../../../scheduling/scorer/tierttft/README.md)
