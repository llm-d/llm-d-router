# LMCache Residency Producer Plugin

**Type:** `lmcache-residency-producer`

Reports, for each candidate endpoint, the prefix of the prompt that [LMCache](https://github.com/LMCache/LMCache)
can supply to it and the tier of each chunk. The plugin is for LMCache in multiprocess mode:
one LMCache server on each node, shared by the vLLM pods of the node, and one coordinator
that holds the directory of all chunk keys.

The plugin keeps an index of chunk placements: which server holds each chunk key in its
memory (`l1`), in a storage adapter (`l2`), or can get it from another server (`p2p`). For
each request it does these steps:

1. It reads the token IDs from `token-producer`.
2. It splits the tokens into chunks of `chunkSize` and hashes them with the LMCache chained
   blake3 hash. The result is the chunk keys that LMCache uses.
3. It finds the node of each endpoint from the `Topology` attribute, and the LMCache server
   that registered for that node. Without a `Topology` attribute it uses the server whose IP
   is the node address of the endpoint.
4. It reads the keys in the index in the order LMCache reads its tiers, and stops at the
   first chunk that no tier holds.
5. It writes a [`ResidencyMatchInfo`](../../../datalayer/attribute/lmcache/README.md) on
   each endpoint.

The lookup cost does not depend on the number of keys in the index. It depends on the
number of chunks in the prompt and on the number of LMCache servers.

## Feeds

The index has two feeds.

- **Directory snapshot.** `GET /directory/keys` and `GET /instances` on the coordinator
  give all keys and all registered servers. The plugin reads the first snapshot in the
  background at start.
- **Event topic.** The Kafka topic of LMCache cache events gives each store and each
  delete. This is the default configuration. Set `kafkaBootstrapServers` to use it.

With the event topic, the plugin reads the full directory only for one of these reasons,
which it looks for at each `pollInterval`:

- No snapshot was successful.
- The event stream of a server has a sequence gap.
- The key count of the directory and the key count of the index are different by more than
  `keyCountTolerance`. The count comes from one page of one key.
- The last snapshot is older than `resyncInterval`.

Events that arrive during a snapshot are applied again after the snapshot replaces the
index, so a delete that arrives during the read is not lost.

Without `kafkaBootstrapServers`, the snapshot is the only feed and each `pollInterval` is a
full read of the directory. The read time increases with the number of keys. Use this
configuration only where no broker is available.

If the coordinator or the broker is not available at start, the EPP starts. Until a
snapshot is successful, each `ResidencyMatchInfo` has `NoData` set.

## Parameters

- `coordinatorURL` (string, required): URL of the LMCache coordinator.
- `kafkaBootstrapServers` (string, optional): Comma-separated Kafka brokers of the event
  topic. Empty: snapshot polling only.
- `topic` (string, optional, default: `lmcache-cache-events`): Event topic.
- `consumerGroup` (string, optional, default: `llm-d-epp-<hostname>`): Kafka consumer
  group. Each EPP replica must have its own group, because each replica keeps a full index.
- `pollInterval` (duration, optional, default: `60s` with Kafka, `1s` without): Time
  between checks with Kafka, or between snapshots without. `0` stops polling after the
  first snapshot.
- `resyncInterval` (duration, optional, default: `10m`): With Kafka only. Maximum age of
  the last snapshot. `0` makes each `pollInterval` a full snapshot.
- `keyCountTolerance` (float, optional, default: `0.01`): With Kafka only. Part of the key
  count, from 0 to 1, by which the directory and the index can be different.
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
  them. Empty accepts all L2 placements.
- `staleAfter` (duration, optional, default: `30s` with Kafka, three times `pollInterval`
  without): Time without an event after which the placements of a server are reported as
  `Unknown`.
- `topologyProducerName` (string, optional): `topology-extractor` instance that supplies
  the `Topology` attribute. Empty selects the default instance.
- `serverMetricsPort` (int, optional, default: `0`): HTTP metrics port of the LMCache
  servers. When set, the plugin polls the retrieve and store operations in flight on each
  server and reports them in `ResidencyMatchInfo`. `0` turns the poll off.
- `serverMetricsInterval` (duration, optional, default: `500ms`): Time between those polls.

## Configuration

```yaml
plugins:
  - type: token-producer
    parameters:
      modelName: model-name
      vllm:
        url: http://render:8000
  - type: topology-extractor
  - type: lmcache-residency-producer
    parameters:
      coordinatorURL: http://lmcache-coordinator.lmcache.svc.cluster.local:9300
      kafkaBootstrapServers: kafka.lmcache.svc.cluster.local:9092
      modelNames:
        model-name: /models/model-name
      l2Order: [fs_native]
      serverMetricsPort: 8080
```

## Deployment Requirements

- `token-producer` must render tokens exactly as the serving model does. The plugin
  requires exact tokens and gives no result for an estimate.
- The EPP must reach the coordinator, the brokers and, with `serverMetricsPort`, the IP that
  each LMCache server registered with the coordinator.
- Each LMCache server must register the name of its node, or have an ID that ends with the
  node name, or have the node address as its IP.
- `chunkSize` and the model names must be equal to the values of the LMCache servers. A
  model name or an `l2Order` entry that the last snapshot does not contain is logged and
  counted in `llm_d_epp_lmcache_residency_config_missing`.

## Limits

The plugin is `Alpha`. The index is in the memory of each EPP replica and has no size
limit. The evidence for the plugin comes from a pool of 8 pods on 2 nodes with 2 LMCache
servers and up to 50,000 keys.

## Metrics

- `llm_d_epp_lmcache_residency_produce_duration_seconds`: time to hash the prompt and read
  the index, per request.
- `llm_d_epp_lmcache_residency_requests_total`: requests by `result` (`hit`, `miss`,
  `no_index`).
- `llm_d_epp_lmcache_residency_skips_total`: lookups with no result, by `reason`
  (`no_model`, `no_server`, `unknown_server`).
- `llm_d_epp_lmcache_residency_index_keys`, `llm_d_epp_lmcache_residency_index_servers`:
  size of the index.
- `llm_d_epp_lmcache_residency_config_missing`: configured names that the last snapshot
  does not contain, by `kind` (`model`, `l2_adapter`).

See [LMCache residency and TTFT scorer](../../../../../../../docs/metrics.md#lmcache-residency-and-ttft-scorer).

## Related Documentation

- [LMCache TTFT Scorer](../../../scheduling/scorer/lmcachettft/README.md)
- [LMCache Attributes](../../../datalayer/attribute/lmcache/README.md)
- [Precise Prefix Cache Producer](../preciseprefixcache/README.md)
