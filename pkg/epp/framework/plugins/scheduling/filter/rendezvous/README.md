# Multi-cluster Rendezvous Filter

**Type:** `multicluster-rendezvous-filter` (Alpha: needs `--allow-experimental-plugins=true`)

Keeps each conversation on one cluster of a multi-cluster hub. Clusters take
conversations in proportion to their ready pods; a conversation moves only when
its cluster is full or down. Only moved conversations are stored, in memory per
hub replica, and shared with the other hub replicas when the data layer has a `CrossReplicaSyncer`.

## Decision

| Step | Rule |
| --- | --- |
| 1. Key | The `agent-identity` attribute (set by the [agent-identity](../../../requesthandling/requestheader/agentidentity/README.md) plugin from agent session headers: Claude Code, OpenCode, Codex), then `x-session-id`, else the conversation up to its first user message ([rendezvous.Key](../../util/rendezvous/rendezvous.go)). No key: the pinned cluster if it has room, else all clusters with room (the scorers pick). |
| 2. Moved | A key that spilled earlier goes to its spill cluster while it has room. |
| 3. Pin | A tenant (`x-llm-d-inference-fairness-id`) in a cluster's `pins` label goes there. |
| 4. Hash | Weighted rendezvous hash; weight = ready pods (`llm_d_epp_ready_endpoints`; unreported: 1; 0: excluded) times the cluster's `weight` label. A cluster added, removed or reweighted moves only its own keys. |
| 5. Spill | Home has no room: the filter returns all clusters with room, the scorers pick, and `PreRequest` keeps the pick until unused for `stickTtlSeconds`. |
| 6. No room anywhere | A spilled conversation stays put; others stay home unless home is down or has no ready pods. |

## Room

A cluster has room when it has ready pods, its metrics are at most `maxMetricsAgeSeconds` (default 30 s) old, and
the room check does not mark it full. The default room check (replaced by `guardPluginName`):

- **With flow control** (`llm_d_epp_flow_control_*`): a cluster is full when a band of the request's priority or higher has any of:
  - a mean wait (last 30 s, over requests dispatched, expired or cancelled while queued) above `maxWaitSeconds`
  - held requests with no dispatch for `maxWaitSeconds`
  - a predicted wait for a new request (requests held divided by requests dispatched per second) above `maxWaitSeconds`
- **Without flow control**: full when the average vLLM queue per pod reaches `maxQueue`.

Also:

- Ready-pod changes are held before they apply, per hub replica; see the
  [extractor README](../../../datalayer/extractor/metrics/README.md#multi-cluster-support).
- The scrape interval (default 50 ms) must stay well below `maxWaitSeconds`.
- `maxWaitSeconds` must stay below the spokes' flow control queue TTL and any client or gateway request timeout.
  An expired or cancelled request counts as a wait of about its TTL or timeout, so with a lower one the mean-wait check never fires and only the no-dispatch and predicted-wait checks can mark the cluster full.
- A cluster EPP with several replicas behind one Service is read one replica at a time. When the scrape
  connection moves to another replica, the predicted wait can read low for up to 30 s.
- `multicluster-metrics-extractor` is required, or the config fails at startup.
- Room comes from metrics only. To also move conversations off a cluster whose requests fail (for example its
  coordinator is down or its cert is bad), put [`endpoint-health-filter`](../endpointhealth/README.md) first in the
  profile, with `pollSource: metrics-source`. It drops a cluster after 5 consecutive 502/503 responses, and readmits it after 30 s.
- Give the hub the clusters' objectives with `--objectives-file`; otherwise every request is priority 0.
- With active-active replicas, set `dataLayer.crossReplica` so the replicas share the moved table. Each replica
  publishes, per cluster, its entries for that cluster with their last use, and copies newer entries from the
  others, off the request path with the `redis` syncer, else at most once a second on it. The hub runs no peer
  discovery, so the EPP rejects `p2p-syncer` at startup. The newest entry for a conversation wins, and a moved conversation that goes back home
  keeps an entry that outranks the move. Without a syncer the table is per replica, and a spilled conversation
  can return home on another replica (measured: 30-60% of spilled sessions); then run one replica, or
  active-passive (chart `router.epp.haMode: priority-routing` with `router.proxy.mode: service`; measured: 0%).

## Parameters

| Parameter | Default | Description |
| --- | --- | --- |
| `maxWaitSeconds` | `10` | Flow-control wait limit. Must be > 0. |
| `maxQueue` | `4` | vLLM queue-per-pod limit, for clusters without flow control. Must be > 0. |
| `stickTtlSeconds` | `1800` | Time a spilled conversation stays after its last turn; `0`: returns once home has room. At most one year. |
| `maxMetricsAgeSeconds` | `30` | A cluster whose metrics are older is down. Lower fails over faster when a cluster router stops; too low marks a slow scrape as down. Must be > 0 and at most 3600. |
| `guardPluginName` | none | A fail-closed filter replacing the built-in room check; excludes `maxQueue` and `maxWaitSeconds`. |

Cluster labels (in `clusters.yaml`):

- `pins`: comma-separated tenants for that cluster.
- `weight`: multiplies the cluster's ready pods, for pods of different capacity (default 1). `0` excludes the cluster like 0 ready pods. Any other value than 0 or a number from 0.001 to 1000 fails the startup, and on a reload discovery logs an error and skips that cluster. For example, if a GB200 pod serves about 2.5 times what an H100 pod serves, give the GB200 cluster `weight: "2.5"`. Changing it moves conversations, and they lose their KV cache.

## Metrics

`llm_d_epp_multicluster_rendezvous_decisions_total{cluster, decision}` counts requests by decision (`home`,
`pin`, `kept`, `spill`, `failover`); `llm_d_epp_multicluster_rendezvous_moved_entries` is the size of the moved
table, including moved conversations that went back home. The spill rate per cluster is `rate(...{decision="spill"}[5m])`.

## Example

Use TTFT and KV-cache scorers. TTFT is observed per cluster from streamed responses the hub routes and
includes the cluster's flow-control wait; until a cluster has observations, KV-cache use ranks it. Behind
flow control the vLLM queue stays near 0, so `multicluster-queue-scorer` only suits clusters without it.

```yaml
plugins:
- type: multicluster-file-discovery
  name: discovery
  parameters: {path: /etc/epp/clusters/clusters.yaml, watchFile: true}
- type: multicluster-metrics-data-source
  name: metrics-source
  parameters: {scheme: http}   # the cluster routers' metrics port
- type: multicluster-metrics-extractor
  name: metrics-extractor
- type: endpoint-health-filter       # drops a cluster whose requests fail (502, 503)
  name: health
  parameters: {pollSource: metrics-source}
- type: agent-identity               # keys agent sessions by their session header
- type: multicluster-rendezvous-filter
  name: rendezvous
- type: latency-observer-producer-hub
  name: ttft-observer
  parameters: {intervalDuration: 1s, minRequests: 10}
- type: latency-observation-scorer-hub
  name: ttft
  parameters: {ttftPercentilesProducerName: ttft-observer}
- type: multicluster-kv-cache-utilization-scorer
  name: kv-cache
- type: max-score-picker
  name: picker
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: health
  - pluginRef: rendezvous
  - {pluginRef: ttft, weight: 1}
  - {pluginRef: kv-cache, weight: 1}
  - pluginRef: picker
dataLayer:
  discovery:
    endpoints:
      pluginRef: discovery
  sources:
  - pluginRef: metrics-source
    extractors:
    - pluginRef: metrics-extractor
  - pluginRef: ttft-observer
```

The key, hash and guard lookup are shared with the
[DisaggregatedSet rollout screener](../../../requesthandling/screener/disaggregatedsetrollout/README.md).
