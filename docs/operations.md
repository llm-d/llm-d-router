# llm-d Router Container Sizing Guide

This guide provides resource sizing recommendations and high availability (HA) operational guidance for both the Endpoint Picker (EPP) and the Envoy Proxy containers in the llm-d Router. Sizing recommendations are based on empirical benchmark results under various agentic and high-throughput workloads.

---

## 1. Endpoint Picker (EPP) Sizing

The EPP acts as the routing intelligence engine. Its resource usage scales primarily with the total request rate (throughput), the complexity of prefix cache matching configuration, and the number of model-serving pods.

### Sizing Recommendations

#### CPU Allocation
- **Rule of Thumb**: For large agentic workloads (approximately 100k input tokens), size CPU by request rate and output length. The suggested allocation is about twice the measured peak. The 1k figure was measured at 50 and 100 requests/second, and the others at 50 requests/second:

  | Output Tokens | Measured Peak (Cores per Req/s) | Suggested Allocation (Cores per Req/s) |
  | :--- | :--- | :--- |
  | 1k | 0.08 | 0.15 |
  | 5k | 0.30 | 0.6 |
  | 10k | 0.45 | 0.9 |

- **Scaling Behavior**: CPU utilization scales linearly with the request rate, and increases with both the input prompt size and output token length. Streamed response chunks pass through the EPP, so long outputs add CPU for the whole response.
- **Prefix Matching Overhead**: `maxPrefixTokensToMatch` had little effect on peak CPU in the [reference benchmarks](#performance-reference-data). With 100k-token prompts, raising the limit from 4,096 to 32,768 or 100,000 tokens changed peak EPP CPU by 6% or less.
- **Idle CPU Scaling**: Idle CPU usage of the EPP container scales with the number of model-serving pods in the cluster due to continuous metric scraping. With the default 50 ms `--refresh-metrics-interval` and simulated model servers, idle CPU was about **0.02 cores** with 5 pods, **0.1 cores** with 25 pods, and **0.4 cores** with 100 pods.

#### Memory Allocation
- **Base Memory**: EPP memory usage is relatively low and stable with small output token requests, but scales with the number of concurrent inflight requests.
- **Inflight Requests Impact**: Memory usage increases with the number of concurrent inflight requests and the output (decode) token length.
- **Flow Control Queues**: With flow control enabled, requests that cannot dispatch
  under saturation are buffered in EPP memory, including their request bodies. The buffered volume
  is bounded per priority band by `priorityBands[].maxRequests` and `maxBytes` (default 1G). An
  unset `maxRequests` follows the pool's live intake request capacity (scale with replicas and
  per-pod engine limits), falling back to 5000 when no capacity is reported, and an explicit value
  is authoritative. `defaultPriorityBand` sets both as a template for bands you do not list; budget
  for the sum of the per-band `maxBytes` limits of the priority levels your traffic actually uses,
  on top of the inflight-request sizing above. The global `flowControl.maxRequests` follows the same
  live capacity when unset (unlimited when no capacity is reported). The global `flowControl.maxBytes`
  defaults to half of `--request-body-memory-limit`, the budget that queued request bodies stay
  charged to, so flow control rejects at that limit, with a `Retry-After` hint, before the budget
  turns new requests away at intake. Lower
  these limits (or set a shorter `defaultRequestTTL`) to trade queueing for earlier shedding. A
  `noEndpointRequestTTL` sized for a cold start holds bodies for that whole budget while the pool is
  empty, so the band caps, not the budget, become what bounds queue memory during a scale-from-zero.
- **Sizing Guidelines**:
  - With 100k-token prompts, allow about **2.5 MiB per inflight request**. Peak EPP memory grew by about 2 to 2.5 MiB per inflight request with about 60 to 640 inflight requests, and by about 1.5 MiB with about 3,150.
  - Estimate inflight requests as the request rate multiplied by the average response time. For example, 50 requests/second with a 60-second response time is about 3,000 inflight requests, or roughly **7.3 GiB** before headroom. A benchmark with about 3,150 inflight requests peaked at **4.79 GiB**.
  - With a 1 ms inter-token latency, the simulated model servers finish a 1k-token response in about 1.8 seconds and a 10k-token response in about 13 seconds. Slower model servers keep more requests inflight and need more memory: at 50 requests/second with 5k output tokens, raising the inter-token latency from 1 ms to 12 ms raised peak EPP memory from 0.71 to 4.79 GiB.

#### Scaling Modes (Active-Active vs. Active-Passive)
The EPP's scaling behavior and effectiveness are highly dependent on the configured high availability (HA) mode (see [Section 4. High Availability (HA)](#4-high-availability-ha) for configuration details):

- **Active-Passive Mode**: Traffic routes to primary EPP replica(s) serving Envoy external processing (`ext-proc`) requests while standby replicas remain available for failover.
  - **Sizing Impact**: Scaling standby replicas (or total replica count under single-leader election) does **not** increase the overall EPP throughput capacity or impact resource sizing, as only the active primary replica(s) handle requests.
  - **Failover Trade-off**: [Priority Routing](#priority-routing-standalone-service-mode) and [GKE Preferred Backends](#gke-preferred-backends-gateway-mode) are recommended over lease-based leader election because they keep standby EPP pods warm and synced; see [Leader Election and Fail-Open](#leader-election-and-fail-open) for switchover timing and fail-open behavior details.
- **Active-Active Mode**: Multiple EPP replicas actively share and load-balance incoming requests, providing **near-linear throughput scaling**:

  | Replicas | Scaling Factor |
  | :--- | :--- |
  | 1 | 1.0x |
  | 2 | 2.0x |
  | 3 | 2.7x |
  | 4 | 3.5x |

  - **Note (Flow Control)**: Flow control queues and fairness accounting are per replica. In
    Active-Active mode, priority and fairness are enforced only within each replica's share of the
    traffic, and the queue capacity limits apply per replica, so the fleet-wide queued volume scales
    with the replica count. Whether the dispatch limit covers all replicas depends on the saturation
    detector and the cross-replica syncer; see
    [Multiple active replicas](../pkg/epp/flowcontrol/README.md#multiple-active-replicas).
  - **Plugin Compatibility**: EPP replicas do not share routing state by default. Active-Active mode works out of the box with stateless schedulers (`random-picker`), header-based session affinity (`session-affinity-filter` with `strategy: encoded_endpoint_header`), and plugins that read metrics from backend model servers. With a configured `CrossReplicaSyncer` (`redis-syncer` or `p2p-syncer`), `inflight-load-producer`, `approx-prefix-cache-producer`, `multicluster-rendezvous-filter`, and `flowControl.crossReplica` consumers share state across replicas; `disaggregatedset-rollout-screener` requires `redis-syncer` for request-level `GetOrSet` coordination unless `revisionGating.disableCoordination: true` or `revisionGating.localCoordination: true`. See [Synced vs. Unsynced State](#synced-vs-unsynced-state) for the full plugin inventory.
  - For more technical details and context on EPP replica state sync and scaling limitations, see [Issue #1290](https://github.com/llm-d/llm-d-router/issues/1290).

##### Sharing in-flight load with Redis (Alpha)

Choose active-active with the syncer when several EPP replicas must handle traffic
concurrently and the routing plugins need peer in-flight load or shared approximate
prefix state. Use leader election when one active EPP has sufficient capacity and
the scheduling profile relies on local state that the syncer does not cover, such
as flow-control queues.

In the official charts, set `router.epp.haMode: all-active` with
`router.epp.crossReplica.enabled: true` and configure an external Redis address.
The mode disables leader election, the key enables the Alpha `redis-syncer`
plugin, and both `router.epp.replicas > 1` and `router.epp.autoscaling` are
supported. `crossReplica.enabled` selects no mode: without one the render
fails. Redis **7.4 or newer** must be provisioned separately;
the chart does not deploy it. For values and Secret-based authentication, see
[Active-active with Redis synchronization](../config/charts/README.md#active-active-with-redis-synchronization-alpha).

The `inflight-load-producer` shares its per-endpoint load when
`syncCrossReplicaState` is true (the default). Consumers such as
`active-request-scorer` and `token-load-scorer` can use that shared view.
The `approx-prefix-cache-producer` shares a capped recent window of prefix
hashes the same way when `syncCrossReplicaState` is true (the default).
Configuring a syncer does not change the scheduling profile or synchronize
flow-control queues or fairness accounting.

Load sharing is eventually consistent. Replicas can make simultaneous decisions
before receiving each other's updates; this does not provide an atomic
cluster-wide admission quota. Request-level `GetOrSet` coordination does not
reserve capacity across different requests.

How fresh the shared view is affects scheduling. With `redis-syncer`, each
replica publishes every `syncInterval` and refreshes its copy of the other
replicas' load only when it publishes, so the peer part of a score can be up to
about two intervals old. During a burst, every replica then reads the same peer
load and sends its requests to the same endpoints. In the measurements on
[#3440](https://github.com/llm-d/llm-d-router/issues/3440), `active-request-scorer`
with bursty arrivals had a higher TTFT p99 at the default `200ms` interval than
with no syncer. To route bursty traffic with shared in-flight load, keep the
shared view fresh: use
[`p2p-syncer`](../pkg/epp/framework/plugins/datalayer/cross_plugin/p2p/README.md)
with an interval such as `20ms`, where a peer applies a change one `syncInterval`
plus one network hop after it happens, or run `redis-syncer` with an interval of
a few milliseconds and plan for the extra EPP and Redis CPU. `p2p-syncer` is
Alpha, needs peer discovery, and does not support request-level `GetOrSet`
coordination.

During a Redis outage, EPP can start, and it keeps scheduling with the last peer
state it read, plus its own live load, until Redis is reachable again. An EPP
that has not read peer state yet uses local load only. Request-level
coordination calls return Redis errors. Set `stateTTL` above the observed interval between
successful endpoint refreshes, including latency variation; see the
[Redis syncer README](../pkg/epp/framework/plugins/datalayer/cross_plugin/redis/README.md)
for transport restrictions and publisher timing.

##### Approximate prefix cross-replica sync cost (microbenchmarks)

These numbers are in-process Go benchmarks (`go test -bench`), not full-cluster
llm-d-simulator runs. They isolate CPU on the request path and Redis publish
latency against miniredis. Production Valkey/Redis adds network RTT to publish
and read misses; the publisher runs off the request path on the cross-replica
sync interval (default `200ms`, `publishTimeout` default `1s`).

**Request-path `Produce` (96 decode pods, `sharedPrefix` layout, Apple M5 Pro):**

Default window budget is `maxSyncedTokens` = 2_000_000 (31250 hashes at
`blockSizeTokens` = 64), matching `lruCapacityPerServer`. Steady-window
fixture is 4 prompts filling that budget (same shape as the earlier 256-hash
bench, scaled up).

| Mode | Median of 5 | Allocs/op | Relative to sync off |
| --- | ---: | ---: | ---: |
| `syncCrossReplicaState=false` | 37 µs | 424 | 1.0x |
| Syncer configured, empty peer window | 40 µs | 424 | 1.06x |
| Syncer configured, steady peer window (default budget, already merged) | 38 µs | 520 | 1.03x |

Empty-window overhead is a `syncerActive` check plus a miss on the optional
attribute. Steady-state merge skips work when the sync attribute digest is
unchanged (Peek + cached `ContentDigest`), so cost stays near sync-off.
A changed digest builds the local key set and the peer prompt keys. Indexer `Add` runs for prompts that are new.
Reproduce with:

```bash
go test ./pkg/epp/framework/plugins/requesthandling/dataproducer/approximateprefix/ \
  -run='^$' -bench=BenchmarkProduceCrossSync -benchmem -count=5
```

**`redis-syncer` publish/read (miniredis, same host):**

| Operation | Payload | Median of 5 |
| --- | --- | ---: |
| `Set` (publish) | 4 prompts × 64 hashes (default window shape) | 47 µs |
| `Set` (publish) | 1 prompt × 256 hashes | 48 µs |
| `Set` (publish) | 8 prompts × 256 hashes | 88 µs |
| `Get` (cached peer aggregate) | after prior `Set` | 0.40 µs |

Reproduce with:

```bash
go test ./pkg/epp/framework/plugins/datalayer/cross_plugin/redis/ \
  -run='^$' -bench='BenchmarkSyncer(Set|Get)' -benchmem -count=5
```

Operational takeaways:

- Steady peer windows are cheap on the request path when the attribute is
  unchanged; cost spikes when the window slides (novel peer prompts). Prefer
  sizing `maxSyncedTokens` for publish payload and hit-rate, not for steady CPU.
- Publish latency is on the sync interval, not in `Produce`. Keep `stateTTL`
  above the refresh interval plus observed publish RTT (include Redis/Valkey
  network time in cluster measurements).
- Redis/Valkey must support hash-field TTL (`HPEXPIRE`: Redis 7.4+ or Valkey 9+).

### Performance Reference Data

The following tables present empirical benchmark results for EPP running with llm-d-inference-sim simulating Qwen/Qwen3-8B. They are a baseline for `main` at commit [`e61feabb`](https://github.com/llm-d/llm-d-router/commit/e61feabb02b93397db092aef4b7d02971ad968b7).

| Setting | Value |
| :--- | :--- |
| Topology | Standalone, Envoy in `sidecar` mode, 1 EPP replica |
| EPP node | AWS `c7i.24xlarge` (96 vCPU), no CPU limits on the EPP or Envoy containers |
| Envoy | `envoyproxy/envoy:distroless-v1.40.2`, `--concurrency 32` |
| EPP plugins | `queue-scorer`, `kv-cache-utilization-scorer`, `approx-prefix-cache-producer`, `prefix-cache-scorer`, `no-hit-lru-scorer` |
| EPP flags | `--v=1`, `--tracing=false`, default `--refresh-metrics-interval` (50 ms) |
| Router values | [`optimized-baseline.yaml`](https://github.com/llm-d/llm-d-router/blob/e61feabb02b93397db092aef4b7d02971ad968b7/test/perf/config/router-configs/optimized-baseline.yaml) with `v: 1`, EPP requests of 64 CPU / 64 GiB with a 128 GiB memory limit, and `maxPrefixTokensToMatch` from the tables below |
| Model servers | `llm-d-inference-sim:v1.1.0` from [`llm-d-sim-deployment.yaml`](https://github.com/llm-d/llm-d-router/blob/e61feabb02b93397db092aef4b7d02971ad968b7/test/perf/config/llm-d-sim-deployment.yaml) without the `vllm-render` container. Inter-token latency is 1 ms unless a table says otherwise, and prefill latency is 5 ms plus 4 us per token |
| Load generator | `inference-perf:v0.6.0`, based on [`shared_prefix_100k-1k-10qps.yaml`](https://github.com/llm-d/llm-d-router/blob/e61feabb02b93397db092aef4b7d02971ad968b7/test/perf/config/shared_prefix_100k-1k-10qps.yaml): streaming completions at a constant rate for 300 seconds after a 15-second warm-up, with `ignore_eos: true` |
| Prompts | 95k shared system tokens and 5k question tokens, 150 prefix groups with 5 prompts each |

Each row is one run. Peak CPU and memory are the highest `kubectl top` readings, sampled every 10 seconds. All requests in these runs succeeded.

#### Throughput and Prefix Block Sizing
This table shows peak CPU and memory utilization for EPP under a 100k token workload with 1k output tokens when using approximate prefix caching. The P50 column is the upper bound of the histogram bucket that contains the median.

| Configuration | Model-Serving Pods | Request Rate (Req/s) | maxPrefixTokensToMatch | Peak CPU (Cores) | Peak Memory (GiB) | Scheduler P50 Latency (s) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Small Prefix Match | 5 | 5 | 4096 | 0.44 | 0.11 | 0.0001 |
| Large Prefix Match | 5 | 5 | 100000 | 0.44 | 0.12 | 0.0001 |
| Small Prefix Match | 100 | 100 | 4096 | 7.89 | 0.43 | 0.0002 |
| Large Prefix Match | 100 | 100 | 100000 | 7.48 | 0.41 | 0.0002 |

#### Output Length and Prefix Matching Complexity
This table shows EPP peak resource usage at a constant request rate of 50 requests/second across 50 model-serving pods with a 100k input token workload, varying the output token length, the inter-token latency of the model servers, and the `maxPrefixTokensToMatch` configuration. The 12 ms run held about 3,150 inflight requests.

| Input Tokens | Output Tokens | Inter-Token Latency (ms) | maxPrefixTokensToMatch | Peak CPU (Cores) | Peak Memory (GiB) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 100k | 500 | 1 | 4096 | 2.88 | 0.21 |
| 100k | 500 | 1 | 32768 | 2.76 | 0.19 |
| 100k | 1000 | 1 | 4096 | 3.70 | 0.24 |
| 100k | 1000 | 1 | 32768 | 3.72 | 0.25 |
| 100k | 5000 | 1 | 16384 | 14.96 | 0.71 |
| 100k | 5000 | 12 | 16384 | 13.99 | 4.79 |
| 100k | 10000 | 1 | 8192 | 22.29 | 1.24 |

---

## 2. Envoy Proxy Sizing (Standalone Mode)

Standalone mode supports two Envoy proxy topologies. In the default `sidecar` mode, each EPP pod includes one proxy container, so the EPP replica count also determines the proxy replica count. With `router.proxy.mode: service`, the proxy runs in a separate Deployment and Service. Set `router.proxy.replicas` to scale service-mode proxies independently from EPP:

```yaml
router:
  proxy:
    mode: service
    replicas: 3
```

Sizing each Envoy proxy container depends primarily on the request throughput handled by that replica and the request and response payload size. The `router.proxy.resources` setting applies to each proxy container in either topology.

### Sizing Recommendations

#### CPU Allocation
- **Scaling Behavior**: Envoy's CPU usage scales with the number of output tokens streamed per second. With 100k-token prompts and about one token per streamed chunk, peak usage was about **0.05 to 0.065 cores per 1,000 output tokens/second**.
- **Sizing Guidelines**:
  - For lower throughput (e.g., 10 requests/second or less with 100k/1k tokens), **1 to 2 CPU cores** is sufficient (peak usage observed at **0.51 cores**).
  - For higher throughput of large contexts (e.g., 100 requests/second with 100k/1k tokens), allocate at least **8 CPU cores** (peak usage observed at **5.15 cores**).
  - For long outputs (e.g., 50 requests/second with 100k/10k tokens), allocate at least **32 CPU cores** across the Envoy replicas (peak usage observed at **22.78 cores**).
- **Worker Threads**: The standalone chart starts Envoy with `--concurrency 8`, which limits request processing to about 8 cores. To use more in one container, set a higher `--concurrency` in `router.proxy.args`. This setting replaces the full argument list, so include the other default arguments.

#### Memory Allocation
- **Sizing Guidelines**: Envoy's memory footprint is primarily influenced by the number of concurrent active connections and buffer sizes. Allocate at least **2 GiB of memory**. In the 100k-token runs, peak usage was **0.2 GiB or less** with a 1 ms inter-token latency and **0.41 GiB** with about 3,150 inflight requests.

### Performance Reference Data

The following table presents empirical benchmark results for the Envoy proxy container in Standalone Mode under different workloads. The rows come from the same runs as the [EPP tables](#performance-reference-data), plus one run at 10 requests/second. Where two runs differ only in `maxPrefixTokensToMatch`, the row shows the higher value.

| Input Tokens | Output Tokens | Inter-Token Latency (ms) | Throughput (Req/s) | Peak CPU (Cores) | Peak Memory (GiB) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 100k | 1k | 1 | 10 | 0.51 | 0.10 |
| 100k | 1k | 1 | 50 | 2.54 | 0.12 |
| 100k | 1k | 1 | 100 | 5.15 | 0.17 |
| 100k | 5k | 1 | 50 | 13.97 | 0.15 |
| 100k | 5k | 12 | 50 | 16.00 | 0.41 |
| 100k | 10k | 1 | 50 | 22.78 | 0.19 |

---

## 3. Helm Configuration Example

For deployments managed via Helm (such as using the `llm-d-router-standalone` chart), both the EPP and the Envoy proxy container resource requests and limits can be configured in a custom values file, such as `resource_overrides.yaml`.

Below is an example `resource_overrides.yaml` snippet configured to support a throughput of up to 50 requests/second for 100k/1k agentic requests in Standalone Mode:

```yaml
router:
  # Endpoint Picker (EPP) Container Resources
  epp:
    resources:
      requests:
        cpu: "8"
        memory: "8Gi"
      limits:
        memory: "16Gi"

  # Envoy Proxy Container Resources
  proxy:
    resources:
      requests:
        cpu: "8"
        memory: "2Gi"
      limits:
        memory: "4Gi"
```

To apply these values during deployment, run the Helm install or upgrade command with your custom values file:

```bash
helm install optimize-baseline ./config/charts/llm-d-router-standalone -f resource_overrides.yaml
```

---

## 4. High Availability (HA)

For end-to-end operator walkthroughs of mode selection, failover behavior, and cluster rollout practices, see the [llm-d Router High Availability guide](https://github.com/llm-d/llm-d/blob/main/docs/operations/components/router-high-availability.md). For full Helm chart value tables, see [config/charts/README.md](../config/charts/README.md). This section documents router-internal HA mechanics, plugin state synchronization, health probing, and chart snippets.

The router supports multiple High Availability (HA) modes:

1. **Fully Active-Active**: Multiple EPP replicas run concurrently and share load across all instances. Suitable when scheduling algorithms and plugins do not require unified state across pods or there is a synchronization mechanism in place; see [Active-Active Mode](#active-active-mode).
2. **Active-Passive**: Traffic routes to a single primary replica set while standby replicas remain available for failover.
   - **Priority Routing (Standalone Service Mode, Recommended)**: Uses Envoy Priority Routing and local outlier detection to route traffic to primary EPP pods and shift to warm standby pods on connection failure; see [Priority Routing (Standalone Service Mode)](#priority-routing-standalone-service-mode).
   - **GKE Preferred Backends (Gateway Mode, Recommended on GKE)**: Uses GKE `GCPBackendPolicy` (`PREFERRED` and `DEFAULT` tiers) and `HealthCheckPolicy` for warm-standby failover and rate/capacity spillover; see [GKE Preferred Backends (Gateway Mode)](#gke-preferred-backends-gateway-mode).
   - **Leader Election with Fail-Open**: Uses Kubernetes `coordination.k8s.io/Lease` coordination so only the elected leader serves inference extension requests while standby pods remain out of rotation until acquiring the lease; see [Leader Election and Fail-Open](#leader-election-and-fail-open).

### Upgrading the EPP

Use this procedure for EPP **Deployment** upgrades in the standalone and gateway
charts. For `priority-routing` and `gke-preferred-backends`, see
[Upgrading a StatefulSet Mode](#upgrading-a-statefulset-mode).
For changes that reload in place, see [Hot reload scheduling profiles](../config/charts/README.md#hot-reload-scheduling-profiles).

#### Check the target release

Use the target version of the installed chart. Supply the complete configuration
in `values.yaml`, including the target EPP image. If the release relied on the
chart to infer its HA mode, [set `router.epp.haMode` explicitly](../config/charts/README.md#migrating-to-an-explicit-routerepphamode)
before rendering the upgrade.

Record the last working Helm revision and the current EPP pods.
The example uses the standalone chart with `router.inferencePool.create: false`.
For either chart, use the EPP Deployment name and the selector from the
`SELECTOR` column of its wide output.

```bash
ns=default
release=my-router
chart=./config/charts/llm-d-router-standalone
epp=my-router-epp
helm history "$release" -n "$ns"
kubectl -n "$ns" get deployment "$epp" -o wide
selector=llm-d-router-standalone=my-router-epp
kubectl -n "$ns" get pods -l "$selector" -L pod-template-hash
helm dependency build "$chart"
helm template "$release" "$chart" -n "$ns" --is-upgrade -f values.yaml
```

Set `revision` to the last working revision and check its update strategy with
`helm get manifest "$release" -n "$ns" --revision "$revision"`. A rollback restores
that strategy. With two `leader-elected` replicas, `maxUnavailable: 1` and
`maxSurge: 0` can [stall the rollback](../config/charts/README.md#multi-replica-epp-and-helm---wait).

Check each rendered EPP Deployment's [update strategy](../config/charts/README.md#epp-update-strategies)
and container arguments. Run `helm upgrade` once per release. If any EPP has
`--ha-enable-leader-election=true`, use the command under
[Upgrade with leader election](#upgrade-with-leader-election). Verify each
Deployment according to its own mode, including [per-role EPPs](../config/charts/README.md#roles-and-the-epp-config).
Monitor requests through the normal client route throughout the rollout.

Schedule a maintenance window for `Recreate`. The gap in EPP scheduling includes
old pod shutdown, replacement startup, any leader election, and endpoint propagation.
A Gateway or separate Envoy service configured for [fail-open](#leader-election-and-fail-open)
can bypass EPP during that gap. An Envoy sidecar exits with its EPP pod, so
requests can fail when no pod is available.

#### Upgrade without leader election

For the default rolling update, reserve capacity for one extra pod even for a
**single replica**. For **all-active**, also check [plugin state sharing](#synced-vs-unsynced-state)
across versions.

```bash
helm upgrade "$release" "$chart" -n "$ns" -f values.yaml --wait --timeout 5m
```

Check the rollout for each EPP without leader election.

```bash
kubectl -n "$ns" rollout status deployment/"$epp" --timeout=5m
```

Expect one Ready pod for a single replica or all desired replicas Ready for
all-active. Verify that the target image serves requests.

#### Upgrade with leader election

Check which pod holds the Lease before starting. Plan for a handover gap even
with the [rolling override](../config/charts/README.md#multi-replica-epp-and-helm---wait).
For multiple replicas, omit `--wait` and options that enable it implicitly
(`--atomic` in Helm 3 or `--rollback-on-failure` in Helm 4). Check the other
release resources separately.

```bash
kubectl -n "$ns" get leases
helm upgrade "$release" "$chart" -n "$ns" -f values.yaml
```

Repeat these checks until the new leader serves traffic and the old pods
exit, or until your upgrade deadline expires. The old leader can still be
Ready when Helm returns.

```bash
kubectl -n "$ns" get deployment "$epp" -o wide
kubectl -n "$ns" get rs,pods -l "$selector" -o wide -L pod-template-hash
kubectl -n "$ns" get leases
kubectl -n "$ns" get endpointslice -l "kubernetes.io/service-name=$epp" \
  -o jsonpath='{range .items[*].endpoints[?(@.conditions.ready==true)]}{.targetRef.name}{"\n"}{end}'
```

Check that all desired replicas are up to date and the old pods have exited.
Match the pods to the target ReplicaSet by `pod-template-hash` and check its
image. The Deployment should have one Ready replica. The Ready endpoint should
name the pod holding the EPP Lease. Send a request and confirm the new leader
processed it in the EPP logs or metrics, since fail-open can mask a routing failure.

#### Roll back

If the rollout stalls or requests still fail after the expected disruption,
restore the recorded revision of the entire Helm release.

```bash
helm rollback "$release" "$revision" -n "$ns"
```

Repeat the checks for the restored mode and image. A rollback that uses
`Recreate` also interrupts EPP scheduling.

### Synced vs. Unsynced State

When running multiple EPP replicas, plugins differ in whether and how they share state across pods:

| Component or Plugin | State Scope | Sync Mechanism and Notes |
| :--- | :--- | :--- |
| `approx-prefix-cache-producer` | Synced (when enabled) | Uses `dataLayer.crossReplica` (`redis-syncer` or `p2p-syncer`) when `syncCrossReplicaState` is `true` (default). Publishes a capped recent window of prompt block hashes per decode endpoint. Both `redis-syncer` and `p2p-syncer` implement `CrossReplicaPeerReader` (`PeerSnapshot`) and import peer windows off the request path; `redis-syncer` also honors `crossReplicaStateTTL` for in-place container restarts. |
| `core-metrics-extractor` | Synced (when enabled) | Uses `dataLayer.crossReplica` when `syncCrossReplicaState` is `true` (default `false`). Publishes the last scrape of each endpoint; for each metric, the other replicas keep the later of that and their own. With `dataLayer.discovery.peers`, one replica scrapes each endpoint, and another takes over when its scrapes stop arriving ([details](../pkg/epp/framework/plugins/datalayer/extractor/metrics/README.md#one-scrape-per-endpoint)). Replicas with different engine configs ignore each other's scrapes. |
| `inflight-load-producer` | Synced (when enabled) | Uses `dataLayer.crossReplica` when `syncCrossReplicaState` is `true` (default). Shares per-endpoint in-flight request and token counts read by `active-request-scorer`, `token-load-scorer`, `utilization-detector` scrape-lag compensation, and `concurrency-detector`. |
| `multicluster-rendezvous-filter` | Synced (when enabled) | Uses `dataLayer.crossReplica` when configured to share moved-conversation entries per cluster across active-active hub replicas (off-path import with `redis-syncer` via `CrossReplicaPeerReader`; request-path merge only for syncers without peer snapshots). Hubs discover clusters with `multicluster-file-discovery`, which runs no peer discovery, so the EPP rejects `p2p-syncer` there at startup. Without a syncer, moved entries stay per replica; run one replica or active-passive mode. |
| `disaggregatedset-rollout-screener` | Coordinated via `GetOrSet` | Uses `CrossReplicaSyncer.GetOrSet` for atomic per-request revision decisions across replicas (required for parallel E/P/D). Requires `redis-syncer`; fails startup with `p2p-syncer` unless `revisionGating.disableCoordination: true` (for sequential P/D), `revisionGating.localCoordination: true` (when one process handles every request of a logical request), or `revisionGating.mode: disabled` on decode. |
| `flowControl.crossReplica` (`peer-demand-holdback-policy`, `concurrency-detector`, pool-wide gauges) | Partially synced | Publishes per-priority-band queued requests, bytes, and dispatching counts via a `CrossReplicaSyncer`. The Helm charts configure it when `router.epp.crossReplica.enabled` and the `flowControl` feature gate are both enabled. `peer-demand-holdback-policy` gates lower priority bands while any peer has higher-priority demand, `concurrency-detector` counts peer dispatching requests as reservations, and each replica exports summed `llm_d_epp_flow_control_replicas_*` gauges. Queues, per-replica queue capacity limits, and intra-band fairness accounting remain per replica. |
| `precise-prefix-cache-producer` | Independent per replica (optional shared Redis index) | Each replica runs its own ZMQ KV-event subscribers; it does not use `dataLayer.crossReplica`. Can share the KV-block index across replicas via `indexerConfig.kvBlockIndexConfig.redisConfig`. Speculative hints (`speculativeIndexing: true`) remain local to each replica. |
| Stateless and model-server-metric plugins (`random-picker`, `session-affinity-filter` and `session-affinity-scorer` with `strategy: encoded_endpoint_header`, `endpoint-attribute-scorer` on model-server metrics, `queue-scorer`, `kv-cache-utilization-scorer`, `lora-affinity-scorer`) | Stateless or scraped from model servers | Safe in active-active mode without a cross-replica syncer because routing decisions rely on request headers or model-server `/metrics` scraped independently by `metrics-data-source`. |
| `predicted-latency-producer` | Local SLO state (optional shared predictor service) | Keeps per-endpoint running-request and TPOT SLO state locally in each EPP replica. With `router.latencyPredictor.mode: service`, all EPP replicas share one training Deployment and shared prediction servers over their Services; in the default `sidecar` mode, training and prediction servers run per EPP pod. |
| `lora-residency-scorer` | Local only | Tracks per-pod LoRA GPU and CPU LRU residency models and adapter demand rates in process memory. |
| `session-state-producer` | Local only | Maintains `SessionStateRegistry` factual history for `agent-identity` sessions in process memory. |
| `session-affinity-filter` and `session-affinity-scorer` with `strategy: session_id` | Local only | Maintains server-side TTL session-to-pod binding maps in process memory. (`session-id-producer` only extracts the session identifier attribute per request.) |
| `latency-observer-producer-hub` | Local only | Keeps a rolling TTFT percentile window from responses observed by that hub replica. |
| `burst-prefix-cache-producer` | Local only | Tracks in-flight prompt-sharing burst windows in process memory. |
| `mm-embeddings-cache-producer` | Local only | Tracks multimodal embeddings cache matches in process memory. |
| `no-hit-lru-scorer` | Local only | Maintains the cold-request pod LRU ordering in process memory. |
| `qos-contract` | Local only | Tracks per-team in-flight concurrency, daily token budget usage, and sliding-window request-rate admissions in process memory. |
| `agent-lineage` | Local only | Maintains a bounded TTL map of session-to-parent lineage links per tenant in process memory. |
| `thunder-agent` | Local only | Tracks per-pod agentic session bindings and KV-cache token footprints (including idle sessions) in process memory. |
| `endpoint-health-filter` | Local only | Tracks per-endpoint poll failure counts, response failure counts, stall timers, and ejection windows in process memory. |
| `retry-avoidance-filter` | Local only | A retry avoids a failed endpoint only on the replica that recorded the failure. |
| `load-snapshot-source` | Local only | Maintains per-endpoint ZMQ `LoadSnapshot` subscribers and latest atomic snapshots in process memory. |

### Disambiguation: Redis Roles and P2P Terminology

Three separate subsystems in the router stack can connect to Redis. They serve different contracts and are configured independently:

| Subsystem | Config Surface | Purpose and Requirements |
| :--- | :--- | :--- |
| `redis-syncer` | `dataLayer.crossReplica` and `flowControl.crossReplica` | Shares EPP cross-replica endpoint state and flow-control band demand, and provides `GetOrSet` request coordination. Requires Redis 7.4+ or Valkey 9+ for hash-field TTL (`HPEXPIRE`). |
| `precise-prefix-cache-producer` | `indexerConfig.kvBlockIndexConfig.redisConfig` | Optional shared KV-block index backend storing block-to-pod mappings for precise prefix lookups. |
| Coordinator `async-broker` | `redis_url` in coordinator pipeline config | Stores queued async requests, results, and tenant quota counters bridging the coordinator to `llm-d-async`; see [Async Broker Step](coordinator_async_broker.md). |

Two unrelated components also use the term P2P:

| Component | Layer | Purpose |
| :--- | :--- | :--- |
| `p2p-syncer` | EPP control plane (TCP port `9005` by convention) | Direct EPP-to-EPP gRPC mesh that shares cross-replica routing state without Redis; requires `dataLayer.discovery.peers` (see [Peer Discovery](peer-discovery.md)). |
| `p2p-source-producer` and vLLM `OffloadingConnector` | Model-server data plane | Coordinates KV-block transfers between prefill and decode model-serving pods over the vLLM `OffloadingConnector` secondary P2P tier (see [Disaggregated Inference Serving](disaggregation.md)). |

### Port 9003 vs. Port 9002 Health Probing

The EPP exposes its gRPC health service (`grpc.health.v1.Health`, plaintext) on `router.epp.grpcHealthPort` (`9003` by default), separate from the `ext_proc` port (`9002`). Port `9003` reports `NOT_SERVING` until the datastore is synced, until the `ext_proc` server is serving, and immediately on SIGTERM while `--drain-timeout` (`45s` by default in standalone Envoy topologies that probe port `9003`) keeps `ext_proc` serving existing streams.

Which port the proxy probes depends on the deployment topology:

| Topology | Probed Port | Drain and Failure Behavior |
| :--- | :--- | :--- |
| Standalone Envoy `sidecar` mode, standalone Envoy `service` mode under `haMode: priority-routing`, standalone Envoy `service` mode under `haMode: all-active` (headless discovery Service), and GKE Gateway mode (including GKE Preferred Backends) | `9003` | Probes detect SIGTERM drain via `NOT_SERVING` within `healthCheckInterval` x `healthCheckUnhealthyThreshold` (`5s` x `2` = `10s` by default in standalone Envoy). In all-active service mode, Envoy also sets `dns_refresh_rate` (`router.proxy.dnsRefreshRate`, default `1s`) and `ignore_health_on_host_removal: true` so terminating pods leave rotation at the first DNS refresh after leaving the headless Service. |
| Standalone Envoy `service` mode under `haMode: none` or `leader-elected` (single-EPP or leader-elected ClusterIP Service) | `9002` | The EPP ClusterIP Service exposes only port `9002` (and `9090` for metrics). Kubernetes readiness stops new connections to a draining pod, but Envoy keeps its existing HTTP/2 connection until EPP exits. |

### Active-Active Mode

To run multiple EPP replicas concurrently with shared in-flight load, configure
active-active mode and the Redis syncer:

```yaml
router:
  epp:
    replicas: 3
    haMode: all-active
    pluginsConfigFile: payload-agnostic.yaml
    crossReplica:
      enabled: true
      redis:
        address: redis.example:6379
```

For Redis provisioning and authentication requirements, see
[Sharing in-flight load with Redis](#sharing-in-flight-load-with-redis-alpha).
For active-active operation without synchronization, omit `crossReplica` and
choose plugins compatible with local state.

#### Isolating the `p2p-syncer` Port

`p2p-syncer` listens on an unencrypted, unauthenticated TCP port (commonly `9005`). Restrict ingress to that port with a `NetworkPolicy` so only peer EPP pods can connect. Because a `NetworkPolicy` with `policyTypes: ["Ingress"]` blocks every port not explicitly listed, include rules for `ext_proc` (`9002`), gRPC health (`9003`), and metrics (`9090`) alongside port `9005`:

```yaml
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata:
  name: epp-p2p-ingress
spec:
  podSelector:
    matchLabels:
      # Default for both gateway and standalone installs (router.inferencePool.create: true).
      # Use llm-d-router-standalone: <release>-epp only when router.inferencePool.create is false.
      llm-d-router-gateway: <release>-epp
  policyTypes: ["Ingress"]
  ingress:
  # Peer-to-peer cross-replica state sync between EPP pods only.
  - from:
    - podSelector:
        matchLabels:
          # Match the same EPP pod label key as spec.podSelector above.
          llm-d-router-gateway: <release>-epp
    ports:
    - port: 9005
      protocol: TCP
  # ext_proc and gRPC health checks from the standalone proxy or Gateway data plane.
  - from:
    - podSelector:
        matchLabels:
          llm-d-router-proxy: <release>-proxy
    ports:
    - port: 9002
      protocol: TCP
    - port: 9003
      protocol: TCP
  # Metrics scraping from monitoring pods.
  - from:
    - namespaceSelector:
        matchLabels:
          kubernetes.io/metadata.name: monitoring
    ports:
    - port: 9090
      protocol: TCP
```

Adjust the selectors for Gateway data-plane pods, external load-balancer health-check CIDR blocks, or sidecar proxy ports if your topology differs. A `NetworkPolicy` takes effect only when the cluster network plugin enforces it.

The listener also closes any connection whose source IP is not a discovered peer's address. This check does not authenticate the sender. If the listener sees a different source address, for example behind an Istio sidecar in REDIRECT mode or on a network that masquerades pod traffic, set `acceptAnyAddress: true` on every replica; the `NetworkPolicy` is then the only access control.

See [Scaling Modes (Active-Active vs. Active-Passive)](#scaling-modes-active-active-vs-active-passive) for throughput scaling factors, flow control scope, and plugin compatibility requirements.

### Priority Routing (Standalone Service Mode)

Priority Routing is the recommended Active-Passive configuration in standalone service mode (`router.proxy.mode: service`). Under `router.epp.haMode: priority-routing`, the router suppresses leader election so all EPP replicas stay warm and synced, and uses [Envoy Priority Routing](https://www.envoyproxy.io/docs/envoy/latest/intro/arch_overview/upstream/load_balancing/priority) to organize EPP endpoints into distinct priority tiers:
* **Priority 0 (Primary / Active)**: Handles 100% of steady-state scheduling traffic.
* **Priority 1 (Standby / Passive)**: Warm standby pods ready to accept failover traffic upon primary pod failure.

The mode is rendered by the `llm-d-router-standalone` chart only, and requires
`router.proxy.mode: service` with `router.proxy.proxyType: envoy`. The per-standby Services and the
priority tiers that reach them are rendered only in the Envoy proxy config, so any other chart or
proxy type fails the render.

#### Architecture and Failover Mechanics

1. **Deterministic Endpoint Discovery**: Envoy resolves primary pods through the StatefulSet headless Service so it can health-check each new primary IP separately. Each standby has a ClusterIP Service (`<release>-epp-standby-<ordinal>`) that selects one pod by `statefulset.kubernetes.io/pod-name`. When Kubernetes replaces the standby, the Service keeps its address, so Envoy can reach the replacement even if DNS still returns the old pod IP for the ordinal. Failover still depends on Service endpoint propagation and a passing health check.
2. **Active Health Probing**: Envoy actively probes each EPP pod's gRPC health port (`router.epp.grpcHealthPort`, 9003 by default) via gRPC health check (`grpc.health.v1.Health`), in plaintext even when ext_proc uses TLS. Unlike the ext_proc port 9002, this port reports `NOT_SERVING` while EPP drains, until its datastore is synced, and until the ext_proc server is serving. The same applies in sidecar mode and in all-active service mode; ClusterIP service mode (single-EPP or leader-elected) keeps probing port 9002 because the EPP Service exposes only that port. There the Kubernetes readiness probe only stops new connections to a draining pod; Envoy's existing HTTP/2 connection stays on it until EPP exits.
3. **Outlier Detection Failover**: When priority routing is enabled, if a primary pod fails or crashes, Envoy's passive Outlier Detection (`connectTimeout: 0.250s`, `consecutive_local_origin_failure: 1`) detects TCP connection failure and ejects the primary host, shifting traffic to warm Priority 1 standbys in **sub-second time** (`< 1s`, `0.00s-0.08s` fail window in `1P1S` benchmarks) without lease expiration delays.

   Envoy tracks outlier state by standby Service address, so a replacement can inherit an ejection. By default, successful active health checks can [end the ejection early](https://www.envoyproxy.io/docs/envoy/v1.40.2/intro/arch_overview/upstream/outlier) once the host meets `healthCheckHealthyThreshold`.

4. **Graceful Pod Termination**: EPP pods include a native `lifecycle.preStop.sleep` hook (5 seconds) during planned deletion or rollout on Kubernetes 1.30+ with `PodLifecycleSleepAction` enabled. EPP starts draining at SIGTERM: its gRPC health port reports `NOT_SERVING` while ext_proc keeps serving for `--drain-timeout`. That drain window is what Envoy uses to detect the drain and move new streams to standby endpoints, which takes up to `healthCheckInterval` x `healthCheckUnhealthyThreshold` (10s by default). Wherever Envoy health-checks the gRPC health port, the chart sets `--drain-timeout=45s` unless `router.epp.flags.drain-timeout` is set; raise it if you raise those health check values. In all-active service mode a terminating pod also leaves the headless discovery Service, and Envoy removes it at the first DNS refresh (1s) that no longer returns it, without waiting for those health checks.
5. **Rolling updates and failback**: With `podManagementPolicy: Parallel`, the [Kubernetes 1.31 controller](https://github.com/kubernetes/kubernetes/blob/v1.31.12/pkg/controller/statefulset/stateful_set_control.go#L621-L650) can replace the primary as soon as the standby is Ready, before it counts as available under `router.epp.minReadySeconds`. The standby Service keeps its address, so an endpoint change does not trigger an immediate Envoy probe. Set `router.proxy.healthCheckUnhealthyInterval` to `"1s"` to retry failed probes sooner while keeping the default `5s` interval for healthy endpoints. The five-second `preStop` sleep may end before the Service update and health check reach every proxy. If Envoy has no healthy EPP and `router.proxy.failOpen` is false, panic mode can send requests to a draining primary until the standby becomes healthy in Envoy.

#### Helm Configuration

```yaml
router:
  epp:
    haMode: priority-routing
  proxy:
    mode: service
    priorityRouting:
      primaryReplicas: 1
      standbyReplicas: 1
```

| Parameter | Default | Description |
|---|---|---|
| `router.proxy.mode` | `sidecar` | Must be set to `service` to enable Priority Routing. |
| `router.proxy.proxyType` | `envoy` | Must stay `envoy`; Agentgateway renders no per-standby Services. |
| `router.epp.haMode` | `none` | Must be set to `priority-routing` to enable Envoy Priority Routing for the `ext_proc` cluster. |
| `router.proxy.priorityRouting.primaryReplicas` | `1` | Number of active EPP pod ordinals in Priority 0. |
| `router.proxy.priorityRouting.standbyReplicas` | `1` | Number of warm standby EPP pod ordinals in Priority 1. |
| `router.proxy.priorityRouting.healthyPanicThreshold` | `10.0` | Threshold percentage to prevent panic routing during primary ejection. |
| `router.proxy.priorityRouting.dnsRefreshRate` | `5s` | DNS refresh interval for primary pod names and standby Service names. |
| `router.proxy.priorityRouting.connectTimeout` | `0.250s` | Connection timeout to detect unreachable primary pods. |
| `router.proxy.healthCheckInterval` | `5s` | Active gRPC health check probe interval. |
| `router.proxy.healthCheckTimeout` | `2s` | Health check probe timeout. |
| `router.proxy.healthCheckUnhealthyThreshold` | `2` | Number of failed probes before marking an endpoint unhealthy. |
| `router.proxy.healthCheckHealthyThreshold` | `1` | Number of passing probes required before admitting recreated pods. |
| `router.proxy.healthCheckNoTrafficInterval` | `1s` | Probe interval while the `ext_proc` cluster has not carried traffic, such as after an EPP pod starts. Empty uses `healthCheckInterval`. |
| `router.proxy.healthCheckUnhealthyInterval` | `""` | Probe interval for unhealthy EPP endpoints after the `ext_proc` cluster has carried traffic. Empty uses `healthCheckInterval`. |
| `router.epp.terminationGracePeriodSeconds` | `130` | Grace period (seconds) before SIGKILL on pod teardown. |

### GKE Preferred Backends (Gateway Mode)

In GKE Gateway mode (`llm-d-router-gateway`), `router.epp.haMode: gke-preferred-backends` is the recommended Active-Passive configuration. It deploys EPP as a `StatefulSet` (with leader election disabled so all replicas stay warm) and creates per-ordinal `ClusterIP` Services with zonal NEGs (`cloud.google.com/neg`), `GCPBackendPolicy`, and `HealthCheckPolicy` resources.

The mode is rendered by the `llm-d-router-gateway` chart only, and requires `provider.name: gke`. The
`GCPBackendPolicy` and `HealthCheckPolicy` that carry `backendPreference` render only for that
provider, so any other chart or provider fails the render. For a hot standby outside GKE, use
[Priority Routing](#priority-routing-standalone-service-mode) in the standalone chart; it is a
different failover mechanism, built on Envoy priority tiers rather than on backend preference.

#### Architecture and Failover Mechanics

1. **Priority Tiers and NEG Attachment**: Primary active pod ordinals (`preferredReplicas`) are pinned to `backendPreference: PREFERRED`, and warm standby pod ordinals (`defaultReplicas`) are pinned to `backendPreference: DEFAULT`. The `InferencePool` anchors `endpointPickerRef` to the standby Service (`<release>-epp-backup`) while primary zonal NEGs are attached to the GKE `BackendService`.
2. **Rate and Capacity Spillover**: When incoming traffic exceeds `capacityScalerPercent` of `maxRatePerEndpoint` (`balancingMode: RATE`), GKE's managed Envoy data plane spills excess burst traffic over to the `DEFAULT` standby tier immediately in memory without dropping connections.
3. **Health-Check Failover**: When a primary pod fails or drains, Cloud Load Balancing gRPC health checks on port 9003 mark the primary NEG unhealthy and shift traffic to warm `DEFAULT` standby pods (completing within a `~3s` health-prober window in single-primary `1P1S` drain benchmarks, or with zero dropped requests when `preferredReplicas >= 2`).

#### Helm Configuration

```yaml
router:
  epp:
    haMode: gke-preferred-backends
provider:
  name: gke
  gke:
    preferredBackends:
      preferredReplicas: 1
      defaultReplicas: 1
      balancingMode: RATE
      maxRatePerEndpoint: 100
      capacityScalerPercent: 100
```

| Parameter | Default | Description |
|---|---|---|
| `provider.name` | `none` | Must be set to `gke` to enable GKE Gateway resources. |
| `router.epp.haMode` | `none` | Must be set to `gke-preferred-backends` to enable Preferred Backends high availability routing. |
| `provider.gke.preferredBackends.preferredReplicas` | `1` | Replica count for primary active pod ordinals pinned to the `PREFERRED` tier. |
| `provider.gke.preferredBackends.defaultReplicas` | `1` | Replica count for warm standby pod ordinals pinned to the `DEFAULT` tier. |
| `provider.gke.preferredBackends.balancingMode` | `RATE` | Load balancing calculation mode (`RATE`, `UTILIZATION`, or `CONNECTION`). |
| `provider.gke.preferredBackends.maxRatePerEndpoint` | `100` | Maximum requests per second per primary pod instance before spilling over to standby tiers. |
| `provider.gke.preferredBackends.capacityScalerPercent` | `100` | Effective capacity ceiling percentage (`0` to `100`) before spillover. |

### Upgrading a StatefulSet Mode

`priority-routing` and `gke-preferred-backends` render the EPP as a StatefulSet whose pod ordinals
carry the tiering. Ordinals `0` through `primaryReplicas - 1` are the primaries, and the standbys
start at `primaryReplicas`: a 2+2 StatefulSet puts primaries on ordinals 0 and 1 and standbys on 2
and 3. The chart sets no `updateStrategy`, so a `helm upgrade` that changes the pod template takes
the Kubernetes default, `RollingUpdate` with `partition: 0`: pods are replaced one at a time in
descending ordinal order, each new pod reaching Ready before the next is terminated.
`podManagementPolicy: Parallel` applies to scaling and to the initial creation of the StatefulSet, not
to this sequence.

Standbys are therefore replaced before the primaries, which keeps a primary serving for most of the
upgrade.

While the last standby is being replaced, the deployment has no warm standby. A primary failure in that
window does not get the sub-second switchover the mode is sized for; it falls back to
`router.proxy.failOpen` or `router.inferencePool.failureMode: FailOpen`, which routes to model servers
without EPP scheduling until a replica is Ready again.

When a primary is then replaced, traffic moves to a standby whose scheduling state started empty.
Set `router.epp.crossReplica.enabled: true` to keep in-flight load and a capped recent prefix-cache
window replicated, so the standby takes over warm. Without it the cutover is cold, and prefix-cache
affinity rebuilds from the first requests the standby serves.

To hold the primary back and cut over deliberately, patch
`spec.updateStrategy.rollingUpdate.partition` on the StatefulSet above the primary ordinal before the
upgrade and lower it afterwards. The chart renders no `updateStrategy`, and
`router.epp.minReadySeconds` defaults to 10 seconds under `priority-routing` and is unset under
`gke-preferred-backends`. Rendering an `updateStrategy` from values is tracked separately.

### Leader Election and Fail-Open

Under `router.epp.haMode: leader-elected`, the router coordinates active-passive replicas using Kubernetes lease-based leader election.

#### Architecture and Failover Mechanics

- **Leader Coordination**: EPP replicas contend for a `coordination.k8s.io/Lease`. Only `router.epp.haMode: leader-elected` enables leader election; no replica count, proxy mode or cross-replica setting turns it on.
- **Fail-Open Behavior (Gateway vs. Standalone)**:
  - **Gateway Mode (`llm-d-router-gateway`)**: With `router.inferencePool.failureMode: FailOpen` (the default), the Gateway bypasses an unreachable EPP during a leader transition and routes requests directly to healthy model-server backends in the `InferencePool` to preserve request availability.
  - **Standalone Mode (`llm-d-router-standalone`)**: With `router.proxy.failOpen: true` (the default) and `proxyType: envoy`, the chart sets `failure_mode_allow: true` on Envoy's `ext_proc` filter and adds a fallback route. Requests that EPP schedules carry the `x-gateway-destination-endpoint` header and go to `original_destination_cluster`; requests that pass the filter because EPP is unreachable carry no header and go to the `inference_pool_fallback` cluster, which load-balances (`LEAST_REQUEST`) across the ready pods of a headless Service (`<release>-epp-model-servers`) selecting `router.modelServers.matchLabels` on the first `router.modelServers.targetPorts` entry. Envoy removes any client-supplied `x-gateway-destination-endpoint` header before routing, so only EPP picks the endpoint. With fail-open the `ext_proc` cluster never enters panic mode: Envoy fails open with the full request body only once its active health checks mark every EPP host unhealthy (up to `router.proxy.healthCheckInterval` × `router.proxy.healthCheckUnhealthyThreshold`, 10s by default). Until then, a request whose `ext_proc` stream fails after Envoy sent it the body fails with `500` rather than reaching a model server without its body. Agentgateway has no fail-open setting and rejects requests while EPP is unreachable.
- **Switchover Disadvantage (10-30s EPP Unavailability Window)**: When the active leader fails, Kubernetes lease expiration (`--ha-lease-duration`, default `15s`), standby readiness probe transition, and Service endpoint propagation take **10 to 30 seconds** before a standby replica begins serving traffic. During this window, EPP is unavailable: in Gateway mode with `FailOpen` and in standalone Envoy mode with `router.proxy.failOpen: true`, **routing is purely unoptimized** (requests bypass KV-cache affinity, prefix-cache scoring, load-aware scheduling, and flow control). Use [Priority Routing](#priority-routing-standalone-service-mode) or [GKE Preferred Backends](#gke-preferred-backends-gateway-mode) as the recommended Active-Passive setup.

#### Helm Configuration

```yaml
router:
  epp:
    haMode: leader-elected
    replicas: 2
  inferencePool:
    failureMode: FailOpen
```

| Parameter | Default | Description |
|---|---|---|
| `router.epp.replicas` | `1` | Number of EPP replicas (1 active leader and `replicas - 1` standbys). |
| `router.epp.haMode` | `none` | Must be set to `leader-elected` to enable Kubernetes Lease leader election across EPP replicas. The chart sets `router.epp.flags.ha-enable-leader-election` from the mode, and rejects a value of the flag that contradicts it. |
| `router.inferencePool.failureMode` | `FailOpen` | Gateway `InferencePool` failure policy when EPP is unreachable (`FailOpen` or `FailClose`). |
| `router.proxy.failOpen` | `true` | Sets `failure_mode_allow` on the standalone Envoy `ext_proc` filter and routes requests EPP did not schedule to the model servers through the `inference_pool_fallback` cluster. |

### Envoy in Front of the Coordinator

The coordinator sets a 30s `TCP_USER_TIMEOUT` on Linux on the connections it accepts and on the connections it opens to the gateway and the render service, so it detects a peer that stops acknowledging data and cancels the request.

The proxy needs its own settings to detect a coordinator that becomes unreachable without closing the connection, for example during a network partition.

- With `router.coordinator.enabled: true`, the **`llm-d-router-standalone`** chart renders the `coordinator` cluster in its built-in Envoy configuration. The cluster enables TCP keepalive with `keepalive_time: 30`, `keepalive_interval: 5` and `keepalive_probes: 3`. On Linux, if Envoy is waiting for a response and all three probes go unanswered, the connection closes after about 45s of inactivity.

  The chart leaves `TCP_USER_TIMEOUT` unset. While request data remains unacknowledged, Linux skips keepalive probes and relies on TCP retransmission limits. Detecting a failure can then take minutes unless the request times out first.
- The **`llm-d-router-gateway`** chart renders no Envoy configuration. Configure TCP keepalive and `TCP_USER_TIMEOUT` on the Gateway's connections to the coordinator if the Gateway implementation supports them.

If you manage the Envoy configuration on Linux, set both options on the `coordinator` cluster. The Envoy configurations in `test/e2e/artifacts/environments/dev/coordinator-e2e-infra/` use these settings.

```yaml
- name: coordinator
  # ...
  upstream_connection_options:
    tcp_keepalive:
      keepalive_time: 30
      keepalive_interval: 5
  # Replaces the bootstrap cluster_manager.upstream_bind_config for this
  # cluster; repeat any source address or socket options set there.
  upstream_bind_config:
    socket_options:
      # TCP_USER_TIMEOUT (IPPROTO_TCP=6, option 18) in milliseconds. Linux
      # only: on other kernels the setsockopt fails and Envoy closes every
      # upstream connection to this cluster.
      - level: 6
        name: 18
        int_value: 30000
        state: STATE_PREBIND
```

In this example, `TCP_USER_TIMEOUT` closes the connection if sent data remains unacknowledged for 30s. While Envoy waits for a response, Linux uses this timeout in place of the keepalive probe count. If the first probe at 30s goes unanswered, Linux closes the connection one interval later, after about 35s of inactivity. A streamed response that was in progress on that coordinator is lost.

`TCP_USER_TIMEOUT` also closes a connection whose peer advertises a zero receive window for longer than the timeout. Envoy closes the connection when the coordinator stops reading a request body for 30s, and the coordinator's own timeout closes it when Envoy stops reading a streamed response for 30s because the client reads slowly. The coordinator value is fixed at 30s; the Envoy value is the one to raise for clients that upload request bodies slowly.

These settings do not detect a coordinator that stays reachable and acknowledges data but produces no response. Requests to it wait for the route timeout.

### Horizontal Pod Autoscaling (HPA)

EPP supports horizontal pod autoscaling through Kubernetes HorizontalPodAutoscaler (HPA v2). When autoscaling is enabled, Helm omits `spec.replicas` on the EPP Deployment, and the HPA controller manages replica counts.

#### Operational Prerequisites and Constraints

- **Active-Active Mode Required**: Autoscaling requires `router.epp.haMode: all-active`. Standby replicas under `leader-elected` remain `NotReady` by design, which blocks HPA stabilization. Every other mode rejects `router.epp.autoscaling.enabled: true`.
- **Incompatible with StatefulSet Topologies**: `priority-routing` and `gke-preferred-backends` render EPP as a StatefulSet with fixed ordinal hostnames (`<name>-0`, `<name>-1`) for static Envoy routing. Autoscaling requires a standard Deployment managing a dynamically changing replica set, so both modes reject `router.epp.autoscaling.enabled: true`.
- **RollingUpdate Strategy**: The deployment defaults to `RollingUpdate` strategy (`maxUnavailable: 0`, `maxSurge: 1`) under autoscaling to keep serving capacity during scale events. Setting `router.epp.deploymentStrategy` overrides this default.
- **Fail-Open During Capacity Gaps**: The rollout strategy does not cover losing the only Ready EPP replica while new replicas are still starting. In `sidecar` mode the proxy shares the EPP pod, so fail-open cannot keep traffic flowing once that pod is gone. In Gateway mode, `router.inferencePool.failureMode: FailOpen` routes requests directly to healthy `InferencePool` backends, without EPP scoring, while no EPP replica is reachable. In standalone `service` mode with Envoy, `router.proxy.failOpen: true` routes requests directly to the model servers, without EPP scoring, through the `inference_pool_fallback` cluster; see [Leader Election and Fail-Open](#leader-election-and-fail-open) and [Standalone Proxy Autoscaling (Service Mode)](#standalone-proxy-autoscaling-service-mode). Fail-open applies only when EPP is unreachable, not when a draining EPP returns an error response.
- **Replica Count Configuration**: When autoscaling is enabled, `router.epp.replicas` is ignored. Replica counts are controlled by `autoscaling.minReplicas` and `autoscaling.maxReplicas`.
- **Plugin Compatibility**: Autoscaling requires active-active compatible plugins; see [Scaling Modes (Active-Active vs. Active-Passive)](#scaling-modes-active-active-vs-active-passive).

#### Target Utilization Guidance

- **Target CPU Utilization**: The recommended starting default is **80%**. This leaves headroom to absorb traffic spikes while new pods initialize and pass readiness probes. Higher utilization leaves less headroom for traffic bursts while new pods start up. Operators should tune this target based on their workload shape, token lengths, and latency SLAs.
- **Container Sizing**: Set container CPU requests based on expected steady-state per-pod load (refer to the sizing guidelines in Section 1 for CPU core-to-throughput estimates).

#### Helm Configuration

```yaml
router:
  epp:
    haMode: all-active
    autoscaling:
      enabled: true
      minReplicas: 1
      maxReplicas: 5
      targetCPUUtilizationPercentage: 80
      behavior:
        scaleDown:
          stabilizationWindowSeconds: 300
    resources:
      requests:
        cpu: "8"
        memory: 16Gi
      limits:
        cpu: "8"
        memory: 16Gi
```

See `router.epp.autoscaling` in `config/charts/routerlib/values.yaml` for all fields and defaults. Custom metrics can be supplied via `autoscaling.metrics` to replace auto-generated CPU and memory metrics (target percentage fields remain range-validated if defined).

### Standalone Proxy Sidecar Termination

In standalone sidecar mode, the proxy container includes a five-second native `lifecycle.preStop.sleep` hook on Kubernetes 1.30+ with `PodLifecycleSleepAction` enabled. The delay allows Service endpoint removal to propagate before the proxy receives SIGTERM.

### Standalone Envoy Proxy Graceful Drain

The proxy pod defaults to a 70-second shutdown budget. On Kubernetes 1.30+, the default `preStop` hook waits 5 seconds for Service endpoint removal. That wait does not instruct Envoy to drain.

In service mode with the built-in Envoy configuration, set `router.proxy.gracefulDrain.enabled: true` and use an Envoy image with `bash`, GNU `timeout`, `awk`, `sleep`, and `cat` (for example, `docker.io/envoyproxy/envoy:v1.40.2`). The hook asks Envoy to fail its health checks, retries the listener drain request through the loopback admin API, then waits for active inference requests within the same time budget. With `router.coordinator.enabled: true`, it also waits for the active Coordinator calls on the gateway listener. The hook leaves normal connection reuse unchanged. Set `router.proxy.terminationGracePeriodSeconds` to cover the longest requests you want to keep during a rollout, plus time for the hook and shutdown. This setting replaces the default sleep hook and cannot be used with a custom `router.proxy.lifecycle`.

### Standalone Proxy Autoscaling (Service Mode)

In standalone service mode (`router.proxy.mode: service`), the proxy runs as an independent Deployment and Service that can be autoscaled using Kubernetes HorizontalPodAutoscaler (HPA v2). When enabled via `router.proxy.autoscaling.enabled: true`, Helm omits `spec.replicas` on the proxy Deployment and generates an HPA targeting the proxy Deployment.

#### Operational Prerequisites and Constraints

- **Service Mode Required**: Proxy autoscaling is supported only when `router.proxy.mode: service` and `router.proxy.enabled: true`. In `sidecar` mode, the proxy lifecycle and replica count are tied to the EPP pod.
- **Replica Count Configuration**: When autoscaling is enabled, `router.proxy.replicas` is ignored. Replica counts are managed by `router.proxy.autoscaling.minReplicas` and `router.proxy.autoscaling.maxReplicas`.

#### Helm Configuration

```yaml
router:
  proxy:
    mode: service
    autoscaling:
      enabled: true
      minReplicas: 2
      maxReplicas: 10
      targetCPUUtilizationPercentage: 80
      behavior:
        scaleDown:
          stabilizationWindowSeconds: 300
    resources:
      requests:
        cpu: "4"
        memory: 8Gi
      limits:
        memory: 16Gi
```

See `router.proxy.autoscaling` in `config/charts/llm-d-router-standalone/values.yaml` for all fields and defaults.
