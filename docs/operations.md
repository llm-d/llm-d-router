# llm-d Router Operations, Sizing, and High Availability

This guide covers container resource sizing, high availability (HA) modes, cross-replica state synchronization, and production rollout controls for the Endpoint Picker (EPP) and the standalone Envoy proxy in llm-d Router. Sizing recommendations are based on empirical benchmark results under agentic and high-throughput workloads.

---

## 1. Endpoint Picker (EPP) Sizing

The EPP acts as the routing intelligence engine. Its resource usage scales primarily with the total request rate (throughput), the complexity of prefix cache matching configuration, and the number of model-serving pods.

### Sizing Recommendations

#### CPU Allocation
- **Rule of Thumb**: Allocate **0.5 to 1.0 CPU cores per request/second** of expected throughput for large agentic workloads (approximately 100k input / 1k output tokens).
- **Scaling Behavior**: CPU utilization scales linearly with the request rate, and increases with both the input prompt size and output token length.
- **Prefix Matching Overhead**: Increasing the `maxPrefixTokensToMatch` parameter significantly increases EPP CPU utilization. At lower throughputs, a large prefix limit (such as 400,000 tokens / 6,250 blocks with effective `blockSizeTokens: 64`) can increase EPP CPU utilization by over 100% compared to a small limit (16,384 tokens / 256 blocks) due to the overhead of searching and matching prefix blocks.
- **Idle CPU Scaling**: Idle CPU usage of the EPP container scales with the number of model-serving pods in the cluster due to continuous metric scraping. For example, in a cluster with 100 model-serving pods, the idle CPU usage of the EPP container grows to approximately **7.5 cores**.

#### Memory Allocation
- **Base Memory**: EPP memory usage is relatively low and stable with small output token requests, but scales with the number of concurrent inflight requests.
- **Inflight Requests Impact**: Memory usage increases with the number of concurrent inflight requests and the output (decode) token length.
- **Flow Control Queues**: With flow control enabled, requests that cannot dispatch
  under saturation are buffered in EPP memory, including their request bodies. The buffered volume
  is bounded per priority band by `priorityBands[].maxRequests` (default 5000) and `maxBytes`
  (default 1G), which `defaultPriorityBand` sets as a template for bands you do not list; budget for
  the sum of the per-band `maxBytes` limits of the priority levels your traffic actually uses, on top
  of the inflight-request sizing above. The global `flowControl.maxRequests` / `maxBytes` caps
  default to unlimited, so set a global `maxBytes` under the container memory limit: at the per-band
  default, a handful of bands clears the sizing guidance below before any band cap engages. Lower
  these limits (or set a shorter `defaultRequestTTL`) to trade queueing for earlier shedding. A
  `noEndpointRequestTTL` sized for a cold start holds bodies for that whole budget while the pool is
  empty, so the band caps, not the budget, become what bounds queue memory during a scale-from-zero.
- **Sizing Guidelines**:
  - For a request rate of 50 to 100 requests/second with 1k output tokens, EPP requires between **4 GiB and 6 GiB** of memory.
  - For workloads with longer output lengths (such as 5k output tokens), memory usage can reach **20+ GiB** due to the accumulation of state for concurrent inflight requests.

#### Scaling Modes (Active-Active vs. Active-Passive)

EPP throughput and memory behavior depend on the configured HA mode. See [Section 4. High Availability (HA)](#4-high-availability-ha) for mode selection, cross-replica state sync, and Helm recipes.

- **Active-Passive Mode (Modes 1 and 2)**: Traffic routes to one active primary EPP while standby replicas wait for failover. Adding standby replicas does not increase EPP throughput capacity, because only the active primary handles requests.
- **Active-Active Mode (Mode 3)**: Multiple EPP replicas share incoming requests concurrently for near-linear throughput scaling:

  | Replicas | Scaling Factor |
  | :--- | :--- |
  | 1 | 1.0x |
  | 2 | 2.0x |
  | 3 | 2.7x |
  | 4 | 3.5x |

  - **Flow Control Scope**: Flow control queues, fairness accounting, and queue capacity caps apply per replica. Under `N` active replicas, fleet-wide queued memory scales by `N`. See [Multiple active replicas](../pkg/epp/flowcontrol/README.md#multiple-active-replicas).
  - **Plugin Compatibility**: EPP replicas do not share routing state unless a `CrossReplicaSyncer` (`p2p-syncer` or `redis-syncer`) is configured. See [Synced vs. Unsynced State](#synced-vs-unsynced-state) for plugin coverage and [Issue #1290](https://github.com/llm-d/llm-d-router/issues/1290) for background.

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

The following tables present empirical benchmark results for EPP running with llm-d-simulator simulating Qwen/Qwen3-8B.

#### Throughput and Prefix Block Sizing
This table shows peak CPU and memory utilization for EPP under a 100k token workload (95k system prompt, 5k question prompt, and 1k output tokens) when using approximate prefix caching across 100 model-serving pods.

| Configuration | Request Rate (Req/s) | maxPrefixTokensToMatch | Peak CPU (Cores) | Peak Memory (GiB) | Scheduler P50 Latency (s) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Small Prefix Match | 5.0 | 4096 | 1.19 | 0.26 | 0.00010 |
| Large Prefix Match | 5.0 | 100000 | 3.82 | 0.65 | 0.00010 |
| Small Prefix Match | 98.7 | 4096 | 35.17 | 2.46 | 0.00014 |
| Large Prefix Match | 98.8 | 100000 | 46.50 | 3.41 | 0.00020 |

Configuration used: [#1287](https://github.com/llm-d/llm-d-router/issues/1287#issuecomment-4666058475).
These were run against 0.9.0 EPP container image.

#### Output Length and Prefix Matching Complexity
This table shows EPP peak resource usage at a constant request rate of 50 requests/second with a 100k input token workload, varying the output token length and the `maxPrefixTokensToMatch` configuration.

| Input Tokens | Output Tokens | maxPrefixTokensToMatch | Peak CPU (Cores) | Peak Memory (GiB) |
| :--- | :--- | :--- | :--- | :--- |
| 100k | 500 | 4096 | 15.13 | 2.27 |
| 100k | 500 | 32768 | 17.14 | 3.76 |
| 100k | 1000 | 4096 | 17.51 | 3.66 |
| 100k | 1000 | 32768 | 20.28 | 5.23 |
| 100k | 5000 | 16384 | 30.95 | 12.54 |
| 100k | 10000 | 8192 | 32.53 | 12.54 |

Configuration used: [#1287](https://github.com/llm-d/llm-d-router/issues/1287#issuecomment-4619775397)
These were run against 0.9.0 EPP container image.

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
- **Scaling Behavior**: Envoy's CPU usage scales linearly with the total throughput (requests/second).
- **Sizing Guidelines**:
  - For lower throughput (e.g., < 10 requests/second), **1.2 to 2.0 CPU cores** is sufficient.
  - For higher throughput of large contexts (e.g., 100 requests/second with 100k/1k tokens), allocate at least **8 CPU cores** (peak usage observed at **7.27 cores**).
  - For very high throughput of smaller contexts (e.g., 892 requests/second with 10k/1k tokens), allocate at least **10 CPU cores** (peak usage observed at **8.78 cores**).

#### Memory Allocation
- **Sizing Guidelines**: Envoy's memory footprint remains extremely stable and is primarily influenced by the number of concurrent active connections and buffer sizes. Allocate at least **2 GiB of memory** (peak memory usage is stable between **1.3 and 1.4 GiB** across all tested throughputs and context lengths).

### Performance Reference Data

The following table presents empirical benchmark results for the Envoy proxy container in Standalone Mode under different workloads:

| Input Tokens | Output Tokens | Throughput (Req/s) | Peak CPU (Cores) | Peak Memory (GiB) |
| :--- | :--- | :--- | :--- | :--- |
| 100k | 1k | 10.0 | 1.20 | 1.30 |
| 100k | 1k | 100.0 | 7.27 | < 1.40 |
| 10k | 1k | 892.0 | 8.78 | 1.40 |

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
        cpu: "32"
        memory: "64Gi"
      limits:
        memory: "128Gi"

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

### Mode Selection Matrix

| Mode | Traffic Topology | State Sync | Throughput Scaling | Failover Window | State Preserved on Failover | Recommended When |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Mode 1: Hot Standby** | Active-passive (`priorityRouting`, GKE `preferredBackends`, or `leader-elected`) | None | Single active primary (1x) | `< 1s` (`priorityRouting`), `~3s` (GKE), `~10-20s` crash / `~2s` graceful (`leader-elected`) | K8s pool objects, `/metrics`, ZMQ `precise-prefix-cache-producer` | One EPP handles pool traffic and cold in-memory prefix cache on failover is acceptable. |
| **Mode 2: Hot Standby + State Sync** | Active-passive (`priorityRouting`, GKE `preferredBackends`, or `leader-elected`) | `p2p` (recommended) or `redis` (7.4+) | Single active primary (1x) | Same as Mode 1 | Mode 1 state plus capped `approx-prefix-cache-producer` and `inflight-load-producer` | One EPP handles pool traffic and standbys must retain warm approximate prefix-cache state across failover. |
| **Mode 3: Active-Active + State Sync** | Active-active (`haMode: all-active`, optional HPA) | `p2p` (recommended) or `redis` (7.4+) | Near-linear (`2.0x` at 2, `3.5x` at 4 replicas) | Sub-second per-replica ejection | Shared `inflight-load-producer` and capped `approx-prefix-cache-producer` across active replicas | Traffic exceeds one EPP pod's CPU or memory capacity. |

### Mode 1: Hot Standby (Active-Passive, No State Sync)

In Mode 1, one primary EPP serves traffic while standby replicas stay running with populated datastores (`haPopulateNonLeaderDatastore=true`, enabled by default). Running without state sync avoids background state-sync overhead and extra network or Redis dependencies.

On switchover, in-memory router state starts cold on the new primary: `approx-prefix-cache-producer`, `inflight-load-producer`, `flowControl` queues and fairness accounting, `lora-residency-scorer`, and `session_id` session-affinity bindings are lost. Kubernetes pool objects, model-server `/metrics` scrapes, and ZMQ `precise-prefix-cache-producer` subscriptions stay warm on standbys while `haPopulateNonLeaderDatastore=true` is enabled.

Reference Helm values:

- [mode1-hot-standby-priority-routing.yaml](../config/charts/examples/ha/mode1-hot-standby-priority-routing.yaml) (standalone Envoy `mode: service`)
- [mode1-hot-standby-leader-elected.yaml](../config/charts/examples/ha/mode1-hot-standby-leader-elected.yaml) (Gateway or proxy-agnostic)

#### Priority Routing (Standalone Service Mode)

Priority Routing is the recommended active-passive mechanism in standalone service mode (`router.proxy.mode: service`). Setting `router.proxy.priorityRouting.enabled: true` disables leader election so all EPP replicas stay `Ready`, deploys EPP as a `StatefulSet` with a headless Service (`publishNotReadyAddresses: true`), and organizes per-pod DNS entries into [Envoy Priority Routing](https://www.envoyproxy.io/docs/envoy/latest/intro/arch_overview/upstream/load_balancing/priority) tiers:

- **Priority 0 (Primary)**: Ordinals `<release>-epp-0` through `primaryReplicas - 1` handle 100% of steady-state scheduling traffic.
- **Priority 1 (Standby)**: Remaining ordinals (`standbyReplicas`) wait for failover.

Envoy actively probes each pod's plaintext gRPC health port (`router.epp.grpcHealthPort`, default `9003`) via `grpc.health.v1.Health` and runs passive outlier detection (`connectTimeout: 0.250s`, `consecutive_local_origin_failure: 1`). On a primary pod crash, Envoy ejects the primary host and shifts traffic to Priority 1 standbys in sub-second time (`< 1s`, `0.00s-0.08s` in `1P1S` benchmarks). When a replacement primary pod starts, `healthCheckHealthyThreshold` requires passing health checks on port `9003` before Envoy returns traffic to Priority 0.

```yaml
router:
  proxy:
    mode: service
    priorityRouting:
      enabled: true
      primaryReplicas: 1
      standbyReplicas: 1
```

See [Standalone Mode Configuration](../config/charts/README.md#standalone-mode-configuration) for all `router.proxy.priorityRouting.*` and `router.proxy.healthCheck*` parameters.

#### GKE Preferred Backends (Gateway Mode)

In GKE Gateway mode (`llm-d-router-gateway`), setting `provider.gke.preferredBackends.enabled: true` deploys EPP as a `StatefulSet` (with leader election disabled) alongside per-ordinal `ClusterIP` Services with zonal NEGs (`cloud.google.com/neg`), per-ordinal `GCPBackendPolicy` resources, and `HealthCheckPolicy` resources targeting port `9003`.

- Primary ordinals (`preferredReplicas`) serve the `PREFERRED` tier; standby ordinals (`defaultReplicas`) serve the `DEFAULT` tier.
- When traffic exceeds `capacityScalerPercent` of `maxRatePerEndpoint` (`balancingMode: RATE`), GKE spills excess requests to the `DEFAULT` tier.
- On primary failure or drain, Cloud Load Balancing gRPC health checks on port `9003` shift traffic to the `DEFAULT` tier (`~3s` in `1P1S` drain benchmarks, or zero dropped requests when `preferredReplicas >= 2`).

```yaml
provider:
  name: gke
  gke:
    preferredBackends:
      enabled: true
      preferredReplicas: 1
      defaultReplicas: 1
      balancingMode: RATE
      maxRatePerEndpoint: 100
      capacityScalerPercent: 100
```

See [Gateway Mode Configuration](../config/charts/README.md#gateway-mode-configuration) for the full `provider.gke.preferredBackends.*` parameter reference.

#### Leader Election and Fail-Open

When `router.epp.replicas > 1` without `priorityRouting`, GKE `preferredBackends`, or `haMode: all-active`, EPP coordinates replicas with a Kubernetes `coordination.k8s.io/Lease` (`router.epp.haMode: leader-elected`). This works with any Gateway or proxy. Only the elected leader returns `SERVING` on port `9003` `readiness`; standby replicas stay `NotReady` and out of Service endpoints until they acquire the lease.

Failover timing depends on how the leader stops:

- **Graceful shutdown (`SIGTERM`)**: EPP releases the lease immediately on shutdown (`LeaderElectionReleaseOnCancel`), so a standby acquires leadership and passes readiness in roughly `2s` (bounded by `--ha-retry-period`, default `2s`).
- **Leader crash**: A standby waits up to `--ha-lease-duration` (default `15s`) plus readiness probe and `EndpointSlice` propagation, resulting in a `10-20s` switchover window.

During an EPP unavailability window, fail-open settings control whether requests bypass scheduling:

- **Gateway Mode (`llm-d-router-gateway`)**: `router.inferencePool.failureMode: FailOpen` (default) routes requests directly to healthy model servers in the `InferencePool` without EPP scoring.
- **Standalone Mode (`llm-d-router-standalone`)**: With `router.proxy.failOpen: true` (default) and `proxyType: envoy`, Envoy sets `failure_mode_allow: true` on `ext_proc` and strips any client-supplied `x-gateway-destination-endpoint` header. Requests that pass `ext_proc` without a destination header route to the `inference_pool_fallback` cluster (`LEAST_REQUEST` over headless Service `<release>-epp-model-servers`). Envoy fails open with the full request body only after active health checks mark every EPP host unhealthy (up to `healthCheckInterval` x `healthCheckUnhealthyThreshold`, `30s` by default); streams interrupted before that return `500`. Agentgateway has no fail-open setting and rejects requests while EPP is unreachable.

### Mode 2: Hot Standby with State Sync (P2P or Redis)

Mode 2 pairs any Mode 1 active-passive topology (`priorityRouting`, GKE `preferredBackends`, or `leader-elected`) with cross-replica state sync (`router.epp.crossReplica.enabled: true`).

A syncer that exposes peer snapshots (`CrossReplicaPeerReader`) feeds a background import worker on each standby. That worker imports the active primary's capped recent `approx-prefix-cache-producer` window into the standby's local prefix-cache index off the request path. Imported prefix entries live in the standby's index and survive switchover even after the dead primary's entries expire at `stateTTL`. `inflight-load-producer` state is synced on the same path.

Flow control state synchronization is not supported. `flowControl.crossReplica` publishes per-priority-band queue demand only; queues, fairness accounting, and admission limits remain per replica. See [Multiple active replicas](../pkg/epp/flowcontrol/README.md#multiple-active-replicas).

#### Choosing Between P2P and Redis

Use **P2P** (`router.epp.crossReplica.type: p2p`) unless you already operate Redis 7.4+ (or Valkey 9+) or need request-level `GetOrSet` coordination for `disaggregatedset-rollout-screener`.

| Dimension | `p2p-syncer` (`type: p2p`) | `redis-syncer` (`type: redis`) |
| :--- | :--- | :--- |
| External dependency | None (uses `k8s-peer-discovery`) | External Redis 7.4+ or Valkey 9+ (`HPEXPIRE`) |
| Default `syncInterval` | `20ms` (sends diffs; heartbeats every `refreshInterval`) | `200ms` (batched `TxPipeline` per tick) |
| Replica / scale limit | Up to `64` peer replicas (`1 MiB` max message size) | Bounded by external Redis server capacity |
| Transport and security | Unauthenticated plaintext gRPC (default port `9005`); requires a `NetworkPolicy` | Standalone plaintext TCP with optional default-user password via Secret; no TLS, ACL username, Sentinel, or Cluster |
| `GetOrSet` coordination | Unsupported (`ErrCoordinationUnsupported`); set `disableCoordination: true` on `disaggregatedset-rollout-screener` | Supported (`SET NX GET`) |
| Outage behavior | Drops unreachable peer values after `stateTTL`; uses local state | Retains last cached peer aggregate until Redis recovers; `GetOrSet` returns Redis errors |

#### P2P Operational Requirements

- **Network isolation**: `p2p-syncer` listens on unauthenticated plaintext TCP/gRPC (default `router.epp.crossReplica.p2p.port: 9005`). Restrict ingress on that port to EPP pods of the same release with a Kubernetes `NetworkPolicy`. Use `llm-d-router-standalone: <release>-epp` when `router.inferencePool.create: false`, or `llm-d-router-gateway: <release>-epp` when `router.inferencePool.create: true`:

```yaml
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata:
  name: my-router-epp-p2p
spec:
  podSelector:
    matchLabels:
      llm-d-router-standalone: my-router-epp
  policyTypes:
    - Ingress
  ingress:
    - from:
        - podSelector:
            matchLabels:
              llm-d-router-standalone: my-router-epp
      ports:
        - protocol: TCP
          port: 9005
```

- **Peer limit**: Each EPP replica accepts at most `64` inbound peer connections and tracks at most `64` peer replicas.
- **Leader-elected discovery**: In `leader-elected` mode, the Helm chart sets `includeNotReady: true` on `k8s-peer-discovery` automatically so the active leader streams state to `NotReady` standbys.
- **Rollout screener compatibility**: When pairing `p2p-syncer` with `disaggregatedset-rollout-screener` and revision gating, set `disableCoordination: true` on the screener.

#### Redis Operational Constraints

- **Version requirement**: Provision Redis 7.4+ or Valkey 9+ externally (the chart does not deploy Redis). Per-field hash TTL (`HPEXPIRE`) and `SET NX GET` are required.
- **Transport and topology limits**: `redis-syncer` connects to a standalone Redis instance over unencrypted TCP with optional default-user password authentication (`passwordSecretRef`, exposed as `EPP_REDIS_PASSWORD`; plaintext `redis.password` is rejected). TLS, Redis ACL usernames, Redis Sentinel, and Redis Cluster are unsupported.
- **TTL sizing**: Set `stateTTL` (default `2s`) above the observed interval between successful endpoint publish cycles, including Redis network RTT. See [Redis Syncer](../pkg/epp/framework/plugins/datalayer/cross_plugin/redis/README.md).

Reference Helm values:

- [mode2-hot-standby-p2p.yaml](../config/charts/examples/ha/mode2-hot-standby-p2p.yaml) (standalone `priorityRouting` + P2P)
- [mode2-hot-standby-leader-elected-p2p.yaml](../config/charts/examples/ha/mode2-hot-standby-leader-elected-p2p.yaml) (`leader-elected` + P2P)
- [mode2-hot-standby-gke-preferred-backends-p2p.yaml](../config/charts/examples/ha/mode2-hot-standby-gke-preferred-backends-p2p.yaml) (GKE `preferredBackends` + P2P)
- [mode2-hot-standby-redis.yaml](../config/charts/examples/ha/mode2-hot-standby-redis.yaml) (standalone `priorityRouting` + Redis)

### Mode 3: Active-Active with State Sync (P2P or Redis)

Mode 3 combines HA with horizontal throughput scaling across multiple active EPP replicas (`router.epp.haMode: all-active` with `router.epp.crossReplica.enabled: true`, using either `type: p2p` or `type: redis`). Both fixed `router.epp.replicas` and [Horizontal Pod Autoscaling (HPA)](#horizontal-pod-autoscaling-hpa) are supported.

In standalone Envoy `mode: service`, active-active mode creates a headless discovery Service (`<release>-epp-discovery`). Envoy resolves ready EPP pod IPs via `STRICT_DNS` and balances HTTP/2 `ext_proc` streams with `LEAST_REQUEST` instead of pinning streams to one pod through a `ClusterIP`.

The unmodified `default-plugins.yaml` and `optimized-baseline` profiles share capped approximate prefix-cache windows, while sharing in-flight load requires a consumer such as `active-request-scorer` (or `payload-agnostic.yaml`) in the scheduling profile.

Operational tradeoffs in active-active mode:

- **Eventual consistency lag**: Peer updates lag by roughly one `syncInterval` plus network hop for P2P (`20ms` default) or up to two publish cycles for Redis (`200ms` default). Concurrent decisions during that window slightly reduce prefix-cache hit rate and load-balancing accuracy compared to a single active primary, and state sync does not provide an atomic cluster-wide admission quota.
- **Model-server scrape and ZMQ fan-out**: Every active EPP replica independently scrapes `/metrics` on each model-serving pod (every `50ms` by default) and opens its own ZMQ `SUB` socket when `precise-prefix-cache-producer` is enabled, scaling backend scrape and event fan-out linearly with replica count `N`.
- **Per-replica flow control**: Queues, fairness accounting, and capacity limits remain per replica, so fleet-wide queued volume scales by `N`. See [Multiple active replicas](../pkg/epp/flowcontrol/README.md#multiple-active-replicas) for fixed per-replica `concurrency-detector` shares and `flowControl.crossReplica` priority-band demand publishing.

Reference Helm values:

- [mode3-active-active-p2p.yaml](../config/charts/examples/ha/mode3-active-active-p2p.yaml)
- [mode3-active-active-redis.yaml](../config/charts/examples/ha/mode3-active-active-redis.yaml)

For active-active operation without a syncer, omit `crossReplica`, set `router.epp.haMode: all-active`, and use only stateless or backend-metric plugins. Cross-replica publish counts, durations, and staleness are exported under [Cross-replica state sync](metrics.md#cross-replica-state-sync).

### Synced vs. Unsynced State

| Plugin or Subsystem | Cross-Replica Sync | Behavior Across Replicas and Failover |
| :--- | :--- | :--- |
| `inflight-load-producer` | Synced (opt-out) | Sums per-endpoint active requests, tokens, pending requests, and completions per second across replicas when `syncCrossReplicaState` is `true` (default). |
| `approx-prefix-cache-producer` | Synced (opt-out) | Shares a capped recent window (`maxSyncedTokens`, default `2,000,000` tokens) per decode endpoint when `syncCrossReplicaState` is `true` (default). Imports peer prompts into the local index off the request path; does not snapshot the full local LRU. |
| `disaggregatedset-rollout-screener` | Synced (`redis-syncer` only) | Coordinates per-request revision selection via `GetOrSet`. Requires `disableCoordination: true` with `p2p-syncer`. |
| `flowControl` (queues, fairness, caps) | Not synced (publish-only demand) | Queues, fairness accounting, and queue capacity caps stay local to each replica. `flowControl.crossReplica` publishes per-priority-band queue demand only and does not alter dispatch. |
| `precise-prefix-cache-producer` / `kv-events-source` | Independent ZMQ fan-out or shared KV Redis index | Each replica opens ZMQ `SUB` connections to model servers (warm on standbys when `haPopulateNonLeaderDatastore=true`) or shares a Redis KV-block index via `indexerConfig.kvBlockIndexConfig.redisConfig`. |
| `metrics-data-source` | Independent per replica | Each replica polls model-server `/metrics` independently (warm on standbys when `haPopulateNonLeaderDatastore=true`). |
| `session-affinity-filter` / `session-affinity-scorer` | Stateless (`encoded_endpoint_header`) or local (`session_id`) | Default `encoded_endpoint_header` stores the target in `x-session-token` and works across replicas. The `session_id` strategy stores bindings in a per-replica map (`300s` TTL). |
| `lora-affinity-scorer` | Stateless | Reads scraped endpoint adapter metrics directly. |
| `lora-residency-scorer`, `session-state-producer`, `predicted-latency-producer`, `latency-observer-producer-hub`, `burst-prefix-cache-producer`, `mm-embeddings-cache-producer`, `no-hit-lru-scorer`, `multicluster-rendezvous-filter` | Local only | Maintained per replica in memory; start cold after failover and diverge across active-active replicas. Run `multicluster-rendezvous-filter` with one replica or active-passive mode. |

### Disambiguation: Redis Roles and P2P Terminology

#### Redis Roles Across Subsystems

Redis is used in distinct router subsystems. Provision separate databases or instances so keys do not collide:

| Subsystem | Configuration Path | Purpose | Transport and Topology |
| :--- | :--- | :--- | :--- |
| Cross-replica EPP state sync | `router.epp.crossReplica.type: redis` (`redis-syncer`) | Shares `inflight-load-producer`, `approx-prefix-cache-producer`, and `disaggregatedset-rollout-screener` `GetOrSet` state across EPP replicas. | Standalone Redis 7.4+ or Valkey 9+ over plaintext TCP; no TLS, ACL username, Sentinel, or Cluster. |
| Precise KV-block prefix index | `precise-prefix-cache-producer` `indexerConfig.kvBlockIndexConfig.redisConfig` | Shares the exact ZMQ-fed KV-block index across EPP replicas. Independent of `CrossReplicaSyncer`. | Supports `redis://` and `rediss://`. |
| Coordinator async job broker | Coordinator `async-broker` ([Async Broker Step](coordinator_async_broker.md)) | Stores queued async inference jobs and results for the Coordinator. | Standalone Redis only (no Cluster or Sentinel failover). |

#### P2P Subsystems

- **`p2p-syncer` (EPP-to-EPP state sync)**: Streams EPP cross-replica routing state directly between EPP pods over gRPC port `9005` using `k8s-peer-discovery`. See [Peer-to-Peer Syncer](../pkg/epp/framework/plugins/datalayer/cross_plugin/p2p/README.md) and [Peer Discovery](peer-discovery.md).
- **`p2p-source-producer` and `OffloadingConnector` (worker-to-worker KV transfer)**: Coordinates direct KV-cache block pulls between vLLM model-serving pods during disaggregated inference. See [Disaggregated Inference Serving](disaggregation.md).

### Production Rollout and Resilience

- **PodDisruptionBudget (`podDisruptionBudget`)**: Configure `router.epp.podDisruptionBudget` and (in standalone `mode: service`) `router.proxy.podDisruptionBudget` with `enabled: true` and either `minAvailable` or `maxUnavailable`. An integer `minAvailable` requires at least 2 effective replicas (`replicas`, `autoscaling.minReplicas`, `primaryReplicas + standbyReplicas`, or `preferredReplicas + defaultReplicas`) so voluntary node drains cannot deadlock. In sidecar mode, `router.epp.podDisruptionBudget` governs the shared pod.
- **Topology spread (`topologySpreadConstraints`)**: Spread EPP pods and service-mode proxy pods across zones or nodes. Match the chart selector labels: `llm-d-router-standalone: <release>-epp` (standalone EPP), `llm-d-router-gateway: <release>-epp` (gateway EPP), and `llm-d-router-proxy: <release>-proxy` (service-mode proxy).
- **Deployment strategy (`deploymentStrategy`) and Helm `--wait`**: Active-active and autoscaled EPP Deployments default to `RollingUpdate` (`maxUnavailable: 0`, `maxSurge: 1`). Leader-elected Deployments default to `Recreate`, where `NotReady` standbys keep `Available=False` and block `helm --wait` and Flux upgrades. Set `RollingUpdate` with `maxUnavailable: replicas - 1` and `maxSurge: 0` for Helm 3 or Flux, or disable wait and wait for a Ready Service endpoint for Helm 4 (see [Multi-replica EPP and Helm `--wait`](../config/charts/README.md#multi-replica-epp-and-helm---wait)). For service-mode proxy Deployments, set `router.proxy.deploymentStrategy` with `maxUnavailable: 0` because the Kubernetes default drops 25% of serving proxies during rollout.
- **Rollout pacing (`minReadySeconds`)**: Set `router.epp.minReadySeconds` or `router.proxy.minReadySeconds` (`0` to `599`) to hold a replacement pod's rollout budget until it remains `Ready` for that duration.
- **Drain-aware health checks (port `9003` vs. port `9002`)**: EPP serves two distinct gRPC health servers:
  - **Port `9003` (`router.epp.grpcHealthPort`, plaintext)**: Leader-aware, readiness-aware, and drain-aware. On `SIGTERM` (following the default `5s` `preStop` sleep on Kubernetes 1.30+), EPP sets `draining=true`: port `9003` returns `NOT_SERVING` for `readiness`, `""`, and `envoy.service.ext_proc.v3.ExternalProcessor` while `liveness` stays `SERVING`. Meanwhile, `ext_proc` keeps serving existing streams for `--drain-timeout` (`45s` by default whenever Envoy probes port `9003`, outlasting the default `3 x 10s = 30s` health-check ejection window; raise `--drain-timeout` if you raise those health-check settings).
  - **Port `9002` (`router.epp.extProcPort`)**: When `--health-checking=true`, port `9002` reports `SERVING` unconditionally for `ExternalProcessor`, ignoring leadership, readiness, and drain state.
  - **Standalone `mode: service` without `priorityRouting` or `all-active`**: In single-EPP or `leader-elected` standalone service mode, Envoy connects through the EPP `ClusterIP` Service, which exposes only port `9002`. Envoy's active health checks therefore probe port `9002` and do not observe drain on port `9003`; existing HTTP/2 connections remain pinned until EPP finishes draining and closes them. Use `priorityRouting` (active-passive) or `haMode: all-active` (headless discovery Service) so Envoy probes port `9003` on each EPP pod directly.

### Horizontal Pod Autoscaling (HPA)

EPP supports horizontal pod autoscaling through Kubernetes HorizontalPodAutoscaler (HPA v2). When autoscaling is enabled, Helm omits `spec.replicas` on the EPP Deployment, and the HPA controller manages replica counts.

#### Operational Prerequisites and Constraints

- **Active-Active Mode Required**: Autoscaling requires Active-Active EPP operation. Standby replicas in leader-elected setups remain `NotReady` by design, which blocks HPA stabilization. The chart enforces active-active mode when autoscaling is enabled and blocks explicit leader election (`--ha-enable-leader-election`).
- **Incompatible with StatefulSet Topologies**: Priority routing and GKE preferred backends render EPP as a StatefulSet with fixed ordinal hostnames (`<name>-0`, `<name>-1`) for static Envoy routing. Autoscaling requires a standard Deployment managing a dynamically changing replica set in active-active mode. Enabling autoscaling alongside `router.proxy.priorityRouting.enabled: true` or GKE preferred backends fails chart validation.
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

### Standalone Proxy Autoscaling (Service Mode)

In standalone service mode (`router.proxy.mode: service`), the proxy runs as an independent Deployment and Service that can be autoscaled using Kubernetes HorizontalPodAutoscaler (HPA v2). When enabled via `router.proxy.autoscaling.enabled: true`, Helm omits `spec.replicas` on the proxy Deployment and generates an HPA targeting the proxy Deployment.

#### Operational Prerequisites and Constraints

- **Service Mode Required**: Proxy autoscaling is supported only when `router.proxy.mode: service` and `router.proxy.enabled: true`. In `sidecar` mode, the proxy lifecycle and replica count are tied to the EPP pod.
- **Replica Count Configuration**: When autoscaling is enabled, `router.proxy.replicas` is ignored. Replica counts are managed by `router.proxy.autoscaling.minReplicas` and `router.proxy.autoscaling.maxReplicas`.
- **Drain and Termination Grace Period**: Envoy drains in-flight connections over a 60-second window (`--drain-time-s 60`). The proxy pod defaults `terminationGracePeriodSeconds: 70` and includes a 5-second `preStop` delay on Kubernetes 1.30+ to allow Service endpoint deregistration before Envoy terminates listeners.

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
