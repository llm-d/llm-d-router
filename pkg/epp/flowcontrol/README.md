# Flow Control Module

## Introduction

In a multi-tenant, heterogeneous inference serving environment, managing diverse SLOs and fairness requirements is
critical. Today, the serving stack often relies on a simple "best-effort" or FIFO (First-In, First-Out) basis for
handling requests. This is insufficient and leads to significant problems:

* **Head-of-Line Blocking**: A long-running, low-priority request can block short, high-priority requests, violating
  SLOs.
* **Lack of Predictability**: Without proper queuing and prioritization, it's impossible to provide predictable latency
  guarantees to different tenants.
* **Inability to Handle Saturation**: Under heavy load, the system has no graceful way to manage overload, leading to
  cascading failures instead of controlled degradation.

The Flow Controller is a sophisticated library designed to solve these problems. It acts as a crucial gatekeeper that
decides *if* and *when* a request should proceed to be scheduled. Its primary mission is to enable predictable, fair,
and efficient utilization of shared backend resources by enforcing prioritization, applying fairness policies, managing
request queuing under saturation with capacity-limit admission rejection, and optionally evicting lower-priority
in-flight dispatched requests when higher-priority bands are head-of-line blocked on a non-empty pool.

It is designed for extensibility, allowing custom logic for policies and queuing mechanisms to be plugged into a robust,
high-performance orchestration engine.

### Role in the Gateway API Inference Extension

Within the Gateway API Inference Extension's Endpoint Picker (EPP), the Flow Controller acts as a crucial gatekeeper
between the Routing and Scheduling layers. It decides *if* and *when* a request, already assigned to a logical flow
(e.g., a specific workload or tenant), should proceed to be scheduled onto a backend resource. It is the primary
mechanism for managing diverse SLOs, ensuring fairness among competing workloads, and maintaining system stability under
high load.

### Enabling, disabling, and tuning

Flow control is disabled by default and is enabled explicitly, via the `flowControl` feature gate
in the EPP config:

```yaml
featureGates: ["flowControl"]
```

With the gate off, the legacy saturation-only admission path is used. With it on, saturation no
longer pushes excess requests into each model server's local queue: they wait in the EPP and
dispatch by priority as capacity frees, with queue wait bounded by a TTL. Sheddable
(negative-priority) requests buffer under the same TTL and capacity rules instead of being
rejected immediately on saturation. Enabling the layer changes queueing behavior under load, so
review the tuning knobs below as part of turning it on.

Setting a `flowControl:` config section while the gate is disabled logs a warning: everything in it
except `saturationDetector` (which the legacy admission path also uses) is ignored.

Operationally, dispatch decisions depend on fresh endpoint metrics: saturation detection reads the
model-server metrics that the EPP's own data layer scrapes from endpoints. Under `utilization-detector`'s
default `stalenessPolicy: "saturated"`, endpoints with missing metrics or metrics older than
`metricsStalenessThreshold` count as fully saturated (`1.0`), so if the EPP loses its scrape path to
all endpoints (network policy, metrics port change, a starved refresh loop), dispatch halts and
queued requests eventually shed at their TTL. Configuring `stalenessPolicy: "ignore"` instead
excludes stale endpoints from the saturation average, scoring `0.0` so dispatch continues when all
candidates are stale. Keep the refresh interval comfortably inside the staleness threshold and
monitor scrape health when running with flow control on.

Tuning knobs, all under the `flowControl:` config section:

* Per-band `maxRequests` / `maxBytes` — the shedding knobs. Lower them to reject excess load at the
  queue boundary instead of buffering it (for example, to approximate the legacy immediate-shed
  behavior for sheddable traffic). An unset per-band `maxRequests` follows the pool's live intake
  request capacity reported by the saturation detector. The processor samples capacity at startup
  and on each dispatch tick (1ms with queued work, 100ms when idle). Without a reported capacity
  the band default of 5000 applies. An explicitly configured value is authoritative. The global
  `flowControl.maxRequests` applies only when configured, so a backlog in one band does not use up
  the queue room of another.
* Per-band `maxRequestsPerFlow` / `maxBytesPerFlow` bound each flow's queued requests and bytes.
  Each limit is disabled when omitted or zero. Both limits must permit admission, including at the
  exact boundary; aggregate band and global limits still apply. Dispatch and cleanup release queue
  capacity. Limits use Kubernetes resource quantities and can be set on `priorityBands`,
  `defaultPriorityBand`, and `defaultNegativePriorityBand`. While the pool has endpoints, a request
  refused only by its own flow's limit gets 429 with reason `rejected-flow-limit`; a request refused
  by a full band or global limit gets `rejected-saturated`, even if its flow is also at its limit.
  With no endpoints, every capacity refusal is 503 `rejected-no-endpoints`.
* `defaultRequestTTL` — the queue-wait budget against a pool that has endpoints, and the other way a
  request is shed. Keep it under the client or gateway deadline, and size it to the time-to-first-token
  budget you are willing to spend waiting on a saturated pool. Priority-band entries and templates
  may replace the global value, including with `0s` for unbounded queue wait. Clients may request a
  shorter TTL with `x-llm-d-inference-ttl` using Go duration syntax. A positive header also sets a TTL
  when the selected band uses `0s`. The header cannot extend a finite configured TTL. These TTLs apply
  while the pool has endpoints. When the pool is empty, `noEndpointRequestTTL` controls how long
  requests wait.
* `noEndpointRequestTTL` — the queue-wait budget that replaces `defaultRequestTTL` while the pool has
  no endpoints, where the queue acts as a scale-from-zero waiting room. Left unset it follows
  `defaultRequestTTL`, so splitting the regimes is opt-in. Size it above pod startup (image pull plus
  weight load) if you want requests to survive a cold start; a request shed here is reported as
  `EvictedNoEndpoints` and returns 503 rather than 429. Which budget applies is
  re-evaluated while a request is queued, so a pool that scales up moves its queued requests onto
  `defaultRequestTTL`. A long budget only helps if the caller waits, so pair it with a gateway request
  timeout at least as long. In a pool split by role, a stage listed in the `requiredStages` parameter
  of [`max-saturation-detector`](../framework/plugins/flowcontrol/saturationdetector/composite/README.md)
  that has no endpoints is handled as a pool with no endpoints.
* The priority-holdback usage-limit policy — a gating knob, not a shedding one. It lowers the
  admission ceiling for low-priority traffic as utilization rises, so that traffic waits in queue
  rather than being rejected; it sheds only by way of the two limits above. Configure it via
  `usageLimitPolicyPluginRef`.

For example, limit each flow to 100 queued requests and 1 MiB within a band that holds up to
1000 requests and 16 MiB:

```yaml
featureGates: ["flowControl"]
flowControl:
  defaultPriorityBand:
    maxRequests: "1000"
    maxBytes: "16Mi"
    maxRequestsPerFlow: "100"
    maxBytesPerFlow: "1Mi"
```

### Burst drain

Without burst drain, the processor dispatches at most one queued request per arrival and per 1ms
dispatch tick, which caps backlog draining at about 1,000 requests per second per replica. Burst
drain runs whenever the saturation detector qualifies. Each tick then runs dispatch steps until one
of these holds:

* 8 steps have run.
* The steps have run for 0.5ms. The step that crosses the budget completes, so every burst runs at
  least one step.
* A step dispatches nothing because the pool is saturated or the queues are empty.
* A new request is waiting on the enqueue channel, so it is ranked before the next dispatch.

Each step is a full dispatch cycle: it re-reads saturation and re-selects the band, so priority
order and usage limits apply to every request in the burst.

Bursting takes effect only when the saturation detector's dispatch reservations bound every signal
its saturation reports, so each step sees the previous step's reservation:

* `concurrency-detector` in `requests` mode qualifies. `tokens` mode does not count reservations,
  and `hybrid` mode reports token and per-endpoint ratios that reservations do not change.
* `max-saturation-detector` qualifies when every child qualifies. A composite that mixes a
  qualifying child with `utilization-detector` or a non-qualifying `concurrency-detector` keeps one
  dispatch per tick.
* Any other detector keeps one dispatch per tick.

Reservations are pool-wide, so bursting does not change pool-level accounting. Per-endpoint load
is published by the in-flight load producer's `PreRequest`, after the request is scheduled, so
requests dispatched in the same tick are scheduled against the same per-endpoint counts. The 8-step
cap bounds how many requests can be scheduled against one set of counts.

### Decode continuations

In a prefill/decode split behind a coordinator, one client request reaches the EPP twice: once for
its prefill call and once for its decode call, and by default both wait in the queue. When the KV
handoff is one-shot (`kv-nixl` with `remote_block_ids`, `kv-offloading`, SGLang), the prefill worker
holds the prompt's KV until the decode call pulls it. Queued behind new requests while prefill is
saturated, the decode call can outlast that hold, and the held blocks keep new prefills from
starting.

The coordinator marks such a decode call with `x-llm-d-decode-continuation: true`. With
`decodeContinuationBypass: true`, the EPP admits a marked call without queuing it:

```yaml
featureGates: ["flowControl"]
flowControl:
  decodeContinuationBypass: true
```

* The mark is honored only from a trusted caller: the in-process trust token, a verified
  `x-llm-d-trusted-caller-auth`, or `bodyFieldsSanitizationPolicy: trustCaller`. Otherwise it is
  dropped and the call queues as usual. It is never forwarded to a model server.
* A bypassed call is not gated on saturation, does not count against queue limits, and has no queue
  TTL. Its request was admitted once already, at its prefill call. Dispatch gates new calls on the
  higher of the prefill and decode saturation, so once decode saturates no new prefill call
  dispatches, and decode load past the threshold is bounded by the prefill calls already in flight.
* The bypass applies only while at least one candidate endpoint serves decode (an endpoint with the
  `decode`, `prefill-decode` or `encode-prefill-decode` role, or with no role label). Otherwise the continuation queues as
  usual and waits for a decode endpoint, instead of failing at scheduling.
* Scheduling filters still apply: a `concurrency-detector` filter with `failOpen: false` can still
  reject a continuation when decode is full.
* `llm_d_epp_flow_control_decode_continuations_bypassed_total` counts bypassed calls.

### Multiple active replicas

Each active EPP replica runs its own flow controller. Queues, fairness accounting, and the queue
capacity limits (global, per band, and per flow) are per replica, so N active replicas can together
queue up to N times each limit.

A replica dispatches queued requests while pool saturation, as reported by the saturation detector,
is below the band's usage limit. `utilization-detector` reads model-server metrics, which count
requests from every replica but lag by the scrape interval. Its
[scrape-lag compensation and projected KV cache growth](../framework/plugins/flowcontrol/saturationdetector/utilization/README.md)
count other replicas' requests only through a synced in-flight load producer.
`concurrency-detector` reads the in-flight load tracked by the producer named in its
`inFlightLoadProducerName`:

* Without a syncer that shares state across replicas, the load counts only this replica's requests.
  Each replica dispatches up to the full pool capacity, so N replicas dispatch up to N times the pool
  capacity.
* With a syncer that shares state across replicas, such as `redis-syncer` set as
  `dataLayer.crossReplica.syncerPluginRef`, and `syncCrossReplicaState` left at its default on the
  producer, the load adds the other replicas' published values to this replica's live count. The
  other replicas' values lag by up to about two publication cycles (`syncInterval`). Requests that
  reach several replicas within that lag can be dispatched against the same free capacity, and a
  burst that reaches every replica at once can be dispatched up to N times the pool capacity.
  With [burst drain](#burst-drain) enabled, replicas that drain their backlogs within the same lag
  can overshoot the same way. The
  [Redis syncer](../framework/plugins/datalayer/cross_plugin/redis/README.md) describes which peer
  values count while Redis is unreachable and when a stopped replica drops out.

In `requests` mode, a fixed share per replica keeps total dispatch within the pool capacity
independent of sync lag and syncer health. Point `concurrency-detector` at an in-flight load producer
with `syncCrossReplicaState: false`, and set its `maxConcurrency` to the intended per-endpoint limit
divided by the number of active replicas. `tokens` mode does not count
[dispatch reservations](../framework/plugins/flowcontrol/saturationdetector/concurrency/README.md),
and `hybrid` mode counts them only against the request limit, so a divided `maxTokenConcurrency` is
not a strict bound.

As the configured saturation detector, `concurrency-detector` is also added to every scheduling
profile as a filter, which applies the share, plus `headroom`, to each endpoint. Scorers can keep the
shared view through a second producer that leaves `syncCrossReplicaState` at its default. For a
per-endpoint limit of 10 on two replicas, with a syncer configured:

```yaml
featureGates: ["flowControl"]
plugins:
- type: inflight-load-producer # synced, read by consumers that leave inFlightLoadProducerName unset
- type: inflight-load-producer
  name: admission-load
  parameters:
    syncCrossReplicaState: false
- type: concurrency-detector
  parameters:
    maxConcurrency: 5
    inFlightLoadProducerName: admission-load
flowControl:
  saturationDetector:
    pluginRef: concurrency-detector
```

Fixed shares have these costs:

* A change in replica count, including one made by EPP autoscaling, needs a configuration change.
* A rolling update that starts new replicas before the old ones finish, as the chart's all-active
  Deployment does by default, runs more replicas than the shares assume, so total dispatch can exceed
  the pool capacity until the rollout completes.
* A replica does not use capacity that another replica leaves idle. When traffic reaches the
  replicas unevenly, or a replica is down, requests wait in one replica's queue while the pool runs
  below capacity.
* Replicas that share one configuration, as in a Deployment, get equal shares. `maxConcurrency` is a
  positive integer, so the remainder of a limit that the replica count does not divide goes unused,
  and a limit lower than the replica count cannot be enforced.

`dynamicBudget: true` on `concurrency-detector` computes the request share at runtime from the live
replica count that the cross-replica syncer reports, and compares it against each replica's own
in-flight requests, so it needs neither a second producer nor a configuration change when the
replica count changes. Token capacity is not divided. A replica that is draining on SIGTERM is
excluded from the live count while its in-flight load still reaches peers. See
[Dynamic budget](../framework/plugins/flowcontrol/saturationdetector/concurrency/README.md#dynamic-budget).

#### Publishing priority band demand

`flowControl.crossReplica` publishes each replica's queued requests and bytes per priority band to
the other replicas of the same EPP deployment. It takes the same fields as `dataLayer.crossReplica`
(`syncerPluginRef`, `syncInterval`, `publishTimeout`) and is configured independently of it; both can
reference the same syncer instance. If `syncerPluginRef` is unset, nothing is published.

Any `CrossReplicaSyncer` works. The publisher calls `Set`, or `SetBatch` when the syncer
implements it, and never deletes: a band the registry removes is idle, so its last published value
is zero and expires after the syncer's state TTL. After each publish that wrote every band it calls
`Get` once per band to read the peers' demand. A cycle with a failed write reads nothing, since a
syncer can answer `Get` from a local cache while its store is unreachable, and the peer view ages
out after five sync intervals without a read. `publishTimeout` bounds one band write, or one
batch chunk when the syncer batches; each syncer's README describes how it applies the timeout.
Every priority band is published on each cycle, including idle bands. Values are shared under the
state key `flowcontrol-priorityband-demand:<namespace>/<name>`, where `<name>` is the InferencePool,
the EPP Deployment in `--endpoint-selector` mode, or `--pool-name` (default `epp`) in file-discovery
mode, so separate EPP deployments on one syncer do not mix their demand.

```yaml
featureGates: ["flowControl"]
plugins:
- type: redis-syncer
  parameters:
    address: redis.example:6379
flowControl:
  crossReplica:
    syncerPluginRef: redis-syncer
    syncInterval: 200ms
    publishTimeout: 1s
```

Each replica also publishes a snapshot of all its bands under one ID, `all`, in the state key
`flowcontrol-priorityband-snapshot:<namespace>/<name>`: per band, the requests held, the queue
time and count of the requests dispatched, expired (`EvictedTTL`) or cancelled while queued
(`EvictedContextCancelled`) in the last 30 s, and when the
last one was dispatched.
Every replica then calls `Get` on that ID once per cycle and exports the sum over the replicas,
including bands only its peers have, as the `llm_d_epp_flow_control_replicas_*` gauges labeled with
the bare `<name>` (see [the metrics](../../../docs/metrics.md)). A multi-cluster hub scrapes one
replica and still sees the queues of all of them. When `Get` fails, the gauges keep their
last values.

Three plugins read the published peer band demand to coordinate dispatch across replicas:
[`peer-demand-holdback-policy`](../framework/plugins/flowcontrol/usagelimits/peerdemand/README.md)
gates lower priority bands while any peer replica has higher-priority demand queued or recently
dispatched, [`concurrency-detector`](../framework/plugins/flowcontrol/saturationdetector/concurrency/README.md)
counts peer dispatching requests as reservations against pool concurrency capacity, and
[`utilization-detector`](../framework/plugins/flowcontrol/saturationdetector/utilization/README.md)
counts them as reservations in its queue estimate. Queues,
per-replica queue capacity limits, and intra-band fairness accounting remain per replica as
described above. Publish outcomes and staleness are reported under the state key by the
[cross-replica sync metrics](../../../docs/metrics.md#cross-replica-state-sync).

### Per-team QoS classes

Flow control dispatches by priority band, then by fairness flow within a band. Three plugins layer
per-team service classes onto that hierarchy:

* [`qos-contract`](../framework/plugins/requesthandling/requestheader/qoscontract/README.md) maps
  each team to a class's band priority and moves traffic outside the team's contract one class down.
* `program-aware-fairness` with `strategy: las` shares a band between teams by least attained
  service.
* `latency-reporter` records TTFT and TPOT per class, prompt-length bucket and prefill/decode
  path; latency targets are applied in PromQL.

A sample is shipped at
[`test/e2e/artifacts/config/qos-epp-config.yaml`](../../../test/e2e/artifacts/config/qos-epp-config.yaml).

### High Level Architecture

The following diagram illustrates the high-level dependency model and request flow for the system. It shows how
concurrent client requests are managed by the central `FlowController`, which in turn relies on a set of decoupled
components to make its decisions. Each component package in this module will contain its own more detailed architectural
diagrams.

```mermaid
graph LR
    %% Style Definitions
    classDef default fill:#fff,stroke:#333,stroke-width:1.5px,color:#000;
    classDef client fill:#dcfce7,stroke:#333;
    classDef system_entry fill:#fef9c3,stroke:#333;
    classDef downstream_ok fill:#dbeafe,stroke:#333;
    classDef downstream_err fill:#fee2e2,stroke:#333;

    %% Client Goroutines (Fan-In)
    subgraph Client Goroutines
        direction TB
        R1(Goroutine 1);
        R2(Goroutine N);
    end

    %% Flow Control System
    subgraph Flow Control System
        C{Flow Controller Engine};

        subgraph Internal Interactions
            direction LR
            D(Contracts) -- "abstracts state" --> E(Flow Registry);
            D -- "abstracts load" --> SD(Saturation Detector);
            E -- "configures" --> F(Framework);
            F -- "defines" --> P(Policies);
        end

        C -- "Orchestrates via<br>abstractions" --> D;
    end

    %% Downstream Actions (Fan-Out)
    subgraph Downstream Actions
       direction TB
       A1(Outcome: Dispatched<br>Proceed to Scheduler);
       A2(Outcome: Rejected<br>Return Error);
    end

    %% Connections
    R1 -- "calls & blocks" --> C;
    R2 -- "calls & blocks" --> C;
    C -- "unblocks 'goroutine 1'" --> A1;
    C -- "unblocks 'goroutine N'" --> A2;

    %% Apply Classes
    class R1,R2 client;
    class C system_entry;
    class A1 downstream_ok;
    class A2 downstream_err;
    class D,E,F,P,SD default;
```

## Architectural Pillars

The Flow Controller framework is built on several key components that work in concert. This architecture is designed to
be highly modular and scalable, with clear separation of concerns. For a deep dive into the specific design choices and
their justifications, please refer to the detailed documentation within the relevant sub-packages.

1.  **The `FlowController` Engine (`./controller`)**: The central, orchestrator responsible for the main request
    processing loop. It manages a worker that distributes incoming requests, apply policies, and dispatch
    requests to the backends. Its design focuses on high throughput and backpressure.

2.  **Pluggable `Policy` Contracts (`/pkg/epp/framework/interface/flowcontrol`)**: The plugin SDK defines the core
    interfaces for pluggable flow-control logic. Dispatch combines `BandSelectionPolicy` (ordering priority bands),
    `UsageLimitPolicy` and `SaturationDetector` (gating bands by pool load), `FairnessPolicy` (selecting among flows
    within a band), and `OrderingPolicy` (ranking requests within a flow tier). In-flight request eviction uses separate
    `EvictionFilterPolicy` and `EvictionOrderingPolicy` interfaces.

3.  **The `SafeQueue` (`./contracts`, `./queue`)**: The `contracts.SafeQueue` interface defines concurrent-safe
    request storage, and `./queue` provides the priority-queue implementation, which orders resumed items
    (`FlowControlRequest.Resumed() == true`) ahead of fresh items and applies the band's configured `OrderingPolicy`
    within each tier.

4.  **The `FlowRegistry` (`./registry`, `./contracts`)**: This is the stateful control plane of the system. It manages
    the configuration and lifecycle of all flows, policies, and queues. It presents a view of its state to the
    `FlowController` worker.

5.  **Core Types and Service Contracts (`./types`, `./contracts`)**: `./types` defines request outcomes
    (`QueueOutcome`) and rejection/eviction errors, while `./contracts` defines the service interfaces
    (`FlowRegistry`, `ManagedQueue`, `SafeQueue`, `EndpointCandidates`) and lookup/handle errors that decouple the
    engine from its dependencies, following a "Ports and Adapters" architectural style (while request contracts such as
    `FlowControlRequest` live in `/pkg/epp/framework/interface/flowcontrol`).
