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
request queuing under saturation, and orchestrating displacement (the eviction of lower-priority queued items to make
space for higher-priority ones).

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
model-server metrics that the EPP's own data layer scrapes from endpoints. Endpoints whose metrics
are older than the detector's `metricsStalenessThreshold` count as fully saturated, so if the EPP
loses its scrape path to all endpoints (network policy, metrics port change, a starved refresh
loop), dispatch halts and queued requests eventually shed at their TTL. Keep the refresh interval
comfortably inside the staleness threshold and monitor scrape health when running with flow
control on.

Tuning knobs, all under the `flowControl:` config section:

* Per-band `maxRequests` / `maxBytes` — the shedding knobs. Lower them to reject excess load at the
  queue boundary instead of buffering it (for example, to approximate the legacy immediate-shed
  behavior for sheddable traffic). An unset `maxRequests` (per band, or `flowControl.maxRequests`
  globally) follows the pool's live intake request capacity reported by the saturation detector.
  The processor samples capacity at startup and on each dispatch tick (1ms with queued work,
  100ms when idle). Without a reported capacity the static defaults apply (5000 per band, unlimited global).
  An explicitly configured value is authoritative.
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

### Decode-only admission of conditional-decode probes

In a pool split into prefill and decode endpoints, the processor gates a priority band on the
highest stage saturation, so a request waits while either stage is saturated. That includes the
conditional-decode probe (`Prefer: if-available`) that `cmd/router` sends before prefill, even when
the decode worker will serve it without remote prefill. `flowControl.decodeOnlyAdmission` (alpha,
off by default) admits such probes on decode capacity alone:

```yaml
featureGates: ["flowControl"]
flowControl:
  decodeOnlyAdmission:
    shortPromptTokens: 256      # probes with at most 256 prompt tokens
    cacheHit:                   # probes whose estimated uncached suffix is below nonCachedTokens
      maxPromptTokens: 4096     # hard cap on the prompt of this class
```

* A probe is classified before admission from the prompt tokens an in-process caller rendered
  (`cmd/router` after its render step). Without them, as in standalone EPP behind a proxy, or for a
  multimodal prompt, the probe is not classified and is gated on every stage as before.
* `shortPromptTokens` must be below the larger of the `nonCachedTokens` and `promptTokens` of the
  [`prefix-based-pd-decider`](../../../docs/disaggregation.md), which forwards every probe shorter
  than that to the decode worker whatever the cache state.
* `cacheHit` reads the prefix index of the `approx-prefix-cache-producer` the decider reads
  (`prefixMatchInfoProducerName`), best over the decode endpoints, without recording anything. It
  reads it only while prefill alone holds the probe's band back (as of the latest dispatch cycle),
  the only state in which the class changes where the probe waits, and only over the decode
  endpoints that screeners able to preview their decision before admission
  (`endpoint-pin-screener`, the strict revision of `disaggregatedset-rollout-screener`) would keep.
  The estimate hashes the prompt once more than the scheduling cycle does. The index is optimistic
  and the scheduler may pick another endpoint, so the estimate can be wrong. An estimate the
  decider does not confirm becomes a cache-miss answer (HTTP 204) and the coordinator runs
  prefill, which flow control admits as any other request. An estimate the decode worker does not
  confirm becomes a local prefill there; `maxPromptTokens` bounds it.
* A classified probe stays in its own flow, under its own fairness ID; the class comes from the
  request object, not from any header or flow ID. The processor also indexes such requests per
  flow. When a band is gated, decode is below the band's ceiling and the band holds classified
  probes, the band's fairness policy picks over a view of the band that presents, for each flow,
  its first classified probe in the flow's ordering; a request of the same flow that needs prefill
  does not block it. When nothing gates the band, every request competes as usual, so probes do not
  take priority over prefill-bound requests.
* The view is an immutable snapshot taken by the dispatch loop, safe to read from any goroutine,
  and a `FilteredBand`: a policy that keeps bookkeeping across the band (such as ThunderAgent's
  queued-session tracking) reaches every flow through `UnfilteredBand`. Fairness accounting is
  otherwise unchanged: the pick is the policy's own, the request is charged to its flow as any
  other (service, lifecycle hooks), and a round-robin cursor moves on a filtered pick as on any
  other. The one exception is that `weighted-fair-share` does not raise its virtual-time floor on
  a filtered pick, since the flows the view hides keep their claim.
* Band selection sees the same eligibility the dispatch loop applies
  (`BandSelectionParameters.Eligible`): a gated band holding probes while decode is open is
  eligible, so `cross-band-fairness-policy` shares decode capacity between such bands by weight
  and charges each for its dispatches, instead of ranking them as gated.
* Usage limit ceilings apply to the decode stage for these probes as for any stage, so headroom
  a policy keeps for higher bands holds. `soft-reflective-ceiling-policy`, which closes lower
  bands whenever any stage is saturated, is rejected with this setting, as is a saturation
  detector that does not evaluate the decode stage.
* With prefill missing from a pool that requires it, classified probes still dispatch to decode
  and are not evicted by `noEndpointRequestTTL`. Without any decode endpoint they wait: the
  fairness policy picks among the flows whose head is not a probe, so they do not block other
  flows, though a request queued behind a probe in its own flow waits for it.
* Reclamation revokes in-flight requests only for queued requests the gate holds back; probes that
  pass through an open decode stage do not count as blocked demand.
* A prefill-free dispatch reserves only the decode stage when the saturation detector supports
  stage-scoped reservations (`max-saturation-detector` passes it to its decode-scoped and unscoped
  children, not to prefill-scoped ones), and is left out of the drain-rate estimate behind
  `Retry-After`, which describes prefill-bound work.
* The index entry of a dispatched request is removed at dispatch; entries of requests cancelled
  or expired while queued are dropped within one cleanup sweep interval.
* Requires the `flowControl` feature gate, exactly one `prefix-based-pd-decider` with a positive
  `nonCachedTokens`, and a saturation detector that reports stage saturation, such as
  `max-saturation-detector` over stage-scoped `concurrency-detector` children.
* `llm_d_epp_flow_control_decode_only_requests_total` counts classified probes that reached
  admission, by class and outcome (see [metrics.md](../../../docs/metrics.md)).
* `make bench-decode-only-admission` runs a hermetic benchmark of the mode: `cmd/router` against
  simulated prefill and decode pods, in prefill-saturated, decode-saturated and low-load regimes,
  gated on concurrency detectors or on `utilization-detector`.
  The header of [`decode_only_bench_test.go`](../../../cmd/router/decode_only_bench_test.go)
  describes the model and its parameters.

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

Two plugins read the published peer band demand to coordinate dispatch across replicas:
[`peer-demand-holdback-policy`](../framework/plugins/flowcontrol/usagelimits/peerdemand/README.md)
gates lower priority bands while any peer replica has higher-priority demand queued or recently
dispatched, and [`concurrency-detector`](../framework/plugins/flowcontrol/saturationdetector/concurrency/README.md)
counts peer dispatching requests as reservations against pool concurrency capacity. Queues,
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
            F -- "defines" --> P(Plugins: Queues & Policies);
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
    interfaces for all pluggable logic. It features a two-tier policy system for `Fairness` (decisions *between*
    different flows) and `Ordering` (decisions *within* a single flow) logic, covering both request dispatch and
    displacement.

3.  **The `SafeQueue` (`./contracts`, `./queue`)**: The `contracts.SafeQueue` interface defines concurrent-safe
    request storage, and `./queue` provides the priority-queue implementation whose dispatch order is determined by
    the flow's configured `OrderingPolicy`.

4.  **The `FlowRegistry` (`./registry`, `./contracts`)**: This is the stateful control plane of the system. It manages
    the configuration and lifecycle of all flows, policies, and queues. It presents a view of its state to the
    `FlowController` worker.

5.  **Core Types and Service Contracts (`./types`, `./contracts`)**: These packages define the foundational data
    structures (e.g., `FlowControlRequest`), errors, and service interfaces that decouple the engine from its
    dependencies, following a "Ports and Adapters" architectural style.
