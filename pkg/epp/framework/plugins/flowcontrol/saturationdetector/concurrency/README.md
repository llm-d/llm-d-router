# Concurrency Detector Plugin

**Type:** `concurrency-detector`

Synchronous saturation detection and scheduling filter mechanism based on active in-flight request accounting.

## What it does

This plugin uses a two-tier approach to manage average pool load and protect individual endpoints.

### Role in Flow Control (The Gatekeeper)
The detector implements the `SaturationDetector` interface to provide a utilization gradient, allowing the Flow Controller to apply proportional backpressure.

    PoolSaturation = Aggregate Inflight Load / Aggregate Pool Capacity

In token mode, both numerator and denominator are evaluated in tokens: each endpoint's in-flight token count is capped at its `maxTokenConcurrency` before summing, then divided by the sum of all endpoints' `maxTokenConcurrency`. Capping per endpoint keeps an oversized request on one endpoint from pushing pool saturation to 1.0 while other endpoints have token capacity.

Hybrid mode is the exception: rather than one aggregate fraction, it evaluates each endpoint's saturation as the larger of its request ratio and its capped token ratio and takes the unweighted average across endpoints. This prevents distinct endpoints saturating on different dimensions from being masked by aggregate ratios that each remain low. The reported saturation is the largest of three terms: that per-endpoint average, the aggregate request ratio and the capped aggregate token ratio. The two aggregate ratios cover endpoints whose capacity exceeds the average; with one capacity for every endpoint the aggregate token ratio never exceeds the per-endpoint average.

**Dispatch reservations:** The detector implements `DispatchReservationTracker`. Flow control reserves a slot when it dispatches a request and the director releases it after the `PreRequest` hooks have published the request's in-flight load, so a burst of dispatches cannot all read the same headroom. Pending reservations are added to the aggregate in-flight request count in `requests` mode. In `hybrid` mode they are added to the aggregate request ratio, one of the three terms above; the per-endpoint average and the aggregate token ratio do not count them. `tokens` mode does not count reservations. Reservations are pool-wide: a reservation counts against this detector whichever endpoint the request is later scheduled to. When `flowControl.crossReplica` publishes band demand, the requests peer replicas dispatched and have not placed yet count as reservations too, as of each peer's last publish, so two replicas do not both read the same headroom while their requests are between dispatch and placement. The detector skips this count when its in-flight load producer sets `syncCrossReplicaState: false`, since that producer's counts never include the requests a peer places. In `requests` mode the reservations bound the saturation signal, so this detector qualifies for flow control's [burst drain](../../../../../flowcontrol/README.md#burst-drain) when it is the configured detector or every child of a `max-saturation-detector`.

**Heterogeneous Deployments:** In requests and tokens mode the detector calculates saturation globally as a single aggregate fraction, an aggregate queueing model. Aggregate Pool Capacity is the sum of each endpoint's capacity, so a pool that mixes hardware classes (e.g., H100 and L4 nodes) can give each class its own `maxConcurrency` and `maxTokenConcurrency` through `endpointOverrides`, matched on pod labels. With one capacity for every endpoint, the aggregate fraction is biased toward the state of the larger nodes. Contrast this with the Utilization Detector, which evaluates saturation as an unweighted average of individual endpoint scores.

Each evaluation records the aggregate capacity in the `flow_control_detector_capacity` gauge, labeled by the detector name, the pipeline stage and the unit, so consumers of `flow_control_pool_saturation` can read the denominator instead of mirroring the configuration. Only the unit(s) the mode evaluates are exported: `requests` in requests mode, `tokens` in tokens mode, both in hybrid mode. In hybrid mode the gauge is the denominator of the two aggregate terms only: when the per-endpoint average is the largest term, in-flight load over the gauge does not reproduce the saturation (with capacities 10, full, and 30, idle, saturation is 0.5 and in-flight over capacity is 0.25). The gauge is defined only when flow control is enabled; without it the detector is evaluated once per sheddable request against that request's candidate endpoints and the series holds the capacity of whichever subset was evaluated last.

The detector also implements `EndpointCapacityReporter`. The flow-control processor records the pool's live intake capacity as the `flow_control_pool_capacity_requests` and `flow_control_pool_capacity_tokens` gauges, labeled by the inference pool and `capacity_source` (`override`, `engine`, `config`, `default`). Each series sums the resolved capacity of the endpoints whose limit came from that source. The `engine` bucket is always zero for tokens because the token limit never resolves from the engine. A nonzero `config` or `default` series means some endpoints resolved without engine data. The reported request capacity also feeds the priority band `maxRequests` limits left unset in the flow-control configuration.

### Role in Scheduling (The Traffic Shaper)
The detector implements the `Filter` interface to protect individual endpoints. It removes endpoints from candidate lists if their local inflight count exceeds the safety limit:

    EndpointLimit = Capacity * (1 + Headroom)

Capacity is the endpoint's `maxConcurrency` or `maxTokenConcurrency`, resolved per limit: a matched `endpointOverrides` entry that sets the limit, then the explicitly configured pool-level value, then the engine-derived value, then the built-in default. The engine-derived tier applies to the request limit only; `maxTokenConcurrency` never resolves from the engine.

In tokens and hybrid modes the token check also counts the uncached tokens the incoming request would add to each endpoint (the `UncachedRequestTokens` attribute from the in-flight load producer), so an endpoint is removed when admitting the request would take it over the limit:

    InflightTokens + IncomingUncachedTokens <= TokenLimit

An endpoint with no in-flight tokens always passes the token check. A request larger than the limit can still be placed on an idle endpoint, which is the best placement the pool can offer, and the engine's own limits decide whether it runs.

This approach allows the Flow Controller to manage average pool load, while the Scheduler retains the flexibility to burst above ideal targets (the "Headroom") to satisfy affinity or scoring objectives.

**Fail-Open Fallback:** To prevent complete routing failure, if *all* candidate endpoints are filtered out (i.e., the entire cluster is over the safety limits), the filter softens and returns the original list of endpoints, allowing the scheduler's scorers to pick the least-bad option. Each such call increments the `concurrency_detector_filter_fail_open_total` counter. With `failOpen: false` the filter returns no endpoints instead, so the profile finds no endpoint and the request fails rather than overloading one. The rejection is a 429 with `x-llm-d-request-dropped-reason: rejected-saturated` when every failed scheduling profile was drained by a saturation detector filter such as this one. When another failed profile was drained by a filter that is not a saturation detector, the rejection is a 503 with `rejected-no-endpoints`.

`failOpen: false` sheds requests, it does not queue them. With flow control enabled, the two gates use different inputs: flow control releases a request when pool saturation, computed from current load, is below 1, while the filter checks current load plus the incoming request. A request that flow control has released can therefore still be rejected by the filter when it fits on no endpoint.

### Engines with a bounded queue

An engine with a cap on its waiting queue rejects a request that finds the queue full. `EndpointLimit` must not be above the requests that the engine accepts, the ones it runs plus the ones that can wait. In a pool of model servers of different sizes, one `maxConcurrency` is easily too high for the small ones.

With an [`engine-capacity-extractor`](../../../datalayer/attribute/enginecapacity/README.md) configured, the detector reads both numbers from the command line of each pod:

- With `maxConcurrency` unset, the limit of an endpoint is the number of requests its engine runs, and `headroom` adds the ones that may wait. Endpoints of different sizes need no `endpointOverrides`:

  ```yaml
  - type: engine-capacity-extractor
  - type: concurrency-detector
    parameters:
      headroom: 0.5
  ```

  Pods with `--max-num-seqs 8` get a limit of 12, and pods with `--max-num-seqs 4` one of 6.
- An `EndpointLimit` above the requests that the engine accepts logs a warning with the numbers. With `dynamicBudget`, the limits of all replicas count together. The detector logs once for each distinct number of requests that an engine accepts. In tokens mode the request limit is not used and nothing is compared.

The extractor is an Alpha plugin and needs `--allow-experimental-plugins`. Its README lists the flags. It does not read SGLang's `--max-running-requests`, so SGLang pods need a `maxConcurrency` and are not compared.

## Inputs consumed

The plugin reads the per-endpoint load that an [in-flight load producer](../../../requesthandling/dataproducer/inflightload/README.md) publishes, selected by `inFlightLoadProducerName`:
- **All modes**: the `InFlightLoad` attribute, with in-flight requests and tokens per endpoint.
- **Tokens and hybrid modes**: also the `UncachedRequestTokens` attribute, the uncached tokens the incoming request would add to each endpoint.

## Configuration

The plugin accepts JSON parameters decoding to the following fields:

- `concurrencyMode` (`string`): Evaluation mode. Valid values are `"requests"`, `"tokens"`, or `"hybrid"`. In `"hybrid"` mode both request and token accounting are evaluated. Pool saturation is the largest of three terms: the per-endpoint larger of request and token ratios averaged across endpoints, the aggregate request ratio and the aggregate token ratio, so an endpoint saturated on either dimension is reflected even when distinct endpoints saturate on different dimensions. An endpoint is filtered out when either its request load reaches the limit or its token load plus the request's uncached tokens exceeds the limit. (Default: `"requests"`)
- `maxConcurrency` (`int64`): Maximum requests in flight. Serves as the "ideal" request capacity for a single endpoint. Must be > 0. (Default: `100`)
- `maxTokenConcurrency` (`int64`): Maximum tokens in flight. The "tokens" mode equivalent of `maxConcurrency`. Must be > 0. The token limit does not resolve from the engine. (Default: `1000000`)
- `headroom` (`float64`): Allowed burst capacity above the ideal threshold, expressed as a fraction (e.g., `0.2` for 20%). Must be >= 0.0. (Default: `0.0`)
- `failOpen` (`bool`): Whether the filter returns all candidates when every candidate is over its limit. When `false` it returns none. (Default: `true`)
- `inFlightLoadProducerName` (`string`): Name of the `inflight-load-producer` instance to read. Unset selects the instance named `inflight-load-producer`, the name an unnamed instance gets. (Default: unset)
- `endpointOverrides` (`[]object`): Per-endpoint capacities for pools that mix hardware classes. Each entry is a Kubernetes label selector (`matchLabels` and/or `matchExpressions`, at least one required) matched against the endpoint's pod labels, plus `maxConcurrency` and/or `maxTokenConcurrency` (at least one required, each > 0). An entry that sets only the limit the mode does not read (`maxTokenConcurrency` in `requests` mode, `maxConcurrency` in `tokens` mode) is rejected. Entries are evaluated in order and the first match applies; a limit left unset in the entry falls through to the explicitly configured pool-level value, then the engine-derived value, then the built-in default; endpoints matching no entry resolve each limit through the same chain. (Default: none)
- `engineCapacityExtractorName` (`string`): Name of the `engine-capacity-extractor` instance whose `EngineCapacity` attribute supplies the engine-derived request capacity of an endpoint (`--max-num-seqs`, times the data-parallel engines behind the endpoint's port, parsed from the pod's serving container command line; the attribute carries no token limit). Unset selects the instance named `engine-capacity-extractor`, the name an unnamed instance gets. Engine-derived capacity applies beneath `endpointOverrides` and beneath an explicitly configured `maxConcurrency`: a request limit left unset everywhere resolves from the engine when discoverable, else from the built-in default. A request limit that resolves from the built-in default (no override matches, no capacity is configured, and the engine's value is unknown) logs a warning once per detector. Without the extractor configured, every unset request limit resolves to the built-in default. (Default: unset)

  ```yaml
  - type: concurrency-detector
    parameters:
      maxConcurrency: 32
      maxTokenConcurrency: 400000
      endpointOverrides:
      - matchLabels: {gpu-class: gb200}
        maxConcurrency: 96
        maxTokenConcurrency: 1200000
  ```
- `dynamicBudget` (`bool`): Divide each endpoint's request capacity across the live EPP replicas and compare the share against this replica's own in-flight requests. See [Dynamic budget](#dynamic-budget). (Default: `false`)
- `budgetOversubscription` (`float64`): Multiplier on each replica's share when `dynamicBudget` is set. Must be > 0. (Default: `1.0`)
- `expectedReplicas` (`int`): Replica count `dynamicBudget` divides by before the cross-replica syncer reports one. Must be >= 0; `0` keeps the full capacity until a count is known. (Default: `0`)
- `countUpstreamRequests` (`bool`): Count the requests in flight on prefill-only endpoints toward decode saturation. See [Upstream requests](#upstream-requests). Rejected in `tokens` mode and with `dynamicBudget`. (Default: `false`)

## Upstream requests

`countUpstreamRequests` is for deployments that use the coordinator with one EPP per role, where the prefill EPP holds requests back when decode is full.

### Problem

A request runs prefill first and decode second. It counts as decode load only once the decode EPP places it, so the prefill EPP does not see the requests that are still in prefill and will need decode next.

For example, suppose decode has room for 10 more requests and 50 are waiting. The prefill EPP keeps admitting requests while the first ones are in prefill, because decode still looks like it has room. When their prefills finish, more than 10 requests reach decode. The excess waits there while its KV blocks take up memory on the prefill endpoints.

### Solution

With `countUpstreamRequests: true`, the prefill EPP counts a request toward decode from the moment it is dispatched. The aggregate request ratio of the decode stage becomes:

    (Decode Inflight + Prefill Inflight + Pending Dispatches) / Decode Capacity

In the example, the prefill EPP admits 10 requests and queues the other 40 before prefill, where they hold no KV blocks. It admits more as decode requests finish.

The count covers the whole pool because no decode endpoint has been chosen yet for a request in prefill. An endpoint that serves both roles counts once, as a decode endpoint. The per-endpoint `Filter` is unchanged.

### Setup

Set the option on the decode detector in the prefill EPP:

```yaml
- type: concurrency-detector
  name: decode-concurrency
  parameters:
    maxConcurrency: 20
    countUpstreamRequests: true
```

- **Prefill EPP only.** The decode EPP would hold back requests that have finished prefill and whose KV blocks are waiting on the prefill endpoint. An EPP that places prefill and decode together would count each request twice.
- **Cross-replica syncer required.** The prefill EPP reads decode load through a syncer that covers both EPPs, such as `p2p-syncer`.
- **Choosing `maxConcurrency`.** The limit covers requests on decode plus requests in prefill, so decode runs below it by the number of requests in prefill. If throughput drops, raise it.
- **Where it applies.** Flow control and the `prefix-cache-aware-admitter` use the count. The sheddable-request check used without flow control does not.

### Limits

- **Gap between prefill and decode.** A request is not counted from the end of its prefill call until the decode EPP's updated load arrives, so decode can go over its limit. The gap covers the coordinator hop, any time in a decode EPP flow-control queue, and the sync delay after placement: up to one `syncInterval` with `p2p-syncer` and about two with `redis-syncer`.
- **Hung prefill endpoints.** Requests on a hung prefill endpoint keep holding decode capacity until they end or the endpoint leaves the pool.
- **Lost sync.** If the prefill EPP stops receiving decode load, it reads that load as zero once the synced state expires and admits too many requests, with or without this option. It recovers when sync returns.
- **Prefill EPP restarts.** More requests queue in the prefill EPP, so more fail if one of its replicas dies.

## Dynamic budget

With N active EPP replicas each enforcing the full `maxConcurrency`, a burst that reaches every replica before the cross-replica sync shows it the others' requests can put up to N times `maxConcurrency` on an endpoint. With `dynamicBudget: true` each replica enforces a share of each endpoint's request capacity (`maxConcurrency`, or the matching `endpointOverrides` value):

    Share = ceil(Capacity / LiveReplicas * budgetOversubscription)

and compares it against its own in-flight requests, read through `LocalInFlightLoad` from the producer named by `inFlightLoadProducerName`, instead of the `InFlightLoad` attribute, which holds the aggregate across replicas when cross-replica sync is on. The shares add up to at least the capacity, so total admission stays within it independent of sync lag. Requests that peer replicas dispatched and have not placed yet do not count as reservations, because they are not part of this replica's share. Pool saturation, the filter limit and `flow_control_detector_capacity` all use the share. Token capacity and token load are unchanged. Routing scorers keep reading the aggregate attribute.

A replica stops at its share even while another replica is idle, so traffic spread unevenly across replicas queues while the pool has spare capacity. `budgetOversubscription` above `1.0` trades part of the bound for that headroom.

`LiveReplicas` comes from the `dataLayer.crossReplica.syncerPluginRef` syncer when it implements `ReplicaCounter`. `redis-syncer` counts this replica plus each peer that published within `stateTTL`. `p2p-syncer` counts this replica plus each peer in the discovered peer set.

- Before the syncer reports a count, the capacity is divided by `expectedReplicas`. When `expectedReplicas` is `0`, the detector keeps the full limit and the aggregate in-flight load (the same comparison as `dynamicBudget: false`) until a count is known, and logs once.
- When the syncer stops reporting a count, the last reported count is kept.
- A producer that does not implement `LocalInFlightLoadReader` leaves the detector on the attribute, and the detector logs this once.
- Syncers that do not implement `ReplicaCounter` never report a count: set `expectedReplicas`, or the detector stays on the full limit and aggregate load.

> [!WARNING]
> Standby replicas in an active-passive deployment count toward `LiveReplicas`. With `redis-syncer` they publish like the active one. With `p2p-syncer` every standby that peer discovery finds counts, including a Ready one in priority-routing mode. With one active and one standby, the active replica would only use half the capacity. `expectedReplicas` does not change that, because it applies only until the syncer reports a count. Use `dynamicBudget` in active-active deployments.
>
> With `redis-syncer`, a replica that crashes without draining drops out of the count after `stateTTL`. During a graceful shutdown the syncer publishes a draining marker so peers stop dividing by it while its in-flight load still reaches the aggregate. With `p2p-syncer`, a replica drops out when it leaves the peer set, so one on a failed node counts until Kubernetes marks its pod NotReady.

```yaml
- type: concurrency-detector
  parameters:
    maxConcurrency: 64   # per endpoint, across all EPP replicas
    dynamicBudget: true
    expectedReplicas: 2
```

With `dynamicBudget: true` the detector reports `flow_control_effective_request_budget` (the share of the pool-level `maxConcurrency`), `flow_control_budget_replicas` and `flow_control_local_inflight_requests`; see [metrics](../../../../../../../docs/metrics.md).

## Trade-offs

Unlike the Utilization Detector, this approach reacts instantaneously to new requests, preventing sudden bursts from overwhelming an endpoint before telemetry updates. However, it suffers from two critical flaws:

1. **Open-Loop Divergence**: The detector operates as an open-loop controller, completely blind to actual hardware telemetry. While the internal counters are mathematically zero-sum and do not leak, consistent under- or over-estimations of token lengths will cause the view of pool saturation to systematically drift from the physical reality of the GPU workload.
2. **KV Cache Blindness**: Because the detector cannot observe true engine memory pressure, it is highly vulnerable to continuous-batching edge cases. If actual output generations exceed static estimates, the underlying KV cache will silently fill up. This forces the inference engine to preempt active requests and swap KV blocks to CPU memory, causing severe latency degradation (TPOT spikes) that remains completely invisible to this detector.
