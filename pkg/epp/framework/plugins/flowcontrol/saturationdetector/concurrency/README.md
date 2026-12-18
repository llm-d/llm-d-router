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

**Dispatch reservations:** The detector implements `DispatchReservationTracker`. Flow control reserves a slot when it dispatches a request and the director releases it after the `PreRequest` hooks have published the request's in-flight load, so a burst of dispatches cannot all read the same headroom. Pending reservations are added to the aggregate in-flight request count in `requests` mode. In `hybrid` mode they are added to the aggregate request ratio, one of the three terms above; the per-endpoint average and the aggregate token ratio do not count them. `tokens` mode does not count reservations. Reservations are pool-wide: a reservation counts against this detector whichever endpoint the request is later scheduled to. When `flowControl.crossReplica` publishes band demand, the requests peer replicas dispatched and have not placed yet count as reservations too, as of each peer's last publish, so two replicas do not both read the same headroom while their requests are between dispatch and placement. In `requests` mode the reservations bound the saturation signal, so this detector qualifies for flow control's [burst drain](../../../../../flowcontrol/README.md#burst-drain) when it is the configured detector or every child of a `max-saturation-detector`.

**Heterogeneous Deployments:** In requests and tokens mode the detector calculates saturation globally as a single aggregate fraction, an aggregate queueing model. Aggregate Pool Capacity is the sum of each endpoint's capacity, so a pool that mixes hardware classes (e.g., H100 and L4 nodes) can give each class its own `maxConcurrency` and `maxTokenConcurrency` through `endpointOverrides`, matched on pod labels. With one capacity for every endpoint, the aggregate fraction is biased toward the state of the larger nodes. Contrast this with the Utilization Detector, which evaluates saturation as an unweighted average of individual endpoint scores.

Each evaluation records the aggregate capacity in the `flow_control_detector_capacity` gauge, labeled by the detector name, the pipeline stage and the unit, so consumers of `flow_control_pool_saturation` can read the denominator instead of mirroring the configuration. Only the unit(s) the mode evaluates are exported: `requests` in requests mode, `tokens` in tokens mode, both in hybrid mode. In hybrid mode the gauge is the denominator of the two aggregate terms only: when the per-endpoint average is the largest term, in-flight load over the gauge does not reproduce the saturation (with capacities 10, full, and 30, idle, saturation is 0.5 and in-flight over capacity is 0.25). The gauge is defined only when flow control is enabled; without it the detector is evaluated once per sheddable request against that request's candidate endpoints and the series holds the capacity of whichever subset was evaluated last.

### Role in Scheduling (The Traffic Shaper)
The detector implements the `Filter` interface to protect individual endpoints. It removes endpoints from candidate lists if their local inflight count exceeds the safety limit:

    EndpointLimit = Capacity * (1 + Headroom)

Capacity is the endpoint's `maxConcurrency` or `maxTokenConcurrency`, from the first matching entry of `endpointOverrides` or the pool-level value.

In tokens and hybrid modes the token check also counts the uncached tokens the incoming request would add to each endpoint (the `UncachedRequestTokens` attribute from the in-flight load producer), so an endpoint is removed when admitting the request would take it over the limit:

    InflightTokens + IncomingUncachedTokens <= TokenLimit

An endpoint with no in-flight tokens always passes the token check. A request larger than the limit can still be placed on an idle endpoint, which is the best placement the pool can offer, and the engine's own limits decide whether it runs.

This approach allows the Flow Controller to manage average pool load, while the Scheduler retains the flexibility to burst above ideal targets (the "Headroom") to satisfy affinity or scoring objectives.

**Fail-Open Fallback:** To prevent complete routing failure, if *all* candidate endpoints are filtered out (i.e., the entire cluster is over the safety limits), the filter softens and returns the original list of endpoints, allowing the scheduler's scorers to pick the least-bad option. With `failOpen: false` the filter returns no endpoints instead, so the profile finds no endpoint and the request fails rather than overloading one. The rejection is a 429 with `x-llm-d-request-dropped-reason: rejected-saturated` when every failed scheduling profile was drained by a saturation detector filter such as this one. When another failed profile was drained by a filter that is not a saturation detector, the rejection is a 503 with `rejected-no-endpoints`.

With the default admission settings, `failOpen: false` sheds requests. With flow control enabled, the two gates use different inputs: flow control releases a request when pool saturation, computed from current load, is below 1, while the filter checks current load plus the incoming request. A request that flow control has released can therefore still be rejected by the filter when it fits on no endpoint.

### Projected admission

With `projectedAdmission: true`, flow control checks the selected request against each endpoint's limits and the priority band's ceiling. It uses the uncached token estimate for that endpoint. Only endpoints that fit reach scheduling, even when `failOpen` is true. If none fit, the request keeps its queue position and original deadline. A cache hit behind a blocked request in the same FIFO queue waits its turn.

For example, eight endpoints each carry 627,000 tokens and two are idle. With a token capacity of 1,000,000 per endpoint and a 55% ceiling, another 627,000 tokens would raise pool usage from 50.16% to 56.43%. That request waits. A request from another queue with 626,944 tokens cached on a busy endpoint can fit there for 56 tokens if the request limits also allow it.

Use a single scheduling profile with this detector first, uniform hybrid capacities, flow control and an explicit `inFlightLoadProducerName`. The detector must be the pool detector or the only child of the pool detector. Requests need tokenized input. Producer errors fail admission. Candidate preparation can run while queued. Pool membership changes invalidate prepared candidates, and the router checks prefix credit again when a blocked estimate fits.

The router reserves capacity for concurrent placements. Until the picker selects a target, each eligible endpoint must have room for its share of the pending work if selected. The pool counts each pending request once at its highest possible cost. After selection, only the chosen endpoint's estimate counts. The reservation ends when `PreRequest` publishes the load or placement fails. Peer dispatch counts contribute to request pressure. Token reservations are local to each router.

## Inputs consumed

The plugin reads the per-endpoint load that an [in-flight load producer](../../../requesthandling/dataproducer/inflightload/README.md) publishes, selected by `inFlightLoadProducerName`:
- **All modes**: the `InFlightLoad` attribute, with in-flight requests and tokens per endpoint.
- **Tokens and hybrid modes**: also the `UncachedRequestTokens` attribute, the uncached tokens the incoming request would add to each endpoint.

## Configuration

The plugin accepts JSON parameters decoding to the following fields:

- `concurrencyMode` (`string`): Evaluation mode. Valid values are `"requests"`, `"tokens"`, or `"hybrid"`. In `"hybrid"` mode both request and token accounting are evaluated. Pool saturation is the largest of three terms: the per-endpoint larger of request and token ratios averaged across endpoints, the aggregate request ratio and the aggregate token ratio, so an endpoint saturated on either dimension is reflected even when distinct endpoints saturate on different dimensions. An endpoint is filtered out when either its request load reaches the limit or its token load plus the request's uncached tokens exceeds the limit. (Default: `"requests"`)
- `maxConcurrency` (`int64`): Maximum requests in flight. Serves as the "ideal" request capacity for a single endpoint. Must be > 0. (Default: `100`)
- `maxTokenConcurrency` (`int64`): Maximum tokens in flight. The "tokens" mode equivalent of `maxConcurrency`. Must be > 0. (Default: `1000000`)
- `headroom` (`float64`): Allowed burst capacity above the ideal threshold, expressed as a fraction (e.g., `0.2` for 20%). Must be >= 0.0. (Default: `0.0`)
- `projectedAdmission` (`bool`): Check the incoming cost before dispatch. Defaults to `false`.
- `failOpen` (`bool`): Whether the filter returns all candidates when every candidate is over its limit. When `false` it returns none. (Default: `true`)
- `inFlightLoadProducerName` (`string`): Name of the `inflight-load-producer` instance to read. Unset selects the instance named `inflight-load-producer`, the name an unnamed instance gets. (Default: unset)
- `endpointOverrides` (`[]object`): Per-endpoint capacities for pools that mix hardware classes. Each entry is a Kubernetes label selector (`matchLabels` and/or `matchExpressions`, at least one required) matched against the endpoint's pod labels, plus `maxConcurrency` and/or `maxTokenConcurrency` (at least one required, each > 0). An entry that sets only the limit the mode does not read (`maxTokenConcurrency` in `requests` mode, `maxConcurrency` in `tokens` mode) is rejected. Entries are evaluated in order and the first match applies; a limit left unset in the entry keeps the pool-level value; endpoints matching no entry use the pool-level values. (Default: none)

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

## Trade-offs

Unlike the Utilization Detector, this approach reacts instantaneously to new requests, preventing sudden bursts from overwhelming an endpoint before telemetry updates. However, it suffers from two critical flaws:

1. **Open-Loop Divergence**: The detector operates as an open-loop controller, completely blind to actual hardware telemetry. While the internal counters are mathematically zero-sum and do not leak, consistent under- or over-estimations of token lengths will cause the view of pool saturation to systematically drift from the physical reality of the GPU workload.
2. **KV Cache Blindness**: Because the detector cannot observe true engine memory pressure, it is highly vulnerable to continuous-batching edge cases. If actual output generations exceed static estimates, the underlying KV cache will silently fill up. This forces the inference engine to preempt active requests and swap KV blocks to CPU memory, causing severe latency degradation (TPOT spikes) that remains completely invisible to this detector.
