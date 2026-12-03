# Shortest Job First (SJF) Ordering Policy

**Type:** `sjf-ordering-policy`

Registered at **Alpha** stability, so the EPP requires `--allow-experimental-plugins`. Without the flag the EPP refuses to start.

The SJF ordering policy favors requests with smaller estimated processing cost. It orders by arrival time delayed in proportion to cost, so smaller requests move ahead while `maxDelaySeconds` limits how long any request can be passed.

## Why Choose This Policy?

- **Lower Average Latency:** Serving short requests before long ones lowers the mean time requests spend waiting in the queue when byte size tracks service time.
- **Short Requests Are Not Blocked:** A small request can be dispatched ahead of a larger request that arrived earlier. Which larger requests it can pass depends on the fairness policy (see [Pairing with a Fairness Policy](#pairing-with-a-fairness-policy)).

## What It Does

A request's cost is its body size (`ByteSize`). Each request is ordered as if it arrived later by a delay proportional to its size:

`DelayedArrival = EnqueueTime + maxDelaySeconds * min(ByteSize / referenceBytes, 1)`

- Requests with **earlier delayed arrivals** are prioritized; ties fall back to FCFS (First-Come, First-Served) by logical enqueue time.
- A small request can move ahead of a larger one that arrived up to its delay difference earlier.
- A request is never passed by a request that arrived more than `maxDelaySeconds` after it, so once `maxDelaySeconds` has elapsed since its arrival, no new request is dispatched ahead of it. Its added wait compared with FCFS is the time to dispatch the requests that arrived within that window, which can exceed `maxDelaySeconds`.
- All requests of `referenceBytes` or more receive the full delay, so they are served FCFS relative to each other.
- The ordering key is fixed when a request is enqueued, so it does not change while the request waits.

### Tuning

The size weight is `maxDelaySeconds / referenceBytes` seconds per byte. With `maxDelaySeconds: 0`, every delay is zero and the order is FCFS. When the delays are much longer than the gaps between arrivals, requests below `referenceBytes` are ordered by size. To approach pure size order, set `referenceBytes` at or above the largest expected request and `maxDelaySeconds` well above typical queue wait; the bound on how long a request can be passed grows with `maxDelaySeconds`.

## Inputs consumed

This policy inspects the following attributes of the request item:
- **Request Byte Size**: Used as the processing-cost estimate.
- **Logical Enqueue Time**: Used as a tie-breaker.

## Behavior and Queue Pairing

Like EDF, this policy relies on a heap-based priority queue that keeps items sorted by `Less`.

### Pairing with a Fairness Policy

The policy orders the requests inside each flow. Whether the size order also applies across flows depends on the band's fairness policy:

- **`global-strict-fairness-policy` (the default):** the fairness policy compares the head request of every flow in the band with this policy's `Less`, so the size order applies across the whole band. A flow that sends small requests is served ahead of the larger requests of every other flow in the band.
- **`round-robin-fairness-policy` and `weighted-fair-share-fairness-policy`:** the fairness policy chooses the flow without comparing requests, and this policy orders requests only within that flow. One flow's small requests cannot pass another flow's large requests.

Across priority bands, the band selection policy decides the order, so a higher-priority band is served first regardless of request size.

When several tenants share a band, pair this policy with `round-robin-fairness-policy` or `weighted-fair-share-fairness-policy`. Use `global-strict-fairness-policy` only when serving small requests first across all tenants in the band is intended.

## Configuration

| Parameter | Type | Default | Description |
|---|---|---|---|
| `maxDelaySeconds` | float | `2` | Only requests that arrived within this many seconds after a request can be dispatched ahead of it. `0` orders FCFS. Must be non-negative and below about 9.2e9, the largest duration `time.Duration` can hold. |
| `referenceBytes` | integer | `65536` | Request size that receives the full `maxDelaySeconds`. Must be greater than 0. |

```yaml
plugins:
- type: sjf-ordering-policy
  parameters:
    maxDelaySeconds: 5
    referenceBytes: 131072
- type: round-robin-fairness-policy
flowControl:
  priorityBands:
  - priority: 100
    orderingPolicyRef: sjf-ordering-policy
    fairnessPolicyRef: round-robin-fairness-policy
```

## Trade-offs

- **Added Wait for Large Requests:** A large request can be passed by smaller requests that arrive within `maxDelaySeconds` after it: from any flow in the band under `global-strict-fairness-policy`, or from its own flow under a per-flow fairness policy. A large `maxDelaySeconds` can let that wait exceed the queue TTL (`EffectiveTTL`), and the request is then rejected. An explicit TTL of zero disables eviction, so the request waits until it is dispatched.
- **Size Is an Estimate:** Byte size ranks prompt length. It does not see output length, which usually dominates service time, or prefix-cache hits. The ordering helps only when larger requests take longer to serve.

## Workload Fit

- **Suited to:** independent requests whose prompt sizes vary widely and whose output lengths are similar or short, such as classification, extraction, or embedding-style calls.
- **Not suited to:** multi-turn sessions. A later turn resends the whole conversation, so it has a large body but a mostly cached prefix and is cheap to serve; this policy sends it to the back, where its prefix may be evicted while it waits. For that workload, use [`program-aware-fairness`](../../fairness/program-aware/README.md) with `strategy: turn-priority`, which serves the deepest sessions first to keep their prefixes resident.
- **Not suited to:** workloads where output length varies more than prompt size, since a short prompt can request a long generation.

Uncached prefill tokens would rank cost better than bytes, but that count depends on the endpoint, which flow control has not chosen yet, and it changes while the request waits.
- **Computational Overhead:** Maintaining a priority heap incurs $O(\log n)$ cost for insertions and deletions.

## Related Documentation
*   [Ordering Overview](../README.md)
*   [Flow Control User Guide](https://github.com/kubernetes-sigs/gateway-api-inference-extension/blob/v1.5.0/site-src/guides/flow-control.md)
