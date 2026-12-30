# Configure optimistic scheduling

Optimistic scheduling lets a tenant burst into capacity the pool is not using. The requesting
layer, which is the component that knows the tenant's quota, stamps each request. The Endpoint
Picker reads that stamp and admits or sheds the request. The picker does not evaluate quota, and
this contract adds no new setting.

The stamp is a hint. The picker trusts the value it receives. The requesting layer must set
`x-llm-d-inference-priority-class` itself and overwrite any value the client sent. A client that
is allowed to send `critical` keeps committed treatment and is not shed by this contract.

Shedding happens at admission, before the picker dispatches the request to a model server. A
request that has already been dispatched is not recalled because its class is `sheddable`.

## Critical and sheddable

The header is `x-llm-d-inference-priority-class`. The header name is case-insensitive. The value
is lowercase and matched exactly, and a request carries one value. An empty value, another case
such as `Sheddable`, any other text, or a repeated header is invalid.

| Header | Admission priority | What the operator sees |
|---|---|---|
| `sheddable` | `-1`, for this request only | Served while the pool has spare capacity. Shed first when the pool is saturated. |
| `critical` | The request's InferenceObjective priority, unchanged | Same scheduling as today for that objective, including when the objective priority is already negative. |
| Missing | The InferenceObjective priority, unchanged | Treated as `critical`. Traffic with no stamp keeps today's scheduling. |
| Invalid | The InferenceObjective priority, unchanged | Treated as `critical`. `llm_d_epp_priority_class_unknown_total{reason="invalid"}` increases. The raw text is not a metric label. |

`sheddable` does not edit the InferenceObjective object. Every request that names one objective
still shares that object's priority. Only the over-quota requests move to `-1`. An unset
objective priority is read as `0`. A `sheddable` request at `-1` is a higher band than a request
that keeps an objective priority below `-1`. Shed-before-committed applies when the kept
objective priority is greater than `-1`, which is the common case.

`critical` does not get a new shed path. It keeps the InferenceObjective priority and follows
the flow control that already exists for that number.

## Spare capacity and a full pool

Flow control stays off unless the deployment enables it. There is no separate switch for
over-quota traffic.

With flow control off, a `sheddable` request is admitted when pool saturation is below `1.0`.
When saturation is at least `1.0`, the picker rejects it with HTTP 429. The body contains
`system saturated, sheddable request dropped`, and the response carries
`x-llm-d-request-dropped-reason: rejected-saturated`. The request is rejected before queueing.

With flow control on, the same `-1` request waits in the lower band. It is dispatched only
after queued work in higher bands. If the shared queue fills, an arriving higher-priority request
can reclaim space from stamped `sheddable` requests that are still waiting for dispatch.
The higher-priority request can still be rejected when its own band or flow limit is full.
An idle `-1` band reserved for the header is excluded from dispatch holdback calculations
unless an objective or static configuration uses that band.

For a saturation drop of stamped `sheddable` traffic, the 429 also carries
`x-llm-d-request-dropped-priority-class: sheddable`. A general pool or queue overload response
carries the existing `rejected-saturated` reason by itself.

A queued request that waits longer than
`defaultRequestTTL` (60s when unset) is dropped with HTTP 429 and
`x-llm-d-request-dropped-reason: rejected-ttl-expired`, as long as the pool has endpoints. That
expiry is not in `llm_d_epp_priority_class_shed_total`. It is in
`llm_d_epp_flow_control_requests_total` by outcome, under `priority="-1"`.

Queued burst, where over-quota traffic waits instead of being rejected at the first saturated
sample, requires the `flowControl` feature gate:

```yaml
featureGates:
  - flowControl
```

The same gate can be set with `--feature-gates=flowControl=true`. See
[Default plugins](./architecture.md#default-plugins).

## What the metrics show

The series are on the EPP `/metrics` endpoint, port 9090. For one fairness id, the committed
fraction is `llm_d_epp_requests_total{priority_class="critical"}` divided by the sum of
`critical` and `sheddable`. The excess shed rate is
`llm_d_epp_priority_class_shed_total{priority_class="sheddable"}` divided by
`llm_d_epp_requests_total{priority_class="sheddable"}`. A request with no fairness id is labeled
`default-flow`. The scheduling span carries `llm_d.epp.priority_class` beside `request_prio`.
`request_prio` is the admission priority, so a `sheddable` request shows `-1`.

The queries and label cap are in [Priority class](./metrics.md#priority-class).

## Troubleshooting

### Tenant requests are shed even though the pool has capacity

A 429 with `rejected-saturated` means the picker read saturation of at least `1.0`. That reading
is not "GPUs are idle." The default `utilization-detector` scores each endpoint as the worse of
its waiting queue and its KV cache, then averages the endpoints:

```text
endpoint = max(waiting_queue / 5, kv_cache_usage / 0.8)
pool     = average(endpoint)
```

A waiting queue of 5 saturates an endpoint at the default even when KV cache use is low. Spare
GPU memory is not spare admission capacity. The thresholds are `queueDepthThreshold` (default 5)
and `kvCacheUtilThreshold` (default 0.8). An empty candidate list reads `1.0`.

The score uses scraped engine metrics, not a live sample taken at admission. The EPP polls those
metrics on `--refresh-metrics-interval` (default 50ms). The detector treats a sample older than
`metricsStalenessThreshold` (default 200ms) as fully saturated. That is the default
`stalenessPolicy` of `saturated`. If the poll interval is longer than the staleness threshold,
every sample is stale between polls and `sheddable` requests are dropped while the engines may
still have room. Keep the poll interval shorter than the staleness threshold. `llm_d_epp_flow_control_stale_endpoints`
and the detector log distinguish a scrape stall from a pool that is actually over the thresholds.
See the [utilization detector](../pkg/epp/framework/plugins/flowcontrol/saturationdetector/utilization/README.md).

With flow control off there is no queue. One saturated reading is an immediate 429, not a wait
for the next scrape to show the pool has drained.

With flow control on, a `sheddable` request can also be dropped because its band hit
`maxRequests` or `maxBytes`, or because it waited out `defaultRequestTTL`, while pool saturation
is still below `1.0`. The response header is `rejected-flow-limit`, `rejected-saturated`, or
`rejected-ttl-expired`. That is the lower band's own budget, not a claim that every GPU is busy.

### Over-quota traffic is served as committed

If `x-llm-d-inference-priority-class` does not reach the picker, the request is `critical` and
keeps the InferenceObjective priority. It is not moved to `-1`, so a full pool does not shed it
on this path. Check `llm_d_epp_requests_total` for that fairness id: the requests appear under
`priority_class="critical"`, and `sheddable` does not increase. An invalid value
also stays `critical` and increases `llm_d_epp_priority_class_unknown_total{reason="invalid"}`.

The usual cause is a hop in front of the picker that dropped the header, or a gateway that
forwarded the client's own value. The requesting layer has to set the header from its quota
decision and replace a client value. Send one request the client marks `critical` and confirm
the picker counts it as `sheddable` when the tenant is over quota.
