# Endpoint Health Filter Plugin

**Type:** `endpoint-health-filter`

This plugin drops candidate endpoints that are failing, and keeps routing to them again once they recover. It works for every discovery type, including file discovery, where endpoints have no readiness signal of their own.

The EPP's built-in config and the charts' `default-plugins.yaml` reference it with the default parameters, first in the profile or after the role filter of a coordinator role. `payload-agnostic.yaml` does not, because its model servers may not serve the metrics that poll health reads. To change the parameters or leave the filter out, set `router.epp.pluginsConfig`, or `router.coordinator.roles.<role>.plugins` and `profile` for a coordinator role.

To leave the filter out of a coordinator release, give every enabled role that shares the EPP a `profile` without it, and set `router.coordinator.roles.<role>.plugins.endpoint-health-filter` to `null` on all of these roles. Helm replaces `profile` but merges `plugins`, so a role with a `profile` of its own still declares the filter. The EPP then runs its response hooks, but no profile calls it to end an ejection, and `llm_d_epp_endpoint_health_excluded_endpoints` stays above zero until the pod leaves.

## What it does

The plugin tracks three health signals per endpoint. An endpoint is excluded while any signal marks it unhealthy.

- **Poll health.** The datalayer collector records every failed poll of a polling data source on the endpoint (see [Inputs consumed](#inputs-consumed)). An endpoint is marked unhealthy once the source configured by `pollSource` has failed at least `pollFailureThreshold` consecutive polls spanning at least `pollFailureDuration`. The first successful poll clears the mark.
- **Response health.** The plugin reads the status of every response an endpoint returns. After `responseFailureThreshold` consecutive responses with a status in `responseFailureCodes`, the endpoint is ejected for `ejectionDuration`. Each further ejection without a successful response in between lasts one `ejectionDuration` longer, up to `maxEjectionDuration`. Any other status resets the count, and resets the backoff unless the latest ejection was a stall ejection. Responses that arrive while the endpoint is ejected are ignored. A failure run that would eject an endpoint while `maxEjectionPercent` of the endpoints are already ejected leaves it in place, and its next failure ejects it once an ejection ends.
- **Stall health.** Disabled unless `stallDuration` is set. The plugin records each request it sends to an endpoint and the response body bytes the endpoint returns. An endpoint is ejected when it has returned no body bytes of a successful response for `stallDuration` while at least `stallMinRequests` of its requests have each waited at least `stallDuration`. This catches an endpoint that keeps accepting requests and answering metric polls while its engine produces no output, such as a GPU, driver or collective-communication stall. The ejection uses the same `ejectionDuration`, `maxEjectionDuration` and `maxEjectionPercent` as response health, and shares its backoff. Body bytes of a successful response that arrive while the endpoint is not ejected reset the backoff. Requests that waited before the endpoint's readmission do not count toward its next stall, so it is ejected again only once requests sent to it after the readmission stall.

When every candidate is unhealthy, the plugin keeps all of them, so a pool is never left without endpoints.

The health state belongs to the endpoint's address. An endpoint recreated under the same name at another address, such as a restarted pod, starts healthy, and responses from its previous address are ignored.

### Choice of defaults

The defaults avoid excluding an endpoint that is slow but working:

- A single failed poll never marks an endpoint. Requiring both a count and a duration also keeps a burst of fast failures shorter than `pollFailureDuration`, or one failure of a source with a long interval, from marking it.
- vLLM serves `/metrics` from its API server process, so a long prefill in the engine does not fail polls. An endpoint is marked only after its polls fail without a single success for `pollFailureDuration`.
- `responseFailureCodes` defaults to 502 and 503, the statuses a proxy in front of the model server returns when it cannot reach it. vLLM and SGLang also return 503 when their queue is full. Envoy and the router's built-in proxy report a response they received from the endpoint with `x-envoy-upstream-service-time`, so a 503 with that header does not count. A 503 without it counts, and so does a gRPC `UNAVAILABLE`, which corresponds to 503. A model server returns 500 for errors specific to one request, and requests of one conversation tend to reach the same endpoint, so counting 500 would let one client eject a working endpoint. A pool that counts 500 should keep `maxEjectionPercent` low so that such a client cannot eject most of the pool. A proxy returns 504 when a working but slow model server exceeds its timeout.
- Poll health clears on the first successful poll without a hysteresis count: marking already takes `pollFailureDuration` of uninterrupted failures, so an endpoint that answers some polls is never marked, and an endpoint that answers but fails requests is caught by response health.

Response health reacts to hard failures within a few requests. Poll health is the slower signal that also covers an endpoint that receives no traffic, and failures the EPP never sees as a response status.

Stall health is disabled by default because its threshold depends on the workload:

- Set `stallDuration` above the longest time a healthy endpoint takes to return the first body bytes of a response. For a non-streaming request that is its whole generation time, since the body arrives in one piece.
- Any body bytes from any request on the endpoint restart the clock, so a busy endpoint serving one long request among short ones is not ejected. Body bytes of a response whose status is not 2xx, or of a gRPC stream with a failed status, do not count.
- Response headers do not count as progress. An OpenAI-compatible server returns `200` headers for a streaming request when it accepts it, before its engine produces a token.
- `stallMinRequests` defaults to 2 so that one slow request alone cannot eject an endpoint.
- Keep `maxEjectionPercent` below 50 when stall health is enabled, so a pool-wide slowdown cannot eject most of the pool.

### Evaluation

A response ejection starts when the response that completes the failure run arrives. Poll health, stall health and the end of an ejection are evaluated when the filter runs, so these transitions are logged and counted on the first scheduling cycle that observes them. Each transition logs one line at INFO level that names the endpoint. A scheduling cycle that keeps every candidate because all are unhealthy is counted in `llm_d_epp_endpoint_health_fail_open_total` and logged at DEBUG level. The metrics are listed in [docs/metrics.md](../../../../../../../docs/metrics.md#endpoint-health).

### Placement

Reference the filter first in every scheduling profile that must skip failing endpoints. The fail-open considers only the candidates the filter receives. After a filter that narrows the candidates to the endpoint holding a session or a cached prefix, a failing endpoint can be the only candidate left, and the filter then keeps it.

In a profile whose candidates span roles, reference the filter after the role filter and before any affinity filter. A healthy candidate of another role prevents the fail-open, so when every endpoint of the profile's role is unhealthy the profile gets no endpoints.

## Disaggregated requests

A request that ran disaggregated prefill returns every stage's outcome as the decode endpoint's response, so the response status alone cannot say which endpoint failed. The sidecar marks every response it writes with the `x-llm-d-failed-stage` header; see [docs/disaggregation.md](../../../../../../../docs/disaggregation.md) for the header contract. A prefill failure (a status in `responseFailureCodes`, or `504` reporting a prefill timeout) is charged to the prefill endpoint the EPP picked for the request, and a decode failure (a status in `responseFailureCodes`, or `504` reporting a decode timeout) to the endpoint the EPP picked first. An encode failure, any other marked response whose status is outside `responseFailureCodes`, and a failed response from a sidecar that predates the header on a request that ran prefill, are charged to no endpoint. A response that reports the prefill stage completed resets the prefill endpoint's failure run and backoff, whatever the decode stage returned. A response marked `unattributed` is neither charged nor counted as a success. Any other success resets only the decode endpoint's: shared-storage decode-first and concurrent dispatch can answer before prefill runs or completes, so a success alone says nothing about the prefill endpoint. The marker is read only on a request that carries a prefill or encoder target: the sidecar drops a marker the model server set, but a pool without the sidecar forwards one through, and its failures must still count.

Stall health skips disaggregated requests in `PreRequest` so prefill or encode latency is not charged to the decode endpoint. For a streaming disaggregated request, stall health starts tracking the decode endpoint at `ResponseHeader` when a `2xx` response carries `x-llm-d-failed-stage: none-prefilled` (prefill completed) or `none` (decode-first cache hit, or encode with local prefill and decode). Responses from a sidecar that omits `x-llm-d-failed-stage` remain untracked. Non-streaming disaggregated requests write their headers only after decode finishes, so non-streaming-only disaggregated traffic is not covered by decode stall detection. A stall ejection logs any paired prefill endpoints from the stalled requests. Body bytes of any disaggregated request count as progress of the decode endpoint, unless the response is marked `unattributed`: they can come from a rank the sidecar picked. A disaggregated deployment that schedules each stage as a separate request, such as one driven by a coordinator, records the decode request at `PreRequest`.

## Inputs consumed

When poll health is enabled, the plugin consumes `PollStatusDataKey(pollSource)` (`PollStatus`), which the datalayer collector writes for every polling data source. The EPP fails to start when `pollSource` names no configured polling data source.

Response health reads the `:status` response header in the response-received extension point, so the proxy must forward response headers to the EPP. To tell the model server's own `503` from one that the proxy wrote, it reads `x-envoy-upstream-service-time`, which Envoy adds unless its router filter sets `suppress_envoy_headers`. With that option set, every `503` counts. A gRPC or event-stream response is counted when its stream ends instead, so the proxy must also forward its body: a gRPC response by its `grpc-status`, and an event stream by the status of the error event that a model server writes into a stream that fails after its headers were sent, or by `:status` when the stream carries no error event. An event stream cut short before it ended, such as a client disconnect, counts only an error event it carried. A response is counted toward the endpoint the EPP picked first. When the proxy reports in the `x-gateway-destination-endpoint-served` metadata that another picked endpoint served the request, the response is ignored. A request that fails without a response, such as a refused connection that the proxy answers itself, is seen by response health only when the proxy reports a status for it. `cmd/router` reports `503`. Behind other proxies, poll health covers an endpoint that refuses connections.

Stall health records a request in the PreRequest extension point, on the endpoint the primary profile picked first (or in the response-received extension point for disaggregated requests once the sidecar confirms handoff), and reads response bodies in the response-streaming extension point. The proxy must forward response headers, which carry the status, and response bodies to the EPP. A request that the proxy serves from another picked endpoint, as reported in `x-gateway-destination-endpoint-served`, stops counting toward the first endpoint. The end of a request's response, including a client disconnect, stops its wait; a tracked request that ends silently (client disconnect, stream error, or unobserved termination without a server error status) after waiting at least `stallDuration` while the endpoint made no progress retains a strike for `2 * stallDuration` (capped at `stallMinRequests`) until the endpoint makes progress, is ejected, or is readmitted. Each filter instance records every request the EPP routes, so configure one instance per EPP when stall health is enabled.

Stall health cannot see a stall of a server that writes body bytes before its engine produces output. A vLLM `/v1/responses` stream writes its `response.created` and `response.in_progress` events before the first token, and a server that sends keepalive comments on an idle stream writes body bytes while its engine is stalled. Each EPP replica decides from the requests it routed. Poll health covers these cases, and non-streaming disaggregated requests, when `pollSource` names a health data source whose route fails while the engine is hung, such as [vLLM's `/health_generate`](../../../datalayer/source/health/README.md#hung-vllm-engines).

## Attributes produced

When response health is enabled, the plugin publishes each endpoint's run of failed responses under `ResponseStatusDataKey(<plugin name>)` (`ResponseStatus`). It has the form that `PollStatus` has for polls: the number of consecutive failures and the time of the first one. Response health and the run count the same responses as failures. An endpoint whose last counted response was no failure carries no `ResponseStatus`.

An ejection does not change the run. Responses that arrive during the ejection extend or end it, and an endpoint that `maxEjectionPercent` keeps in rotation has one too. Each reader applies its own threshold. A reader that takes endpoints out of service must keep some when all of them are failing, as the plugin does, because only a response can end a run.

## Configuration

| Parameter                  | Required | Description |
|----------------------------|----------|-------------|
| `pollSource`               | no       | Name of the polling data source whose polls decide poll health. Default `metrics-data-source`, the default metrics source. A multi-cluster hub has no such source, so set it to the name of its `multicluster-metrics-data-source`. Set it to a [`health-data-source`](../../../datalayer/source/health/README.md) to decide poll health from a health URL instead of metric scrapes. |
| `pollFailureThreshold`     | no       | Consecutive failed polls needed to mark an endpoint unhealthy. `0` disables poll health. Default `3`. |
| `pollFailureDuration`      | no       | How long polls must keep failing to mark an endpoint unhealthy. Must cover several poll intervals of `pollSource`. Default `10s`. |
| `responseFailureThreshold` | no       | Consecutive failed responses that eject an endpoint. `0` disables response health. Default `5`. |
| `responseFailureCodes`     | no       | Response statuses counted as failures. Each must be a 5xx status. Default `[502, 503]`. A `503` from the model server does not count, see [Choice of defaults](#choice-of-defaults). A `504` attributed to the prefill or decode stage always counts against that stage's endpoint. |
| `ejectionDuration`         | no       | Length of the first ejection. Default `30s`. |
| `maxEjectionDuration`      | no       | Upper bound on the length of an ejection. Must be at least `ejectionDuration`. Default `5m`. |
| `maxEjectionPercent`       | no       | Upper bound on the endpoints under a response or stall ejection at once, as a percentage of the endpoints the filter instance has seen, rounded down. One endpoint can always be ejected. Poll health is not capped and does not count toward the bound. Must be between `1` and `100`. Default `10`. |
| `stallDuration`            | no       | How long an endpoint may return no body bytes of a successful response while requests wait on it before it is ejected. `0` disables stall health. Default `0`. |
| `stallMinRequests`         | no       | Requests that must each have waited at least `stallDuration` for a stall ejection. Must be at least `1` when stall health is enabled. Default `2`. |

`pollFailureThreshold`, `responseFailureThreshold` and `stallDuration` cannot all be `0`.

**Configuration Example:**
```yaml
plugins:
  - type: endpoint-health-filter
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: endpoint-health-filter
```

**Configuration Example with stall health**, for a pool whose healthy endpoints return the first body bytes of every response within a few seconds:
```yaml
plugins:
  - type: endpoint-health-filter
    parameters:
      stallDuration: 5s
      maxEjectionPercent: 30
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: endpoint-health-filter
```

## See also

The `utilization-filter` plugin and the saturation detector filter drop endpoints by load.
