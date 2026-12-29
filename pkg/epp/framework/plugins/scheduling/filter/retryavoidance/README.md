# Retry Avoidance Filter

**Type:** `retry-avoidance-filter`

A client retry reaches the EPP as a new request. Prefix-cache scoring can send it back to the endpoint that just failed. This filter lets the scheduler avoid that endpoint for retries of the same request without excluding it for other clients.

## What it does

Configure at least one source for a key that stays the same across attempts. At the end of each failed stream, the filter records the serving endpoint against that key. Later requests with the same key exclude that endpoint before scoring. A retry that arrives before the first stream ends cannot see that failure.

An attempt fails when:

- **Status:** The final status is in `failureCodes`. The EPP reports the status of an SSE error event even when the stream opened with `200`. The filter maps gRPC statuses to HTTP. In `cmd/router`, a call that fails before the response headers, such as a refused connection, has the status `503`.
- **Disconnect:** With `recordDisconnects` enabled, the EPP observes a disconnect before any response body bytes, with no gRPC status and either no HTTP status or a `200`.

A client timeout only triggers the disconnect rule if the proxy tears down the stream. A proxy restart, drain or upstream reset can produce the same signal, so disconnect tracking is opt-in.

A successful attempt records nothing. Neither does a stream the EPP ends itself, such as a request it rejects before dispatch or evicts to reclaim capacity, since that says nothing about the endpoint.

The failure is charged to the endpoint that served the attempt: the one the proxy reports in `x-gateway-destination-endpoint-served` when it served the attempt from a later picked endpoint, and otherwise the endpoint the EPP picked first. When the proxy reports an endpoint that is not among those picked, or an address that several picked endpoints share, the failure is not recorded.

When every candidate failed an earlier attempt of the request, the filter keeps all of them, so a request is never left without endpoints.

Once attempts of a key have failed on more than `maxExcludedEndpoints` distinct endpoints, the filter stops excluding for the key until it expires, `ttl` after it reached the limit. A request that fails on several endpoints is more likely bad itself than unlucky, and excluding further endpoints for it would spread its failure across the pool.

A key's failures are remembered for `ttl` after its latest failure, for at most `maxKeys` keys. When full, the least recently used key is dropped. Failed endpoints that leave the pool are dropped within a minute. The failure history belongs to the endpoint's address: an endpoint recreated under the same name at another address, such as a restarted pod, is not excluded.

## Rejecting a request

A request can be the cause of its own failures: an input that triggers a model server bug fails on every endpoint it reaches, and each retry moves it to another endpoint. When the bug stops the model server, every attempt takes an endpoint out of the pool.

With `rejectAfterInternalErrors` set to N, the filter rejects a request once N distinct endpoints answered attempts of its key with `500`. The rejection is a `400` with `x-llm-d-request-dropped-reason: rejected-failed-attempts`. It lasts until the key expires, `ttl` after the Nth endpoint answered.

Only a `500` counts, or a gRPC status that maps to it. A model server returns `500` for an error specific to one request, while `502`, `503` and `504` describe an endpoint that was unreachable or overloaded, so a pool-wide outage does not get requests rejected. Setting the parameter makes `500` a failure status even when `failureCodes` leaves it out, so each retry goes to an endpoint that has not answered the request.

A model server that stops also answers `500` to the other requests it was running. Such a request is rejected only if that happens to it on N endpoints within `ttl`.

Use a request key. With a session key or a trace ID, the rejection applies to every request that shares the key.

## Choosing the key

The key decides the scope of an exclusion.

- **A request key**, such as `x-request-id` or `Idempotency-Key`, identifies one logical request. The exclusion applies to its retries only, and other requests keep their cache affinity. Use it when clients send the same value on every attempt and every proxy forwards it unchanged.
- **A session key**, such as a conversation or call ID, moves all requests in that session off the failed endpoint for `ttl`.
- **A trace ID** groups requests in the same trace. Use `traceId: true` when retries share a trace but have different span IDs. The filter extracts only the trace ID from `traceparent`.

The first non-empty source wins. The filter skips the EPP's own generated request ID and leaves requests without a usable key unchanged.

An Envoy edge gateway replaces `x-request-id` on external requests unless `preserve_external_request_id` is `true`. A fresh ID per attempt consumes a `maxKeys` slot on every failure without matching any retry. If the gateway replaces the ID, use a different header that survives the route or a stable trace ID.

With a session key and `recordDisconnects`, a user who cancels a slow request before its first token moves the session off a healthy endpoint for `ttl`. Where users often cancel early, prefer a request key, or a shorter `ttl`.

Requests with the same key share failure history. Choose keys that are unique across clients. The filter stores keys longer than 128 bytes as SHA-256 hashes.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `sources` | list | Required, non-empty | Where the retry key is read from, in priority order. Each source sets exactly one of `header` (a request header name), `attribute` (a request-attribute key published by an upstream plugin, with an optional `producer`), or `traceId: true` (the trace ID of the request's W3C `traceparent` header). |
| `failureCodes` | list of int | `[502, 503, 504]` | HTTP statuses that fail an attempt. Must be 4xx or 5xx. Add `429` or `500` only if another endpoint can help: a shared quota or request-specific error can affect the whole pool. |
| `recordDisconnects` | bool | `false` | Record disconnects before the first response body bytes as described above. |
| `ttl` | duration | `2m` | How long a key's failures are remembered after its latest failure. Set it above the client's longest deadline plus its retry backoff. |
| `maxKeys` | int | `10000` | Most keys remembered at once. |
| `maxExcludedEndpoints` | int | `2` | Most endpoints excluded for one key. Once attempts of a key fail on one endpoint more, the filter stops excluding for it until it expires. |
| `rejectAfterInternalErrors` | int | `0` | Reject a request once this many distinct endpoints answered attempts of its key with `500`, as described in [Rejecting a request](#rejecting-a-request). `0` never rejects. |

### Request key with disconnect tracking

```yaml
- type: retry-avoidance-filter
  parameters:
    sources:
      - header: x-retry-id
    recordDisconnects: true
```

### Session key with a trace ID fallback

```yaml
- type: retry-avoidance-filter
  parameters:
    sources:
      - header: x-call-id
      - traceId: true
    ttl: 5m
```

## Placement

Reference the filter after [`endpoint-health-filter`](../endpointhealth/README.md) and before any filter that narrows the candidates to the endpoint holding a session or a cached prefix, so that it can still remove that endpoint. Both filters fail open over the candidates they receive: run after the health filter, this filter falls back to healthy endpoints only, whereas run before it, it can leave the health filter only unhealthy endpoints to fall back to.

The health filter removes a failing endpoint for every request once it has enough evidence. The retry filter needs only one recorded failure and applies only to the matching request or session.

## Disaggregated requests

When an attempt ran disaggregated prefill or encode in the same scheduling result, the decode endpoint relays every stage's outcome, so the filter reads the stage from the response's `x-llm-d-failed-stage` header, as `endpoint-health-filter` does: a `prefill` failure is recorded against the prefill endpoint the request's prefill header names, and a `decode`, `none` or `none-prefilled` failure against the decode endpoint. A `504` marked `prefill` or `decode` is that stage's timeout, so it is recorded even when `failureCodes` leaves `504` out. A failure without the header, from a sidecar that predates it, and one marked `encode` or `unattributed` are not recorded. When a coordinator schedules each stage as a separate request, each stage is an attempt of its own and is recorded against the endpoint that served it.

## Multiple EPP replicas

The failure history is held in memory per EPP replica. With leader election, one replica serves all traffic and sees every attempt. With several active replicas, a retry that reaches a replica other than the one that saw the failed attempt is not affected. Each replica counts toward `rejectAfterInternalErrors` on its own, so it rejects a request after N endpoints answered `500` to attempts that this replica served.

## Metrics

The filter's metrics are listed in [docs/metrics.md](../../../../../../../docs/metrics.md#retry-avoidance).
