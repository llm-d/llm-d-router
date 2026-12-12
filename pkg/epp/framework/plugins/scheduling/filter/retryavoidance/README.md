# Retry Avoidance Filter

**Type:** `retry-avoidance-filter`

Sends a client's retry to a different endpoint than the attempts of the same request that failed.

A client retry reaches the EPP as a new request. Without this filter the scorers make the same choice they made for the failed attempt: prefix-cache scoring prefers the endpoint holding the prompt's prefix, and a stalled endpoint looks idle to the load scorers once its callers disconnect. The retry then goes back to the endpoint that just failed it. Proxy retries do not help here: they apply only within one downstream request, and only to connection-level failures.

## What it does

The client sends the same retry key on every attempt of a request, `x-request-id` by default. The filter remembers, for each key, the endpoints on which an attempt failed, and removes them from the candidates of the key's later requests before scoring, so the other filters and scorers, prefix-cache scoring included, choose among the rest.

An attempt fails when:

- its response status is in `failureCodes`, or a gRPC response ends with a status that maps to one; or
- with `recordDisconnects`, the client disconnects before any response body arrived and before the endpoint answered with a status other than `200`. This is the signal for an endpoint that accepts a request and never answers it, such as a stalled GPU: the client gives up at its deadline and disconnects. A streaming response's `200` headers arrive before the engine produces a token, so they do not count as an answer. A disconnect after the body started, as when a client stops reading a streaming response it no longer needs, is not a failure.

A successful attempt records nothing. Neither does a stream the EPP ends itself, such as a request it rejects before dispatch or evicts to reclaim capacity, since that says nothing about the endpoint.

The failure is charged to the endpoint that served the attempt: the one the proxy reports in `x-gateway-destination-endpoint-served` when it served the attempt from a later picked endpoint, and otherwise the endpoint the EPP picked first. When the proxy reports an endpoint that is not among those picked, or an address that several picked endpoints share, the failure is not recorded.

When every candidate failed an earlier attempt of the request, the filter keeps all of them, so a request is never left without endpoints.

Once attempts of a key have failed on more than `maxExcludedEndpoints` distinct endpoints, the filter stops excluding for the key until it expires, `ttl` after it reached the limit. A request that fails on several endpoints is more likely bad itself than unlucky, and excluding further endpoints for it would spread its failure across the pool.

A key's failures are remembered for `ttl` after its latest failure, for at most `maxKeys` keys. When full, the least recently used key is dropped. Failed endpoints that leave the pool are dropped within a minute. The failure history belongs to the endpoint's address: an endpoint recreated under the same name at another address, such as a restarted pod, is not excluded.

## Choosing the key

The key decides the scope of an exclusion.

- **A request key**, such as `x-request-id` or `Idempotency-Key`, identifies one logical request. The exclusion applies to its retries only, and other requests keep their cache affinity. Use it when clients send the same value on every attempt. Envoy and Istio generate `x-request-id` when the client does not send one, so the default never matches unrelated requests.
- **A session key**, such as a conversation or call ID, or the trace ID of a W3C `traceparent` header, is shared by every request of the session, retries included. An exclusion then moves the rest of the session off the endpoint that failed it, for `ttl`. For conversation traffic that is usually what you want, since the prefix cache the failing endpoint holds is of no use while it fails. Note that a `traceparent` carries a new span ID on every attempt, so only its trace ID identifies the request across retries.

Sources are tried in order and the first non-empty value wins. A request without a key is not affected. When the client sends no `x-request-id`, the EPP sets it to its own per-request ID, which no retry can repeat, so such requests are not affected either. A proxy that generates a new `x-request-id` for each attempt makes every attempt look like a new request: the filter then excludes nothing, and each failure still takes one of the `maxKeys` slots until it expires.

With a session key and `recordDisconnects`, a user who cancels a slow request before its first token moves the session off a healthy endpoint for `ttl`. Where users often cancel early, prefer a request key, or a shorter `ttl`.

The key is read from client-supplied headers. A client can only affect the requests that carry its own key values, but it can fill `maxKeys` with failing requests of its own. A key longer than 128 bytes is stored as its SHA-256 hash, so each key costs bounded memory.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `sources` | list | one `header` source `x-request-id` | Where the retry key is read from, in priority order. Each source sets exactly one of `header` (a request header name), `attribute` (a request-attribute key published by an upstream plugin, with an optional `producer`), or `traceId: true` (the trace ID of the request's W3C `traceparent` header). |
| `failureCodes` | list of int | `[429, 500, 502, 503, 504]` | Response statuses that fail an attempt. Must be 4xx or 5xx. |
| `recordDisconnects` | bool | `true` | Fail an attempt when the client disconnects before any response body arrived and before the endpoint answered with a status other than `200`. |
| `ttl` | duration | `2m` | How long a key's failures are remembered after its latest failure. Set it above the client's longest deadline plus its retry backoff. |
| `maxKeys` | int | `10000` | Most keys remembered at once. |
| `maxExcludedEndpoints` | int | `2` | Most endpoints excluded for one key. Once attempts of a key fail on one endpoint more, the filter stops excluding for it until it expires. |

### Default configuration

```yaml
- type: retry-avoidance-filter
```

### Session key with a request-key fallback

```yaml
- type: retry-avoidance-filter
  parameters:
    sources:
      - header: x-call-id
      - traceId: true
      - header: x-request-id
    ttl: 5m
```

## Placement

Reference the filter after [`endpoint-health-filter`](../endpointhealth/README.md) and before any filter that narrows the candidates to the endpoint holding a session or a cached prefix, so that it can still remove that endpoint. Both filters fail open over the candidates they receive: run after the health filter, this filter falls back to healthy endpoints only, whereas run before it, it can leave the health filter only unhealthy endpoints to fall back to.

The filter complements [`endpoint-health-filter`](../endpointhealth/README.md). The health filter removes a failing endpoint for every request once it has enough evidence. This filter rescues each retried request at once, including after a single failure, and only for that request or session.

## Disaggregated requests

An attempt that ran disaggregated prefill or encode in the same scheduling result is not recorded: the decode endpoint relays every stage's outcome, so its failure does not say which endpoint failed. When a coordinator schedules each stage as a separate request, each stage is an attempt of its own and is recorded against the endpoint that served it.

## Multiple EPP replicas

The failure history is held in memory per EPP replica. With leader election, one replica serves all traffic and sees every attempt. With several active replicas, a retry that reaches a replica other than the one that saw the failed attempt is not affected.

## Metrics

The filter's metrics are listed in [docs/metrics.md](../../../../../../../docs/metrics.md#retry-avoidance).
