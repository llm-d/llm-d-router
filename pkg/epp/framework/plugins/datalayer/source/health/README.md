# Health Data Source

**Type:** `health-data-source`

**Stability:** Alpha (requires `--allow-experimental-plugins`)

The Health Data Source probes a health URL on every endpoint and records whether the endpoint answered. It produces no endpoint data: the [`endpoint-health-filter`](../../../scheduling/filter/endpointhealth/README.md) reads its poll outcomes through `pollSource` and drops endpoints whose probes keep failing.

## What it does

1. On every poll, issues a `GET <scheme>://<endpoint-address>:<port><path>` request to each endpoint.
2. Counts the poll as successful when the endpoint answers `200 OK`. The response body is read and discarded, never parsed, so any body is accepted.
3. Counts the poll as failed on any other status (for example `503` while a model server loads, or `412` from a proxy that is not ready), on a connection error, or when no response arrives within the poll's one-second limit.

The datalayer collector records each outcome as the endpoint's `PollStatus` for this source.

## When to use it

Use it to decide endpoint health from a dedicated health URL rather than from metric scrapes:

- **vLLM.** `/health` checks that the engine core answers a heartbeat and returns `503` when the engine is dead or hung, which a `/metrics` scrape served by the API server does not reveal.
- **SGLang.** With `SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0`, `/health` answers without running a generation. `/ready` answers `503` while the engine loads.
- **A proxy in front of the model server.** Probe the proxy's health route so that the probe also fails when the proxy is down or not ready, since every request goes through it.
- **Behind the P/D sidecar.** The routing sidecar (`pd-sidecar`) answers `GET /health` with `200 OK` without checking the model server, and the InferencePool's target port is the sidecar's. Set `port` to the model server's port so that the probe reaches the model server directly. Alternatively, once [#5164](https://github.com/llm-d/llm-d-router/pull/5164) lands, run the sidecar with `--health-path` set to another path so that `GET /health` passes through to the model server.

Probe only lightweight health URLs. Each probe must answer within the collector's one-second limit, so a health URL that runs a generation (such as SGLang's `/health_generate`, or `/health` with generation enabled) queues behind traffic and fails probes on a loaded but working engine. In a prefill/decode disaggregated deployment, a generation sent to a prefill engine alone cannot finish, because no decode engine takes the KV cache.

## Configuration

- `scheme` (string, optional, default: `"http"`): Protocol scheme: `"http"` or `"https"`.
- `path` (string, optional, default: `"/health"`): URL path probed on every endpoint. It may carry a query string.
- `port` (int, optional): Probe this port on the endpoint's address instead of its inference port. Omit it to probe the endpoint's inference address (`Address:Port`). On a data-parallel pool with one port per rank, `port` sends the probes of every rank to this one port.
- `insecureSkipVerify` (bool, optional, default: `true`): Skip TLS certificate verification.
- `caCertPath` (string, optional): PEM CA bundle to verify the endpoint's certificate. Setting it enables verification regardless of `insecureSkipVerify`.
- `clientCertPath` / `clientKeyPath` (string, optional): Client certificate for mTLS. Set both together.
- `proxyURL` (string, optional): HTTP proxy (`http://` or `https://`) that every probe is sent to instead of dialing the endpoint, for endpoints reachable only through a proxy, such as a sidecar that adds mTLS.
- `interval` (string, optional): Probe period (for example `"2s"`). Rounded to the nearest multiple of `--refresh-metrics-interval` (default 50ms). Omit to probe every base tick.
- `sharedScrapeTTL` (string, optional): Lets endpoints that resolve to the same probe URL share one probe per TTL (for example `"1s"`). Use it on a data-parallel pool with several ranks behind one port, so the model server is probed once per TTL instead of once per rank. Each rank still records its own `PollStatus` from the shared result. Requires `interval` and must be shorter than it; `interval` is rounded to the base tick, so leave headroom. Omit to probe every endpoint separately.

The source needs no extractor. List it under `dataLayer.sources` without extractors, and set the filter's `pollSource` to its name:

```yaml
plugins:
- type: health-data-source
  name: health
  parameters:
    path: /health
    interval: 2s
- type: endpoint-health-filter
  parameters:
    pollSource: health
    pollFailureThreshold: 3
    pollFailureDuration: 10s
dataLayer:
  sources:
  - pluginRef: health
```

Set `pollFailureDuration` to cover several probe intervals, so that a single slow probe does not mark an endpoint unhealthy.

## Related Documentation

- [Endpoint Health Filter](../../../scheduling/filter/endpointhealth/README.md)
- [Metrics Data Source](../metrics/README.md)
- [HTTP Data Source](../http/README.md)
