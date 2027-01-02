# Health Data Source

**Type:** `health-data-source`

**Stability:** Alpha (requires `--allow-experimental-plugins`)

The Health Data Source probes a health URL on every endpoint and records whether the endpoint answered. It produces no endpoint data: the [`endpoint-health-filter`](../../../scheduling/filter/endpointhealth/README.md) reads its poll outcomes through `pollSource` and drops endpoints whose probes keep failing.

## What it does

1. Probes `GET <scheme>://<endpoint-address>:<port><path>`. Endpoints with the same URL share a request per scrape slot by default in steady state.
2. Counts the poll as successful when the endpoint answers `200 OK`. The response body is read and discarded, never parsed, so any body is accepted.
3. Counts the poll as failed on any other status (for example `503` while a model server loads, or `412` from a proxy that is not ready), on a connection error, or when no response arrives within the poll's one-second limit.

The datalayer collector records each outcome as the endpoint's `PollStatus` for this source.

## When to use it

Use it to decide endpoint health from a dedicated health URL rather than from metric scrapes:

- **vLLM.** `/health` returns `503` once the engine core has died, which a `/metrics` scrape served by the API server does not reveal. It stays `200` while the engine is hung. `/health_generate` covers both; see [Hung vLLM engines](#hung-vllm-engines).
- **SGLang.** With `SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0`, `/health` answers without running a generation. `/ready` answers `503` while the engine loads.
- **A proxy in front of the model server.** Probe the proxy's health route so that the probe also fails when the proxy is down or not ready, since every request goes through it.
- **Behind the P/D sidecar.** The routing sidecar (`pd-sidecar`) answers `GET /health` with `200 OK` without checking the model server, and the InferencePool's target port is the sidecar's. Set `port` to the model server's port so that the probe reaches the model server directly. Alternatively, run the sidecar with `--health-path` set to another path so that `GET /health` passes through to the model server.

Probe only lightweight health URLs. Each probe must answer within the collector's one-second limit, so a health URL that runs a generation (such as SGLang's `/health_generate`, or `/health` with generation enabled) queues behind traffic and fails probes on a loaded but working engine. In a prefill/decode disaggregated deployment, a generation sent to a prefill engine alone cannot finish, because no decode engine takes the KV cache.

### Hung vLLM engines

An engine stuck in a collective or a GPU call leaves its API server running: `/metrics` and `/health` still answer while its requests wait. In vLLM 0.35 and later, `/health_generate` returns `503` when the engine loop does not answer. Poll health on it finds such an endpoint whatever its requests look like, including non-streaming disaggregated requests and requests routed by other EPP replicas, which the filter's stall health does not see.

```yaml
- type: health-data-source
  name: health
  parameters:
    path: /health_generate
    interval: 2s
```

- A busy engine answers between two steps without extra GPU work, so long generations pass. A step longer than the collector's one-second limit fails the probe. Set the filter's `pollFailureDuration` above the longest step.
- An idle engine runs one dummy forward pass on every worker per probe, so set `interval`.
- An endpoint's sources are polled in turn, so its metric scrapes wait while a probe does. `/health_generate?timeout_s=0.5` makes a hung engine answer sooner.
- A sleeping or paused engine answers `503` as well, and its endpoint is dropped for that time.
- The P/D sidecar forwards `/health_generate` to the model server, so the probe needs no `port`.
- In vLLM 0.35, an engine loop that keeps running without scheduling any request still answers `200`.

## Configuration

- `scheme` (string, optional, default: `"http"`): Protocol scheme: `"http"` or `"https"`.
- `path` (string, optional, default: `"/health"`): URL path probed on every endpoint. It may carry a query string.
- `port` (int, optional): Probe this port on the endpoint's address instead of its inference port. Omit it to probe the endpoint's inference address (`Address:Port`). On a data-parallel pool with one port per rank, `port` sends the probes of every rank to this one port.
- `insecureSkipVerify` (bool, optional, default: `true`): Skip TLS certificate verification.
- `caCertPath` (string, optional): PEM CA bundle to verify the endpoint's certificate. Setting it enables verification regardless of `insecureSkipVerify`.
- `clientCertPath` / `clientKeyPath` (string, optional): Client certificate for mTLS. Set both together.
- `proxyURL` (string, optional): HTTP proxy (`http://` or `https://`) that every probe is sent to instead of dialing the endpoint, for endpoints reachable only through a proxy, such as a sidecar that adds mTLS.
- `interval` (string, optional): Probe period (for example `"2s"`). Rounded to the nearest multiple of `--refresh-metrics-interval` (default 50ms). Omit to probe every base tick.
- `sharedScrapeTTL` (string, optional, default `"auto"`): Endpoints with the same probe
  URL share one probe per scrape slot, including when `interval` is omitted.
  Each endpoint records its own `PollStatus`. A shared probe failure counts
  as a failed poll for each endpoint that receives it. A duration such as `"1s"`
  requires an `interval` and must be shorter than it. Allow for the interval
  to round down. Use `""` or `"0s"` to probe each endpoint separately.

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
