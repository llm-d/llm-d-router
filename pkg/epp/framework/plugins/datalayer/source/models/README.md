# Models Data Source

**Type:** `models-data-source`

The Models Data Source polls inference server pods for model information and passes the response to a paired `models-data-extractor` extractor.

## What it does

1. Iterates over every ready endpoint associated with the `InferencePool`.
2. Issues a `GET <scheme>://<endpoint-ip>:<port>/<path>` request to each endpoint. `<port>` is the
   endpoint's inference port unless the `port` parameter is set.
3. Parses the `/v1/models` response.
4. Dispatches the parsed response directly to any extractors wired to this source via `dataLayer: sources:`.

## Inputs consumed

- Pod list from the `InferencePool` (each endpoint is polled periodically on the collector's polling interval via `--refresh-metrics-interval` and `interval`).

## Configuration

- `scheme` (string, optional, default: `"http"`): Protocol scheme: `"http"` or `"https"`.
- `path` (string, optional, default: `"/v1/models"`): URL path for the models API endpoint.
- `port` (int, optional): Port (1-65535) to query instead of the endpoint's inference port, for
  every endpoint of the source. Use it when the pool's port does not serve HTTP, as with a gRPC
  pool whose workers serve `/v1/models` on a separate HTTP port. List the source under
  `dataLayer.sources`, as in the [complete example](#complete-configuration-example), or
  `models-responder` creates its own source and ignores this one. On a pool with several target
  ports, set it only when the model list on that port is true for every rank.
- `insecureSkipVerify` (bool, optional, default: `true`): Skip TLS certificate verification.
- `caCertPath` (string, optional): PEM CA bundle to verify the target's server cert. Setting it enables verification regardless of `insecureSkipVerify`.
- `clientCertPath` / `clientKeyPath` (string, optional): client certificate for mTLS. Set both together. A rotated
  certificate is picked up without a restart; the CA bundle is read once at startup.
- `interval` (string, optional): Scrape period (e.g. `"5s"`). Rounded to the nearest
  multiple of `--refresh-metrics-interval` (default 50ms). Omit to scrape every
  base tick.
- `sharedScrapeTTL` (string, optional): Lets endpoints that resolve to the same models URL
  share one scrape per TTL (e.g. `"2s"`). Use it on a data-parallel pool with several ranks
  behind one port, including ranks that `port` points at one port, so the model server is scraped once per TTL instead of once per rank.
  Requires `interval` and must be shorter than it; `interval` is rounded to the base tick,
  so leave headroom. Omit to scrape every endpoint separately.

```yaml
- type: models-data-source
  name: my-models-source
  parameters:
    scheme: "http"
    path: "/v1/models"
    insecureSkipVerify: true
```

The data source expects responses in the OpenAI-compatible format:

```json
{
  "object": "list",
  "data": [
    { "id": "llama-3-8b", "parent": "llama-3" },
    { "id": "mistral-7b", "parent": "mistral" }
  ]
}
```

## Authentication

When `VLLM_API_KEY` is set on the EPP container, every scrape sends
`Authorization: Bearer $VLLM_API_KEY`. This applies to a declared source and to the one
`models-responder` creates. Set it when the model servers start with `--api-key`, which on vLLM
and SGLang also covers `/v1/models`. Without it those servers answer 401 and `models-responder`
leaves out their models, returning 503 when no endpoint has been scraped. The variable is read
when the source is created. The
[token-producer](../../../requesthandling/dataproducer/tokenizer/README.md) reads the same
variable, so a render endpoint that requires a key must accept the same one. Rejected scrapes
are logged as described in the [HTTP data source](../http/README.md).

```yaml
containers:
- name: epp
  env:
  - name: VLLM_API_KEY
    valueFrom:
      secretKeyRef:
        name: vllm-api-key # the Secret the model servers read --api-key from
        key: api-key
```

## Complete Configuration Example

```yaml
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: models-data-source
  name: vllm-models-source
  parameters:
    scheme: "https"
    insecureSkipVerify: false
    interval: "5s"
- type: models-data-extractor
  name: vllm-models-extractor
# ... other plugins (filters, scorers, profile handler, picker) ...
dataLayer:
  sources:
  - pluginRef: vllm-models-source
    extractors:
    - pluginRef: vllm-models-extractor
```
