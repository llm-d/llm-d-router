# Models Data Source

**Type:** `models-data-source`

The Models Data Source polls inference server pods for model information and passes the response to a paired `models-data-extractor` extractor.

## What it does

1. Iterates over every ready endpoint associated with the `InferencePool`.
2. Fetches `GET <scheme>://<endpoint-ip>:<port>/<path>`. Endpoints with the same URL share a request per scrape slot by default in steady state.
3. Parses the `/v1/models` response.
4. Dispatches the parsed response directly to any extractors wired to this source via `dataLayer: sources:`.

## Inputs consumed

- Pod list from the `InferencePool` (each endpoint is polled periodically on the collector's polling interval via `--refresh-metrics-interval` and `interval`).

## Configuration

- `scheme` (string, optional, default: `"http"`): Protocol scheme: `"http"` or `"https"`.
- `path` (string, optional, default: `"/v1/models"`): URL path for the models API endpoint.
- `insecureSkipVerify` (bool, optional, default: `true`): Skip TLS certificate verification.
- `caCertPath` (string, optional): PEM CA bundle to verify the target's server cert. Setting it enables verification regardless of `insecureSkipVerify`.
- `clientCertPath` / `clientKeyPath` (string, optional): client certificate for mTLS. Set both together. A rotated
  certificate is picked up without a restart; the CA bundle is read once at startup.
- `interval` (string, optional): Scrape period (e.g. `"5s"`). Rounded to the nearest
  multiple of `--refresh-metrics-interval` (default 50ms). Omit to scrape every
  base tick.
- `sharedScrapeTTL` (string, optional): Lets endpoints that resolve to the same models URL
  share one scrape per slot by default (`"auto"`), including when `interval` is omitted.
  A duration such as `"2s"` requires an `interval` and must be shorter than it.
  Allow for the interval to round down. A shared scrape failure counts as a failed
  poll for each endpoint that receives it. Use `""` or `"0s"`
  to scrape each endpoint separately.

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
