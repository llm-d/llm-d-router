# Models Data Source

**Type:** `models-data-source`

The Models Data Source polls inference server pods for model information and passes the response to a paired `models-data-extractor` extractor.

## What it does

1. Iterates over every ready endpoint associated with the `InferencePool`.
2. Issues a `GET <scheme>://<endpoint-ip>:<port>/<path>` request to each endpoint.
3. Rejects `/v1/models` responses larger than 8 MiB, reading at most 8 MiB plus one probe byte, and parses accepted responses as JSON.
4. Returns the parsed response to the datalayer runtime, which forwards it to any extractors wired to this source via `data: sources:`.

## Inputs consumed

- Pod list from the `InferencePool` (polled individually on each scheduling cycle).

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
  share one scrape per TTL (e.g. `"2s"`). Use it on a data-parallel pool with several ranks
  behind one port, so the model server is scraped once per TTL instead of once per rank.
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
