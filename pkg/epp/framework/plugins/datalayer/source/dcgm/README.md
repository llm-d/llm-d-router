# DCGM Data Source

**Type:** `dcgm-data-source`

The DCGM Data Source polls NVIDIA DCGM Exporter for GPU hardware metrics and
passes the response to a paired `dcgm-extractor`.

## What it does

1. Iterates over every ready endpoint associated with the `InferencePool`.
2. Issues a `GET <scheme>://<host>:<port>/<path>` request to the DCGM Exporter.
3. Parses the metric families declared by the bound extractors. If any extractor
   lacks `FamilyReader` or none declares a family, the source parses the full
   response. A scrape that reaches the 8 MiB read limit fails because the
   last sample may be incomplete.
4. Dispatches the parsed metric families directly to any extractors wired to
   this source via `dataLayer: sources:`.

The scrape host is either the pod IP (sidecar) or the node IP (DaemonSet),
controlled by `useNodeAddress`. In both cases `port` overrides the inference
server port via `HTTPDataSource` options.

## Inputs consumed

- Pod list from the `InferencePool` (each endpoint is polled periodically on the collector's polling interval via `--refresh-metrics-interval` and `interval`).
- When `useNodeAddress` is true, each endpoint's `NodeAddress` (`pod.Status.HostIP`).

## Configuration

- `scheme` (string, optional, default: `"http"`): Protocol scheme: `"http"` or `"https"`.
- `path` (string, optional, default: `"/metrics"`): URL path for the DCGM Exporter metrics endpoint.
- `port` (int, optional, default: `9400`): Port where the DCGM Exporter listens.
- `insecureSkipVerify` (bool, optional, default: `true`): Skip TLS certificate verification.
- `useNodeAddress` (bool, optional, default: `false`): When true, scrape
  `NodeAddress:port` (DaemonSet). When false, scrape `PodIP:port` (sidecar).
- `interval` (string, optional): Scrape period (e.g. `"1s"`). Rounded to the nearest
  multiple of `--refresh-metrics-interval` (default 50ms). Omit to scrape every
  base tick.
- `sharedScrapeTTL` (string, optional): Lets endpoints that resolve to the same DCGM URL
  share a scrape, including pods on one node when `useNodeAddress` is enabled.
  Each endpoint still filters the payload to its own pod. Choose `"auto"` to share
  each scrape slot without setting an interval. A duration such as `"500ms"`
  requires an `interval` and must be shorter than it. Allow for the interval to round
  down. A shared scrape failure counts as a failed poll for each endpoint that
  receives it. Omit this setting or use `""` or `"0s"` to scrape each endpoint separately.

DaemonSet deployments require `DCGM_EXPORTER_KUBERNETES=true` on the exporter
so metrics include a `pod` label (GPU Operator sets this by default).

```yaml
# Sidecar (default)
- type: dcgm-data-source
  name: my-dcgm-source
  parameters:
    port: 9400

# DaemonSet
- type: dcgm-data-source
  name: my-dcgm-source
  parameters:
    port: 9400
    useNodeAddress: true
```

## Complete Configuration Example

```yaml
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: dcgm-data-source
  name: dcgm-source
  parameters:
    port: 9400
    useNodeAddress: true
    interval: "1s"
- type: dcgm-extractor
  name: dcgm-extractor
# ... other plugins (filters, scorers, profile handler, picker) ...
dataLayer:
  sources:
  - pluginRef: dcgm-source
    extractors:
    - pluginRef: dcgm-extractor
```
