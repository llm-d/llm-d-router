# File Discovery Plugin

**Type:** `file-discovery`
**Interface:** `EndpointDiscovery`

Loads inference endpoints from a YAML or JSON file on the local filesystem,
optionally re-loading the file when it changes.

## What It Does

Provides an alternative to Kubernetes-based endpoint discovery for deployments
that run the EPP without a controller manager (bare metal, Slurm, Ray, local
development). The plugin reads a static endpoints file at startup, applies
each entry to the datastore via `DiscoveryNotifier`, and -- when configured to
do so -- watches the file for changes via fsnotify and reconciles the
datastore on each change.

## How It Works

- **Initial load.** On `Start`, the file is read once. All `rankSpace`
  fields are validated across the file before any endpoints are applied
  (rejecting invalid values, `rankSpace` set without `rankByHeader: true`,
  and conflicting values across entries). Each entry is validated (name must
  be set and unique within its namespace, address must be a parseable IP,
  port must be in `[1, 65535]`, and `rankIndex` must be non-negative) and
  applied via `notifier.Upsert`. File-level problems (open, parse, size > 1
  MiB), `rankSpace` errors, and per-entry validation errors abort startup; for
  non-`rankSpace` per-entry errors, valid entries are applied before `Start`
  returns the error.
- **Reload (optional).** When `watchFile: true`, fsnotify Write / Create /
  Remove events trigger a reload. After an atomic rename or ConfigMap-style
  symlink swap (which destroys the inode being watched), the watcher is
  re-attached so subsequent changes still fire. The file is also re-read every
  10 seconds, which picks up changes the watch misses, such as the file being
  moved aside or deleted and recreated. Live reloads validate the entire file
  atomically, including after an initial or drained empty snapshot: any read,
  parse, `rankSpace`, or per-entry validation error logs the error, rejects
  the reload, and preserves the complete prior snapshot instead of partially
  applying valid entries. On a valid reload, endpoints present in the previous
  load but absent from the new one are deleted via `notifier.Delete`, and
  switching `rankSpace` across the pool deletes prior endpoints before
  upserting the new ones.
- **Readiness.** The plugin closes its `Ready()` channel after the first
  successful load so callers can gate request-serving components on the
  datastore being populated.

## Inputs Consumed

A YAML or JSON file with the schema below. The path is supplied via the
plugin's `path` parameter.

```yaml
endpoints:
  - name: <string>              # required -- unique within the file
    namespace: <string>         # optional -- defaults to "default"
    address: <IPv4>             # required -- must be a valid IPv4 address
    port: <string>              # required -- integer 1-65535 as a string
    rankIndex: <int>            # optional -- defaults to 0, must be >= 0
    rankByHeader: <bool>        # optional -- defaults to false
    rankSpace: <string>         # optional -- "local" or "global"; defaults to "local" when rankByHeader is true
    zmqPort: <int>              # optional -- KV-events socket port, 1-65535
    labels:                     # optional -- arbitrary key/value labels
      <key>: <value>
```

Set `zmqPort` to subscribe to the endpoint's KV events on that exact port
instead of `socketPort + rankIndex`. The endpoint then gets no snapshot
recovery and skips `grpcBasePort` discovery. See
[docs/discovery.md](../../../../../../../docs/discovery.md).

Set `rankByHeader: true` on each entry of a model server that serves several
data-parallel ranks behind one port. List one entry for each rank, with the
rank in `rankIndex`. Set `rankSpace` to `"local"` (default when omitted on a
`rankByHeader: true` entry) or `"global"` to declare the coordinate space of
`rankIndex`; entries that set `rankSpace` with `rankByHeader: false`, use an
invalid value, or mix rank spaces across the same file are rejected. See
[Data-parallel ranks behind one port](../../../../../../../docs/data-parallel-ranks.md).

## Configuration

**Location:** `dataLayer.discovery.endpoints.pluginRef` referencing a plugin entry of
type `file-discovery` in `plugins`.
**Enabled by default:** No.

### Parameters

| Name | Type | Required | Default | Description |
|------|------|----------|---------|-------------|
| `path` | `string` | yes | -- | Absolute path to the endpoints file. |
| `watchFile` | `bool` | no | `false` | When true, watch the file for changes via fsnotify and reload on Write / Create / Remove events. |

### Examples

```yaml
plugins:
  - type: file-discovery
    name: file-discovery
    parameters:
      path: /etc/epp/endpoints.yaml
      watchFile: true
dataLayer:
  discovery:
    endpoints:
      pluginRef: file-discovery
```

A two-endpoint file referenced by the config above:

```yaml
endpoints:
  - name: vllm-0
    address: "10.0.0.1"
    port: "8000"
  - name: vllm-1
    address: "10.0.0.2"
    port: "8000"
```

## Limitations

- The endpoints file is capped at 1 MiB.
- `address` must be a literal IPv4 address. Hostnames are not resolved;
  IPv6 is not supported.
- Metrics are scraped from `address:port` (same host and port that serves
  inference); separate metrics endpoints are not supported.
- File-discovery mode runs the EPP without a Kubernetes controller manager,
  so several K8s-only features are inactive: the `InferenceModelRewrite`
  and `InferenceObjective` reconcilers do not run, and any
  `k8s-notification-source` plugin in the data layer config will not bind.
  The runner emits a startup log naming the inactive features.
  Objectives (name, priority) can be loaded with `--objectives-file` (see
  [docs/discovery.md](../../../../../../../docs/discovery.md)).
- On Docker Desktop for macOS, replacing a bind-mounted endpoints file from
  the host with an atomic rename does not reach the watch. The change is
  picked up by the next periodic re-read, within 10 seconds.

## Related Documentation

- [Plugins Index](../../../README.md)

## Multi-cluster support

`multicluster-file-discovery` is the cluster-scoped variant: it discovers peer clusters as endpoints, differing from the pod file discovery only in address validation. A cluster is reached by its gateway host, so an address may be an RFC-1123 hostname or an IP, not only an IPv4 pod address.

When the peers are cluster EPPs (a multi-cluster hub), set `requestHandler.forwardInputControlHeaders: true` so the hub passes the client's objective, fairness ID and other input-control headers to them unchanged; otherwise every request reaches the cluster as priority 0 with no tenant. Leave it off when the peers are model servers.

A peer may serve its pool metrics on a different host or port than its routable address. Set a `metricsAddress` label (and an optional `metricsPort` label, defaulting to the endpoint port) on the entry, and the metrics source scrapes there instead of the endpoint address. A `metricsPaths` label lists one path per EPP pool (P/D), all scraped on the metrics address and port, so one host must serve every pool's EPP.

A `pins` label (comma-separated tenants, matched against `x-llm-d-inference-fairness-id`) sends those tenants to that cluster; see the [rendezvous filter](../../../scheduling/filter/rendezvous/README.md).

## Endpoint attributes

An entry may declare an `attributes` section: string key/value pairs published on the endpoint as dynamic attributes (resolved on read, so edits to a watched file take effect) and surfaced by the `attributes-producer` extractor for downstream plugins to consume through the framework's declared data dependencies. For example, the `endpoint-header-stamper` PreRequest plugin can prepend such an attribute to the request path, so endpoints behind one shared gateway host are discriminated by path instead of needing a hostname per endpoint:

```yaml
endpoints:
  - name: "model-a"
    address: "shared-gw.example.com"
    port: "80"
    attributes:
      pathPrefix: "/model-a"
  - name: "model-b"
    address: "shared-gw.example.com"
    port: "80"
    attributes:
      pathPrefix: "/model-b"
```

See the [`endpoint-header-stamper` README](../../../requesthandling/headerstamp/README.md) for stamp configuration (`:path` prepend and header `set` variants, proxy support notes).
