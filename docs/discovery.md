# Endpoint Discovery

## Table of Contents

- [Overview](#overview)
- [Pod readiness in Kubernetes discovery](#pod-readiness-in-kubernetes-discovery)
- [Kubernetes discovery plugins](#kubernetes-discovery-plugins)
- [Architecture](#architecture)
- [The EndpointDiscovery Interface](#the-endpointdiscovery-interface)
  - [EndpointDiscovery](#endpointdiscovery)
  - [DiscoveryNotifier](#discoverynotifier)
  - [Ordering contract](#ordering-contract)
  - [Wiring to the datastore](#wiring-to-the-datastore)
- [Selecting a discovery plugin in the EPP config](#selecting-a-discovery-plugin-in-the-epp-config)
  - [Kubernetes-backed discovery plugins](#kubernetes-backed-discovery-plugins)
- [EndpointSlice Discovery plugin](#endpointslice-discovery-plugin)
- [File Discovery plugin](#file-discovery-plugin)
  - [Parameters](#parameters)
  - [Endpoints file format](#endpoints-file-format)
  - [Live reload](#live-reload)
  - [Validation rules](#validation-rules)
- [Running EPP with file discovery (no Kubernetes)](#running-epp-with-file-discovery-no-kubernetes)
  - [What you need](#what-you-need)
  - [1. Endpoints file](#1-endpoints-file)
  - [2. EPP config](#2-epp-config)
  - [3. Start the EPP](#3-start-the-epp)
  - [4. Envoy config](#4-envoy-config)
  - [5. Start Envoy](#5-start-envoy)
- [Writing a custom discovery plugin](#writing-a-custom-discovery-plugin)

---

## Overview

By default the EPP discovers inference endpoints by watching a Kubernetes
`InferencePool` object and the pods it selects.  The **discovery plugin
interface** replaces that mechanism with a pluggable alternative so the EPP
can run where Pod-based discovery does not apply: environments without
Kubernetes (bare metal inference clusters, Slurm jobs, local development), or
clusters where the inference endpoints are not Pods the EPP can select.

When a discovery plugin is configured:

- The EPP **does not** watch an `InferencePool` or Pods, so it requires no
  `InferencePool` CRD.
- The discovery plugin is solely responsible for populating the endpoint
  datastore via `DiscoveryNotifier`.
- Whether a Kubernetes API server and RBAC are needed depends on the plugin.
  `file-discovery` needs neither and the EPP starts no controller manager.
  A plugin registered as Kubernetes-backed, such as `endpointslice-discovery`,
  runs under the EPP's regular controller manager, with the
  InferenceObjective and InferenceModelRewrite reconcilers off (see
  [Kubernetes-backed discovery plugins](#kubernetes-backed-discovery-plugins)).
- All scheduling, request control, and metrics collection behaviour is
  unchanged.

Which discovery to use:

| Where the endpoints are | Discovery |
|---|---|
| Pods in the EPP's cluster, selected by labels | Default Kubernetes discovery (`InferencePool` or `--endpoint-selector`) |
| Not Pods with routable Pod IPs, but a controller publishes their addresses as EndpointSlices in the EPP's cluster | [`endpointslice-discovery`](#endpointslice-discovery-plugin) |
| No Kubernetes, or a static or externally generated list | [`file-discovery`](#file-discovery-plugin) |

---

## Pod readiness in Kubernetes discovery

In the default Kubernetes mode the EPP admits a pod into the routing pool only
when the pod's aggregate **`Ready`** condition is `True` (see
`pkg/epp/util/pod/pod.go`). A pod whose `Ready` condition is `False` or
`Unknown`, or that has a deletion timestamp, is removed from the datastore and
receives no traffic.

Reading the aggregate `Ready` condition means custom
[pod readiness gates](https://kubernetes.io/docs/concepts/workloads/pods/pod-lifecycle/#pod-readiness-gate)
are honoured without any additional EPP configuration. The kubelet computes
`Ready` as `ContainersReady` **AND** every condition listed in
`spec.readinessGates`, so an unsatisfied gate holds the pod out of the routing
pool even when its container probes already pass:

```yaml
apiVersion: v1
kind: Pod
metadata:
  labels:
    app: vllm          # selected by the InferencePool
spec:
  readinessGates:
    - conditionType: "custom.orchestrator.io/serving"
```

Until an external controller patches `custom.orchestrator.io/serving` to
`True` on the pod's status, the pod reports:

```text
Ready=False
ContainersReady=True
```

and the EPP does not route to it. Once the condition flips to `True`, the
kubelet sets `Ready=True` and the pod joins the pool on the next reconcile.

Note that a gated pod still shows `1/1` in `kubectl get pods`: that column counts
ready *containers*, while the EPP reads the `Ready` condition.

---

## Kubernetes discovery plugins

Without a `dataLayer.discovery.endpoints` section, the EPP runs one of two
built-in discovery plugins, selected by its flags:

| Flags | Plugin | Watches |
|---|---|---|
| `--pool-name` | `inference-pool-discovery` | The named `InferencePool` and the pods in its namespace |
| `--endpoint-selector`, `--endpoint-target-ports` | `static-selector-discovery` | The pods in the pool namespace |

Each plugin registers a `k8s-notification-source` per watched kind, so the
data layer runtime owns the watches on the EPP controller manager and the
plugin applies the events to the datastore. The `InferenceObjective` and
`InferenceModelRewrite` reconcilers run only with `inference-pool-discovery`.

With leader election, the `haPopulateNonLeaderDatastore` feature gate
(enabled by default) runs every notification source on all replicas, so a
non-leader keeps its datastore populated. This applies to every
`k8s-notification-source`, including the one `k8s-peer-discovery` registers.
With the gate disabled, notification sources run only on the leader.

---

## Architecture

```
  Client request
       |
       v
  +--------+          +------------------------------+
  |  Envoy |--ext_proc-->        EPP (port 9002)      |
  +--------+  gRPC    |                              |
       |               |  Scheduler  |  Datastore    |
       |               |             |   endpoints   |
       |               |          ^  |               |
       |               +----------|--+               |
       |                          |
       |               +----------+----------+
       |               |   EndpointDiscovery  |
       |               |   plugin             |
       |               |                      |
       |               |  (file-discovery)    |
       |               |  reads endpoints.yaml|
       |               |  calls Upsert/Delete |
       |               +---------------------+
       |
       | x-gateway-destination-endpoint header set by EPP
       v
  selected inference endpoint (e.g. 10.0.0.1:8000)
```

The EPP sets the `x-gateway-destination-endpoint` header on the response to
`ext_proc`.  Envoy's `ORIGINAL_DST` cluster reads that header and forwards
the request to the chosen endpoint.

---

## The EndpointDiscovery Interface

### EndpointDiscovery

```go
// pkg/epp/framework/interface/datalayer/discovery.go

type EndpointDiscovery interface {
    fwkplugin.Plugin   // provides TypedName() TypedName

    // Start begins discovery and blocks until ctx is cancelled or a fatal
    // error occurs. It must be called in a dedicated goroutine.
    //
    // Implementations SHOULD enumerate all currently known endpoints via
    // notifier.Upsert before entering the watch loop to avoid serving an
    // empty datastore at startup.
    Start(ctx context.Context, notifier DiscoveryNotifier) error

    // Ready returns a channel that is closed once after initial reconciliation
    // completes. Callers wait on it before serving requests.
    Ready() <-chan struct{}
}
```

### DiscoveryNotifier

```go
type DiscoveryNotifier interface {
    // Upsert adds or updates an endpoint in the datastore.
    Upsert(endpoint *EndpointMetadata)
    // Delete removes an endpoint by its ID.
    Delete(id types.NamespacedName)
}
```

`EndpointMetadata` fields relevant to discovery:

| Field | Type | Description |
|---|---|---|
| `ID` | `types.NamespacedName` | Unique identity of the endpoint. Each discovery source must set it uniquely across the endpoints it reports. |
| `Name` | `string` | Name of the workload behind the endpoint. |
| `Address` | `string` | IP address of the inference server. |
| `Port` | `string` | Port as a string (e.g. `"8000"`). |
| `MetricsHost` | `string` | `host:port` for metrics scraping. Built-in discovery sources populate it as `address:port`. |
| `Labels` | `map[string]string` | Arbitrary labels available to scheduler plugins. |

### Ordering contract

`DiscoveryNotifier` is **not goroutine-safe**.  All `Upsert` and `Delete`
calls must be made sequentially from a single goroutine and in causal order.
An `Upsert` followed by a `Delete` for the same endpoint must arrive in that
order or the endpoint will be incorrectly left in the datastore.

### Wiring to the datastore

The runner creates a `DiscoveryNotifier` backed by the datastore and passes
it to `EndpointDiscovery.Start`:

```go
disc.Start(ctx, fwkdl.NewDiscoveryNotifier(ds))
```

`NewDiscoveryNotifier` accepts any value that implements
`DiscoveryEndpointStore` (i.e. has `EndpointUpsert` and `EndpointDelete`),
which the production `Datastore` satisfies.

---

## Selecting a discovery plugin in the EPP config

Add a `discovery` section inside `dataLayer` in the `EndpointPickerConfig`.
The `pluginRef` field names a plugin instance defined in the top-level
`plugins` list.

```yaml
plugins:
  - name: my-endpoints          # the name referenced by pluginRef below
    type: file-discovery        # plugin type registered in the runner
    parameters:
      path: /etc/epp/endpoints.yaml
      watchFile: true

# ... other plugins (scorers, filters, etc.) ...

dataLayer:
  discovery:
    endpoints:
      pluginRef: my-endpoints   # must match a name in plugins above
```

When `dataLayer.discovery.endpoints` is present the referenced plugin
replaces the built-in `inference-pool-discovery` and
`static-selector-discovery` plugins.  When it is absent the EPP uses the
default Kubernetes-based discovery (backwards compatible).

### Kubernetes-backed discovery plugins

A discovery plugin that needs Kubernetes objects does not create its own
client or watch. Its type is registered with
`plugin.RegisterKubernetesDiscovery` instead of `plugin.Register`, and it
implements `datalayer.Registrant`, registering a `k8s-notification-source`
for the GVK it needs, optionally scoped with a namespace and label selector,
plus a notification extractor:

1. After loading the config, the runner looks up the type of the plugin that
   `dataLayer.discovery.endpoints.pluginRef` names. If that type is marked
   Kubernetes-backed, the EPP takes the Kubernetes path instead of the
   cluster-free discovery path. Startup fails if the plugin registers no
   extractor on a notification source, since it would never receive events.
   Startup also fails if a Kubernetes-backed plugin is listed under `plugins:`
   without being the `pluginRef`: every listed plugin registers its
   notification sources, but only the selected one is started, so the other
   plugin's sources would never finish their initial sync. `--validate-config`
   runs both checks.
2. The EPP builds its regular controller manager from the standard client
   config (`--kubeconfig`, `$KUBECONFIG`, in-cluster), without the built-in
   Kubernetes discovery plugins and with the `InferenceObjective` and
   `InferenceModelRewrite` reconcilers off. No `InferencePool` or Pod is
   read. The leader election lease, metrics and flow control scope use
   `--pool-name` when it is set, as a logical name only, as in file discovery
   mode. Otherwise they use the name of the EPP's Deployment or StatefulSet,
   derived from the `POD_NAME` environment variable: `<deployment>-<hash>-<id>`
   or `<statefulset>-<ordinal>`. Each EPP workload therefore gets its own lease.
   Set `--pool-name` when `POD_NAME` is unset (for example with `--kubeconfig`
   outside the cluster), or to keep one name across workloads, such as a
   blue-green pair (give each its own `--ha-lease-name`).
   `--endpoint-selector` and `--objectives-file` are rejected.
3. The manager cache holds each scoped source's GVK restricted to its
   namespace and selector. The datalayer runtime binds each source to the
   manager and delivers deep-copied events to the extractors. The plugin's
   extractor hands them to the plugin's `Start` goroutine, which runs on every
   replica as a manager runnable, maps objects to endpoints and applies them
   through `DiscoveryNotifier`.
4. Readiness waits until the plugin is ready and every notification source has
   processed its initial list, so the datastore reflects the existing objects
   before the EPP reports ready.

Everything else the controller manager provides works as in the default
Kubernetes mode: leader election (`--ha-enable-leader-election`), the
authenticated and authorized metrics endpoint, graceful drain on shutdown and
`k8s-peer-discovery`. Leader election, metrics authentication and peer
discovery need the same RBAC as in the default mode (leases, token reviews,
subject access reviews, pods). Notification sources follow the leader
election rule described in
[Kubernetes discovery plugins](#kubernetes-discovery-plugins): with the
`haPopulateNonLeaderDatastore` feature gate enabled (the default) they run on
every replica, so every replica reports ready; with the gate disabled only the
leader does.

`k8s-peer-discovery` follows the same notification pattern for EPP replicas.

---

## EndpointSlice Discovery plugin

**Plugin type:** `endpointslice-discovery`

Watches Kubernetes EndpointSlices and reports one endpoint per slice
endpoint. Use it when the inference endpoints are not Pods the EPP can select,
but a controller in the EPP's cluster knows their addresses and publishes them
as EndpointSlices of a selector-less Service. For example:

- The model servers run in other clusters or on VMs outside the cluster, and a
  controller syncs their IPs into EndpointSlices in the control cluster where
  the EPP runs. Pod-based selection (`InferencePool`, `--endpoint-selector`)
  cannot see them at all.
- The model servers' Pods use `hostNetwork` and all report one node IP, while
  each server is reachable at its own address.

Unlike file discovery, this plugin needs an API server. It is a
[Kubernetes-backed discovery plugin](#kubernetes-backed-discovery-plugins):
the EPP's controller manager watches the selected slices in `namespace`,
which needs `get`, `list` and `watch` on `discovery.k8s.io/endpointslices`
there. No `InferencePool` is needed and the `InferenceObjective` and
`InferenceModelRewrite` reconcilers do not run, so `InferenceObjective`
priorities and `InferenceModelRewrite` rules are inactive. Parameters, readiness handling and RBAC are described in the
[plugin README](../pkg/epp/framework/plugins/datalayer/discovery/endpointslice/README.md).

The Helm chart cannot deploy this plugin yet: it always renders `--pool-name`
or `--endpoint-selector`, and its Role grants only `pods`. Chart support is
tracked in [#5154](https://github.com/llm-d/llm-d-router/issues/5154).

---

## File Discovery plugin

**Plugin type:** `file-discovery`

Reads a static YAML or JSON file that lists inference endpoints, calls
`DiscoveryNotifier.Upsert` for each entry, and optionally watches the file
for changes using `fsnotify`.

### Parameters

| Parameter | Type | Required | Default | Description |
|---|---|---|---|---|
| `path` | string | yes | -- | Absolute or relative path to the endpoints file. |
| `watchFile` | bool | no | `false` | Re-read the file and reconcile the datastore whenever the file is written or replaced. |

### Endpoints file format

The file may be YAML or JSON.  YAML is recommended for readability.

```yaml
endpoints:
  - name: <string>              # required -- unique within the file
    namespace: <string>         # optional -- defaults to "default"
    address: <IPv4>             # required -- must be a valid IPv4 address
    port: <string>              # required -- integer 1-65535 as a string
    rankIndex: <int>            # optional -- defaults to 0, must be >= 0
    rankByHeader: <bool>        # optional -- defaults to false
    zmqPort: <int>              # optional -- KV-events socket port, 1-65535
    labels:                     # optional -- arbitrary key/value labels
      <key>: <value>
```

Example with two vLLM instances:

```yaml
endpoints:
  - name: vllm-0
    address: "10.0.0.1"
    port: "8000"
    labels:
      model: llama-3-8b

  - name: vllm-1
    address: "10.0.0.2"
    port: "8000"
    labels:
      model: llama-3-8b
```

Example with multi-rank (tensor-parallel) setup where each rank is a
separate endpoint:

```yaml
endpoints:
  - name: tp-rank-0
    namespace: inference
    address: "192.168.1.10"
    port: "8000"
    labels:
      rank: "0"
      job: tp-job-42

  - name: tp-rank-1
    namespace: inference
    address: "192.168.1.11"
    port: "8000"
    labels:
      rank: "1"
      job: tp-job-42
```

Example with multiple ranks co-located on one pod IP, each on
`basePort + rank`. `rankIndex` identifies each endpoint's pod-local rank so
data producers that offset a well-known port by rank (for example the
precise-prefix-cache KV-events socket) dial the correct port for each
endpoint instead of only rank 0:

```yaml
endpoints:
  - name: tp-rank-0
    namespace: inference
    address: "192.168.1.10"
    port: "8000"
    rankIndex: 0

  - name: tp-rank-1
    namespace: inference
    address: "192.168.1.10"
    port: "8001"
    rankIndex: 1
```

When the ranks of a model server share one port, list one entry for each rank
with the same `port`, the rank in `rankIndex`, and `rankByHeader: true`. See
[Data-parallel ranks behind one port](data-parallel-ranks.md).

#### Per-worker KV events

With `kvEventsConfig.discoverPods: true`, the `precise-prefix-cache-producer`
subscribes to the KV-events socket of every endpoint the discovery plugin adds
and drops the subscriber when the endpoint is removed. This works the same way
for file discovery as for Kubernetes pods, so every EPP replica builds a full
KV index from the same endpoints file. Wire the producer as an extractor of an
`endpoint-notification-source`:

```yaml
plugins:
  - type: endpoint-notification-source
  - type: token-producer
    parameters:
      modelName: model-name
  - type: precise-prefix-cache-producer
    parameters:
      kvEventsConfig:
        discoverPods: true
        podDiscoveryConfig:
          socketPort: 5557
dataLayer:
  sources:
    - pluginRef: endpoint-notification-source
      extractors:
        - pluginRef: precise-prefix-cache-producer
```

By default, the producer dials `tcp://<address>:<socketPort + rankIndex>`
and adds `rankIndex` to `snapshotSocketPort` if configured. `podLabelSelector`
filters endpoints by their `labels`.

In multi-node SGLang deployments, rank numbering can restart on each node
while KV-event publishers use global data-parallel ranks. Set
`podDiscoveryConfig.grpcBasePort` to query `GetServerInfo` at
`grpcBasePort + rankIndex` and use the reported global rank to offset the
KV-event and snapshot ports. The default (`0`) disables that rank lookup.

With ZMQ transport, an explicit `zmqPort` skips rank lookup and uses that
exact port for live events only, without snapshots.

```yaml
endpoints:
  - name: vllm-0
    address: "10.0.0.1"
    port: "8000"
    zmqPort: 6001
  - name: vllm-1
    address: "10.0.0.1"
    port: "8001"
    zmqPort: 7002
```

To receive vLLM KV events over its serving gRPC listener, set
`kvEventsConfig.transport: grpc`. For a shared `kv-events-source`, set
`parameters.transport: grpc` on the source instead. Set each discovered
endpoint's `port` to the serving listener. Start the engine with
`enable_kv_cache_events: true` and `publisher: zmq` in its
`--kv-events-config`; the serving frontend relays those events to subscribers.
Use a trusted network because the subscriber connection is plaintext.

The subscriber asks `Control.GetKvEventSources` for a `grpc` source with
`protobuf` encoding, schema version 1, and an explicit rank. A listener shared
by several ranks must have rank-aware discovery metadata so the subscriber can
select the advertised routing rank. Other endpoints require a single matching
advertisement. Endpoint IDs with the same serving address and routing rank
selection share a subscription until the last ID is removed. Do not mix
rank-routed and unranked endpoints at the same serving address. An endpoint
rejected for mixing them subscribes once the conflicting ones are removed. The subscriber
gets the served model name from `GetModelInfo` and opens `SubscribeKvEvents`
on the same connection. It does not dial ports from the advertisement or
fall back to ZMQ. Socket port settings and topic
filters do not route this stream. Leave `grpcBasePort`, `snapshotSocketPort`,
and `eventRecordingPath` unset.

Each stream response is limited to 16 MiB. The subscriber validates the whole
batch before applying any event and waits for the index worker before reading
the next batch. A forward sequence gap is logged and counted, but there is no
snapshot or replay to recover a missing event. A missed removal can leave a
stale hit until a later removal or clear. Reconnecting keeps indexed state
unless discovery reports a different model or rank, which also clears learned
cache geometry. A sequence rewind resets that rank's indexed state. This
includes a new stream whose first valid batch reuses the last sequence number.
Unsupported or denied subscriptions are retried every five seconds until
the endpoint is removed or the subscriber shuts down.

With ZMQ, `kvEventsConfig.eventRecordingPath` appends every event message the pool
queues to that file as a length-delimited record. Control messages, and events
refused at `kvEventsConfig.maxQueueDepth`, are not captured. The recording is what
`Pool.ReplayFile` feeds back through a pool, so a captured session can be
replayed against an index change; set it only for a capture session, since
it writes every event to disk. `Pool.Shutdown` flushes the final buffered
records, but the `precise-prefix-cache-producer` creates a pool and does not
call `Pool.Shutdown` on `ctx.Done()`, so following the example loses the
buffered tail on EPP exit unless the producer is wired to shut the pool down.

**Constraints:**

- `address` must be a literal IPv4 address (IPv6 is not supported).
- `port` must be a decimal integer in the range 1-65535.
- `rankIndex` must be an integer greater than or equal to 0.
- Entries with `rankByHeader: true` must not repeat an `address`, `port` and
  `rankIndex` combination.
- `zmqPort`, when set, must be an integer in the range 1-65535.
- The file must not exceed 1 MiB.
- Duplicate names within the same namespace are an error. The first entry is
  kept and the duplicate is skipped; the error fails startup and is logged on
  reload.

### Live reload

When `watchFile: true` the plugin watches the file via `fsnotify`.  On a
`Write` or `Create` event it re-reads the file, upserts all current
endpoints, and deletes any endpoint that was present in the previous load
but is absent from the new file.  Reload errors are logged but do not
terminate the plugin -- the datastore retains its previous state.

Atomic file replacement (write to a temp file then rename) triggers a
`Create` event and is handled correctly. The plugin also re-reads the file
every 10 seconds, which picks up changes the watch misses, such as the file
being moved aside or deleted and recreated.

On Docker Desktop for macOS, a host-side atomic replace of a bind-mounted
endpoints file does not reach the watch inside the container. The change is
picked up by the next periodic re-read, within 10 seconds.

### Validation rules

The plugin fails at startup (before `Start` returns an error) if:

- `path` parameter is missing or empty.
- The file cannot be opened.
- The file exceeds 1 MiB.
- The YAML/JSON cannot be parsed.
- Any endpoint has an invalid `address` or `port`, no `name`, or the same `name` and `namespace` as
  an earlier endpoint.

### Kubernetes-only features that do not run in discovery plugin mode

With any configured discovery plugin the EPP serves no `InferencePool`, so
the features that target an `InferencePool` are inactive. This applies to
Kubernetes-backed discovery plugins such as `endpointslice-discovery` too:
they run under the controller manager, but with these reconcilers off.

- **`InferenceModelRewrite`** (model name rewriting for traffic split or
  canary). The reconciler is not started; `ds.ModelRewriteGet` returns nil
  for every request. There is no file-mode equivalent today.
- **`InferenceObjective`** (per-request SLO objectives). The reconciler is
  not started. The EPP accepts `--objectives-file` with `--endpoint-selector`
  or a cluster-free discovery plugin such as `file-discovery`.
  Without `--objectives-file`, objective lookups return nil
  and every request gets priority 0. With it, objectives are loaded from
  the file once at startup:

  ```yaml
  objectives:
    - name: interactive
      priority: 10
    - name: batch      # priority < 0 is sheddable
      priority: -1
    - name: default    # priority defaults to 0
  ```

  - The `x-llm-d-inference-objective` header value must equal an
    objective's `name`. Any other value runs at priority 0 without an error.
  - Every objective in the file applies to this EPP. With `InferencePool`
    discovery, the reconciler drops objectives that do not target the served pool.
  - With the `flowControl` feature gate, a band is provisioned for each
    priority before the EPP serves. With the gate off there are no bands,
    but priority < 0 is still sheddable under the legacy admission
    controller.
  - The file is not re-read; the file-discovery `watchFile` option does
    not apply to it.
- **`k8s-notification-source` data layer plugin**, with cluster-free discovery
  plugins only. Without a controller manager the plugin loads from config but
  produces no events; remove it from `dataLayer.sources` in that case. With a
  [Kubernetes-backed discovery plugin](#kubernetes-backed-discovery-plugins)
  notification sources are bound to the controller manager as in the default
  Kubernetes mode.
- **Peer discovery**, with cluster-free discovery plugins only. The EPP rejects
  a cross-replica syncer that consumes the peer set, such as `p2p-syncer`; see
  [Consuming the peer set](peer-discovery.md#consuming-the-peer-set).

If you copy a Kubernetes EPP config into a discovery-plugin deployment, expect
behavior tied to these features to differ. The runner emits a one-time log
at startup naming these inactive features.

### Pool namespace

The pool namespace ends up in metrics labels, log fields, and the pool's
`{namespace}/{name}` identity. The runner resolves it in this order:

1. `--pool-namespace` flag, if set.
2. `NAMESPACE` environment variable, if set (Kubernetes injects this via the
   Downward API).
3. The literal string `default`, as a last-resort fallback.

In Kubernetes the second source is always populated, so the fallback is
effectively unreachable. On bare metal, in Slurm, in Ray, or in any
container without the Downward API, neither source is set and the pool is
labeled `default` -- a Kubernetes-flavored string that is meaningless
outside K8s. Pass `--pool-namespace` explicitly so labels reflect your
environment:

```
epp \
  --pool-name slurm-job-42 \
  --pool-namespace slurm \
  --config-file /etc/epp/config.yaml
```

The runner emits a startup warning when neither `--pool-namespace` nor
`NAMESPACE` is set, naming the value it fell back to.

---

## Running EPP with file discovery (no Kubernetes)

This example runs the EPP alongside Envoy on a single machine with two
vLLM processes.  No Kubernetes, no `InferencePool` CRD.

```
localhost:8080  <-- Envoy (user-facing)
localhost:9002  <-- EPP gRPC (ext_proc)
localhost:9003  <-- EPP health (gRPC)
localhost:9090  <-- EPP Prometheus metrics

10.0.0.1:8000   <-- vLLM instance 0
10.0.0.2:8000   <-- vLLM instance 1
```

### What you need

- `epp` binary built from this repo (`go build -o epp ./cmd/epp`).
- Envoy v1.31+ binary or Docker image.
- vLLM (or a compatible inference server) running on the target addresses.

### 1. Endpoints file

Save as `/etc/epp/endpoints.yaml`:

```yaml
endpoints:
  - name: vllm-0
    address: "10.0.0.1"
    port: "8000"

  - name: vllm-1
    address: "10.0.0.2"
    port: "8000"
```

### 2. EPP config

Save as `/etc/epp/config.yaml`.  This example uses the default KV-cache
utilization scorer and random picker -- adapt scheduling plugins as needed.
With a single scheduling profile, the EPP adds the `single-profile-handler`
itself, so the configuration does not list a profile handler.

```yaml
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
  - name: file-disc
    type: file-discovery
    parameters:
      path: /etc/epp/endpoints.yaml
      watchFile: true

  - name: kv-cache-scorer
    type: endpoint-attribute-scorer
    parameters:
      attributeKey: KVCacheUsagePercent
      algorithm:
        type: linear_lower_is_better
        normalization:
          fixedRange:
            min: 0
            max: 1

  - name: random-picker
    type: random-picker

schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: kv-cache-scorer
      - pluginRef: random-picker

dataLayer:
  discovery:
    endpoints:
      pluginRef: file-disc
```

### 3. Start the EPP

```bash
epp \
  --pool-name epp \
  --config-file /etc/epp/config.yaml \
  --grpc-port 9002 \
  --grpc-health-port 9003 \
  --metrics-port 9090 \
  --secure-serving=false \
  --tracing=false
```

`--tracing=false` turns off span export. Tracing is on by default and sends
spans to an OpenTelemetry collector on `localhost:4317`, so drop the flag when
one is running.

The EPP serves the `ext_proc` gRPC listener over TLS with a self-signed
certificate by default. `--secure-serving=false` serves it in plaintext,
which matches the `epp` cluster in the Envoy config below. To keep TLS
enabled, see [TLS](tls.md).

`--pool-name` is optional in file discovery mode and defaults to `epp` if
unset. It is used as the internal pool identifier in the scheduler and
metrics. The value is arbitrary -- it does not need to match any
Kubernetes object.

The EPP logs `EPP starting (file discovery mode)` on startup, and
`watching endpoints file for changes` when `watchFile` is `true`.

In file-discovery mode, the gRPC health server (`--grpc-health-port`,
default `9003`) accepts HTTP/2 keepalive pings without an active stream
(`PermitWithoutStream: true`). Space client pings at least 10 seconds apart.
With idle pings every 11 seconds, the connection stays ready for health
checks without a `GOAWAY` (`too_many_pings`) on the third ping at about
33 seconds.

### 4. Envoy config

Save as `/etc/envoy/envoy.yaml`.  The key pieces are:

- A listener on `0.0.0.0:8080` that applies the `ext_proc` filter.
- The `ext_proc` filter pointing at the EPP on `localhost:9002`.
- An `ORIGINAL_DST` cluster that reads the `x-gateway-destination-endpoint`
  header written by the EPP and forwards to the chosen endpoint.

```yaml
admin:
  address:
    socket_address:
      address: 127.0.0.1
      port_value: 19000

static_resources:
  listeners:
    - name: inference
      address:
        socket_address:
          address: 0.0.0.0
          port_value: 8080
      filter_chains:
        - filters:
            - name: envoy.filters.network.http_connection_manager
              typed_config:
                "@type": type.googleapis.com/envoy.extensions.filters.network.http_connection_manager.v3.HttpConnectionManager
                stat_prefix: inference
                route_config:
                  name: inference
                  virtual_hosts:
                    - name: inference
                      domains: ["*"]
                      routes:
                        - match:
                            prefix: "/"
                          route:
                            cluster: original_destination_cluster
                            timeout: 600s
                            idle_timeout: 600s
                http_filters:
                  - name: envoy.filters.http.ext_proc
                    typed_config:
                      "@type": type.googleapis.com/envoy.extensions.filters.http.ext_proc.v3.ExternalProcessor
                      grpc_service:
                        envoy_grpc:
                          cluster_name: epp
                          authority: localhost:9002
                        timeout: 10s
                      processing_mode:
                        request_header_mode: SEND
                        response_header_mode: SEND
                        request_body_mode: FULL_DUPLEX_STREAMED
                        response_body_mode: FULL_DUPLEX_STREAMED
                        request_trailer_mode: SEND
                        response_trailer_mode: SEND
                      message_timeout: 600s
                  - name: envoy.filters.http.router
                    typed_config:
                      "@type": type.googleapis.com/envoy.extensions.filters.http.router.v3.Router

  clusters:
    - name: epp
      type: STATIC
      connect_timeout: 86400s
      lb_policy: LEAST_REQUEST
      typed_extension_protocol_options:
        envoy.extensions.upstreams.http.v3.HttpProtocolOptions:
          "@type": type.googleapis.com/envoy.extensions.upstreams.http.v3.HttpProtocolOptions
          explicit_http_config:
            http2_protocol_options: {}
      load_assignment:
        cluster_name: epp
        endpoints:
          - lb_endpoints:
              - endpoint:
                  address:
                    socket_address:
                      address: 127.0.0.1
                      port_value: 9002

    - name: original_destination_cluster
      type: ORIGINAL_DST
      connect_timeout: 600s
      lb_policy: CLUSTER_PROVIDED
      circuit_breakers:
        thresholds:
          - max_connections: 10000
            max_pending_requests: 10000
            max_requests: 10000
      original_dst_lb_config:
        use_http_header: true
        http_header_name: x-gateway-destination-endpoint
```

### 5. Start Envoy

```bash
envoy -c /etc/envoy/envoy.yaml
```

Requests to `http://localhost:8080/v1/completions` are now routed through
the EPP to one of the two vLLM instances.

---

## Writing a custom discovery plugin

Implement `fwkdl.EndpointDiscovery` and register the factory with the
runner's plugin registry.

```go
package myplugin

import (
    "context"
    "encoding/json"
    "sync"

    "k8s.io/apimachinery/pkg/types"

    fwkdl    "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
    fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

const PluginType = "my-discovery"

type MyDiscovery struct {
    typedName fwkplugin.TypedName
    ready     chan struct{}
    readyOnce sync.Once
    // ... plugin state ...
}

var _ fwkdl.EndpointDiscovery = (*MyDiscovery)(nil)

func Factory(name string, params *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
    if name == "" {
        name = PluginType
    }
    return &MyDiscovery{
        typedName: fwkplugin.TypedName{Type: PluginType, Name: name},
        ready:     make(chan struct{}),
    }, nil
}

func (d *MyDiscovery) TypedName() fwkplugin.TypedName { return d.typedName }
func (d *MyDiscovery) Ready() <-chan struct{}           { return d.ready }

func (d *MyDiscovery) Start(ctx context.Context, notifier fwkdl.DiscoveryNotifier) error {
    // 1. Enumerate existing endpoints.
    notifier.Upsert(&fwkdl.EndpointMetadata{
        ID:      types.NamespacedName{Name: "ep0", Namespace: "default"},
        Address: "10.0.0.1",
        Port:    "8000",
        MetricsHost:    "10.0.0.1:8000",
    })
    d.readyOnce.Do(func() { close(d.ready) })

    // 2. Watch for changes and call Upsert/Delete as endpoints come and go.
    //    All calls must be from this goroutine (DiscoveryNotifier is not goroutine-safe).
    <-ctx.Done()
    return nil
}
```

Register the factory in the runner before calling `Run` (see
[Registering out-of-tree plugins](plugins-vs-builtins.md#registering-out-of-tree-plugins)):

```go
fwkplugin.Register(myplugin.PluginType, fwkplugin.StabilityAlpha, myplugin.Factory)
```

A plugin that watches Kubernetes objects through notification sources
registers with `fwkplugin.RegisterKubernetesDiscovery` instead, so the EPP
runs it under its controller manager (see
[Kubernetes-backed discovery plugins](#kubernetes-backed-discovery-plugins)):

```go
fwkplugin.RegisterKubernetesDiscovery(myplugin.PluginType, fwkplugin.StabilityAlpha, myplugin.Factory)
```

Then reference it in the EPP config:

```yaml
plugins:
  - name: my-disc
    type: my-discovery
    parameters: {}

dataLayer:
  discovery:
    endpoints:
      pluginRef: my-disc
```
