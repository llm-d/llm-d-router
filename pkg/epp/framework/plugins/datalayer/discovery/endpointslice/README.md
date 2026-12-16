# EndpointSlice Discovery Plugin

**Type:** `endpointslice-discovery`
**Interface:** `EndpointDiscovery`

Builds the endpoint datastore from Kubernetes EndpointSlices instead of Pods.

## What It Does

Default Kubernetes discovery reads `pod.status.podIP` of the Pods an
`InferencePool` selects. That is not usable when the model servers are not
Pods with routable Pod IPs, for example servers running outside the cluster,
or `hostNetwork` Pods that all report one node IP while the reachable
addresses live elsewhere. A controller that knows the real addresses can
publish them as EndpointSlices of a selector-less Service; this plugin reads
those slices.

## How It Works

- **Watch.** The plugin owns no Kubernetes client. It registers a
  `k8s-notification-source` for EndpointSlices scoped to `namespace` and
  `selector`; the EPP binds it to its controller manager, whose cache holds
  only those slices (see
  [Kubernetes-backed discovery plugins](../../../../../../../docs/discovery.md#kubernetes-backed-discovery-plugins)).
- **Reconcile.** The plugin's extractor hands every slice event to the
  `Start` goroutine, which updates its set of slices, recomputes the endpoint
  set and applies the difference from the previous reconcile with
  `notifier.Upsert` and `notifier.Delete`. The extractor returns only after
  the event is applied. An endpoint whose address, port and labels are
  unchanged is not upserted again.
- **Endpoints.** Each slice endpoint becomes one EPP endpoint, using its first
  address (the only one the EndpointSlice API defines as meaningful) and the
  slice port selected by `portName`. The endpoint ID is
  `<slice namespace>/<service>.<hostname>`, falling back to the address when
  the endpoint has no hostname, and `<service>` falls back to the slice name.
  An endpoint listed by two slices of one Service is reported once.
- **Readiness.** Endpoints whose `ready` condition is false, or whose
  `terminating` condition is true, are not reported. An unset `ready`
  condition counts as ready.
- **Labels.** Slice labels are copied onto the endpoint unchanged, so the
  controller that writes the slices sets the keys EPP plugins read, for
  example `llm-d.ai/role` for the role filters and `llm-d.ai/engine-type` for
  the metrics extractor.
- **Data-parallel ranks.** When a slice carries the
  `llm-d.ai/data-parallel-size-local` annotation with an integer `N` from `2`
  to `64`, each usable endpoint in the slice is split into `N` rank endpoints
  with IDs `<slice namespace>/<service>.<hostname>-rank-<0..N-1>` that share the
  server's `Name` (`<service>.<hostname>`), address, and port, with `RankIndex`
  set to the endpoint's rank (`startRank + i`) and `RankByHeader: true`
  (matching Pod discovery; see
  [Data-parallel ranks behind one port](../../../../../../../docs/data-parallel-ranks.md)).
  Slices with an invalid rank configuration are skipped (with a deduplicated
  error log). During a live transition between `N = 1` and `N > 1`, a single
  reconcile upserts the new IDs before deleting the old ones, so both briefly
  coexist within that reconcile cycle.
- **Ready channel.** `Ready()` is closed once the notification source's
  initial list has been applied to the datastore, so the EPP's readiness and
  the endpoints API wait for the existing endpoints.

## Inputs Consumed

`discovery.k8s.io/v1` EndpointSlices with `addressType` `IPv4` or `IPv6`.
Slices of other address types are skipped.

## Configuration

**Location:** `dataLayer.discovery.endpoints.pluginRef` referencing a plugin entry of
type `endpointslice-discovery` in `plugins`. Listing the plugin under `plugins`
without selecting it there fails startup and `--validate-config`.
**Enabled by default:** No.
**Stability:** Alpha (requires `--allow-experimental-plugins`).

### Parameters

| Name | Type | Required | Default | Description |
|------|------|----------|---------|-------------|
| `namespace` | `string` | yes | -- | Namespace of the EndpointSlices. |
| `selector` | `string` | no | all slices | Label selector, for example `kubernetes.io/service-name=model-server`. |
| `portName` | `string` | no | -- | Slice port to route to. When empty, a slice must declare exactly one port. |
| `addressType` | `string` | no | both IPv4 and IPv6 | Restrict discovery to `IPv4` or `IPv6` slices. Set this for dual-stack Services to avoid duplicate endpoints (when endpoints have no hostname) or address-family conflicts. |
| `dataParallelStartRankLabel` | `string` | no | -- | Optional slice label holding the slice's non-negative index in a multi-slice data-parallel group. When `llm-d.ai/data-parallel-size-local` is above `1`, the first rank is `index * N` instead of `0`. Because labels are slice-scoped, the controller must keep at most one usable (ready and non-terminating) endpoint per `N > 1` slice at any time—for rolling replacements, publish a separate slice for the new server or mark the old endpoint terminating/not-ready before marking the new one ready (slices with multiple usable endpoints are skipped). |

The plugin runs under the EPP's regular controller manager, in place of the
built-in Pod discovery and with the `InferenceObjective` and
`InferenceModelRewrite` reconcilers off, so no `InferencePool` is needed. The
leader election lease, metrics and flow control scope use `--pool-name` when it
is set, as a logical name only (no `InferencePool` is read). Otherwise they use
the name of the EPP's Deployment or StatefulSet, derived from the `POD_NAME`
environment variable. The Helm chart does not support this plugin yet (see
[#5154](https://github.com/llm-d/llm-d-router/issues/5154)). The manager connects to the API server with
the same client config as the Kubernetes discovery modes (`ctrl.GetConfig()`):
the EPP's `--kubeconfig` flag, then `$KUBECONFIG`, then the in-cluster config.

### Deployment requirements

- **RBAC:** The EPP ServiceAccount needs `get`, `list` and `watch` on
  `discovery.k8s.io/endpointslices` in `namespace`, plus what the enabled
  manager features need, as in the default Kubernetes mode: leases for leader
  election, token reviews and subject access reviews for metrics
  authentication.
- **`POD_NAME` environment variable or `--pool-name` (required at startup):**
  Without `--pool-name`, the EPP Pod must expose its name via the Kubernetes
  Downward API (`metadata.name` -> `POD_NAME`) so the runner can derive the
  Deployment (`<deployment>-<hash>-<id>`) or StatefulSet
  (`<statefulset>-<ordinal>`) name for the leader election lease, metrics and
  flow-control scope. Set `--pool-name` to run without `POD_NAME`, such as with
  `--kubeconfig` outside the cluster, or to keep one name across workloads.
  `--validate-config` runs offline without either.

### Examples

```yaml
plugins:
  - type: endpointslice-discovery
    name: slice-discovery
    parameters:
      namespace: default
      selector: kubernetes.io/service-name=model-server
      portName: http
dataLayer:
  discovery:
    endpoints:
      pluginRef: slice-discovery
```

A selector-less headless Service and an EndpointSlice the config above
selects:

```yaml
apiVersion: v1
kind: Service
metadata:
  name: model-server
spec:
  clusterIP: None
  ports:
    - name: http
      port: 9080
---
apiVersion: discovery.k8s.io/v1
kind: EndpointSlice
metadata:
  name: model-server-d0
  labels:
    kubernetes.io/service-name: model-server
    endpointslice.kubernetes.io/managed-by: example-controller
    llm-d.ai/role: decode
addressType: IPv6
ports:
  - name: http
    port: 9080
endpoints:
  - addresses: ["2001:db8::20"]
    hostname: d0
    conditions:
      ready: true
```

## Limitations

- The plugin reads the selected slices only. It does not resolve a Service's
  Pod selector or read Pods.
- Metrics are scraped from `address:port`; separate metrics endpoints are not
  supported.
- Labels are read per slice, so every endpoint in a slice gets the same
  labels. Publish one slice per endpoint when endpoints need different labels,
  for example different roles.
- Terminating endpoints are not reported even when their `serving` condition
  is true.
- No `InferencePool` is served in this mode, so the same
  K8s-only features as in file discovery are inactive (see
  [docs/discovery.md](../../../../../../../docs/discovery.md#kubernetes-only-features-that-do-not-run-in-discovery-plugin-mode)).

## Related Documentation

- [Endpoint Discovery](../../../../../../../docs/discovery.md)
- [Data-Parallel Ranks](../../../../../../../docs/data-parallel-ranks.md)
- [File Discovery Plugin](../file/README.md)
- [Plugins Index](../../../README.md)
