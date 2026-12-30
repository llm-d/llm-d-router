# Peer Discovery

## Table of Contents

- [Overview](#overview)
- [The PeerDiscovery Interface](#the-peerdiscovery-interface)
  - [PeerDiscovery](#peerdiscovery)
  - [PeerNotifier](#peernotifier)
  - [PeerMetadata](#peermetadata)
  - [Ordering contract](#ordering-contract)
  - [PeerStore](#peerstore)
- [In-tree plugin: k8s-peer-discovery](#in-tree-plugin-k8s-peer-discovery)
- [In-tree plugin: dns-peer-discovery](#in-tree-plugin-dns-peer-discovery)
- [In-tree plugin: file-peer-discovery](#in-tree-plugin-file-peer-discovery)
- [Selecting a peer discovery plugin in the EPP config](#selecting-a-peer-discovery-plugin-in-the-epp-config)
- [Writing a peer discovery plugin](#writing-a-peer-discovery-plugin)

---

## Overview

EPP replicas operating in an active-active topology need to know about each
other so a cross-replica syncer such as `p2p-syncer` can exchange state (e.g.
prefix-cache metadata) between them. **Peer discovery** is the mechanism that
tracks the set of live EPP replicas and feeds it to consumers through a
`PeerNotifier`.

Peer discovery mirrors the [endpoint discovery](discovery.md) plugin model:

- It is configured via `dataLayer.discovery.peers.pluginRef` in the
  `EndpointPickerConfig`.
- Implementations are registered in the plugin registry and selected by name.
- When omitted, peer discovery is disabled and no peer set is maintained,
  unless the configured cross-replica syncer implements `PeerConsumer` (such as
  `p2p-syncer`), in which case Kubernetes mode fails at startup.

### Why PeerStore is separate from Datastore

`PeerStore` and `Datastore` share the same Upsert/Delete/notifier shape, but
they serve different consumers and have different lifecycles:

| | Endpoints (Datastore) | Peers (PeerStore) |
|---|---|---|
| **Consumer** | Scheduler, request routing | Cross-replica syncer |
| **Lifecycle** | Bound to the InferencePool | Bound to the EPP Deployment |
| **Identity** | Model-serving pod | EPP replica |

Keeping them separate avoids coupling unrelated subsystems.

---

## The PeerDiscovery Interface

### PeerDiscovery

```go
// pkg/epp/framework/interface/datalayer/peer.go

type PeerDiscovery interface {
    plugin.Plugin   // provides TypedName() TypedName

    // Start begins discovery and blocks until ctx is cancelled or a fatal
    // error occurs. The caller invokes Start in a dedicated goroutine.
    Start(ctx context.Context, notifier PeerNotifier) error

    // Ready returns a channel that is closed once discovery is delivering
    // peers. The peer set may be incomplete when Ready closes and changes
    // over time.
    Ready() <-chan struct{}
}
```

### PeerNotifier

```go
type PeerNotifier interface {
    // Upsert adds or updates a peer.
    Upsert(peer *PeerMetadata)
    // Delete removes a peer by its identity.
    Delete(id types.NamespacedName)
}
```

### PeerMetadata

| Field | Type | Description |
|---|---|---|
| `ID` | `types.NamespacedName` | Stable identity of the peer, unique across the peer set. |
| `Address` | `string` | IP address of the peer replica. Consumers may identify the peer's inbound connections by it, which fails when a proxy or NAT rewrites the source address of the peer's traffic. |
| `Port` | `string` | Port the peer listens on for state sync. Empty when the discovery source does not expose a port. |

### Ordering contract

`PeerNotifier` is **not goroutine-safe**. All `Upsert` and `Delete` calls
must be made sequentially from a single goroutine so that an `Upsert`
followed by a `Delete` for the same peer is applied in that order.

### PeerStore

`PeerStore` is the narrow interface consumed by `NewPeerNotifier`:

```go
type PeerStore interface {
    PeerUpsert(ctx context.Context, meta *PeerMetadata)
    PeerDelete(id types.NamespacedName)
}
```

The in-tree `MemoryPeerStore` (`pkg/epp/statesync/peerstore.go`) is a
goroutine-safe, in-memory implementation that also exposes a `Peers()` method
returning a deterministically ordered snapshot of the current peer set.

### Consuming the peer set

`PeerSource` is the reading half of the same store:

```go
type PeerSource interface {
    Peers() []PeerMetadata
    SelfID() types.NamespacedName
}
```

`SelfID` is the ID under which peers discover this replica, or the zero value
when the peer discovery plugin does not report one. A plugin reports it by
implementing `SelfIdentifier`.

A `CrossReplicaSyncer` that needs the peer set, such as
[`p2p-syncer`](../pkg/epp/framework/plugins/datalayer/cross_plugin/p2p/README.md)
with no external store, opts in by implementing `PeerConsumer`:

```go
type PeerConsumer interface {
    SetPeerSource(source PeerSource)
}
```

In Kubernetes mode, when `dataLayer.discovery.peers` is configured, the runner
creates the store, hands it to the configured syncer if that syncer implements
`PeerConsumer`, and starts discovery against the same store. The syncer holds
the source rather than a snapshot, so peers discovered after startup are
visible without re-wiring and departing replicas drop out of its view.

With a cluster-free discovery plugin, such as `file-discovery` or
`multicluster-file-discovery`, the EPP runs no peer discovery. Then
`--validate-config` and startup fail when `dataLayer.crossReplica` or
`flowControl.crossReplica` names a syncer that implements `PeerConsumer`.

A syncer backed by its own store, such as `redis-syncer`, does not implement
`PeerConsumer`. Peer discovery then still runs and the set is left unread; the
runner logs that nothing consumes it. The exception is `core-metrics-extractor`
with `syncCrossReplicaState: true`, which reads the set so that
[one replica scrapes each endpoint](../pkg/epp/framework/plugins/datalayer/extractor/metrics/README.md#one-scrape-per-endpoint).

See the `PeerDiscovery.Ready` godoc for how complete the peer set is.

---

## In-tree plugin: k8s-peer-discovery

The `k8s-peer-discovery` plugin
(`pkg/epp/framework/plugins/datalayer/discovery/k8speer`) registers a Pod
notification extractor with the datalayer runtime. The runtime owns the
controller-runtime watch and runs it on every EPP replica while
`haPopulateNonLeaderDatastore` is enabled (the default; see
[discovery](discovery.md)). The plugin filters Pods by namespace, label
selector, readiness (or running phase when `includeNotReady` is true), and
self. Each matching, non-self Pod is upserted through the `PeerNotifier` passed
to `Start`; Pods that stop matching or are deleted are removed. `Start` applies
all events from its own goroutine, so the notifier's single-goroutine contract
holds.

The plugin closes `Ready()` after `Start` applies the peers from the initial
Pod list. An empty list closes it too.
With leader election on and `haPopulateNonLeaderDatastore` disabled, only the
leader runs the watch, so `Ready()` stays open on the other replicas.

### Parameters

| Parameter | Type | Required | Description |
|---|---|---|---|
| `selector` | `string` | yes | Kubernetes label selector matching this EPP Deployment's pods (e.g. `app=my-epp`). |
| `port` | `string` | yes | Port peer replicas listen on for state sync. Pods do not self-report a service port, so it comes from config. Values must be in the range 1 through 65535. |
| `namespace` | `string` | no | Namespace of this EPP Deployment's pods. Defaults to the `NAMESPACE` environment variable (set it from the Downward API, `metadata.namespace`), and is required when that is unset or empty. It must match the pool namespace (`--pool-namespace`, else the `NAMESPACE` environment variable, else `default`) because the Pod cache is scoped to the pool namespace; the EPP fails at startup otherwise. When both are set, the plugin validates the value against `NAMESPACE` at startup. |
| `includeNotReady` | `bool` | no | Defaults to `false`. When `true`, accepts Pods in `Running` phase with a `PodIP` and no `DeletionTimestamp` even if they are not `Ready`. Set this to `true` for leader-elected warm-standby deployments, where standby replicas fail readiness probes until promoted. Terminating, `Pending`, `Failed`, and `Succeeded` Pods are still excluded. |

The plugin excludes this replica from the peer set by `POD_IP` and by its Pod
name, which it reads from `POD_NAME` or, when that is unset, the hostname. It
reports that name as `SelfID`. If `NAMESPACE` is unset or empty, the
plugin logs that it cannot validate the configured namespace.

### Example config

```yaml
plugins:
  - name: peer-disc
    type: k8s-peer-discovery
    parameters:
      selector: "app=my-epp"
      port: "9002"

dataLayer:
  discovery:
    peers:
      pluginRef: peer-disc
```

---

## In-tree plugin: dns-peer-discovery

The `dns-peer-discovery` plugin
(`pkg/epp/framework/plugins/datalayer/discovery/dnspeer`) resolves a DNS name
that has one address per EPP replica, every 5 seconds. It needs no access to the
Kubernetes API. The peers are the addresses in the last answer, without this
replica's own. A failed lookup keeps the peer set.

Use [`k8s-peer-discovery`](#in-tree-plugin-k8s-peer-discovery) when the EPP can
read Pods through the Kubernetes API: it follows changes without the delay of
DNS, and it works with TLS on `p2p-syncer`.

In Kubernetes, point `dns-peer-discovery` at a headless Service
(`clusterIP: None`) that selects the EPP Pods, and set
`publishNotReadyAddresses: true` on it. The records of a new Pod can then reach
the other replicas while the Pod still runs its startup probes, and
leader-elected standby replicas, which are not `Ready`, are peers too.

A replica that joins or leaves is noticed after up to the TTL of its DNS record
plus 5 seconds. Unless `acceptAnyAddress` is set, `p2p-syncer` refuses
connections from addresses that are not in the peer set yet. So without
`publishNotReadyAddresses`, a new Pod can serve traffic that long after it is
`Ready` without the state of its peers.

`dns-peer-discovery` does not work with TLS or mTLS on `p2p-syncer`. It
identifies a peer by its IP address, without a namespace. TLS needs a SPIFFE URI
or Pod DNS SAN that matches the namespace and name of the peer Pod, and ignores
IP SANs. The EPP rejects the combination at startup and with
`--validate-config`.

| Parameter | Type | Required | Description |
|---|---|---|---|
| `hostname` | `string` | yes | DNS name of the EPP replicas, without a port, e.g. `my-epp-peers.my-namespace.svc.cluster.local`. |
| `port` | `string` | yes | Port peer replicas listen on for state sync, in the range 1 through 65535. |

`POD_IP` must hold the IP address of this replica (`status.podIP` in the
Downward API); `Start` fails without it. The plugin looks up addresses of the
same IP family and reports the address as `SelfID`.

---

## In-tree plugin: file-peer-discovery

Use `file-peer-discovery` to list EPP replicas in a YAML or JSON file. Keep
this file separate from the list of inference endpoints. The plugin needs
no Kubernetes API access. It is Alpha and requires `--allow-experimental-plugins`.

Set `POD_IP` on each replica to its own IP address. Give all replicas the same
peer file. This example uses `/etc/epp/peers.yaml`.

```yaml
peers:
  - address: 10.0.0.1
    port: "9002"
  - address: 10.0.0.2
    port: "9002"
```

Each entry needs a unique IP address and a sync port from 1 through 65535.
List each replica once. The plugin uses the IP address as the peer ID, reports
`POD_IP` as `SelfID`, and omits that address from the peers it publishes.
IPv4 and its IPv4-mapped IPv6 form count as the same address. As with
`dns-peer-discovery`, the EPP rejects `p2p-syncer` TLS and mTLS because the
peer ID lacks a Pod name and namespace.

In the EPP configuration, set `path` to the peer file and select the plugin
under `dataLayer.discovery.peers`.

```yaml
plugins:
  - name: replicas
    type: file-peer-discovery
    parameters:
      path: /etc/epp/peers.yaml
      watchFile: true

dataLayer:
  discovery:
    peers:
      pluginRef: replicas
```

`path` is required. The plugin reads the file at startup, when it also checks
`POD_IP`. A missing or invalid file fails startup. The file must contain one
document of at most 1 MiB. Use `peers: []` for an empty peer set.

By default the plugin reads the file once. With `watchFile: true`, it rereads
the path every five seconds. Replace the file atomically so the plugin sees
a complete list. If a reload fails, the plugin keeps the previous set and
retries at the next poll.

---

## Selecting a peer discovery plugin in the EPP config

Add a `peers` entry inside `dataLayer.discovery` in the
`EndpointPickerConfig`. The `pluginRef` field names a plugin instance defined
in the top-level `plugins` list.

```yaml
plugins:
  - name: my-peer-disc
    type: k8s-peer-discovery
    parameters:
      selector: "app=my-epp"
      port: "9002"
      namespace: default

dataLayer:
  discovery:
    peers:
      pluginRef: my-peer-disc  # must match a name in plugins above
```

When `dataLayer.discovery.peers` is absent, peer discovery is disabled and no
peer set is maintained (valid when no `PeerConsumer` cross-replica syncer is
configured; otherwise Kubernetes mode fails at startup).

---

## Writing a peer discovery plugin

Implement `fwkdl.PeerDiscovery` and register the factory with the plugin
registry. A runnable example of this pattern is in the test suite:

- [`pkg/epp/framework/interface/datalayer/peer_test.go`](../pkg/epp/framework/interface/datalayer/peer_test.go)
  tests the interface contract with a fake store.
- [`pkg/epp/statesync/peerstore_test.go`](../pkg/epp/statesync/peerstore_test.go)
  (`TestPeerDiscoveryFullWiring`) exercises the full plugin-to-store pipeline
  with `MemoryPeerStore`.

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

const PluginType = "my-peer-discovery"

type MyPeerDiscovery struct {
    typedName fwkplugin.TypedName
    ready     chan struct{}
    readyOnce sync.Once
}

var _ fwkdl.PeerDiscovery = (*MyPeerDiscovery)(nil)

func Factory(name string, params *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
    if name == "" {
        name = PluginType
    }
    return &MyPeerDiscovery{
        typedName: fwkplugin.TypedName{Type: PluginType, Name: name},
        ready:     make(chan struct{}),
    }, nil
}

func (d *MyPeerDiscovery) TypedName() fwkplugin.TypedName { return d.typedName }
func (d *MyPeerDiscovery) Ready() <-chan struct{}           { return d.ready }

func (d *MyPeerDiscovery) Start(ctx context.Context, notifier fwkdl.PeerNotifier) error {
    // 1. Enumerate existing peers.
    notifier.Upsert(&fwkdl.PeerMetadata{
        ID:      types.NamespacedName{Name: "epp-1", Namespace: "default"},
        Address: "10.0.0.2",
        Port:    "9002",
    })
    d.readyOnce.Do(func() { close(d.ready) })

    // 2. Watch for changes and call Upsert/Delete as peers come and go.
    //    All calls must be from this goroutine (PeerNotifier is not
    //    goroutine-safe).
    <-ctx.Done()
    return nil
}
```

Register the factory in the runner:

```go
fwkplugin.Register(myplugin.PluginType, fwkplugin.StabilityAlpha, myplugin.Factory)
```

Then reference it in the EPP config:

```yaml
plugins:
  - name: my-peer-disc
    type: my-peer-discovery
    parameters: {}

dataLayer:
  discovery:
    peers:
      pluginRef: my-peer-disc
```
