# Peer-to-Peer Syncer

**Type:** `p2p-syncer`
**Interface:** `CrossReplicaSyncer`, `CrossReplicaBatchSyncer`, `CrossReplicaPeerReader`, `CrossReplicaCloser`, `PeerConsumer`

Shares endpoint state between EPP replicas by sending it directly to each
peer over gRPC, with no external store. Each EPP publishes its local
endpoint value to every discovered peer. Received values update the peer
aggregate in the EPP's in-process cache as they arrive. `Get` reads the
contributor's live local value and combines it with the cached peer
aggregate.

The plugin does not support request-level coordination: `GetOrSet` returns
`ErrCoordinationUnsupported`.

## Configuration

Enable this Alpha plugin with `--allow-experimental-plugins=true`. The plugin
needs peer discovery to find its peers, and EPP fails at startup when
`dataLayer.discovery.peers` is not configured or a cluster-free discovery
plugin, such as `file-discovery`, selects endpoints.

```yaml
plugins:
  - type: k8s-peer-discovery
    name: peers
    parameters:
      selector: "app=my-router-epp"
      port: "9005"
      namespace: my-namespace
  - type: p2p-syncer
    name: p2p
    parameters:
      port: "9005"
      stateTTL: 2s
      refreshInterval: 100ms

dataLayer:
  discovery:
    peers:
      pluginRef: peers
  crossReplica:
    syncerPluginRef: p2p
    syncInterval: 20ms
```

Optional TLS configuration under `p2p-syncer` `parameters`:

```yaml
  - type: p2p-syncer
    name: p2p
    parameters:
      port: "9005"
      stateTTL: 2s
      refreshInterval: 100ms
      tls:
        certPath: /etc/p2p-tls/tls.crt
        keyPath: /etc/p2p-tls/tls.key
        caCertPath: /etc/p2p-tls/ca.crt
        mtls: true
        spiffeTrustDomain: cluster.local
        clusterDomain: cluster.local
        minVersion: VersionTLS12
        namespace: my-namespace
```

Helm's `router.epp.crossReplica` block does not expose `tls` and rejects a
manual `p2p-syncer` definition alongside the generated one. To enable TLS with
Helm, keep `router.epp.crossReplica.enabled: false` and define both
`p2p-syncer` and `k8s-peer-discovery` manually in `router.epp.pluginsConfig` or
`router.epp.pluginsCustomConfig` with
`router.epp.flags.allow-experimental-plugins: true`.

Parameters:

- `port`: TCP port this EPP listens on for peer state. Required. It must match
  the `port` of the peer discovery plugin, which tells each EPP where to send.
- `stateTTL`: Minimum time to keep each peer value after its last refresh,
  unless the peer deletes it or `maxEntriesPerKey` evicts it. The default is
  `2s`. For each state key, the receiver uses the larger of `stateTTL` and its
  local `CrossReplicaSpec.StateTTL`. This is the key's TTL.
- `refreshInterval`: Time until an unchanged value is due for refresh.
  Defaults to `100ms` and must be shorter than `stateTTL`.
- `acceptAnyAddress`: Accept connections from addresses outside the peer set.
  Defaults to `false`. Set it on every replica when the listener sees another
  address than the peer's pod IP: behind a sidecar proxy that replaces the
  source address, such as Istio in REDIRECT mode (`127.0.0.6`), or when the
  network masquerades pod traffic. Istio TPROXY mode keeps the pod IP and
  does not need it.
- `protocolVersion`: Outbound peer sync protocol (`v1` or `v2`). Defaults to
  `v1`. The listener accepts both `v1` and `v2`. With `v2`, a replica tries the
  bidirectional protobuf `v2` stream first and falls back to `v1` only when the
  peer reports `v2` is unsupported. Transport errors retry `v2` without
  downgrading.
- `maxEntriesPerKey`: Most endpoints with retained peer values under one state
  key. An endpoint counts once, however many replicas sent a value for it.
  Defaults to `16384`; `0` selects the default and a negative value is rejected.
  Set it above the number of endpoints in the pool, and above the number of
  priority bands when flow control shares band demand, which uses one ID per
  band. An ID that is no longer published, but was not deleted, counts until it
  expires. A peer that connects receives snapshot values sent up to one TTL ago
  and times them from arrival, so leave room for up to two TTLs of such IDs.
  Sequenced windows have no such age limit: every reconnect sends all of them
  again until the sender deletes them, so leave room for every ID that was not
  deleted. A key at the limit evicts old snapshot values but ignores new
  sequenced windows; see [State Model](#state-model). An evicted band counts as
  no peer demand, which can end the holdback of lower-priority requests early.
- `tls`: Optional TLS and mTLS settings for peer connections. When omitted,
  connections use plaintext TCP. The EPP rejects `tls` with
  [`dns-peer-discovery`](../../../../../../../docs/peer-discovery.md#in-tree-plugin-dns-peer-discovery)
  or [`file-peer-discovery`](../../../../../../../docs/peer-discovery.md#in-tree-plugin-file-peer-discovery).
  Both identify peers by IP address and omit the Pod name and namespace.
  - `certPath`: Absolute path to the PEM leaf certificate chain. Required when
    `tls` is set. Hot-reloaded with `certwatcher` after the listener opens.
  - `keyPath`: Absolute path to the PEM private key matching `certPath`.
    Required when `tls` is set. Hot-reloaded with `certwatcher` after the
    listener opens.
  - `caCertPath`: Absolute path to the PEM CA bundle used to verify peer
    certificates. Required when `tls` is set. Loaded once at startup; changing
    the CA bundle requires restarting EPP (`certwatcher` reloads only `certPath`
    and `keyPath`).
  - `mtls`: When `true`, require and verify client certificates and bind each
    inbound stream to the authenticated peer identity on both `v1`
    (`env.Replica`/`env.Pod`) and `v2` (`Hello.replica_id`/`Hello.pod_name`)
    streams. The replica ID must be `<pod>-<uuid>`, match the pod name and
    authenticated peer pod identity, and remain fixed for the stream (on `v2`,
    subsequent `Heartbeat`, `Snapshot`, `Sequence`, and `Leaving` frames use the
    verified `Hello` identity and later `Hello` frames are ignored). Defaults to
    `false`.
  - `spiffeTrustDomain`: Exact SPIFFE trust domain required whenever a local
    or peer certificate carries a SPIFFE URI SAN. Accepted SPIFFE paths are
    `/ns/<namespace>/pod/<pod>` and `/ns/<namespace>/sa/<sa>/pod/<pod>`.
    Workload-only `/ns/<namespace>/sa/<sa>` identities are rejected.
  - `clusterDomain`: Kubernetes cluster domain used for DNS SAN fallback when
    no SPIFFE URI SAN is present. Defaults to `cluster.local`. Accepted DNS
    forms are `<pod>.<namespace>.pod.<clusterDomain>` and
    `<pod>.<service>.<namespace>.svc.<clusterDomain>`. Wildcards and shared
    service names are not accepted as pod identities.
  - `minVersion`: Minimum TLS version (`VersionTLS12` or `VersionTLS13`).
    Defaults to `VersionTLS12`. Versions below TLS 1.2 are rejected.
  - `namespace`: Expected namespace for peer identities. Defaults to `NAMESPACE`
    when set, or to the local certificate's namespace when both `tls.namespace`
    and `NAMESPACE` are empty; fails startup if both are set and differ.

`p2p-syncer` resolves the local pod identity from `POD_NAME` when set and
falls back to the OS hostname otherwise (matching `k8s-peer-discovery`). When
`tls` is configured, because `p2p-syncer` uses the same certificate for
inbound and outbound connections, an mTLS leaf certificate with restricted
Extended Key Usage (EKU) must allow both server authentication and client
authentication. Local certificate identity (and namespace when set) is validated
at startup for both TLS-only and mTLS modes, and `Start` rejects a local pod
identity that does not match the certificate pod identity before opening the
listener. When `mtls: true`, `Start` also requires the local pod identity to
be a valid DNS-1123 label. SPIFFE URI SANs take precedence over DNS
SANs with no fallback to DNS if a SPIFFE URI SAN is present and invalid or
mismatched. IP SANs are ignored. Certificate verification rejects untrusted
chains, wrong identities, and wildcard identities on both initial and resumed
TLS sessions. `acceptAnyAddress: true` disables the discovery IP check even when
`mtls: true`; certificate verification validates peer identity against the CA
and namespace rather than discovery membership, and mTLS still enforces replica
identity binding. When `acceptAnyAddress: true` and `mtls: false`, startup
logs an informational message noting that inbound peer identity is not bound to
a client certificate.

### Publisher timing

Publisher settings are configured under `dataLayer.crossReplica`, as for any
syncer. The plugin supports batching, so the publisher calls it once per
contributor per `syncInterval` tick with the live endpoint set. Each call reads
every endpoint's local value and queues changes and values due for refresh
after `refreshInterval`. Backlogs can delay delivery. Publishing never waits on
a peer, and `publishTimeout` is unused.

A replica with nothing to send for `refreshInterval` sends an empty message so
its peers can tell it is reachable.

An empty message does not renew individual values. Set `stateTTL` to several
refresh intervals to allow for lost messages.

## State Model

Each EPP keeps, per state key and endpoint, the last value received from each
peer replica and when it arrived. A replica is identified by its hostname and a
process-specific UUID. When a message arrives, the EPP hashes the raw encoded
payload; an unchanged periodic resend updates the arrival timestamp without
re-decoding, re-aggregating, or advancing the snapshot version. A changed
payload decodes into the contributor's type, recomputes the peer aggregate, and
replaces the cached aggregate with a new version. When a value expires, the
receiver removes it and recomputes the aggregate. `Delete` removes the local
and received entries for the endpoint and asks peers to remove this replica's
value. If a peer misses the message, the value expires after the key's TTL.
`Get` reads the cache without network access and combines it with the
contributor's live local value. If no peer value is available, `Get` returns the
local value.

`PeerSnapshot` exposes the cached peer-only aggregate and its monotonic version
to the data-layer runtime so contributors implementing `CrossReplicaImporter`
(such as `approx-prefix-cache-producer`) fold peer updates into local state off
the request path. After an endpoint's first successful `Set` or `SetBatch`,
`PeerSnapshot` reports `ok=true` even when no peer publishes values; expiry of
all peers transitions the snapshot to an empty aggregate with a new version
rather than removing the entry, so off-path importers observe the empty state
while preserving already-imported local index entries across primary failover.
`Delete` clears the snapshot so `PeerSnapshot` returns `ok=false`.

`maxEntriesPerKey` works differently for the two kinds of state key.

A key with snapshot values evicts. The EPP applies a whole message and then, if
the key holds more endpoints than the limit, removes those closest to expiry,
with the values of all their replicas. Until then the key can exceed the limit
by the new endpoints in that one message, which the message size limit bounds.
The endpoint whose newest value arrived first goes first, and the endpoint ID
breaks a tie. With no decode running, the pass leaves the limit minus 1/16 of
it, so a limit below 16 trims to the limit itself. An evicted endpoint behaves
as an expired one: `Get` returns the local value and `PeerSnapshot` reports an
empty aggregate. Its version is new only if the aggregate held a peer value
before.

While messages decode new values for endpoints due for eviction, the pass keeps
up to 1/16 of the limit plus one endpoint per decoding message. This can leave
the key over the limit by at most one endpoint per decoding message, until the
decodes end. A replica that leaves and rejoins during a decode counts again each
time. The pass evicts decoding endpoints beyond that number. Other peers' values
for them are then missing until those peers send them again.

A key with sequenced windows, such as the one of `approx-prefix-cache-producer`,
never evicts. At the limit it ignores endpoints it does not hold yet: it stores
nothing for them and requests no repair. Endpoints it holds keep updating, from
any peer. When an endpoint expires or this EPP deletes it, the next refresh of a
waiting endpoint takes the slot and requests one repair from `base`.

A window that a peer deleted, that a leaving peer withdrew, or that exceeded a
storage limit leaves a small record without its data. The record stops delayed
pages from restoring the window. It keeps the endpoint's slot until a newer
epoch replaces it, the key's TTL expires, or this EPP deletes the endpoint. Each
peer replica that deletes within the key's TTL leaves its own record for up to
the limit's number of endpoints. There are at most 64 peers at a time, but peer
restarts within one TTL can take the records past 64 per endpoint.

An endpoint ignored at the limit leaves no such record. If its peer deletes it
and a slot then opens, a delayed page can restore the deleted window for at most
the key's TTL.

While the live endpoints outnumber the limit, peer load is under-counted. Some
endpoints count local state only. For snapshot values, which ones can change
with every message, and an evicted endpoint returns with a later message only if
it survives that message's pass. Peers that keep resending the same single
message keep the same ones, with every peer's value. A retained endpoint can
count only some peers when peers publish different endpoints or one snapshot
spans several messages. The limit counts every ID under a key, so priority bands
or rendezvous clusters above it are under-counted like endpoints. Evictions and
ignored endpoints are logged at most once every 30 s across all state keys. The
limit does not bound the values this EPP publishes itself, which stay until
`Delete`.

For an endpoint this EPP has not sent under a state key, `Get` returns the local
value and `PeerSnapshot` returns `ok=false`.

Values are encoded with `encoding/gob` and decoded into the type supplied by
the local contributor, as with the Redis syncer. With `protocolVersion` set to
`v2`, a `SequencedValue` (such as `approx-prefix-cache-producer`) uses
incremental sync. The sender tracks changes from each window's `base` and `tip`
without encoding the value. A `v2` peer that advertises `CAPABILITY_SEQUENCED`
and accepts at least 1 MiB plus 64 KiB frames receives only new elements. An
unchanged window sends an empty marker every `refreshInterval` to renew its TTL
without prompt bytes. The sender encodes `encoding/gob` snapshots for a
sequenced key only when a `v1` or snapshot-only `v2` link exists.

Sequenced windows use a 16 MiB per-window limit with 64 bytes per slot (at most
262,144 slots). The receiver also caps sequenced storage at 128 MiB per peer
and 1 GiB total across peers. At 502,048 charged bytes per window (32 prompts
totaling 500,000 bytes plus 64 bytes per slot), those limits hold 267 windows
per peer and 2,138 windows total (21 peers of 100 endpoints).

A window above 16 MiB fails to publish on the sender. On the receiver, a limit
rejection or peer `Delete` drops that epoch until a newer epoch arrives or the
key's TTL expires. After expiry, the next marker ahead of the cursor requests
repair from `base`. Before `HelloAck` finishes, the sender skips queueing
sequenced windows on that link. `Delete` still queues on the link so deletes
survive reconnect while the link queue has room.

An EPP keeps a peer's value
only for an endpoint it has sent itself under the same state key. A value that
arrives before that is dropped and becomes eligible for refresh after
`refreshInterval`. An EPP tracks up to 64 peers. When all slots are full, it
drops messages from other peers. A silent peer releases its slot after
`stateTTL` and the expiry of its last retained value.

For an `OwnershipSingleOwner` key, an EPP keeps peer values from the first
`SetBatch` that covers the endpoint, even if it has no value to send. When it no
longer holds values it sent before, it asks the peers to remove them in one
message, or in several if one would exceed the message limit below. These keys
send whole values, including those that implement `SequencedValue`.

## Connections

Each EPP serves one gRPC listener on `port` and keeps one client connection
and one stream per discovered peer. On `v1`, the peer never replies. On `v2`,
the peer replies with `HelloAck` to negotiate capabilities and frame size. It
also sends `RepairRequest` frames on the same stream when a sequenced window
has a gap. A stalled peer holds one scheduled frame. A `v1` link drops new
messages beyond 256 messages or 8 MiB.

Idle `v2` links share a publication that fits in one frame. A busy link
coalesces live updates by `(stateKey, endpointID)` in separate priority and
bulk queues, retaining unsent generations. These entries reference published
values and do not count toward the 8.5 MiB `q.bytes` limit. That limit covers
only `q.ch` and the single scheduled or in-flight frame. Bulk traffic leaves
room for one full priority frame. A separate limit bounds pending deletes to
256 batches and 8.5 MiB of encoded data per link. Each batch keeps its
slot and byte charge until the last fragment succeeds. The writer sizes
each fragment for its peer and resumes at the first unsent ID after reconnect.
A rejected batch or an ID too large for its peer is counted and logged at
a limited rate. Missed removals expire under the key's TTL.

Load updates, metric scrapes (`scrape:`), priority-band demand and snapshots,
and deletes take priority over bulk transfers and repairs. Sustained priority
traffic on a slow link can defer both until the priority queue drains.
Each link tracks up to 256 repair ranges including the active window. Only the
first window in FIFO order (`t.queue[0]`) is promoted. Waiting live bulk
traffic gets a turn between repair pages and can send up to four frames
(`maxLiveFramesPerRepair`) before a pending repair page.

Each publisher shares 1,600,000 bulk bytes per 50 ms (32 MB/s) across links. Sequence pages
target 64 KiB unless a single element needs more. Allow enough `stateTTL` for
reconnection and recovery. One 50 MB join needs about 1.6 s at full budget.

A `v1` message is at most 1 MiB, and a `v2` message is at most 1 MiB plus
64 KiB for protobuf framing headroom. `SetBatch` splits the values it sends
across messages that fit. A non-sequenced value (or a sequenced value sent to a
`v1` or snapshot-only `v2` peer) whose encoding does not fit in one message is
not sent, and its endpoint reports an error. A sequenced `v2` peer receives
windows split across multiple `SequenceBatch` frames up to the 16 MiB window
limit. A received message over its
protocol limit ends its stream, and a received message that does not decode is
skipped while its stream stays open. Each incoming connection is set up on its own with a 5 s limit, so
a client that connects and sends nothing holds only its own connection. An EPP
accepts at most 64 connections with one stream each, so it receives at most 64
messages at once.

The listener accepts a connection only when its source IP is the address of a
peer in the peer set, unless `acceptAnyAddress` is set. Other connections are
closed before they count toward the 64. After the first peer-set read, at most
one refusal every 30 s is logged. Kubernetes peer discovery lists only Ready
pods unless `includeNotReady` is set, so a replica is refused until it is
discovered; its redial backoff of at most 1 s then connects it. A warm standby
that is not Ready therefore needs `includeNotReady` to connect. A connection
already accepted stays open, and its values are applied, when its peer leaves
the peer set; a new connection from that replica is refused.

The peer set comes from peer discovery and is read every 50 ms:

- A new peer gets a link. When the stream opens, queued deletes go first.
  The link replays snapshots younger than each key's TTL. A sequenced `v2`
  link gets markers in place of its sequenced keys' snapshots. The `v2`
  scheduler lets live priority updates precede remaining bulk replay pages.
  Other peers get nothing extra.
- A peer that leaves the peer set loses its link. A replica can still send
  updates while it drains after SIGTERM, on connections already accepted. It
  cannot open a new connection, so a replica that starts during the drain, or
  loses its connection to the draining replica, does not count its values.
- After requests drain, the replica sends a best-effort `Leaving` message on
  each open `v2` stream. The receiver removes that replica's values across all
  state keys and frees its peer slot immediately. On `v1`, or if the receiver
  misses or ignores `Leaving`, each value expires independently.
- A lost connection is redialed with backoff of at most 1 s.
- A connection on which the peer acknowledges nothing for 15 s, 10 s of
  keepalive time plus 5 s of timeout, is closed and redialed. This replaces a
  connection that stopped delivering after a network partition.

Opening, connecting, losing and closing a link, a link not connected for
`stateTTL`, the first message from a peer replica, and a peer replica going
`stateTTL` without a message are logged at the default level. After the first
64 of each, a new peer replica and a peer replica going `stateTTL` without a
message are each logged at most once every 30 s.

## Scheduling and Admission

Periodic endpoint synchronization provides peer-aware scheduling state. It is
eventually consistent: two EPP replicas can make scheduling or admission
decisions before either observes the other's latest work. Propagation depends
on `syncInterval`, queued work and network delay. On `v2` links, bulk updates
also wait for the publisher's shared byte budget.

This synchronization does not implement an atomic cluster-wide admission quota.
For a request limit that holds regardless of the delay, set `dynamicBudget` on
[`concurrency-detector`](../../../flowcontrol/saturationdetector/concurrency/README.md#dynamic-budget).
It divides the limit by the replica count that this plugin reports: this replica
plus each peer in the peer set. The plugin reports no count until peer discovery
has delivered its first peer set, which can be empty.

`GetOrSet` returns `ErrCoordinationUnsupported`, because there is no store that
every replica writes through and so no linearizable request-level value. EPP
fails at startup when a configured plugin requires `GetOrSet`. For
`disaggregatedset-rollout-screener` with revision gating active, set
`disableCoordination: true` for sequential P/D, or `localCoordination: true`
when one process handles every request of a logical request.

## Deployment

The plugin needs no server. Every EPP replica must be able to reach every other
replica's `port` over TCP, and the replicas must be in the peer set of the
discovery plugin. Connections use unencrypted TCP with no authentication unless `tls` is
configured, so `port` should be reachable only from EPP pods, for example
through a NetworkPolicy. With `tls.mtls: true`, peer connections are
authenticated by SPIFFE URI SAN (preferred) or Kubernetes pod DNS SAN fallback,
and inbound `v1` and `v2` streams are bound to the authenticated pod identity
and replica ID. Without `tls.mtls`, the source address check stops a pod outside
the peer set from opening a connection, while a replica inside the peer set, a
former peer on a connection it opened while in the set, or a pod that can send
from a peer's address can still hold every connection, take the place of peer
replicas, and send values for this EPP's endpoints. With `acceptAnyAddress` set
and `tls.mtls` false, any pod that can reach `port` can, and network isolation
is the only control. Unless `acceptAnyAddress` is set, the listener refuses
every source that is not a peer's IP, so do not point probes or debugging
clients at `port`.

The plugin binds `port` when the EPP starts, even when only
`flowControl.crossReplica` names it or no data-layer plugin contributes state.
`--validate-config` checks the port number without binding it, so a port in
use passes validation and fails EPP startup.
Peers that are not reachable yet do not prevent startup: their links connect
when the peer listens. Before the first message from a peer an EPP counts local
state only for it.

During a partition each side drops unreachable peers' values as their TTLs
expire. Recovery depends on TCP retransmission or reconnection and the
amount of state to replay.

## Related Documentation

- [Plugins Index](../../../README.md)
- [Peer Discovery](../../../../../../../docs/peer-discovery.md)
- [Traffic, drop and link metrics](../../../../../../../docs/metrics.md#p2p-syncer-traffic-drops-and-links)
- [Sequenced lag and repair metrics](../../../../../../../docs/metrics.md#p2p-syncer-v2-sequenced-lag-and-repair)
