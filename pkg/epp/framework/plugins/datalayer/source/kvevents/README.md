# KV events source

`kv-events-source` opens one subscription per discovered engine endpoint and hands
each decoded batch to every consumer bound to it. Consumers receive the same batch,
in order per endpoint, and must not mutate it. Different endpoints can run
concurrently. The source owns subscriptions, decoding, and snapshot recovery.

```yaml
plugins:
- type: kv-events-source
  name: engine-events
  parameters:
    podDiscoveryConfig:
      podLabelSelector: app=vllm
      socketPort: 5557
      snapshotSocketPort: 6557
- type: token-producer
  parameters:
    modelName: model-name
- type: precise-prefix-cache-producer
  name: cache
  parameters:
    kvEventsSourceRef: engine-events
```

Parameters use the existing `kvevents.Config`, plus `stampSessionID`.
Per-endpoint discovery is required; global socket mode is unsupported. Live and
snapshot ports are offset by the endpoint's rank. `replaySocketPort` is
deprecated and ignored.

For SGLang deployments with node-local rank numbering, set
`podDiscoveryConfig.grpcBasePort` to the gRPC port of local rank zero.
See [KV-event discovery](../../../../../../../docs/discovery.md#per-worker-kv-events).

`stampSessionID` (`bool`, optional) controls whether consumers bound to the
source, such as `inflight-load-producer`, stamp a request-id session onto
dispatched requests that carry no client session id. It defaults to `true` for
vLLM (`X-Session-ID` header) and `false` for SGLang (top-level body
`session_id`). With `--enable-session-radix-cache`, SGLang treats each distinct
top-level `session_id` as a radix-native session whose KV references stay held
until `release_radix_session`, which the router never sends; set
`stampSessionID: true` on SGLang pools only when `--enable-session-radix-cache`
is off. Requests that already carry a client-supplied session id are still
matched without mutating the request when `stampSessionID` is `false`.

The source follows endpoint lifecycle events as an extractor of the
`endpoint-notification-source`, which it registers itself. It takes no
`dataLayer.sources` entry and no extractors. A plugin binds a consumer by naming the
source in its own configuration (`kvEventsSourceRef` on the precise producer) and
calling `AddConsumer` with a `kvevents.EventConsumer` when it is constructed; the
plugin loader instantiates the source first. Consumers bind before endpoint
discovery starts. The precise producer bound this way opens no subscribers of its
own.

`ProcessEvents` receives the serving endpoint, model, wire sequence, and decoded
batch. Wire `AllBlocksCleared` events remain in the batch. `Reset` invalidates
observations after an engine restart, a rebuild from a snapshot, subscriber
attachment, or endpoint removal. For `kv-events-source`, a socket reconnect
keeps consumer state. With `snapshotSocketPort`, the subscriber can recover
missed events from a snapshot. Without it, a dropped frame or an undecodable
message leaves consumer state intact and the missed events stay missed.
`EventSource.Retired` identifies endpoint removal. Consumers that retain logical
lineage should mark it incomplete on reset and resolve current residency
separately.

A consumer that returns an error or panics is logged and reset for that endpoint,
and the other consumers keep their state for that batch. The source then rebuilds
the endpoint from its snapshot for the failed consumers only: they
are reset again when the rebuilt state arrives, receive it, and skip the live batches
it covers. The other consumers keep their state and the live stream. A failed
rebuild leaves the other consumers alone and is retried. Rebuilds for one endpoint
are at least 30 seconds apart. Without `snapshotSocketPort`, the reset consumer
rebuilds from live events alone.

`socketPort` must be positive. The source's state dump lists the endpoints with
an active subscriber and the plugins with a bound consumer.

## Shared CPU event publishers

A `shared-cpu-events-source` follows a node-local pool. Each instance describes
one model and connector configuration. A precise producer reads one pool
source, and a prefix scorer uses one producer. Use a single shared backend
per scoring profile. Combining two scorers can count private GPU hits twice.
The `podLabelSelector` selects **engine pods** whose deployment declares
that they read the same pool on their node. Kubernetes pod discovery supplies
`NodeAddress` from the host IP. All selected ranks on that node share one
subscriber at `NodeAddress:socketPort`. Set `podDiscoveryConfig.socketPort`
explicitly to the pool publisher's port. Pointing it at a private engine
stream can give every reader credit for that engine's CPU blocks. The pool
socket has no rank offset. The source rejects a nonzero `grpcBasePort`.

The pool location, `shared-cpu/<source name>/<node IP>`, is the
`pod_identifier` in subscriber metrics. Each subscription gets a distinct
index key so queued events cannot grant hits to a later subscription.
Stores and removals use the `node_cpu` tier.

Use one model, one full-attention group and one compatible KV layout per
stream. The operator must verify that selected engines attach to that pool,
including the model revision, hash settings and isolation domain. A label
declares membership. It cannot detect a failed engine attach. A missing
node IP, missing binding or model mismatch leaves only private matches.

### Node pool configuration

The following EPP config uses a vLLM event stream for each engine and a
separate pool publisher on each node. Replace `test-model` with the served
model name in the config and event topics. Match the block and chunk sizes
to the deployment. Enable alpha plugins with `--allow-experimental-plugins=true`.

```yaml
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: token-producer
  parameters:
    modelName: test-model
    vllm:
      url: http://localhost:8000
- type: kv-events-source
  name: engine-events
  parameters:
    podDiscoveryConfig:
      socketPort: 5557
- type: shared-cpu-events-source
  name: pool-events
  parameters:
    podDiscoveryConfig:
      podLabelSelector: cache=blue
      socketPort: 15557
    modelName: test-model
    chunkSizeTokens: 256
    minLoadTokens: 256
- type: precise-prefix-cache-producer
  parameters:
    kvEventsSourceRef: engine-events
    sharedCPUEventsSourceRef: pool-events
    tokenProcessorConfig:
      blockSizeTokens: 16
- type: prefix-cache-scorer
  parameters:
    prefixMatchInfoProducerName: precise-prefix-cache-producer
- type: decode-filter
- type: max-score-picker
- type: single-profile-handler
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: decode-filter
  - pluginRef: max-score-picker
  - pluginRef: prefix-cache-scorer
    weight: 2
```

For the [kvpoold event publisher](https://github.com/llm-d/llm-d-kv-cache/pull/764),
label the attached engine pod templates `cache: blue`. Enable
`self_describing_kv_events` in `PoolOffloadingSpec` and enable vLLM KV events.
Set the daemon's `--kv-events-endpoint` to `tcp://*:5557` with a topic of
`kv@<node>@test-model`. Expose that port to the EPP on each node, for
example with `containerPort: 5557` and `hostPort: 15557` on the daemon
container. Restrict access to the event stream. The engine's private event
port stays on the pod IP. The local IPC socket is for engine data access.

`chunkSizeTokens` is a complete retrieval unit and must be a positive
multiple of the producer's `blockSizeTokens`. `minLoadTokens` defaults to
one chunk. Set it to 1 for a reader that can load any
positive suffix, rounded up to a router block. Only unsalted text requests
with matching block geometry use the shared matcher. Live CPU stores
must cover complete chunks. Snapshot batches may split a chunk across
stores. Both require token IDs. The matcher credits only complete chunks.
A CPU event with a nonzero cache group or unsupported attention kind disables
the affected pool until its last reader detaches. A stream that omits group
metadata still requires a single-group deployment.

Use a single authoritative feed per pool. LMCache MP L1 requires an adapter
that publishes compatible events. For the tested 0.5.9 configuration, set
`minLoadTokens: 1` and disable `lmcache.mp.eager_prefetch` so lookup starts at
the reader's GPU prefix. LMCache MP 0.5.9 with vLLM 0.35.0 can still load
from L1 when `selective-kv-policy` sets `kv_transfer_params.max_load_tokens`
to zero. Verify connector support before using this setting to disable loads.
The adapter must signal upstream event loss and publisher changes even if
it generates its own sequence numbers.
Per-engine CPU relays can duplicate shared entries as private hits.
Disable overlapping relays. The LMCache coordinator directory
uses native keys and requires a separate adapter.

The producer rejects `speculativeIndexing` when `minLoadTokens` exceeds
one router block. An unconfirmed GPU prefix can leave fewer blocks than
the connector's minimum load.

The matcher compares the confirmed private prefix with the confirmed GPU
prefix followed by a legal pool load. It keeps private scoring on a tie.
A pool load cannot bridge a gap to a later private CPU or GPU suffix.
Use [threshold loading](../../../requesthandling/selectivekv/README.md#request-handling-limitations)
only for single-prompt requests. Combining a GPU-only prompt with a pool
hit can hide the reusable pool suffix from the load policy.
When configuring `indexerConfig.kvCacheBackendConfigs`, include a positive
`node_cpu` weight. The configured list replaces the defaults.

### Pool inventory recovery

Use one publisher per socket with contiguous sequence numbers. The source
requires the default `topicFilter` of `kv@` so it receives every numbered batch.
Model filtering happens after sequence checking. A gap, backwards sequence,
detected disconnect, malformed frame or undecodable payload clears that
pool's entries. A full queue dropping a nonempty batch also clears the
pool. Private engine entries and other pools survive. A silent
connection can leave stale entries until the next frame or a detected
disconnect, even with snapshots enabled.

When the last reader detaches from a node, the router retires the subscription
and drops its index for that pool, even during a rolling update.
Without `snapshotSocketPort`, each subscriber learns live stores only.
Repeated sequences also clear the pool. A store whose parent is unavailable
increments `llm_d_epp_kv_cache_events_stores_skipped_total` with
`reason="unresolved_parent"`.

For a publisher that implements the vLLM snapshot protocol, set
`podDiscoveryConfig.snapshotSocketPort` on `shared-cpu-events-source` to
the node's snapshot port, distinct from `socketPort`. Neither port has a
rank offset. A replay socket or a daemon persistence file cannot serve
this protocol. The publisher must identify every live batch and send
heartbeats while idle.

Each EPP requests the pool inventory when it joins mid-stream, detects a
gap or sees a publisher restart. After a disconnect or decode failure, the
next identified batch can trigger recovery, including an idle heartbeat.
The EPP checks the publisher identity and sequence cut, rebuilds the pool
index and skips live batches through the cut.
Temporary GPU ancestors restore the hash chain without granting pool hits.
After a failed mid-stream load, the source waits for a successful snapshot
before crediting that pool. A new stream starting at sequence zero can
rebuild directly from live events.
