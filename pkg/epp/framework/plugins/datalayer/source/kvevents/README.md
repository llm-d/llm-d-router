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
observations after an engine restart, a rebuild from a snapshot, a sequence gap
with a snapshot configured, subscriber attachment, or endpoint removal. A socket
reconnect keeps consumer state, and the first frame after it recovers missed
events from a snapshot. Without `snapshotSocketPort`, a dropped frame or an
undecodable message keeps consumer state and the missed events stay missed.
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

With `podDiscoveryConfig.evictorSocketPort`, the source also follows the pod's
filesystem evictor, as described for the
[precise producer](../../../requesthandling/dataproducer/preciseprefixcache/README.md).
Its removals arrive in `ProcessEvents`. A gap or a reconnect of that stream
arrives there too, as an `AllBlocksCleared` event that names the tier, and not
in `Reset`.

`socketPort` must be positive. The source's state dump lists the endpoints with
an active subscriber and the plugins with a bound consumer.
