# KV-Events

The write side of the KV-cache subsystem: it subscribes to the KV-cache events
that model-serving engines emit as they admit and evict blocks, and applies them
to the [`kvblock.Index`](../kvcache/kvblock/README.md) so the
[`kvcache.Indexer`](../kvcache/README.md) scores against an up-to-date view of
what each pod holds.

## What It Does

Engines (vLLM, SGLang) publish block-stored / block-removed / all-cleared events
over ZMQ. The subsystem subscribes to those streams, decodes each engine's
message format via an [engine adapter](engineadapter/README.md), and translates
them into `Add` / `Evict` calls on the block index -- a `SubscriberManager`
owns the per-engine subscriptions and a sharded worker `Pool` does the
processing. This keeps cache-locality scoring real-time without polling the
engines.

## How It Works

- **Subscription.** A ZMQ subscriber receives messages from the engine pods.
  `SubscriberManager` maintains one subscription per engine endpoint and tears
  them down as pods come and go. A per-endpoint subscription attributes its
  messages to the endpoint it dialed and drops a message whose topic names an
  address other than the dialed host, counted as a `topic_pod_mismatch` drop.
  Subscribers sharing an identifier retain the same metric series across
  replacement, including across managers. Removal releases a receiver's metric
  reference after its receive loop exits. Queued decode failures use the
  receiver's metric handle and cannot recreate series after release. The final
  release deletes the series.
- **Decoding.** Each message is parsed by the engine adapter for its topic,
  producing canonical block-stored / block-removed / all-blocks-cleared events.
- **Worker pool.** `Pool` fans messages out to workers keyed by a sharding key
  so events for the same block are processed in order, then applies them to the
  index.
- **Queue bound.** A worker whose queue holds `maxQueueDepth` messages (default
  16384) refuses live events and counts them as `queue_full` drops. Resets,
  removals and snapshots always go in, so a queue can exceed the bound by the
  snapshots it holds.
  - A pod with a snapshot endpoint is rebuilt. Its queued live events are skipped
    and counted as `superseded` drops, and the subscriber requests a snapshot at
    once. If the pod's last snapshot request failed, its queued events stay, and the
    next request waits out the cooldown.
  - While a worker's queue is full, one of its pods at a time loads a snapshot, for
    any reason except an engine restart, which does not wait. A pod that lost events
    to the full queue also waits for its turn once the queue has room.
  - A pod that waits for its turn or for the cooldown asks again at its next
    message. An SGLang pod also asks at the cursor poll while its stream is silent.
    An idle vLLM engine that serves snapshots sends an empty batch every second, so
    its pod tries again within about a second.
  - A refused batch without events is not counted as a drop, and a pod that missed no
    events is not rebuilt for it.
  - A pod without a snapshot endpoint keeps its indexed state and its queued events,
    and the refused events stay missed.
- **Engine keys.** The index stores each engine block hash under a hash of the
  model in the pod's KV-events topic and the engine hash, so pods of different
  models keep separate mappings even when their engines report the same block
  hashes.
- **Partial-block anchors.** An engine whose blocks are smaller than the
  canonical block and divide it evenly (SGLang with `--page-size 1`, for
  example) can store a block whose parent ends mid canonical block. The pool
  keeps, per pod and engine block, the request key of the last completed
  canonical block and the tokens after it, so such a store continues the chain
  from those tokens. An anchor lives until the block is removed or cleared on
  every device tier that announced it. A store whose
  parent has no anchor, such as one stored before the pool started on a
  persisted index, resumes from the request key the index maps the parent
  to. The index maps one only to an engine block that ends a canonical block,
  so a store whose unanchored parent ends mid canonical block is skipped.
  Engine block sizes that do not divide the canonical block are not anchored.
- **Reference-count dedup.** A dedup filter reference-counts block hashes per
  `(podIdentifier, deviceTier, groupIdx, dataParallelRank)` scope so a removal
  is forwarded to the index only once no remaining announcement in that scope
  references the block. This prevents premature eviction across duplicate
  announcements sharing a scope (such as vLLM `OffloadingConnector` chunk
  mode, or data-parallel ranks sharing a bound `zmqEndpoint`), while keeping
  distinct device tiers and HMA KV-cache groups independent. Suppressed and
  forwarded removals are counted in the [metrics](../kvcache/metrics/README.md).

## Key Types

| Symbol | Role |
|--------|------|
| `Pool` | Entry point; constructed with `NewPool(cfg, index, tokenProcessor, adapter)` or `NewConsumerPool(cfg, adapter, consumer)`. Shards, decodes, and applies events or delivers batches to a consumer. |
| `SubscriberManager` | Manages per-endpoint ZMQ subscriptions across pod churn. |
| `Config` / `DefaultConfig` | Worker count, engine adapter, tracing, recording, and subscription configuration. |

## Related Documentation

- [Engine Adapters](engineadapter/README.md) -- per-engine event decoding
- [KV-Block Index](../kvcache/kvblock/README.md) -- the index these events update
- [KV-Cache Indexer](../kvcache/README.md) -- reads the resulting index state
