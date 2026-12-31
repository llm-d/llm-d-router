# Load Snapshot Source

`load-snapshot-source` (`StabilityAlpha`) is a push-driven DataLayer plugin that
subscribes to per-endpoint ZMQ PUB load-snapshot streams (such as SGLang's
`--load-publish-endpoint` `LoadStat` publisher) and exposes the latest immutable
`*LoadSnapshot` on each matching endpoint under `LoadSnapshotDataKey`.

Because this plugin is registered at `StabilityAlpha`, enable experimental
plugins on the EPP command line with `--allow-experimental-plugins=true`.

## How It Works

- Subscribes to `endpoint-notification-source` automatically via
  `RegisterDependencies` (no `dataLayer.sources` entry is required).
- Matches `kv-events-source` endpoint addressing: connects to
  `tcp://<endpoint.Address>:<socketPort + rankIndex>` for each endpoint matching
  `podLabelSelector`.
- Attaches a lock-free `DynamicAttribute` once on `EventAddOrUpdate`; each
  incoming ZMQ frame only replaces an `atomic.Pointer[*LoadSnapshot]`, avoiding
  per-frame `AttributeMap` writes and keeping HTTP-polled `Endpoint.Metrics`
  strictly single-writer isolated.
- Verifies endpoint pointer identity on `EventDelete` so delayed deletes cannot
  cancel a recreated endpoint's subscriber, and clears the attribute immediately
  when an endpoint stops matching or is removed.
- Uses a single-slot drain-to-latest mailbox between ZMQ `Recv` and decode so GC
  pauses or bursty publishers never queue stale frames, and forces a reconnect
  after an idle deadline (`max(5 * stalenessTTL, 15s)`) to recover half-open TCP
  connections.
- Decodes SGLang's official 3-frame ZMQ `LoadStat` wire format
  (`[topic, big-endian uint64 seq, msgpack(["LoadStat", ...])]`), supporting
  both the 6-element `sgl-project/sglang#34608` prefix and extended 18-element
  payloads (`sgl-project/sglang#38139`, `sgl-project/sglang#56952`) while
  ignoring unknown trailing fields for forward compatibility.

## Configuration Examples

`LoadSnapshotDataKey` defaults to producer name `load-snapshot-source`. Omitting
`name` binds the default producer name; if a custom `name` is configured,
consumers must reference that producer name. On heterogeneous pools, set
`podLabelSelector` so only endpoints publishing load snapshots open ZMQ sockets.

```yaml
plugins:
  - type: load-snapshot-source
    parameters:
      socketPort: 5561
      topic: load
      stalenessTTL: 3s
      podLabelSelector: llm-d.ai/engine-type=sglang
```

## Parameters

| Field | Type | Default | Description |
|---|---|---|---|
| `socketPort` | int | *(required)* | ZMQ PUB base TCP port on each engine pod (`rank r` dials `socketPort + rankIndex`). Must be in `[1, 65535]`. |
| `topic` | string | `"load"` | ZMQ SUB topic filter override. |
| `stalenessTTL` | duration | `"3s"` | Freshness lease stamped on each `LoadSnapshot` (`FreshAt(now)`). |
| `podLabelSelector` | string | `""` | Optional Kubernetes label selector restricting which endpoints open ZMQ subscriptions. |

## Metrics

See [Load snapshot source](../../../../../../../docs/metrics.md#load-snapshot-source) for the Prometheus metrics exposed by this plugin.
