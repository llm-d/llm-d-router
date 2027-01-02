# Redis Syncer

**Type:** `redis-syncer`
**Interface:** `CrossReplicaSyncer`

Shares endpoint and request coordination state between EPP replicas through
Redis. Each EPP publishes its local endpoint value. During `Set`, the plugin
prepares a peer aggregate in its in-process cache. `Get` reads the contributor's
live local value and combines it with the cached peer aggregate.

## Configuration

Enable this Alpha plugin with `--allow-experimental-plugins=true`.

```yaml
plugins:
  - type: redis-syncer
    name: redis
    parameters:
      address: my-router-redis:6379
      username: router
      passwordFile: /var/run/secrets/redis/password
      stateTTL: 2s
      coordinationTTL: 180s
      tls:
        caCertPath: /etc/redis/certs/ca.crt
        certPath: /etc/redis/certs/tls.crt
        keyPath: /etc/redis/certs/tls.key
        serverName: my-router-redis

dataLayer:
  crossReplica:
    syncerPluginRef: redis
```

Parameters:

- `address`: Redis address. Defaults to `localhost:6379`.
- `username`: Optional Redis ACL username. Plaintext is accepted. The password
  still comes from `passwordEnv` or `passwordFile`.
- `passwordEnv`: Optional name of an environment variable containing the Redis
  password.
- `passwordFile`: Optional path to a file containing the Redis password.
  Trailing carriage returns and newlines are removed.
  `passwordEnv` and `passwordFile` are mutually exclusive. Plaintext
  `password` configuration is rejected.
- `db`: Redis database number. Defaults to `0`.
- `stateTTL`: Expiration for each replica's endpoint state in Redis. Defaults to
  `2s` and must be at least `1ms`.
- `coordinationTTL`: Expiration for request-level coordination values. Defaults
  to `180s` and must be at least `1ms`.
- `tls`: Optional TLS client settings. Presence of the block enables TLS.
  - `caCertPath`: Absolute path to a PEM CA bundle used to verify the server.
  - `certPath` / `keyPath`: Absolute paths to the client certificate and key
    for mTLS. Both must be set together. The files are read on each new
    connection, so a rotated certificate does not require an EPP restart. The CA
    bundle is read once at startup.
  - `serverName`: Optional SNI and certificate hostname expected from the
    server.
  - `minVersion`: Minimum TLS version. Defaults to `VersionTLS12`. Supported
    values: `VersionTLS12`, `VersionTLS13`.
  - `insecureSkipVerify`: Skip server certificate verification. Ignored when
    `caCertPath` is set. Intended for local testing only.

### Publisher timing

Publisher settings are configured under `dataLayer.crossReplica`:

| Setting | Default | Purpose |
|---|---|---|
| `syncInterval` | `200ms` | Interval between endpoint publication ticks. |
| `publishTimeout` | `1s` | Context timeout for one endpoint publish (shared by its concurrent contributor writes), or one batch chunk per contributor when the syncer supports batching. Also bounds one endpoint deletion. Must be positive. |

The Redis syncer publishes endpoints in batches: the publisher calls the
syncer once per contributor per cycle with the live endpoint set, without
holding its endpoint lock, and each chunk runs under one `publishTimeout`. Syncers without batch
support visit endpoints sequentially, with concurrent contributor writes for
each endpoint. Endpoints removed while a batch runs are deleted again after
it finishes. A slow cycle can exceed `syncInterval`. Choose `stateTTL` longer
than the observed interval between successful refreshes of an endpoint, with
margin for Redis latency and variation in cycle duration.

Deletion waits for the publisher's write lock, then starts one timeout shared by
all contributor deletions. An earlier caller deadline takes precedence for both
publication and deletion.

The Redis client honors context deadlines. Cancellation cannot interrupt mutex
waits or local computation, so `publishTimeout` does not guarantee that the
entire operation returns within that duration. Scheduling-path `Get` calls do
not acquire the publisher mutex.

`GetOrSet` uses its caller's context to bound Redis access; `coordinationTTL`
controls how long the stored value is retained. Redis connection, read, and
write timeouts use the client library's defaults and have no plugin parameters.

### Redis requirements

Connections use plaintext TCP unless a `tls` block is configured. Optional
password authentication uses the default Redis user unless `username` is set.

The configured Redis server must support field expiration and `SET NX GET`.
Redis 7.4 or newer is required.

Values stored under the same state key must use a compatible `encoding/gob`
schema. Each EPP decodes peer values into the type supplied by its local
contributor without requiring global `gob.Register` calls.

## State Model

Endpoint state is stored in one Redis hash per state key and endpoint. Each EPP
owns one field in that hash, identified by its hostname and a process-specific
UUID. `Set` refreshes the field TTL, reads the hash in the same transaction,
and caches the prepared peer aggregate locally until the next successful `Set`
replaces it. A replica that stops publishing loses its field `stateTTL` after
its last write, and the next refresh drops it from the aggregate. `Get` reads
the cache without accessing Redis and combines it with the contributor's live
local value. If no peer value is available, `Get` returns the local value.

For an `OwnershipSingleOwner` key, an EPP without a local value for an endpoint
removes its own field from the hash and only reads the others.

The syncer also reports the number of live replicas, this one included, as the
largest live-field count among the hashes it read within `stateTTL`, except
those of `OwnershipSingleOwner` keys, where one replica has a field. A peer that
has published a `draining:` marker is not counted: on SIGTERM the runner calls
`StartDrain` on plugins that implement `Drainer`, and the syncer then writes that
marker on each publication while continuing to publish its value fields so peers
still see in-flight load finish. The count changes only on a successful `Set` or
`SetBatch`, so while Redis is unreachable the last count is kept.
`concurrency-detector` divides its request capacity by it when `dynamicBudget` is
set.

Request-level coordination uses separate string keys and `SET NX GET` so the
first value stored for a request is selected atomically across EPP replicas.

## Scheduling and Admission

Periodic endpoint synchronization provides peer-aware scheduling state. It is
eventually consistent: two EPP replicas can make scheduling or admission
decisions before either observes the other's latest work.

This synchronization does not implement an atomic cluster-wide admission
quota. Flow control admission across replicas, including fixed per-replica
shares, is described in
[Multiple active replicas](../../../../../flowcontrol/README.md#multiple-active-replicas).

`GetOrSet` coordinates one value for one request identifier. It does not reserve
capacity across different requests.

## Deployment

The plugin is a Redis client and does not deploy a Redis server. The server must
be provisioned separately. Plugin construction does not connect to Redis, so an
unavailable server does not prevent the EPP from starting. Failed publications
are logged at error level with rate limiting and leave the peer cache unchanged,
so scheduling keeps counting the last known peer state until a publication
succeeds. A peer that stops while Redis is unreachable keeps counting until
then. Before its first successful publication an EPP uses local state only.

`GetOrSet` does not use a local fallback. It returns Redis errors because its
callers require cross-replica atomicity.

## Related Documentation

- [Plugins Index](../../../README.md)
