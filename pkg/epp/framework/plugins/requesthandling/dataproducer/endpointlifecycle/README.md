# Endpoint Lifecycle Producer

The `endpoint-lifecycle-producer` tracks per-endpoint lifecycle state
(`joining`, `active`, `draining`, `gone`) and publishes value snapshots through
a `DynamicAttribute` under `EndpointLifecycleDataKey`. It is an Alpha plugin
and performs no filtering or scoring on its own.

## Configuration

Start the EPP with `--allow-experimental-plugins` and add
`endpoint-lifecycle-producer` to the plugin list (or let a consumer requiring
`EndpointLifecycleDataKey` auto-create it via default-producer registration).

```yaml
plugins:
- type: endpoint-lifecycle-producer
  parameters:
    minCompletionsToActivate: 8
    maxJoiningDuration: 60s
    syncCrossReplicaState: true
```

| Parameter | Default | Description |
|---|---:|---|
| `minCompletionsToActivate` | `8` | Natural completions passing `!Response.IsErrorResponse()` (HTTP `2xx` or missing status with empty or `"0"` gRPC status) required to promote `joining` to `active`. Must be positive. |
| `maxJoiningDuration` | `60s` | Monotonic deadline capping time in `joining`, starting at first admission. Zero-admission endpoints stay `joining`. Evaluated lazily on read and end of stream. Must be positive. |
| `syncCrossReplicaState` | `true` | Enables cross-replica aggregation when a cross-replica syncer is configured. |

## Lifecycle and Accounting

The published `EndpointLifecycle` snapshot exposes `State`, `EnteredAt`,
`Admissions`, `Completions`, and `InFlight`. Container incarnation and
generation fields are deferred to Slice 1b.

- On `EventAddOrUpdate`, a new or replacement endpoint pointer receives an
  internal monotonic generation marker on its base attribute map. Endpoints
  delivered while a registered `EndpointDiscovery` plugin's `Ready()` channel
  is still open enter `active` (`reason: initial_sync`); endpoints delivered
  after `Ready()` closes (or when no `EndpointDiscovery` plugin is registered on
  the handle) enter `joining` (`reason: discovered`). Each `Endpoint` object
  represents a single incarnation (matching `datastore.NewDatastore`), so
  delayed updates carrying a retired endpoint object already stamped by this
  producer are ignored. In-place updates on the same endpoint pointer preserve
  state, counters, and any cross-replica attribute wrapper already installed on
  the endpoint.
- On `EventDelete`, pointer identity is checked against the registered endpoint
  before transitioning to `gone` and removing state.
- `PreRequest` verifies the scheduled snapshot's generation marker matches the
  currently registered endpoint generation (or endpoint/metadata pointer
  identity when an endpoint has no attribute map) before recording the target
  as seen and incrementing `Admissions` and `InFlight`, skipping empty
  `RequestID` values and stale snapshots. On the first admission for a `joining`
  endpoint, it arms the lazy monotonic `maxJoiningDuration` deadline. Primary
  and prefill profiles (`PrimaryProfileName`, explicit `PrefillProfileName`, or
  `prefill` when `PrefillProfileName` is empty) always count index `0` only. For
  other secondary profiles with multiple targets: when
  `x-llm-d-encoder-hosts-ports` is non-empty, index `0` plus any target whose
  `host:port` appears in that header are counted; when the header is not yet
  populated (including when this producer's `PreRequest` runs before the profile
  handler), a sole non-primary/non-prefill secondary profile or profile `encode`
  counts all targets, while multiple secondary profiles without the header count
  index `0` only. Each unique endpoint is counted at most once per request.
- `ResponseBody` implements `ResponseBodyEndOfStreamOnly() == true` so the
  Director avoids per-chunk async queues. On `EndOfStream`, `InFlight` is
  released once and `Completions` increments only when
  `TerminationCause == TerminationCauseNatural` and `!resp.IsErrorResponse()`
  (HTTP `2xx` or missing status, with empty or `"0"` gRPC status).
- `RequestAbandoned` and `PluginState` eviction release `InFlight` once without
  incrementing `Completions`. Per-request eviction uses `fwkplugin.PluginState`,
  whose cleanup goroutine stops when `handle.Context()` is canceled; joining
  deadlines use no timer goroutine.
- `CrossReplicaState` merges values purely using the rank ordering
  `unknown < initial_sync_active < joining < confirmed_active < draining < gone`
  and non-negative saturating sums for `Admissions`, `Completions`, and
  `InFlight`. Initial-sync provenance is carried in an unexported field on
  `EndpointLifecycle` and preserved across cross-replica `gob` encoding via
  `GobEncode`/`GobDecode`. An initial-sync endpoint still reports `StateActive`
  when no peer reports `joining`, `draining`, or `gone`, and promotes to
  confirmed `active` locally once it reaches `minCompletionsToActivate` natural
  non-error completions (keeping `EnteredAt`, gauges, and transition counters
  unchanged). Among replicas at the winning rank, `Aggregate` retains the
  earliest non-zero `EnteredAt`, so a restarting EPP's boot timestamp does not
  override a peer's `joining` or confirmed `active` timestamp. When summed
  `Completions` reaches `minCompletionsToActivate` on a `joining` aggregate, it
  promotes to confirmed `StateActive` and clears `EnteredAt` to keep recursive
  aggregation associative.

## Metrics and Debug State Scope

Prometheus metrics and `DumpState` report local-replica state only;
`CrossReplicaSyncer.Get` returns the aggregated cross-replica view.

- `llm_d_epp_endpoint_lifecycle_count{producer_name, state}` (gauge): locally
  tracked endpoints per lifecycle state.
- `llm_d_epp_endpoint_lifecycle_transitions_total{producer_name, from_state, to_state, reason}` (counter):
  local state transitions by source state, target state, and reason.
