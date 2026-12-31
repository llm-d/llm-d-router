# Session State Producer

The `session-state-producer` tracks history for identities published by the
`agent-identity` request-header plugin. It publishes per-request session state
through the request attribute store and per-endpoint session snapshots through
each endpoint's attribute map.

The producer uses only the `agent-identity` attribute. `SessionIDDataKey` is a
separate attribute produced by `session-id-producer` from one configured header
or cookie for general session-affinity use.

## Configuration

Both plugins must be enabled, and Alpha plugins must be allowed by the EPP
process. `agent-identity` is a required data dependency, so configuration
loading fails if no plugin declares that it produces the agent identity
attribute.

```yaml
plugins:
- type: agent-identity
- type: session-state-producer
  parameters:
    evictionTtlSeconds: 3600
    evictionSweepSeconds: 300
    maxSessions: 100000
    maxIdentityBytes: 256
```

| Parameter | Default | Description |
|---|---:|---|
| `evictionTtlSeconds` | `3600` | Maximum session idle time before its state is removed. Set to `0` to disable eviction. |
| `evictionSweepSeconds` | `300` | Interval between idle-state scans. Must be greater than `0`. |
| `maxSessions` | `100000` | Maximum number of tracked sessions. A new session at the bound evicts the least recently active session that has no pending or in-flight request. Set to `0` to disable the bound. |
| `maxIdentityBytes` | `256` | Longest `agent-identity` value tracked, in bytes. A request with a longer identity gets no session state. Set to `0` to disable the limit. |
| `prefixProducerName` | `approx-prefix-cache-producer` | Name of the prefix cache producer whose prompt block hashes are recorded per session. |
| `summaryRefreshSeconds` | `1` | Interval between refreshes of the per-endpoint `EndpointSessionSummary`. Set to `0` to disable the refresh, which leaves the summary unpublished. |

### Prompt block hashes

`PreRequest` records the `PromptBlockHashes` published by `prefixProducerName`,
and residency estimates look them up in that producer's index. A
[`precise-prefix-cache-producer`](../preciseprefixcache/) also publishes under
the default name when it is the only prefix cache producer in `plugins:`. When
several are configured, or an `approx-prefix-cache-producer` has another name,
set `prefixProducerName` to the one to read.

The hashes are optional and no producer is created for them. When no plugin
publishes them under that name, the EPP logs `optional data key has no producer`
at startup, and a residency estimate is the session's `ContextTokens` on its
bound endpoint and zero on every other endpoint.

## Produced data

The producer writes `SessionStateDataKey` from `RequestHeader`, before flow
control, so flow-control plugins such as fairness policies can consume it. The
attribute resolves on every read: a request waiting in a flow-control queue
observes turns dispatched and responses completed for its session in the
meantime. Read it with `sessionstate.ReadSessionState`. `Produce` is a no-op.

The producer also subscribes to `endpoint-notification-source` and attaches a
read-only `sessionstate.EndpointSessions` view under `EndpointSessionsDataKey`
on each endpoint. `sessionstate.PeekEndpointSessions` returns the live view
(total context tokens, per-session lookup, and session list). `Sessions()`
copies every session bound to the endpoint.

Each endpoint also carries a `sessionstate.EndpointSessionSummary` under
`EndpointSessionSummaryDataKey`, recomputed every `summaryRefreshSeconds`. It
holds the IDs of the sessions present on the endpoint and their
`ActingTokens`, `IdleTokens`, and `ArchivedTokens`, counting a prefix block
shared by several sessions once. `sessionstate.PeekEndpointSessionSummary`
returns the latest snapshot, or `false` before the first refresh and after the
endpoint leaves the pool.

The `sessionstate.SessionState` value contains:

- `SessionID`: session identifier published by `agent-identity`.
- `TurnsTaken`: requests of the session dispatched so far.
- `Duration`: elapsed time from the first observation of the session to the
  observation of the current request (or the snapshot read time for endpoint
  snapshots).
- `LastSeenAt`: time the preceding request was observed; for a new session it
  is the current request time.
- `LastResponseAt`: time the most recent response lifecycle of the session
  ended, for any termination cause.
- `InFlightRequests`: requests dispatched by EPP whose response lifecycle has
  not ended.
- `InFlightRequestIDs`: sorted request IDs of those requests.
- `CompletedRequests`: requests whose responses ended naturally. A complete
  model error response is a natural completion.
- `TotalInputTokens`: prompt tokens reported by naturally completed responses.
- `TotalOutputTokens`: completion tokens reported by naturally completed
  responses.
- `TotalCachedTokens`: cached prompt tokens (`prompt_tokens_details.cached_tokens`)
  reported by naturally completed responses.
- `Endpoint`: `NamespacedName` string of the primary profile's picked endpoint
  from the latest dispatched turn, or `""` before dispatch or after that endpoint
  leaves the pool.
- `ContextTokens`: context token footprint of the latest turn the model server
  served. With `n > 1` it covers the prompt once plus every completion.
- `InFlightTokens`: sum of prompt token estimates for turns currently in flight.
- `Status`: `new` before the first dispatch, `running` while a turn is in
  flight, then `acting` when the last served turn requested a client-side tool
  call and `idle` otherwise. `archived` marks a quiescent session whose cached
  state the control API archived.
- `LastStateChangeAt`: time `Status` last changed.
- `LastFinishReason`: finish reason of the last served turn, from the choice with
  index `0` when the turn has several.
- `LastTurnHadToolCall`: whether any choice of the last served turn called a tool.

A served turn is one the model server completed with a success status. A turn
that ends any other way returns the session to the `Status` it had before the
turn and keeps `LastFinishReason` and `LastTurnHadToolCall`. A session that was
`new` becomes `idle`, and so does an `archived` one, because dispatching a turn
unarchives it.

`SessionState.ContextSize()` returns `max(ContextTokens, InFlightTokens)`.
`EstimatePromptTokens(requestSizeBytes)` converts a raw request size in bytes
to a token estimate using `request.BytesPerToken`, with a minimum of `1`.

A turn is counted in `PreRequest` once per `RequestID` after scheduling selects
a target, binding or moving `Endpoint` when the primary profile picked one and
charging `EstimatePromptTokens(request.RequestSizeBytes)` into `InFlightTokens`.
When a response lifecycle ends (`EndOfStream`), `ResponseBody` removes the turn
from `InFlightRequests` and deducts its charged estimate from `InFlightTokens`
for every termination cause. On natural completion, `ContextTokens` updates to
`Usage.TotalTokens` (or `PromptTokens + CompletionTokens` when `TotalTokens` is
zero), falling back to the turn's prompt estimate when it exceeds `ContextTokens`;
abnormal terminations only raise `ContextTokens` to the prompt estimate when it
exceeds the stored value, and do not contribute to `CompletedRequests` or the
cumulative token totals because their usage may be incomplete. A turn the model
server answered with an error status, or that was never forwarded to it, leaves
`ContextTokens` unchanged.

When `endpoint-notification-source` delivers `EventDelete` for the active
endpoint object (or `EventAddOrUpdate` replaces it with a new endpoint object),
the producer clears `Endpoint` on affected sessions while keeping their history
and `ContextTokens`. State is local to one EPP replica. A session is removed
from both the session map and the endpoint index when its latest request or
response is older than the eviction TTL, at the next sweep. When a new session
arrives while `maxSessions` sessions are tracked, the least recently active
session is removed. Sessions are retained while a request is pending (observed
at `RequestHeader` but not yet dispatched, for example waiting in a flow-control
queue) or in flight. When every tracked session has such a request, the new
session is tracked above `maxSessions`, so the count can exceed the bound by the
number of requests the replica holds at once. The next new session evicts idle
sessions until the count is back at the bound.

A dispatched turn is settled once, by the first of `ResponseBody` at
`EndOfStream` or `RequestAbandoned`. Every way a dispatched request can end,
including a client disconnect or a timeout, reaches one of them. Cancellation of
the stream context alone does not settle the turn, so a disconnect while the
final chunk is processed keeps the recorded usage and finish reason.
`RequestAbandoned` also releases a pending request that is rejected before
dispatch.

The session identity comes from client headers, so a client that sends a new
identity on every request adds one session per request. `maxSessions` and
`maxIdentityBytes` bound the memory such traffic holds; each tracked session
holds up to roughly 2 KiB, including an identity of the default maximum length,
plus 8 bytes per recorded prompt block hash.
