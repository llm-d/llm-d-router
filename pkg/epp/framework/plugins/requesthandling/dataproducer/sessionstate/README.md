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

### Lifecycle timers

Both timers are off by default and act only on sessions with no turn in flight.
The eviction sweep checks them, so a transition can be late by up to
`evictionSweepSeconds`. When `evictionSweepSeconds` is not set, the sweep runs
at least as often as the shorter configured timer.

| Parameter | Default | Description |
|---|---:|---|
| `toolCallTimeoutSeconds` | `0` | Time without activity after which an `acting` session becomes `idle`. Set to `0` to disable the transition. |
| `archiveAfterIdleSeconds` | `0` | Time without activity after which an `idle` session becomes `archived`. Set to `0` to disable the transition. |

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
(total context tokens, per-session lookup, and cached session slice) without
copying.

Each endpoint also carries a `sessionstate.EndpointSessionSummary` under
`EndpointSessionSummaryDataKey`, recomputed every `summaryRefreshSeconds`. It
holds the IDs of the sessions present on the endpoint and their
`ActingTokens`, `IdleTokens`, and `ArchivedTokens`, counting a prefix block
shared by several sessions once. `sessionstate.PeekEndpointSessionSummary`
returns the latest snapshot, or `false` before the first refresh and after the
endpoint leaves the pool.

## Session events

A plugin that implements `sessionstate.SessionEventSubscriber` receives a
`SessionEvent` after a session's status changes or its footprint moves to or
leaves an endpoint. A session removed by the eviction TTL or `maxSessions`
emits no event. Delivery is best effort: up to 1024 events are buffered, and
events past the bound are dropped and counted in
`llm_d_epp_session_events_dropped_total`. Removing an endpoint that holds more
sessions than that drops the excess. Treat an event as a hint, and read the
current state from the endpoint view or `SessionReader`.

## Session state fields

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
- `PendingRequests`: requests observed at `RequestHeader` and not yet dispatched
  or abandoned, in any flow-control queue or priority band.
- `InFlightRequests`: requests dispatched by EPP whose response lifecycle has
  not ended.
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
- `ContextTokens`: sum of committed context token footprints across active threads in the session's active working-set window.
- `InFlightTokens`: sum of prompt token estimates for turns currently in flight across all threads.
- `WorkingSetTokens`: active-clock working-set footprint `sum max(c_a, i_a)` across active and in-flight threads (3m active-time window). A session keeps at most 64 threads, plus any above that with a request in flight.
- `Threads`: per-thread committed and in-flight token footprints keyed by `thread-id` (falling back to `SessionID` when absent or longer than 256 bytes). Nil while the session's only tracked thread is the `SessionID` thread.
- `PromptHashesThread`: the thread whose prompt produced `PromptBlockHashes`, `LastCompletionTokens`, and `LastCompletionEndpoint`. A thread replaces the hashes only when no larger thread owns them, so a small subagent turn does not replace the main thread's prefix. Residency estimates add the working set of the other active threads on the bound endpoint.
- `EvictedTokens`: the part of an idle or acting session's working set evicted from its bound endpoint, computed by the summary refresh as the session's size times the share of its prompt blocks that an earlier refresh found in the issuing prefix producer and this one did not. Blocks no refresh has found, such as blocks not yet indexed, are not counted. Any later change to the session resets it to zero until the next refresh.

The endpoint session view reports, in O(1) from incrementally maintained counters, `TotalContextTokens()` (sum of `ContextSize()`), `ArchivedTokens()` (the part held by archived sessions with no turn in flight), and `EvictedTokens()` (the sum of `EvictedTokens` over the other sessions).

`SessionState.ContextSize()` returns the session's working-set footprint (`WorkingSetTokens` when per-thread state is tracked, or `max(ContextTokens, InFlightTokens)` for unthreaded snapshots).
`EstimatePromptTokens(requestSizeBytes)` converts a raw request size in bytes
to a token estimate using `request.BytesPerToken`, with a minimum of `1`.

A turn is counted in `PreRequest` once per `RequestID` after scheduling selects
a target, binding or moving `Endpoint` when the primary profile picked one and
charging `EstimatePromptTokens(request.RequestSizeBytes)` into that thread's `InFlightTokens`.
When a response lifecycle ends (`EndOfStream`), `ResponseBody` removes the turn
from `InFlightRequests` and deducts its charged estimate from that thread's `InFlightTokens`
for every termination cause. On natural completion, the thread's committed footprint updates to
`Usage.TotalTokens` (or `PromptTokens + CompletionTokens` when `TotalTokens` is
zero), falling back to the turn's prompt estimate when it exceeds the thread's committed tokens.
A response with a 4xx or 5xx status (`:status` or `status` header) and no usage leaves the
committed tokens unchanged, because the model server allocated no KV for the rejected turn.
Abnormal terminations only raise the thread's committed tokens to the prompt estimate when it
exceeds the stored value, and do not contribute to `CompletedRequests` or the
cumulative token totals because their usage may be incomplete. Active session time advances only while at least one turn of the session is in flight, aging out finished subagent threads after 3 minutes of active execution while keeping single-thread sessions equivalent to `max(ContextTokens, InFlightTokens)`.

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
sessions until the count is back at the bound. A pending request that is
rejected before dispatch is released through
`RequestAbandoned`.

The session identity comes from client headers, so a client that sends a new
identity on every request adds one session per request. `maxSessions` and
`maxIdentityBytes` bound the memory such traffic holds; each tracked session
holds about 400 bytes plus its identity.

## HTTP API

`--enable-sessions-api` serves the API on the EPP metrics server:

| Request | Effect |
|---|---|
| `GET /v1/sessions/{session}` | Returns the session's state, including its in-flight request IDs. |
| `POST /v1/sessions/{session}:archive` | Archives the session. |
| `POST /v1/sessions/{session}:transition` | Moves the session to `newStatus` if its status is `expectedStatus`. |

`{session}` is one percent-encoded path segment. A failed precondition returns
`409 Conflict` with the current state.

The API changes state and returns request IDs, so the EPP refuses to start with
the flag when metrics endpoint authentication is off
(`--metrics-endpoint-auth=false`) and in file-discovery mode, whose metrics
server has no authentication. Clients need a role that allows `get` and `post`
on the `/v1/sessions/*` non-resource URL.
