# ThunderAgent Plugin

Session level admission control for agentic workloads, based on ThunderAgent
(arXiv 2602.13692). A session is an agent trajectory, identified by the
session id the `agent-identity` plugin reads from the session headers Claude
Code, OpenCode and Codex send; other clients send a header listed in its
`additionalSessionHeaders`. Requests with no session id are not tracked.
`agent-identity` and `session-state-producer` are required dependencies:
configuration loading auto-instantiates `session-state-producer` with its
defaults when omitted, and fails when no `agent-identity` provider is enabled.
No engine changes.

Flow control queues requests by the fairness ID, and the gate judges each
queue by the session of its first request. Without an explicit fairness
header the director sets the fairness ID to the agent-identity session, so
each session has its own queue. An explicit fairness header that groups
several sessions (for example a tenant) puts them in one queue, where a
paused session at the front holds the others.

The problem: an agent session resends its whole history every turn, so it is
cheap only while its KV blocks survive on one pod. When a pod holds more
session state than its KV capacity, the engine evicts idle sessions' blocks
and every turn becomes a full prefill. The engine's own KV utilization
cannot detect this: blocks of a session waiting on a tool call sit on the
free list and are reported as unused.

## How it works

One named `thunder-agent` instance fills three slots and reads session and
endpoint state from `session-state-producer`:

| Slot | Role |
|---|---|
| scheduling profile (`Scorer`) | pin a session to its reserved or bound pod; abstain otherwise |
| `flowControl.saturationDetector` | refresh the live endpoint view each dispatch cycle; returns unsaturated while the pool has endpoints, because the controller's own gate would also block admitted sessions' turns, except for an empty pool, which reads 1.0 so queued requests wait for a pod |
| `defaultPriorityBand.fairnessPolicyRef` | the admission gate |

Session facts: `session-state-producer` tracks each session's pod binding and
per-thread working-set KV footprint (keyed by `thread-id` when present). A pod's
working set is the sum of its sessions' footprints, read in O(1) from the
endpoint rollup: archived sessions count as free capacity, and so do blocks
that the prefix producer reports evicted from a quiescent session, as of the
producer's last summary refresh (`summaryRefreshSeconds`). Any later change to
that session restores its full footprint. A queued turn is sized as the
session's working set after the turn joins its thread, so a first subagent
turn adds to the main thread instead of overlapping it. When
`inflight-load-producer` is configured, tokenized prompts of the session's
in-flight turns on its bound pod that exceed their byte estimates are added;
targets on other pods, such as a prefill pod, are not charged. A turn that ends
with an error status and no usage adds nothing: the engine rejected it before
allocating KV. A session that holds no KV this way is not admitted to its bound
pod, so its next turn is placed like a session never seen. Capacity is
`block_size * num_gpu_blocks` scraped from the engine, with a configured
fallback.

When a pod leaves the pool, `session-state-producer` clears its session
bindings (`Endpoint: ""`) while keeping their `ContextTokens` footprint, so
their next turn re-enters as new on a live pod.

Gate: a pod's room is `usableCapacityRatio * capacity` minus its working set.
Turns of admitted sessions always dispatch. A paused session's next turn
waits until its own pod has room again (strict origin affinity: a session
never moves, so its warm prefix stays warm; the exceptions are its pod
leaving the pool or being filtered out of the scheduling candidates).
This differs from the original ThunderAgent, which restores a paused session
onto any pod with room; here a paused session waits for its own pod for up to
`forceAdmitTimeout`. A new session is admitted onto a pod with room,
and holds until one fits it.
Among the sessions that fit, admitted goes before paused before new; a
session that fits no pod does not block the others, so smaller sessions can
take room a larger paused one waits for. Any queue's first request waiting past
`forceAdmitTimeout` is force-admitted. A picked session's room is
reserved until its request reaches `PreRequest`.

Headroom: an admitted session is counted at its current size and then grows
with its history every turn. At `usableCapacityRatio` `1.0` the ceiling is
the pod's whole KV capacity, so a pod filled by admission can later outgrow it,
and unless enough sessions are idle past `idleGracePeriod` to be paused, its
sessions evict each other's KV. Set the ratio below `1.0` to leave room for
that growth; how far below depends on how much sessions grow after admission.
A lower ratio also holds new and paused sessions sooner, so it trades
evictions for queue wait.

Idle sessions give up their room on demand, when a session is picked,
longest idle first. A paused or new session that does not fit, and an
admitted session's turn that pushes its pod over the ceiling, may take the
room of sessions idle past `idleGracePeriod`; a session that just finished a
turn keeps its room, so the pod can stay over the ceiling until one passes
`idleGracePeriod`. A new session prefers a pod it fits without pausing anyone. A
session that gives up its room is paused: it stops counting against the pod and its next turn must fit
again. Sessions with a turn queued in any queue or priority band
(`session-state-producer`'s `PendingRequests`) are never paused. Pausing happens only
when a session is picked; `session-state-producer` evicts sessions idle past
its `evictionTtlSeconds`. The producer emits `SessionEvent` notifications for
status and binding changes, but not for TTL eviction. `thunder-agent` consumes
them via `SessionEventSubscriber` to refresh its pause and reservation overlays
against the session's current state. An archived session loses its pause, and its next turn dispatches only
when its pod has room, like a paused session's.

Session retention: a session that never returns counts toward its pod's working
set until its room is reclaimed or the producer evicts it, `1h` after its last
activity by default. The producer has one retention setting for every plugin
that reads it. To drop such sessions sooner, configure the producer explicitly,
for example with a 10 minute TTL:

```yaml
- type: session-state-producer
  parameters:
    evictionTtlSeconds: 600
```

`thunder-agent` reads the `session-state-producer` instance that has the default
name. Leave `name` unset: with a custom name, configuration loading adds a
second instance with default parameters, and `thunder-agent` reads that one.

## Scorer

Referenced as a scorer in a scheduling profile, the plugin gives 1.0 to the
pod a session has reserved in `Pick` or is bound to in `session-state-producer`
and 0.0 to the other candidates. It returns no scores for requests with no
session id, for unbound sessions without a live reservation, for sessions
that hold no KV, and when the
target pod is not a candidate; the other scorers then place the request, and
`session-state-producer` binds the session to the picked pod in `PreRequest`.
Its category is `Affinity`.

It does the same job as `session-affinity-scorer` with the `session_id`
strategy, with one difference: the binding matches the KV accounting read from
`session-state-producer`, so a session stays on the pod whose KV the gate
counts for it. Do not configure both in one profile.

## Configuration

See `test/e2e/artifacts/config/thunderagent-config.yaml` for a sample
configuration. The config loader registers the plugin under its type name
`thunder-agent` when `name` is omitted, and synthesizes the default scheduling
profile, `max-score-picker`, and `single-profile-handler` automatically. All
parameters:

| Field | Default | Description |
|---|---|---|
| `fallbackCapacityTokens` | `4194304` | Per-pod KV capacity in tokens when `cache_config_info` is not scraped. Must be `> 0`. |
| `usableCapacityRatio` | `1.0` | Share of each pod's KV capacity available to sessions, in `(0, 1]`. To size it below `1.0` for session growth, see Headroom in [How it works](#how-it-works). |
| `idleGracePeriod` | `"30s"` | How long an idle session keeps its room against paused and new sessions (`"0s"` reclaims idle sessions immediately). Set it to about a typical tool-call duration: shorter pauses sessions about to return, longer holds admissions behind long tool calls. |
| `forceAdmitTimeout` | `"5m"` | Maximum queue wait before a request is admitted even when no pod has room (`"0s"` disables forced admission). Flow control's `defaultRequestTTL` defaults to `60s`, so set `defaultRequestTTL` above `forceAdmitTimeout` or to `"0s"` to avoid shedding held requests before forced admission. |

## Observability

Metrics (`llm_d_epp_thunder_agent_*`, all Alpha): `endpoint_working_set_tokens{endpoint}`
(compare it against the engine's KV utilization: a large working set over a
low utilization is the KV-thrashing signature),
`endpoint_capacity_tokens{endpoint}`, `sessions{state}`, `releases_total{class}`,
`delayed_dispatches_total{class}`, `pauses_total`, `resumes_total`,
`starvation_promotions_total`. To verify the gate engaged during a run,
`pauses_total` and `delayed_dispatches_total` must be greater than zero. Session counts
and each pod's working set and capacity are also available from the
`/debug/plugins/state` endpoint. Session ids never appear in metrics, state
dumps or logs.

## Limitations

- Session tracking and admission policy state are in-process; running multiple EPP replicas splits the
  accounting.
- Anonymous traffic (no session id) passes the gate untracked; pair the
  plugin with a general load scorer to place it.
- There is no explicit end-of-session signal: a finished session stays in
  the working set as an idle session until another session's turn reclaims
  its room or `session-state-producer` evicts it, so the working set gauge
  overestimates by recently ended sessions. An end-of-session marker is a
  candidate follow-up once clients can send one reliably.
- Prefill/decode disaggregation is not supported: every pod the flow
  controller reports enters one admission pool, so a new session can be reserved
  onto a prefill pod.
