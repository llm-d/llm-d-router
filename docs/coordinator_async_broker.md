# Async Broker Step

The async-broker step bridges the coordinator to the [llm-d-async](https://github.com/llm-d/llm-d-async) broker, giving standard OpenAI clients access to request-level queueing through the gateway they already use. Clients opt in per request with a mode header, and requests without the header pass through the step untouched.

The step is optional and must run first in the pipeline when enabled. Queued requests re-enter the same pipeline on dispatch, so they stay eligible for everything the coordinator does for synchronous requests.

## Request modes

| Mode | Behavior | For |
| :---- | :---- | :---- |
| No header | Untouched, the normal request path | default behavior, AP dispatch re-entry |
| `x-llm-d-async-mode: passthrough` | Forwarded live with quota classification and objective and fairness stamping | live traffic tied to async tenant quota and priority |
| `x-llm-d-async-mode: enqueue` | Written to the broker queue, answers 202 plus id, result collected later by id | batch, deferred work |
| `x-llm-d-async-mode: wait` | Written to the broker queue, connection held until the result lands | request and response semantics over the queue |

## Request contract

Everything is communicated through headers on a standard OpenAI request, and payloads are not parsed. The step resolves the tenant from a header, classifies the request reserved or overflow against Redis quota counters using the same key scheme as the AP's redis-quota gate (one quota account per tenant across all modes when both sides use the same attribute), and expresses priority as InferenceObjective names the EPP understands. Objective and fairness headers are always stamped server side, so clients cannot self-assign priority.

```
POST http://gateway:8081/v1/chat/completions
Content-Type: application/json
x-llm-d-tenant: premium                    # tenant (quota account, fairness id)
x-llm-d-async-mode: wait                    # passthrough | enqueue | wait
X-Request-Id: job-4217             # optional, enables retry and fetch by id
x-llm-d-request-timeout-seconds: 30      # optional deadline

{"model": "Qwen/Qwen3-0.6B", "messages": [{"role": "user", "content": "Summarize this."}]}
```

An id names one logical request. Re-submitting an id reattaches to the live request or its stored result instead of running a second copy (reviving it if it was cancelled in-queue), so a retry with a different body gets the original body's response (don't do this). A retry runs fresh once neither a live request nor its result remains, or after a cancelled request has been dropped.

**Enqueue** returns immediately and the completion is collected later by id:

```
HTTP/1.1 202 Accepted
{"id": "job-4217", "status": "pending"}

GET http://gateway:8081/v1/requests/job-4217
x-llm-d-tenant: premium                    # must match the enqueueing tenant

HTTP/1.1 200 OK                    # the model's response, upstream status mirrored
{"id": "chatcmpl-...", "object": "chat.completion", "choices": [...]}

# still queued or executing:  202 {"id": "job-4217", "status": "pending"}
# wrong tenant, expired TTL, or deleted:  410 Gone
# cancelled while queued:  499 once the AP drops it, until the result TTL expires
```

If the client disconnects before the 202, the step cancels the request pre-dispatch, including when `X-Request-Id` was supplied. A client holding its id recovers by re-submitting the POST, since fetching by id returns 499 once the AP drops the request.

After a successful fetch delivery the result's TTL is shrunk to a grace window (`fetch_grace_seconds`), so a client that lost the response can re-fetch while unfetched results do not linger past the grace period.

**Wait** returns the model's response on the original connection with the upstream status mirrored, exactly as if the model server had answered directly. Delivery shrinks the result's TTL to the same grace window as a fetch, never below 5s, so other waiters attached to the same id and lost-response retries read the same result. An error result is kept for only 5s from its first wait delivery, so a client retrying by id is enqueued again after that. Wake-up is a Redis keyspace notification on the result key, with a polling fallback when notifications are unavailable. The hold runs to the request deadline and answers 504 there, or ends early at `wait_cap_seconds` with the 202 response, leaving the request fetchable. If the client disconnects, the step cancels the request pre-dispatch. A retry that reattached to a live request does not cancel it on disconnect.

**Passthrough** classifies and stamps, then lets the pipeline continue, so streaming and upstream errors behave exactly as they do without the step.

## Endpoints

The step registers two routes on the coordinator listener:

- `GET /v1/requests/{id}` fetches a queued result, tenant scoped and non-destructive
- `DELETE /v1/requests/{id}` cancels a still queued request and reclaims its result. A request already dispatched runs to completion, and its result then sits out the mailbox TTL

## Broker state

On a queue named `foo`, step traffic and raw producer traffic share one sorted set and are indistinguishable to the AP's gates, lanes, and dispatch. Each message carries its own result destination in its envelope:

```
foo                        request queue: shared, popped destructively in deadline order
foo-results                belt: raw producers' results, drained by their collector
results:req:acme:job-4217  mailbox: one step result, read in place, expires via TTL
request-active:acme:job-4217  in-flight marker: present means fetch answers pending
```

A mailbox is the same list structure as a belt, holding exactly one result under a key named by (tenant, id). The in-flight marker holds a random per-request token, and cleanup is a compare-and-delete on that token, so a stale replica finishing an old request cannot clobber newer state.

## The AP side

The AP protocol is unchanged. Dispatches carry no mode header, so they re-enter the coordinator as ordinary requests and get phased to the EPP like any synchronous call.

A request keeps one client-visible id for its whole life: the validated `x-request-id` (or a minted UUID) is the fetch id and names the mailbox. The envelope id is that id prefixed with the tenant, so every AP-side key derived from it (the in-flight marker and the cancellation key) is tenant scoped, and one tenant's id choices cannot collide with another's. The dispatch call itself carries no `x-request-id`, so that hop logs under a fresh UUID in the coordinator, and `traceparent` on the envelope metadata is the join key between the two. Results are written to the message's mailbox with the configured TTL, and the list push fires the keyspace notification that completes any held wait. The step depends on three AP-side features from llm-d-async (result TTLs on queue config, per-lane objective and fairness stamping, and DEADLINE_EXCEEDED classification for deadline-aborted sends), see [llm-d-async#394](https://github.com/llm-d/llm-d-async/pull/394).

## Configuration

To enable the step, add this block as the first entry under `steps:` in the coordinator's pipeline config, and point `redis_url` at the Redis your async processor uses.

```yaml
- type: async-broker
  params:
    redis_url: "redis://redis:6379"
    routes:
      - model: "my-model"
        queue: "team-a-queue"
        tier: "interactive"
    objectives:
      interactive:
        reserved: "interactive-reserved"
        overflow: "interactive-overflow"
    quota:
      limits:
        team-a: 8
```

| Param | Default | Description |
| :---- | :---- | :---- |
| `redis_url` | required | the Redis holding the async processor's queues |
| `mode_header` | `x-llm-d-async-mode` | selects the serving mode per request |
| `tenant_header` | `x-llm-d-tenant` | resolves the tenant (quota account, fairness id) |
| `timeout_header` | `x-llm-d-request-timeout-seconds` | per-request deadline for queued modes |
| `routes` | none | selects queue and tier per (model, tenant), first match wins, empty fields match anything |
| `default_queue` | `request-sortedset` | queue for requests matching no route |
| `objectives` | none | InferenceObjective names stamped per tier, selected by quota classification |
| `quota` | prefix `quota:`, attribute `userid`, window 300s | reserved concurrency limits per tenant, counters shared with the AP's redis-quota gate; set `window_seconds` to match the gate's `window` (the gate defaults to `1m`). Tenants without an entry are always classified reserved |
| `timeouts` | wait 60s, enqueue 1h | deadline bounds per queued mode. `max_seconds` caps client requested deadlines |
| `wait_cap_seconds` | none | bounds held wait connections, ending the hold with the 202 response |
| `fetch_grace_seconds` | 60 | mailbox TTL applied after a delivered fetch or wait. Zero deletes the result on a delivered fetch; a wait delivery keeps it for 5s |
| `wakeup_mode` | `auto` | `notify`, `poll`, or `auto` which probes for keyspace notification support |
| `forward_headers` | SLO headers | allowlisted client headers forwarded on queued messages. The mode, objective, and fairness headers are rejected here |
| `eval_queue` | `eval:primary` (when mirroring) | durable evaluation queue name storing primary requests and responses keyed by `<tenant>:<request_id>` |
| `eval_transport` | `{ type: redis }` (when mirroring) | evaluation queue transport (`type`: `redis` or `valkey`, plus transport-specific `params`). Built-in `redis`/`valkey` transport reuses `redis_url` by default (or accepts `params.redis_url`, `params.redis_mode`, `params.redis_addrs`, `params.redis_master_name` for a dedicated instance), bounds retained entries with `params.max_entries` (default `10000`, `0` disables), and optionally applies `params.ttl_seconds` |
| `redis_mode` | `standalone` | Redis/Valkey topology (`standalone`, `cluster`, or `sentinel`). Native `valkey://` and `valkeys://` URLs are supported alongside `redis://` and `rediss://`. In `cluster` mode, `wakeup_mode: auto` uses polling and `wakeup_mode: notify` is rejected |
| `redis_addrs` | none | additional cluster seed nodes or sentinel addresses beyond the host in `redis_url` (valid with `redis_mode: cluster` or `sentinel`) |
| `redis_master_name` | none | Sentinel master name (required when `redis_mode: sentinel`) |
| `mirroring_config` | none | list of asynchronous shadow mirror targets (`redis_url`, `redis_mode`, `redis_addrs`, `redis_master_name`, `models`, `routes`, `headers`, `traffic_fraction`, `timeout_seconds`, `eval_queue`, `result_queue`) |

### Shadow traffic mirroring (`mirroring_config`)

When `mirroring_config` is configured on `async-broker`, opted-in requests (`passthrough`, `enqueue`, `wait`) are matched against each mirror target's optional `models` filter (empty matches all models; set `models` to run independent A/B pairs for different current models behind one coordinator), sampled independently according to `traffic_fraction` (default `1.0`), and mirrored asynchronously off the client request path to each target's shadow `llm-d-async` Redis instance (`redis_url`). Streaming `passthrough` requests (`stream: true`) skip mirroring. To keep clients unaware of mirroring, configure the Gateway `HTTPRoute` with a `RequestHeaderModifier` filter to stamp `x-llm-d-async-mode` (e.g. `passthrough`) on incoming requests.

- Each mirror target must use a distinct Redis database from the primary `redis_url` (and from other mirrors) because primary and shadow envelopes share the same `<tenant>:<request_id>` envelope ID.
- Mirrored messages carry each target's `headers` (for example `x-llm-d-pool: shadow` for Gateway `HTTPRoute` selection and `x-llm-d-model-name-rewrite` for candidate model rewriting) and preserve the client/coordinator `x-request-id` across pools. Mirrored copies default to a `3600s` deadline (`timeout_seconds`) so shadow pools scaled to zero have time to scale up.
- Primary responses are returned to the client without exposing shadow execution or blocking on shadow completion or evaluation writes.
- Primary responses are copied and shadow responses are popped (claimed via `ReceiveResult` and acked) into the configured `eval_transport` (default `redis`, storing bounded hashes `eval_queue` / `mirroring_config[i].eval_queue` keyed by `<tenant>:<request_id>` plus companion ready lists). Primary records store the request body (`request_payload`, capped at 1 MiB across all modes; in `enqueue` mode and on `wait_cap_seconds` fallback, temporary prompt keys are deleted on completion, cancellation, or expiry) and the primary response (`payload`; `passthrough` responses above 1 MiB skip eval recording). Shadow records store the shadow response (`payload`) and `target_model` (reflecting `x-llm-d-model-name-rewrite` when set on the shadow target); evaluators join primary and shadow records by `<tenant>:<request_id>`.
- **Consuming evaluation queues**: Downstream evaluators should consume each queue in FIFO order by calling `RPOP <ready_list>` to obtain a `<tenant>:<request_id>` entry key, `HGET <eval_queue> <tenant>:<request_id>` to read the JSON `EvalRecord`, and `HDEL <eval_queue> <tenant>:<request_id>` once processed. The ready list key is `<eval_queue>:ready` in standalone/sentinel mode (and in cluster mode when `<eval_queue>` already contains a `{...}` hash tag), or `{<eval_queue>}:ready` in cluster mode when `<eval_queue>` has no hash tag. Primary and shadow records for the same request share the exact `<tenant>:<request_id>` key across `eval_queue` and each mirror's `eval_queue`. Note that `max_entries` only evicts unread hash fields whose IDs are still in the ready list, so consumers must `HDEL` processed records to avoid unbounded hash growth under `noeviction` (evictions of unread records are tracked by `llm_d_coordinator_mirror_eval_evicted_total`).

All params and their defaults are documented in `pkg/coordinator/steps/asyncbroker/config.go`, and a commented example lives in `config/coordinator/coordinator.yaml`.

## Timeouts and TTLs

| Clock | Runs from → until | Default | Where / Key | When it fires |
| :---- | :---- | :---- | :---- | :---- |
| Wait deadline | request accepted → result written to Redis | 60s | step param `timeouts.wait.default_seconds`, `x-llm-d-request-timeout-seconds` per request | hold answers 504 DEADLINE_EXCEEDED |
| Enqueue deadline | request accepted (202) → result written to Redis | 1h | step param `timeouts.enqueue.default_seconds`, `x-llm-d-request-timeout-seconds` per request | fetch returns 504 DEADLINE_EXCEEDED |
| Deadline clamp | applied once at admission, not a running clock | wait 1h, enqueue none | step param `timeouts.<mode>.max_seconds` | silently caps the requested deadline |
| Wait hold cap | request accepted → result written to Redis or deadline | none | step param `wait_cap_seconds` | hold ends with 202 pending, still fetchable by id |
| Per-dispatch attempt | AP worker sends the request → full response read back | 5m | AP flag `--request-timeout` | 504 DEADLINE_EXCEEDED, not retried |
| Result TTL | result written to Redis → first delivery, expiry, or DELETE | none | AP queue config `result_ttl_seconds` | result deleted + fetch returns 410 Gone |
| Post-delivery grace | first delivered fetch or wait → grace expiry or DELETE | 60s | step param `fetch_grace_seconds` | result deleted + fetch returns 410 Gone |

The three lifecycle clocks hand off without overlap: the deadline ends where the result TTL begins (result written), and the result TTL ends where the grace begins (first delivered fetch or wait). Each later delivery restarts the grace, except a wait delivery of an error, and DELETE reclaims the result immediately. Raw producers supply a deadline per message, and their results go to the shared belt, which is drained destructively, so the TTL and grace rows do not apply there.

## Deployment notes

- The gateway must route `GET/DELETE /v1/requests/*` to the coordinator. Stock llm-d routing forwards only the inference paths, so these need adding to the coordinator's HTTPRoute.
- The tenant header is trusted as asserted, the same as everywhere else on the llm-d serving path. Request id is the only secret protecting a stored result, so clients that need an unguessable handle should omit `X-Request-Id` and use the minted UUID.
- Set `result_ttl_seconds` on every AP queue the step feeds, or unfetched results never expire.
- Redis needs keyspace notifications enabled for the wait wake-up (`notify-keyspace-events Kl`). The step detects their absence and falls back to polling.
- `redis_mode` supports `standalone` (default), `cluster`, and `sentinel` across Redis (`redis://`, `rediss://`) and Valkey (`valkey://`, `valkeys://`). In `cluster` mode, `wakeup_mode: auto` uses polling, `wakeup_mode: notify` is rejected, and companion keys (`{<eval_queue>}:ready`, `quota-call:{<counter>}:<token>`) add a hash tag when the base key does not already contain one.
- Set `maxmemory` together with `maxmemory-policy noeviction` on that Redis, with headroom below the container's memory limit. An evicted marker, counter, or mailbox silently corrupts request state, while `noeviction` turns overflow into write errors the step reports.
- A restricted Redis user needs `@scripting` and `@pubsub`. The `wakeup_mode: auto` probe also reads CONFIG, and setting `notify` explicitly avoids it.
- Each reserved passthrough classification and each release also writes a `quota-call:<counter key>:<token>` guard (or `quota-call:{<counter key>}:<token>` in Redis Cluster mode when `<counter key>` has no `{...}` hash tag) that expires after 2 minutes. These keys sit outside the quota `prefix`, so a Redis ACL scoped by key pattern must allow `~quota-call:*` rather than `~quota-call:<prefix>*`.
- Wait mode holds one gateway to coordinator connection per waiting client, so the gateway's circuit breaker limits on the coordinator cluster must be sized for held connections, not request rate. Envoy defaults are far too low.
- `preserve_external_request_id` should be set on the gateway so client supplied request ids survive the hop for retry and fetch by id.
- Delivery is at most once at any replica count. A message popped by an AP that then crashes is lost, and the client holds a pending id until its deadline expires. Delivery guarantees beyond this belong to client retries by id.
