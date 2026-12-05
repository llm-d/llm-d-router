# Completion Rate Producer

Counts the requests routed by the EPP that finish on each endpoint and publishes the rate as the endpoint's `CompletionRate` attribute (`CompletionRateDataKey`).

## Consumers

- `prefix-cache-affinity-filter`: divides an endpoint's queued requests by `CompletionsPerSecond` for the queue wait in its `full` TTFT estimate. The EPP creates this producer when such a filter is configured and no `completion-rate-producer` is.

## Behavior

- **Completion Rate**: `CompletionsPerSecond` is the number of requests that finished on the endpoint over the last 30 s, divided by 30, or over the last 120 s, divided by 120, when the last 30 s hold fewer than 5. The endpoint chosen by the prefill profile finishes its part of a request at `StartOfStream`; every other endpoint at `EndOfStream`, which also runs when the stream ends early (client disconnect or error). An endpoint is counted once per request; one chosen by both the prefill profile and another profile is counted at `EndOfStream`. A request on a route that skips response processing (for example `/v1/messages/count_tokens`) is not counted, since the EPP closes its stream at dispatch and does not see it finish. Completions are counted only for endpoints the producer has registered, so a completion that arrives after an endpoint is deleted is dropped.
- **Cross-Replica State**: With a cross-replica syncer, `CompletionsPerSecond` is summed across EPP replicas. Without it, each replica sees only its own completions, so its rate is lower than the endpoint's total.

## Configuration

| Parameter | Type | Default | Description |
|---|---|---|---|
| `syncCrossReplicaState` | `bool` | `true` | Sum the rate across EPP replicas when a cross-replica syncer is configured; `false` keeps it local to the replica. |

```yaml
plugins:
  - type: completion-rate-producer
```
