# Active Request Scorer

**Type:** `active-request-scorer`

Scores pods based on the number of active requests being served per pod. It consumes request counts produced by the `inflight-load-producer`.

Pods at or below `idleThreshold` active requests receive the maximum score (`1.0`). Busier pods are scored proportionally in the range `[0, maxBusyScore]`, with the most-loaded pod scoring lowest.

**Parameters:**
- `idleThreshold` (int, optional, default: `0`): Request count at or below which a pod is considered idle and scores `1.0`.
- `maxBusyScore` (float, optional, default: `1.0`): Maximum score assigned when a pod is busy.
- `inFlightLoadProducerName` (string, optional, default: empty): Name of the `inflight-load-producer` instance to read `InFlightLoad` from. Empty reads the default producer.
- `requestTimeout` (duration string, optional): Deprecated and ignored. Accepted only for backward compatibility; request lifecycle is tracked by `inflight-load-producer`.

**Configuration Example:**
```yaml
plugins:
  - type: active-request-scorer
    name: active-tracker
    parameters:
      idleThreshold: 2
      maxBusyScore: 0.5
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: active-tracker
        weight: 5
```

## WebSocket sessions are not counted

The in-flight request lifecycle this scorer consumes ends when the ext_proc
stream closes. For a WebSocket upgrade that is right after routing — long
before the session ends — so a pool of long-lived WebSocket sessions looks
nearly idle to this scorer. Pools whose load is mostly WebSocket sessions
should prefer `endpoint-attribute-scorer` instances on the pod metrics
(`WaitingQueueSize`, `RunningRequestsSize`, `KVCacheUsagePercent`), which
observe the sessions' turns on the pods themselves.
