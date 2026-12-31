# Eviction Sheddable Filter Plugin

**Type:** `sheddable-eviction-filter`

**Stability:** `Beta`

> [!NOTE]
> The Endpoint Picker enables this plugin automatically when both the `flowControl` feature gate and `flowControl.enableEviction: true` are set. You do not need to declare it under `plugins:`.

An eviction filter policy that limits the in-flight eviction queue to sheddable requests. A request is sheddable when its priority is negative (`priority < 0`), matching the repository-wide convention in `pkg/epp/util/request.IsSheddable`.

## What It Does

When a request is dispatched to a model-serving endpoint, `RequestEvictor` tracks it in flight and calls `Accept` on the eviction filter:

- **Sheddable (`priority < 0`):** Accepted into the in-flight eviction heap. When higher-priority requests wait in a saturated pool, `RequestEvictor` can terminate the request's stream to reclaim capacity.
- **Protected (`priority >= 0`):** Still tracked in the set of in-flight requests for accounting, but excluded from the eviction heap so it is never selected for eviction.

## Inputs Consumed

- **`EvictionItem.Priority`:** Populated from the request's resolved priority (`InferenceRequest.Objectives.Priority`).

## Configuration

This policy takes no parameters. Any non-empty `parameters:` block is rejected at load time.

Enable in-flight eviction in `EndpointPickerConfig`:

```yaml
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
featureGates:
- flowControl
flowControl:
  enableEviction: true
  priorityBands:
  - priority: 0
  - priority: -10
```

See the complete runnable example in [flow-control-eviction-epp-config.yaml](../../../../../../../test/e2e/artifacts/config/flow-control-eviction-epp-config.yaml).

## Trade-offs

- **Negative Priorities Required for Preemption:** Traffic with priority `0` or higher is never evicted, even under sustained overload. Operators must assign negative priorities to batch or best-effort workloads that may be preempted.
- **Priority-Only Eligibility:** Eligibility depends solely on priority and ignores request age, token count, or streaming progress.

## Related Documentation

- [Eviction Priority-Then-Time Ordering Plugin](../ordering/README.md)
- [Flow Control Overview](../../../../../flowcontrol/README.md)
- [Plugins vs Builtins](../../../../../../../docs/plugins-vs-builtins.md)
