# Eviction Priority-Then-Time Ordering Plugin

**Type:** `priority-then-time-eviction-order-policy`

**Stability:** `Beta`

> [!NOTE]
> The Endpoint Picker enables this plugin automatically when both the `flowControl` feature gate and `flowControl.enableEviction: true` are set. You do not need to declare it under `plugins:`.

An eviction ordering policy that orders evictable in-flight requests in the eviction min-heap so lower-priority and more recently dispatched work is evicted first.

## What It Does

`EvictionQueue` uses `Less(a, b)` to maintain a min-heap where the top entry is the next eviction victim:

1. **Lowest priority first:** A request with a strictly lower priority value (`a.Priority < b.Priority`) is ordered ahead of higher-priority requests (for example, priority `-10` is evicted before `-2`).
2. **Newest dispatch time first (tie-breaker):** When two requests share the same priority, the one dispatched more recently (`a.DispatchTime.After(b.DispatchTime)`) is ordered first to minimize discarded KV-cache work.
3. **Equal keys:** When priority and dispatch time are equal, `Less` returns `false`, preserving a strict weak ordering for the heap.

Ordering lowest priority first is a load-bearing invariant: `EvictionQueue.PopIfBelow(priorityBound)` checks only the top of the heap and pops a victim only when its priority is strictly below `priorityBound`.

## Inputs Consumed

- **`EvictionItem.Priority`:** Populated from the request's resolved priority (`InferenceRequest.Objectives.Priority`).
- **`EvictionItem.DispatchTime`:** Timestamp recorded when `RequestEvictor.PreRequest` begins tracking the dispatched request.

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

- **Protects Sunk KV-Cache Work Over Recency Tail Latency:** Within the same priority band, newer sheddable requests are repeatedly evicted before older ones, which preserves work already invested on model servers at the expense of higher retry latency for newly dispatched sheddable requests.
- **No Token or Progress Accounting:** Tie-breaking approximates sunk compute from dispatch time and does not inspect prompt length or generated token counts.

## Related Documentation

- [Eviction Sheddable Filter Plugin](../filtering/README.md)
- [Flow Control Overview](../../../../../flowcontrol/README.md)
- [Plugins vs Builtins](../../../../../../../docs/plugins-vs-builtins.md)
