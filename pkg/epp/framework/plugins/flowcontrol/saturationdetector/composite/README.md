# Max Saturation Detector Plugin

**Type:** `max-saturation-detector`

Composite saturation detection that combines the signals of other saturation detector plugins.

## What it does

The plugin implements the `SaturationDetector` interface by delegating to a configured list of child detectors and reporting the maximum of their values. Flow control then gates dispatch on whichever load signal is the most constrained, for example in-flight concurrency (`concurrency-detector`) and scraped queue depth (`utilization-detector`) evaluated together.

Each child's signal is also exported through the `flow_control_detector_saturation` gauge, labeled by the detector reference name and the pipeline stage (`prefill` or `decode`), so operators can tell which signal is driving `flow_control_pool_saturation` in each stage.

The plugin also implements `DispatchReservationTracker` and forwards each dispatch reservation and release to every child that tracks reservations. Flow control finds the tracker on the configured detector, so forwarding keeps `concurrency-detector` and `utilization-detector` children counting dispatched requests. Forwarding ignores `stages`: the destination is unknown at dispatch, so every tracking child counts the reservation until it is released. It forwards the peer demand view to every child that reads it in the same way. The composite qualifies for flow control's [burst drain](../../../../../flowcontrol/README.md#burst-drain) only when every child does.

The composite implements `MetricsStalenessReporter` with the largest `metricsStalenessThreshold` of its children. The wait between a confirmed eviction and the next eviction decision covers that threshold.

When at least one child implements `EndpointCapacityReporter` (a `concurrency-detector`, or a nested `max-saturation-detector` with such a child), the composite implements it as well. Flow control then exports the `flow_control_pool_capacity_requests` and `flow_control_pool_capacity_tokens` gauges from it and uses the request total for the queue capacity limits left unset. For each unit, the composite reports the breakdown of the reporting child with the smallest nonzero total, the first listed on a tie. A child whose total is zero does not bound the unit. `stages` does not apply, because flow control samples capacity for the whole pool. A composite without a reporting child reports no capacity, and the unset limits keep their static defaults.

Beyond these interfaces:

- It does not implement the scheduling `Filter` extension point. The config loader auto-injects a gating detector into scheduling profiles only when it implements `Filter`, so per-endpoint filtering stays with the child detectors, which are listed in profiles explicitly.
- It does not declare data dependencies of its own. The children are configured plugins, so the framework validates their data dependencies directly. `ChildDetectors` returns those children so a caller that scopes endpoint attributes can forward each child's declarations.

## Configuration

The plugin accepts JSON parameters decoding to the following fields:

- `detectors` (`[]string`): Names of the child saturation detector plugins to combine. Each entry must reference a plugin that implements `SaturationDetector`. The config loader instantiates the referenced plugins before the composite, so their position in the plugins list does not matter. Missing, duplicate, or wrong-type references are rejected at startup. At least one entry is required.
- `stages` (`map[string][]string`, optional): Restricts children to pipeline stages (`prefill`, `decode`), keyed by the child's entry in `detectors`. A child without an entry is evaluated for every stage. When flow control evaluates a stage, children scoped to other stages are skipped, and a stage with no child in scope reports 0, so it does not gate dispatch. Every child is evaluated when the endpoints are not partitioned by stage. Entries that are not listed in `detectors`, name no stage, or name an unsupported stage are rejected at startup. Stage scoping applies to pool-level `Saturation` only. Per-endpoint `Filter` behavior is unchanged wherever the child is listed in scheduling profiles
- `requiredStages` (`[]string`, optional): Stages (`prefill`, `decode`) the pool cannot serve requests without. Flow control skips a stage that has no endpoints and keeps dispatching to the rest of the pool. While a listed stage has no endpoints and the pool has others, flow control handles the pool as one with no endpoints: dispatch is gated, queued requests wait on `noEndpointRequestTTL`, and a request shed in that state returns 503. A pool that is not split by role has no prefill endpoints, so `prefill` must not be listed there. A child `max-saturation-detector` contributes the stages it lists. An unsupported stage is rejected at startup.

## Example

```yaml
plugins:
- name: pool-concurrency
  type: concurrency-detector
  parameters:
    maxConcurrency: 32
- name: pool-queue
  type: utilization-detector
  parameters:
    queueDepthThreshold: 5
    kvCacheUtilThreshold: 1.0
- name: pool-saturation
  type: max-saturation-detector
  parameters:
    detectors: [pool-concurrency, pool-queue]
flowControl:
  saturationDetector:
    pluginRef: pool-saturation
```

A complete P/D configuration using this plugin is in [`test/e2e/artifacts/config/pd-hybrid-saturation-epp-config.yaml`](../../../../../../../test/e2e/artifacts/config/pd-hybrid-saturation-epp-config.yaml).
