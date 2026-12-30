# Extending llm-d-router with a custom scorer

## Goal

This tutorial shows how to create a scorer and hook it into the llm-d-router.
It walks through an existing scorer, which prefers endpoints that are already
serving the requested LoRA adapter. The code is in the
[`loraaffinity`](https://github.com/llm-d/llm-d-router/tree/main/pkg/epp/framework/plugins/scheduling/scorer/loraaffinity)
package (registered as the `lora-affinity-scorer` plugin type).

If you have not written a plugin before, read the
[filter tutorial](create_new_filter.md) first.

## Introduction to scoring

A scheduling profile runs filters, then scorers, then a picker. Filters remove
endpoints. Scorers score the remaining endpoints, and the picker selects from the
combined scores.

Scorers implement the
[`scheduling.Scorer`](https://github.com/llm-d/llm-d-router/blob/main/pkg/epp/framework/interface/scheduling/plugins.go)
interface:

```go
type Scorer interface {
    plugin.Plugin
    Category() ScorerCategory
    Score(ctx context.Context, request *InferenceRequest, pods []Endpoint) map[Endpoint]float64
}
```

`Category()` describes the preference of the scorer:

- `scheduling.Affinity`: prefers endpoints with existing locality, such as
  kv-cache or session state
- `scheduling.Distribution`: prefers spreading requests evenly across endpoints
- `scheduling.Balance`: sits between the two

The profile treats the scores returned by `Score()` as follows (see
`runScorerPlugins` in
[`scheduler_profile.go`](https://github.com/llm-d/llm-d-router/blob/main/pkg/epp/scheduling/scheduler_profile.go)):

- 1 is the best score. A score above 1 counts as 1. A score below 0, or NaN,
  counts as 0.
- Each score is multiplied by the scorer's `weight` in the profile (1 when
  unset), and the weighted scores are summed per endpoint. The sum is not divided
  by the total weight.
- The picker chooses from the summed scores. `max-score-picker` rotates between
  endpoints whose sums are equal.
- An endpoint missing from the returned map gets 0 from this scorer. A score of 0
  does not exclude an endpoint.

Key the map with the `Endpoint` values passed to `Score()`, which are wrappers
around the candidates. Do not keep the slice or any `Endpoint` after `Score()`
returns, because the profile reuses the wrappers.

## Code walkthrough

The walkthrough follows
[`lora_affinity.go`](https://github.com/llm-d/llm-d-router/blob/main/pkg/epp/framework/plugins/scheduling/scorer/loraaffinity/lora_affinity.go),
with comments shortened and declarations reordered.

```go
package loraaffinity

import (
    "context"
    "encoding/json"

    fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
    fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
    "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/metrics"
)

const (
    LoraAffinityScorerType = "lora-affinity-scorer"
)

// compile-time type assertion
var (
    _ fwksched.Scorer          = &LoraAffinityScorer{}
    _ fwkplugin.ConsumerPlugin = &LoraAffinityScorer{}
)

// LoraAffinityScorer scores list of candidate pods based on Lora affinity and availability.
type LoraAffinityScorer struct {
    typedName fwkplugin.TypedName
}
```

`fwkplugin.ConsumerPlugin` declares the data the scorer reads.

### Factory function

The factory receives the instance name, a `*json.Decoder` over the plugin's
`parameters`, and a `plugin.Handle`. This scorer has no parameters:

```go
// LoraAffinityScorerFactory defines the factory function for LoraAffinityScorer.
func LoraAffinityScorerFactory(name string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
    return NewLoraAffinityScorer().WithName(name), nil
}

// NewLoraAffinityScorer initializes a new LoraAffinityScorer and returns its pointer.
func NewLoraAffinityScorer() *LoraAffinityScorer {
    return &LoraAffinityScorer{
        typedName: fwkplugin.TypedName{Type: LoraAffinityScorerType, Name: LoraAffinityScorerType},
    }
}

// WithName sets the name of the scorer.
func (s *LoraAffinityScorer) WithName(name string) *LoraAffinityScorer {
    s.typedName.Name = name
    return s
}
```

A scorer that takes parameters decodes them the way `SelectorFactory` does in the
filter tutorial.

### Interface methods

```go
// TypedName returns the type and name tuple of this plugin instance.
func (s *LoraAffinityScorer) TypedName() fwkplugin.TypedName {
    return s.typedName
}

// Category returns the preference the scorer applies when scoring candidate endpoints.
func (s *LoraAffinityScorer) Category() fwksched.ScorerCategory {
    return fwksched.Affinity
}

// Consumes declares that the scorer reads the active and waiting model sets
// published by the core-metrics-extractor.
func (s *LoraAffinityScorer) Consumes() fwkplugin.DataDependencies {
    return fwkplugin.DataDependencies{
        Required: map[fwkplugin.DataKey]any{
            fwkplugin.NewDataKey(metrics.ActiveModelsKey, metrics.MetricsExtractorType):  map[string]int{},
            fwkplugin.NewDataKey(metrics.WaitingModelsKey, metrics.MetricsExtractorType): map[string]int{},
        },
    }
}
```

`Score()` looks up the requested model in each endpoint's metrics:

```go
func (s *LoraAffinityScorer) Score(_ context.Context, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) map[fwksched.Endpoint]float64 {
    scores := make(map[fwksched.Endpoint]float64, len(endpoints))

    for _, endpoint := range endpoints {
        m := endpoint.GetMetrics()
        _, active := m.ActiveModels[request.TargetModel]
        _, waiting := m.WaitingModels[request.TargetModel]

        // Count each adapter once across both sets.
        unionCount := len(m.ActiveModels)
        for k := range m.WaitingModels {
            if _, ok := m.ActiveModels[k]; !ok {
                unionCount++
            }
        }

        // 0 means the model server has not reported its capacity yet. Scoring
        // that as full would keep requests away, so it would never report.
        hasCapacity := m.MaxActiveModels == 0 || unionCount < m.MaxActiveModels

        switch {
        case active:
            scores[endpoint] = 1.0
        case hasCapacity:
            scores[endpoint] = 0.8
        case waiting:
            scores[endpoint] = 0.6
        default:
            scores[endpoint] = 0.0
        }
    }

    return scores
}
```

Decide what your scorer returns for an endpoint that has not reported the data
yet. This one treats unknown capacity as free.

Current vLLM reports a waiting adapter as active too, so its endpoints score `1.0`
for that adapter. The `0.6` tier applies to backends that report the two sets
separately, such as the simulator.

### Declaring the data a scorer reads

The `metrics-data-source` plugin scrapes each model server, and the
`core-metrics-extractor` plugin turns the scrape into endpoint metrics. `Score()`
reads the stored metrics. When a scrape has no LoRA metric, the adapter sets from
an earlier scrape stay in place. Both plugins are configured by default,
unless the `dataLayer` section sets `injectDefaults: false` or already has a
`metrics-data-source` or `multicluster-metrics-data-source` (see
`ensureDataLayer` in
[`defaults.go`](https://github.com/llm-d/llm-d-router/blob/main/pkg/epp/config/loader/defaults.go)).

`Consumes()` lists data keys as `Required` or `Optional`. Each map value shows
the Go type the scorer expects. Startup fails if the producer declares a different
type. A `nil` value skips that check.

- When no configured plugin produces a `Required` key, the EPP creates the
  default producer registered for it. Startup fails if there is none.
- A missing `Optional` key only logs a warning, so the scorer must handle the
  missing value.
- During `Score()`, `endpoint.Get` returns a value only for a key the plugin
  declares in `Consumes()` or `Produces()`.

This scorer reads typed fields of `endpoint.GetMetrics()` rather than calling
`endpoint.Get`. It declares the keys so that the dependency on the extractor is
checked at startup.

## Testing the scorer

A scorer can be tested without a running EPP. Build endpoints with
`fwksched.NewEndpoint` and check the returned scores. These endpoints are not
wrapped, so such a test does not catch a `Get` of an undeclared key. The scorer's
own tests are in
[`lora_affinity_test.go`](https://github.com/llm-d/llm-d-router/blob/main/pkg/epp/framework/plugins/scheduling/scorer/loraaffinity/lora_affinity_test.go).
A shorter table test looks like this:

```go
package loraaffinity

import (
    "testing"

    "github.com/stretchr/testify/assert"

    fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
    fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

func TestLoraAffinityScorerTiers(t *testing.T) {
    tests := []struct {
        name    string
        metrics fwkdl.Metrics
        want    float64
    }{
        {
            name:    "active",
            metrics: fwkdl.Metrics{ActiveModels: map[string]int{"a": 1}, MaxActiveModels: 1},
            want:    1.0,
        },
        {
            name:    "free_slot",
            metrics: fwkdl.Metrics{ActiveModels: map[string]int{"b": 1}, MaxActiveModels: 2},
            want:    0.8,
        },
        {
            name: "adapter_active_and_waiting",
            metrics: fwkdl.Metrics{
                ActiveModels:    map[string]int{"b": 1},
                WaitingModels:   map[string]int{"b": 1},
                MaxActiveModels: 2,
            },
            want: 0.8,
        },
        {
            name:    "capacity_unknown",
            metrics: fwkdl.Metrics{},
            want:    0.8,
        },
        {
            name: "waiting_with_free_slot",
            metrics: fwkdl.Metrics{
                ActiveModels:    map[string]int{"b": 1},
                WaitingModels:   map[string]int{"a": 1},
                MaxActiveModels: 3,
            },
            want: 0.8,
        },
        {
            name: "waiting_and_full",
            metrics: fwkdl.Metrics{
                ActiveModels:    map[string]int{"b": 1},
                WaitingModels:   map[string]int{"a": 1},
                MaxActiveModels: 2,
            },
            want: 0.6,
        },
        {
            name:    "full",
            metrics: fwkdl.Metrics{ActiveModels: map[string]int{"b": 1}, MaxActiveModels: 1},
            want:    0.0,
        },
    }

    scorer := NewLoraAffinityScorer()
    for _, tt := range tests {
        t.Run(tt.name, func(t *testing.T) {
            endpoint := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, &tt.metrics, nil)
            scores := scorer.Score(t.Context(), &fwksched.InferenceRequest{TargetModel: "a"}, []fwksched.Endpoint{endpoint})

            got, ok := scores[endpoint]
            assert.True(t, ok, "endpoint should be scored")
            assert.InDelta(t, tt.want, got, 1e-9)
        })
    }
}
```

Check that the endpoint is in the map, because a missing key also reads as 0.

## Hooking the scorer into the scheduling flow

### 1. Register the factory

Add an import and a `fwkplugin.Register` call in `registerInTreePlugins` (called
by `engine.RegisterInTreePlugins`) in
[`pkg/epp/engine/plugins.go`](https://github.com/llm-d/llm-d-router/blob/main/pkg/epp/engine/plugins.go).
This is the registration of the example scorer:

```go
fwkplugin.Register(loraaffinity.LoraAffinityScorerType, fwkplugin.StabilityBeta, loraaffinity.LoraAffinityScorerFactory)
```

Register new plugins with `fwkplugin.StabilityAlpha` unless you intend to enable
them by default. The EPP refuses to start with an Alpha plugin in its
configuration unless it runs with `--allow-experimental-plugins` (see
[plugin stability levels](../pkg/epp/framework/plugins/README.md)).

A scorer kept outside this repository is registered from your own `main` package
instead (see
[Registering out-of-tree plugins](plugins-vs-builtins.md#registering-out-of-tree-plugins)).

To run an in-tree scorer in a cluster, build an EPP image with
`make image-build-epp IMAGE_REGISTRY=<your-registry> EPP_TAG=<tag>`, push it with
`make image-push-epp` and the same variables, and point your deployment at it.

### 2. Reference the plugin in the EndpointPickerConfig

Declare the plugin in the `plugins` section, then reference it by name in a
`schedulingProfiles` entry:

```yaml
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: endpoint-health-filter
- type: lora-affinity-scorer
  name: lora-affinity
- type: active-request-scorer
  name: active-requests
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: endpoint-health-filter
  - pluginRef: lora-affinity
    weight: 2
  - pluginRef: active-requests
    weight: 1
```

An endpoint's total is `2 * lora-affinity + 1 * active-requests`, so it ranges
from 0 to 3. The profile lists no picker, so the EPP adds a `max-score-picker`.
The `endpoint-health-filter` is part of the built-in configuration, and a
configuration file has it only when the file lists it.

## Next steps

If you have an idea for a new `Scorer` (or other) plugin, please open an
[issue](https://github.com/llm-d/llm-d-router/issues/new/choose) describing your
use case and requirements.
