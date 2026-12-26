# Extending llm-d-router with a custom scorer

## Goal

This tutorial outlines the steps needed for creating and hooking a new scorer
 for the llm-d-router.

The tutorial walks through an existing scorer, which prefers inference serving
 endpoints with a short waiting queue. All relevant code is contained in the
 [`queuedepth`](https://github.com/llm-d/llm-d-router/tree/main/pkg/epp/framework/plugins/scheduling/scorer/queuedepth) package
 (registered as the `queue-scorer` plugin type).

If you have not written a plugin before, read the
 [filter tutorial](create_new_filter.md) first. It covers the plugin basics
 (the `plugin.Plugin` interface, factory functions and registration) that this
 tutorial only summarizes.

## Introduction to scoring

A scheduling profile runs its plugins in order: filters, then scorers, then a
 picker. Filters remove endpoints from the candidate list. Scorers do not remove
 anything. Each scorer scores the remaining endpoints, the profile combines
 those scores, and the picker selects the target endpoint(s) from the
 result.

Scorers implement the [`scheduling.Scorer`](https://github.com/llm-d/llm-d-router/blob/main/pkg/epp/framework/interface/scheduling/plugins.go) interface:

```go
type Scorer interface {
    plugin.Plugin
    Category() ScorerCategory
    Score(ctx context.Context, request *InferenceRequest, pods []Endpoint) map[Endpoint]float64
}
```

`Category()` returns one of three `scheduling.ScorerCategory` values, which
 describe the preference the scorer applies:
- `scheduling.Affinity`: prefers endpoints with existing locality, such as
 kv-cache or session state, so it tends to pick the same endpoints again
- `scheduling.Distribution`: prefers spreading requests evenly across endpoints
 to avoid hotspots
- `scheduling.Balance`: sits between Affinity and Distribution

The category describes the scorer. It does not change how the profile combines
 scores.

`Score()` returns a map from endpoint to score. The profile treats the score as
 follows (see `runScorerPlugins` in
 [`scheduler_profile.go`](https://github.com/llm-d/llm-d-router/blob/main/pkg/epp/scheduling/scheduler_profile.go)):
- Scores should be in the range [0,1], where 1 is the best. A score above 1 is
 treated as 1, and a score below 0 is treated as 0. NaN is not clamped and
 breaks the ranking, so guard any division that can produce it.
- Each score is multiplied by the scorer's `weight` from the scheduling profile
 (1 when the profile sets none), and the weighted scores of all scorers are
 summed per endpoint. The sum is not normalized by the total weight.
- An endpoint missing from the returned map gets no contribution from that
 scorer, the same as a score of 0.
- Key the map with the `Endpoint` values passed to `Score()`. The profile passes
 the scorer scoped wrappers of the candidates, so do not build new endpoint
 values or type-assert to a concrete endpoint type.
- Do not keep the `pods` slice or any `Endpoint` after `Score()` returns. The
 profile reuses the wrappers, so a kept value can later refer to a different
 endpoint. To remember an endpoint, store
 `endpoint.GetMetadata().GetNamespacedName()`.
- A score of 0 does not exclude an endpoint. It stays a candidate, and the
 picker can still select it.

The picker receives the summed scores. When a profile lists no picker, the
 loader adds the first `max-score-picker` declared in `plugins`, else the first
 declared picker, else a default `max-score-picker`. The `max-score-picker`
 picks the highest-scoring endpoint(s) and rotates between endpoints that tie on
 score.

## Code walkthrough

The walkthrough references [`queue.go`](https://github.com/llm-d/llm-d-router/blob/main/pkg/epp/framework/plugins/scheduling/scorer/queuedepth/queue.go).

The top of the file has the expected Go package and import statements:

```go
package queuedepth

import (
    "context"
    "encoding/json"
    "math"

    fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
    fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
    attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
    "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/metrics"
)
```

Specifically, we import:
- framework's `plugin` (as `fwkplugin`): base plugin interfaces and data dependency types
- framework's `scheduling` (as `fwksched`): scorer interface and scheduling-related types
- the datalayer `attribute/metrics` and `extractor/metrics` packages: the data key
 for the waiting queue size, used to declare what the scorer reads

Next we define the plugin type constant, compile-time interface checks, and the
 `QueueScorer` struct type:

```go
const (
    QueueScorerType = "queue-scorer"
)

// compile-time type assertion
var (
    _ fwksched.Scorer          = &QueueScorer{}
    _ fwkplugin.ConsumerPlugin = &QueueScorer{}
)

// QueueScorer scores list of candidate pods based on the pod's waiting queue size.
// the less waiting queue size the pod has, the higher score it will get (since it's more available to serve new request).
type QueueScorer struct {
    typedName fwkplugin.TypedName
}
```

> Note the second assertion. `QueueScorer` also implements
 `fwkplugin.ConsumerPlugin`, which declares the data the scorer reads. See
 [Declaring the data a scorer reads](#declaring-the-data-a-scorer-reads).

### Factory function

The factory receives the instance name, a non-nil `*json.Decoder` over the
 plugin's raw configuration parameters (an empty JSON object `{}` when no
 parameters are configured), and a `plugin.Handle`. The queue scorer has no parameters, so it
 ignores the decoder:

```go
// QueueScorerFactory defines the factory function for QueueScorer.
func QueueScorerFactory(name string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
    return NewQueueScorer().WithName(name), nil
}

// NewQueueScorer initializes a new QueueScorer and returns its pointer.
func NewQueueScorer() *QueueScorer {
    return &QueueScorer{
        typedName: fwkplugin.TypedName{Type: QueueScorerType, Name: QueueScorerType},
    }
}

// WithName sets the name of the scorer.
func (s *QueueScorer) WithName(name string) *QueueScorer {
    s.typedName.Name = name
    return s
}
```

A scorer that takes parameters decodes them the way the filter tutorial's
 `SelectorFactory` does.

### Interface methods

Next, we define the required interface methods:
- `TypedName()` from `plugin.Plugin`
- `Category()` and `Score()` from `scheduling.Scorer`
- `Consumes()` from `plugin.ConsumerPlugin`

```go
// TypedName returns the type and name tuple of this plugin instance.
func (s *QueueScorer) TypedName() fwkplugin.TypedName {
    return s.typedName
}

// Category returns the preference the scorer applies when scoring candidate endpoints.
func (s *QueueScorer) Category() fwksched.ScorerCategory {
    return fwksched.Distribution
}

// Consumes declares the scorer reads the waiting queue size published by the
// core-metrics-extractor.
func (s *QueueScorer) Consumes() fwkplugin.DataDependencies {
    return fwkplugin.DataDependencies{
        Required: map[fwkplugin.DataKey]any{
            attrmetrics.ScalarMetricDataKey(metrics.WaitingQueueSizeKey): attrmetrics.ScalarMetricValue(0),
        },
    }
}
```

The scorer spreads load, so its category is `Distribution`.

`Score()` reads each endpoint's waiting queue size, then min-max normalizes it
 across the candidates, so the shortest queue scores 1 and the longest scores 0.
 This version is simplified for reading. The code in `queue.go` computes
 the same scores but keeps the queue sizes in a stack buffer instead of a map
 for up to 128 endpoints:

```go
// Score scores each endpoint by waiting-queue depth, min-max normalized across
// endpoints that have written metrics: the shortest queue scores 1, the longest
// 0, and equal queues score a neutral 1. Endpoints with no written metrics are
// left unscored and do not participate in the range.
func (s *QueueScorer) Score(_ context.Context, _ *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) map[fwksched.Endpoint]float64 {
    queues := make(map[fwksched.Endpoint]int, len(endpoints))
    minQueueSize := math.MaxInt
    maxQueueSize := math.MinInt

    for _, endpoint := range endpoints {
        podMetrics := endpoint.GetMetrics()
        if !podMetrics.Updated() {
            continue
        }
        queueSize := podMetrics.WaitingQueueSize
        queues[endpoint] = queueSize
        if queueSize < minQueueSize {
            minQueueSize = queueSize
        }
        if queueSize > maxQueueSize {
            maxQueueSize = queueSize
        }
    }

    scores := make(map[fwksched.Endpoint]float64, len(queues))
    for endpoint, queueSize := range queues {
        if maxQueueSize == minQueueSize {
            scores[endpoint] = 1.0
            continue
        }
        scores[endpoint] = float64(maxQueueSize-queueSize) / float64(maxQueueSize-minQueueSize)
    }
    return scores
}
```

Details to copy into your own scorer:
- `podMetrics.Updated()` is false until the endpoint's metrics have been
 scraped at least once. The scorer leaves such endpoints out of the map, which
 scores them 0, the lowest score this scorer gives. Return an
 explicit value instead if your scorer should not penalize them.
- Normalizing against the candidates keeps every score in [0,1] without a
 hard-coded maximum queue size.
- When all scored candidates have the same queue size, every one gets 1, and the
 scorer skips the division by zero. They tie on this scorer, and the other
 scorers in the profile decide the order.

### Declaring the data a scorer reads

The queue size comes from the data layer. The `metrics-data-source` plugin
 scrapes each model server, and the `core-metrics-extractor` plugin writes the
 parsed values into the endpoint's metrics and attributes. Both are added to the
 configuration by default unless the `dataLayer` section sets
 `injectDefaults: false` or already configures a `metrics-data-source` (see
 `ensureDataLayer` in
 [`defaults.go`](https://github.com/llm-d/llm-d-router/blob/main/pkg/epp/config/loader/defaults.go)).

`Consumes()` lists the data keys a plugin reads, split into `Required` and
 `Optional`. The map value is a zero value of the type the scorer expects, and
 startup fails if it does not match the type the producer declares. The
 framework uses the declaration in three ways:
- When no configured plugin produces a `Required` key, the EPP creates the
 default producer registered for it, and startup fails if there is none. A
 missing `Optional` key only logs a warning, so the scorer must handle the value
 being absent.
- Request-path producers of the key, such as data producer plugins, run
 before the scheduling layer. Data layer extractors such as
 `core-metrics-extractor` run on a polling loop instead, so `Score()` reads the
 most recent scrape.
- During `Score()`, `Endpoint.Get` returns a key only if the scorer declared it
 in `Consumes()`, or produces it itself through `Produces()`. Reading any other
 key returns nothing, and the first such read in an invocation logs an error.
 The same check applies to request attributes read with `ReadRequestAttribute`.

Typed fields on `endpoint.GetMetrics()`, such as `WaitingQueueSize`, are read
 directly. The queue scorer also declares the matching key, which records its
 dependency on the `core-metrics-extractor`.

## Testing the scorer

`Score()` is a plain function of its inputs, so a scorer can be tested without
 a running EPP. Build endpoints with `fwksched.NewEndpoint`, passing the
 metrics the scorer reads, and check the returned scores. Test endpoints are not scope
 wrappers, so a unit test does not catch a `Get` of an undeclared key. This table
 test is adapted from
 [`queue_test.go`](https://github.com/llm-d/llm-d-router/blob/main/pkg/epp/framework/plugins/scheduling/scorer/queuedepth/queue_test.go):

```go
package queuedepth

import (
    "context"
    "testing"
    "time"

    "github.com/stretchr/testify/assert"

    fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
    fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

// scraped marks metrics as updated so that Updated() returns true.
func scraped(m fwkdl.Metrics) *fwkdl.Metrics {
    m.UpdateTime = time.Now()
    return &m
}

func TestQueueScorer(t *testing.T) {
    tests := []struct {
        name      string
        endpoints []fwksched.Endpoint
        want      map[int]float64 // endpoint index to expected score
    }{
        {
            name: "different_queue_sizes",
            endpoints: []fwksched.Endpoint{
                fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, scraped(fwkdl.Metrics{WaitingQueueSize: 10}), nil),
                fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, scraped(fwkdl.Metrics{WaitingQueueSize: 5}), nil),
                fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, scraped(fwkdl.Metrics{WaitingQueueSize: 0}), nil),
            },
            want: map[int]float64{0: 0.0, 1: 0.5, 2: 1.0},
        },
        {
            name: "same_queue_sizes",
            endpoints: []fwksched.Endpoint{
                fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, scraped(fwkdl.Metrics{WaitingQueueSize: 5}), nil),
                fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, scraped(fwkdl.Metrics{WaitingQueueSize: 5}), nil),
            },
            want: map[int]float64{0: 1.0, 1: 1.0},
        },
    }

    scorer := NewQueueScorer()
    for _, tt := range tests {
        t.Run(tt.name, func(t *testing.T) {
            scores := scorer.Score(context.Background(), &fwksched.InferenceRequest{}, tt.endpoints)
            for i, want := range tt.want {
                got, ok := scores[tt.endpoints[i]]
                assert.True(t, ok, "endpoint %d should be scored", i)
                assert.InDelta(t, want, got, 1e-9, "endpoint %d", i)
            }
        })
    }
}
```

Add cases for the edges your scorer handles, such as a single candidate. A
 missing key reads as 0, so check that an unscored endpoint is absent with
 `_, ok := scores[endpoint]`, as `TestQueueScorerOmitsNeverScraped` does.

## Hooking the scorer into the scheduling flow

Once a scorer is defined, two steps are needed to make it available.

### 1. Register the factory

Add an import and a `Register` call in `registerInTreePlugins` in
 [`runner.go`](https://github.com/llm-d/llm-d-router/blob/main/cmd/epp/runner/runner.go).
 This is the queue scorer's registration:

```go
fwkplugin.Register(queuedepth.QueueScorerType, fwkplugin.StabilityBeta, queuedepth.QueueScorerFactory)
```

The queue scorer is registered as Beta. New plugins should generally be
 registered with `fwkplugin.StabilityAlpha` unless intended to be enabled by
 default. The EPP refuses to start with an Alpha plugin in its configuration
 unless it runs with `--allow-experimental-plugins` (see
 [plugin stability levels](../pkg/epp/framework/plugins/README.md)).

A scorer kept outside this repository is registered from your own `main`
 package instead, which then builds a custom EPP binary. See
 [Registering out-of-tree plugins](plugins-vs-builtins.md#registering-out-of-tree-plugins).

To run an in-tree scorer in a cluster, build an EPP image from this
 repository, for example with `make image-build-epp IMAGE_REGISTRY=<your-registry> EPP_TAG=<tag>`,
 push it with `make image-push-epp` and the same variables, and point your
 deployment at it.

### 2. Reference the plugin in the EndpointPickerConfig

Declare the plugin instance in the `plugins` section, then reference it by name
 in a `schedulingProfiles` entry. The `weight` sets how much this scorer counts
 relative to the other scorers in the same profile:

```yaml
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: queue-scorer
  name: queue-depth
- type: kv-cache-utilization-scorer
  name: kv-cache
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: queue-depth
    weight: 2
  - pluginRef: kv-cache
    weight: 1
```

With these weights, an endpoint's total is
 `2 * queue-depth score + 1 * kv-cache score`, so the total ranges from 0 to 3.
 No picker is listed, so the `max-score-picker` is added.

## Next steps

If you have an idea for a new `Scorer` (or other) plugin - we'd love to hear from you!
Please open an [issue](https://github.com/llm-d/llm-d-router/issues/new/choose), describing your use case and requirements, and we'll reach out to refine and collaborate.
