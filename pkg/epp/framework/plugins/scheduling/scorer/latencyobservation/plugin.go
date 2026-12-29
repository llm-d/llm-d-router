/*
Copyright 2026 The llm-d Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

// Package latencyobservation routes each request to the endpoint with the lowest
// predicted time-to-first-token under its current load. The prediction is a
// piecewise-linear curve through the endpoint's measured points, evaluated at
// its live in-flight count. See README.md for the curve and its rationale.
package latencyobservation

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"math/rand"

	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrlatency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/latency"
)

// ScorerType is the plugin type of the latency-observation scorer.
const ScorerType = "latency-observation-scorer-hub"

const (
	// Non-zero: at zero an uncalibrated endpoint is seeded at the best observed
	// TTFT, ties for the win, and takes a share of all traffic before anything
	// is known about it.
	defaultExplorationRate = 0.1
	defaultMinInflightGap  = 2.0
	defaultRoundTTFTStep   = 0.0 // disabled
)

var (
	_ fwksched.Scorer          = &Scorer{}
	_ fwkplugin.ConsumerPlugin = &Scorer{}
)

// Config holds the scorer's tunables. The percentiles and the calibration
// thresholds belong to the latency-observer-producer-hub and arrive in its snapshot.
// See README.md for what each field does.
type Config struct {
	// Probability that an under-observed endpoint is probed. Range [0, 1].
	ExplorationRate float64 `json:"explorationRate,omitempty"`
	// Minimum in-flight separation between two buckets before the segment
	// between them is interpolated; below it the nearer bucket's P50 is used.
	// Must be > 0.
	MinInflightGap float64 `json:"minInflightGap,omitempty"`
	// Quantization step in seconds, so endpoints closer together than this tie
	// rather than one winning on a meaningless difference. Must be >= 0.
	RoundTTFTStep float64 `json:"roundTTFTStep,omitempty"`

	// Producer instances to read from. Empty uses the default producer.
	TTFTPercentilesProducerName string `json:"ttftPercentilesProducerName,omitempty"`
	InFlightLoadProducerName    string `json:"inFlightLoadProducerName,omitempty"`
}

// DefaultConfig is decoded over by the factory, so an unset field keeps its
// default and an explicitly configured zero is honored.
var DefaultConfig = Config{
	ExplorationRate: defaultExplorationRate,
	MinInflightGap:  defaultMinInflightGap,
	RoundTTFTStep:   defaultRoundTTFTStep,
}

// Scorer ranks candidate endpoints by predicted TTFT. It holds no per-request
// or per-endpoint state: every input is read from endpoint attributes.
type Scorer struct {
	typedName       fwkplugin.TypedName
	explorationRate float64
	minInflightGap  float64
	roundTTFTStep   float64

	percentilesDataKey  fwkplugin.DataKey
	inFlightLoadDataKey fwkplugin.DataKey
}

// ScorerFactory builds a Scorer from its plugin configuration.
func ScorerFactory(name string, rawParameters *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
	cfg := DefaultConfig
	if rawParameters != nil {
		if err := rawParameters.Decode(&cfg); err != nil {
			return nil, fmt.Errorf("failed to parse parameters for plugin %q: %w", name, err)
		}
	}
	if err := cfg.validate(); err != nil {
		return nil, fmt.Errorf("invalid parameters for plugin %q: %w", name, err)
	}

	return NewScorer(cfg).WithName(name), nil
}

func (c *Config) validate() error {
	if c.ExplorationRate < 0 || c.ExplorationRate > 1 {
		return fmt.Errorf("explorationRate must be in [0, 1], got %v", c.ExplorationRate)
	}
	if c.MinInflightGap <= 0 {
		return fmt.Errorf("minInflightGap must be > 0, got %v", c.MinInflightGap)
	}
	if c.RoundTTFTStep < 0 {
		return fmt.Errorf("roundTTFTStep must be >= 0, got %v", c.RoundTTFTStep)
	}
	return nil
}

// NewScorer initializes a Scorer from cfg. Pass DefaultConfig (optionally with
// fields overridden) rather than a zero Config, which would leave
// minInflightGap at 0.
func NewScorer(cfg Config) *Scorer {
	return &Scorer{
		typedName:           fwkplugin.TypedName{Type: ScorerType, Name: ScorerType},
		explorationRate:     cfg.ExplorationRate,
		minInflightGap:      cfg.MinInflightGap,
		roundTTFTStep:       cfg.RoundTTFTStep,
		percentilesDataKey:  attrlatency.TTFTPercentilesByRequestsDataKey.WithNonEmptyProducerName(cfg.TTFTPercentilesProducerName),
		inFlightLoadDataKey: attrconcurrency.InFlightLoadDataKey.WithNonEmptyProducerName(cfg.InFlightLoadProducerName),
	}
}

func (s *Scorer) TypedName() fwkplugin.TypedName { return s.typedName }

// Category reports that this scorer spreads load rather than seeking affinity.
func (s *Scorer) Category() fwksched.ScorerCategory { return fwksched.Distribution }

func (s *Scorer) WithName(name string) *Scorer {
	s.typedName.Name = name
	return s
}

func (s *Scorer) WithExplorationRate(r float64) *Scorer {
	s.explorationRate = r
	return s
}

func (s *Scorer) WithMinInflightGap(g float64) *Scorer {
	s.minInflightGap = g
	return s
}

func (s *Scorer) WithRoundTTFTStep(step float64) *Scorer {
	s.roundTTFTStep = step
	return s
}

// Consumes declares both inputs Required so the DAG orders their producers
// ahead of scheduling and auto-creates them when the config omits them.
func (s *Scorer) Consumes() fwkplugin.DataDependencies {
	return fwkplugin.DataDependencies{
		Required: map[fwkplugin.DataKey]any{
			s.percentilesDataKey:  attrlatency.LoadBuckets{},
			s.inFlightLoadDataKey: attrconcurrency.InFlightLoad{},
		},
	}
}

// eval is the per-endpoint working state for one Score call.
type eval struct {
	pred        float64
	hasBaseline bool // a published bucket curve applies
	hasFloor    bool // has a service floor, i.e. is not cold
}

// calibration reports what the snapshot alone says is known about an endpoint,
// independent of any prediction.
//
// A published bucket curve counts as a baseline only when the fitted curve rises
// above the floor at a loaded point. A curve whose buckets have mean load zero,
// or whose fitted P50s sit at or below the floor, has a zero slope: it predicts
// the floor at every load and carries no ranking information, so the endpoint
// stays on the exploration path. An endpoint whose buckets are all below
// BucketThreshold is trusted on the merged view when that view has enough mass
// and its P50 is above the floor.
//
// The floor is the snapshot's long-term service floor, gated on the cumulative
// observation count so an endpoint that has already calibrated does not read cold
// again after a brief lull.
func calibration(m *attrlatency.LoadBuckets) (floor float64, hasFloor, hasBaseline bool) {
	if m == nil || m.Floor <= 0 || float64(m.TotalRequests) < m.CalibrationThreshold {
		return 0, false, false
	}
	var scratch [16]attrlatency.BucketPercentiles
	var blocks [16]pavBlock
	curve := isotonicCurve(m.Buckets, scratch[:0], blocks[:0])
	if len(curve) > 0 {
		last := curve[len(curve)-1]
		// Relative tolerance: pooling in the fit can round a P50 that equals
		// the floor up by an ulp.
		if last.MeanLoad > 0 && last.P50 > m.Floor*(1+1e-12) {
			return m.Floor, true, true
		}
		return m.Floor, true, false
	}
	// No published bucket: trust the merged view only when it has enough mass and
	// predicts above the floor.
	if m.Overall.Requests >= m.CalibrationThreshold && m.Overall.P50 > m.Floor {
		return m.Floor, true, true
	}
	return m.Floor, true, false
}

// Score ranks endpoints by predicted TTFT, min-max normalized so the lowest
// prediction scores 1.0. Cold endpoints are seeded at the best observed
// prediction; if every endpoint is cold they all score 1.0.
func (s *Scorer) Score(ctx context.Context, _ *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) map[fwksched.Endpoint]float64 {
	evals := make([]eval, len(endpoints))
	minPred, maxPred := math.MaxFloat64, 0.0
	minTrusted, maxTrusted := math.MaxFloat64, 0.0
	anyObserved, anyTrusted := false, false

	for i, endpoint := range endpoints {
		percentiles, inflight, hasInflight := s.read(endpoint)
		floor, hasFloor, hasBaseline := calibration(percentiles)

		// No live load reading means the curve would be evaluated at an unknown
		// point, so route the endpoint through exploration rather than let it
		// compete on an unanchored value.
		hasBaseline = hasBaseline && hasInflight

		var pred float64
		switch {
		case hasBaseline:
			pred = s.predict(percentiles, floor, inflight)
		case hasFloor:
			pred = floor // uncalibrated: the floor is an optimistic seed
		}
		if s.roundTTFTStep > 0 {
			pred = math.Round(pred/s.roundTTFTStep) * s.roundTTFTStep
		}

		evals[i] = eval{pred: pred, hasBaseline: hasBaseline, hasFloor: hasFloor}
		if hasFloor {
			anyObserved = true
			minPred = min(minPred, pred)
			// Cold endpoints are seeded to minPred below, so they can never be the max.
			maxPred = max(maxPred, pred)
		}
		if hasBaseline {
			anyTrusted = true
			minTrusted = min(minTrusted, pred)
			maxTrusted = max(maxTrusted, pred)
		}
	}

	// Exploration replaces every untrusted score when a trusted endpoint
	// exists, so only trusted predictions set the range.
	if s.explorationRate > 0 && anyTrusted {
		minPred, maxPred = minTrusted, maxTrusted
	}

	scores := make(map[fwksched.Endpoint]float64, len(endpoints))

	// Nothing has a floor yet, so there is nothing to rank; the picker's random
	// tie-break spreads the traffic.
	if !anyObserved {
		for _, endpoint := range endpoints {
			scores[endpoint] = 1.0
		}
		return scores
	}

	for i, endpoint := range endpoints {
		e := &evals[i]
		if !e.hasFloor {
			e.pred = minPred // optimistic seed for a cold endpoint
		}
		if maxPred == minPred {
			scores[endpoint] = 1.0
		} else {
			scores[endpoint] = (maxPred - e.pred) / (maxPred - minPred)
		}

		// Independent coin per under-observed endpoint. Overrides the final
		// score only, so a probe never distorts the normalization above.
		if s.explorationRate > 0 && !e.hasBaseline {
			if rand.Float64() < s.explorationRate { //#nosec G404 -- exploration coin-flip for endpoint scoring, not security-sensitive
				scores[endpoint] = 1.0
			} else if anyTrusted {
				scores[endpoint] = 0
			}
		}
	}

	// Per-candidate lines are TRACE: one per candidate per request is
	// O(endpoints) on the request path, which at a hundred endpoints is more log
	// than the rest of the process produces.
	if debugLogger := log.FromContext(ctx).V(logutil.TRACE); debugLogger.Enabled() {
		for i, endpoint := range endpoints {
			if endpoint == nil || endpoint.GetMetadata() == nil {
				continue
			}
			debugLogger.Info("latency-observation score",
				"endpoint", endpoint.GetMetadata().ID.String(),
				"predictedTTFT", evals[i].pred,
				"score", scores[endpoint],
				"hasBaseline", evals[i].hasBaseline,
				"hasFloor", evals[i].hasFloor)
		}
	}

	return scores
}

// read pulls the endpoint's published snapshot and its live in-flight count.
// A missing or malformed snapshot yields the zero value, which reads as cold.
func (s *Scorer) read(endpoint fwksched.Endpoint) (percentiles *attrlatency.LoadBuckets, inflight float64, hasInflight bool) {
	percentiles = &attrlatency.LoadBuckets{}
	if endpoint == nil {
		return percentiles, 0, false
	}
	if raw, ok := endpoint.Get(s.percentilesDataKey); ok {
		if typed, ok := raw.(*attrlatency.LoadBuckets); ok && typed != nil {
			percentiles = typed
		}
	}

	if raw, ok := endpoint.Get(s.inFlightLoadDataKey); ok {
		if load, ok := raw.(*attrconcurrency.InFlightLoad); ok && load != nil {
			return percentiles, float64(load.Requests), true
		}
	}
	return percentiles, 0, false
}

// predict evaluates the endpoint's TTFT-vs-load curve at cur, its live in-flight
// count, interpolating between the buckets whose measured mean load brackets it.
//
// The curve's points are the (MeanLoad, P50) pairs the buckets publish, so a
// bucket whose observations arrived unevenly contributes the load it actually saw
// rather than its nominal range. An endpoint with no published bucket is predicted
// from the merged view.
func (s *Scorer) predict(m *attrlatency.LoadBuckets, floor, cur float64) (pred float64) {
	// The curve must not predict a faster endpoint as load rises. A noisy bucket,
	// often the least-loaded one while the endpoint warms up, is fitted by
	// weighted isotonic regression over the bucket P50s so the curve stays
	// non-decreasing without pinning every later point to the noisiest early one.
	var scratch [16]attrlatency.BucketPercentiles
	var blocks [16]pavBlock
	curve := isotonicCurve(m.Buckets, scratch[:0], blocks[:0])
	if len(curve) == 0 {
		return max(m.Overall.P50, floor)
	}

	first := curve[0]
	// Below the least-loaded bucket the curve joins the floor at zero load. Chaining
	// the first segment's slope backwards instead would predict a draining but still
	// loaded endpoint at its idle latency, so it would win every decision it appeared
	// in.
	if cur <= first.MeanLoad {
		if first.MeanLoad <= 0 {
			return max(first.P50, floor)
		}
		return max(floor+cur*(first.P50-floor)/first.MeanLoad, floor)
	}

	for i := 0; i+1 < len(curve); i++ {
		if cur <= curve[i+1].MeanLoad {
			return max(s.interpolate(curve[i], curve[i+1], cur), floor)
		}
	}

	// Above the most-loaded bucket the curve rises at least as fast as the chord
	// from the floor through the last point. Extending the last segment alone
	// leaves the prediction flat when that segment has no rise - a single bucket,
	// pooled buckets, or two closer than minInflightGap - and a pod measured only
	// at low load would keep that low prediction at any load and take a whole
	// burst.
	last := curve[len(curve)-1]
	if last.MeanLoad <= 0 {
		return max(last.P50, floor)
	}
	pred = floor + cur*(last.P50-floor)/last.MeanLoad
	if len(curve) > 1 {
		pred = max(pred, s.interpolate(curve[len(curve)-2], last, cur))
	}
	return max(pred, floor)
}

// pavBlock is one pooled block of the isotonic regression: the weighted sum of
// P50, the weight, and how many buckets it covers.
type pavBlock struct {
	sumWeighted float64
	sumWeight   float64
	count       int
}

// isotonicCurve fits the bucket P50s to a non-decreasing curve in load by
// weighted isotonic regression (pool-adjacent-violators), with each bucket's
// Requests as its weight. A bucket whose mean load is not above the previous
// one's is dropped. out and blocks are scratch slices so the hot path does not
// allocate.
func isotonicCurve(buckets []attrlatency.BucketPercentiles, out []attrlatency.BucketPercentiles, blocks []pavBlock) []attrlatency.BucketPercentiles {
	out = out[:0]
	for _, bucket := range buckets {
		if len(out) > 0 && bucket.MeanLoad <= out[len(out)-1].MeanLoad {
			continue
		}
		out = append(out, bucket)
	}

	blocks = blocks[:0]
	for _, bucket := range out {
		weight := bucket.Requests
		if weight <= 0 {
			weight = 1
		}
		blocks = append(blocks, pavBlock{sumWeighted: weight * bucket.P50, sumWeight: weight, count: 1})
		for len(blocks) >= 2 {
			last := blocks[len(blocks)-1]
			prev := blocks[len(blocks)-2]
			if prev.sumWeighted/prev.sumWeight <= last.sumWeighted/last.sumWeight {
				break
			}
			blocks = blocks[:len(blocks)-2]
			blocks = append(blocks, pavBlock{
				sumWeighted: prev.sumWeighted + last.sumWeighted,
				sumWeight:   prev.sumWeight + last.sumWeight,
				count:       prev.count + last.count,
			})
		}
	}

	index := 0
	for _, block := range blocks {
		if block.count == 1 {
			// Leave the published P50 exact; summing and dividing by the same
			// weight can round it by an ulp.
			index++
			continue
		}
		mean := block.sumWeighted / block.sumWeight
		for range block.count {
			out[index].P50 = mean
			index++
		}
	}
	return out
}

// interpolate reads the curve between two buckets at cur. A separation narrower
// than minInflightGap slopes on noise, so the nearer bucket's P50 stands in for the
// slope rather than being extrapolated across it.
func (s *Scorer) interpolate(low, high attrlatency.BucketPercentiles, cur float64) float64 {
	span := high.MeanLoad - low.MeanLoad
	if span <= 0 {
		return high.P50
	}
	if span < s.minInflightGap {
		if cur-low.MeanLoad <= high.MeanLoad-cur {
			return low.P50
		}
		return high.P50
	}
	return low.P50 + (cur-low.MeanLoad)*(high.P50-low.P50)/span
}
