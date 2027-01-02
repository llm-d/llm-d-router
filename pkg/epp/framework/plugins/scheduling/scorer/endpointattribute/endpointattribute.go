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

package endpointattribute

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"reflect"

	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
)

const (
	EndpointAttributeScorerType = "endpoint-attribute-scorer"

	// AlgorithmLinearLowerIsBetter scores the lowest attribute value highest.
	AlgorithmLinearLowerIsBetter = "linear_lower_is_better"
	// AlgorithmLinearHigherIsBetter scores the highest attribute value highest.
	AlgorithmLinearHigherIsBetter = "linear_higher_is_better"

	// MissingScorePolicyZero assigns 0.0 to endpoints missing the attribute.
	MissingScorePolicyZero = "zero"
	// MissingScorePolicyNeutral assigns 0.5 to endpoints missing the attribute.
	MissingScorePolicyNeutral = "neutral"
	// MissingScorePolicyObservedMean assigns the arithmetic mean of
	// post-direction normalized scores across endpoints with a valid attribute
	// value, falling back to 0.5 when no endpoint has a valid value.
	MissingScorePolicyObservedMean = "observed_mean"

	neutralMissingScore = 0.5
)

// compile-time type assertion
var (
	_ fwksched.Scorer          = &EndpointAttributeScorer{}
	_ fwkplugin.ConsumerPlugin = &EndpointAttributeScorer{}
)

// fixedRangeParameters normalizes the attribute value against a fixed
// [min, max] range (e.g. kv-cache utilization, which is always in [0, 1]).
type fixedRangeParameters struct {
	Min float64 `json:"min"`
	Max float64 `json:"max"`
}

// adaptiveRangeParameters normalizes the attribute value against an adaptive
// [min, max] range computed across the candidate endpoints (e.g. queue depth).
type adaptiveRangeParameters struct{}

// normalizationParameters selects the normalization strategy. At most one
// strategy may be set; adaptiveRange is the default when none is set.
type normalizationParameters struct {
	FixedRange    *fixedRangeParameters    `json:"fixedRange,omitempty"`
	AdaptiveRange *adaptiveRangeParameters `json:"adaptiveRange,omitempty"`
}

type algorithmParameters struct {
	Type          string                  `json:"type"`
	Normalization normalizationParameters `json:"normalization"`
}

type parameters struct {
	AttributeKey string `json:"attributeKey"`
	// Producer names the plugin publishing the attribute. Omitted selects the
	// core metrics extractor, the only producer whose attribute names come
	// from configuration; set it to read another producer's attribute, e.g.
	// "dcgm-extractor". Set it to the empty string for a producer-agnostic
	// attribute, such as "llm-d.ai/multicluster-queue-size".
	//
	// A pointer distinguishes an omitted producer from one set to the empty
	// string, which is what lets an attribute name containing "/" be told
	// apart from the combined "Attribute/Producer" spelling.
	Producer           *string             `json:"producer"`
	Algorithm          algorithmParameters `json:"algorithm"`
	MissingScorePolicy string              `json:"missingScorePolicy,omitempty"`
}

// EndpointAttributeScorerFactory defines the factory function for EndpointAttributeScorer.
func EndpointAttributeScorerFactory(name string, decoder *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
	var params parameters
	if decoder != nil {
		if err := decoder.Decode(&params); err != nil {
			return nil, fmt.Errorf("failed to decode endpoint attribute scorer parameters: %w", err)
		}
	}

	return NewEndpointAttributeScorer(name, params)
}

// NewEndpointAttributeScorer validates the given parameters and returns a new
// EndpointAttributeScorer with the given name.
func NewEndpointAttributeScorer(name string, params parameters) (*EndpointAttributeScorer, error) {
	if name == "" {
		name = EndpointAttributeScorerType
	}
	if params.AttributeKey == "" {
		return nil, errors.New("endpoint attribute scorer requires a non-empty attributeKey")
	}
	switch params.Algorithm.Type {
	case AlgorithmLinearLowerIsBetter, AlgorithmLinearHigherIsBetter:
	default:
		return nil, fmt.Errorf("endpoint attribute scorer algorithm.type must be %q or %q, got %q",
			AlgorithmLinearLowerIsBetter, AlgorithmLinearHigherIsBetter, params.Algorithm.Type)
	}

	normalization := params.Algorithm.Normalization
	if normalization.FixedRange != nil && normalization.AdaptiveRange != nil {
		return nil, errors.New("endpoint attribute scorer allows at most one normalization strategy, got both fixedRange and adaptiveRange")
	}
	if fixed := normalization.FixedRange; fixed != nil && (!isFinite(fixed.Min) || !isFinite(fixed.Max) || fixed.Min >= fixed.Max) {
		return nil, fmt.Errorf("endpoint attribute scorer normalization.fixedRange requires finite min < max, got min %v, max %v",
			fixed.Min, fixed.Max)
	}

	missingScorePolicy := params.MissingScorePolicy
	switch missingScorePolicy {
	case "":
		missingScorePolicy = MissingScorePolicyZero
	case MissingScorePolicyZero, MissingScorePolicyNeutral, MissingScorePolicyObservedMean:
	default:
		return nil, fmt.Errorf("endpoint attribute scorer missingScorePolicy must be one of %q, %q, %q, got %q",
			MissingScorePolicyZero, MissingScorePolicyNeutral, MissingScorePolicyObservedMean, params.MissingScorePolicy)
	}

	dataKey, err := attrmetrics.ResolveConfiguredKey("endpoint attribute scorer", params.AttributeKey, params.Producer)
	if err != nil {
		return nil, err
	}

	return &EndpointAttributeScorer{
		typedName:          fwkplugin.TypedName{Type: EndpointAttributeScorerType, Name: name},
		dataKey:            dataKey,
		lowerIsBetter:      params.Algorithm.Type == AlgorithmLinearLowerIsBetter,
		fixedRange:         normalization.FixedRange,
		missingScorePolicy: missingScorePolicy,
	}, nil
}

// EndpointAttributeScorer scores candidate endpoints by a single configured
// numeric endpoint attribute (produced by the custom metrics extraction layer),
// linearly normalized against either a fixed [min, max] range or an adaptive
// range computed across the candidates.
type EndpointAttributeScorer struct {
	typedName     fwkplugin.TypedName
	dataKey       fwkplugin.DataKey
	lowerIsBetter bool
	// fixedRange selects fixed-range normalization when set; adaptive-range
	// normalization is used otherwise.
	fixedRange         *fixedRangeParameters
	missingScorePolicy string
}

// TypedName returns the type and name tuple of this plugin instance.
func (s *EndpointAttributeScorer) TypedName() fwkplugin.TypedName {
	return s.typedName
}

// Category returns the preference the scorer applies when scoring candidate endpoints.
func (s *EndpointAttributeScorer) Category() fwksched.ScorerCategory {
	return fwksched.Distribution
}

// Consumes returns the list of data that is consumed by the plugin.
func (s *EndpointAttributeScorer) Consumes() fwkplugin.DataDependencies {
	return fwkplugin.DataDependencies{
		Optional: map[fwkplugin.DataKey]any{
			s.dataKey: attrmetrics.ScalarMetricValue(0),
		},
	}
}

// Score returns the scoring result for the given list of endpoints based on the
// configured endpoint attribute. Endpoints with a missing or non-finite
// attribute value receive the score selected by missingScorePolicy (0.0 by
// default).
func (s *EndpointAttributeScorer) Score(_ context.Context, _ *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) map[fwksched.Endpoint]float64 {
	if s.fixedRange != nil {
		if s.missingScorePolicy == MissingScorePolicyObservedMean {
			return s.scoreFixedRangeObservedMean(endpoints)
		}
		return s.scoreFixedRange(endpoints)
	}
	if s.missingScorePolicy == MissingScorePolicyObservedMean {
		return s.scoreAdaptiveRangeObservedMean(endpoints)
	}
	return s.scoreAdaptiveRange(endpoints)
}

type unwrappableEndpoint interface {
	Unwrap() fwksched.Endpoint
}

type observedValue struct {
	value   float64
	present bool
	scored  bool
}

type observedStats struct {
	sum   float64
	count int
	min   float64
	max   float64
}

func (o *observedStats) add(score float64) {
	if o.count == 0 {
		o.min = score
		o.max = score
	} else {
		if score < o.min {
			o.min = score
		}
		if score > o.max {
			o.max = score
		}
	}
	o.sum += score
	o.count++
}

const maxCanonicalUnwrapDepth = 16

func isHashableEndpoint(endpoint fwksched.Endpoint) bool {
	if endpoint == nil {
		return true
	}
	v := reflect.ValueOf(endpoint)
	if v.Kind() == reflect.Pointer {
		return true
	}
	return isHashableValue(v)
}

func isHashableValue(v reflect.Value) bool {
	if !v.IsValid() {
		return true
	}
	switch v.Kind() {
	case reflect.Slice, reflect.Map, reflect.Func:
		return false
	case reflect.Interface:
		if v.IsNil() {
			return true
		}
		return isHashableValue(v.Elem())
	case reflect.Array:
		if !v.Type().Comparable() {
			return false
		}
		for i := range v.Len() {
			if !isHashableValue(v.Index(i)) {
				return false
			}
		}
		return true
	case reflect.Struct:
		if !v.Type().Comparable() {
			return false
		}
		for i := range v.NumField() {
			if !isHashableValue(v.Field(i)) {
				return false
			}
		}
		return true
	default:
		return v.Comparable()
	}
}

func isNilOrTypedNilPointer(endpoint fwksched.Endpoint) bool {
	if endpoint == nil {
		return true
	}
	v := reflect.ValueOf(endpoint)
	return v.Kind() == reflect.Pointer && v.IsNil()
}

// isSelfEqual reports whether endpoint equals itself (false for hashable
// structs or arrays containing NaN). Callers must check isHashableEndpoint first.
func isSelfEqual(endpoint fwksched.Endpoint) bool {
	other := endpoint
	return endpoint == other
}

// canonicalEndpoint unwraps datalayer scope and score wrappers to recover the
// deepest hashable, self-equal underlying endpoint identity for deduplication.
func canonicalEndpoint(endpoint fwksched.Endpoint) fwksched.Endpoint {
	if isNilOrTypedNilPointer(endpoint) {
		return endpoint
	}
	lastSafe := endpoint
	curr := endpoint
	for range maxCanonicalUnwrapDepth {
		var next fwksched.Endpoint
		switch e := curr.(type) {
		case *fwksched.ScoredEndpoint:
			if e != nil {
				next = e.Endpoint
			}
		case fwksched.ScoredEndpoint:
			next = e.Endpoint
		case unwrappableEndpoint:
			next = e.Unwrap()
		default:
			return lastSafe
		}
		if isNilOrTypedNilPointer(next) {
			return lastSafe
		}
		if isHashableEndpoint(next) && isSelfEqual(next) {
			if next == lastSafe {
				return lastSafe
			}
			lastSafe = next
		}
		curr = next
	}
	return lastSafe
}

func isFinite(v float64) bool {
	return v >= -math.MaxFloat64 && v <= math.MaxFloat64
}

func clampScore(v float64) float64 {
	if v <= 0.0 {
		return 0.0
	}
	if v >= 1.0 {
		return 1.0
	}
	return v
}

func normalizeWithSpan(value, minValue, maxValue, span float64, spanInf bool) float64 {
	if spanInf {
		return ((value / 2) - (minValue / 2)) / ((maxValue / 2) - (minValue / 2))
	}
	return (value - minValue) / span
}

func (s *EndpointAttributeScorer) fixedMissingScore() float64 {
	if s.missingScorePolicy == MissingScorePolicyNeutral {
		return neutralMissingScore
	}
	return 0.0
}

func observedMeanScore(stats observedStats) float64 {
	if stats.count == 0 {
		return neutralMissingScore
	}
	if stats.min == stats.max {
		return stats.min
	}
	mean := stats.sum / float64(stats.count)
	if !isFinite(mean) {
		return neutralMissingScore
	}
	if mean < stats.min {
		mean = stats.min
	} else if mean > stats.max {
		mean = stats.max
	}
	return clampScore(mean)
}

// scoreFixedRange normalizes each endpoint's attribute value against the
// configured [min, max] range, clamping values outside the range.
func (s *EndpointAttributeScorer) scoreFixedRange(endpoints []fwksched.Endpoint) map[fwksched.Endpoint]float64 {
	scores := make(map[fwksched.Endpoint]float64, len(endpoints))
	missingDefault := s.fixedMissingScore()
	minBound := s.fixedRange.Min
	maxBound := s.fixedRange.Max
	span := maxBound - minBound
	spanInf := math.IsInf(span, 0)

	for _, endpoint := range endpoints {
		value, ok := attrmetrics.ReadScalarMetricValue(endpoint, s.dataKey)
		if !ok {
			scores[endpoint] = missingDefault
			continue
		}
		floatValue := float64(value)
		if !isFinite(floatValue) {
			scores[endpoint] = missingDefault
			continue
		}
		normalized := clampScore(normalizeWithSpan(floatValue, minBound, maxBound, span, spanInf))
		if s.lowerIsBetter {
			normalized = 1.0 - normalized
		}
		scores[endpoint] = normalized
	}
	return scores
}

// scoreFixedRangeObservedMean caches the first observation per canonical
// endpoint so repeated or re-wrapped endpoints are read and counted once while
// every input wrapper key stays populated in scores.
func (s *EndpointAttributeScorer) scoreFixedRangeObservedMean(endpoints []fwksched.Endpoint) map[fwksched.Endpoint]float64 {
	scores := make(map[fwksched.Endpoint]float64, len(endpoints))
	observed := make(map[fwksched.Endpoint]observedValue, len(endpoints))
	minBound := s.fixedRange.Min
	maxBound := s.fixedRange.Max
	span := maxBound - minBound
	spanInf := math.IsInf(span, 0)
	var missing []fwksched.Endpoint
	var stats observedStats

	for _, endpoint := range endpoints {
		key := canonicalEndpoint(endpoint)
		obs, seen := observed[key]
		if !seen {
			value, ok := attrmetrics.ReadScalarMetricValue(endpoint, s.dataKey)
			floatValue := float64(value)
			if ok && isFinite(floatValue) {
				normalized := clampScore(normalizeWithSpan(floatValue, minBound, maxBound, span, spanInf))
				if s.lowerIsBetter {
					normalized = 1.0 - normalized
				}
				obs = observedValue{value: normalized, present: true}
				stats.add(normalized)
			}
			observed[key] = obs
		}
		if !obs.present {
			missing = append(missing, endpoint)
			continue
		}
		scores[endpoint] = obs.value
	}
	if len(missing) > 0 {
		missingScore := observedMeanScore(stats)
		for _, endpoint := range missing {
			scores[endpoint] = missingScore
		}
	}
	return scores
}

// scoreAdaptiveRange normalizes each endpoint's attribute value against the
// [min, max] range observed across the candidates. Endpoints with a missing or
// non-finite attribute value do not participate in the range. If all endpoints
// with a valid value share the same value, they all receive a neutral score of
// 1.0.
func (s *EndpointAttributeScorer) scoreAdaptiveRange(endpoints []fwksched.Endpoint) map[fwksched.Endpoint]float64 {
	values := make(map[fwksched.Endpoint]float64, len(endpoints))
	minValue := math.Inf(1)
	maxValue := math.Inf(-1)

	for _, endpoint := range endpoints {
		value, ok := attrmetrics.ReadScalarMetricValue(endpoint, s.dataKey)
		if !ok {
			continue
		}
		floatValue := float64(value)
		if !isFinite(floatValue) {
			continue
		}
		values[endpoint] = floatValue
		if floatValue < minValue {
			minValue = floatValue
		}
		if floatValue > maxValue {
			maxValue = floatValue
		}
	}

	scores := make(map[fwksched.Endpoint]float64, len(endpoints))
	missingDefault := s.fixedMissingScore()
	span := maxValue - minValue
	spanInf := math.IsInf(span, 0)

	for _, endpoint := range endpoints {
		value, ok := values[endpoint]
		if !ok {
			scores[endpoint] = missingDefault
			continue
		}
		var normalized float64
		if maxValue == minValue {
			// All endpoints with the attribute have the same value, return a neutral score.
			normalized = 1.0
		} else {
			if spanInf {
				normalized = clampScore(((value / 2) - (minValue / 2)) / ((maxValue / 2) - (minValue / 2)))
			} else {
				normalized = (value-minValue)/span + 0.0
			}
			if s.lowerIsBetter {
				normalized = 1.0 - normalized
			}
		}
		scores[endpoint] = normalized
	}
	return scores
}

// scoreAdaptiveRangeObservedMean caches the first observation per canonical
// endpoint so repeated or re-wrapped endpoints are read, ranged, and counted
// once while every input wrapper key stays populated in scores.
func (s *EndpointAttributeScorer) scoreAdaptiveRangeObservedMean(endpoints []fwksched.Endpoint) map[fwksched.Endpoint]float64 {
	observed := make(map[fwksched.Endpoint]observedValue, len(endpoints))
	minValue := math.Inf(1)
	maxValue := math.Inf(-1)

	for _, endpoint := range endpoints {
		key := canonicalEndpoint(endpoint)
		if _, seen := observed[key]; seen {
			continue
		}
		value, ok := attrmetrics.ReadScalarMetricValue(endpoint, s.dataKey)
		if !ok {
			observed[key] = observedValue{}
			continue
		}
		floatValue := float64(value)
		if !isFinite(floatValue) {
			observed[key] = observedValue{}
			continue
		}
		observed[key] = observedValue{value: floatValue, present: true}
		if floatValue < minValue {
			minValue = floatValue
		}
		if floatValue > maxValue {
			maxValue = floatValue
		}
	}

	scores := make(map[fwksched.Endpoint]float64, len(endpoints))
	span := maxValue - minValue
	spanInf := math.IsInf(span, 0)
	var missing []fwksched.Endpoint
	var stats observedStats

	for _, endpoint := range endpoints {
		key := canonicalEndpoint(endpoint)
		obs := observed[key]
		if !obs.present {
			missing = append(missing, endpoint)
			continue
		}
		if !obs.scored {
			var normalized float64
			if maxValue == minValue {
				// All endpoints with the attribute have the same value, return a neutral score.
				normalized = 1.0
			} else {
				if spanInf {
					normalized = clampScore(((obs.value / 2) - (minValue / 2)) / ((maxValue / 2) - (minValue / 2)))
				} else {
					normalized = (obs.value-minValue)/span + 0.0
				}
				if s.lowerIsBetter {
					normalized = 1.0 - normalized
				}
			}
			stats.add(normalized)
			obs = observedValue{value: normalized, present: true, scored: true}
			observed[key] = obs
		}
		scores[endpoint] = obs.value
	}
	if len(missing) > 0 {
		missingScore := observedMeanScore(stats)
		for _, endpoint := range missing {
			scores[endpoint] = missingScore
		}
	}
	return scores
}
