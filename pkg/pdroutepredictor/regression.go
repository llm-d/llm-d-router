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

package pdroutepredictor

import (
	"crypto/sha256"
	"math"
	"sort"

	"github.com/llm-d/llm-d-router/pkg/pdroutepredictor/api"
)

const (
	neighbors     = 12
	minTraining   = 3
	minValidation = 2
)

type groupKey struct {
	model, runtime, route string
}

func key(f api.Features) groupKey { return groupKey{f.Model, f.Runtime, f.Route} }

type vector [13]float64

func optionalFloat(v *float64) float64 {
	if v == nil {
		return 0
	}
	return *v
}

func optionalTokens(v *int64) float64 {
	if v == nil {
		return 0
	}
	return float64(*v) / 2048
}

func features(f api.Features) vector {
	return vector{
		float64(f.Input) / 1024, float64(f.Budget) / 1024,
		float64(f.Input-f.Prefill.Cached) / 576, float64(f.Prefill.Running) / 4, float64(f.Prefill.Waiting) / 2,
		optionalFloat(f.Prefill.KVCacheUsage), optionalTokens(f.Prefill.TokensInFlight),
		float64(f.Input-f.Decode.Cached) / 576, float64(f.Decode.Running) / 4, float64(f.Decode.Waiting) / 2,
		optionalFloat(f.Decode.KVCacheUsage), optionalTokens(f.Decode.TokensInFlight),
		float64(f.InFlight) / 2,
	}
}

type point struct {
	x          vector
	ttft, tpot float64
}

type regression struct {
	points   []point
	min, max vector
}

func fit(samples []api.Observation) regression {
	var result regression
	for i, s := range samples {
		p := point{x: features(s.Features), ttft: s.TTFT}
		if s.Output > 1 {
			p.tpot = (s.E2E - s.TTFT) / float64(s.Output-1)
		}
		for j, value := range p.x {
			if i == 0 {
				result.min[j], result.max[j] = value, value
			} else {
				result.min[j] = min(result.min[j], value)
				result.max[j] = max(result.max[j], value)
			}
		}
		result.points = append(result.points, p)
	}
	return result
}

func (r regression) predict(f api.Features) (api.Prediction, bool) {
	if len(r.points) < minTraining {
		return api.Prediction{}, false
	}
	query := features(f)
	for i, value := range query {
		if value < r.min[i] || value > r.max[i] {
			return api.Prediction{}, false
		}
	}
	return r.interpolate(query, f.Budget)
}

func (r regression) interpolate(query vector, budget int64) (api.Prediction, bool) {
	type neighbor struct {
		distance float64
		point
	}
	var ttft, tpot []neighbor
	// Keep at most k neighbors for each label. The stable ordering resolves ties
	// in favor of newer observations, including repeated exact locations.
	insert := func(items []neighbor, item neighbor) []neighbor {
		index := sort.Search(len(items), func(i int) bool { return items[i].distance >= item.distance })
		if index == neighbors {
			return items
		}
		if len(items) < neighbors {
			items = append(items, neighbor{})
		}
		copy(items[index+1:], items[index:])
		items[index] = item
		return items
	}
	for _, p := range r.points {
		var distance float64
		for i, value := range query {
			gap := value - p.x[i]
			distance += gap * gap
		}
		n := neighbor{distance, p}
		ttft = insert(ttft, n)
		if p.tpot > 0 {
			tpot = insert(tpot, n)
		}
	}
	average := func(items []neighbor, token bool) float64 {
		var total, weights float64
		for _, item := range items {
			weight := 1 / (item.distance + 0.01)
			value := item.ttft
			if token {
				value = item.tpot
			}
			total += weight * value
			weights += weight
		}
		return total / weights
	}
	p := api.Prediction{TTFT: average(ttft, false)}
	if budget > 1 {
		p.TPOT = average(tpot, true)
	}
	return p, api.Positive(p.TTFT) && (budget == 1 || api.Positive(p.TPOT))
}

func holdout(id string) bool { return sha256.Sum256([]byte(id))[0] < 64 }

// errorOn checks TTFT and TPOT separately so a regression in one target cannot
// be hidden by an improvement in the other. Labels with one token only test TTFT.
func errorOn(r regression, validation []api.Observation) (first, token float64, ok bool) {
	if len(validation) < minValidation {
		return 0, 0, false
	}
	var totalFirst, totalToken float64
	for _, sample := range validation {
		p, ok := r.interpolate(features(sample.Features), int64(sample.Output))
		if !ok {
			return 0, 0, false
		}
		first += math.Abs(p.TTFT - sample.TTFT)
		totalFirst += sample.TTFT
		if sample.Output > 1 {
			actual := (sample.E2E - sample.TTFT) / float64(sample.Output-1)
			token += math.Abs(p.TPOT - actual)
			totalToken += actual
		}
	}
	if totalToken > 0 {
		token /= totalToken
	}
	return first / totalFirst, token, true
}

func validate(candidate, previous regression, validation []api.Observation) bool {
	ttft, tpot, ok := errorOn(candidate, validation)
	if !ok {
		return false
	}
	baseTTFT, baseTPOT, hasPrevious := errorOn(previous, validation)
	if !hasPrevious {
		// Bound aggregate relative error without letting near-zero labels
		// dominate the mixed idle and queued requests in a group.
		return ttft <= 0.5 && tpot <= 0.5
	}
	const errorSlack = 0.01
	return ttft <= baseTTFT*1.05+errorSlack && tpot <= baseTPOT*1.05+errorSlack
}
