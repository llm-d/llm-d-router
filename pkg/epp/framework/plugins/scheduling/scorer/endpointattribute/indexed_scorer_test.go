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
	"math"
	"testing"

	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

func TestScoreIntoOverwritesAllEntries(t *testing.T) {
	for _, n := range []int{0, 1, 8, 127, 128, 129, 256} {
		endpoints := make([]fwksched.Endpoint, n)
		values := make([]float64, n)
		for i := range endpoints {
			values[i] = 99
			endpoints[i] = newEndpointWithValue(float64(i % 13))
			if i%5 == 0 {
				endpoints[i] = newEndpointWithoutValue()
			}
		}
		for _, algo := range []string{AlgorithmLinearLowerIsBetter, AlgorithmLinearHigherIsBetter} {
			for _, p := range []parameters{adaptiveParams(testAttributeKey), fixedParams(testAttributeKey, 0, 10)} {
				p.Algorithm.Type = algo
				scorer, err := NewEndpointAttributeScorer("test", p)
				if err != nil {
					t.Fatal(err)
				}
				want := scorer.Score(t.Context(), nil, endpoints)
				scorer.ScoreInto(t.Context(), nil, endpoints, values)
				for i, ep := range endpoints {
					v, ok := want[ep]
					if !ok || math.Float64bits(v) != math.Float64bits(values[i]) || i%5 == 0 && values[i] != 0 {
						t.Fatalf("n=%d, index=%d, Score=%v, ScoreInto=%v", n, i, v, values[i])
					}
				}
			}
		}
	}
}
