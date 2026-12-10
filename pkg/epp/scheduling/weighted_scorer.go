/*
Copyright 2025 The Kubernetes Authors.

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

package scheduling

import (
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

// NewWeightedScorer initializes a new WeightedScorer and returns its pointer.
func NewWeightedScorer(scorer fwksched.Scorer, weight float64) *WeightedScorer {
	pickTimeScorer, ok := scorer.(fwksched.PickTimeScorer)
	return &WeightedScorer{
		Scorer: scorer,
		weight: weight,
		atPick: ok && pickTimeScorer.ScoreAtPick(),
	}
}

// WeightedScorer is a struct that encapsulates a scorer with its weight.
type WeightedScorer struct {
	fwksched.Scorer
	weight float64
	// atPick is computed once at construction: whether the wrapped scorer
	// runs at pick time. Cached so the per-request scoring loop does not
	// repeat the PickTimeScorer interface assertion.
	atPick bool
}

// Weight returns the weight of the scorer.
func (s *WeightedScorer) Weight() float64 {
	return s.weight
}

// scoresAtPick reports whether the wrapped scorer runs at pick time, inside
// the profile's pick critical section (see fwksched.PickTimeScorer).
func (s *WeightedScorer) scoresAtPick() bool {
	return s.atPick
}
