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
	"context"

	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/internal/scoreindex"
)

// indexedScorer can write one score per input endpoint in order. ScoreInto
// must overwrite every slot, retain no slices and agree with Score.
type indexedScorer interface {
	ScoreInto(context.Context, *fwksched.InferenceRequest, []fwksched.Endpoint, scoreindex.Scores)
	// IsIndexedScorer reports whether scorer is the receiver. A type that
	// embeds the receiver to override Score inherits both methods but is a
	// different scorer.
	IsIndexedScorer(scorer fwksched.Scorer) bool
}

// NewWeightedScorer initializes a new WeightedScorer and returns its pointer.
func NewWeightedScorer(scorer fwksched.Scorer, weight float64) *WeightedScorer {
	return &WeightedScorer{
		Scorer: scorer,
		weight: weight,
	}
}

// WeightedScorer is a struct that encapsulates a scorer with its weight.
type WeightedScorer struct {
	fwksched.Scorer
	weight float64
}

// Checked on each use because the exported Scorer can be replaced.
func (s *WeightedScorer) usesIndex() bool {
	indexed, ok := s.Scorer.(indexedScorer)
	return ok && indexed.IsIndexedScorer(s.Scorer)
}

// Weight returns the weight of the scorer.
func (s *WeightedScorer) Weight() float64 {
	return s.weight
}
