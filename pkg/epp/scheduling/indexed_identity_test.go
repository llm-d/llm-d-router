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

package scheduling

import (
	"context"
	"testing"

	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/endpointattribute"
)

type attrOverride struct {
	*endpointattribute.EndpointAttributeScorer
}

func (attrOverride) Score(context.Context, *fwksched.InferenceRequest, []fwksched.Endpoint) map[fwksched.Endpoint]float64 {
	return nil
}

// Value wrappers with a slice field are not comparable.
type attrValueWrapper struct {
	*endpointattribute.EndpointAttributeScorer
	tags []string
}

type probeValueWrapper struct {
	*orderedProbe
	tags []string
}

func TestIndexedScorerRequiresIdentity(t *testing.T) {
	base := &endpointattribute.EndpointAttributeScorer{}
	probe := &orderedProbe{recordingScorer: &recordingScorer{name: "probe"}}
	cases := []struct {
		name   string
		scorer fwksched.Scorer
		want   bool
	}{
		{name: "built_in", scorer: base, want: true},
		{name: "indexed_probe", scorer: probe, want: true},
		{name: "pointer_override", scorer: &attrOverride{base}},
		{name: "value_override", scorer: attrOverride{base}},
		{name: "non_comparable_value", scorer: attrValueWrapper{base, []string{"x"}}},
		{name: "non_comparable_probe_value", scorer: probeValueWrapper{probe, []string{"x"}}},
		{name: "pointer_wrapper_probe", scorer: &wrappedProbe{probe}},
		{name: "third_party", scorer: &recordingScorer{name: "plain"}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := NewWeightedScorer(tc.scorer, 1).usesIndex(); got != tc.want {
				t.Errorf("usesIndex() = %v, want %v", got, tc.want)
			}
		})
	}
}
