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

package loader

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	configapiv1 "github.com/llm-d/llm-d-router/apix/config/v1"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/picker/maxscore"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/profilehandler/single"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/endpointattribute"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling"
)

type overridingScorer struct {
	*endpointattribute.EndpointAttributeScorer
	calls int
}

func (s *overridingScorer) Score(_ context.Context, _ *fwksched.InferenceRequest, eps []fwksched.Endpoint) map[fwksched.Endpoint]float64 {
	s.calls++
	return map[fwksched.Endpoint]float64{eps[1]: 1}
}

func TestScorerWrapperKeepsScoreOverride(t *testing.T) {
	ctx := t.Context()
	h := plugin.NewEppHandle(ctx, nil)
	base, err := endpointattribute.EndpointAttributeScorerFactory("custom", json.NewDecoder(strings.NewReader(defaultQueueScorerParameters)), h)
	if err != nil {
		t.Fatal(err)
	}
	wrapped := &overridingScorer{EndpointAttributeScorer: base.(*endpointattribute.EndpointAttributeScorer)}
	picker := maxscore.NewMaxScorePicker(1)
	h.AddPlugin("custom", wrapped)
	h.AddPlugin("picker", picker)
	h.AddPlugin("single", single.NewSingleProfileHandler())
	datalayer.RegisterScopeSpecs([]plugin.Plugin{wrapped, picker})
	cfg, err := buildSchedulerConfig([]configapiv1.SchedulingProfile{{Name: "default", Plugins: []configapiv1.SchedulingPlugin{{PluginRef: "custom"}, {PluginRef: "picker"}}}}, h)
	if err != nil {
		t.Fatal(err)
	}
	eps := make([]fwksched.Endpoint, 0, 2)
	for _, n := range []string{"a", "b"} {
		eps = append(eps, fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: fwkdl.ID{Name: n}}, fwkdl.NewMetrics(), fwkdl.NewAttributes()))
	}
	result, err := scheduling.NewSchedulerWithConfig(cfg).Schedule(ctx, &fwksched.InferenceRequest{RequestID: "r", TargetModel: "test"}, eps)
	if err != nil {
		t.Fatal(err)
	}
	if got := result.ProfileResults[result.PrimaryProfileName].TargetEndpoints[0].GetMetadata().ID.Name; got != "b" || wrapped.calls != 1 {
		t.Errorf("winner %s, Score calls %d, want b and one call", got, wrapped.calls)
	}
}
