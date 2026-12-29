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
	"math"
	"testing"

	"github.com/go-logr/logr"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/internal/scoreindex"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling/decisionhistory"
)

type orderedProbe struct {
	*recordingScorer
	fast, slow  int
	panicOnCall bool
}

func (s *orderedProbe) Score(_ context.Context, _ *fwksched.InferenceRequest, eps []fwksched.Endpoint) map[fwksched.Endpoint]float64 {
	s.slow++
	return map[fwksched.Endpoint]float64{eps[0]: math.NaN(), eps[1]: 2}
}

func (s *orderedProbe) ScoreInto(_ context.Context, _ *fwksched.InferenceRequest, eps []fwksched.Endpoint, dst scoreindex.Scores) {
	s.fast++
	if s.panicOnCall {
		panic("test scorer")
	}
	if len(eps) != 2 || len(dst) != 2 {
		panic("extra candidate leaked")
	}
	if _, ok := eps[0].(*datalayer.ScopedEndpoint); !ok {
		panic("unscoped input")
	}
	dst[0], dst[1] = math.NaN(), 2
}

func (s *orderedProbe) IsIndexedScorer(scorer fwksched.Scorer) bool {
	self, ok := scorer.(*orderedProbe)
	return ok && self == s
}

// Embedding the original implementation also promotes ScoreInto.
type wrappedProbe struct{ *orderedProbe }

func (w *wrappedProbe) Score(ctx context.Context, req *fwksched.InferenceRequest, eps []fwksched.Endpoint) map[fwksched.Endpoint]float64 {
	return w.orderedProbe.Score(ctx, req, eps)
}

func scoredPod(name string) fwksched.Endpoint {
	return fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: fwkdl.ID{Name: name}}, fwkdl.NewMetrics(), fwkdl.NewAttributes())
}

func TestIndexedScorerPreservesPanicGuard(t *testing.T) {
	scorer := &orderedProbe{recordingScorer: &recordingScorer{name: "panics"}, panicOnCall: true}
	picker := &fakePicker{typedName: plugin.TypedName{Type: "fake-picker", Name: "pick"}, selected: 1}
	datalayer.RegisterScopeSpecs([]plugin.Plugin{scorer, picker})
	profile := NewSchedulerProfile().WithScorers(NewWeightedScorer(scorer, 1)).WithPicker(picker)
	defer func() {
		p, ok := recover().(*pluginPanic)
		if !ok || p.plugin != scorer.TypedName() || p.extensionPoint != scorerExtensionPoint {
			t.Errorf("expected guarded scorer panic, got %v", p)
		}
	}()
	if _, err := profile.Run(t.Context(), &fwksched.InferenceRequest{RequestID: "panic", TargetModel: "model"}, []fwksched.Endpoint{scoredPod("a"), scoredPod("b")}); err != nil {
		t.Fatal(err)
	}
}

func TestIndexedScorerMixedProfile(t *testing.T) {
	for _, mode := range []string{"normal", "wrapped", "debug", "history", "tracing", "replaced"} {
		t.Run(mode, func(t *testing.T) {
			ctx := t.Context()
			if mode == "tracing" {
				installSpanRecorder(t)
			}
			if mode == "debug" {
				ctx = log.IntoContext(ctx, logr.New(&messageCaptureSink{}))
			}
			if mode == "history" {
				ctx = decisionhistory.ContextWithCollector(ctx, decisionhistory.NewRecorder(1, 3).Begin("r", "model"))
			}
			a, b, c := scoredPod("a"), scoredPod("b"), scoredPod("extra")
			first := &unscopingScorer{name: "extra", extra: c}
			second := &orderedProbe{recordingScorer: &recordingScorer{name: "ordered"}}
			picker := &fakePicker{typedName: plugin.TypedName{Type: "fake-picker", Name: "pick"}, selected: 1}
			datalayer.RegisterScopeSpecs([]plugin.Plugin{first, second, picker})
			weighted := NewWeightedScorer(second, 3)
			switch mode {
			case "wrapped":
				weighted = NewWeightedScorer(&wrappedProbe{second}, 3)
			case "replaced":
				weighted.Scorer = &wrappedProbe{second}
			}
			profile := NewSchedulerProfile().WithScorers(NewWeightedScorer(first, 2), weighted).WithPicker(picker)
			got, err := profile.Run(ctx, &fwksched.InferenceRequest{RequestID: "r", TargetModel: "model"}, []fwksched.Endpoint{a, b})
			if err != nil {
				t.Fatal(err)
			}
			if second.fast+second.slow != 1 || (second.fast == 1) != (mode == "normal") {
				t.Fatalf("indexed=%d, mapped=%d", second.fast, second.slow)
			}
			if len(got.ScoredCandidates) != 3 {
				t.Fatal("missing extra candidate")
			}
			expected := map[fwksched.Endpoint]float64{a: 2.0 / 3, b: 4.0/3 + 3, c: 2}
			for _, v := range got.ScoredCandidates {
				if want, ok := expected[v.Endpoint]; !ok || v.Score != want {
					t.Fatalf("score = %v want %v", v.Score, want)
				}
			}
		})
	}
}
