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

package requestcontrol

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	fcconfig "github.com/llm-d/llm-d-router/pkg/epp/flowcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts/mocks"
	fctypes "github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/types"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

// fakePrefixCache returns a fixed cached-token estimate and records the endpoints it was asked about.
type fakePrefixCache struct {
	cached    int
	calls     int
	endpoints []string
}

func (f *fakePrefixCache) EstimateCachedTokens(_ context.Context, _ *fwksched.InferenceRequest, _ *reqcommon.PromptTokens,
	endpoints []fwksched.Endpoint) int {
	f.calls++
	f.endpoints = f.endpoints[:0]
	for _, ep := range endpoints {
		f.endpoints = append(f.endpoints, ep.GetMetadata().ID.Name)
	}
	return f.cached
}

func roleEndpoint(name, role string) fwkdl.Endpoint {
	md := &fwkdl.EndpointMetadata{Labels: map[string]string{bylabel.RoleLabel: role}}
	md.ID.Name = name
	return fwkdl.NewEndpoint(md, &fwkdl.Metrics{})
}

func tokens(n int) *reqcommon.PromptTokens {
	return &reqcommon.PromptTokens{TokenIDs: make([]uint32, n)}
}

func TestClassifyDecodeOnly(t *testing.T) {
	t.Parallel()
	probe := map[string]string{routing.PreferHeader: routing.PreferIfAvailable}
	pool := []fwkdl.Endpoint{roleEndpoint("p0", bylabel.RolePrefill), roleEndpoint("d0", bylabel.RoleDecode),
		roleEndpoint("d1", bylabel.RoleDecode)}

	shortOnly := &fcconfig.DecodeOnlyAdmission{ShortPromptTokens: 100, NonCachedTokens: 256}
	withCacheHit := func(cached int) (*fcconfig.DecodeOnlyAdmission, *fakePrefixCache) {
		pc := &fakePrefixCache{cached: cached}
		return &fcconfig.DecodeOnlyAdmission{ShortPromptTokens: 100, NonCachedTokens: 256, CacheHitMaxPromptTokens: 4096,
			PrefixCache: pc}, pc
	}

	testCases := []struct {
		name      string
		cfg       *fcconfig.DecodeOnlyAdmission
		cached    int
		headers   map[string]string
		prompt    *reqcommon.PromptTokens
		want      DecodeOnlyClass
		estimated bool
	}{
		{name: "disabled", cfg: nil, headers: probe, prompt: tokens(10)},
		{name: "not_a_probe", cfg: shortOnly, headers: map[string]string{}, prompt: tokens(10)},
		{name: "no_prompt_in_context", cfg: shortOnly, headers: probe},
		{name: "empty_prompt", cfg: shortOnly, headers: probe, prompt: tokens(0)},
		{
			name: "multimodal", cfg: shortOnly, headers: probe,
			prompt: &reqcommon.PromptTokens{TokenIDs: make([]uint32, 10), MultiModalFeatures: []reqcommon.MultiModalFeature{{}}},
		},
		{name: "short_at_bound", cfg: shortOnly, headers: probe, prompt: tokens(100), want: DecodeOnlyClassShort},
		{name: "short_over_bound_no_cache_hit_class", cfg: shortOnly, headers: probe, prompt: tokens(101)},
		{name: "short_wins_before_estimate", cached: 0, headers: probe, prompt: tokens(50), want: DecodeOnlyClassShort},
		{name: "cache_hit", cached: 3900, headers: probe, prompt: tokens(4096), want: DecodeOnlyClassCacheHit, estimated: true},
		{name: "cache_hit_uncached_at_threshold", cached: 3840, headers: probe, prompt: tokens(4096), estimated: true},
		{name: "cache_hit_over_hard_cap", cached: 4097, headers: probe, prompt: tokens(4097)},
		{name: "cache_miss", cached: 0, headers: probe, prompt: tokens(1000), estimated: true},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			cfg := tc.cfg
			var pc *fakePrefixCache
			if cfg == nil && tc.name != "disabled" {
				cfg, pc = withCacheHit(tc.cached)
			}
			ctx := context.Background()
			if tc.prompt != nil {
				ctx = reqcommon.WithPreTokenizedPrompt(ctx, tc.prompt)
			}
			reqCtx := &RequestContext{
				SchedulingRequest: &fwksched.InferenceRequest{RequestID: "r", Headers: tc.headers, FairnessID: "tenant"},
				Request:           &Request{Metadata: map[string]any{}},
			}
			fc := &mockFlowController{outcome: fctypes.QueueOutcomeDispatched}
			ac := NewFlowControlAdmissionController(fc, "pool", &mocks.MockEndpointCandidates{Candidates: pool},
				WithDecodeOnlyAdmission(cfg))

			require.NoError(t, ac.Admit(ctx, reqCtx, 0))

			assert.Equal(t, tc.want, reqCtx.DecodeOnlyAdmissionClass)
			key := fc.request.FlowKey()
			demander, ok := fc.request.(flowcontrol.StageDemander)
			require.True(t, ok)
			// The flow key is the fairness ID in every case: the demand travels with the request, not its key.
			assert.Equal(t, flowcontrol.FlowKey{ID: "tenant", Priority: 0}, key)
			if tc.want == DecodeOnlyClassNone {
				assert.True(t, flowcontrol.NeedsStage(fc.request, flowcontrol.SaturationStagePrefill))
				assert.Nil(t, demander.StageDemand())
			} else {
				assert.False(t, flowcontrol.NeedsStage(fc.request, flowcontrol.SaturationStagePrefill))
				assert.True(t, flowcontrol.NeedsStage(fc.request, flowcontrol.SaturationStageDecode))
			}
			if pc != nil {
				if tc.estimated {
					assert.Equal(t, 1, pc.calls)
					assert.ElementsMatch(t, []string{"d0", "d1"}, pc.endpoints, "the estimate reads decode endpoints only")
				} else {
					assert.Zero(t, pc.calls, "the prefix index is read only for prompts in the cache-hit range")
				}
			}
		})
	}
}

func TestClassifyDecodeOnly_NoDecodeEndpoint(t *testing.T) {
	t.Parallel()
	pc := &fakePrefixCache{cached: 1000}
	cfg := &fcconfig.DecodeOnlyAdmission{NonCachedTokens: 256, CacheHitMaxPromptTokens: 4096, PrefixCache: pc}
	ac := NewFlowControlAdmissionController(&mockFlowController{}, "pool",
		&mocks.MockEndpointCandidates{Candidates: []fwkdl.Endpoint{roleEndpoint("p0", bylabel.RolePrefill)}},
		WithDecodeOnlyAdmission(cfg))
	ctx := reqcommon.WithPreTokenizedPrompt(context.Background(), tokens(1000))
	reqCtx := &RequestContext{
		SchedulingRequest: &fwksched.InferenceRequest{Headers: map[string]string{routing.PreferHeader: routing.PreferIfAvailable}},
		Request:           &Request{Metadata: map[string]any{}},
	}
	assert.Equal(t, DecodeOnlyClassNone, ac.classifyDecodeOnly(ctx, reqCtx, 0))
	assert.Zero(t, pc.calls)
}

// gateReportingFlowController is a mockFlowController that reports whether prefill alone gates a band: every band
// when gated is set, or only the bands in gatedBands.
type gateReportingFlowController struct {
	mockFlowController
	gated      bool
	gatedBands []int
}

func (g *gateReportingFlowController) PrefillGated(priority int) bool {
	return g.gated || slices.Contains(g.gatedBands, priority)
}

func cacheHitProbe(t *testing.T, pool []fwkdl.Endpoint, fc flowController, pc *fakePrefixCache,
	preview func(context.Context, *fwksched.InferenceRequest, []fwksched.Endpoint) []fwksched.Endpoint) DecodeOnlyClass {
	t.Helper()
	cfg := &fcconfig.DecodeOnlyAdmission{NonCachedTokens: 256, CacheHitMaxPromptTokens: 4096, PrefixCache: pc}
	ac := NewFlowControlAdmissionController(fc, "pool", &mocks.MockEndpointCandidates{Candidates: pool}, WithDecodeOnlyAdmission(cfg))
	if preview != nil {
		ac.usePreviewScreen(preview)
	}
	ctx := reqcommon.WithPreTokenizedPrompt(context.Background(), tokens(1000))
	reqCtx := &RequestContext{
		SchedulingRequest: &fwksched.InferenceRequest{Headers: map[string]string{routing.PreferHeader: routing.PreferIfAvailable}},
		Request:           &Request{Metadata: map[string]any{}},
	}
	return ac.classifyDecodeOnly(ctx, reqCtx, 0)
}

// The index is read only while prefill alone gates a band, the only state in which the class changes where the
// probe waits.
func TestClassifyDecodeOnly_EstimatesOnlyWhilePrefillGates(t *testing.T) {
	t.Parallel()
	pool := []fwkdl.Endpoint{roleEndpoint("p0", bylabel.RolePrefill), roleEndpoint("d0", bylabel.RoleDecode)}
	pc := &fakePrefixCache{cached: 1000}
	assert.Equal(t, DecodeOnlyClassNone, cacheHitProbe(t, pool, &gateReportingFlowController{}, pc, nil))
	assert.Zero(t, pc.calls, "nothing to gain from the estimate while prefill gates nothing")
	assert.Equal(t, DecodeOnlyClassCacheHit, cacheHitProbe(t, pool, &gateReportingFlowController{gated: true}, pc, nil))
	assert.Equal(t, 1, pc.calls)

	// Only the probe's own band matters: prefill gating another band does not change where this one waits.
	pc = &fakePrefixCache{cached: 1000}
	assert.Equal(t, DecodeOnlyClassNone, cacheHitProbe(t, pool, &gateReportingFlowController{gatedBands: []int{-5}}, pc, nil))
	assert.Zero(t, pc.calls, "the probe's band (0) is not gated")
	assert.Equal(t, DecodeOnlyClassCacheHit, cacheHitProbe(t, pool, &gateReportingFlowController{gatedBands: []int{0}}, pc, nil))
}

// The estimate reads only the decode endpoints the screeners can say, before admission, they will keep.
func TestClassifyDecodeOnly_PreviewScreen(t *testing.T) {
	t.Parallel()
	pool := []fwkdl.Endpoint{roleEndpoint("d0", bylabel.RoleDecode), roleEndpoint("d1", bylabel.RoleDecode)}
	keepD1 := func(_ context.Context, _ *fwksched.InferenceRequest, eps []fwksched.Endpoint) []fwksched.Endpoint {
		var kept []fwksched.Endpoint
		for _, ep := range eps {
			if ep.GetMetadata().ID.Name == "d1" {
				kept = append(kept, ep)
			}
		}
		return kept
	}
	pc := &fakePrefixCache{cached: 1000}
	assert.Equal(t, DecodeOnlyClassCacheHit, cacheHitProbe(t, pool, &mockFlowController{}, pc, keepD1))
	assert.Equal(t, []string{"d1"}, pc.endpoints)

	none := func(context.Context, *fwksched.InferenceRequest, []fwksched.Endpoint) []fwksched.Endpoint { return nil }
	pc = &fakePrefixCache{cached: 1000}
	assert.Equal(t, DecodeOnlyClassNone, cacheHitProbe(t, pool, &mockFlowController{}, pc, none))
	assert.Zero(t, pc.calls, "no endpoint is left to hold the prefix")
}

// BenchmarkClassifyDecodeOnly measures the classification a conditional-decode probe pays before admission: a short
// prompt, and a prompt in the cache-hit range over 16 decode endpoints with and without prefill gating a band. The
// estimate itself is stubbed here; BenchmarkEstimateCachedTokens measures it against a real index.
func BenchmarkClassifyDecodeOnly(b *testing.B) {
	probe := map[string]string{routing.PreferHeader: routing.PreferIfAvailable}
	pool := make([]fwkdl.Endpoint, 0, 17)
	pool = append(pool, roleEndpoint("p0", bylabel.RolePrefill))
	for i := range 16 {
		pool = append(pool, roleEndpoint(fmt.Sprintf("d%d", i), bylabel.RoleDecode))
	}
	for _, tc := range []struct {
		name   string
		tokens int
		gated  bool
	}{
		{name: "short", tokens: 64, gated: true},
		{name: "cache_hit_range/prefill_gated", tokens: 2048, gated: true},
		{name: "cache_hit_range/not_gated", tokens: 2048},
	} {
		b.Run(tc.name, func(b *testing.B) {
			cfg := &fcconfig.DecodeOnlyAdmission{ShortPromptTokens: 128, NonCachedTokens: 256, CacheHitMaxPromptTokens: 4096,
				PrefixCache: &fakePrefixCache{cached: 2000}}
			ac := NewFlowControlAdmissionController(&gateReportingFlowController{gated: tc.gated}, "pool",
				&mocks.MockEndpointCandidates{Candidates: pool}, WithDecodeOnlyAdmission(cfg))
			ctx := reqcommon.WithPreTokenizedPrompt(context.Background(), tokens(tc.tokens))
			reqCtx := &RequestContext{
				SchedulingRequest: &fwksched.InferenceRequest{Headers: probe},
				Request:           &Request{Metadata: map[string]any{}},
			}
			b.ReportAllocs()
			for b.Loop() {
				ac.classifyDecodeOnly(ctx, reqCtx, 0)
			}
		})
	}
}

func TestDecodeOnlyOutcome(t *testing.T) {
	t.Parallel()
	testCases := []struct {
		name     string
		admitted bool
		reason   string
		err      error
		want     string
	}{
		{name: "rejected", err: errcommon.Error{Code: errcommon.ResourceExhausted}, want: metrics.DecodeOnlyOutcomeRejected},
		{name: "served", admitted: true, want: metrics.DecodeOnlyOutcomeServed},
		{name: "cache_miss_answer", admitted: true, reason: AnswerReasonCacheMiss, want: metrics.DecodeOnlyOutcomeMiss},
		{name: "no_gate_plugin", admitted: true, err: errcommon.Error{Code: errcommon.PreconditionFailed}, want: metrics.DecodeOnlyOutcomeMiss},
		{name: "error", admitted: true, err: errors.New("boom"), want: metrics.DecodeOnlyOutcomeError},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			reqCtx := &RequestContext{FlowControlAdmitted: tc.admitted, AnswerReason: tc.reason}
			assert.Equal(t, tc.want, decodeOnlyOutcome(reqCtx, tc.err))
		})
	}
}
