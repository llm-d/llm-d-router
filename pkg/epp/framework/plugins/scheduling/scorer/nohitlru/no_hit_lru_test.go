/*
Copyright 2025 The llm-d Authors.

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

package nohitlru_test

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	k8stypes "k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/sets"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/nohitlru"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/prefix"
	"github.com/llm-d/llm-d-router/test/utils"
)

var _ plugin.Handle = &fakeHandle{}

type fakeHandle struct {
	ctx                context.Context
	plugins            map[string]plugin.Plugin
	crossReplicaSyncer plugin.Plugin
}

func newFakeHandle(ctx context.Context) *fakeHandle {
	return &fakeHandle{ctx: ctx, plugins: map[string]plugin.Plugin{}}
}

func (h *fakeHandle) Context() context.Context {
	return h.ctx
}

func (h *fakeHandle) Plugin(name string) plugin.Plugin {
	return h.plugins[name]
}

func (h *fakeHandle) AddPlugin(name string, plugin plugin.Plugin) {
	h.plugins[name] = plugin
}

func (h *fakeHandle) GetAllPlugins() []plugin.Plugin {
	result := make([]plugin.Plugin, 0, len(h.plugins))
	for _, plugin := range h.plugins {
		result = append(result, plugin)
	}
	return result
}

func (h *fakeHandle) GetAllPluginsWithNames() map[string]plugin.Plugin {
	return h.plugins
}

func (h *fakeHandle) PodList() []k8stypes.NamespacedName {
	return make([]k8stypes.NamespacedName, 0)
}

func (h *fakeHandle) Metrics() plugin.MetricsRecorder {
	return nil
}

func (h *fakeHandle) CrossReplicaSyncer() plugin.Plugin {
	return h.crossReplicaSyncer
}

func (h *fakeHandle) SetCrossReplicaSyncer(syncer plugin.Plugin) {
	h.crossReplicaSyncer = syncer
}

func (h *fakeHandle) RefreshMetricsInterval() time.Duration {
	return 0
}

type stubPlugin struct {
	name plugin.TypedName
}

func (p *stubPlugin) TypedName() plugin.TypedName {
	return p.name
}

// newCold returns an endpoint without any prefix-cache match info (cold).
func newCold(name string) scheduling.Endpoint {
	return scheduling.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: name}},
		&fwkdl.Metrics{},
		nil,
	)
}

// newColdNS returns a cold endpoint in the "default" namespace.
func newColdNS(name string) scheduling.Endpoint {
	return scheduling.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: name, Namespace: "default"}},
		&fwkdl.Metrics{},
		nil,
	)
}

// newWarm returns an endpoint with prefix-cache match info indicating a cache hit.
func newWarm(name string) scheduling.Endpoint {
	ep := newCold(name)
	ep.Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(5, 10, 1))
	return ep
}

func TestNoHitLRUFactoryDependencyValidation(t *testing.T) {
	tests := []struct {
		name         string
		handle       *fakeHandle
		params       map[string]any
		expectError  bool
		errorMessage string
	}{
		{
			name:        "missing prefix cache plugin - should work as optimization",
			handle:      newFakeHandle(utils.NewTestContext(t)),
			expectError: false,
		},
		{
			name: "prefix plugin present - should work",
			handle: func() *fakeHandle {
				h := newFakeHandle(utils.NewTestContext(t))
				h.AddPlugin(prefix.PrefixCacheScorerPluginType, &stubPlugin{name: plugin.TypedName{Type: prefix.PrefixCacheScorerPluginType, Name: prefix.PrefixCacheScorerPluginType}})
				return h
			}(),
			expectError: false,
		},
	}

	for _, tt := range tests {
		// Marshal params if provided
		var raw json.RawMessage
		if tt.params != nil {
			bytes, err := json.Marshal(tt.params)
			if err != nil {
				t.Fatalf("failed to marshal parameters: %v", err)
			}
			raw = bytes
		}

		plugin, err := nohitlru.Factory("test", plugin.StrictDecoder(raw), tt.handle)
		if tt.expectError {
			if err == nil {
				t.Fatalf("expected error for case %q, got none", tt.name)
			}
			if tt.errorMessage != "" && !strings.Contains(err.Error(), tt.errorMessage) {
				t.Fatalf("error message mismatch for case %q: %v", tt.name, err)
			}
			continue
		}

		if err != nil {
			t.Fatalf("unexpected error for case %q: %v", tt.name, err)
		}
		if plugin == nil {
			t.Fatalf("expected plugin instance for case %q", tt.name)
		}
	}
}

func TestNoHitLRUScorer(t *testing.T) {
	// Each test case creates its own endpoints to avoid cross-test attribute pollution.
	tests := []struct {
		name        string
		scorer      scheduling.Scorer
		req         *scheduling.InferenceRequest
		input       func() []scheduling.Endpoint
		wantScores  func([]scheduling.Endpoint) map[scheduling.Endpoint]float64
		description string
	}{
		{
			name:   "cold request - all endpoints never used",
			scorer: nohitlru.NewNoHitLRU(utils.NewTestContext(t), nohitlru.NoHitLRUType, nil),
			req: &scheduling.InferenceRequest{
				TargetModel: "test-model",
			},
			input: func() []scheduling.Endpoint {
				return []scheduling.Endpoint{newCold("pod-a"), newCold("pod-b"), newCold("pod-c")}
			},
			wantScores: func(eps []scheduling.Endpoint) map[scheduling.Endpoint]float64 {
				return map[scheduling.Endpoint]float64{
					eps[0]: 1.0,
					eps[1]: 0.5,
					eps[2]: 0.0,
				}
			},
			description: "Never-used endpoints should get high scores for cold requests",
		},
		{
			name:   "cache hit - neutral scores",
			scorer: nohitlru.NewNoHitLRU(utils.NewTestContext(t), nohitlru.NoHitLRUType, nil),
			req: &scheduling.InferenceRequest{
				TargetModel: "test-model",
			},
			input: func() []scheduling.Endpoint {
				// At least one warm endpoint signals a cache hit.
				return []scheduling.Endpoint{newWarm("pod-a"), newCold("pod-b"), newCold("pod-c")}
			},
			wantScores: func(eps []scheduling.Endpoint) map[scheduling.Endpoint]float64 {
				return map[scheduling.Endpoint]float64{
					eps[0]: 0.5,
					eps[1]: 0.5,
					eps[2]: 0.5,
				}
			},
			description: "Cache hits should return neutral scores",
		},
		{
			name:   "lower_tier_cache_hit_neutral_scores",
			scorer: nohitlru.NewNoHitLRU(utils.NewTestContext(t), nohitlru.NoHitLRUType, nil),
			req: &scheduling.InferenceRequest{
				TargetModel: "test-model",
			},
			input: func() []scheduling.Endpoint {
				// One block cached in cpu_pinned (weight 0.8): the precise producer
				// floors the weighted match to 0 and sets one unweighted cached block.
				warm := newCold("pod-a")
				warm.Put(attrprefix.PrefixCacheMatchInfoDataKey,
					attrprefix.NewPrefixCacheMatchInfo(0, 10, 1).WithCachedBlockCount(1))
				return []scheduling.Endpoint{warm, newCold("pod-b"), newCold("pod-c")}
			},
			wantScores: func(eps []scheduling.Endpoint) map[scheduling.Endpoint]float64 {
				return map[scheduling.Endpoint]float64{
					eps[0]: 0.5,
					eps[1]: 0.5,
					eps[2]: 0.5,
				}
			},
			description: "A hit held only in a lower-weight tier should return neutral scores",
		},
		{
			name:   "single endpoint - max score",
			scorer: nohitlru.NewNoHitLRU(utils.NewTestContext(t), nohitlru.NoHitLRUType, nil),
			req: &scheduling.InferenceRequest{
				TargetModel: "test-model",
			},
			input: func() []scheduling.Endpoint {
				return []scheduling.Endpoint{newCold("pod-a")}
			},
			wantScores: func(eps []scheduling.Endpoint) map[scheduling.Endpoint]float64 {
				return map[scheduling.Endpoint]float64{eps[0]: 1.0}
			},
			description: "Single endpoint should get maximum score",
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			eps := test.input()
			want := test.wantScores(eps)
			got := test.scorer.Score(utils.NewTestContext(t), test.req, eps)
			if diff := cmp.Diff(want, got); diff != "" {
				t.Errorf("%s: Unexpected output (-want +got): %v", test.description, diff)
			}
		})
	}
}

func TestNoHitLRUBasicFunctionality(t *testing.T) {
	ctx := utils.NewTestContext(t)
	scorer := nohitlru.NewNoHitLRU(ctx, nohitlru.NoHitLRUType, nil)

	endpointA := newCold("pod-a")
	endpointB := newCold("pod-b")
	endpoints := []scheduling.Endpoint{endpointA, endpointB}

	// Cold request (no attributes): should not crash and should return valid scores.
	scores := scorer.Score(ctx, &scheduling.InferenceRequest{}, endpoints)

	if len(scores) != 2 {
		t.Errorf("Expected 2 scores, got %d", len(scores))
	}

	for endpoint, score := range scores {
		if score < 0 || score > 1 {
			t.Errorf("Invalid score %f for endpoint %s", score, endpoint.GetMetadata().ID.String())
		}
	}

	if scores[endpointA] == scores[endpointB] {
		t.Errorf("Expected different scores for different endpoints, both got %f", scores[endpointA])
	}
}

func TestNoPrefixCacheStateFound(t *testing.T) {
	ctx := utils.NewTestContext(t)
	scorer := nohitlru.NewNoHitLRU(ctx, nohitlru.NoHitLRUType, nil)

	// No attributes on the endpoint → treated as cold request.
	endpointA := newCold("pod-a")
	endpoints := []scheduling.Endpoint{endpointA}

	scores := scorer.Score(ctx, &scheduling.InferenceRequest{}, endpoints)

	if scores[endpointA] != 1.0 {
		t.Errorf("No prefix cache attributes should result in cold request scoring (expected 1.0, got %f).", scores[endpointA])
	}
}

func TestNoHitLRUPreferLeastRecentlyUsedAfterColdRequests(t *testing.T) {
	ctx := utils.NewTestContext(t)
	scorer := nohitlru.NewNoHitLRU(ctx, nohitlru.NoHitLRUType, nil)

	// Shared cold endpoints — no PrefixCacheMatchInfo attributes.
	endpointA := newColdNS("pod-a")
	endpointB := newColdNS("pod-b")
	endpointC := newColdNS("pod-c")
	endpoints := []scheduling.Endpoint{endpointA, endpointB, endpointC}

	primaryProfile := "primary-profile"

	// warmEndpoints returns a fresh slice with at least one endpoint carrying cache-hit attributes.
	// The NamespacedName matches the cold endpoints, so LRU tracking is shared.
	warmEndpoints := func() []scheduling.Endpoint {
		w := scheduling.NewEndpoint(
			&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod-a", Namespace: "default"}},
			&fwkdl.Metrics{},
			nil,
		)
		w.Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(5, 10, 1))
		return []scheduling.Endpoint{w, endpointB, endpointC}
	}

	requestToEndpoint := func(target scheduling.Endpoint) *scheduling.SchedulingResult {
		return &scheduling.SchedulingResult{
			PrimaryProfileName: primaryProfile,
			ProfileResults: map[string]*scheduling.ProfileRunResult{
				primaryProfile: {
					TargetEndpoints: []scheduling.Endpoint{target},
				},
			},
		}
	}

	assertHighestScoredPod := func(expectedEndpoint scheduling.Endpoint, testName string) {
		t.Helper()
		coldReq := &scheduling.InferenceRequest{RequestID: testName + "-scoring-check"}
		scores := scorer.Score(ctx, coldReq, endpoints)

		highestScore := -1.0
		var highestEndpoint scheduling.Endpoint
		for endpoint, score := range scores {
			if score > highestScore {
				highestScore = score
				highestEndpoint = endpoint
			}
		}

		if highestEndpoint.GetMetadata().ID.String() != expectedEndpoint.GetMetadata().ID.String() {
			t.Fatalf("expected %s to have highest score for LRU behavior, but %s had highest score (%f). All scores: %+v",
				expectedEndpoint.GetMetadata().ID.String(),
				highestEndpoint.GetMetadata().ID.String(),
				highestScore,
				scores)
		}
	}

	t.Run("initial cold request seeds cache", func(_ *testing.T) {
		coldReqA := &scheduling.InferenceRequest{RequestID: "cold-1"}
		scorer.Score(ctx, coldReqA, endpoints)
		_ = scorer.PreRequest(ctx, coldReqA, requestToEndpoint(endpointA))
		assertHighestScoredPod(endpointB, "after-endpointA-used")
	})

	t.Run("unused endpoints rank above existing ones", func(t *testing.T) {
		coldReqCheck := &scheduling.InferenceRequest{RequestID: "cold-check"}
		coldScores := scorer.Score(ctx, coldReqCheck, endpoints)
		if coldScores[endpointB] <= coldScores[endpointA] {
			t.Fatalf("expected endpoint-b to outrank endpoint-a after endpoint-a handled previous cold request, scores=%+v", coldScores)
		}
		if coldScores[endpointB] != 1.0 {
			t.Fatalf("expected endpoint-b to score 1.0, scores=%+v", coldScores)
		}
		if coldScores[endpointC] != 0.5 {
			t.Fatalf("expected endpoint-c to score 0.5, scores=%+v", coldScores)
		}
	})

	t.Run("warm request leaves LRU untouched", func(t *testing.T) {
		warmReq := &scheduling.InferenceRequest{RequestID: "warm-1"}
		warmScores := scorer.Score(ctx, warmReq, warmEndpoints())
		for _, score := range warmScores {
			if score != 0.5 {
				t.Fatalf("expected neutral score for warm request, got %f", score)
			}
		}
		_ = scorer.PreRequest(ctx, warmReq, requestToEndpoint(endpointB))
		postWarmReq := &scheduling.InferenceRequest{RequestID: "cold-after-warm"}
		postWarmScores := scorer.Score(ctx, postWarmReq, endpoints)
		if postWarmScores[endpointB] <= postWarmScores[endpointA] {
			t.Fatalf("expected warm request to leave ordering unchanged, scores=%+v", postWarmScores)
		}
	})

	t.Run("second cold request rotates to endpointB", func(_ *testing.T) {
		coldReqB := &scheduling.InferenceRequest{RequestID: "cold-2"}
		scorer.Score(ctx, coldReqB, endpoints)
		_ = scorer.PreRequest(ctx, coldReqB, requestToEndpoint(endpointB))
		assertHighestScoredPod(endpointC, "after-endpointB-used")
	})

	t.Run("third cold request rotates back to endpointA", func(_ *testing.T) {
		coldReqC := &scheduling.InferenceRequest{RequestID: "cold-3"}
		scorer.Score(ctx, coldReqC, endpoints)
		_ = scorer.PreRequest(ctx, coldReqC, requestToEndpoint(endpointC))
		assertHighestScoredPod(endpointA, "after-endpointC-used")
	})
}

func TestNoHitLRUEdgeCases(t *testing.T) {
	ctx := utils.NewTestContext(t)
	scorer := nohitlru.NewNoHitLRU(ctx, nohitlru.NoHitLRUType, nil)

	t.Run("empty endpoints list", func(t *testing.T) {
		emptyEndpoints := []scheduling.Endpoint{}
		scores := scorer.Score(ctx, &scheduling.InferenceRequest{}, emptyEndpoints)
		if len(scores) != 0 {
			t.Errorf("Expected empty scores for empty endpoints list, got %d scores", len(scores))
		}
	})

	t.Run("nil endpoints list", func(t *testing.T) {
		scores := scorer.Score(ctx, &scheduling.InferenceRequest{}, nil)
		if scores == nil {
			t.Errorf("Expected non-nil scores map for nil endpoints list")
		}
		if len(scores) != 0 {
			t.Errorf("Expected empty scores for nil endpoints list, got %d scores", len(scores))
		}
	})

	t.Run("single endpoint returns 1.0", func(t *testing.T) {
		endpoints := []scheduling.Endpoint{newCold("pod-a")}
		scores := scorer.Score(ctx, &scheduling.InferenceRequest{}, endpoints)
		if scores[endpoints[0]] != 1.0 {
			t.Errorf("Expected single endpoint to get score 1.0, got %f", scores[endpoints[0]])
		}
	})
}

func TestNoHitLRUPrefillDecodeTracking(t *testing.T) {
	// Prefill worker endpoints
	prefillEndpointA := newColdNS("prefill-a")
	prefillEndpointB := newColdNS("prefill-b")

	// Decode worker endpoints
	decodeEndpointA := newColdNS("decode-a")
	decodeEndpointB := newColdNS("decode-b")

	prefillEndpoints := []scheduling.Endpoint{prefillEndpointA, prefillEndpointB}
	decodeEndpoints := []scheduling.Endpoint{decodeEndpointA, decodeEndpointB}

	ctx := context.Background()

	t.Run("P/D scenario - both profiles tracked separately", func(t *testing.T) {
		scorer := nohitlru.NewNoHitLRU(ctx, nohitlru.NoHitLRUType, nil)

		// First cold request with P/D (no attributes = cold).
		req1 := &scheduling.InferenceRequest{RequestID: "pd-request-1"}
		scorer.Score(ctx, req1, append(prefillEndpoints, decodeEndpoints...))

		pdResult := &scheduling.SchedulingResult{
			PrimaryProfileName: "decode",
			PrefillProfileName: "prefill",
			ProfileResults: map[string]*scheduling.ProfileRunResult{
				"prefill": {
					TargetEndpoints: []scheduling.Endpoint{prefillEndpointA},
				},
				"decode": {
					TargetEndpoints: []scheduling.Endpoint{decodeEndpointA},
				},
			},
		}
		_ = scorer.PreRequest(ctx, req1, pdResult)

		req2 := &scheduling.InferenceRequest{RequestID: "pd-request-2"}
		prefillScores := scorer.Score(ctx, req2, prefillEndpoints)
		decodeScores := scorer.Score(ctx, req2, decodeEndpoints)

		if prefillScores[prefillEndpointB] <= prefillScores[prefillEndpointA] {
			t.Errorf("Expected prefill-b to score higher than prefill-a after prefill-a was used: %+v", prefillScores)
		}

		if decodeScores[decodeEndpointB] <= decodeScores[decodeEndpointA] {
			t.Errorf("Expected decode-b to score higher than decode-a after decode-a was used: %+v", decodeScores)
		}
	})

	t.Run("non-P/D scenario - only primary profile exists", func(t *testing.T) {
		req := &scheduling.InferenceRequest{RequestID: "non-pd-request"}
		scorer := nohitlru.NewNoHitLRU(ctx, nohitlru.NoHitLRUType, nil)
		scorer.Score(ctx, req, decodeEndpoints)

		result := &scheduling.SchedulingResult{
			PrimaryProfileName: "decode",
			ProfileResults: map[string]*scheduling.ProfileRunResult{
				"decode": {
					TargetEndpoints: []scheduling.Endpoint{decodeEndpointA},
				},
			},
		}
		_ = scorer.PreRequest(ctx, req, result)

		req2 := &scheduling.InferenceRequest{RequestID: "non-pd-request-2"}
		scores := scorer.Score(ctx, req2, decodeEndpoints)

		if scores[decodeEndpointB] <= scores[decodeEndpointA] {
			t.Errorf("Expected decode-b to score higher than decode-a: %+v", scores)
		}
	})

	t.Run("nil scheduling result - graceful handling", func(_ *testing.T) {
		req := &scheduling.InferenceRequest{RequestID: "nil-result"}
		scorer := nohitlru.NewNoHitLRU(ctx, nohitlru.NoHitLRUType, nil)
		scorer.Score(ctx, req, decodeEndpoints)
		_ = scorer.PreRequest(ctx, req, nil)
	})

	t.Run("empty profile results - graceful handling", func(_ *testing.T) {
		req := &scheduling.InferenceRequest{RequestID: "empty-results"}
		scorer := nohitlru.NewNoHitLRU(ctx, nohitlru.NoHitLRUType, nil)
		scorer.Score(ctx, req, decodeEndpoints)

		result := &scheduling.SchedulingResult{
			PrimaryProfileName: "decode",
			ProfileResults:     map[string]*scheduling.ProfileRunResult{},
		}
		_ = scorer.PreRequest(ctx, req, result)
	})

	// The decode profile scores first, then the prefill profile, each with its
	// own candidates. Only the target of a profile that saw no cache hit joins
	// the LRU.
	stageTests := []struct {
		name               string
		decodeMatchBlocks  int
		prefillMatchBlocks int
		want               []string
	}{
		{name: "cold_decode_cached_prefill", prefillMatchBlocks: 5, want: []string{"default/decode-a"}},
		{name: "cached_decode_cold_prefill", decodeMatchBlocks: 5, want: []string{"default/prefill-a"}},
	}
	for _, tt := range stageTests {
		t.Run(tt.name, func(t *testing.T) {
			scorer := nohitlru.NewNoHitLRU(ctx, nohitlru.NoHitLRUType, nil)
			decodeA, decodeB := newColdNS("decode-a"), newColdNS("decode-b")
			prefillA, prefillB := newColdNS("prefill-a"), newColdNS("prefill-b")
			decodeA.Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(tt.decodeMatchBlocks, 10, 1))
			prefillA.Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(tt.prefillMatchBlocks, 10, 1))

			req := &scheduling.InferenceRequest{RequestID: tt.name}
			scorer.Score(ctx, req, []scheduling.Endpoint{decodeA, decodeB})
			scorer.Score(ctx, req, []scheduling.Endpoint{prefillA, prefillB})
			_ = scorer.PreRequest(ctx, req, &scheduling.SchedulingResult{
				PrimaryProfileName: "decode",
				PrefillProfileName: "prefill",
				ProfileResults: map[string]*scheduling.ProfileRunResult{
					"decode":  {TargetEndpoints: []scheduling.Endpoint{decodeA}},
					"prefill": {TargetEndpoints: []scheduling.Endpoint{prefillA}},
				},
			})

			if diff := cmp.Diff(tt.want, dumpLRU(t, scorer).Endpoints); diff != "" {
				t.Errorf("LRU after P/D request (-want +got):\n%s", diff)
			}
		})
	}
}

func TestNoHitLRUEndpointInBothProfiles(t *testing.T) {
	ctx := utils.NewTestContext(t)
	scorer := nohitlru.NewNoHitLRU(ctx, nohitlru.NoHitLRUType, nil)
	// A prefill-decode pod is a candidate in both profiles. The decode profile
	// sees no cache hit and picks it; the prefill profile sees a hit on
	// prefill-a and picks prefill-a.
	shared := newColdNS("pd-a")
	decodeB := newColdNS("decode-b")
	prefillA := newColdNS("prefill-a")
	prefillA.Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(5, 10, 1))

	req := &scheduling.InferenceRequest{RequestID: "pd-shared"}
	scorer.Score(ctx, req, []scheduling.Endpoint{shared, decodeB})
	scorer.Score(ctx, req, []scheduling.Endpoint{shared, prefillA})
	_ = scorer.PreRequest(ctx, req, &scheduling.SchedulingResult{
		PrimaryProfileName: "decode",
		PrefillProfileName: "prefill",
		ProfileResults: map[string]*scheduling.ProfileRunResult{
			"decode":  {TargetEndpoints: []scheduling.Endpoint{shared}},
			"prefill": {TargetEndpoints: []scheduling.Endpoint{prefillA}},
		},
	})

	if diff := cmp.Diff([]string{"default/pd-a"}, dumpLRU(t, scorer).Endpoints); diff != "" {
		t.Errorf("LRU after P/D request (-want +got):\n%s", diff)
	}
}

func TestNoHitLRURanksUsedEndpointsAmongCandidates(t *testing.T) {
	ctx := utils.NewTestContext(t)

	t.Run("LRU tracks endpoints that are not candidates", func(t *testing.T) {
		scorer := nohitlru.NewNoHitLRU(ctx, nohitlru.NoHitLRUType, nil)
		endpointA := newColdNS("pod-a")
		endpointB := newColdNS("pod-b")
		endpointC := newColdNS("pod-c")
		// pod-old-1 and pod-old-2 served cold requests before they left the pool.
		seeds := []scheduling.Endpoint{newColdNS("pod-old-1"), newColdNS("pod-old-2"), endpointA, endpointB, endpointC}
		for i, endpoint := range seeds {
			seedCold(ctx, scorer, endpoint, fmt.Sprintf("seed-%d", i))
		}

		got := scorer.Score(ctx, &scheduling.InferenceRequest{RequestID: "cold"}, []scheduling.Endpoint{endpointA, endpointB, endpointC})
		want := map[scheduling.Endpoint]float64{endpointA: 1.0, endpointB: 0.5, endpointC: 0.0}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("Unexpected scores (-want +got): %v", diff)
		}
	})

	t.Run("prefill and decode profiles share the LRU", func(t *testing.T) {
		scorer := nohitlru.NewNoHitLRU(ctx, nohitlru.NoHitLRUType, nil)
		prefillA := newColdNS("prefill-a")
		prefillB := newColdNS("prefill-b")
		decodeA := newColdNS("decode-a")
		decodeB := newColdNS("decode-b")
		for i, pair := range [][]scheduling.Endpoint{{prefillA, decodeA}, {prefillB, decodeB}} {
			req := &scheduling.InferenceRequest{RequestID: fmt.Sprintf("pd-%d", i)}
			scorer.Score(ctx, req, pair)
			_ = scorer.PreRequest(ctx, req, &scheduling.SchedulingResult{
				PrimaryProfileName: "decode",
				ProfileResults: map[string]*scheduling.ProfileRunResult{
					"prefill": {TargetEndpoints: []scheduling.Endpoint{pair[0]}},
					"decode":  {TargetEndpoints: []scheduling.Endpoint{pair[1]}},
				},
			})
		}

		got := scorer.Score(ctx, &scheduling.InferenceRequest{RequestID: "prefill-cold"}, []scheduling.Endpoint{prefillA, prefillB})
		want := map[scheduling.Endpoint]float64{prefillA: 1.0, prefillB: 0.0}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("Unexpected prefill scores (-want +got): %v", diff)
		}
	})
}

// dumpedLRUState mirrors the unexported noHitLRUState; keep the JSON tags in sync.
type dumpedLRUState struct {
	Endpoints      []string `json:"endpoints"`
	TotalEndpoints int      `json:"totalEndpoints"`
	MaxEndpoints   int      `json:"maxEndpoints"`
}

// seedCold drives one cold request whose target is the given endpoint, which
// adds the endpoint to the scorer's cold-request LRU. The RequestID must be
// unique per call when reusing the same scorer.
func seedCold(ctx context.Context, scorer *nohitlru.NoHitLRU, target scheduling.Endpoint, id string) {
	req := &scheduling.InferenceRequest{RequestID: id}
	scorer.Score(ctx, req, []scheduling.Endpoint{target})
	_ = scorer.PreRequest(ctx, req, &scheduling.SchedulingResult{
		PrimaryProfileName: "p",
		ProfileResults: map[string]*scheduling.ProfileRunResult{
			"p": {TargetEndpoints: []scheduling.Endpoint{target}},
		},
	})
}

func dumpLRU(t *testing.T, scorer *nohitlru.NoHitLRU) dumpedLRUState {
	t.Helper()
	payload, err := scorer.DumpState()
	if err != nil {
		t.Fatalf("DumpState: %v", err)
	}
	if !json.Valid(payload) {
		t.Fatalf("DumpState returned invalid JSON: %s", payload)
	}
	var state dumpedLRUState
	if err := json.Unmarshal(payload, &state); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	return state
}

func TestDumpState(t *testing.T) {
	ctx := utils.NewTestContext(t)
	scorer := nohitlru.NewNoHitLRU(ctx, nohitlru.NoHitLRUType, nil)

	seedCold(ctx, scorer, newColdNS("pod-a"), "cold-a")
	seedCold(ctx, scorer, newColdNS("pod-b"), "cold-b")

	state := dumpLRU(t, scorer)

	// LRU order is least-recently-used first: pod-a was used before pod-b.
	if diff := cmp.Diff([]string{"default/pod-a", "default/pod-b"}, state.Endpoints); diff != "" {
		t.Errorf("endpoints mismatch (-want +got):\n%s", diff)
	}
	if state.TotalEndpoints != 2 {
		t.Errorf("totalEndpoints = %d, want 2", state.TotalEndpoints)
	}
	if state.MaxEndpoints != 100 {
		t.Errorf("maxEndpoints = %d, want 100", state.MaxEndpoints)
	}
	if state.TotalEndpoints > state.MaxEndpoints {
		t.Errorf("dump unexpectedly partial: total %d > max %d", state.TotalEndpoints, state.MaxEndpoints)
	}
}

func TestDumpStateCaps(t *testing.T) {
	ctx := utils.NewTestContext(t)
	scorer := nohitlru.NewNoHitLRU(ctx, nohitlru.NoHitLRUType, nil)

	const total = 105 // greater than the 100-endpoint dump cap
	for i := 0; i < total; i++ {
		name := fmt.Sprintf("pod-%03d", i)
		seedCold(ctx, scorer, newColdNS(name), name)
	}

	state := dumpLRU(t, scorer)

	// The dump is partial: TotalEndpoints exceeds the returned count, capped at MaxEndpoints.
	if state.TotalEndpoints <= state.MaxEndpoints {
		t.Errorf("expected partial dump: total %d should exceed max %d", state.TotalEndpoints, state.MaxEndpoints)
	}
	if state.TotalEndpoints != total {
		t.Errorf("totalEndpoints = %d, want %d", state.TotalEndpoints, total)
	}
	if len(state.Endpoints) != state.MaxEndpoints {
		t.Errorf("len(endpoints) = %d, want %d", len(state.Endpoints), state.MaxEndpoints)
	}
	// LRU order keeps the least-recently-used (earliest-seeded) endpoints.
	if state.Endpoints[0] != "default/pod-000" {
		t.Errorf("endpoints[0] = %q, want default/pod-000", state.Endpoints[0])
	}
	if last := state.Endpoints[len(state.Endpoints)-1]; last != "default/pod-099" {
		t.Errorf("endpoints[last] = %q, want default/pod-099", last)
	}
}

func TestDumpStateEmpty(t *testing.T) {
	ctx := utils.NewTestContext(t)

	// Fresh scorer: empty LRU.
	scorer := nohitlru.NewNoHitLRU(ctx, nohitlru.NoHitLRUType, nil)
	if state := dumpLRU(t, scorer); state.TotalEndpoints != 0 || len(state.Endpoints) != 0 || state.MaxEndpoints != 100 {
		t.Errorf("fresh scorer dump = %+v, want empty with maxEndpoints 100", state)
	}

	// Zero-value scorer: a nil LRU must not panic.
	if state := dumpLRU(t, &nohitlru.NoHitLRU{}); state.TotalEndpoints != 0 || len(state.Endpoints) != 0 {
		t.Errorf("zero-value scorer dump = %+v, want empty", state)
	}
}

func TestDumpStateConcurrentWithPreRequest(t *testing.T) {
	ctx := utils.NewTestContext(t)
	scorer := nohitlru.NewNoHitLRU(ctx, nohitlru.NoHitLRUType, nil)

	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		for i := 0; i < 100; i++ {
			name := fmt.Sprintf("pod-%03d", i)
			seedCold(ctx, scorer, newColdNS(name), name)
		}
	}()
	go func() {
		defer wg.Done()
		for i := 0; i < 100; i++ {
			if _, err := scorer.DumpState(); err != nil {
				t.Errorf("DumpState returned error: %v", err)
			}
		}
	}()
	wg.Wait()
}

func (h *fakeHandle) SchedulingProfileNames() sets.Set[string] {
	return nil
}
