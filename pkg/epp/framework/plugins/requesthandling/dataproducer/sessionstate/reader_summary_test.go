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

package sessionstate

import (
	"context"
	"encoding/json"
	"fmt"
	"sync"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/sets"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/inflightload"
)

type testPrefixPeekerPlugin struct {
	mu          sync.RWMutex
	typedName   fwkplugin.TypedName
	blockSize   int
	held        map[string]map[uint64]struct{}
	unsupported bool
}

func (p *testPrefixPeekerPlugin) TypedName() fwkplugin.TypedName {
	return p.typedName
}

func (p *testPrefixPeekerPlugin) PeekPrefixMatch(hashes []uint64, endpointID string) (int, int, bool) {
	p.mu.RLock()
	defer p.mu.RUnlock()

	if p.unsupported {
		return 0, p.blockSize, false
	}
	epSet := p.held[endpointID]
	matched := 0
	for _, h := range hashes {
		if _, ok := epSet[h]; !ok {
			break
		}
		matched++
	}
	return matched, p.blockSize, true
}

func (p *testPrefixPeekerPlugin) evictEndpoint(endpointID string) {
	p.mu.Lock()
	delete(p.held, endpointID)
	p.mu.Unlock()
}

func newTestProducerWithHandle(t *testing.T, handle fwkplugin.Handle, rawParams string) *Producer {
	t.Helper()
	var dec *json.Decoder
	if rawParams != "" {
		dec = fwkplugin.StrictDecoder(json.RawMessage(rawParams))
	}
	plg, err := Factory(SessionStateProducerType, dec, handle)
	require.NoError(t, err)
	p, ok := plg.(*Producer)
	require.True(t, ok)
	return p
}

func newTestInFlightLoadProducer(ctx context.Context, t *testing.T) *inflightload.InFlightLoadProducer {
	t.Helper()
	h := fwkplugin.NewEppHandle(ctx, nil, fwkplugin.WithMetricsRecorder(prometheus.NewRegistry()))
	plg, err := inflightload.InFlightLoadProducerFactory(inflightload.InFlightLoadProducerType, nil, h)
	require.NoError(t, err)
	p, ok := plg.(*inflightload.InFlightLoadProducer)
	require.True(t, ok)
	return p
}

func TestSessionReader_InFlight_JoinsInFlightLoadProducerWithPDRelease(t *testing.T) {
	t.Parallel()

	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)

	handle := fwkplugin.NewEppHandle(ctx, nil, fwkplugin.WithMetricsRecorder(prometheus.NewRegistry()))
	// Register session-state-producer before inflight-load-producer to verify lazy lookup works regardless of order.
	sessionProd := newTestProducerWithHandle(t, handle, `{"evictionTtlSeconds":0,"summaryRefreshSeconds":0}`)
	handle.AddPlugin(sessionProd.TypedName().Name, sessionProd)

	loadProd := newTestInFlightLoadProducer(ctx, t)
	handle.AddPlugin(loadProd.TypedName().Name, loadProd)

	prefillEP := fwksched.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: "prefill-1"}},
		fwkdl.NewMetrics(),
		fwkdl.NewAttributes(),
	)
	decodeEP := fwksched.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: "decode-1"}},
		fwkdl.NewMetrics(),
		fwkdl.NewAttributes(),
	)
	require.NoError(t, sessionProd.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: &scopedDLEndpoint{decodeEP}}))

	req := requestWithAgentIdentity("sess-pd")
	req.Body = &fwkrequest.InferenceRequestBody{
		TokenizedRequest: &fwkrequest.TokenizedRequest{
			Prompts: []fwkrequest.PromptTokens{{TokenIDs: make([]uint32, 320)}},
		},
	}
	schedResult := &fwksched.SchedulingResult{
		PrimaryProfileName: "decode",
		PrefillProfileName: "prefill",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"prefill": {TargetEndpoints: []fwksched.Endpoint{prefillEP}},
			"decode":  {TargetEndpoints: []fwksched.Endpoint{decodeEP}},
		},
	}
	req.SchedulingResult = schedResult

	require.NoError(t, sessionProd.RequestHeader(ctx, req))
	require.NoError(t, loadProd.PreRequest(ctx, req, schedResult))
	require.NoError(t, sessionProd.PreRequest(ctx, req, schedResult))

	// Both prefill and decode profiles are live before StartOfStream.
	view, ok := sessionProd.InFlight("sess-pd")
	require.True(t, ok)
	assert.True(t, view.FromLoadReader)
	assert.Equal(t, "sess-pd", view.SessionID)
	require.Len(t, view.Requests, 1)
	assert.Equal(t, req.RequestID, view.Requests[0].RequestID)
	require.Len(t, view.Requests[0].Targets, 2)
	assert.Equal(t, int64(640), view.TotalPromptTokens)

	// Another session must not see this session's in-flight state.
	_, otherOK := sessionProd.InFlight("sess-other")
	assert.False(t, otherOK)

	// StartOfStream releases prefill and flips decode to InDecode=true.
	loadProd.ResponseBody(ctx, req, &fwkrh.Response{StartOfStream: true}, decodeEP.GetMetadata())
	view, ok = sessionProd.InFlight("sess-pd")
	require.True(t, ok)
	require.Len(t, view.Requests, 1)
	require.Len(t, view.Requests[0].Targets, 1)
	assert.Equal(t, "decode", view.Requests[0].Targets[0].Profile)
	assert.Equal(t, "default/decode-1", view.Requests[0].Targets[0].EndpointID)
	assert.Equal(t, int64(320), view.Requests[0].Targets[0].PromptTokens)
	assert.True(t, view.Requests[0].Targets[0].InDecode)
	assert.Equal(t, int64(320), view.TotalPromptTokens)

	// EndOfStream settles both producers.
	endResp := finalResponse(fwkrh.TerminationCauseNatural, 320, 40)
	loadProd.ResponseBody(ctx, req, endResp, decodeEP.GetMetadata())
	sessionProd.ResponseBody(ctx, req, endResp, decodeEP.GetMetadata())

	view, ok = sessionProd.InFlight("sess-pd")
	require.True(t, ok)
	assert.True(t, view.FromLoadReader)
	assert.Empty(t, view.Requests)
	assert.Zero(t, view.TotalPromptTokens)
}

func TestSessionReader_InFlight_FallbackWithoutLoadReader(t *testing.T) {
	t.Parallel()

	ctx := context.Background()
	producer := newTestProducer(t)

	req := requestWithAgentIdentity("sess-fallback")
	req.RequestSizeBytes = 400
	require.NoError(t, producer.RequestHeader(ctx, req))
	require.NoError(t, producer.PreRequest(ctx, req, resultWithNamedEndpoint("pod-a")))

	view, ok := producer.InFlight("sess-fallback")
	require.True(t, ok)
	assert.False(t, view.FromLoadReader)
	assert.Equal(t, EstimatePromptTokens(400), view.TotalPromptTokens)
	require.Len(t, view.Requests, 1)
	assert.Equal(t, req.RequestID, view.Requests[0].RequestID)
	assert.Empty(t, view.Requests[0].Targets)

	_, missing := producer.InFlight("does-not-exist")
	assert.False(t, missing)
}

func TestSessionReader_Residency_JoinsVisitedEndpointsAndReflectsEviction(t *testing.T) {
	t.Parallel()

	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)

	handle := fwkplugin.NewEppHandle(ctx, nil)
	peeker := &testPrefixPeekerPlugin{
		typedName: fwkplugin.TypedName{Type: "approx-prefix-cache-producer", Name: "approx-prefix-cache-producer"},
		blockSize: 64,
		held: map[string]map[uint64]struct{}{
			"default/pod-a": {1: {}, 2: {}},
			"default/pod-b": {1: {}, 2: {}, 3: {}},
		},
	}
	handle.AddPlugin(peeker.TypedName().Name, peeker)
	producer := newTestProducerWithHandle(t, handle, `{"evictionTtlSeconds":0,"summaryRefreshSeconds":0}`)

	epA := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: "pod-a"}}, nil)
	epB := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: "pod-b"}}, nil)
	require.NoError(t, producer.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: epA}))
	require.NoError(t, producer.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: epB}))

	// Turn 1 on pod-a.
	req1 := requestWithAgentIdentity("sess-res")
	req1.PutAttribute(producer.promptHashesDK, attrprefix.PromptBlockHashes{
		ProducerName:    peeker.TypedName().Name,
		BlockSizeTokens: 64,
		Hashes:          []uint64{1, 2},
	})
	require.NoError(t, producer.RequestHeader(ctx, req1))
	require.NoError(t, producer.PreRequest(ctx, req1, resultWithNamedEndpoint("pod-a")))
	producer.ResponseBody(ctx, req1, finalResponse(fwkrh.TerminationCauseNatural, 128, 30), nil)

	// Turn 2 moves to pod-b with an additional prompt block and 25 output tokens.
	req2 := requestWithAgentIdentity("sess-res")
	req2.PutAttribute(producer.promptHashesDK, attrprefix.PromptBlockHashes{
		ProducerName:    peeker.TypedName().Name,
		BlockSizeTokens: 64,
		Hashes:          []uint64{1, 2, 3},
	})
	require.NoError(t, producer.RequestHeader(ctx, req2))
	require.NoError(t, producer.PreRequest(ctx, req2, resultWithNamedEndpoint("pod-b")))
	producer.ResponseBody(ctx, req2, finalResponse(fwkrh.TerminationCauseNatural, 192, 25), nil)

	// pod-a holds 2*64 = 128 (prompt blocks only, not pod-b's LastCompletionTokens).
	// pod-b holds 3*64 + 25 = 217.
	view, ok := producer.Residency("sess-res")
	require.True(t, ok)
	assert.True(t, view.FromPrefixPeeker)
	require.Len(t, view.Endpoints, 2)
	assert.Equal(t, "default/pod-a", view.Endpoints[0].EndpointID)
	assert.Equal(t, 2, view.Endpoints[0].MatchedBlocks)
	assert.Equal(t, int64(128), view.Endpoints[0].ResidentTokens)
	assert.Equal(t, "default/pod-b", view.Endpoints[1].EndpointID)
	assert.Equal(t, 3, view.Endpoints[1].MatchedBlocks)
	assert.Equal(t, int64(217), view.Endpoints[1].ResidentTokens)
	assert.Equal(t, int64(345), view.TotalResidentTokens)

	// Evicting pod-a from the prefix index is immediately visible on the next Residency read.
	peeker.evictEndpoint("default/pod-a")
	view, ok = producer.Residency("sess-res")
	require.True(t, ok)
	assert.Equal(t, int64(0), view.Endpoints[0].ResidentTokens)
	assert.Equal(t, int64(217), view.Endpoints[1].ResidentTokens)
	assert.Equal(t, int64(217), view.TotalResidentTokens)
}

func TestEndpointSessionSummary_BlockDeduplicationAcrossStatuses(t *testing.T) {
	t.Parallel()

	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)

	handle := fwkplugin.NewEppHandle(ctx, nil)
	peeker := &testPrefixPeekerPlugin{
		typedName: fwkplugin.TypedName{Type: "approx-prefix-cache-producer", Name: "approx-prefix-cache-producer"},
		blockSize: 64,
		held: map[string]map[uint64]struct{}{
			"default/pod-a": {
				1: {}, 2: {}, // shared system prompt across all sessions (2 blocks = 128)
				10: {}, // running unique
				20: {}, // acting unique
				30: {}, // shared between acting & idle
				40: {}, // idle unique
				50: {}, // archived unique
			},
		},
	}
	handle.AddPlugin(peeker.TypedName().Name, peeker)
	producer := newTestProducerWithHandle(t, handle, `{"evictionTtlSeconds":0,"summaryRefreshSeconds":0}`)

	epA := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: "pod-a"}}, nil)
	require.NoError(t, producer.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: epA}))

	// Before the first refresh, no synthetic zero summary is published.
	preRefresh, ok := PeekEndpointSessionSummary(epA)
	assert.False(t, ok, "endpoint summary must report not-present before the first refresh")
	assert.Nil(t, preRefresh)
	_, getOK := epA.GetAttributes().Get(EndpointSessionSummaryDataKey)
	assert.False(t, getOK, "AttributeMap.Get must report not-present before the first refresh")

	hashes := func(vals ...uint64) attrprefix.PromptBlockHashes {
		return attrprefix.PromptBlockHashes{
			ProducerName:    peeker.TypedName().Name,
			BlockSizeTokens: 64,
			Hashes:          vals,
		}
	}

	// 1. Running session claims shared blocks [1, 2] plus [10].
	producer.registry.RecordDispatch("s-running", "req-run", "default/pod-a", 192, hashes(1, 2, 10))

	// 2. Acting session has [1, 2, 20, 30] and 15 completion tokens.
	// Blocks [1, 2] are already claimed by s-running -> acting claims [20, 30] = 2*64 + 15 = 143.
	producer.registry.RecordDispatch("s-acting", "req-act", "default/pod-a", 256, hashes(1, 2, 20, 30))
	producer.registry.RecordResponse(
		"s-acting",
		"req-act",
		true,
		TurnUsage{InputTokens: 256, OutputTokens: 15, TotalTokens: 271},
		ResponseSignal{FinishReason: reqcommon.FinishReasonToolCalls, HasToolCalls: true},
	)

	// 3. Idle session has [1, 2, 30, 40] and 20 completion tokens.
	// [1, 2] claimed by running, [30] claimed by acting -> idle claims [40] = 1*64 + 20 = 84.
	producer.registry.RecordDispatch("s-idle", "req-idle", "default/pod-a", 256, hashes(1, 2, 30, 40))
	producer.registry.RecordResponse(
		"s-idle",
		"req-idle",
		true,
		TurnUsage{InputTokens: 256, OutputTokens: 20, TotalTokens: 276},
		ResponseSignal{FinishReason: reqcommon.FinishReasonStop},
	)

	// 4. Archived session has [1, 2, 40, 50] and 10 completion tokens.
	// [1, 2] claimed by running, [40] claimed by idle -> archived claims [50] = 1*64 + 10 = 74.
	producer.registry.RecordDispatch("s-archived", "req-arch", "default/pod-a", 256, hashes(1, 2, 40, 50))
	producer.registry.RecordResponse(
		"s-archived",
		"req-arch",
		true,
		TurnUsage{InputTokens: 256, OutputTokens: 10, TotalTokens: 266},
		ResponseSignal{FinishReason: reqcommon.FinishReasonStop},
	)
	// Set archived status directly on the record to verify summary bucketing before M2-A adds Archive().
	producer.registry.mu.Lock()
	rec := producer.registry.sessions["s-archived"]
	rec.state.Status = LifecycleStatusArchived
	rec.publishLocked()
	producer.registry.mu.Unlock()

	producer.RefreshEndpointSummaries()

	summary, ok := PeekEndpointSessionSummary(epA)
	require.True(t, ok)
	wantKeys := sets.New(
		"s-acting",
		"s-archived",
		"s-idle",
		"s-running",
	)
	assert.True(t, summary.Sessions.Equal(wantKeys), "got %v, want %v", summary.Sessions, wantKeys)
	assert.Equal(t, int64(2*64+15), summary.ActingTokens)
	assert.Equal(t, int64(1*64+20), summary.IdleTokens)
	assert.Equal(t, int64(1*64+10), summary.ArchivedTokens)
	assert.False(t, summary.RefreshedAt.IsZero())

	// Attributes.Get returns a deep clone: mutating Sessions does not corrupt the published snapshot.
	raw, exists := epA.GetAttributes().Get(EndpointSessionSummaryDataKey)
	require.True(t, exists)
	cloned := raw.(*EndpointSessionSummary)
	cloned.Sessions.Delete("s-acting")
	cloned.Sessions.Insert("mutated")
	repeek, ok := PeekEndpointSessionSummary(epA)
	require.True(t, ok)
	assert.True(t, repeek.Sessions.Equal(wantKeys))

	// Deleting the endpoint invalidates the DynamicAttribute.
	require.NoError(t, producer.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: epA}))
	_, ok = PeekEndpointSessionSummary(epA)
	assert.False(t, ok)
}

func TestEndpointSessionSummary_DistinctSessionsAndFallbacks(t *testing.T) {
	t.Parallel()

	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)

	handle := fwkplugin.NewEppHandle(ctx, nil)
	peeker := &testPrefixPeekerPlugin{
		typedName: fwkplugin.TypedName{Type: "approx-prefix-cache-producer", Name: "approx-prefix-cache-producer"},
		blockSize: 64,
		held: map[string]map[uint64]struct{}{
			"default/pod-a": {1: {}, 2: {}, 10: {}, 20: {}},
			"default/pod-b": {1: {}, 2: {}, 10: {}},
		},
	}
	handle.AddPlugin(peeker.TypedName().Name, peeker)
	producer := newTestProducerWithHandle(t, handle, `{"evictionTtlSeconds":0,"summaryRefreshSeconds":0}`)

	epA := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: "pod-a"}}, nil)
	epB := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: "pod-b"}}, nil)
	require.NoError(t, producer.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: epA}))
	require.NoError(t, producer.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: epB}))

	hashesA := attrprefix.PromptBlockHashes{ProducerName: peeker.TypedName().Name, BlockSizeTokens: 64, Hashes: []uint64{1, 2, 10}}
	hashesB := attrprefix.PromptBlockHashes{ProducerName: peeker.TypedName().Name, BlockSizeTokens: 64, Hashes: []uint64{1, 2, 20}}

	// Two sessions share pod-a; both must remain distinct.
	producer.registry.RecordDispatch("s1", "ra-1", "default/pod-a", 192, hashesA)
	producer.registry.RecordResponse("s1", "ra-1", true, TurnUsage{InputTokens: 192, OutputTokens: 50, TotalTokens: 242}, ResponseSignal{FinishReason: reqcommon.FinishReasonStop})

	producer.registry.RecordDispatch("s2", "rb-1", "default/pod-a", 192, hashesB)
	producer.registry.RecordResponse("s2", "rb-1", true, TurnUsage{InputTokens: 192, OutputTokens: 30, TotalTokens: 222}, ResponseSignal{FinishReason: reqcommon.FinishReasonStop})

	// Migrate s1 to pod-b and abort: pod-a keeps 50 completion tokens, pod-b gets 0 completion tokens.
	producer.registry.RecordDispatch("s1", "ra-2", "default/pod-b", 192, hashesA)
	producer.registry.RecordResponse("s1", "ra-2", false, TurnUsage{}, ResponseSignal{})

	producer.RefreshEndpointSummaries()

	sumA, ok := PeekEndpointSessionSummary(epA)
	require.True(t, ok)
	assert.Equal(t, 2, sumA.Sessions.Len())
	assert.True(t, sumA.Sessions.Has("s1"))
	assert.True(t, sumA.Sessions.Has("s2"))
	// 4 distinct blocks {1, 2, 10, 20} * 64 + 50 (s1) + 30 (s2) = 336.
	assert.Equal(t, int64(4*64+50+30), sumA.IdleTokens)

	sumB, ok := PeekEndpointSessionSummary(epB)
	require.True(t, ok)
	assert.Equal(t, 1, sumB.Sessions.Len())
	assert.True(t, sumB.Sessions.Has("s1"))
	// pod-b holds blocks {1, 2, 10} = 192 prompt tokens only (no phantom 50 from pod-a).
	assert.Equal(t, int64(3*64), sumB.IdleTokens)

	// Unsupported prefix peeker falls back to ContextTokens on each session's bound endpoint.
	peeker.mu.Lock()
	peeker.unsupported = true
	peeker.mu.Unlock()
	producer.RefreshEndpointSummaries()

	sumAFallback, ok := PeekEndpointSessionSummary(epA)
	require.True(t, ok)
	// Only s2 is currently bound to pod-a (ContextTokens=222); s1 is bound to pod-b.
	assert.Equal(t, int64(222), sumAFallback.IdleTokens)
	assert.True(t, sumAFallback.Sessions.Equal(sets.New("s2")))

	sumBFallback, ok := PeekEndpointSessionSummary(epB)
	require.True(t, ok)
	// s1 is bound to pod-b (ContextTokens=242).
	assert.Equal(t, int64(242), sumBFallback.IdleTokens)
	assert.True(t, sumBFallback.Sessions.Equal(sets.New("s1")))

	// Re-enable peeker and unregister pod-a: pod-a disappears, LastCompletionTokens
	// attributed to pod-a are cleared, and pod-b never receives phantom tokens.
	peeker.mu.Lock()
	peeker.unsupported = false
	peeker.mu.Unlock()
	require.NoError(t, producer.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: epA}))
	producer.RefreshEndpointSummaries()

	_, ok = PeekEndpointSessionSummary(epA)
	assert.False(t, ok)
	sumBAfterDel, ok := PeekEndpointSessionSummary(epB)
	require.True(t, ok)
	assert.Equal(t, int64(3*64), sumBAfterDel.IdleTokens)
	assert.True(t, sumBAfterDel.Sessions.Equal(sets.New("s1")))
}

func TestEndpointSessionSummary_BackgroundRefreshConcurrentSafe(t *testing.T) {
	t.Parallel()

	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)

	handle := fwkplugin.NewEppHandle(ctx, nil)
	peeker := &testPrefixPeekerPlugin{
		typedName: fwkplugin.TypedName{Type: "approx-prefix-cache-producer", Name: "approx-prefix-cache-producer"},
		blockSize: 64,
		held: map[string]map[uint64]struct{}{
			"default/pod-a": {1: {}, 2: {}, 3: {}},
		},
	}
	handle.AddPlugin(peeker.TypedName().Name, peeker)
	producer := newTestProducerWithHandle(t, handle, `{"evictionTtlSeconds":0,"summaryRefreshSeconds":0.005}`)

	epA := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: "pod-a"}}, nil)
	require.NoError(t, producer.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: epA}))

	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		for i := range 50 {
			identity := fmt.Sprintf("sess-%d", i%5)
			reqID := fmt.Sprintf("req-%d", i)
			producer.registry.RecordDispatch(identity, reqID, "default/pod-a", 192, attrprefix.PromptBlockHashes{
				ProducerName:    peeker.TypedName().Name,
				BlockSizeTokens: 64,
				Hashes:          []uint64{1, 2, 3},
			})
			producer.registry.RecordResponse(
				identity,
				reqID,
				true,
				TurnUsage{InputTokens: 192, OutputTokens: 10, TotalTokens: 202},
				ResponseSignal{FinishReason: reqcommon.FinishReasonToolCalls, HasToolCalls: true},
			)
		}
	}()
	go func() {
		defer wg.Done()
		for range 100 {
			if summary, ok := PeekEndpointSessionSummary(epA); ok {
				_ = summary.ActingTokens + summary.IdleTokens + summary.ArchivedTokens
			}
		}
	}()
	wg.Wait()

	require.Eventually(t, func() bool {
		summary, ok := PeekEndpointSessionSummary(epA)
		return ok &&
			!summary.RefreshedAt.IsZero() &&
			summary.ActingTokens == 3*64+5*10 &&
			summary.Sessions.Len() == 5
	}, time.Second, 5*time.Millisecond)
}

func TestSummaryRefreshSecondsValidation(t *testing.T) {
	t.Parallel()

	_, err := Factory("bad", fwkplugin.StrictDecoder(json.RawMessage(`{"summaryRefreshSeconds":-1}`)), nil)
	require.ErrorContains(t, err, "summaryRefreshSeconds must be >= 0")

	_, err = Factory("too-small", fwkplugin.StrictDecoder(json.RawMessage(`{"summaryRefreshSeconds":1e-10}`)), nil)
	require.ErrorContains(t, err, "summaryRefreshSeconds 1e-10 is too small")

	plg, err := Factory("disabled", fwkplugin.StrictDecoder(json.RawMessage(`{"summaryRefreshSeconds":0}`)), nil)
	require.NoError(t, err)
	assert.Zero(t, plg.(*Producer).summaryRefreshInterval)
}

func TestEndpointSessionSummary_EmptyAndDirectCompute(t *testing.T) {
	t.Parallel()

	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)

	handle := fwkplugin.NewEppHandle(ctx, nil)
	peeker := &testPrefixPeekerPlugin{
		typedName: fwkplugin.TypedName{Type: "approx-prefix-cache-producer", Name: "approx-prefix-cache-producer"},
		blockSize: 64,
		held: map[string]map[uint64]struct{}{
			"default/pod-a": {1: {}, 2: {}},
		},
	}
	handle.AddPlugin(peeker.TypedName().Name, peeker)
	producer := newTestProducerWithHandle(t, handle, `{"evictionTtlSeconds":0,"summaryRefreshSeconds":0}`)

	epA := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: "pod-a"}}, nil)
	epEmpty := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: "pod-empty"}}, nil)
	require.NoError(t, producer.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: epA}))
	require.NoError(t, producer.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: epEmpty}))

	// Visit pod-empty on turn 1, then move to pod-a with blocks only held on pod-a.
	// RefreshEndpointSummaries passes the session to pod-empty via VisitedEndpoints,
	// yet zero blocks match on pod-empty and the session is bound to pod-a, so
	// pod-empty's Sessions set must remain nil.
	hashes := attrprefix.PromptBlockHashes{
		ProducerName:    peeker.TypedName().Name,
		BlockSizeTokens: 64,
		Hashes:          []uint64{1, 2},
	}
	producer.registry.RecordDispatch("s1", "req-1", "default/pod-empty", 128, hashes)
	producer.registry.RecordResponse("s1", "req-1", true, TurnUsage{InputTokens: 128, OutputTokens: 10, TotalTokens: 138}, ResponseSignal{FinishReason: reqcommon.FinishReasonStop})
	producer.registry.RecordDispatch("s1", "req-2", "default/pod-a", 128, hashes)
	producer.registry.RecordResponse("s1", "req-2", true, TurnUsage{InputTokens: 128, OutputTokens: 20, TotalTokens: 148}, ResponseSignal{FinishReason: reqcommon.FinishReasonStop})

	producer.RefreshEndpointSummaries()

	emptySummary, ok := PeekEndpointSessionSummary(epEmpty)
	require.True(t, ok)
	assert.Nil(t, emptySummary.Sessions)
	assert.Zero(t, emptySummary.ActingTokens)
	assert.Zero(t, emptySummary.IdleTokens)
	assert.Zero(t, emptySummary.ArchivedTokens)
	assert.False(t, emptySummary.RefreshedAt.IsZero())

	now := time.Unix(1700000000, 0)
	directEmpty := ComputeEndpointSessionSummary("", []SessionState{{SessionID: "s1"}}, nil, now)
	assert.Nil(t, directEmpty.Sessions)
	assert.Equal(t, now, directEmpty.RefreshedAt)

	direct := ComputeEndpointSessionSummary("default/pod-a", []SessionState{
		{
			SessionID:              "s1",
			Status:                 LifecycleStatusIdle,
			Endpoint:               "default/pod-a",
			ContextTokens:          148,
			PromptBlockHashes:      hashes,
			LastCompletionEndpoint: "default/pod-a",
			LastCompletionTokens:   20,
		},
	}, producer.resolvePrefixPeeker, now)
	assert.True(t, direct.Sessions.Equal(sets.New("s1")))
	assert.Equal(t, int64(2*64+20), direct.IdleTokens)
}

type namedLoadReader struct {
	name string
}

func (r *namedLoadReader) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: inflightload.InFlightLoadProducerType, Name: r.name}
}

func (r *namedLoadReader) LookupRequest(string) ([]inflightload.RequestTargetLoad, bool) {
	return nil, false
}

// Several custom-named load producers resolve to the first by name on every
// call.
func TestResolveLoadReader_CustomNamesResolveInNameOrder(t *testing.T) {
	handle := fwkplugin.NewEppHandle(t.Context(), nil)
	for _, name := range []string{"load-c", "load-a", "load-b", "load-d"} {
		handle.AddPlugin(name, &namedLoadReader{name: name})
	}
	producer := &Producer{handle: handle}
	for range 50 {
		reader, ok := producer.resolveLoadReader().(*namedLoadReader)
		require.True(t, ok)
		require.Equal(t, "load-a", reader.name)
	}
}
