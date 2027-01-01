/*
Copyright 2026 The Kubernetes Authors.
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

package inflightload

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/go-logr/logr/funcr"
	promtestutil "github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	datagraph "github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	fwkplugins "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	tokenproducer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/requestheader/outlenbucket"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

func newTestProducer(t testing.TB) *InFlightLoadProducer {
	params := Config{AddEstimatedOutputTokens: true}
	raw, err := json.Marshal(params)
	require.NoError(t, err)
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	decoder := json.NewDecoder(bytes.NewReader(raw))
	p, err := InFlightLoadProducerFactory("inflight-load-producer", decoder, testutils.NewTestHandle(ctx))
	require.NoError(t, err)
	return p.(*InFlightLoadProducer)
}

func TestInFlightLoadProducer_Consumes(t *testing.T) {
	t.Parallel()

	deps := newTestProducer(t).Consumes()

	// TokenizedRequest is required so the data-layer DAG auto-creates a
	// token-producer and orders it ahead of this producer; without it the input
	// token estimate silently reads zero.
	require.Contains(t, deps.Required, tokenproducer.TokenizedPromptDataKey)
	// PrefixCacheMatchInfo is optional: consumed for the cached-prefix discount.
	// With no prefixMatchInfoProducerName set, it defaults to the approximate
	// producer's key.
	require.Contains(t, deps.Optional, attrprefix.PrefixCacheMatchInfoDataKey)
	require.NotContains(t, deps.Required, attrprefix.PrefixCacheMatchInfoDataKey)
}

// Produce and PreRequest receive a request confined to the plugin's
// declarations, so the outlen bucket must be readable through that scope.
func TestInFlightLoadProducer_ReadsOutlenBucketThroughScope(t *testing.T) {
	t.Parallel()

	p := newTestProducer(t)
	datagraph.RegisterScopeSpecs([]fwkplugin.Plugin{p})
	scoped, violations := datagraph.ScopeRequest(logr.Discard(), fwkrh.PreRequestExtensionPoint, p,
		requestWithBucket(outlenbucket.Long, nil))

	// LONG bucket estimates 4096; an unreadable bucket falls back to UNKNOWN.
	require.Equal(t, int64(4096), p.tokenEstimator.EstimateOutputFromRequest(scoped))
	require.NoError(t, violations.Write())
}

// The outlen-bucket plugin and this producer declare the bucket with the same
// type, so the data graph links them and orders the bucket first.
func TestInFlightLoadProducer_OrderedAfterOutlenBucket(t *testing.T) {
	t.Parallel()

	p := newTestProducer(t)
	bucket, err := outlenbucket.PluginFactory("outlen-bucket", nil, nil)
	require.NoError(t, err)
	tokens := &tokenStubProducer{}

	ordered, err := datagraph.ValidateAndOrderDataDependencies([]fwkplugin.Plugin{p, bucket, tokens})
	require.NoError(t, err)
	require.Less(t, slices.Index(ordered, bucket.TypedName().String()), slices.Index(ordered, p.TypedName().String()))
}

// tokenStubProducer satisfies the producer's required TokenizedRequest
// dependency so the data graph validates.
type tokenStubProducer struct{}

func (*tokenStubProducer) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "token-stub", Name: "token-stub"}
}

func (*tokenStubProducer) Produces() map[fwkplugin.DataKey]any {
	return map[fwkplugin.DataKey]any{tokenproducer.TokenizedPromptDataKey: fwkrequest.TokenizedRequest{}}
}

// prefixMatchInfoProducerName selects which prefix producer (approximate or
// precise) feeds the cached-prefix discount, by both the optional dependency key
// and the runtime read.
func TestInFlightLoadProducer_PrefixMatchInfoProducerName(t *testing.T) {
	t.Parallel()

	const preciseName = "precise-prefix-cache-producer"
	raw, err := json.Marshal(Config{PrefixMatchInfoProducerName: preciseName})
	require.NoError(t, err)
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	p, err := InFlightLoadProducerFactory("inflight-load-producer",
		json.NewDecoder(bytes.NewReader(raw)), testutils.NewTestHandle(ctx))
	require.NoError(t, err)
	producer := p.(*InFlightLoadProducer)

	preciseKey := attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(preciseName)

	// The dependency remains optional even when a producer is explicitly selected.
	require.Contains(t, producer.Consumes().Optional, preciseKey)
	require.NotContains(t, producer.Consumes().Required, preciseKey)
	require.NotContains(t, producer.Consumes().Optional, attrprefix.PrefixCacheMatchInfoDataKey)

	// The discount reads PrefixCacheMatchInfo from the configured producer's key
	// (indexed 2*4=8, matched 1*4=4 -> uncached 4).
	hit := newStubSchedulingEndpoint("ep-hit")
	hit.Put(preciseKey, attrprefix.NewPrefixCacheMatchInfo(1, 2, 4))
	require.Equal(t, int64(4), producer.estimateRequestTokens(hit, nil, 5, false, false))

	// Data under the approx (default) key is ignored, so it falls back to inputTokens.
	miss := newStubSchedulingEndpoint("ep-miss")
	miss.Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(1, 2, 4))
	require.Equal(t, int64(5), producer.estimateRequestTokens(miss, nil, 5, false, false))

	// Exercise the real dependency sorter and current-request projection. The
	// selected owner has 41,280 of 43,992 input tokens cached; charging the full
	// prompt would make an idle cold endpoint look cheaper than a busy warm one.
	cache := &cacheMatchTestProducer{key: preciseKey}
	tokens := &tokenizedPromptTestProducer{}
	ordered, err := datagraph.ValidateAndOrderDataDependencies([]fwkplugin.Plugin{producer, cache, tokens})
	require.NoError(t, err)
	require.Less(t, slices.Index(ordered, cache.TypedName().String()), slices.Index(ordered, producer.TypedName().String()))
	endpoints := []fwksched.Endpoint{newStubSchedulingEndpoint("warm"), newStubSchedulingEndpoint("cold")}
	req := makeTokenRequest("warm-follow-up", 43992)
	for _, name := range ordered {
		var next fwkrh.DataProducer = producer
		switch name {
		case cache.TypedName().String():
			next = cache
		case tokens.TypedName().String():
			next = tokens
		}
		require.NoError(t, next.Produce(ctx, req, endpoints))
	}
	for i, want := range []int64{2712, 43992} {
		value, ok := endpoints[i].Get(producer.uncachedRequestTokensDk)
		require.True(t, ok)
		require.Equal(t, want, value.(*attrconcurrency.UncachedRequestTokens).Tokens)
	}
}

type cacheMatchTestProducer struct{ key fwkplugin.DataKey }

func (p *cacheMatchTestProducer) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "precise-prefix-cache-producer", Name: "precise-prefix-cache-producer"}
}

func (p *cacheMatchTestProducer) Produces() map[fwkplugin.DataKey]any {
	return map[fwkplugin.DataKey]any{p.key: attrprefix.PrefixCacheMatchInfo{}}
}

func (p *cacheMatchTestProducer) Produce(_ context.Context, _ *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) error {
	endpoints[0].Put(p.key, attrprefix.NewPrefixCacheMatchInfo(645, 687, 64))
	endpoints[1].Put(p.key, attrprefix.NewPrefixCacheMatchInfo(0, 687, 64))
	return nil
}

// tokenizedPromptTestProducer satisfies InFlightLoadProducer's Required
// TokenizedPrompt dependency so the real dependency sorter accepts the
// plugin set; makeTokenRequest already carries the tokenized prompt
// directly on the request, so Produce is a no-op.
type tokenizedPromptTestProducer struct{}

func (p *tokenizedPromptTestProducer) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "token-producer", Name: "token-producer"}
}

func (p *tokenizedPromptTestProducer) Produces() map[fwkplugin.DataKey]any {
	return map[fwkplugin.DataKey]any{tokenproducer.TokenizedPromptDataKey: fwkrequest.TokenizedRequest{}}
}

func (p *tokenizedPromptTestProducer) Produce(_ context.Context, _ *fwksched.InferenceRequest, _ []fwksched.Endpoint) error {
	return nil
}

func TestInFlightLoadProducer_Produce(t *testing.T) {
	t.Parallel()

	producer := newTestProducer(t)

	endpointName := "test-endpoint"
	endpoint := newStubSchedulingEndpoint(endpointName)
	endpoints := []fwksched.Endpoint{endpoint}

	// 1. Produce with nil request -> should not put anything
	err := producer.Produce(context.Background(), nil, endpoints)
	require.NoError(t, err)
	_, ok := endpoint.Get(producer.uncachedRequestTokensDk)
	require.False(t, ok)

	// 2. Produce with request -> should put UncachedRequestTokens
	req := makeTokenRequest("req1", 4) // 4 input + UnknownOutputTokens output (UNKNOWN)
	err = producer.Produce(context.Background(), req, endpoints)

	require.NoError(t, err)

	val, ok := endpoint.Get(producer.uncachedRequestTokensDk)
	require.True(t, ok)
	uncached := val.(*attrconcurrency.UncachedRequestTokens)
	require.Equal(t, int64(4)+UnknownOutputTokens, uncached.Tokens)

	// Verify that InFlightLoad was NOT put/overwritten by Produce
	_, ok = endpoint.Get(producer.dk)
	require.False(t, ok, "InFlightLoad should not be populated by Produce")
}

func TestInFlightLoadProducer_Extract(t *testing.T) {
	t.Parallel()

	producer := newTestProducer(t)
	endpointName := "test-endpoint"
	endpointID := fullEndpointName(endpointName)

	endpoint := newStubSchedulingEndpoint(endpointName)
	ctx := context.Background()

	// Simulate Add event
	err := producer.Extract(ctx, datalayer.EndpointEvent{
		Type:     datalayer.EventAddOrUpdate,
		Endpoint: endpoint,
	})
	require.NoError(t, err)

	// Verify dynamic attribute is registered
	key := producer.dk
	val, ok := endpoint.Get(key)
	require.True(t, ok)

	// Verify initial values (should be 0)
	load := val.(*attrconcurrency.InFlightLoad)
	require.Equal(t, int64(0), load.Requests)
	require.Equal(t, int64(0), load.Tokens)

	// Update trackers
	producer.requestTracker.add(endpointID, 5)
	producer.tokenTracker.add(endpointID, 500)

	// Verify values are updated dynamically without calling Produce
	val2, ok := endpoint.Get(key)
	require.True(t, ok)
	load2 := val2.(*attrconcurrency.InFlightLoad)
	require.Equal(t, int64(5), load2.Requests)
	require.Equal(t, int64(500), load2.Tokens)
}

func TestInFlightLoadProducer_LocalInFlightLoadExcludesPeers(t *testing.T) {
	t.Parallel()
	producer := newTestProducer(t)
	endpointID := fullEndpointName("local-endpoint")
	producer.requestTracker.add(endpointID, 2)
	producer.tokenTracker.add(endpointID, 20)

	spec := producer.CrossReplicaState()
	aggregate := spec.Aggregate([]any{spec.Read(endpointID), &attrconcurrency.InFlightLoad{Requests: 3, Tokens: 30}})
	require.Equal(t, int64(5), aggregate.(*attrconcurrency.InFlightLoad).Requests)

	requests, tokens := producer.LocalInFlightLoad(endpointID)
	require.Equal(t, int64(2), requests)
	require.Equal(t, int64(20), tokens)
}

// TestInFlightLoadProducer_LocalInFlightLoadIncludesReservations checks that a
// pick-time reservation counts as this replica's load before PreRequest. With
// reserve-at-pick the director releases the flow-control dispatch reservation
// as soon as the pick lands, so a dynamicBudget detector reading only
// dispatched counters would miss the request until PreRequest.
func TestInFlightLoadProducer_LocalInFlightLoadIncludesReservations(t *testing.T) {
	t.Parallel()
	producer := newTestProducer(t)
	endpoint := newStubSchedulingEndpoint("local-reserved-endpoint")
	endpointID := endpoint.GetMetadata().ID.String()
	producer.requestTracker.add(endpointID, 2)
	producer.tokenTracker.add(endpointID, 20)

	endpoint.Put(producer.uncachedRequestTokensDk, &attrconcurrency.UncachedRequestTokens{Tokens: 700})
	producer.ReserveProfileResult(context.Background(), "req-local-reserved", "default",
		&fwksched.ProfileRunResult{TargetEndpoints: []fwksched.Endpoint{endpoint}})

	requests, tokens := producer.LocalInFlightLoad(endpointID)
	require.Equal(t, int64(3), requests, "2 dispatched + 1 reserved")
	require.Equal(t, int64(720), tokens, "20 dispatched + 700 reserved")
}

func TestInFlightLoadProducer_Lifecycle(t *testing.T) {
	t.Parallel()

	producer := newTestProducer(t)
	ctx := context.Background()
	endpointName := "lifecycle-endpoint"
	endpointID := fullEndpointName(endpointName)

	// 1. PreRequest (Inc)
	req := makeTokenRequest("req1", 4) // 4 input + UnknownOutputTokens output (UNKNOWN)
	res := makeSchedulingResult(endpointName)
	_ = producer.PreRequest(ctx, req, res)

	require.Equal(t, int64(1), producer.requestTracker.get(endpointID))
	require.Equal(t, int64(4)+UnknownOutputTokens, producer.tokenTracker.get(endpointID))

	// 2. ResponseBody EndOfStream (Dec)
	req.SchedulingResult = res
	producer.ResponseBody(ctx, req, &fwkrh.Response{EndOfStream: true}, nil)

	require.Equal(t, int64(0), producer.requestTracker.get(endpointID))
	require.Equal(t, int64(0), producer.tokenTracker.get(endpointID))
}

func TestInFlightLoadProducer_MultiPodLifecycle(t *testing.T) {
	t.Parallel()

	producer := newTestProducer(t)
	ctx := context.Background()
	podA := "pod-a"
	podB := "pod-b"
	idA := fullEndpointName(podA)
	idB := fullEndpointName(podB)

	// 1. Dispatch to PodA (Prefill) and PodB (Decode)
	req := makeTokenRequest("multi-req", 4) // 4 input + UnknownOutputTokens output (UNKNOWN)
	res := &fwksched.SchedulingResult{
		PrimaryProfileName: "prefill",
		PrefillProfileName: "prefill",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"prefill": {TargetEndpoints: []fwksched.Endpoint{newStubSchedulingEndpoint(podA)}},
			"decode":  {TargetEndpoints: []fwksched.Endpoint{newStubSchedulingEndpoint(podB)}},
		},
	}

	_ = producer.PreRequest(ctx, req, res)
	require.Equal(t, int64(1), producer.requestTracker.get(idA))
	require.Equal(t, int64(1), producer.requestTracker.get(idB))

	// 2. First Chunk arrives (Early Prefill Release)
	req.SchedulingResult = res
	producer.ResponseBody(ctx, req, &fwkrh.Response{EndOfStream: false, StartOfStream: true}, nil)
	require.Equal(t, int64(0), producer.requestTracker.get(idA), "PodA should be released after first chunk")
	require.Equal(t, int64(1), producer.requestTracker.get(idB), "PodB should still be busy")

	// 3. Final Chunk arrives (Full Cleanup)
	producer.ResponseBody(ctx, req, &fwkrh.Response{EndOfStream: true}, nil)
	require.Equal(t, int64(0), producer.requestTracker.get(idA), "PodA should stay clean")
	require.Equal(t, int64(0), producer.requestTracker.get(idB), "PodB should now be released")
}

func TestInFlightLoadProducer_NotificationCleanup(t *testing.T) {
	t.Parallel()

	producer := newTestProducer(t)
	ctx := context.Background()
	endpointName := "deleted-endpoint"
	endpointID := fullEndpointName(endpointName)

	// Seed load
	producer.requestTracker.add(endpointID, 10)
	producer.tokenTracker.add(endpointID, 1000)

	// Simulate Delete Notification (Endpoint)
	eventEndpoint := datalayer.EndpointEvent{
		Type:     datalayer.EventDelete,
		Endpoint: newStubSchedulingEndpoint(endpointName),
	}

	err := producer.Extract(ctx, eventEndpoint)
	require.NoError(t, err)

	// Verify Cleanup
	require.Equal(t, int64(0), producer.requestTracker.get(endpointID))
	require.Equal(t, int64(0), producer.tokenTracker.get(endpointID))
}

func TestInFlightLoadProducer_DeleteEndpointPrunesOnlyMatchingMetricSeries(t *testing.T) {
	inflightRequests.Reset()
	inflightTokens.Reset()

	producer := newTestProducer(t)
	ctx := context.Background()
	endpointName := "deleted-endpoint"

	inflightTokens.WithLabelValues(endpointName, "default", producer.typedName.Name, "fairness-id", "1").Add(1000)
	inflightRequests.WithLabelValues(endpointName, "default", producer.typedName.Name, "fairness-id", "1").Inc()
	inflightTokens.WithLabelValues(endpointName, "other", producer.typedName.Name, "fairness-id", "1").Add(2000)
	inflightRequests.WithLabelValues(endpointName, "other", producer.typedName.Name, "fairness-id", "1").Add(2)
	inflightTokens.WithLabelValues(endpointName, "default", "other-producer", "fairness-id", "1").Add(3000)
	inflightRequests.WithLabelValues(endpointName, "default", "other-producer", "fairness-id", "1").Add(3)

	require.Equal(t, 3, promtestutil.CollectAndCount(inflightTokens))

	err := producer.Extract(ctx, datalayer.EndpointEvent{
		Type:     datalayer.EventDelete,
		Endpoint: newStubSchedulingEndpoint(endpointName),
	})
	require.NoError(t, err)

	//#nosec G101 -- metric name, not a credential
	expectedTokens := `
# HELP llm_d_epp_inflight_tokens [ALPHA] Current number of in-flight tokens per endpoint (uncached prompt tokens, optionally plus estimated output), as tracked by the in-flight load producer.
# TYPE llm_d_epp_inflight_tokens gauge
llm_d_epp_inflight_tokens{endpoint_name="deleted-endpoint",fairness_id="fairness-id",namespace="default",priority="1",producer_name="other-producer"} 3000
llm_d_epp_inflight_tokens{endpoint_name="deleted-endpoint",fairness_id="fairness-id",namespace="other",priority="1",producer_name="inflight-load-producer"} 2000
`
	require.NoError(t, promtestutil.CollectAndCompare(inflightTokens, strings.NewReader(expectedTokens), "llm_d_epp_inflight_tokens"))

	expectedRequests := `
# HELP llm_d_epp_inflight_requests [ALPHA] Current number of in-flight requests per endpoint, as tracked by the in-flight load producer.
# TYPE llm_d_epp_inflight_requests gauge
llm_d_epp_inflight_requests{endpoint_name="deleted-endpoint",fairness_id="fairness-id",namespace="default",priority="1",producer_name="other-producer"} 3
llm_d_epp_inflight_requests{endpoint_name="deleted-endpoint",fairness_id="fairness-id",namespace="other",priority="1",producer_name="inflight-load-producer"} 2
`
	require.NoError(t, promtestutil.CollectAndCompare(inflightRequests, strings.NewReader(expectedRequests), "llm_d_epp_inflight_requests"))
}

func TestInFlightLoadProducer_DumpState(t *testing.T) {
	t.Parallel()

	producer := &InFlightLoadProducer{
		requestTracker: newConcurrencyTracker(),
		tokenTracker:   newConcurrencyTracker(),
	}
	podA := fullEndpointName("pod-a")
	podB := fullEndpointName("pod-b")

	producer.requestTracker.add(podB, 2)
	producer.tokenTracker.add(podA, 10)
	producer.tokenTracker.add(podB, 20)

	payload, err := producer.DumpState()
	require.NoError(t, err)

	var state inFlightLoadState
	require.NoError(t, json.Unmarshal(payload, &state))
	require.Equal(t, inFlightLoadState{
		Endpoints: []endpointInFlightLoadState{
			{Endpoint: podB, Requests: 2, Tokens: 20},
			{Endpoint: podA, Requests: 0, Tokens: 10},
		},
		TotalEndpoints: 2,
		MaxEndpoints:   fwkplugin.MaxDebugDumpEndpoints,
	}, state)
}

func TestInFlightLoadProducer_DumpStateCapsEndpoints(t *testing.T) {
	t.Parallel()

	producer := &InFlightLoadProducer{
		requestTracker: newConcurrencyTracker(),
		tokenTracker:   newConcurrencyTracker(),
	}
	for i := range fwkplugin.MaxDebugDumpEndpoints + 5 {
		endpointID := fullEndpointName(fmt.Sprintf("pod-%03d", i))
		producer.requestTracker.add(endpointID, int64(i))
	}

	payload, err := producer.DumpState()
	require.NoError(t, err)

	var state inFlightLoadState
	require.NoError(t, json.Unmarshal(payload, &state))
	require.True(t, state.Truncated)
	require.Equal(t, fwkplugin.MaxDebugDumpEndpoints+5, state.TotalEndpoints)
	require.Equal(t, fwkplugin.MaxDebugDumpEndpoints, state.MaxEndpoints)
	require.Len(t, state.Endpoints, fwkplugin.MaxDebugDumpEndpoints)
	require.Equal(t, fullEndpointName("pod-104"), state.Endpoints[0].Endpoint)
	require.Equal(t, int64(104), state.Endpoints[0].Requests)
}

// TestInFlightLoadProducer_FlapDoesNotUnderflow asserts that a request's release lands on the exact
// counter instance it incremented, even after the endpoint is deleted and recreated under the same
// NamespacedName. A release that predates the flap hits the orphaned counter, leaving the live
// counter accurate and never negative. Cases cover the request and token counters across both the
// EndOfStream eviction path (OnEvicted) and the StartOfStream early-release path (releaseTokensEarly).
func TestInFlightLoadProducer_FlapDoesNotUnderflow(t *testing.T) {
	t.Parallel()

	requests := func(p *InFlightLoadProducer, id string) int64 { return p.requestTracker.get(id) }
	tokens := func(p *InFlightLoadProducer, id string) int64 { return p.tokenTracker.get(id) }

	tests := []struct {
		name                     string
		addEstimatedOutputTokens bool
		release                  fwkrh.Response // chunk that triggers the release under test
		read                     func(*InFlightLoadProducer, string) int64
		inputA, inputB           int   // input tokens for requests A and B
		liveAfterA, liveAfterB   int64 // live counter after A's, then B's, PreRequest
		liveAfterReleaseA        int64 // live counter after A releases, while B is still in flight
	}{
		{
			name:    "request counter, EndOfStream eviction",
			release: fwkrh.Response{EndOfStream: true},
			read:    requests,
			inputA:  4, inputB: 4,
			liveAfterA: 1, liveAfterB: 1, liveAfterReleaseA: 1,
		},
		{
			name:                     "token counter, EndOfStream eviction",
			addEstimatedOutputTokens: true, // 4 input + UnknownOutputTokens output (UNKNOWN) per request
			release:                  fwkrh.Response{EndOfStream: true},
			read:                     tokens,
			inputA:                   4, inputB: 4,
			liveAfterA: 4 + UnknownOutputTokens, liveAfterB: 4 + UnknownOutputTokens, liveAfterReleaseA: 4 + UnknownOutputTokens,
		},
		{
			name:    "token counter, StartOfStream early release",
			release: fwkrh.Response{StartOfStream: true}, // output excluded: tokens == input
			read:    tokens,
			inputA:  4, inputB: 6,
			liveAfterA: 4, liveAfterB: 6, liveAfterReleaseA: 6,
		},
	}

	const endpointName = "flap-endpoint"
	extract := func(t *testing.T, p *InFlightLoadProducer, eventType datalayer.EventType, ep datalayer.Endpoint) {
		require.NoError(t, p.Extract(context.Background(), datalayer.EndpointEvent{Type: eventType, Endpoint: ep}))
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			producer := newTestProducer(t)
			producer.addEstimatedOutputTokens = tc.addEstimatedOutputTokens
			ctx := context.Background()
			endpointID := fullEndpointName(endpointName)

			// E joins. The same Endpoint object is reused for its delete so the registeredEndpoints
			// guard allows cleanup (the datalayer's same-pointer add/delete contract).
			epA := newStubSchedulingEndpoint(endpointName)
			extract(t, producer, datalayer.EventAddOrUpdate, epA)
			reqA := makeTokenRequest("req-A", tc.inputA)
			resA := makeSchedulingResult(endpointName)
			_ = producer.PreRequest(ctx, reqA, resA)
			require.Equal(t, tc.liveAfterA, tc.read(producer, endpointID))

			// E flaps and rejoins under the same NamespacedName; B recreates a fresh counter instance.
			extract(t, producer, datalayer.EventDelete, epA)
			require.Equal(t, int64(0), tc.read(producer, endpointID), "counter dropped on delete")
			epB := newStubSchedulingEndpoint(endpointName)
			extract(t, producer, datalayer.EventAddOrUpdate, epB)
			reqB := makeTokenRequest("req-B", tc.inputB)
			resB := makeSchedulingResult(endpointName)
			_ = producer.PreRequest(ctx, reqB, resB)
			require.Equal(t, tc.liveAfterB, tc.read(producer, endpointID), "B recreated the counter")

			// A releases. It must hit the orphaned counter, not B's live one.
			reqA.SchedulingResult = resA
			producer.ResponseBody(ctx, reqA, &tc.release, nil)
			require.Equal(t, tc.liveAfterReleaseA, tc.read(producer, endpointID),
				"A's release must not discount B's live counter")

			// B releases. The live counter settles at 0 and never underflows.
			reqB.SchedulingResult = resB
			producer.ResponseBody(ctx, reqB, &tc.release, nil)
			require.Equal(t, int64(0), tc.read(producer, endpointID), "counter must settle at 0, never negative")
		})
	}
}

// TestInFlightLoadProducer_CrashWithHighLoadDoesNotUnderflow models a pod that crashes while
// holding many in-flight requests: its counter is dropped, the pod rejoins, and the crashed
// requests drain late. Their releases hit the orphaned counter, so the live counter holds only
// post-crash load and never goes negative.
func TestInFlightLoadProducer_CrashWithHighLoadDoesNotUnderflow(t *testing.T) {
	t.Parallel()

	producer := newTestProducer(t)
	ctx := context.Background()
	endpointName := "crash-endpoint"
	endpointID := fullEndpointName(endpointName)

	const inFlight = 8

	// The pod joins and accumulates several in-flight requests.
	epCrashed := newStubSchedulingEndpoint(endpointName)
	require.NoError(t, producer.Extract(ctx, datalayer.EndpointEvent{
		Type:     datalayer.EventAddOrUpdate,
		Endpoint: epCrashed,
	}))
	reqs := make([]*fwksched.InferenceRequest, inFlight)
	results := make([]*fwksched.SchedulingResult, inFlight)
	for i := 0; i < inFlight; i++ {
		reqs[i] = makeTokenRequest(fmt.Sprintf("crash-req-%d", i), 4)
		results[i] = makeSchedulingResult(endpointName)
		_ = producer.PreRequest(ctx, reqs[i], results[i])
	}
	require.Equal(t, int64(inFlight), producer.requestTracker.get(endpointID))

	// The pod crashes: the endpoint is removed, dropping the counter that held
	// all in-flight requests.
	require.NoError(t, producer.Extract(ctx, datalayer.EndpointEvent{
		Type:     datalayer.EventDelete,
		Endpoint: epCrashed,
	}))

	// The pod restarts and rejoins; a fresh request lands on a new counter.
	epNew := newStubSchedulingEndpoint(endpointName)
	require.NoError(t, producer.Extract(ctx, datalayer.EndpointEvent{
		Type:     datalayer.EventAddOrUpdate,
		Endpoint: epNew,
	}))
	reqNew := makeTokenRequest("post-crash-req", 4)
	resNew := makeSchedulingResult(endpointName)
	_ = producer.PreRequest(ctx, reqNew, resNew)
	require.Equal(t, int64(1), producer.requestTracker.get(endpointID))

	// The crashed requests drain late. Each release must hit the orphaned counter, so the live
	// counter holds only the post-crash request throughout.
	for i := 0; i < inFlight; i++ {
		reqs[i].SchedulingResult = results[i]
		producer.ResponseBody(ctx, reqs[i], &fwkrh.Response{EndOfStream: true}, nil)
		require.Equal(t, int64(1), producer.requestTracker.get(endpointID),
			"crashed request's release must hit the orphan, not the live counter")
	}

	// Only the post-crash request remains in flight.
	require.Equal(t, int64(1), producer.requestTracker.get(endpointID))

	reqNew.SchedulingResult = resNew
	producer.ResponseBody(ctx, reqNew, &fwkrh.Response{EndOfStream: true}, nil)
	require.Equal(t, int64(0), producer.requestTracker.get(endpointID))
}

// TestInFlightLoadProducer_StaleDeleteIgnored verifies the registeredEndpoints
// guard: a delete carrying a different Endpoint object than the one currently
// registered (an out-of-order delete for an already-replaced pod) must NOT drop
// the live counter, while the matching delete still cleans up.
func TestInFlightLoadProducer_StaleDeleteIgnored(t *testing.T) {
	t.Parallel()

	producer := newTestProducer(t)
	ctx := context.Background()
	endpointName := "stale-delete-endpoint"
	endpointID := fullEndpointName(endpointName)

	// The current generation of the endpoint is registered and carries load.
	current := newStubSchedulingEndpoint(endpointName)
	require.NoError(t, producer.Extract(ctx, datalayer.EndpointEvent{
		Type:     datalayer.EventAddOrUpdate,
		Endpoint: current,
	}))
	producer.requestTracker.add(endpointID, 3)

	// A stale delete for a previous, already-replaced object (different pointer,
	// same NamespacedName) arrives out of order. It must be ignored.
	stale := newStubSchedulingEndpoint(endpointName)
	require.NoError(t, producer.Extract(ctx, datalayer.EndpointEvent{
		Type:     datalayer.EventDelete,
		Endpoint: stale,
	}))
	require.Equal(t, int64(3), producer.requestTracker.get(endpointID),
		"stale delete for a replaced endpoint must not drop the live counter")

	// The matching delete (the registered object) does clean up.
	require.NoError(t, producer.Extract(ctx, datalayer.EndpointEvent{
		Type:     datalayer.EventDelete,
		Endpoint: current,
	}))
	require.Equal(t, int64(0), producer.requestTracker.get(endpointID))
}

func TestInFlightLoadProducer_ConcurrencyStress(t *testing.T) {
	t.Parallel()

	producer := newTestProducer(t)
	ctx := context.Background()
	endpointName := "stress-endpoint"
	endpointID := fullEndpointName(endpointName)

	const (
		numGoroutines = 50
		opsPerRoutine = 100
	)

	var wg sync.WaitGroup
	wg.Add(numGoroutines)

	for i := 0; i < numGoroutines; i++ {
		go func(g int) {
			defer wg.Done()
			for j := 0; j < opsPerRoutine; j++ {
				reqID := fmt.Sprintf("req-%d-%d", g, j)
				res := makeSchedulingResult(endpointName)
				req := &fwksched.InferenceRequest{RequestID: reqID, SchedulingResult: res}

				_ = producer.PreRequest(ctx, req, res)
				producer.ResponseBody(ctx, req, &fwkrh.Response{EndOfStream: true}, nil)
			}
		}(i)
	}

	wg.Wait()

	require.Equal(t, int64(0), producer.requestTracker.get(endpointID), "request count drift detected")
	require.Equal(t, int64(0), producer.tokenTracker.get(endpointID), "token count drift detected")
}

// --- Helpers ---

func fullEndpointName(name string) string {
	return types.NamespacedName{Name: name, Namespace: "default"}.String()
}

func makeSchedulingResult(endpointName string) *fwksched.SchedulingResult {
	return &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"default": {
				TargetEndpoints: []fwksched.Endpoint{newStubSchedulingEndpoint(endpointName)},
			},
		},
	}
}

type stubSchedulingEndpoint struct {
	fwksched.Endpoint
	metadata *datalayer.EndpointMetadata
	attr     datalayer.AttributeMap
}

func newStubSchedulingEndpoint(name string) *stubSchedulingEndpoint {
	return &stubSchedulingEndpoint{
		metadata: &datalayer.EndpointMetadata{ID: types.NamespacedName{Name: name, Namespace: "default"}},
		attr:     datalayer.NewAttributes(),
	}
}

func (f *stubSchedulingEndpoint) GetMetadata() *datalayer.EndpointMetadata   { return f.metadata }
func (f *stubSchedulingEndpoint) UpdateMetadata(*datalayer.EndpointMetadata) {}
func (f *stubSchedulingEndpoint) GetMetrics() *datalayer.Metrics             { return nil }
func (f *stubSchedulingEndpoint) UpdateMetrics(*datalayer.Metrics)           {}
func (f *stubSchedulingEndpoint) GetAttributes() datalayer.AttributeMap      { return f.attr }
func (f *stubSchedulingEndpoint) String() string                             { return "" }
func (f *stubSchedulingEndpoint) Put(key fwkplugin.DataKey, val datalayer.Cloneable) {
	f.attr.Put(key, val)
}
func (f *stubSchedulingEndpoint) Get(key fwkplugin.DataKey) (datalayer.Cloneable, bool) {
	return f.attr.Get(key)
}
func (f *stubSchedulingEndpoint) Keys() []fwkplugin.DataKey { return f.attr.Keys() }

// TestInFlightLoadProducer_EndOfStreamObservesOutput verifies that the completion tokens
// reported at EndOfStream feed the UNKNOWN output estimate only when the stream ended naturally.
func TestInFlightLoadProducer_EndOfStreamObservesOutput(t *testing.T) {
	producer := newTestProducer(t)
	req := makeTokenRequest("req-observe", 4)
	req.SchedulingResult = &fwksched.SchedulingResult{}

	producer.ResponseBody(context.Background(), req, &fwkrh.Response{
		EndOfStream:      true,
		TerminationCause: fwkrh.TerminationCauseClientDisconnect,
		Usage:            fwkrequest.Usage{CompletionTokens: 50},
	}, nil)
	require.Equal(t, UnknownOutputTokens, producer.tokenEstimator.EstimateOutputFromRequest(req))

	producer.ResponseBody(context.Background(), req, &fwkrh.Response{
		EndOfStream:      true,
		TerminationCause: fwkrh.TerminationCauseNatural,
		Usage:            fwkrequest.Usage{CompletionTokens: 300},
	}, nil)

	require.Equal(t, int64(300), producer.tokenEstimator.EstimateOutputFromRequest(req))
}

func TestInFlightLoadProducer_TTSCompletionDoesNotTrainTextEstimate(t *testing.T) {
	producer := newTestProducer(t)
	req := &fwksched.InferenceRequest{
		RequestID: "req-tts",
		Body: &fwkrequest.InferenceRequestBody{
			TextToSpeech: &fwkrequest.TextToSpeechRequest{Input: "hello"},
		},
		SchedulingResult: &fwksched.SchedulingResult{},
	}

	producer.ResponseBody(context.Background(), req, &fwkrh.Response{
		EndOfStream:      true,
		TerminationCause: fwkrh.TerminationCauseNatural,
		Usage:            fwkrequest.Usage{CompletionTokens: 50},
	}, nil)

	textReq := makeTokenRequest("req-text", 4)
	require.Equal(t, UnknownOutputTokens, producer.tokenEstimator.EstimateOutputFromRequest(textReq))
}

func TestInFlightLoadProducer_TTSCompletionAfterBodyReleaseDoesNotTrainTextEstimate(t *testing.T) {
	producer := newTestProducer(t)
	body := &fwkrequest.InferenceRequestBody{
		TextToSpeech: &fwkrequest.TextToSpeechRequest{Input: "hello"},
	}
	req := &fwksched.InferenceRequest{
		RequestID: "req-tts",
		Headers:   map[string]string{":path": reqcommon.PathAudioSpeech},
		// The handler releases the body once the request is forwarded, before any response arrives.
		Body:             body.ResponsePhaseView(),
		SchedulingResult: &fwksched.SchedulingResult{},
	}

	producer.ResponseBody(context.Background(), req, &fwkrh.Response{
		EndOfStream:      true,
		TerminationCause: fwkrh.TerminationCauseNatural,
		Usage:            fwkrequest.Usage{CompletionTokens: 5000},
	}, nil)

	textReq := makeTokenRequest("req-text", 4)
	require.Equal(t, UnknownOutputTokens, producer.tokenEstimator.EstimateOutputFromRequest(textReq))
}

func TestInFlightLoadProducer_ImageCompletionDoesNotTrainTextEstimate(t *testing.T) {
	producer := newTestProducer(t)
	req := &fwksched.InferenceRequest{
		RequestID: "req-image",
		Body: &fwkrequest.InferenceRequestBody{
			Images: &fwkrequest.ImagesGenerationsRequest{Prompt: "a red apple"},
		},
		SchedulingResult: &fwksched.SchedulingResult{},
	}

	producer.ResponseBody(context.Background(), req, &fwkrh.Response{
		EndOfStream:      true,
		TerminationCause: fwkrh.TerminationCauseNatural,
		Usage:            fwkrequest.Usage{CompletionTokens: 4096},
	}, nil)

	textReq := makeTokenRequest("req-text", 4)
	require.Equal(t, UnknownOutputTokens, producer.tokenEstimator.EstimateOutputFromRequest(textReq))
}

func TestInFlightLoadProducer_ImageCompletionAfterBodyReleaseDoesNotTrainTextEstimate(t *testing.T) {
	producer := newTestProducer(t)
	body := &fwkrequest.InferenceRequestBody{
		Images: &fwkrequest.ImagesGenerationsRequest{Prompt: "a red apple"},
	}
	req := &fwksched.InferenceRequest{
		RequestID:        "req-image",
		Headers:          map[string]string{":path": reqcommon.PathImagesGenerations},
		Body:             body.ResponsePhaseView(),
		SchedulingResult: &fwksched.SchedulingResult{},
	}

	producer.ResponseBody(context.Background(), req, &fwkrh.Response{
		EndOfStream:      true,
		TerminationCause: fwkrh.TerminationCauseNatural,
		Usage:            fwkrequest.Usage{CompletionTokens: 4096},
	}, nil)

	textReq := makeTokenRequest("req-text", 4)
	require.Equal(t, UnknownOutputTokens, producer.tokenEstimator.EstimateOutputFromRequest(textReq))
}

func TestInFlightLoadProducer_TranscriptionCompletionAfterBodyReleaseDoesNotTrainTextEstimate(t *testing.T) {
	for _, path := range []string{reqcommon.PathAudioTranscriptions, reqcommon.PathAudioTranslations} {
		t.Run(strings.TrimPrefix(path, "/v1/audio/"), func(t *testing.T) {
			producer := newTestProducer(t)
			body := &fwkrequest.InferenceRequestBody{
				Transcriptions: &fwkrequest.TranscriptionRequest{Prompt: "transcript"},
			}
			req := &fwksched.InferenceRequest{
				RequestID:        "req-transcription",
				Headers:          map[string]string{":path": path},
				Body:             body.ResponsePhaseView(),
				SchedulingResult: &fwksched.SchedulingResult{},
			}

			producer.ResponseBody(context.Background(), req, &fwkrh.Response{
				EndOfStream:      true,
				TerminationCause: fwkrh.TerminationCauseNatural,
				Usage:            fwkrequest.Usage{CompletionTokens: 4096},
			}, nil)

			textReq := makeTokenRequest("req-text", 4)
			require.Equal(t, UnknownOutputTokens, producer.tokenEstimator.EstimateOutputFromRequest(textReq))
		})
	}
}

// makeTokenRequest builds a request whose tokenized prompt carries inputTokens token IDs,
// which is what the estimator reads to derive the input token count. No outlen-bucket
// attribute is set, so the estimator reads the request as UNKNOWN (the zero value) --
// matching a deployment where the outlen-bucket plugin is not enabled, hence the
// UnknownOutputTokens output the counter-tracking tests expect.
func makeTokenRequest(requestID string, inputTokens int) *fwksched.InferenceRequest {
	return &fwksched.InferenceRequest{
		RequestID: requestID,
		Body: &fwkrequest.InferenceRequestBody{
			TokenizedRequest: &fwkrequest.TokenizedRequest{
				Prompts: []fwkrequest.PromptTokens{{TokenIDs: make([]uint32, inputTokens)}},
			},
		},
	}
}

// TestInFlightLoadProducer_ExcludeOutputTokens_StartOfStreamRelease verifies that when
// AddEstimatedOutputTokens is false, token counters are released as soon as the first chunk
// arrives (StartOfStream), while request counters are released only on EndOfStream.
func TestInFlightLoadProducer_ExcludeOutputTokens_StartOfStreamRelease(t *testing.T) {
	t.Parallel()

	producer := newTestProducer(t)
	producer.addEstimatedOutputTokens = false
	ctx := context.Background()
	endpointName := "exclude-output-endpoint"
	endpointID := fullEndpointName(endpointName)

	// 4 input tokens. Output tokens are excluded.
	req := makeTokenRequest("req-no-output", 4)
	res := makeSchedulingResult(endpointName)
	_ = producer.PreRequest(ctx, req, res)
	require.Equal(t, int64(1), producer.requestTracker.get(endpointID))
	require.Equal(t, int64(4), producer.tokenTracker.get(endpointID), "only input tokens should be tracked")
	require.Equal(t, int64(1), producer.pendingTracker.get(endpointID))

	// First chunk arrives: tokens released, request still in flight.
	req.SchedulingResult = res
	producer.ResponseBody(ctx, req, &fwkrh.Response{StartOfStream: true}, nil)
	require.Equal(t, int64(1), producer.requestTracker.get(endpointID), "request counter should still be held")
	require.Equal(t, int64(0), producer.tokenTracker.get(endpointID), "tokens should be released at StartOfStream")
	require.Equal(t, int64(0), producer.pendingTracker.get(endpointID), "the request is no longer pending after its first chunk")

	// EndOfStream releases the request counter.
	producer.ResponseBody(ctx, req, &fwkrh.Response{EndOfStream: true}, nil)
	require.Equal(t, int64(0), producer.requestTracker.get(endpointID))
	require.Equal(t, int64(0), producer.tokenTracker.get(endpointID))
	require.Equal(t, int64(0), producer.pendingTracker.get(endpointID))
}

// TestInFlightLoadProducer_PendingRequests verifies that a request is pending
// while its tokens are counted, also when they are 0 (a full cache hit), and
// that the pending count is released once on every path.
func TestInFlightLoadProducer_PendingRequests(t *testing.T) {
	t.Parallel()

	producer := newTestProducer(t)
	producer.addEstimatedOutputTokens = false
	ctx := context.Background()
	endpoint := newStubSchedulingEndpoint("pending-endpoint")
	require.NoError(t, producer.Extract(ctx, datalayer.EndpointEvent{Type: datalayer.EventAddOrUpdate, Endpoint: endpoint}))
	res := makeSchedulingResult("pending-endpoint")

	pendingRequests := func() int64 {
		val, ok := endpoint.Get(producer.dk)
		require.True(t, ok)
		return val.(*attrconcurrency.InFlightLoad).PendingRequests
	}

	cached := makeTokenRequest("pending-cached", 0)
	require.NoError(t, producer.PreRequest(ctx, cached, res))
	reaped := makeTokenRequest("pending-reaped", 4)
	require.NoError(t, producer.PreRequest(ctx, reaped, res))
	require.Equal(t, int64(2), pendingRequests(), "a request with 0 tokens is still pending")

	cached.SchedulingResult = res
	producer.ResponseBody(ctx, cached, &fwkrh.Response{StartOfStream: true}, nil)
	producer.ResponseBody(ctx, cached, &fwkrh.Response{EndOfStream: true}, nil)
	require.Equal(t, int64(1), pendingRequests())

	producer.PluginState.Delete(reaped.RequestID)
	require.Equal(t, int64(0), pendingRequests(), "the janitor releases the pending count")
	reaped.SchedulingResult = res
	producer.ResponseBody(ctx, reaped, &fwkrh.Response{EndOfStream: true}, nil)
	require.Equal(t, int64(0), pendingRequests(), "a late end of stream does not release it twice")
}

// TestInFlightLoadProducer_ExcludeOutputTokens_PrefillReleasedAtStartOfStream verifies
// that when AddEstimatedOutputTokens is false, the prefill profile's request counter is
// released at StartOfStream (the first chunk means prefill has completed and handed off),
// while the decode profile's request counter is held until EndOfStream.
func TestInFlightLoadProducer_ExcludeOutputTokens_PrefillReleasedAtStartOfStream(t *testing.T) {
	t.Parallel()

	producer := newTestProducer(t)
	producer.addEstimatedOutputTokens = false
	ctx := context.Background()
	prefillID := fullEndpointName("prefill-endpoint")
	decodeID := fullEndpointName("decode-endpoint")

	// 4 input tokens per profile. Output tokens are excluded.
	req := makeTokenRequest("req-pd-no-output", 4)
	res := &fwksched.SchedulingResult{
		PrimaryProfileName: "decode",
		PrefillProfileName: "prefill",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"prefill": {TargetEndpoints: []fwksched.Endpoint{newStubSchedulingEndpoint("prefill-endpoint")}},
			"decode":  {TargetEndpoints: []fwksched.Endpoint{newStubSchedulingEndpoint("decode-endpoint")}},
		},
	}
	_ = producer.PreRequest(ctx, req, res)
	require.Equal(t, int64(1), producer.requestTracker.get(prefillID))
	require.Equal(t, int64(1), producer.requestTracker.get(decodeID))
	require.Equal(t, int64(4), producer.tokenTracker.get(prefillID))
	require.Equal(t, int64(4), producer.tokenTracker.get(decodeID))

	// First chunk: prefill is fully released (request included), decode keeps its
	// request counter with tokens released.
	req.SchedulingResult = res
	producer.ResponseBody(ctx, req, &fwkrh.Response{StartOfStream: true}, nil)
	require.Equal(t, int64(0), producer.requestTracker.get(prefillID), "prefill request should be released at StartOfStream")
	require.Equal(t, int64(0), producer.tokenTracker.get(prefillID))
	require.Equal(t, int64(1), producer.requestTracker.get(decodeID), "decode request should still be held")
	require.Equal(t, int64(0), producer.tokenTracker.get(decodeID), "decode tokens should be released at StartOfStream")

	// EndOfStream releases the decode request counter.
	producer.ResponseBody(ctx, req, &fwkrh.Response{EndOfStream: true}, nil)
	require.Equal(t, int64(0), producer.requestTracker.get(decodeID))
	require.Equal(t, int64(0), producer.tokenTracker.get(decodeID))
}

// TestInFlightLoadProducer_ExcludeOutputTokens_SingleChunk verifies that a single-chunk
// response (StartOfStream && EndOfStream both true) releases both tokens and the request.
func TestInFlightLoadProducer_ExcludeOutputTokens_SingleChunk(t *testing.T) {
	t.Parallel()

	producer := newTestProducer(t)
	producer.addEstimatedOutputTokens = false
	ctx := context.Background()
	endpointName := "single-chunk-endpoint"
	endpointID := fullEndpointName(endpointName)

	req := makeTokenRequest("req-single", 4)
	res := makeSchedulingResult(endpointName)
	_ = producer.PreRequest(ctx, req, res)
	require.Equal(t, int64(4), producer.tokenTracker.get(endpointID))

	req.SchedulingResult = res
	producer.ResponseBody(ctx, req, &fwkrh.Response{StartOfStream: true, EndOfStream: true}, nil)
	require.Equal(t, int64(0), producer.requestTracker.get(endpointID))
	require.Equal(t, int64(0), producer.tokenTracker.get(endpointID))
}

// TestInFlightLoadProducer_PrefixCacheDiscount verifies that when PrefixCacheMatchInfo
// is published on the endpoint, the matched prefix is excluded from the tracked input
// tokens, and that release subtracts the same (discounted) amount.
func TestInFlightLoadProducer_PrefixCacheDiscount(t *testing.T) {
	t.Parallel()

	producer := newTestProducer(t)
	ctx := context.Background()
	endpointName := "prefix-cache-endpoint"
	endpointID := fullEndpointName(endpointName)

	// 8 input tokens. Output = UnknownOutputTokens (UNKNOWN flat).
	// With block_size=4, total=2 blocks, matched=1 block (4 tokens cached):
	//   uncached_input = (2-1)*4 + max(0, 8-2*4) = 4
	//   total tokens = 4 + UnknownOutputTokens
	endpoint := newStubSchedulingEndpoint(endpointName)
	endpoint.Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(1, 2, 4))

	req := makeTokenRequest("req-prefix", 8)
	res := &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"default": {TargetEndpoints: []fwksched.Endpoint{endpoint}},
		},
	}

	_ = producer.PreRequest(ctx, req, res)
	require.Equal(t, int64(1), producer.requestTracker.get(endpointID))
	require.Equal(t, int64(4)+UnknownOutputTokens, producer.tokenTracker.get(endpointID),
		"only uncached input (4) plus output (UnknownOutputTokens) should be tracked")

	// Release uses the exact stored value, returning to zero.
	req.SchedulingResult = res
	producer.ResponseBody(ctx, req, &fwkrh.Response{EndOfStream: true}, nil)
	require.Equal(t, int64(0), producer.requestTracker.get(endpointID))
	require.Equal(t, int64(0), producer.tokenTracker.get(endpointID),
		"release should subtract the same discounted amount that was added")
}

func TestInFlightLoadProducer_CachedTokenEstimate(t *testing.T) {
	t.Parallel()

	for _, tt := range []struct {
		name    string
		prompts [][]uint32
		cached  int
		want    int64
	}{
		{"partial_final_block", [][]uint32{seq(0, 65)}, 64, 1},
		// Each prompt is indexed up to 64 tokens. Only the first prompt hits.
		{"capped_batch", [][]uint32{{7}, seq(100, 128)}, 1, 128},
		{"explicit_zero", [][]uint32{seq(0, 65)}, 0, 65},
		{"negative_estimate", [][]uint32{seq(0, 65)}, -1, 65},
		{"estimate_exceeds_input", [][]uint32{seq(0, 65)}, 70, 0},
	} {
		t.Run(tt.name, func(t *testing.T) {
			ctx := t.Context()
			p := newEngineLoadTestProducer(ctx, t, Config{})
			req := newStampedRequest(tt.name, tt.prompts...)
			req.SchedulingResult = makeSchedulingResult("cached")
			ep := req.SchedulingResult.PrimaryEndpoint()
			ep.Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(1, 2, 64).WithCachedTokens(tt.cached))

			require.NoError(t, p.Produce(ctx, req, []fwksched.Endpoint{ep}))
			value, ok := ep.Get(attrconcurrency.UncachedRequestTokensDataKey)
			require.True(t, ok)
			require.Equal(t, tt.want, value.(*attrconcurrency.UncachedRequestTokens).Tokens)

			require.NoError(t, p.PreRequest(ctx, req, req.SchedulingResult))
			id := ep.GetMetadata().ID.String()
			require.Equal(t, tt.want, p.GetTokens(id))
			p.ResponseBody(ctx, req, &fwkrh.Response{EndOfStream: true}, nil)
			require.Zero(t, p.GetTokens(id))
			require.Zero(t, p.GetRequests(id))
		})
	}
}

// TestInFlightLoadProducer_PrefixCacheDiscount_PerEndpoint verifies that two profiles
// targeting different endpoints with different prefix-cache match levels each get their
// own discounted token amount, and that both counters return to zero after release.
func TestInFlightLoadProducer_PrefixCacheDiscount_PerEndpoint(t *testing.T) {
	t.Parallel()

	producer := newTestProducer(t)
	ctx := context.Background()
	podA := "pod-a-cached"
	podB := "pod-b-uncached"
	idA := fullEndpointName(podA)
	idB := fullEndpointName(podB)

	// 8 input tokens, output UnknownOutputTokens (UNKNOWN flat).
	epA := newStubSchedulingEndpoint(podA)
	epA.Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(2, 2, 4)) // fully cached
	epB := newStubSchedulingEndpoint(podB)
	epB.Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(0, 2, 4)) // none cached

	req := makeTokenRequest("req-multi-cache", 8)
	res := &fwksched.SchedulingResult{
		PrimaryProfileName: "prefill",
		PrefillProfileName: "prefill",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"prefill": {TargetEndpoints: []fwksched.Endpoint{epA}},
			"decode":  {TargetEndpoints: []fwksched.Endpoint{epB}},
		},
	}

	_ = producer.PreRequest(ctx, req, res)
	require.Equal(t, int64(0)+UnknownOutputTokens, producer.tokenTracker.get(idA), "fully cached: only output tokens")
	require.Equal(t, int64(8)+UnknownOutputTokens, producer.tokenTracker.get(idB), "uncached: input + output")

	// Drive the response lifecycle: StartOfStream releases prefill, EndOfStream releases decode.
	req.SchedulingResult = res
	producer.ResponseBody(ctx, req, &fwkrh.Response{StartOfStream: true}, nil)
	producer.ResponseBody(ctx, req, &fwkrh.Response{EndOfStream: true}, nil)
	require.Equal(t, int64(0), producer.tokenTracker.get(idA))
	require.Equal(t, int64(0), producer.tokenTracker.get(idB))
	require.Equal(t, int64(0), producer.requestTracker.get(idA))
	require.Equal(t, int64(0), producer.requestTracker.get(idB))
}

// TestInFlightLoadProducer_BalancedAddRelease_MultipleProfilesSameEndpoint verifies that
// when multiple profiles target the same endpoint, each contributes to the counters
// independently and each release subtracts the exact added amount, returning counters
// to their pre-request baseline.
func TestInFlightLoadProducer_BalancedAddRelease_MultipleProfilesSameEndpoint(t *testing.T) {
	t.Parallel()

	producer := newTestProducer(t)
	ctx := context.Background()
	endpointName := "shared-endpoint"
	endpointID := fullEndpointName(endpointName)

	// 4 input + UnknownOutputTokens output (UNKNOWN) per profile.
	// Two profiles both targeting the same endpoint => 2 requests, 2x that.
	perProfile := int64(4) + UnknownOutputTokens
	req := makeTokenRequest("req-shared", 4)
	res := &fwksched.SchedulingResult{
		PrimaryProfileName: "prefill",
		PrefillProfileName: "prefill",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"prefill": {TargetEndpoints: []fwksched.Endpoint{newStubSchedulingEndpoint(endpointName)}},
			"decode":  {TargetEndpoints: []fwksched.Endpoint{newStubSchedulingEndpoint(endpointName)}},
		},
	}

	_ = producer.PreRequest(ctx, req, res)
	require.Equal(t, int64(2), producer.requestTracker.get(endpointID))
	require.Equal(t, 2*perProfile, producer.tokenTracker.get(endpointID))

	// StartOfStream releases the prefill profile only (1 request, one profile's tokens).
	req.SchedulingResult = res
	producer.ResponseBody(ctx, req, &fwkrh.Response{StartOfStream: true}, nil)
	require.Equal(t, int64(1), producer.requestTracker.get(endpointID))
	require.Equal(t, perProfile, producer.tokenTracker.get(endpointID))

	// EndOfStream releases the remaining (decode) profile.
	producer.ResponseBody(ctx, req, &fwkrh.Response{EndOfStream: true}, nil)
	require.Equal(t, int64(0), producer.requestTracker.get(endpointID))
	require.Equal(t, int64(0), producer.tokenTracker.get(endpointID),
		"counters must return to zero with no drift across profiles")
}

// TestInFlightLoadProducer_ExcludeOutputTokens_EndOfStreamWithoutStart verifies the
// safety net for non-streaming or error paths: when addEstimatedOutputTokens=false and
// ResponseBody delivers EndOfStream without ever seeing StartOfStream, the token
// counter and request counter must both drain (tokens are normally released at
// StartOfStream, so a missing StartOfStream would otherwise leak them).
func TestInFlightLoadProducer_ExcludeOutputTokens_EndOfStreamWithoutStart(t *testing.T) {
	t.Parallel()

	producer := newTestProducer(t)
	producer.addEstimatedOutputTokens = false
	ctx := context.Background()
	endpointName := "no-start-endpoint"
	endpointID := fullEndpointName(endpointName)

	req := makeTokenRequest("req-no-start", 4) // 4 input tokens
	res := &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"default": {TargetEndpoints: []fwksched.Endpoint{newStubSchedulingEndpoint(endpointName)}},
		},
	}

	_ = producer.PreRequest(ctx, req, res)
	require.Equal(t, int64(1), producer.requestTracker.get(endpointID))
	require.Equal(t, int64(4), producer.tokenTracker.get(endpointID))

	// EndOfStream only (no StartOfStream): both counters must drain.
	req.SchedulingResult = res
	producer.ResponseBody(ctx, req, &fwkrh.Response{EndOfStream: true}, nil)
	require.Equal(t, int64(0), producer.requestTracker.get(endpointID))
	require.Equal(t, int64(0), producer.tokenTracker.get(endpointID),
		"tokens must be released on EndOfStream even if StartOfStream was never seen")

	// PluginState entry should be gone too (no leak).
	key := fwkplugin.StateKey(addedTokensKey(endpointID, "default"))
	_, err := producer.PluginState.Read(req.RequestID, key)
	require.ErrorIs(t, err, fwkplugin.ErrNotFound, "PluginState entry must be released")
}

// TestInFlightLoadProducer_Eviction verifies that global counters are rolled back
// when a request is explicitly deleted from PluginState (simulating either
// end-of-stream cleanup or janitor reaping).
func TestInFlightLoadProducer_Eviction(t *testing.T) {
	producer := newTestProducer(t)
	ctx := context.Background()
	endpointName := "eviction-endpoint"
	endpointID := fullEndpointName(endpointName)

	// 1. PreRequest: Adds load
	req := makeTokenRequest("req-eviction", 4) // 4 input + UnknownOutputTokens output (UNKNOWN)
	res := makeSchedulingResult(endpointName)
	_ = producer.PreRequest(ctx, req, res)

	require.Equal(t, int64(1), producer.requestTracker.get(endpointID))
	require.Equal(t, int64(4)+UnknownOutputTokens, producer.tokenTracker.get(endpointID))

	// 2. Explicitly delete the request (simulates what the janitor or EOS cleanup does).
	producer.PluginState.Delete(req.RequestID)

	// 3. Verify counters rolled back automatically via OnEvicted callback
	require.Equal(t, int64(0), producer.requestTracker.get(endpointID), "request counter should have rolled back via Eviction")
	require.Equal(t, int64(0), producer.tokenTracker.get(endpointID), "token counter should have rolled back via Eviction")
}

// TestInFlightLoadProducer_Touch verifies that intermediate chunks extend the
// request's lifetime in PluginState.
func TestInFlightLoadProducer_Touch(t *testing.T) {
	producer := newTestProducer(t)
	ctx := context.Background()
	endpointName := "touch-endpoint"

	req := makeTokenRequest("req-touch", 4)
	res := makeSchedulingResult(endpointName)
	_ = producer.PreRequest(ctx, req, res)

	// Get initial access time
	t1, ok := producer.PluginState.LastAccessTime(req.RequestID)
	require.True(t, ok)

	// Simulate intermediate chunks until access time is updated.
	// We use Eventually to handle coarse timer resolution or busy CI runners.
	require.Eventually(t, func() bool {
		req.SchedulingResult = res
		producer.ResponseBody(ctx, req, &fwkrh.Response{EndOfStream: false, StartOfStream: false}, nil)

		t2, ok := producer.PluginState.LastAccessTime(req.RequestID)
		return ok && t2.After(t1)
	}, 1*time.Second, 10*time.Millisecond, "Touch should have extended the lifetime")
}

// TestInFlightLoadProducer_LateResponseAfterReap verifies that if a ResponseBody
// arrives after the janitor has already reaped the request, we do NOT double-decrement.
func TestInFlightLoadProducer_LateResponseAfterReap(t *testing.T) {
	producer := newTestProducer(t)
	ctx := context.Background()
	endpointName := "late-endpoint"
	endpointID := fullEndpointName(endpointName)

	req := makeTokenRequest("req-late", 4) // 4 input + UnknownOutputTokens output (UNKNOWN)
	res := makeSchedulingResult(endpointName)
	_ = producer.PreRequest(ctx, req, res)

	require.Equal(t, int64(1), producer.requestTracker.get(endpointID))
	require.Equal(t, int64(4)+UnknownOutputTokens, producer.tokenTracker.get(endpointID))

	// Simulate janitor reap
	producer.PluginState.Delete(req.RequestID)
	require.Equal(t, int64(0), producer.requestTracker.get(endpointID), "counters should be 0 after reap")

	// Late ResponseBody arrives
	req.SchedulingResult = res
	producer.ResponseBody(ctx, req, &fwkrh.Response{EndOfStream: true}, nil)

	// Verify no double-decrement
	require.Equal(t, int64(0), producer.requestTracker.get(endpointID), "counters should NOT go negative")
	require.Equal(t, int64(0), producer.tokenTracker.get(endpointID))
}

func TestCrossReplicaStateKeepsSyncerTTL(t *testing.T) {
	require.Zero(t, newTestProducer(t).CrossReplicaState().StateTTL,
		"dead in-flight load must expire with the syncer TTL")
}

// newTestProducerWithFastJanitor rebuilds the producer's PluginState with a
// short staleness threshold and cleanup interval so tests can exercise the real
// janitor goroutine.
func newTestProducerWithFastJanitor(t testing.TB) *InFlightLoadProducer {
	producer := newTestProducer(t)
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	producer.PluginState = fwkplugin.NewPluginState(ctx,
		fwkplugin.WithStalenessThreshold(50*time.Millisecond),
		fwkplugin.WithCleanupInterval(10*time.Millisecond))
	return producer
}

// TestInFlightLoadProducer_JanitorSkipsLiveRequest is the issue #2295
// regression: a request that produces no response chunk past the staleness
// threshold must keep its in-flight contribution while its stream ctx is
// alive, and lose it once the ctx dies without end-of-stream cleanup.
func TestInFlightLoadProducer_JanitorSkipsLiveRequest(t *testing.T) {
	producer := newTestProducerWithFastJanitor(t)
	endpointName := "janitor-endpoint"
	endpointID := fullEndpointName(endpointName)

	reqCtx, reqCancel := context.WithCancel(context.Background())
	t.Cleanup(reqCancel)

	req := makeTokenRequest("req-janitor", 4) // 4 input + UnknownOutputTokens output (UNKNOWN)
	res := makeSchedulingResult(endpointName)
	_ = producer.PreRequest(reqCtx, req, res)
	require.Equal(t, int64(1), producer.requestTracker.get(endpointID))
	require.Equal(t, int64(4)+UnknownOutputTokens, producer.tokenTracker.get(endpointID))

	// Several janitor sweeps past the threshold, no chunks: counters must hold.
	time.Sleep(150 * time.Millisecond)
	require.Equal(t, int64(1), producer.requestTracker.get(endpointID),
		"janitor rolled back counters of a live request")
	require.Equal(t, int64(4)+UnknownOutputTokens, producer.tokenTracker.get(endpointID))

	// Ctx dies without EndOfStream (a genuinely leaked entry): the janitor
	// reclaims it. This also proves the janitor is running in this test, so the
	// hold-assertions above are not passing vacuously.
	reqCancel()
	require.Eventually(t, func() bool {
		return producer.requestTracker.get(endpointID) == 0 && producer.tokenTracker.get(endpointID) == 0
	}, 2*time.Second, 10*time.Millisecond, "janitor should reap once the request ctx is done")
}

// TestInFlightLoadProducer_EndOfStreamAfterJanitorSkip verifies the normal
// completion path still decrements exactly once after the janitor has been
// skipping a live request.
func TestInFlightLoadProducer_EndOfStreamAfterJanitorSkip(t *testing.T) {
	producer := newTestProducerWithFastJanitor(t)
	endpointName := "janitor-eos-endpoint"
	endpointID := fullEndpointName(endpointName)

	reqCtx, reqCancel := context.WithCancel(context.Background())

	req := makeTokenRequest("req-janitor-eos", 4)
	res := makeSchedulingResult(endpointName)
	_ = producer.PreRequest(reqCtx, req, res)

	time.Sleep(150 * time.Millisecond)
	require.Equal(t, int64(1), producer.requestTracker.get(endpointID),
		"counters must still be held when EndOfStream arrives")

	req.SchedulingResult = res
	producer.ResponseBody(context.Background(), req, &fwkrh.Response{EndOfStream: true}, nil)
	require.Equal(t, int64(0), producer.requestTracker.get(endpointID))
	require.Equal(t, int64(0), producer.tokenTracker.get(endpointID))

	// Late ctx cancellation plus further sweeps must not decrement again.
	reqCancel()
	time.Sleep(50 * time.Millisecond)
	require.Equal(t, int64(0), producer.requestTracker.get(endpointID), "no double decrement after EndOfStream")
	require.Equal(t, int64(0), producer.tokenTracker.get(endpointID))
}

// TestInFlightLoadProducer_JanitorReapsStalledStreamWithLiveContext verifies
// that once response streaming starts, liveness is governed by per-chunk Touch
// calls so the janitor reclaims counters if the stream stalls before
// EndOfStream even while the ext_proc stream ctx remains open (issue #3710).
func TestInFlightLoadProducer_JanitorReapsStalledStreamWithLiveContext(t *testing.T) {
	producer := newTestProducerWithFastJanitor(t)
	prefillID := fullEndpointName("prefill-pod")
	decodeID := fullEndpointName("decode-pod")

	reqCtx, reqCancel := context.WithCancel(context.Background())
	t.Cleanup(reqCancel)

	req := makeTokenRequest("req-janitor-stalled-stream", 4)
	res := &fwksched.SchedulingResult{
		PrimaryProfileName: "decode",
		PrefillProfileName: "prefill",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"prefill": {TargetEndpoints: []fwksched.Endpoint{newStubSchedulingEndpointWithRole("prefill-pod", bylabel.RolePrefill)}},
			"decode":  {TargetEndpoints: []fwksched.Endpoint{newStubSchedulingEndpointWithRole("decode-pod", bylabel.RoleDecode)}},
		},
	}
	_ = producer.PreRequest(reqCtx, req, res)

	// Before any response chunk arrives, the live ctx protects silent prefill
	// wait across janitor sweeps (#2295).
	time.Sleep(150 * time.Millisecond)
	require.Equal(t, int64(1), producer.requestTracker.get(prefillID),
		"prefill counter must hold before the first response chunk while reqCtx is alive")
	require.Equal(t, int64(4), producer.tokenTracker.get(prefillID))
	require.Equal(t, int64(1), producer.requestTracker.get(decodeID),
		"decode counter must hold before the first response chunk while reqCtx is alive")
	require.Equal(t, UnknownOutputTokens, producer.tokenTracker.get(decodeID))

	// First streaming chunk arrives: prefill load is released, decode stays
	// held, and liveness hands off from reqCtx to per-chunk Touch.
	req.SchedulingResult = res
	producer.ResponseBody(reqCtx, req, &fwkrh.Response{StartOfStream: true, EndOfStream: false}, nil)
	require.Equal(t, int64(0), producer.requestTracker.get(prefillID))
	require.Equal(t, int64(0), producer.tokenTracker.get(prefillID))
	require.Equal(t, int64(1), producer.requestTracker.get(decodeID))
	require.Equal(t, UnknownOutputTokens, producer.tokenTracker.get(decodeID))

	// Intermediate chunks spaced within the 50ms staleness window keep decode alive.
	for range 5 {
		time.Sleep(20 * time.Millisecond)
		producer.ResponseBody(reqCtx, req, &fwkrh.Response{StartOfStream: false, EndOfStream: false}, nil)
	}
	require.Equal(t, int64(1), producer.requestTracker.get(decodeID),
		"active streaming chunks must keep decode counters alive past the initial staleness window")
	require.Equal(t, UnknownOutputTokens, producer.tokenTracker.get(decodeID))

	// Upstream stalls mid-stream without sending EndOfStream while reqCtx stays open.
	require.NoError(t, reqCtx.Err())
	require.Eventually(t, func() bool {
		return producer.requestTracker.get(decodeID) == 0 && producer.tokenTracker.get(decodeID) == 0
	}, 2*time.Second, 10*time.Millisecond, "janitor should reap stalled decode stream once Touch expires even with open reqCtx")

	// Late EndOfStream or ctx teardown after reaping must not underflow counters.
	producer.ResponseBody(reqCtx, req, &fwkrh.Response{EndOfStream: true}, nil)
	reqCancel()
	time.Sleep(50 * time.Millisecond)
	require.Equal(t, int64(0), producer.requestTracker.get(prefillID))
	require.Equal(t, int64(0), producer.tokenTracker.get(prefillID))
	require.Equal(t, int64(0), producer.requestTracker.get(decodeID))
	require.Equal(t, int64(0), producer.tokenTracker.get(decodeID))
}

func TestInFlightLoadProducer_AtomicTokenRelease_Concurrent(t *testing.T) {
	producer := newTestProducer(t)
	ctx := context.Background()
	endpointName := "race-endpoint"
	endpointID := fullEndpointName(endpointName)

	req := makeTokenRequest("req-race", 4) // 4 input + UnknownOutputTokens output (UNKNOWN)
	res := makeSchedulingResult(endpointName)
	_ = producer.PreRequest(ctx, req, res)
	require.Equal(t, int64(4)+UnknownOutputTokens, producer.tokenTracker.get(endpointID))

	// Fire releaseTokensEarly and an explicit Delete concurrently. Whichever
	// wins the Swap does the decrement; the other is a no-op. Net must be 0.
	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		producer.releaseTokensEarly(res.ProfileResults["default"].TargetEndpoints[0], req.RequestID, "default")
	}()
	go func() {
		defer wg.Done()
		producer.PluginState.Delete(req.RequestID)
	}()
	wg.Wait()

	require.Equal(t, int64(0), producer.tokenTracker.get(endpointID))
	require.Equal(t, int64(0), producer.requestTracker.get(endpointID))
}

func TestUncachedInputTokens_Overestimate(t *testing.T) {
	// Setup:
	// inputTokens (estimated) = 5
	// PrefixCacheMatchInfo: matchBlocks=1, totalBlocks=2, blockSizeTokens=4
	//   indexedTokens = 2 * 4 = 8
	//   matchedTokens = 1 * 4 = 4

	endpoint := newStubSchedulingEndpoint("test-ep")
	endpoint.Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(1, 2, 4))

	inputTokens := int64(5)

	uncached := uncachedInputTokens(endpoint, inputTokens, attrprefix.PrefixCacheMatchInfoDataKey)

	// When the prefix cache says 4 tokens are definitely uncached in the indexed portion (8-4),
	// we trust that over the smaller (approximate) estimate of 5.
	require.Equal(t, int64(4), uncached, "should trust the prefix cache's uncached count (indexed-matched) over the smaller estimate")
}

func TestUncachedInputTokens_UsesCachedBlockCount(t *testing.T) {
	t.Run("tier-weighted precise match", func(t *testing.T) {
		// MatchBlocks is tier-weighted (1), CachedBlockCount is the literal count (4):
		// 32 indexed tokens minus 4 cached blocks of 4.
		endpoint := newStubSchedulingEndpoint("test-ep")
		endpoint.Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(1, 8, 4).WithCachedBlockCount(4))

		require.Equal(t, int64(16), uncachedInputTokens(endpoint, 32, attrprefix.PrefixCacheMatchInfoDataKey))
	})

	t.Run("match without a separate cached count", func(t *testing.T) {
		// CachedBlockCount defaults to MatchBlocks for a block-only match.
		endpoint := newStubSchedulingEndpoint("test-ep")
		endpoint.Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(2, 8, 4))

		require.Equal(t, int64(24), uncachedInputTokens(endpoint, 32, attrprefix.PrefixCacheMatchInfoDataKey))
	})
}

func TestUncachedInputTokens_PartialFinalBlock(t *testing.T) {
	tests := []struct {
		name        string
		inputTokens int64
		matchBlocks int
		totalBlocks int
		blockSize   int
		want        int64
	}{
		{
			// 100 tokens round up to 2 blocks of 64 (128 indexed); nothing is
			// cached, so the charge stays at the prompt's own 100.
			name:        "partial_final_block_no_match",
			inputTokens: 100,
			matchBlocks: 0,
			totalBlocks: 2,
			blockSize:   64,
			want:        100,
		},
		{
			// 128 tokens are exactly 2 blocks, so the clamp does not bite.
			name:        "exact_block_alignment",
			inputTokens: 128,
			matchBlocks: 0,
			totalBlocks: 2,
			blockSize:   64,
			want:        128,
		},
		{
			// 8 indexed minus 4 cached (input 5) is the smaller count and wins.
			name:        "indexed_smaller_than_input",
			inputTokens: 5,
			matchBlocks: 1,
			totalBlocks: 2,
			blockSize:   4,
			want:        4,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			endpoint := newStubSchedulingEndpoint("test-ep")
			endpoint.Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(tt.matchBlocks, tt.totalBlocks, tt.blockSize))

			require.Equal(t, tt.want, uncachedInputTokens(endpoint, tt.inputTokens, attrprefix.PrefixCacheMatchInfoDataKey))
		})
	}
}

func TestInFlightLoadProducer_PanicSafety(t *testing.T) {
	producer := newTestProducer(t)
	ctx := context.Background()

	t.Run("ExtractEndpoint", func(t *testing.T) {
		// 1. Nil Endpoint
		require.NotPanics(t, func() {
			_ = producer.Extract(ctx, datalayer.EndpointEvent{Type: datalayer.EventDelete, Endpoint: nil})
		})

		// 2. Nil Metadata
		stub := newStubSchedulingEndpoint("nil-meta")
		stub.metadata = nil
		require.NotPanics(t, func() {
			_ = producer.Extract(ctx, datalayer.EndpointEvent{Type: datalayer.EventDelete, Endpoint: stub})
		})
	})

	t.Run("Produce", func(t *testing.T) {
		// 1. Nil Endpoints slice
		require.NotPanics(t, func() {
			_ = producer.Produce(ctx, nil, nil)
		})

		// 2. Slice with nil endpoint
		require.NotPanics(t, func() {
			_ = producer.Produce(ctx, nil, []fwksched.Endpoint{nil})
		})

		// 3. Endpoint with nil metadata
		stub := newStubSchedulingEndpoint("nil-meta")
		stub.metadata = nil
		require.NotPanics(t, func() {
			_ = producer.Produce(ctx, nil, []fwksched.Endpoint{stub})
		})
	})

	t.Run("PreRequest", func(t *testing.T) {
		// 1. Nil Result
		require.NotPanics(t, func() {
			_ = producer.PreRequest(ctx, nil, nil)
		})

		// 2. Nil Request, non-nil Result
		res := &fwksched.SchedulingResult{
			ProfileResults: map[string]*fwksched.ProfileRunResult{
				"default": {TargetEndpoints: []fwksched.Endpoint{newStubSchedulingEndpoint("ep1")}},
			},
		}
		require.NotPanics(t, func() {
			_ = producer.PreRequest(ctx, nil, res)
		})
		require.Equal(t, int64(0), producer.requestTracker.get(fullEndpointName("ep1")), "should not increment counters without request")

		// 3. Empty ProfileResults
		resEmpty := &fwksched.SchedulingResult{ProfileResults: map[string]*fwksched.ProfileRunResult{}}
		require.NotPanics(t, func() {
			_ = producer.PreRequest(ctx, &fwksched.InferenceRequest{}, resEmpty)
		})

		// 4. Nil ProfileResult
		resNilProfile := &fwksched.SchedulingResult{
			ProfileResults: map[string]*fwksched.ProfileRunResult{"default": nil},
		}
		require.NotPanics(t, func() {
			_ = producer.PreRequest(ctx, &fwksched.InferenceRequest{RequestID: "req1"}, resNilProfile)
		})

		// 5. Empty TargetEndpoints
		resEmptyEndpoints := &fwksched.SchedulingResult{
			ProfileResults: map[string]*fwksched.ProfileRunResult{
				"default": {TargetEndpoints: []fwksched.Endpoint{}},
			},
		}
		require.NotPanics(t, func() {
			_ = producer.PreRequest(ctx, &fwksched.InferenceRequest{RequestID: "req1"}, resEmptyEndpoints)
		})

		// 6. Nil Endpoint in TargetEndpoints
		resNilEndpoint := &fwksched.SchedulingResult{
			ProfileResults: map[string]*fwksched.ProfileRunResult{
				"default": {TargetEndpoints: []fwksched.Endpoint{nil}},
			},
		}
		require.NotPanics(t, func() {
			_ = producer.PreRequest(ctx, &fwksched.InferenceRequest{RequestID: "req1"}, resNilEndpoint)
		})

		// 7. Endpoint with nil metadata
		stub := newStubSchedulingEndpoint("nil-meta")
		stub.metadata = nil
		resNilMeta := &fwksched.SchedulingResult{
			ProfileResults: map[string]*fwksched.ProfileRunResult{
				"default": {TargetEndpoints: []fwksched.Endpoint{stub}},
			},
		}
		require.NotPanics(t, func() {
			_ = producer.PreRequest(ctx, &fwksched.InferenceRequest{RequestID: "req1"}, resNilMeta)
		})

		// 8. Missing RequestID (Leak check)
		resLeak := &fwksched.SchedulingResult{
			ProfileResults: map[string]*fwksched.ProfileRunResult{
				"default": {TargetEndpoints: []fwksched.Endpoint{newStubSchedulingEndpoint("ep-leak")}},
			},
		}
		require.NotPanics(t, func() {
			_ = producer.PreRequest(ctx, &fwksched.InferenceRequest{RequestID: ""}, resLeak)
		})
		require.Equal(t, int64(0), producer.requestTracker.get(fullEndpointName("ep-leak")), "should not increment counters with empty RequestID")
	})

	t.Run("ResponseBody", func(t *testing.T) {
		// 1. Nil Request or Response
		require.NotPanics(t, func() {
			producer.ResponseBody(ctx, nil, nil, nil)
		})
		require.NotPanics(t, func() {
			producer.ResponseBody(ctx, &fwksched.InferenceRequest{}, nil, nil)
		})
		require.NotPanics(t, func() {
			producer.ResponseBody(ctx, nil, &fwkrh.Response{}, nil)
		})

		// 2. Nil SchedulingResult
		reqNoRes := &fwksched.InferenceRequest{SchedulingResult: nil}
		require.NotPanics(t, func() {
			producer.ResponseBody(ctx, reqNoRes, &fwkrh.Response{}, nil)
		})

		// 3. Various nil components in result
		resNilProfile := &fwksched.SchedulingResult{
			ProfileResults: map[string]*fwksched.ProfileRunResult{"default": nil},
		}
		reqNilProfile := &fwksched.InferenceRequest{SchedulingResult: resNilProfile}
		require.NotPanics(t, func() {
			producer.ResponseBody(ctx, reqNilProfile, &fwkrh.Response{EndOfStream: true}, nil)
		})

		resNilEndpoint := &fwksched.SchedulingResult{
			ProfileResults: map[string]*fwksched.ProfileRunResult{
				"default": {TargetEndpoints: []fwksched.Endpoint{nil}},
			},
		}
		reqNilEndpoint := &fwksched.InferenceRequest{SchedulingResult: resNilEndpoint}
		require.NotPanics(t, func() {
			producer.ResponseBody(ctx, reqNilEndpoint, &fwkrh.Response{EndOfStream: true}, nil)
		})
	})

	t.Run("Factory_NilHandle", func(t *testing.T) {
		p, err := InFlightLoadProducerFactory("test", nil, nil)
		require.Error(t, err)
		require.Nil(t, p)
	})
}

func TestInFlightLoadProducerFactory_MaxEstimatedOutputTokens(t *testing.T) {
	t.Parallel()

	newProducer := func(t *testing.T, cfg Config) (*InFlightLoadProducer, error) {
		raw, err := json.Marshal(cfg)
		require.NoError(t, err)
		ctx, cancel := context.WithCancel(context.Background())
		t.Cleanup(cancel)
		p, err := InFlightLoadProducerFactory("inflight-load-producer",
			json.NewDecoder(bytes.NewReader(raw)), testutils.NewTestHandle(ctx))
		if err != nil {
			return nil, err
		}
		return p.(*InFlightLoadProducer), nil
	}

	t.Run("operator cap bounds the estimate", func(t *testing.T) {
		t.Parallel()
		p, err := newProducer(t, Config{AddEstimatedOutputTokens: true, MaxEstimatedOutputTokens: ptr.To(int64(40))})
		require.NoError(t, err)
		// LONG bucket estimates 4096, capped to the operator cap of 40.
		req := requestWithBucket(outlenbucket.Long, nil)
		require.Equal(t, int64(40), p.tokenEstimator.EstimateOutputFromRequest(req))
	})

	t.Run("estimate below cap is unaffected", func(t *testing.T) {
		t.Parallel()
		p, err := newProducer(t, Config{AddEstimatedOutputTokens: true, MaxEstimatedOutputTokens: ptr.To(int64(5000))})
		require.NoError(t, err)
		// LONG bucket estimates 4096, below the operator cap of 5000.
		req := requestWithBucket(outlenbucket.Long, nil)
		require.Equal(t, int64(4096), p.tokenEstimator.EstimateOutputFromRequest(req))
	})

	t.Run("negative cap rejected", func(t *testing.T) {
		t.Parallel()
		_, err := newProducer(t, Config{AddEstimatedOutputTokens: true, MaxEstimatedOutputTokens: ptr.To(int64(-1))})
		require.Error(t, err)
	})
}

// newStubSchedulingEndpointWithRole creates a stub endpoint carrying the given
// pod-role label (values: "prefill", "decode", "encode-prefill", etc.).
func newStubSchedulingEndpointWithRole(name, role string) *stubSchedulingEndpoint {
	ep := newStubSchedulingEndpoint(name)
	ep.metadata.Labels = map[string]string{bylabel.RoleLabel: role}
	return ep
}

func TestInFlightLoadProducer_EmbeddingLoad(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		name         string
		role         string
		cachedBlocks int
		want         int64
	}{
		{name: "unlabeled", want: 32},
		{name: "decode", role: bylabel.RoleDecode, want: 32},
		{name: "combined", role: bylabel.RolePrefillDecode, cachedBlocks: 1, want: 16},
	} {
		t.Run(tc.name, func(t *testing.T) {
			producer := newTestProducer(t)
			ep := newStubSchedulingEndpoint(tc.name)
			if tc.role != "" {
				ep.metadata.Labels = map[string]string{bylabel.RoleLabel: tc.role}
			}
			if tc.cachedBlocks > 0 {
				ep.Put(producer.prefixMatchInfoDK, attrprefix.NewPrefixCacheMatchInfo(tc.cachedBlocks, 2, 16))
			}
			req := makeTokenRequest("embedding", 32)
			req.Body.Embeddings = &fwkrequest.EmbeddingsRequest{}
			endpoints := []fwksched.Endpoint{ep}

			require.NoError(t, producer.Produce(t.Context(), req, endpoints))
			value, ok := ep.Get(producer.uncachedRequestTokensDk)
			require.True(t, ok)
			require.Equal(t, tc.want, value.(*attrconcurrency.UncachedRequestTokens).Tokens)

			req.SchedulingResult = &fwksched.SchedulingResult{
				PrimaryProfileName: "default",
				ProfileResults: map[string]*fwksched.ProfileRunResult{
					"default": {TargetEndpoints: endpoints},
				},
			}
			require.NoError(t, producer.PreRequest(t.Context(), req, req.SchedulingResult))
			id := ep.GetMetadata().ID.String()
			require.Equal(t, tc.want, producer.tokenTracker.get(id))
			producer.ResponseBody(t.Context(), req, &fwkrh.Response{EndOfStream: true}, nil)
			require.Zero(t, producer.tokenTracker.get(id))
		})
	}
}

// TestInFlightLoadProducer_PDRoleAwareLoad verifies that estimateRequestTokens
// applies a role-based load split in P/D deployments:
//   - prefill-only endpoint: input tokens only   (output is the decode pod's cost)
//   - decode-only endpoint:  estimated output tokens only (input was handled by the prefill pod),
//     plus the input when the prefill was declined
//   - no-role / combined:    input + estimated output tokens  (existing monolithic behavior)
func TestInFlightLoadProducer_PDRoleAwareLoad(t *testing.T) {
	t.Parallel()

	// 4 input tokens; a LONG outlen bucket estimates 4096 output tokens.
	const inputTok = 4
	const outputTok = 4096 // outlenbucket.Long -> LongOutputTokens

	makeReq := func() *fwksched.InferenceRequest {
		req := makeTokenRequest("r", inputTok)
		req.PutAttribute(outlenbucket.AttributeKey, outlenbucket.Long)
		return req
	}

	t.Run("prefill-only role -> input tokens only (addEstimatedOutputTokens=true)", func(t *testing.T) {
		t.Parallel()
		producer := newTestProducer(t)
		ep := newStubSchedulingEndpointWithRole("prefill-pod", bylabel.RolePrefill)
		got := producer.estimateRequestTokens(ep, makeReq(), inputTok, false, false)
		require.Equal(t, int64(inputTok), got)
	})

	t.Run("encode-prefill role -> input tokens only", func(t *testing.T) {
		t.Parallel()
		producer := newTestProducer(t)
		ep := newStubSchedulingEndpointWithRole("enc-prefill-pod", bylabel.RoleEncodePrefill)
		got := producer.estimateRequestTokens(ep, makeReq(), inputTok, false, false)
		require.Equal(t, int64(inputTok), got)
	})

	t.Run("decode-only role -> estimated output tokens only (addEstimatedOutputTokens=true)", func(t *testing.T) {
		t.Parallel()
		producer := newTestProducer(t)
		ep := newStubSchedulingEndpointWithRole("decode-pod", bylabel.RoleDecode)
		got := producer.estimateRequestTokens(ep, makeReq(), inputTok, false, false)
		require.Equal(t, int64(outputTok), got)
	})

	t.Run("decode-only role -> input + estimated output tokens when the prefill was declined", func(t *testing.T) {
		t.Parallel()
		producer := newTestProducer(t)
		ep := newStubSchedulingEndpointWithRole("decode-pod", bylabel.RoleDecode)
		got := producer.estimateRequestTokens(ep, makeReq(), inputTok, false, true)
		require.Equal(t, int64(inputTok+outputTok), got)
	})

	t.Run("decode-only role -> input tokens only when addEstimatedOutputTokens=false", func(t *testing.T) {
		t.Parallel()
		producer := newTestProducer(t)
		producer.addEstimatedOutputTokens = false
		ep := newStubSchedulingEndpointWithRole("decode-pod", bylabel.RoleDecode)
		got := producer.estimateRequestTokens(ep, makeReq(), inputTok, false, false)
		require.Equal(t, int64(inputTok), got, "without output estimation there is no output-length signal; input tokens are the only proxy")
	})

	t.Run("no role label -> input + estimated output tokens (monolithic)", func(t *testing.T) {
		t.Parallel()
		producer := newTestProducer(t)
		ep := newStubSchedulingEndpoint("mono-pod") // no role label
		got := producer.estimateRequestTokens(ep, makeReq(), inputTok, false, false)
		require.Equal(t, int64(inputTok+outputTok), got)
	})

	t.Run("combined role (prefill-decode) -> input + estimated output tokens", func(t *testing.T) {
		t.Parallel()
		producer := newTestProducer(t)
		ep := newStubSchedulingEndpointWithRole("combined-pod", "prefill-decode")
		got := producer.estimateRequestTokens(ep, makeReq(), inputTok, false, false)
		require.Equal(t, int64(inputTok+outputTok), got)
	})
}

// TestInFlightLoadProducer_PDRoleAwareLoad_PreRequest verifies the end-to-end
// token-tracking path: a P/D request with role-labeled endpoints records the input
// tokens on the prefill pod and the estimated output tokens on the decode pod.
func TestInFlightLoadProducer_PDRoleAwareLoad_PreRequest(t *testing.T) {
	t.Parallel()

	producer := newTestProducer(t)
	ctx := context.Background()

	// 4 input tokens; a LONG outlen bucket estimates 4096 output tokens.
	req := makeTokenRequest("req-pd-role", 4)
	req.PutAttribute(outlenbucket.AttributeKey, outlenbucket.Long)
	prefillEP := newStubSchedulingEndpointWithRole("prefill-pod", bylabel.RolePrefill)
	decodeEP := newStubSchedulingEndpointWithRole("decode-pod", bylabel.RoleDecode)

	res := &fwksched.SchedulingResult{
		PrimaryProfileName: "decode",
		PrefillProfileName: "prefill",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"prefill": {TargetEndpoints: []fwksched.Endpoint{prefillEP}},
			"decode":  {TargetEndpoints: []fwksched.Endpoint{decodeEP}},
		},
	}

	_ = producer.PreRequest(ctx, req, res)

	prefillID := fullEndpointName("prefill-pod")
	decodeID := fullEndpointName("decode-pod")

	require.Equal(t, int64(4), producer.tokenTracker.get(prefillID),
		"prefill pod: input tokens only (it processes the prompt)")
	require.Equal(t, int64(4096), producer.tokenTracker.get(decodeID),
		"decode pod: estimated output tokens only (it generates the output)")

	// Drive lifecycle: StartOfStream releases prefill in full;
	// EndOfStream releases decode.
	req.SchedulingResult = res
	producer.ResponseBody(ctx, req, &fwkrh.Response{StartOfStream: true}, nil)
	require.Equal(t, int64(0), producer.tokenTracker.get(prefillID), "prefill released at StartOfStream")
	require.Equal(t, int64(4096), producer.tokenTracker.get(decodeID), "decode still holds estimated output tokens during generation")

	producer.ResponseBody(ctx, req, &fwkrh.Response{EndOfStream: true}, nil)
	require.Equal(t, int64(0), producer.tokenTracker.get(decodeID), "decode released at EndOfStream")
}

// TestInFlightLoadProducer_WarnsOnceOnMissingOutlenBucket verifies that when
// AddEstimatedOutputTokens is enabled but requests carry no outlen-bucket attribute
// (the outlen-bucket plugin is not enabled), the producer logs the misconfiguration
// warning exactly once across many requests, not per request.
func TestInFlightLoadProducer_WarnsOnceOnMissingOutlenBucket(t *testing.T) {
	t.Parallel()

	producer := newTestProducer(t) // AddEstimatedOutputTokens: true

	var warnings int
	logger := funcr.New(func(_, args string) {
		if strings.Contains(args, "no outlen-bucket attribute is present") {
			warnings++
		}
	}, funcr.Options{Verbosity: logutil.DEFAULT})
	ctx := log.IntoContext(context.Background(), logger)

	res := makeSchedulingResult("warn-endpoint")
	embedding := makeTokenRequest("embedding", 4)
	embedding.Body.Embeddings = &fwkrequest.EmbeddingsRequest{}
	require.NoError(t, producer.PreRequest(ctx, embedding, res))
	require.Zero(t, warnings)

	// makeTokenRequest sets no outlen-bucket attribute, so each PreRequest hits the
	// missing-attribute branch; the sync.Once must collapse them to one warning.
	require.NoError(t, producer.PreRequest(ctx, makeTokenRequest("w1", 4), res))
	require.NoError(t, producer.PreRequest(ctx, makeTokenRequest("w2", 4), res))
	require.NoError(t, producer.PreRequest(ctx, makeTokenRequest("w3", 4), res))

	require.Equal(t, 1, warnings, "missing-outlen-bucket warning must fire exactly once")
}

// TestCrossReplicaReadIncludesReservations verifies that the cross-replica
// state's Read returns the same effective load (real counters plus
// reservations) as the local dynamic attribute. With a cross-replica syncer
// configured, the publisher overwrites the attribute key with a closure that
// falls back to Read; if Read omitted reservations, every scorer on every
// replica would read load without them and pick-time scoring would silently
// no-op in HA deployments.
func TestCrossReplicaReadIncludesReservations(t *testing.T) {
	producer := newTestProducer(t)
	endpoint := newStubSchedulingEndpoint("cross-replica-endpoint")
	eid := endpoint.GetMetadata().ID.String()

	endpoint.Put(producer.uncachedRequestTokensDk, &attrconcurrency.UncachedRequestTokens{Tokens: 1500})
	producer.ReserveProfileResult(context.Background(), "req-cr", "default",
		&fwksched.ProfileRunResult{TargetEndpoints: []fwksched.Endpoint{endpoint}})

	spec := producer.CrossReplicaState()
	require.NotNil(t, spec.Read)
	load, ok := spec.Read(eid).(*attrconcurrency.InFlightLoad)
	require.True(t, ok)
	require.NotNil(t, load)
	require.Equal(t, int64(1), load.Requests, "Read must include the reservation")
	require.Equal(t, int64(1500), load.Tokens, "Read must include the reservation tokens")
	require.Equal(t, int64(1), load.PendingRequests,
		"Read must include the reservation in PendingRequests too: the filter derives a fraction of Requests from it")
}

// TestDynamicAttributeReservationCountsAreConsistent checks that the dynamic
// InFlightLoad attribute reports a pick-time reservation in Requests, Tokens
// and PendingRequests together. The prefix-cache-affinity-filter takes `queued`
// from Requests and the token discount from PendingRequests, so a field that
// omits the reservation skews the estimate in the direction of the #4042
// cascade.
func TestDynamicAttributeReservationCountsAreConsistent(t *testing.T) {
	producer := newTestProducer(t)
	endpoint := newStubSchedulingEndpoint("dynamic-reservation-endpoint")
	require.NoError(t, producer.Extract(context.Background(),
		datalayer.EndpointEvent{Type: datalayer.EventAddOrUpdate, Endpoint: endpoint}))

	endpoint.Put(producer.uncachedRequestTokensDk, &attrconcurrency.UncachedRequestTokens{Tokens: 900})
	producer.ReserveProfileResult(context.Background(), "req-dyn", "default",
		&fwksched.ProfileRunResult{TargetEndpoints: []fwksched.Endpoint{endpoint}})

	raw, ok := endpoint.Get(producer.dk)
	require.True(t, ok)
	load, ok := raw.(*attrconcurrency.InFlightLoad)
	require.True(t, ok)
	require.Equal(t, int64(1), load.Requests, "dynamic attribute must include the reservation")
	require.Equal(t, int64(900), load.Tokens, "dynamic attribute must include the reservation tokens")
	require.Equal(t, int64(1), load.PendingRequests,
		"dynamic attribute must include the reservation in PendingRequests for the same base as Requests")
}

func TestInFlightLoadProducer_CompletionRate(t *testing.T) {
	t.Parallel()

	producer := newTestProducer(t)
	ctx := context.Background()
	endpoint := newStubSchedulingEndpoint("rate-endpoint")
	endpointID := fullEndpointName("rate-endpoint")
	require.NoError(t, producer.Extract(ctx, datalayer.EndpointEvent{Type: datalayer.EventAddOrUpdate, Endpoint: endpoint}))

	completionsPerSecond := func() float64 {
		val, ok := endpoint.Get(producer.dk)
		require.True(t, ok)
		return val.(*attrconcurrency.InFlightLoad).CompletionsPerSecond
	}

	res := &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"default": {TargetEndpoints: []fwksched.Endpoint{endpoint}},
		},
	}
	req := makeTokenRequest("rate-req", 4)
	require.NoError(t, producer.PreRequest(ctx, req, res))
	req.SchedulingResult = res

	producer.ResponseBody(ctx, req, &fwkrh.Response{StartOfStream: true}, nil)
	require.Zero(t, completionsPerSecond(), "a request that has not ended is not a completion")

	producer.ResponseBody(ctx, req, &fwkrh.Response{EndOfStream: true}, nil)
	require.InDelta(t, 1.0/completionFallbackWindowSeconds, completionsPerSecond(), 1e-9)

	require.NoError(t, producer.Extract(ctx, datalayer.EndpointEvent{Type: datalayer.EventDelete, Endpoint: endpoint}))
	require.Zero(t, producer.completionTracker.rate(endpointID, time.Now()), "deleting an endpoint clears its rate")

	late := makeTokenRequest("rate-req-late", 4)
	require.NoError(t, producer.PreRequest(ctx, late, res))
	late.SchedulingResult = res
	producer.ResponseBody(ctx, late, &fwkrh.Response{EndOfStream: true}, nil)
	require.Zero(t, producer.completionTracker.rate(endpointID, time.Now()), "a completion after delete does not recreate the window")
}

// TestInFlightLoadProducer_CompletionRate_AbortedStream verifies that a request
// whose stream ends early (client disconnect or error) counts as a completion:
// the director runs the end-of-stream hooks for it with the termination cause.
func TestInFlightLoadProducer_CompletionRate_AbortedStream(t *testing.T) {
	t.Parallel()

	for _, cause := range []fwkrh.TerminationCause{fwkrh.TerminationCauseClientDisconnect, fwkrh.TerminationCauseError} {
		t.Run(string(cause), func(t *testing.T) {
			t.Parallel()
			producer := newTestProducer(t)
			ctx := context.Background()
			endpoint := newStubSchedulingEndpoint("aborted-endpoint")
			endpointID := fullEndpointName("aborted-endpoint")
			require.NoError(t, producer.Extract(ctx, datalayer.EndpointEvent{Type: datalayer.EventAddOrUpdate, Endpoint: endpoint}))

			res := makeSchedulingResult("aborted-endpoint")
			req := makeTokenRequest("aborted-req", 4)
			require.NoError(t, producer.PreRequest(ctx, req, res))
			req.SchedulingResult = res

			producer.ResponseBody(ctx, req, &fwkrh.Response{StartOfStream: true, EndOfStream: true, TerminationCause: cause}, nil)
			require.InDelta(t, 1.0/completionFallbackWindowSeconds, producer.completionTracker.rate(endpointID, time.Now()), 1e-9)
			require.Zero(t, producer.requestTracker.get(endpointID))
		})
	}
}

// TestInFlightLoadProducer_CompletionRate_PD verifies that a prefill endpoint completes
// its part of a request at the first chunk and a decode endpoint at end of stream.
func TestInFlightLoadProducer_CompletionRate_PD(t *testing.T) {
	t.Parallel()

	producer := newTestProducer(t)
	ctx := context.Background()
	prefillID := fullEndpointName("prefill-endpoint")
	decodeID := fullEndpointName("decode-endpoint")

	producer.completionTracker.add(prefillID)
	producer.completionTracker.add(decodeID)

	req := makeTokenRequest("rate-req-pd", 4)
	res := &fwksched.SchedulingResult{
		PrefillProfileName: "prefill",
		PrimaryProfileName: "decode",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"prefill": {TargetEndpoints: []fwksched.Endpoint{newStubSchedulingEndpoint("prefill-endpoint")}},
			"decode":  {TargetEndpoints: []fwksched.Endpoint{newStubSchedulingEndpoint("decode-endpoint")}},
		},
	}
	require.NoError(t, producer.PreRequest(ctx, req, res))
	req.SchedulingResult = res

	producer.ResponseBody(ctx, req, &fwkrh.Response{StartOfStream: true}, nil)
	require.InDelta(t, 1.0/completionFallbackWindowSeconds, producer.completionTracker.rate(prefillID, time.Now()), 1e-9)
	require.Zero(t, producer.completionTracker.rate(decodeID, time.Now()))

	producer.ResponseBody(ctx, req, &fwkrh.Response{EndOfStream: true}, nil)
	require.InDelta(t, 1.0/completionFallbackWindowSeconds, producer.completionTracker.rate(prefillID, time.Now()), 1e-9)
	require.InDelta(t, 1.0/completionFallbackWindowSeconds, producer.completionTracker.rate(decodeID, time.Now()), 1e-9)
}

// TestInFlightLoadProducer_CompletionRate_NotObserved verifies that a request on a
// route that skips response processing is not counted as a completion on any
// endpoint, while its in-flight load is still released. The director closes such
// a stream at dispatch with one ResponseBody call that is both the start and the
// end of the stream.
func TestInFlightLoadProducer_CompletionRate_NotObserved(t *testing.T) {
	t.Parallel()

	producer := newTestProducer(t)
	ctx := context.Background()
	prefillID := fullEndpointName("prefill-endpoint")
	decodeID := fullEndpointName("decode-endpoint")

	producer.completionTracker.add(prefillID)
	producer.completionTracker.add(decodeID)

	req := makeTokenRequest("rate-req-not-observed", 4)
	res := &fwksched.SchedulingResult{
		PrefillProfileName: "prefill",
		PrimaryProfileName: "decode",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"prefill": {TargetEndpoints: []fwksched.Endpoint{newStubSchedulingEndpoint("prefill-endpoint")}},
			"decode":  {TargetEndpoints: []fwksched.Endpoint{newStubSchedulingEndpoint("decode-endpoint")}},
		},
	}
	require.NoError(t, producer.PreRequest(ctx, req, res))
	req.SchedulingResult = res
	for _, id := range []string{prefillID, decodeID} {
		require.Equal(t, int64(1), producer.GetRequests(id))
		require.Positive(t, producer.GetTokens(id))
		require.Equal(t, int64(1), producer.pendingTracker.get(id))
	}

	producer.ResponseBody(ctx, req, &fwkrh.Response{
		StartOfStream:    true,
		EndOfStream:      true,
		TerminationCause: fwkrh.TerminationCauseNotObserved,
	}, nil)

	require.Zero(t, producer.completionTracker.rate(prefillID, time.Now()), "an unobserved request is not a prefill completion")
	require.Zero(t, producer.completionTracker.rate(decodeID, time.Now()), "an unobserved request is not a completion")
	for _, id := range []string{prefillID, decodeID} {
		require.Zero(t, producer.GetRequests(id), "an unobserved request still releases its in-flight requests")
		require.Zero(t, producer.GetTokens(id), "an unobserved request still releases its in-flight tokens")
		require.Zero(t, producer.pendingTracker.get(id), "an unobserved request still releases its pending count")
	}
}

// TestInFlightLoadProducer_CompletionRate_PDAbortedBeforeFirstChunk verifies that a
// P/D request that ends before its first chunk counts a completion on both
// endpoints. The director marks its only ResponseBody call as both the start and
// the end of the stream.
func TestInFlightLoadProducer_CompletionRate_PDAbortedBeforeFirstChunk(t *testing.T) {
	t.Parallel()

	producer := newTestProducer(t)
	ctx := context.Background()
	prefillID := fullEndpointName("prefill-endpoint")
	decodeID := fullEndpointName("decode-endpoint")

	producer.completionTracker.add(prefillID)
	producer.completionTracker.add(decodeID)

	req := makeTokenRequest("rate-req-pd-aborted", 4)
	res := &fwksched.SchedulingResult{
		PrefillProfileName: "prefill",
		PrimaryProfileName: "decode",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"prefill": {TargetEndpoints: []fwksched.Endpoint{newStubSchedulingEndpoint("prefill-endpoint")}},
			"decode":  {TargetEndpoints: []fwksched.Endpoint{newStubSchedulingEndpoint("decode-endpoint")}},
		},
	}
	require.NoError(t, producer.PreRequest(ctx, req, res))
	req.SchedulingResult = res

	producer.ResponseBody(ctx, req, &fwkrh.Response{
		StartOfStream: true, EndOfStream: true, TerminationCause: fwkrh.TerminationCauseClientDisconnect,
	}, nil)
	require.InDelta(t, 1.0/completionFallbackWindowSeconds, producer.completionTracker.rate(prefillID, time.Now()), 1e-9)
	require.InDelta(t, 1.0/completionFallbackWindowSeconds, producer.completionTracker.rate(decodeID, time.Now()), 1e-9)
	require.Zero(t, producer.requestTracker.get(prefillID))
	require.Zero(t, producer.requestTracker.get(decodeID))
}

// TestInFlightLoadProducer_CompletionRate_ProfilesSameEndpoint verifies that a request
// whose profiles target the same endpoint counts as one completion there.
func TestInFlightLoadProducer_CompletionRate_ProfilesSameEndpoint(t *testing.T) {
	t.Parallel()

	producer := newTestProducer(t)
	ctx := context.Background()
	endpointID := fullEndpointName("shared-endpoint")
	producer.completionTracker.add(endpointID)

	req := makeTokenRequest("rate-req-shared", 4)
	res := &fwksched.SchedulingResult{
		PrimaryProfileName: "a",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"a": {TargetEndpoints: []fwksched.Endpoint{newStubSchedulingEndpoint("shared-endpoint")}},
			"b": {TargetEndpoints: []fwksched.Endpoint{newStubSchedulingEndpoint("shared-endpoint")}},
		},
	}
	require.NoError(t, producer.PreRequest(ctx, req, res))
	req.SchedulingResult = res

	producer.ResponseBody(ctx, req, &fwkrh.Response{StartOfStream: true, EndOfStream: true}, nil)
	require.InDelta(t, 1.0/completionFallbackWindowSeconds, producer.completionTracker.rate(endpointID, time.Now()), 1e-9)
}

// TestInFlightLoadProducer_CompletionRate_PDSameEndpoint verifies that a request
// whose prefill and decode profiles target the same endpoint counts once there,
// at end of stream.
func TestInFlightLoadProducer_CompletionRate_PDSameEndpoint(t *testing.T) {
	t.Parallel()

	producer := newTestProducer(t)
	ctx := context.Background()
	endpointID := fullEndpointName("shared-endpoint")
	producer.completionTracker.add(endpointID)

	req := makeTokenRequest("rate-req-pd-shared", 4)
	res := &fwksched.SchedulingResult{
		PrefillProfileName: "prefill",
		PrimaryProfileName: "decode",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"prefill": {TargetEndpoints: []fwksched.Endpoint{newStubSchedulingEndpoint("shared-endpoint")}},
			"decode":  {TargetEndpoints: []fwksched.Endpoint{newStubSchedulingEndpoint("shared-endpoint")}},
		},
	}
	require.NoError(t, producer.PreRequest(ctx, req, res))
	req.SchedulingResult = res

	producer.ResponseBody(ctx, req, &fwkrh.Response{StartOfStream: true}, nil)
	require.Zero(t, producer.completionTracker.rate(endpointID, time.Now()))

	producer.ResponseBody(ctx, req, &fwkrh.Response{EndOfStream: true}, nil)
	require.InDelta(t, 1.0/completionFallbackWindowSeconds, producer.completionTracker.rate(endpointID, time.Now()), 1e-9)
}

func TestInFlightLoadProducer_CrossReplicaState(t *testing.T) {
	t.Parallel()

	producer := newTestProducer(t)
	spec := producer.CrossReplicaState()
	endpointID := fullEndpointName("sync-endpoint")

	producer.requestTracker.add(endpointID, 2)
	producer.tokenTracker.add(endpointID, 200)
	producer.pendingTracker.add(endpointID, 1)
	producer.completionTracker.add(endpointID)
	producer.completionTracker.record(endpointID, time.Now())
	supplied := spec.Read(endpointID).(*attrconcurrency.InFlightLoad)
	require.Equal(t, int64(2), supplied.Requests)
	require.Equal(t, int64(200), supplied.Tokens)
	require.Equal(t, int64(1), supplied.PendingRequests)
	require.InDelta(t, 1.0/completionFallbackWindowSeconds, supplied.CompletionsPerSecond, 1e-9)

	total := spec.Aggregate([]any{
		&attrconcurrency.InFlightLoad{Requests: 1, Tokens: 100, PendingRequests: 1, CompletionsPerSecond: 0.5},
		&attrconcurrency.InFlightLoad{Requests: 2, Tokens: 200, PendingRequests: 2, CompletionsPerSecond: 0.25},
	}).(*attrconcurrency.InFlightLoad)
	require.Equal(t, int64(3), total.Requests)
	require.Equal(t, int64(300), total.Tokens)
	require.Equal(t, int64(3), total.PendingRequests)
	require.InDelta(t, 0.75, total.CompletionsPerSecond, 1e-9)
}

// TestReReserveDifferentEndpointRollsBackFirst verifies the profile-keyed
// reservation rollback: when a profile re-runs for the same request and
// picks a different endpoint (pod-B after pod-A), the displaced pod-A
// reservation must roll back immediately - not linger until EndOfStream.
// Without the profile-only key (or the displaced-entry delete), pod-A's
// counters would stay elevated with no entry left to clean them up.
func TestReReserveDifferentEndpointRollsBackFirst(t *testing.T) {
	producer := newTestProducer(t)
	podA := newStubSchedulingEndpoint("reroute-pod-a")
	podB := newStubSchedulingEndpoint("reroute-pod-b")
	idA := podA.GetMetadata().ID.String()
	idB := podB.GetMetadata().ID.String()
	// Register the endpoints so the live-load attribute is injected.
	require.NoError(t, producer.Extract(context.Background(),
		datalayer.EndpointEvent{Type: datalayer.EventAddOrUpdate, Endpoint: podA}))
	require.NoError(t, producer.Extract(context.Background(),
		datalayer.EndpointEvent{Type: datalayer.EventAddOrUpdate, Endpoint: podB}))

	podA.Put(producer.uncachedRequestTokensDk, &attrconcurrency.UncachedRequestTokens{Tokens: 1500})
	podB.Put(producer.uncachedRequestTokensDk, &attrconcurrency.UncachedRequestTokens{Tokens: 800})

	// First run of profile "default" picks pod-A.
	producer.ReserveProfileResult(context.Background(), "req-reroute", "default",
		&fwksched.ProfileRunResult{TargetEndpoints: []fwksched.Endpoint{podA}})

	// The re-run picks pod-B for the same request and profile.
	producer.ReserveProfileResult(context.Background(), "req-reroute", "default",
		&fwksched.ProfileRunResult{TargetEndpoints: []fwksched.Endpoint{podB}})

	// pod-A's reservation must be fully rolled back...
	state := producerDump(t, producer)
	for _, e := range state.Endpoints {
		if e.Endpoint == idA {
			require.Zero(t, e.Reservations, "pod-A reservations must roll back on the re-run")
		}
	}
	// ...while pod-B holds exactly one reservation.
	for _, e := range state.Endpoints {
		if e.Endpoint == idB {
			require.Equal(t, int64(1), e.Reservations, "pod-B holds the re-run's reservation")
		}
	}

	// The effective load follows: pod-A back to zero, pod-B at its estimate.
	if load := producerLoadOf(t, producer, podA); load.Requests != 0 || load.Tokens != 0 {
		t.Errorf("pod-A effective load after re-run: want 0/0, got %d/%d", load.Requests, load.Tokens)
	}
	if load := producerLoadOf(t, producer, podB); load.Requests != 1 || load.Tokens != 800 {
		t.Errorf("pod-B effective load after re-run: want 1/800, got %d/%d", load.Requests, load.Tokens)
	}
}

// producerDump returns the producer's debug dump state.
func producerDump(t *testing.T, producer *InFlightLoadProducer) inFlightLoadState {
	t.Helper()
	raw, err := producer.DumpState()
	require.NoError(t, err)
	var state inFlightLoadState
	require.NoError(t, json.Unmarshal(raw, &state))
	return state
}

// producerLoadOf reads the producer's live InFlightLoad attribute from the
// endpoint - the value every scorer reads.
func producerLoadOf(t *testing.T, producer *InFlightLoadProducer, ep fwksched.Endpoint) *attrconcurrency.InFlightLoad {
	t.Helper()
	raw, ok := ep.Get(producer.dk)
	if !ok {
		t.Fatalf("InFlightLoad attribute missing on endpoint")
	}
	load, ok := raw.(*attrconcurrency.InFlightLoad)
	if !ok || load == nil {
		t.Fatalf("InFlightLoad attribute has unexpected type %T", raw)
	}
	return load
}

// makeBodyRequest returns a request of inputTokens prompt tokens whose JSON
// body is payload, parsed as a request of the given API.
func makeBodyRequest(requestID string, inputTokens int, api reqcommon.APIType, payload fwkrequest.PayloadMap) *fwksched.InferenceRequest {
	req := makeTokenRequest(requestID, inputTokens)
	req.Headers = map[string]string{":path": api.Path()}
	req.Body.Payload = payload
	switch api {
	case reqcommon.APITypeChatCompletions:
		req.Body.ChatCompletions = &fwkrequest.ChatCompletionsRequest{}
	case reqcommon.APITypeVLLMGenerate, reqcommon.APITypeSGLangGenerate:
		req.Body.Generate = &fwkrequest.GenerateRequest{}
	default:
		req.Body.Completions = &fwkrequest.CompletionsRequest{}
	}
	return req
}

// A request that asks vLLM for prompt logprobs is charged its whole prompt. The
// prompt has 32,768 tokens in 512 blocks of 64, and the endpoint has 480 of the
// blocks cached, so a request that reads the cache computes 2,048.
func TestInFlightLoadProducer_PromptLogprobs(t *testing.T) {
	t.Parallel()

	const (
		inputTok    = 32768
		uncachedTok = 2048
	)
	promptLogprobs := fwkrequest.PayloadMap{reqcommon.FieldPromptLogprobs: json.Number("0")}
	generatePromptLogprobs := fwkrequest.PayloadMap{reqcommon.FieldSamplingParams: map[string]any{
		reqcommon.FieldPromptLogprobs: json.Number("1"),
	}}
	tests := []struct {
		name      string
		role      string
		engine    string
		addOutput bool
		api       reqcommon.APIType
		payload   fwkrequest.PayloadMap
		want      int64
	}{
		{"monolithic_plain", "", "", false, reqcommon.APITypeCompletions, fwkrequest.PayloadMap{}, uncachedTok},
		{"monolithic_prompt_logprobs", "", "", false, reqcommon.APITypeCompletions, promptLogprobs, inputTok},
		{"monolithic_prompt_logprobs_with_output", "", "", true, reqcommon.APITypeCompletions, promptLogprobs, inputTok + LongOutputTokens},
		{"monolithic_chat_echo", "", "", false, reqcommon.APITypeChatCompletions, fwkrequest.PayloadMap{reqcommon.FieldEcho: true}, inputTok},
		{"monolithic_generate_prompt_logprobs", "", "", false, reqcommon.APITypeVLLMGenerate, generatePromptLogprobs, inputTok},
		{"monolithic_sglang_generate_ignored", "", "", false, reqcommon.APITypeSGLangGenerate, generatePromptLogprobs, uncachedTok},
		{"combined_prompt_logprobs", bylabel.RolePrefillDecode, "", false, reqcommon.APITypeCompletions, promptLogprobs, inputTok},
		{"prefill_only_prompt_logprobs", bylabel.RolePrefill, "", false, reqcommon.APITypeCompletions, promptLogprobs, uncachedTok},
		{"encode_prefill_prompt_logprobs", bylabel.RoleEncodePrefill, "", false, reqcommon.APITypeCompletions, promptLogprobs, uncachedTok},
		{"encode_only_prompt_logprobs", bylabel.RoleEncode, "", false, reqcommon.APITypeCompletions, promptLogprobs, uncachedTok},
		{"decode_only_prompt_logprobs", bylabel.RoleDecode, "", false, reqcommon.APITypeCompletions, promptLogprobs, inputTok},
		{"decode_only_prompt_logprobs_with_output", bylabel.RoleDecode, "", true, reqcommon.APITypeCompletions, promptLogprobs, inputTok + LongOutputTokens},
		{"decode_only_sglang_prompt_logprobs_with_output", bylabel.RoleDecode, "sglang", true, reqcommon.APITypeCompletions, promptLogprobs, LongOutputTokens},
		{"labeled_vllm_prompt_logprobs", "", "vLLM", false, reqcommon.APITypeCompletions, promptLogprobs, inputTok},
		{"sglang_prompt_logprobs", "", "sglang", false, reqcommon.APITypeCompletions, promptLogprobs, uncachedTok},
		{"sglang_chat_echo", "", "sglang", false, reqcommon.APITypeChatCompletions, fwkrequest.PayloadMap{reqcommon.FieldEcho: true}, uncachedTok},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			producer := newTestProducer(t)
			producer.addEstimatedOutputTokens = tt.addOutput
			ep := newStubSchedulingEndpointWithRole("pod", tt.role)
			ep.metadata.Labels[fwkplugins.EngineTypeLabelKey] = tt.engine
			ep.Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(480, 512, 64))
			req := makeBodyRequest("r", inputTok, tt.api, tt.payload)
			req.PutAttribute(outlenbucket.AttributeKey, outlenbucket.Long)
			require.NoError(t, producer.Produce(t.Context(), req, []fwksched.Endpoint{ep}))
			value, ok := ep.Get(producer.uncachedRequestTokensDk)
			require.True(t, ok)
			require.Equal(t, tt.want, value.(*attrconcurrency.UncachedRequestTokens).Tokens)
		})
	}
}

// A single-profile request that asks for prompt logprobs is charged its whole
// prompt at dispatch.
func TestInFlightLoadProducer_PromptLogprobs_PreRequest(t *testing.T) {
	t.Parallel()

	producer := newTestProducer(t)
	producer.addEstimatedOutputTokens = false
	res := makeSchedulingResult("pod")
	ep := res.ProfileResults["default"].TargetEndpoints[0].(*stubSchedulingEndpoint)
	ep.Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(480, 512, 64))
	req := makeBodyRequest("req-prompt-logprobs", 32768, reqcommon.APITypeCompletions,
		fwkrequest.PayloadMap{reqcommon.FieldPromptLogprobs: json.Number("0")})

	require.NoError(t, producer.PreRequest(t.Context(), req, res))
	require.Equal(t, int64(32768), producer.tokenTracker.get(fullEndpointName("pod")))
}

// With every stage on combined-role workers, the encode and prefill profiles'
// requests are capped and read the cache; the primary profile's request asks
// for prompt logprobs and computes the whole prompt. Produce runs before the
// profiles pick and charges every endpoint the whole prompt.
func TestInFlightLoadProducer_PromptLogprobs_StageProfiles(t *testing.T) {
	t.Parallel()

	producer := newTestProducer(t)
	producer.addEstimatedOutputTokens = false
	ctx := t.Context()

	encodeEP := newStubSchedulingEndpointWithRole("encode-pod", bylabel.RoleEncodePrefillDecode)
	prefillEP := newStubSchedulingEndpointWithRole("prefill-pod", bylabel.RolePrefillDecode)
	decodeEP := newStubSchedulingEndpointWithRole("decode-pod", bylabel.RolePrefillDecode)
	endpoints := []*stubSchedulingEndpoint{encodeEP, prefillEP, decodeEP}
	for _, ep := range endpoints {
		ep.Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(480, 512, 64))
	}

	req := makeBodyRequest("req-prompt-logprobs-pd", 32768, reqcommon.APITypeCompletions,
		fwkrequest.PayloadMap{reqcommon.FieldPromptLogprobs: json.Number("1")})
	require.NoError(t, producer.Produce(ctx, req, []fwksched.Endpoint{encodeEP, prefillEP, decodeEP}))
	for _, ep := range endpoints {
		value, ok := ep.Get(producer.uncachedRequestTokensDk)
		require.True(t, ok)
		require.Equal(t, int64(32768), value.(*attrconcurrency.UncachedRequestTokens).Tokens)
	}

	res := pdResult(prefillEP, decodeEP)
	res.ProfileResults["encode"] = &fwksched.ProfileRunResult{TargetEndpoints: []fwksched.Endpoint{encodeEP}}
	require.NoError(t, producer.PreRequest(ctx, req, res))
	require.Equal(t, int64(2048), producer.tokenTracker.get(fullEndpointName("encode-pod")))
	require.Equal(t, int64(2048), producer.tokenTracker.get(fullEndpointName("prefill-pod")))
	require.Equal(t, int64(32768), producer.tokenTracker.get(fullEndpointName("decode-pod")))
}

// A single chat request can produce several completions. Only output work
// scales with n, and the final usage covers all choices together.
func TestChatChoiceLoad(t *testing.T) {
	ctx := t.Context()
	parser := openai.NewOpenAIParser()
	parsed, err := parser.ParseRequest(ctx, []byte(`{"model":"m","messages":[{"role":"user","content":"hello"}],"n":4,"max_completion_tokens":256}`), map[string]string{":path": "/v1/chat/completions"})
	require.NoError(t, err)
	p := newTestProducer(t)
	req := makeTokenRequest("choices", 32)
	parsed.Body.TokenizedRequest = req.Body.TokenizedRequest
	req.Body = parsed.Body
	require.NotNil(t, req.Body.MaxOutputTokens)
	require.Equal(t, int64(256), *req.Body.MaxOutputTokens)
	req.SchedulingResult = makeSchedulingResult("pod")
	id := fullEndpointName("pod")
	require.NoError(t, p.PreRequest(ctx, req, req.SchedulingResult))
	require.Equal(t, int64(1), p.requestTracker.get(id))
	require.Equal(t, int64(1056), p.tokenTracker.get(id))
	req.Body = req.Body.ResponsePhaseView()
	p.ResponseBody(ctx, req, &fwkrh.Response{
		StartOfStream: true, EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural,
		Usage: fwkrequest.Usage{CompletionTokens: 1024},
	}, nil)
	require.Zero(t, p.tokenTracker.get(id))
	require.Zero(t, p.requestTracker.get(id))
	require.Equal(t, int64(256), p.tokenEstimator.EstimateOutputFromRequest(makeTokenRequest("next", 32)))
}

// A single SSE read can contain per-choice progress and the final aggregate.
// Only the aggregate should train the estimator, once per request.
func TestChatChoiceStreamingUsage(t *testing.T) {
	ctx := t.Context()
	parser := openai.NewOpenAIParser()
	body := []byte(`{"model":"m","messages":[{"role":"user","content":"hello"}],"n":4,"stream":true,
        "stream_options":{"include_usage":true,"continuous_usage_stats":true}}`)
	parsed, err := parser.ParseRequest(ctx, body, map[string]string{":path": "/v1/chat/completions"})
	require.NoError(t, err)

	p := newTestProducer(t)
	req := makeTokenRequest("streaming-choices", 32)
	parsed.Body.TokenizedRequest = req.Body.TokenizedRequest
	req.Body = parsed.Body
	req.SchedulingResult = makeSchedulingResult("pod")
	require.NoError(t, p.PreRequest(ctx, req, req.SchedulingResult))
	req.Body = req.Body.ResponsePhaseView()

	headers := map[string]string{"content-type": "text/event-stream"}
	progress := []byte("data: " + `{"choices":[{"index":0,"delta":{"content":"a"}}],"usage":{"completion_tokens":128}}` + "\n\n")
	first, err := parser.ParseResponse(ctx, progress, headers, false)
	require.NoError(t, err)
	require.NotNil(t, first.Usage)
	p.ResponseBody(ctx, req, &fwkrh.Response{StartOfStream: true, Usage: *first.Usage}, nil)
	next := makeTokenRequest("next", 32)
	require.Equal(t, UnknownOutputTokens, p.tokenEstimator.EstimateOutputFromRequest(next))

	final := []byte(`data: {"choices":[{"index":3,"delta":{},"finish_reason":"stop"}],"usage":{"completion_tokens":320}}

data: {"choices":[],"usage":{"prompt_tokens":32,"completion_tokens":1024,"total_tokens":1056}}

data: [DONE]

`)
	last, err := parser.ParseResponse(ctx, final, headers, true)
	require.NoError(t, err)
	require.NotNil(t, last.Usage)
	require.Equal(t, 1024, last.Usage.CompletionTokens)
	p.ResponseBody(ctx, req, &fwkrh.Response{
		EndOfStream:      true,
		TerminationCause: fwkrh.TerminationCauseNatural,
		Usage:            *last.Usage,
	}, nil)
	require.Equal(t, int64(256), p.tokenEstimator.EstimateOutputFromRequest(next))
	require.Equal(t, int64(1024), p.tokenEstimator.EstimateOutputFromRequest(req))
	require.Zero(t, p.tokenTracker.get(fullEndpointName("pod")))
}
