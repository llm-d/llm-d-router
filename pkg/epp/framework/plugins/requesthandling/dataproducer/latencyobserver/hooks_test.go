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

package latencyobserver

import (
	"context"
	"fmt"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/latencyobservation"
)

const testProfile = "default"

// newSchedEndpoint builds a scheduling endpoint named id, optionally carrying a
// live in-flight load attribute.
func newSchedEndpoint(id string, inflight *int64) fwksched.Endpoint {
	attr := fwkdl.NewAttributes()
	if inflight != nil {
		attr.Put(attrconcurrency.InFlightLoadDataKey, &attrconcurrency.InFlightLoad{Requests: *inflight})
	}
	meta := &fwkdl.EndpointMetadata{ID: types.NamespacedName{Name: id, Namespace: "default"}}
	return fwksched.NewEndpoint(meta, nil, attr)
}

func inflightPtr(v int64) *int64 { return &v }

func newRequest() *fwksched.InferenceRequest {
	return &fwksched.InferenceRequest{RequestID: "req-1"}
}

func resultFor(endpoint fwksched.Endpoint) *fwksched.SchedulingResult {
	return &fwksched.SchedulingResult{
		PrimaryProfileName: testProfile,
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			testProfile: {TargetEndpoints: []fwksched.Endpoint{endpoint}},
		},
	}
}

func TestProduce(t *testing.T) {
	ctx := context.Background()

	t.Run("captures every candidate's live in-flight load", func(t *testing.T) {
		p := newObserver(t)
		endpoints := []fwksched.Endpoint{newSchedEndpoint("a", inflightPtr(7)), newSchedEndpoint("b", nil)}

		require.NoError(t, p.Produce(ctx, newRequest(), endpoints))

		assert.Equal(t, int64(7), p.pinnedInflight("req-1", "default/a"))
		assert.Zero(t, p.pinnedInflight("req-1", "default/b"), "a missing attribute reads as zero")
	})

	// The reading rides in PluginState, not on the endpoint, so it survives a
	// profile handler that rebuilds endpoints with empty attribute maps -- which
	// data-parallel and disaggregated both do.
	t.Run("the pin survives a rebuilt endpoint", func(t *testing.T) {
		p := newObserver(t)
		require.NoError(t, p.Produce(ctx, newRequest(), []fwksched.Endpoint{newSchedEndpoint("a", inflightPtr(5))}))

		rebuilt := newSchedEndpoint("a", nil) // same ID, no attributes
		require.NoError(t, p.PreRequest(ctx, newRequest(), resultFor(rebuilt)))

		dispatch, err := fwkplugin.ReadPluginStateKey[*dispatchInfo](p.PluginState, "req-1", dispatchStateKey)
		require.NoError(t, err)
		assert.Equal(t, int64(5), dispatch.inflight)
	})

	t.Run("tolerates nil endpoints and requests", func(t *testing.T) {
		p := newObserver(t)
		require.NoError(t, p.Produce(ctx, newRequest(), []fwksched.Endpoint{nil}))
		require.NoError(t, p.Produce(ctx, nil, []fwksched.Endpoint{newSchedEndpoint("a", inflightPtr(1))}))
	})
}

func TestPreRequest(t *testing.T) {
	ctx := context.Background()

	t.Run("records only the winning endpoint", func(t *testing.T) {
		p := newObserver(t)
		winner, loser := newSchedEndpoint("winner", inflightPtr(4)), newSchedEndpoint("loser", inflightPtr(11))

		require.NoError(t, p.Produce(ctx, newRequest(), []fwksched.Endpoint{winner, loser}))
		require.NoError(t, p.PreRequest(ctx, newRequest(), resultFor(winner)))

		dispatch, err := fwkplugin.ReadPluginStateKey[*dispatchInfo](p.PluginState, "req-1", dispatchStateKey)
		require.NoError(t, err)
		assert.Equal(t, "default/winner", dispatch.endpointID)
		assert.Equal(t, int64(4), dispatch.inflight)
		assert.False(t, dispatch.dispatchedAt.IsZero())
	})

	t.Run("writes nothing when there is no usable dispatch", func(t *testing.T) {
		tests := map[string]*fwksched.SchedulingResult{
			"nil result":                 nil,
			"primary picked no endpoint": {PrimaryProfileName: testProfile, ProfileResults: map[string]*fwksched.ProfileRunResult{testProfile: {}}},
		}
		for name, result := range tests {
			t.Run(name, func(t *testing.T) {
				p := newObserver(t)
				// Never an error: a rejected request is worse than a lost
				// observation, so PreRequest reports nothing upstream.
				require.NoError(t, p.PreRequest(ctx, newRequest(), result))

				_, err := fwkplugin.ReadPluginStateKey[*dispatchInfo](p.PluginState, "req-1", dispatchStateKey)
				assert.Error(t, err)
			})
		}
	})
}

// TestRequestAbandoned covers a request that passes Produce and then leaves
// HandleRequest before PreRequest (an Admitter denial, a scheduler error, or a
// prepareRequest failure). The director releases producer state through
// fwkrh.RequestAbandoned; without it, the pin waits for the staleness janitor.
func TestRequestAbandoned(t *testing.T) {
	ctx := context.Background()
	tests := []struct {
		name    string
		produce bool
	}{
		{name: "releases the pin written by Produce", produce: true},
		{name: "is safe when Produce never ran", produce: false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			p := newObserver(t)
			req := newRequest()
			if tt.produce {
				endpoints := []fwksched.Endpoint{newSchedEndpoint("a", inflightPtr(3)), newSchedEndpoint("b", inflightPtr(5))}
				require.NoError(t, p.Produce(ctx, req, endpoints))
			}

			// Same assertion the director's releaseProducerState makes.
			var plugin any = p
			abandoner, ok := plugin.(fwkrh.RequestAbandoned)
			require.True(t, ok, "Observer must implement fwkrh.RequestAbandoned to release its Produce state")
			abandoner.RequestAbandoned(ctx, req)
			abandoner.RequestAbandoned(ctx, req) // may be called more than once

			_, found := p.PluginState.LastAccessTime(req.RequestID)
			assert.False(t, found, "PluginState entry must be released, not left for the janitor")
		})
	}

	t.Run("tolerates a nil request", func(t *testing.T) {
		var plugin any = newObserver(t)
		abandoner, ok := plugin.(fwkrh.RequestAbandoned)
		require.True(t, ok)
		abandoner.RequestAbandoned(ctx, nil)
	})
}

func TestResponseBody(t *testing.T) {
	ctx := context.Background()

	// dispatch primes a request as if Produce and PreRequest had run, on an
	// endpoint the observer knows.
	dispatch := func(p *Observer, at time.Time) {
		p.stateFor(testEndpointID)
		p.PluginState.Write("req-1", dispatchStateKey, &dispatchInfo{
			endpointID: testEndpointID, inflight: 6, dispatchedAt: at,
		})
	}

	t.Run("the first chunk of a stream becomes a TTFT observation", func(t *testing.T) {
		p := newObserver(t)
		dispatch(p, time.Now().Add(-250*time.Millisecond))

		p.ResponseBody(ctx, newRequest(), &fwkrh.Response{StartOfStream: true}, nil)

		state := p.stateFor(testEndpointID)
		state.mu.Lock()
		defer state.mu.Unlock()
		assert.Equal(t, int64(1), state.observations)
		assert.Equal(t, int64(6), state.lastInflightAtDispatch)
		assert.InDelta(t, 0.25, state.lastTTFT, 0.15)
	})

	// StartOfStream and EndOfStream together: the whole body arrived at once, so
	// its latency is end-to-end, not a TTFT. Recording it would push both the
	// floor and the load anchors far above the truth.
	t.Run("a single-chunk response is discarded", func(t *testing.T) {
		p := newObserver(t)
		dispatch(p, time.Now().Add(-2*time.Second))

		p.ResponseBody(ctx, newRequest(), &fwkrh.Response{StartOfStream: true, EndOfStream: true}, nil)

		state := p.stateFor(testEndpointID)
		state.mu.Lock()
		defer state.mu.Unlock()
		assert.Zero(t, state.observations, "e2e latency must not be recorded as a TTFT")
	})

	// The endpoint is deleted while the request is in flight: its first chunk
	// must not bring the endpoint's state back.
	t.Run("a first chunk after the endpoint was deleted is dropped", func(t *testing.T) {
		p := newObserver(t)
		dispatch(p, time.Now().Add(-250*time.Millisecond))
		endpoint := newDataEndpoint()
		require.NoError(t, p.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: endpoint}))

		p.ResponseBody(ctx, newRequest(), &fwkrh.Response{StartOfStream: true}, nil)
		require.NoError(t, p.Dispatch(ctx, endpoint))

		assert.Empty(t, p.snapshotDebugState().Endpoints, "the deleted endpoint must stay gone")
	})

	t.Run("middle chunks are ignored and end of stream releases the record", func(t *testing.T) {
		p := newObserver(t)
		dispatch(p, time.Now())

		p.ResponseBody(ctx, newRequest(), &fwkrh.Response{}, nil)
		assert.Zero(t, p.stateFor(testEndpointID).observations)

		p.ResponseBody(ctx, newRequest(), &fwkrh.Response{StartOfStream: true}, nil)
		p.ResponseBody(ctx, newRequest(), &fwkrh.Response{EndOfStream: true}, nil)

		_, err := fwkplugin.ReadPluginStateKey[*dispatchInfo](p.PluginState, "req-1", dispatchStateKey)
		assert.Error(t, err, "dispatch record must not outlive the request")
	})
}

func TestResponseBody_ErrorStatusSkipsObservation(t *testing.T) {
	ctx := t.Context()

	tests := []struct {
		name    string
		headers map[string]string
	}{
		{name: "http_400", headers: map[string]string{reqcommon.PseudoHeaderStatus: "400"}},
		{name: "http_429", headers: map[string]string{reqcommon.PseudoHeaderStatus: "429"}},
		{name: "http_500", headers: map[string]string{reqcommon.PseudoHeaderStatus: "500"}},
		{name: "http_503", headers: map[string]string{reqcommon.PseudoHeaderStatus: "503"}},
		{name: "http_302", headers: map[string]string{reqcommon.PseudoHeaderStatus: "302"}},
		{name: "status_fallback_503", headers: map[string]string{reqcommon.HeaderStatus: "503"}},
		{name: "unparsable_status", headers: map[string]string{reqcommon.PseudoHeaderStatus: "error"}},
		{
			name: "grpc_status_unavailable",
			headers: map[string]string{
				reqcommon.PseudoHeaderStatus: "200",
				grpcframe.HeaderStatus:       "14",
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			p := newObserver(t)
			p.stateFor(testEndpointID)
			req := newRequest()
			p.PluginState.Write(req.RequestID, inflightStateKey, inflightAtDispatch{testEndpointID: 6})
			p.PluginState.Write(req.RequestID, dispatchStateKey, &dispatchInfo{
				endpointID:   testEndpointID,
				inflight:     6,
				dispatchedAt: time.Now().Add(-3 * time.Millisecond),
			})

			p.ResponseBody(ctx, req, &fwkrh.Response{
				Headers:       tt.headers,
				StartOfStream: true,
			}, nil)
			p.ResponseBody(ctx, req, &fwkrh.Response{
				Headers:          tt.headers,
				EndOfStream:      true,
				TerminationCause: fwkrh.TerminationCauseNatural,
			}, nil)

			state := p.stateFor(testEndpointID)
			state.mu.Lock()
			observations := state.observations
			windowCount := state.tracker.n
			state.mu.Unlock()

			assert.Zero(t, observations, "error response must not record a TTFT observation")
			assert.Zero(t, windowCount, "error response must not enter the sliding window")
			_, found := p.PluginState.LastAccessTime(req.RequestID)
			assert.False(t, found, "end of stream must still release per-request state")
		})
	}
}

func TestResponseBody_SuccessStatusRecordsObservation(t *testing.T) {
	ctx := t.Context()

	tests := []struct {
		name    string
		headers map[string]string
	}{
		{name: "http_200", headers: map[string]string{reqcommon.PseudoHeaderStatus: "200"}},
		{
			name: "grpc_status_ok",
			headers: map[string]string{
				reqcommon.PseudoHeaderStatus: "200",
				grpcframe.HeaderStatus:       grpcframe.StatusOK,
			},
		},
		{name: "missing_status_header", headers: nil},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			p := newObserver(t)
			p.stateFor(testEndpointID)
			req := newRequest()
			p.PluginState.Write(req.RequestID, dispatchStateKey, &dispatchInfo{
				endpointID:   testEndpointID,
				inflight:     4,
				dispatchedAt: time.Now().Add(-50 * time.Millisecond),
			})

			p.ResponseBody(ctx, req, &fwkrh.Response{
				Headers:       tt.headers,
				StartOfStream: true,
			}, nil)
			p.ResponseBody(ctx, req, &fwkrh.Response{
				Headers:          tt.headers,
				EndOfStream:      true,
				TerminationCause: fwkrh.TerminationCauseNatural,
			}, nil)

			state := p.stateFor(testEndpointID)
			state.mu.Lock()
			observations := state.observations
			lastTTFT := state.lastTTFT
			state.mu.Unlock()

			assert.Equal(t, int64(1), observations)
			assert.Greater(t, lastTTFT, 0.0)
			_, found := p.PluginState.LastAccessTime(req.RequestID)
			assert.False(t, found, "end of stream must release per-request state")
		})
	}
}

func TestErrorBurstDoesNotPoisonFloorOrScore(t *testing.T) {
	ctx := t.Context()
	p := newObserverWithConfig(t, flushConfig())

	healthyData := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID: types.NamespacedName{Namespace: "default", Name: "healthy"},
	}, nil)
	failingData := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID: types.NamespacedName{Namespace: "default", Name: "failing"},
	}, nil)
	require.NoError(t, p.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: healthyData}))
	require.NoError(t, p.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: failingData}))

	healthyData.GetAttributes().Put(attrconcurrency.InFlightLoadDataKey, &attrconcurrency.InFlightLoad{Requests: 5})
	failingData.GetAttributes().Put(attrconcurrency.InFlightLoadDataKey, &attrconcurrency.InFlightLoad{Requests: 5})

	healthyID := healthyData.GetMetadata().ID.String()
	failingID := failingData.GetMetadata().ID.String()

	base := time.Now().Add(-10 * time.Second)
	p.publish(ctx, healthyID, p.stateFor(healthyID), base)
	p.publish(ctx, failingID, p.stateFor(failingID), base)

	// Calibrate both endpoints with real streaming traffic so each has a closed floor bucket.
	for i := range 8 {
		ts := base.Add(time.Duration(i+1) * 50 * time.Millisecond)
		inflight := int64(i + 1)
		p.record(healthyID, 0.18+float64(i)*0.01, inflight, ts)
		p.record(failingID, 0.32+float64(i)*0.01, inflight, ts)
	}
	t1 := base.Add(time.Second)
	p.publish(ctx, healthyID, p.stateFor(healthyID), t1)
	p.publish(ctx, failingID, p.stateFor(failingID), t1)

	scorerCfg := latencyobservation.DefaultConfig
	scorerCfg.TTFTPercentilesProducerName = p.TypedName().Name
	scorerCfg.ExplorationRate = 0
	scorer := latencyobservation.NewScorer(scorerCfg)

	healthyEp := fwksched.NewEndpoint(healthyData.GetMetadata(), nil, healthyData.GetAttributes())
	failingEp := fwksched.NewEndpoint(failingData.GetMetadata(), nil, failingData.GetAttributes())

	beforeScores := scorer.Score(ctx, newRequest(), []fwksched.Endpoint{healthyEp, failingEp})
	require.InDelta(t, 1.0, beforeScores[healthyEp], 1e-9, "healthy endpoint should win before the error burst")
	require.InDelta(t, 0.0, beforeScores[failingEp], 1e-9)

	// Failing endpoint starts returning fast 503 responses to streamed requests.
	errHeaders := map[string]string{reqcommon.PseudoHeaderStatus: "503"}
	for i := range 12 {
		req := &fwksched.InferenceRequest{RequestID: fmt.Sprintf("err-%d", i)}
		p.PluginState.Write(req.RequestID, dispatchStateKey, &dispatchInfo{
			endpointID:   failingID,
			inflight:     5,
			dispatchedAt: time.Now().Add(-3 * time.Millisecond),
		})
		p.ResponseBody(ctx, req, &fwkrh.Response{
			Headers:       errHeaders,
			StartOfStream: true,
		}, nil)
		p.ResponseBody(ctx, req, &fwkrh.Response{
			Headers:          errHeaders,
			EndOfStream:      true,
			TerminationCause: fwkrh.TerminationCauseNatural,
		}, nil)
	}

	// Roll the bucket covering the burst. Because t1 was 9s ago, burstFlush closes
	// a bucket whose lookback [burstFlush-1s, burstFlush] covers the 503 burst.
	burstFlush := time.Now().Add(10 * time.Millisecond)
	p.publish(ctx, healthyID, p.stateFor(healthyID), burstFlush)
	p.publish(ctx, failingID, p.stateFor(failingID), burstFlush)

	failingSnapshot := p.stateFor(failingID).published.Load()
	require.NotNil(t, failingSnapshot)
	assert.Equal(t, int64(8), failingSnapshot.Observations, "503 responses must not add observations")
	assert.Greater(t, failingSnapshot.FloorTTFT, 0.30, "503 burst must not poison the long-term floor")

	afterScores := scorer.Score(ctx, newRequest(), []fwksched.Endpoint{healthyEp, failingEp})
	assert.InDelta(t, 1.0, afterScores[healthyEp], 1e-9, "healthy endpoint must still outscore the failing endpoint")
	assert.InDelta(t, 0.0, afterScores[failingEp], 1e-9, "failing endpoint must not flip to score 1.0")
}
