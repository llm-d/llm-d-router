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
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
)

const testProfile = "default"

// newSchedEndpoint builds a scheduling endpoint named id, optionally carrying a
// live in-flight load attribute.
func newSchedEndpoint(id string, load *attrconcurrency.InFlightLoad) fwksched.Endpoint {
	attr := fwkdl.NewAttributes()
	if load != nil {
		attr.Put(attrconcurrency.InFlightLoadDataKey, load)
	}
	meta := &fwkdl.EndpointMetadata{ID: types.NamespacedName{Name: id, Namespace: "default"}}
	return fwksched.NewEndpoint(meta, nil, attr)
}

func loadPtr(requests, tokens int64) *attrconcurrency.InFlightLoad {
	return &attrconcurrency.InFlightLoad{Requests: requests, Tokens: tokens}
}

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

	t.Run("captures_every_candidate_s_live_load_on_both_axes", func(t *testing.T) {
		p := newObserver(t)
		endpoints := []fwksched.Endpoint{
			newSchedEndpoint("a", loadPtr(7, 4096)),
			newSchedEndpoint("b", nil),
		}

		require.NoError(t, p.Produce(ctx, newRequest(), endpoints))

		assert.Equal(t, loadAtDispatch{requests: 7, tokens: 4096}, p.pinnedLoad("req-1", "default/a"))
		assert.Equal(t, loadAtDispatch{}, p.pinnedLoad("req-1", "default/b"), "a missing attribute reads as zero")
	})

	// The reading rides in PluginState, not on the endpoint, so it survives a
	// profile handler that rebuilds endpoints with empty attribute maps - which
	// data-parallel and disaggregated both do.
	t.Run("the_pin_survives_a_rebuilt_endpoint", func(t *testing.T) {
		p := newObserver(t)
		require.NoError(t, p.Produce(ctx, newRequest(), []fwksched.Endpoint{
			newSchedEndpoint("a", loadPtr(5, 1000)),
		}))

		rebuilt := newSchedEndpoint("a", nil) // same ID, no attributes
		require.NoError(t, p.PreRequest(ctx, newRequest(), resultFor(rebuilt)))

		dispatch, err := fwkplugin.ReadPluginStateKey[*dispatchInfo](p.PluginState, "req-1", dispatchStateKey)
		require.NoError(t, err)
		assert.Equal(t, loadAtDispatch{requests: 5, tokens: 1000}, dispatch.load)
	})

	t.Run("tolerates_nil_endpoints_and_requests", func(t *testing.T) {
		p := newObserver(t)
		require.NoError(t, p.Produce(ctx, newRequest(), []fwksched.Endpoint{nil}))
		require.NoError(t, p.Produce(ctx, nil, []fwksched.Endpoint{newSchedEndpoint("a", loadPtr(1, 10))}))
	})
}

func TestPreRequest(t *testing.T) {
	ctx := context.Background()

	t.Run("records_only_the_winning_endpoint", func(t *testing.T) {
		p := newObserver(t)
		winner := newSchedEndpoint("winner", loadPtr(4, 800))
		loser := newSchedEndpoint("loser", loadPtr(11, 9000))

		require.NoError(t, p.Produce(ctx, newRequest(), []fwksched.Endpoint{winner, loser}))
		require.NoError(t, p.PreRequest(ctx, newRequest(), resultFor(winner)))

		dispatch, err := fwkplugin.ReadPluginStateKey[*dispatchInfo](p.PluginState, "req-1", dispatchStateKey)
		require.NoError(t, err)
		assert.Equal(t, "default/winner", dispatch.endpointID)
		assert.Equal(t, loadAtDispatch{requests: 4, tokens: 800}, dispatch.load)
		assert.False(t, dispatch.dispatchedAt.IsZero())
	})

	t.Run("writes_nothing_when_there_is_no_usable_dispatch", func(t *testing.T) {
		tests := map[string]*fwksched.SchedulingResult{
			"nil_result":                 nil,
			"primary_picked_no_endpoint": {PrimaryProfileName: testProfile, ProfileResults: map[string]*fwksched.ProfileRunResult{testProfile: {}}},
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
		{name: "releases_the_pin_written_by_produce", produce: true},
		{name: "is_safe_when_produce_never_ran", produce: false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			p := newObserver(t)
			req := newRequest()
			if tt.produce {
				endpoints := []fwksched.Endpoint{newSchedEndpoint("a", loadPtr(3, 300)), newSchedEndpoint("b", loadPtr(5, 500))}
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

	t.Run("tolerates_a_nil_request", func(t *testing.T) {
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
			endpointID: testEndpointID, load: loadAtDispatch{requests: 6, tokens: 2048}, dispatchedAt: at,
		})
	}

	t.Run("the_first_chunk_of_a_stream_becomes_a_ttft_observation_on_both_axes", func(t *testing.T) {
		p := newObserver(t)
		dispatch(p, time.Now().Add(-250*time.Millisecond))

		p.ResponseBody(ctx, newRequest(), &fwkrh.Response{StartOfStream: true}, nil)

		state := p.stateFor(testEndpointID)
		state.mu.Lock()
		defer state.mu.Unlock()
		assert.Equal(t, int64(1), state.observations)
		assert.Equal(t, loadAtDispatch{requests: 6, tokens: 2048}, state.lastInflightAtDispatch)
		assert.InDelta(t, 0.25, state.lastTTFT, 0.15)
		assert.InDelta(t, 1.0, state.byRequests.mass(), 1e-9)
		assert.InDelta(t, 1.0, state.byTokens.mass(), 1e-9)
		// The request-count axis put it in bucket [4,8); the token axis in [2k,4k).
		assert.Equal(t, int64(4), state.byRequests.edges[state.byRequests.indexOf(6)])
		assert.Equal(t, int64(2048), state.byTokens.edges[state.byTokens.indexOf(2048)])
	})

	// StartOfStream and EndOfStream together: the whole body arrived at once, so
	// its latency is end-to-end, not a TTFT. Recording it would corrupt the floor
	// and every bucket it landed in.
	t.Run("a_single_chunk_response_is_discarded", func(t *testing.T) {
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
	t.Run("a_first_chunk_after_the_endpoint_was_deleted_is_dropped", func(t *testing.T) {
		p := newObserver(t)
		dispatch(p, time.Now().Add(-250*time.Millisecond))
		endpoint := newDataEndpoint()
		require.NoError(t, p.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: endpoint}))

		p.ResponseBody(ctx, newRequest(), &fwkrh.Response{StartOfStream: true}, nil)
		require.NoError(t, p.Dispatch(ctx, endpoint))

		assert.Empty(t, p.snapshotDebugState().Endpoints, "the deleted endpoint must stay gone")
	})

	t.Run("middle_chunks_are_ignored_and_end_of_stream_releases_the_record", func(t *testing.T) {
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

// TestObserveCompletedRequest covers the per-request time-per-output-token
// observation: its value, its denominator, and the responses it must skip.
func TestObserveCompletedRequest(t *testing.T) {
	ctx := context.Background()
	first, complete := time.Now().Add(-2*time.Second), time.Now()
	primed := func(p *Observer) {
		p.stateFor(testEndpointID)
		p.PluginState.Write("req-1", dispatchStateKey, &dispatchInfo{
			endpointID: testEndpointID, load: loadAtDispatch{requests: 3, tokens: 2048}, dispatchedAt: first,
		})
	}

	t.Run("reported_token_count", func(t *testing.T) {
		p := newObserver(t)
		primed(p)
		p.ResponseBody(ctx, newRequest(), &fwkrh.Response{
			EndOfStream: true, Streaming: true, TerminationCause: fwkrh.TerminationCauseNatural,
			Usage:               fwkrequest.Usage{CompletionTokens: 4},
			FirstTokenTimestamp: first, CompleteTimestamp: complete,
		}, nil)

		state := p.stateFor(testEndpointID)
		state.mu.Lock()
		defer state.mu.Unlock()
		require.Equal(t, int64(1), state.tpotObservations)
		assert.InDelta(t, 2.0/3.0, state.lastTPOT, 0.05)
		assert.InDelta(t, 1.0, state.tpotByRequests.mass(), 1e-9)
		assert.InDelta(t, 1.0, state.tpotByTokens.mass(), 1e-9)
	})

	t.Run("event_count_when_no_usage_block", func(t *testing.T) {
		p := newObserver(t)
		primed(p)
		p.ResponseBody(ctx, newRequest(), &fwkrh.Response{
			EndOfStream: true, Streaming: true, TerminationCause: fwkrh.TerminationCauseNatural,
			StreamedEvents:      5,
			FirstTokenTimestamp: first, CompleteTimestamp: complete,
		}, nil)

		state := p.stateFor(testEndpointID)
		state.mu.Lock()
		defer state.mu.Unlock()
		require.Equal(t, int64(1), state.tpotObservations)
		assert.InDelta(t, 2.0/4.0, state.lastTPOT, 0.05)
	})

	t.Run("negative_usage_falls_back_to_the_event_count", func(t *testing.T) {
		p := newObserver(t)
		primed(p)
		p.ResponseBody(ctx, newRequest(), &fwkrh.Response{
			EndOfStream: true, Streaming: true, TerminationCause: fwkrh.TerminationCauseNatural,
			Usage:               fwkrequest.Usage{CompletionTokens: -1},
			StreamedEvents:      5,
			FirstTokenTimestamp: first, CompleteTimestamp: complete,
		}, nil)

		state := p.stateFor(testEndpointID)
		state.mu.Lock()
		defer state.mu.Unlock()
		require.Equal(t, int64(1), state.tpotObservations)
		assert.InDelta(t, 2.0/4.0, state.lastTPOT, 0.05)
	})

	natural := fwkrh.TerminationCauseNatural
	skipped := []struct {
		name     string
		response *fwkrh.Response
	}{
		{"not_streaming", &fwkrh.Response{EndOfStream: true, Streaming: false, TerminationCause: natural, Usage: fwkrequest.Usage{CompletionTokens: 4}, FirstTokenTimestamp: first, CompleteTimestamp: complete}},
		{"single_token", &fwkrh.Response{EndOfStream: true, Streaming: true, TerminationCause: natural, Usage: fwkrequest.Usage{CompletionTokens: 1}, StreamedEvents: 4, FirstTokenTimestamp: first, CompleteTimestamp: complete}},
		{"no_usage_single_event", &fwkrh.Response{EndOfStream: true, Streaming: true, TerminationCause: natural, StreamedEvents: 1, FirstTokenTimestamp: first, CompleteTimestamp: complete}},
		{"no_timestamps", &fwkrh.Response{EndOfStream: true, Streaming: true, TerminationCause: natural, Usage: fwkrequest.Usage{CompletionTokens: 4}}},
		{"no_decode_span", &fwkrh.Response{EndOfStream: true, Streaming: true, TerminationCause: natural, Usage: fwkrequest.Usage{CompletionTokens: 4},
			FirstTokenTimestamp: complete, CompleteTimestamp: complete}},
		{"client_disconnect", &fwkrh.Response{EndOfStream: true, Streaming: true, TerminationCause: fwkrh.TerminationCauseClientDisconnect, Usage: fwkrequest.Usage{CompletionTokens: 4}, FirstTokenTimestamp: first, CompleteTimestamp: complete}},
		{"evicted", &fwkrh.Response{EndOfStream: true, Streaming: true, TerminationCause: fwkrh.TerminationCauseEvicted, Usage: fwkrequest.Usage{CompletionTokens: 4}, FirstTokenTimestamp: first, CompleteTimestamp: complete}},
		{"error_status_at_end", &fwkrh.Response{EndOfStream: true, Streaming: true, TerminationCause: natural, Usage: fwkrequest.Usage{CompletionTokens: 4},
			Headers: map[string]string{":status": "500"}, FirstTokenTimestamp: first, CompleteTimestamp: complete}},
		{"grpc_error_status_at_end", &fwkrh.Response{EndOfStream: true, Streaming: true, TerminationCause: natural, Usage: fwkrequest.Usage{CompletionTokens: 4},
			Headers: map[string]string{":status": "200", "grpc-status": "13"}, FirstTokenTimestamp: first, CompleteTimestamp: complete}},
	}
	for _, tt := range skipped {
		t.Run(tt.name, func(t *testing.T) {
			p := newObserver(t)
			primed(p)
			p.ResponseBody(ctx, newRequest(), tt.response, nil)

			state := p.stateFor(testEndpointID)
			state.mu.Lock()
			defer state.mu.Unlock()
			assert.Zero(t, state.tpotObservations)
		})
	}

	t.Run("missing_dispatch_record", func(t *testing.T) {
		p := newObserver(t)
		p.stateFor(testEndpointID)
		p.ResponseBody(ctx, newRequest(), &fwkrh.Response{
			EndOfStream: true, Streaming: true, TerminationCause: natural,
			Usage:               fwkrequest.Usage{CompletionTokens: 4},
			FirstTokenTimestamp: first, CompleteTimestamp: complete,
		}, nil)

		state := p.stateFor(testEndpointID)
		state.mu.Lock()
		defer state.mu.Unlock()
		assert.Zero(t, state.tpotObservations)
	})
}
