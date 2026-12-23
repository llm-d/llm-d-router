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

package concurrency

import (
	"context"
	"math"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrenginecapacity "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/enginecapacity"
)

// requestsOn returns the number of requests the detector counts on the stage of an idle endpoint.
func requestsOn(t *testing.T, d *detector, stage string) int {
	t.Helper()
	ctx := flowcontrol.WithSaturationStage(t.Context(), stage)
	idle := newFakeEndpoint(newLocalRegistry(), "idle")
	return int(math.Round(d.Saturation(ctx, []datalayer.Endpoint{idle}) * float64(d.config.maxConcurrency)))
}

func TestDetector_StageHolds(t *testing.T) {
	t.Parallel()
	d := newDetector("test", config{mode: modeRequests, maxConcurrency: 8}, logr.Discard())
	requireCounts := func(prefill, decode, unsplit int) {
		t.Helper()
		require.Equal(t, prefill, requestsOn(t, d, flowcontrol.SaturationStagePrefill), "prefill")
		require.Equal(t, decode, requestsOn(t, d, flowcontrol.SaturationStageDecode), "decode")
		require.Equal(t, unsplit, requestsOn(t, d, ""), "not split by stage")
	}

	require.False(t, d.AcquireHold("", flowcontrol.SaturationStageDecode))
	require.True(t, d.ReserveDispatch("r1"))
	requireCounts(1, 1, 1)
	require.True(t, d.AcquireHold("r1", flowcontrol.SaturationStageDecode))
	require.False(t, d.AcquireHold("r1", flowcontrol.SaturationStageDecode))
	requireCounts(1, 1, 1)
	require.True(t, d.ReleaseDispatch("r1"))
	requireCounts(0, 1, 1)

	require.True(t, d.AcquireHold("r2", flowcontrol.SaturationStageDecode))
	require.True(t, d.ReserveDispatch("r2"))
	requireCounts(1, 2, 2)
	require.True(t, d.ReleaseHold("r2", flowcontrol.SaturationStageDecode))
	requireCounts(1, 2, 2)
	require.True(t, d.ReleaseDispatch("r2"))
	requireCounts(0, 1, 1)

	require.False(t, d.ReleaseHold("r1", flowcontrol.SaturationStagePrefill))
	require.True(t, d.ReleaseHold("r1", flowcontrol.SaturationStageDecode))
	require.False(t, d.ReleaseHold("r1", flowcontrol.SaturationStageDecode))
	requireCounts(0, 0, 0)
	require.True(t, d.AcquireHold("r1", flowcontrol.SaturationStageDecode), "a released stage can be held again")
	requireCounts(0, 1, 1)
	require.True(t, d.ReleaseHold("r1", flowcontrol.SaturationStageDecode))
	require.Empty(t, d.claims.requests)
}

func TestDetector_RunAheadLimit(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name  string
		mode  concurrencyMode
		load  int64
		limit int64
		holds int
		peers uint64
		want  float64
	}{
		{name: "zero_limit_stops_at_capacity", mode: modeRequests, load: 4, want: 1},
		{name: "zero_limit_counts_holds", mode: modeRequests, load: 3, holds: 1, want: 7.0 / 8},
		{name: "below_the_limit", mode: modeRequests, load: 4, limit: 2, holds: 1, want: 0.9},
		{name: "at_the_limit", mode: modeRequests, load: 4, limit: 2, holds: 2, want: 1},
		{name: "hybrid_below_the_limit", mode: modeHybrid, load: 4, limit: 2, holds: 1, want: 0.9},
		{name: "hybrid_at_the_limit", mode: modeHybrid, load: 4, limit: 2, holds: 2, want: 1},
		{name: "peer_dispatches_fill_the_limit", mode: modeRequests, limit: 2, peers: 20, want: 1},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			d := newDetector(t.Name(), config{mode: tc.mode, maxConcurrency: 4, maxTokenConcurrency: 100}, logr.Discard())
			d.SetPeerDemand(&fakePeers{dispatching: tc.peers, current: true})
			require.NoError(t, d.SetRunAheadLimit(flowcontrol.SaturationStageDecode, tc.limit))
			reg := newLocalRegistry()
			endpoints := []datalayer.Endpoint{newFakeEndpoint(reg, "a"), newFakeEndpoint(reg, "b")}
			driveLoad(t.Context(), reg, d, "a", int(tc.load))
			driveLoad(t.Context(), reg, d, "b", int(tc.load))
			for i := range tc.holds {
				require.True(t, d.AcquireHold(string(rune('a'+i)), flowcontrol.SaturationStageDecode))
			}

			decode := flowcontrol.WithSaturationStage(t.Context(), flowcontrol.SaturationStageDecode)
			require.InDelta(t, tc.want, d.Saturation(decode, endpoints), 1e-9)
			prefill := flowcontrol.WithSaturationStage(t.Context(), flowcontrol.SaturationStagePrefill)
			require.InDelta(t, min(1, float64(2*tc.load+int64(min(tc.peers, 8)))/8), d.Saturation(prefill, endpoints), 1e-9,
				"holds and the limit apply to decode only")
		})
	}
}

func TestDetector_SaturationWithoutStageHolds(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name         string
		mode         concurrencyMode
		load         int
		reservations int
		limit        int64
		holds        int
		withHolds    float64
		want         float64
	}{
		{name: "holds_do_not_block_their_own_decode_calls", mode: modeRequests, holds: 8, withHolds: 1, want: 0},
		{name: "last_free_slot_is_held", mode: modeRequests, load: 7, holds: 1, withHolds: 1, want: 7.0 / 8},
		{name: "full_stage_has_no_room", mode: modeRequests, load: 8, limit: 2, holds: 1, withHolds: 0.9, want: 1},
		{name: "reservations_take_room", mode: modeRequests, load: 7, reservations: 1, limit: 2, holds: 1, withHolds: 0.9, want: 1},
		{name: "hybrid_holds", mode: modeHybrid, holds: 8, withHolds: 1, want: 0},
		{name: "hybrid_full_stage", mode: modeHybrid, load: 8, limit: 2, holds: 1, withHolds: 0.9, want: 1},
		{name: "run_ahead_full_8_decoding_2_held", mode: modeRequests, load: 8, limit: 2, holds: 2, withHolds: 1, want: 1},
		{name: "run_ahead_partial_6_decoding_2_held", mode: modeRequests, load: 6, limit: 2, holds: 2, withHolds: 0.8, want: 0.75},
		{name: "hybrid_run_ahead_full_8_decoding_2_held", mode: modeHybrid, load: 8, limit: 2, holds: 2, withHolds: 1, want: 1},
		{name: "hybrid_run_ahead_partial_6_decoding_2_held", mode: modeHybrid, load: 6, limit: 2, holds: 2, withHolds: 0.8, want: 0.75},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			d := newDetector(t.Name(), config{mode: tc.mode, maxConcurrency: 8, maxTokenConcurrency: 100}, logr.Discard())
			require.NoError(t, d.SetRunAheadLimit(flowcontrol.SaturationStageDecode, tc.limit))
			reg := newLocalRegistry()
			endpoints := []datalayer.Endpoint{newFakeEndpoint(reg, "a")}
			driveLoad(t.Context(), reg, d, "a", tc.load)
			for i := range tc.reservations {
				require.True(t, d.ReserveDispatch(string(rune('A'+i))))
			}
			for i := range tc.holds {
				require.True(t, d.AcquireHold(string(rune('a'+i)), flowcontrol.SaturationStageDecode))
			}

			decode := flowcontrol.WithSaturationStage(t.Context(), flowcontrol.SaturationStageDecode)
			require.InDelta(t, tc.withHolds, d.Saturation(decode, endpoints), 1e-9)
			require.InDelta(t, tc.want, d.Saturation(flowcontrol.WithoutStageHolds(decode), endpoints), 1e-9)
		})
	}
}

func TestDetector_RunAheadLimitPerReplica(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name  string
		limit int64
		want  float64
	}{
		{name: "share_is_rounded_down", limit: 7, want: 3.0 / 5},
		{name: "limit_below_the_replica_count_is_zero", limit: 2, want: 1},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			d := newBudgetDetector(t, config{mode: modeRequests, maxConcurrency: 9, dynamicBudget: true, budgetOversubscription: 1},
				&fakeReplicaCounter{count: 3, ok: true}, fakeLocalLoad{fullEndpointName("a"): 3})
			require.NoError(t, d.SetRunAheadLimit(flowcontrol.SaturationStageDecode, tc.limit))
			ctx := flowcontrol.WithSaturationStage(t.Context(), flowcontrol.SaturationStageDecode)
			require.InDelta(t, tc.want, d.Saturation(ctx, []datalayer.Endpoint{newFakeEndpoint(newLocalRegistry(), "a")}), 1e-9)
		})
	}
}

func TestDetector_SetRunAheadLimitErrors(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name  string
		mode  concurrencyMode
		limit int64
	}{
		{name: "tokens_mode", mode: modeTokens, limit: 2},
		{name: "tokens_mode_with_zero_limit", mode: modeTokens},
		{name: "negative_limit", mode: modeRequests, limit: -1},
		{name: "limit_above_int32", mode: modeRequests, limit: math.MaxInt32 + 1},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			d := newDetector("test", config{mode: tc.mode, maxConcurrency: 8, maxTokenConcurrency: 100}, logr.Discard())
			require.Error(t, d.SetRunAheadLimit(flowcontrol.SaturationStageDecode, tc.limit))
		})
	}
}

// placingEndpoint places a request on itself right after its load is read.
type placingEndpoint struct {
	*liveEndpoint
	place func()
}

func (e *placingEndpoint) GetAttributes() datalayer.AttributeMap { return e }

func (e *placingEndpoint) Get(key fwkplugin.DataKey) (datalayer.Cloneable, bool) {
	value, ok := e.liveEndpoint.Get(key)
	if key == attrconcurrency.InFlightLoadDataKey {
		e.place()
	}
	return value, ok
}

func TestDetector_SaturationCountsARequestPlacedDuringTheRead(t *testing.T) {
	t.Parallel()
	d := newDetector("test", config{mode: modeRequests, maxConcurrency: 8}, logr.Discard())
	reg := newLocalRegistry()
	require.True(t, d.ReserveDispatch("r1"))
	endpoint := &placingEndpoint{liveEndpoint: newFakeEndpoint(reg, "a").(*liveEndpoint), place: func() {
		driveLoad(context.Background(), reg, d, "a", 1)
		d.ReleaseDispatch("r1")
	}}
	require.InDelta(t, 1.0/8, d.Saturation(t.Context(), []datalayer.Endpoint{endpoint}), 1e-9)
}

func TestFilter_ContinuationPreservesTokenVetoAndNilLimit(t *testing.T) {
	ctx := flowcontrol.WithAdmittedDecodeContinuation(t.Context())
	for _, mode := range []concurrencyMode{modeRequests, modeHybrid, modeTokens} {
		t.Run(string(mode), func(t *testing.T) {
			reg := newLocalRegistry()
			eps := make([]fwksched.Endpoint, 1, 4)
			for i, id := range []string{"x", "y", "z"} {
				reg.update(fullEndpointName(id), func(l *attrconcurrency.InFlightLoad) { l.Requests = int64(8 + i); l.Tokens = 50 })
				ep := newStubSchedulingEndpoint(reg, id)
				ep.incomingTokens = 2
				eps = append(eps, ep)
			}
			for _, limit := range []int64{-1, 0, 2} {
				d := newDetector("test", config{mode: mode, maxConcurrency: 8, maxTokenConcurrency: 100, failClosed: true}, logr.Discard())
				if limit >= 0 && mode != modeTokens {
					require.NoError(t, d.SetRunAheadLimit(flowcontrol.SaturationStageDecode, limit))
				}
				reg.update(fullEndpointName("x"), func(l *attrconcurrency.InFlightLoad) { l.Tokens = 50 })
				switch {
				case mode == modeTokens:
					require.Equal(t, eps[1:], d.Filter(ctx, nil, eps))
				case limit < 0:
					require.Empty(t, d.Filter(ctx, nil, eps))
				case limit == 0:
					require.Equal(t, eps[1:2], d.Filter(ctx, nil, eps))
				default:
					require.Equal(t, eps[1:3], d.Filter(ctx, nil, eps))
				}
				if mode != modeTokens {
					require.Empty(t, d.Filter(t.Context(), nil, eps))
				}
				if mode != modeRequests {
					reg.update(fullEndpointName("x"), func(l *attrconcurrency.InFlightLoad) { l.Tokens = 99 })
					require.Empty(t, d.Filter(ctx, nil, eps[1:2]))
				}
			}
		})
	}
}

func TestFilter_ContinuationBounds(t *testing.T) {
	ctx := flowcontrol.WithAdmittedDecodeContinuation(t.Context())
	for _, tc := range []struct {
		name                                        string
		mode                                        concurrencyMode
		capacity, limit, requests, tokens, incoming int64
		want                                        int
	}{
		{"zero", modeRequests, 0, 0, 0, 0, 0, 0},
		{"zero_plus", modeRequests, 0, 2, 0, 0, 0, 0},
		{"negcap", modeRequests, -1, 2, 0, 0, 0, 0},
		{"zero_nil", modeRequests, 0, -1, 0, 0, 0, 0},
		{"nil", modeRequests, 8, -1, 8, 0, 0, 0},
		{"hybrid", modeHybrid, 8, 2, 8, 99, 2, 0},
		{"hybrid_exact", modeHybrid, 8, 2, 8, 98, 2, 1},
		{"tokens", modeTokens, 8, -1, 8, 99, 2, 0},
		{"nil_hybrid", modeHybrid, 8, -1, 8, 98, 2, 0},
		{"max", modeRequests, 8, math.MaxInt32, math.MaxInt64, 0, 0, 1},
		{"max_hybrid", modeHybrid, 8, 2, math.MaxInt64, 50, 2, 1},
		{"wrap", modeHybrid, 8, 2, 8, 99, math.MaxInt64, 0},
		{"wrap_nil", modeTokens, 8, -1, 0, 99, math.MaxInt64, 0},
		{"neg_input", modeHybrid, 8, 2, 8, 100, -1, 0},
		{"normal", modeRequests, 8, 0, 8, 0, 0, 1},
		{"idle_oversized", modeTokens, 8, -1, 0, 0, math.MaxInt64, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			reg := newLocalRegistry()
			ep := newStubSchedulingEndpoint(reg, "x")
			ep.engineCapacity = &attrenginecapacity.EngineCapacity{MaxNumSeqs: &tc.capacity}
			ep.incomingTokens = tc.incoming
			reg.update(fullEndpointName("x"), func(l *attrconcurrency.InFlightLoad) {
				l.Requests, l.Tokens = tc.requests, tc.tokens
			})
			d := newDetector("test", config{mode: tc.mode, maxConcurrency: 8, maxTokenConcurrency: 100, failClosed: true}, logr.Discard())
			if tc.limit >= 0 {
				require.NoError(t, d.SetRunAheadLimit(flowcontrol.SaturationStageDecode, tc.limit))
			}
			req, _ := d.requestCapacityFor(ep.GetMetadata(), ep, 1, false)
			require.Equal(t, tc.capacity, req)
			eps := []fwksched.Endpoint{nil, ep}
			require.Len(t, d.Filter(ctx, nil, eps), tc.want)
			if tc.mode == modeTokens {
				require.Len(t, d.Filter(t.Context(), nil, eps), tc.want)
			}
		})
	}
}

func TestFilter_ContinuationEngineLimitWarning(t *testing.T) {
	t.Parallel()

	t.Run("run_ahead_2_exceeds_8_plus_0", func(t *testing.T) {
		t.Parallel()
		capacity, queue, failOpen, headroom := int64(8), int64(0), false, 0.0
		d, warnings := engineLimitDetector(t, &apiConfig{MaxConcurrency: &capacity, FailOpen: &failOpen, Headroom: &headroom})
		require.NoError(t, d.SetRunAheadLimit(flowcontrol.SaturationStageDecode, 2))
		reg := newLocalRegistry()
		ep := newStubSchedulingEndpoint(reg, "x")
		ep.engineCapacity = &attrenginecapacity.EngineCapacity{MaxNumSeqs: &capacity, MaxQueuedRequests: &queue}
		reg.update(fullEndpointName("x"), func(l *attrconcurrency.InFlightLoad) { l.Requests = 8 })
		eps := []fwksched.Endpoint{ep}

		require.Empty(t, d.Filter(t.Context(), nil, eps))
		require.Empty(t, warnings())
		require.Len(t, d.Filter(flowcontrol.WithAdmittedDecodeContinuation(t.Context()), nil, eps), 1)
		require.Equal(t, []string{"default/x 10 8+0"}, warnings())
		require.Len(t, d.Filter(flowcontrol.WithAdmittedDecodeContinuation(t.Context()), nil, eps), 1)
		require.Equal(t, []string{"default/x 10 8+0"}, warnings())
	})

	t.Run("run_ahead_0_post_load_exceeds_8_plus_0", func(t *testing.T) {
		t.Parallel()
		capacity, queue, failOpen, headroom := int64(8), int64(0), false, 0.0
		d, warnings := engineLimitDetector(t, &apiConfig{MaxConcurrency: &capacity, FailOpen: &failOpen, Headroom: &headroom})
		require.NoError(t, d.SetRunAheadLimit(flowcontrol.SaturationStageDecode, 0))
		reg := newLocalRegistry()
		ep := newStubSchedulingEndpoint(reg, "x")
		ep.engineCapacity = &attrenginecapacity.EngineCapacity{MaxNumSeqs: &capacity, MaxQueuedRequests: &queue}
		reg.update(fullEndpointName("x"), func(l *attrconcurrency.InFlightLoad) { l.Requests = 8 })
		eps := []fwksched.Endpoint{ep}

		require.Empty(t, d.Filter(t.Context(), nil, eps))
		require.Empty(t, warnings())
		require.Len(t, d.Filter(flowcontrol.WithAdmittedDecodeContinuation(t.Context()), nil, eps), 1)
		require.Equal(t, []string{"default/x 9 8+0"}, warnings())
		require.Len(t, d.Filter(flowcontrol.WithAdmittedDecodeContinuation(t.Context()), nil, eps), 1)
		require.Equal(t, []string{"default/x 9 8+0"}, warnings())
	})

	t.Run("engine_accepts_allowance_then_post_load_exceeds", func(t *testing.T) {
		t.Parallel()
		capacity, queue, failOpen, headroom := int64(8), int64(2), false, 0.0
		d, warnings := engineLimitDetector(t, &apiConfig{MaxConcurrency: &capacity, FailOpen: &failOpen, Headroom: &headroom})
		require.NoError(t, d.SetRunAheadLimit(flowcontrol.SaturationStageDecode, 2))
		reg := newLocalRegistry()
		ep := newStubSchedulingEndpoint(reg, "x")
		ep.engineCapacity = &attrenginecapacity.EngineCapacity{MaxNumSeqs: &capacity, MaxQueuedRequests: &queue}
		reg.update(fullEndpointName("x"), func(l *attrconcurrency.InFlightLoad) { l.Requests = 8 })
		eps := []fwksched.Endpoint{ep}

		require.Empty(t, d.Filter(t.Context(), nil, eps))
		require.Len(t, d.Filter(flowcontrol.WithAdmittedDecodeContinuation(t.Context()), nil, eps), 1)
		require.Empty(t, warnings())

		reg.update(fullEndpointName("x"), func(l *attrconcurrency.InFlightLoad) { l.Requests = 10 })
		require.Len(t, d.Filter(flowcontrol.WithAdmittedDecodeContinuation(t.Context()), nil, eps), 1)
		require.Equal(t, []string{"default/x 11 8+2"}, warnings())
	})

	t.Run("vetoed_endpoint_does_not_warn", func(t *testing.T) {
		t.Parallel()
		capacity, queue, tokCap, failOpen, headroom := int64(8), int64(0), int64(100), false, 0.0
		mode := modeHybrid
		d, warnings := engineLimitDetector(t, &apiConfig{
			ConcurrencyMode:     &mode,
			MaxConcurrency:      &capacity,
			MaxTokenConcurrency: &tokCap,
			FailOpen:            &failOpen,
			Headroom:            &headroom,
		})
		require.NoError(t, d.SetRunAheadLimit(flowcontrol.SaturationStageDecode, 2))
		reg := newLocalRegistry()
		ep := newStubSchedulingEndpoint(reg, "x")
		ep.engineCapacity = &attrenginecapacity.EngineCapacity{MaxNumSeqs: &capacity, MaxQueuedRequests: &queue}
		ep.incomingTokens = 2
		reg.update(fullEndpointName("x"), func(l *attrconcurrency.InFlightLoad) {
			l.Requests = 8
			l.Tokens = 99
		})
		require.Empty(t, d.Filter(flowcontrol.WithAdmittedDecodeContinuation(t.Context()), nil, []fwksched.Endpoint{ep}))
		require.Empty(t, warnings())

		zero := int64(0)
		dZero, zeroWarnings := engineLimitDetector(t, &apiConfig{FailOpen: &failOpen, Headroom: &headroom})
		require.NoError(t, dZero.SetRunAheadLimit(flowcontrol.SaturationStageDecode, 2))
		zeroReg := newLocalRegistry()
		zeroEP := newStubSchedulingEndpoint(zeroReg, "x")
		zeroEP.engineCapacity = &attrenginecapacity.EngineCapacity{MaxNumSeqs: &zero, MaxQueuedRequests: &zero}
		require.Empty(t, dZero.Filter(flowcontrol.WithAdmittedDecodeContinuation(t.Context()), nil, []fwksched.Endpoint{zeroEP}))
		require.Empty(t, zeroWarnings())
	})

	t.Run("concurrent_single_emission", func(t *testing.T) {
		t.Parallel()
		capacity, queue, failOpen, headroom := int64(8), int64(0), false, 0.0
		d, warnings := engineLimitDetector(t, &apiConfig{MaxConcurrency: &capacity, FailOpen: &failOpen, Headroom: &headroom})
		require.NoError(t, d.SetRunAheadLimit(flowcontrol.SaturationStageDecode, 2))
		reg := newLocalRegistry()
		ep := newStubSchedulingEndpoint(reg, "x")
		ep.engineCapacity = &attrenginecapacity.EngineCapacity{MaxNumSeqs: &capacity, MaxQueuedRequests: &queue}
		reg.update(fullEndpointName("x"), func(l *attrconcurrency.InFlightLoad) { l.Requests = 8 })
		eps := []fwksched.Endpoint{ep}
		satEps := []datalayer.Endpoint{newFakeEndpoint(reg, "x")}
		contCtx := flowcontrol.WithAdmittedDecodeContinuation(t.Context())
		decodeCtx := flowcontrol.WithSaturationStage(t.Context(), flowcontrol.SaturationStageDecode)

		start := make(chan struct{})
		done := make(chan struct{})
		var filterWG, satWG sync.WaitGroup
		var mismatches atomic.Int32
		for range 16 {
			filterWG.Go(func() {
				<-start
				if len(d.Filter(contCtx, nil, eps)) != 1 {
					mismatches.Add(1)
				}
			})
		}
		satWG.Go(func() {
			<-start
			for {
				_ = d.Saturation(decodeCtx, satEps)
				d.AcquireHold("hold", flowcontrol.SaturationStageDecode)
				d.ReleaseHold("hold", flowcontrol.SaturationStageDecode)
				select {
				case <-done:
					return
				default:
				}
			}
		})
		close(start)
		filterWG.Wait()
		close(done)
		satWG.Wait()

		require.Zero(t, mismatches.Load())
		require.Equal(t, []string{"default/x 10 8+0"}, warnings())
	})
}

func TestFilter_DynamicBudgetZeroCapacity(t *testing.T) {
	t.Parallel()

	t.Run("zero_engine_local_load_1", func(t *testing.T) {
		t.Parallel()
		zero := int64(0)
		reg := newLocalRegistry()
		d := newBudgetDetector(t, config{mode: modeRequests, dynamicBudget: true, budgetOversubscription: 1, failClosed: true, maxConcurrency: 100}, &fakeReplicaCounter{count: 2, ok: true}, fakeLocalLoad{fullEndpointName("x"): 1})
		ep := newStubSchedulingEndpoint(reg, "x")
		ep.engineCapacity = &attrenginecapacity.EngineCapacity{MaxNumSeqs: &zero, MaxQueuedRequests: &zero}
		live := newFakeEndpoint(reg, "x").(*liveEndpoint)
		live.engineCapacity = ep.engineCapacity
		eps := []fwksched.Endpoint{ep}
		ctx := flowcontrol.WithSaturationStage(t.Context(), flowcontrol.SaturationStageDecode)
		require.NoError(t, d.SetRunAheadLimit(flowcontrol.SaturationStageDecode, 2))

		require.InDelta(t, 1.0, d.Saturation(ctx, []datalayer.Endpoint{live}), 1e-9)
		require.Empty(t, d.Filter(ctx, nil, eps))
		require.Empty(t, d.Filter(flowcontrol.WithAdmittedDecodeContinuation(ctx), nil, eps))
	})

	t.Run("zero_engine_local_load_0", func(t *testing.T) {
		t.Parallel()
		zero := int64(0)
		reg := newLocalRegistry()
		d := newBudgetDetector(t, config{mode: modeRequests, dynamicBudget: true, budgetOversubscription: 1, failClosed: true, maxConcurrency: 100}, &fakeReplicaCounter{count: 2, ok: true}, fakeLocalLoad{fullEndpointName("x"): 0})
		ep := newStubSchedulingEndpoint(reg, "x")
		ep.engineCapacity = &attrenginecapacity.EngineCapacity{MaxNumSeqs: &zero, MaxQueuedRequests: &zero}
		live := newFakeEndpoint(reg, "x").(*liveEndpoint)
		live.engineCapacity = ep.engineCapacity
		eps := []fwksched.Endpoint{ep}
		ctx := flowcontrol.WithSaturationStage(t.Context(), flowcontrol.SaturationStageDecode)
		require.NoError(t, d.SetRunAheadLimit(flowcontrol.SaturationStageDecode, 2))

		require.InDelta(t, 1.0, d.Saturation(ctx, []datalayer.Endpoint{live}), 1e-9)
		require.Empty(t, d.Filter(ctx, nil, eps))
		require.Empty(t, d.Filter(flowcontrol.WithAdmittedDecodeContinuation(ctx), nil, eps))
	})

	t.Run("positive_engine_1_keeps_share_floor", func(t *testing.T) {
		t.Parallel()
		one, zero := int64(1), int64(0)
		reg := newLocalRegistry()
		ep := newStubSchedulingEndpoint(reg, "x")
		ep.engineCapacity = &attrenginecapacity.EngineCapacity{MaxNumSeqs: &one, MaxQueuedRequests: &zero}
		live := newFakeEndpoint(reg, "x").(*liveEndpoint)
		live.engineCapacity = ep.engineCapacity
		eps := []fwksched.Endpoint{ep}
		ctx := flowcontrol.WithSaturationStage(t.Context(), flowcontrol.SaturationStageDecode)

		dIdle := newBudgetDetector(t, config{mode: modeRequests, dynamicBudget: true, budgetOversubscription: 1, failClosed: true, maxConcurrency: 100}, &fakeReplicaCounter{count: 2, ok: true}, fakeLocalLoad{fullEndpointName("x"): 0})
		require.NoError(t, dIdle.SetRunAheadLimit(flowcontrol.SaturationStageDecode, 2))
		require.Zero(t, dIdle.Saturation(ctx, []datalayer.Endpoint{live}))
		require.Len(t, dIdle.Filter(ctx, nil, eps), 1)

		dBusy := newBudgetDetector(t, config{mode: modeRequests, dynamicBudget: true, budgetOversubscription: 1, failClosed: true, maxConcurrency: 100}, &fakeReplicaCounter{count: 2, ok: true}, fakeLocalLoad{fullEndpointName("x"): 1})
		require.NoError(t, dBusy.SetRunAheadLimit(flowcontrol.SaturationStageDecode, 2))
		require.InDelta(t, 0.5, dBusy.Saturation(ctx, []datalayer.Endpoint{live}), 1e-9)
		require.Empty(t, dBusy.Filter(ctx, nil, eps))
		require.Len(t, dBusy.Filter(flowcontrol.WithAdmittedDecodeContinuation(ctx), nil, eps), 1)
	})
}
