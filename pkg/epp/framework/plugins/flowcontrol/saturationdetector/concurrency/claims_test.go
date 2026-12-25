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
	"testing"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
)

const (
	prefillStage = flowcontrol.SaturationStagePrefill
	decodeStage  = flowcontrol.SaturationStageDecode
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
		require.Equal(t, prefill, requestsOn(t, d, prefillStage), "prefill")
		require.Equal(t, decode, requestsOn(t, d, decodeStage), "decode")
		require.Equal(t, unsplit, requestsOn(t, d, ""), "not split by stage")
	}

	require.False(t, d.AcquireHold("", decodeStage))
	require.True(t, d.ReserveDispatch("r1"))
	requireCounts(1, 1, 1)
	require.True(t, d.AcquireHold("r1", decodeStage))
	require.False(t, d.AcquireHold("r1", decodeStage))
	requireCounts(1, 1, 1)
	require.True(t, d.ReleaseDispatch("r1"))
	requireCounts(0, 1, 1)

	require.True(t, d.AcquireHold("r2", decodeStage))
	require.True(t, d.ReserveDispatch("r2"))
	requireCounts(1, 2, 2)
	require.True(t, d.ReleaseHold("r2", decodeStage))
	requireCounts(1, 2, 2)
	require.True(t, d.ReleaseDispatch("r2"))
	requireCounts(0, 1, 1)

	require.False(t, d.ReleaseHold("r1", prefillStage))
	require.True(t, d.ReleaseHold("r1", decodeStage))
	require.False(t, d.ReleaseHold("r1", decodeStage))
	requireCounts(0, 0, 0)
	require.True(t, d.AcquireHold("r1", decodeStage), "a released stage can be held again")
	requireCounts(0, 1, 1)
	require.True(t, d.ReleaseHold("r1", decodeStage))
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
			require.NoError(t, d.SetRunAheadLimit(decodeStage, tc.limit))
			reg := newLocalRegistry()
			endpoints := []datalayer.Endpoint{newFakeEndpoint(reg, "a"), newFakeEndpoint(reg, "b")}
			driveLoad(t.Context(), reg, d, "a", int(tc.load))
			driveLoad(t.Context(), reg, d, "b", int(tc.load))
			for i := range tc.holds {
				require.True(t, d.AcquireHold(string(rune('a'+i)), decodeStage))
			}

			decode := flowcontrol.WithSaturationStage(t.Context(), decodeStage)
			require.InDelta(t, tc.want, d.Saturation(decode, endpoints), 1e-9)
			prefill := flowcontrol.WithSaturationStage(t.Context(), prefillStage)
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
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			d := newDetector(t.Name(), config{mode: tc.mode, maxConcurrency: 8, maxTokenConcurrency: 100}, logr.Discard())
			require.NoError(t, d.SetRunAheadLimit(decodeStage, tc.limit))
			reg := newLocalRegistry()
			endpoints := []datalayer.Endpoint{newFakeEndpoint(reg, "a")}
			driveLoad(t.Context(), reg, d, "a", tc.load)
			for i := range tc.reservations {
				require.True(t, d.ReserveDispatch(string(rune('A'+i))))
			}
			for i := range tc.holds {
				require.True(t, d.AcquireHold(string(rune('a'+i)), decodeStage))
			}

			decode := flowcontrol.WithSaturationStage(t.Context(), decodeStage)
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
			require.NoError(t, d.SetRunAheadLimit(decodeStage, tc.limit))
			ctx := flowcontrol.WithSaturationStage(t.Context(), decodeStage)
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
			require.Error(t, d.SetRunAheadLimit(decodeStage, tc.limit))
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
