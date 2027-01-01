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
	"encoding/json"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	attrlatency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/latency"
	sourcenotifications "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/notifications"
)

// newDataEndpoint builds a datalayer endpoint, as the lifecycle source delivers.
func newDataEndpoint() fwkdl.Endpoint {
	return fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID: types.NamespacedName{Name: "a", Namespace: "default"},
	}, nil)
}

func newObserver(t testing.TB) *Observer {
	t.Helper()
	return newObserverWithConfig(t, DefaultConfig)
}

func newObserverWithConfig(t testing.TB, cfg Config) *Observer {
	t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	observer, err := NewObserver(ctx, "ttft-observer", cfg)
	require.NoError(t, err)
	return observer
}

// recordingRegistrar captures what RegisterDependencies asked for.
type recordingRegistrar struct {
	registrations []fwkdl.PendingRegistration
}

func (r *recordingRegistrar) Register(reg fwkdl.PendingRegistration) error {
	r.registrations = append(r.registrations, reg)
	return nil
}

func TestLatencyObserverFactory(t *testing.T) {
	handle := fwkplugin.NewEppHandle(context.Background(), nil)

	t.Run("defaults", func(t *testing.T) {
		plugin, err := LatencyObserverFactory("observer", nil, handle)
		require.NoError(t, err)
		p, ok := plugin.(*Observer)
		require.True(t, ok)

		assert.Equal(t, LatencyObserverProducerType, p.TypedName().Type)
		assert.Equal(t, "observer", p.TypedName().Name)
		assert.NotNil(t, p.PluginState)
		// Both published keys carry this instance's name, so two observers do not
		// collide on the same endpoint.
		assert.Contains(t, p.percentilesByRequestsDataKey.String(), "observer")
		assert.Contains(t, p.percentilesByTokensDataKey.String(), "observer")
	})

	t.Run("selects_a_named_in_flight_producer", func(t *testing.T) {
		params := json.NewDecoder(strings.NewReader(`{"inFlightLoadProducerName":"load-b"}`))
		plugin, err := LatencyObserverFactory("observer", params, handle)
		require.NoError(t, err)
		assert.Contains(t, plugin.(*Observer).inFlightLoadDataKey.String(), "load-b")
	})

	t.Run("rejects_malformed_parameters", func(t *testing.T) {
		params := json.NewDecoder(strings.NewReader(`{"inFlightLoadProducerName":5}`))
		_, err := LatencyObserverFactory("observer", params, handle)
		require.Error(t, err)
	})

	t.Run("rejects_an_invalid_window_configuration", func(t *testing.T) {
		params := json.NewDecoder(strings.NewReader(`{"relativeAccuracy":2}`))
		_, err := LatencyObserverFactory("observer", params, handle)
		require.Error(t, err)
	})

	t.Run("requires_a_handle", func(t *testing.T) {
		_, err := LatencyObserverFactory("observer", nil, nil)
		require.Error(t, err)
	})
}

func TestRegisterDependencies(t *testing.T) {
	p := newObserver(t)
	registrar := &recordingRegistrar{}

	require.NoError(t, p.RegisterDependencies(registrar))
	require.Len(t, registrar.registrations, 1)

	reg := registrar.registrations[0]
	assert.Equal(t, sourcenotifications.EndpointNotificationSourceType, reg.SourceType)
	assert.Equal(t, p.TypedName(), reg.Owner)
	assert.Same(t, p, reg.Extractor, "the observer registers itself as the extractor")
	assert.NotNil(t, reg.DefaultSource, "the source must be auto-created when absent")
}

func TestProduces(t *testing.T) {
	p := newObserver(t)

	produced := p.Produces()
	assert.Contains(t, produced, p.percentilesByRequestsDataKey)
	assert.Contains(t, produced, p.percentilesByTokensDataKey)
	assert.Contains(t, produced, p.tpotPercentilesByRequestsDataKey)
	assert.Contains(t, produced, p.tpotPercentilesByTokensDataKey)
	assert.IsType(t, attrlatency.LoadBuckets{}, produced[p.percentilesByRequestsDataKey])
}

func TestExtractEndpointLifecycle(t *testing.T) {
	ctx := context.Background()

	t.Run("add_attaches_both_attributes_each_reading_cold_until_a_snapshot_exists", func(t *testing.T) {
		p := newObserver(t)
		endpoint := newDataEndpoint()

		require.NoError(t, p.Extract(ctx, fwkdl.EndpointEvent{
			Type: fwkdl.EventAddOrUpdate, Endpoint: endpoint,
		}))

		_, ok := endpoint.GetAttributes().Get(p.percentilesByRequestsDataKey)
		assert.False(t, ok, "an endpoint with no snapshot must read as cold")
		_, ok = endpoint.GetAttributes().Get(p.percentilesByTokensDataKey)
		assert.False(t, ok, "an endpoint with no snapshot must read as cold")
		_, ok = endpoint.GetAttributes().Get(p.tpotPercentilesByRequestsDataKey)
		assert.False(t, ok, "an endpoint with no TPOT snapshot must read as cold")
		_, ok = endpoint.GetAttributes().Get(p.tpotPercentilesByTokensDataKey)
		assert.False(t, ok, "an endpoint with no TPOT snapshot must read as cold")

		// Publishing makes all four closures resolve, with no further write to the
		// attribute map.
		state := p.stateFor("default/a")
		state.publishedByRequests.Store(&attrlatency.LoadBuckets{Axis: attrlatency.LoadAxisRequests, TotalRequests: 50})
		state.publishedByTokens.Store(&attrlatency.LoadBuckets{Axis: attrlatency.LoadAxisTokens, TotalRequests: 50})
		state.tpotPublishedByRequests.Store(&attrlatency.LoadBuckets{Axis: attrlatency.LoadAxisRequests, TotalRequests: 50})
		state.tpotPublishedByTokens.Store(&attrlatency.LoadBuckets{Axis: attrlatency.LoadAxisTokens, TotalRequests: 50})

		raw, ok := endpoint.GetAttributes().Get(p.percentilesByRequestsDataKey)
		require.True(t, ok)
		require.NotNil(t, raw)
		assert.Equal(t, attrlatency.LoadAxisRequests, raw.(*attrlatency.LoadBuckets).Axis)

		raw, ok = endpoint.GetAttributes().Get(p.percentilesByTokensDataKey)
		require.True(t, ok)
		require.NotNil(t, raw)
		assert.Equal(t, attrlatency.LoadAxisTokens, raw.(*attrlatency.LoadBuckets).Axis)

		raw, ok = endpoint.GetAttributes().Get(p.tpotPercentilesByRequestsDataKey)
		require.True(t, ok)
		require.NotNil(t, raw)
		assert.Equal(t, attrlatency.LoadAxisRequests, raw.(*attrlatency.LoadBuckets).Axis)

		raw, ok = endpoint.GetAttributes().Get(p.tpotPercentilesByTokensDataKey)
		require.True(t, ok)
		require.NotNil(t, raw)
		assert.Equal(t, attrlatency.LoadAxisTokens, raw.(*attrlatency.LoadBuckets).Axis)
	})

	t.Run("delete_drops_the_endpoint_s_state", func(t *testing.T) {
		p := newObserver(t)
		endpoint := newDataEndpoint()
		require.NoError(t, p.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: endpoint}))
		p.record(context.Background(), "default/a", 0.5, loadAtDispatch{requests: 3})
		require.Len(t, p.snapshotDebugState().Endpoints, 1)

		require.NoError(t, p.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: endpoint}))
		assert.Empty(t, p.snapshotDebugState().Endpoints)
	})

	t.Run("tolerates_events_without_an_endpoint", func(t *testing.T) {
		p := newObserver(t)
		require.NoError(t, p.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate}))
		require.NoError(t, p.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventDelete}))
	})
}

// Concurrent callers must share one state instance and lose no observations.
// Run under -race to also catch unsynchronised access.
func TestConcurrentRecording(t *testing.T) {
	p := newObserver(t)

	const goroutines, perGoroutine = 16, 50
	var wg sync.WaitGroup
	seen := make([]*endpointState, goroutines)
	for i := range goroutines {
		wg.Add(1)
		go func() {
			defer wg.Done()
			seen[i] = p.stateFor("default/a")
			for range perGoroutine {
				p.record(context.Background(), "default/a", 0.5, loadAtDispatch{requests: 3, tokens: 100})
			}
		}()
	}
	wg.Wait()

	for i := 1; i < goroutines; i++ {
		assert.Same(t, seen[0], seen[i], "every caller must get the same state instance")
	}
	state := p.stateFor("default/a")
	state.mu.Lock()
	defer state.mu.Unlock()
	assert.Equal(t, int64(goroutines*perGoroutine), state.observations)
	// One observation enters both windows.
	assert.InDelta(t, float64(goroutines*perGoroutine), state.byRequests.mass(), 1e-6)
	assert.InDelta(t, float64(goroutines*perGoroutine), state.byTokens.mass(), 1e-6)
}

func TestDumpState(t *testing.T) {
	p := newObserverWithConfig(t, flushConfig())
	p.stateFor("default/busy")
	p.stateFor("default/quiet")
	for range 6 {
		p.record(context.Background(), "default/busy", 0.5, loadAtDispatch{requests: 3, tokens: 2048})
	}
	p.record(context.Background(), "default/busy", 0.6, loadAtDispatch{requests: 3, tokens: 2048})
	for range 2 {
		p.recordTpot(context.Background(), "default/busy", 0.05, loadAtDispatch{requests: 3, tokens: 2048})
	}
	p.record(context.Background(), "default/quiet", 0.2, loadAtDispatch{requests: 0})
	p.publish(context.Background(), "default/busy", p.stateFor("default/busy"), time.Now())

	raw, err := p.DumpState()
	require.NoError(t, err)

	var dump observerDebugState
	require.NoError(t, json.Unmarshal(raw, &dump))

	assert.Equal(t, 2, dump.TotalEndpoints)
	assert.False(t, dump.Truncated)
	require.Len(t, dump.Endpoints, 2)

	// Sorted by observation count, busiest first.
	assert.Equal(t, "default/busy", dump.Endpoints[0].Endpoint)
	assert.Equal(t, int64(7), dump.Endpoints[0].Observations)
	assert.InDelta(t, 0.6, dump.Endpoints[0].LastTTFTSeconds, 1e-9)
	assert.Equal(t, int64(3), dump.Endpoints[0].LastInflightRequests)
	assert.Equal(t, int64(2048), dump.Endpoints[0].LastInflightTokens)
	assert.Equal(t, 1, dump.Endpoints[0].RequestBuckets)
	assert.Equal(t, 1, dump.Endpoints[0].TokenBuckets)
	assert.Equal(t, int64(2), dump.Endpoints[0].TPOTObservations)
	assert.InDelta(t, 0.05, dump.Endpoints[0].LastTPOTSeconds, 1e-9)
	assert.Equal(t, 1, dump.Endpoints[0].TPOTRequestBuckets)
	assert.Equal(t, 1, dump.Endpoints[0].TPOTTokenBuckets)

	assert.Equal(t, "default/quiet", dump.Endpoints[1].Endpoint)
	assert.Equal(t, int64(1), dump.Endpoints[1].Observations)
}

// BenchmarkRecord measures the per-request observer cost: one TTFT observation
// into both load windows.
func BenchmarkRecord(b *testing.B) {
	ctx := context.Background()
	p := newObserver(b)
	p.stateFor("default/a")
	load := loadAtDispatch{requests: 3, tokens: 2048}
	b.ResetTimer()
	for b.Loop() {
		p.record(ctx, "default/a", 0.25, load)
	}
}

// TestConcurrentRecordAndDump runs the two paths that touch an endpoint's
// buckets from different goroutines: the observation write and the debug dump.
// Run under -race; the earlier version read the window mass after releasing the
// endpoint lock.
func TestConcurrentRecordAndDump(t *testing.T) {
	p := newObserver(t)
	p.stateFor("default/a")

	var wg sync.WaitGroup
	for range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range 100 {
				p.record(context.Background(), "default/a", 0.4, loadAtDispatch{requests: 1, tokens: 100})
				p.recordTpot(context.Background(), "default/a", 0.02, loadAtDispatch{requests: 1, tokens: 100})
				if _, err := p.DumpState(); err != nil {
					t.Errorf("DumpState: %v", err)
				}
			}
		}()
	}
	wg.Wait()
}

// BenchmarkRecordTpot measures the per-request TPOT observation cost at end of
// stream: one observation into both TPOT load windows.
func BenchmarkRecordTpot(b *testing.B) {
	ctx := context.Background()
	p := newObserver(b)
	p.stateFor("default/a")
	load := loadAtDispatch{requests: 3, tokens: 2048}
	b.ResetTimer()
	for b.Loop() {
		p.recordTpot(ctx, "default/a", 0.02, load)
	}
}
