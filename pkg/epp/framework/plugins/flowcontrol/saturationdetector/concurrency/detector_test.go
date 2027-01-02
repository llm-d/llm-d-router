/*
Copyright 2025 The Kubernetes Authors.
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
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/go-logr/logr/funcr"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/utils/ptr"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrenginecapacity "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/enginecapacity"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/inflightload"
	eppmetrics "github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

const cleanEndpoint = "clean-endpoint"

// localRegistry is a thread-safe storage for simulated endpoint load.
type localRegistry struct {
	mu     sync.RWMutex
	counts map[string]*attrconcurrency.InFlightLoad
}

func newLocalRegistry() *localRegistry {
	return &localRegistry{
		counts: make(map[string]*attrconcurrency.InFlightLoad),
	}
}

func (r *localRegistry) get(id string) *attrconcurrency.InFlightLoad {
	r.mu.RLock()
	defer r.mu.RUnlock()
	if load, ok := r.counts[id]; ok {
		return load.Clone().(*attrconcurrency.InFlightLoad)
	}
	return &attrconcurrency.InFlightLoad{}
}

func (r *localRegistry) update(id string, fn func(*attrconcurrency.InFlightLoad)) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if _, ok := r.counts[id]; !ok {
		r.counts[id] = &attrconcurrency.InFlightLoad{}
	}
	fn(r.counts[id])
}

func (r *localRegistry) delete(id string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	delete(r.counts, id)
}

// TestConcurrencyDetectorFactory validates the initialization of the concurrency detector plugin.
func TestConcurrencyDetectorFactory(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name       string
		configJSON []byte
		wantError  bool
	}{
		{
			name:       "valid configuration",
			configJSON: []byte(`{"maxConcurrency": 50, "headroom": 0.2}`),
			wantError:  false,
		},
		{
			name:       "invalid schema",
			configJSON: []byte(`{"maxConcurrency": "invalid_type"}`),
			wantError:  true,
		},
		{
			name:       "empty config applies defaults",
			configJSON: []byte(`{}`),
			wantError:  false,
		},
		{
			name:       "invalid max concurrency",
			configJSON: []byte(`{"maxConcurrency": 0}`),
			wantError:  true,
		},
		{
			name:       "invalid max token concurrency",
			configJSON: []byte(`{"maxTokenConcurrency": 0}`),
			wantError:  true,
		},
		{
			name:       "invalid headroom",
			configJSON: []byte(`{"headroom": -0.5}`),
			wantError:  true,
		},
		{
			name:       "valid hybrid mode",
			configJSON: []byte(`{"concurrencyMode": "hybrid", "maxConcurrency": 10, "maxTokenConcurrency": 100}`),
			wantError:  false,
		},
		{
			name:       "invalid mode",
			configJSON: []byte(`{"concurrencyMode": "magic"}`),
			wantError:  true,
		},
		{
			name:       "high headroom warning",
			configJSON: []byte(`{"headroom": 2.0}`),
			wantError:  false,
		},
		{
			name:       "valid dynamic budget",
			configJSON: []byte(`{"dynamicBudget": true, "budgetOversubscription": 1.2, "expectedReplicas": 2}`),
			wantError:  false,
		},
		{
			name:       "invalid budget oversubscription",
			configJSON: []byte(`{"budgetOversubscription": 0}`),
			wantError:  true,
		},
		{
			name:       "invalid expected replicas",
			configJSON: []byte(`{"expectedReplicas": -1}`),
			wantError:  true,
		},
		{
			name:       "dynamic budget rejected in tokens mode",
			configJSON: []byte(`{"concurrencyMode": "tokens", "dynamicBudget": true}`),
			wantError:  true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			plugin, err := ConcurrencyDetectorFactory("test-concurrency-detector",
				fwkplugin.StrictDecoder(tc.configJSON), fwkplugin.NewEppHandle(t.Context(), func() []types.NamespacedName { return nil }))
			if tc.wantError {
				require.Error(t, err, "Expected initialization to fail on invalid configuration")
				require.Nil(t, plugin, "Plugin must be nil when initialization fails")
			} else {
				require.NoError(t, err, "Expected initialization to succeed with valid configuration")
				require.NotNil(t, plugin, "Plugin must not be nil on success")
			}
		})
	}
}

// TestDetector_Configuration evaluates the internal mechanics of the configuration parameters.
func TestDetector_Configuration(t *testing.T) {
	t.Parallel()

	tc := struct {
		config                 config
		effectiveMax           int64
		effectiveHeadroomBurst int64
	}{
		config: config{
			mode:           modeRequests,
			maxConcurrency: 50,
			headroom:       0.2, // 20% burst
		},
		effectiveMax:           50,
		effectiveHeadroomBurst: 60, // 50 * 1.2 = 60
	}

	t.Run("verify max concurrency saturation gradient", func(t *testing.T) {
		t.Parallel()
		reg := newLocalRegistry()
		ctx := t.Context()
		detector := newDetector("test-detector", tc.config, logr.Discard())
		endpointName := "test-endpoint"

		driveLoad(ctx, reg, detector, endpointName, int(tc.effectiveMax-1))
		expectedSat := float64(tc.effectiveMax-1) / float64(tc.effectiveMax)
		actualSat := detector.Saturation(ctx, []datalayer.Endpoint{newFakeEndpoint(reg, endpointName)})
		require.InDelta(t, expectedSat, actualSat, 1e-6, "Saturation must linearly reflect partial load")

		driveLoad(ctx, reg, detector, endpointName, 1)
		actualSat = detector.Saturation(ctx, []datalayer.Endpoint{newFakeEndpoint(reg, endpointName)})
		require.InDelta(t, 1.0, actualSat, 1e-6, "Saturation must cap at 1.0 at maxConcurrency limit")
	})

	t.Run("verify headroom filter limits", func(t *testing.T) {
		t.Parallel()
		reg := newLocalRegistry()
		ctx := t.Context()
		detector := newDetector("test-detector", tc.config, logr.Discard())
		endpointName := "test-endpoint"

		driveLoad(ctx, reg, detector, endpointName, int(tc.effectiveHeadroomBurst-1))
		kept := detector.Filter(ctx, nil, []fwksched.Endpoint{newStubSchedulingEndpoint(reg, endpointName)})
		require.Len(t, kept, 1, "Endpoint should be retained when operating below burst capacity")

		driveLoad(ctx, reg, detector, endpointName, 1)

		t.Run("fallback to clean endpoint", func(t *testing.T) {
			kept = detector.Filter(ctx, nil, []fwksched.Endpoint{
				newStubSchedulingEndpoint(reg, endpointName),
				newStubSchedulingEndpoint(reg, cleanEndpoint),
			})
			require.Len(t, kept, 1, "Filter should drop the overloaded endpoint")
			require.Equal(t, cleanEndpoint, kept[0].GetMetadata().ID.Name)
		})

		t.Run("fail open when all endpoints overloaded", func(t *testing.T) {
			kept = detector.Filter(ctx, nil, []fwksched.Endpoint{
				newStubSchedulingEndpoint(reg, endpointName),
			})
			require.Len(t, kept, 1, "Filter should fail open and return all endpoints when all are overloaded")
			require.Equal(t, endpointName, kept[0].GetMetadata().ID.Name)
		})
	})
}

// A headroom that float64 stores inexactly must not lower the burst limit Capacity * (1 + Headroom)
// below its integer value: each endpoint carries one unit less than that limit and must be kept.
func TestDetector_FilterInexactHeadroom(t *testing.T) {
	t.Parallel()

	testCases := []struct {
		name   string
		config config
		load   attrconcurrency.InFlightLoad
	}{
		{
			name:   "requests_100_headroom_0_15",
			config: config{mode: modeRequests, maxConcurrency: 100, headroom: 0.15},
			load:   attrconcurrency.InFlightLoad{Requests: 114},
		},
		{
			name:   "requests_100_headroom_0_13",
			config: config{mode: modeRequests, maxConcurrency: 100, headroom: 0.13},
			load:   attrconcurrency.InFlightLoad{Requests: 112},
		},
		{
			name:   "tokens_1000000_headroom_0_36",
			config: config{mode: modeTokens, maxTokenConcurrency: 1000000, headroom: 0.36},
			load:   attrconcurrency.InFlightLoad{Tokens: 1359999},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			reg := newLocalRegistry()
			detector := newDetector("test-detector", tc.config, logr.Discard())
			endpointName := "inexact-headroom-endpoint"
			reg.update(fullEndpointName(endpointName), func(load *attrconcurrency.InFlightLoad) {
				*load = tc.load
			})

			kept := detector.Filter(t.Context(), nil, []fwksched.Endpoint{
				newStubSchedulingEndpoint(reg, endpointName),
				newStubSchedulingEndpoint(reg, cleanEndpoint),
			})
			require.Len(t, kept, 2, "endpoint below the burst limit should be kept")
		})
	}
}

// An endpoint at the burst limit is filtered, including a limit whose product has a fraction
// (8192 * 1.15 = 9420.8), which rounds down.
func TestDetector_FilterAtHeadroomLimit(t *testing.T) {
	t.Parallel()

	testCases := []struct {
		name   string
		config config
		load   attrconcurrency.InFlightLoad
	}{
		{
			name:   "requests_100_headroom_0_15",
			config: config{mode: modeRequests, maxConcurrency: 100, headroom: 0.15},
			load:   attrconcurrency.InFlightLoad{Requests: 115},
		},
		{
			name:   "requests_8192_headroom_0_15",
			config: config{mode: modeRequests, maxConcurrency: 8192, headroom: 0.15},
			load:   attrconcurrency.InFlightLoad{Requests: 9420},
		},
		{
			name:   "tokens_1999999_headroom_0_001",
			config: config{mode: modeTokens, maxTokenConcurrency: 1999999, headroom: 0.001},
			load:   attrconcurrency.InFlightLoad{Tokens: 2001998},
		},
		{
			name:   "requests_500000001_headroom_0_5",
			config: config{mode: modeRequests, maxConcurrency: 500000001, headroom: 0.5},
			load:   attrconcurrency.InFlightLoad{Requests: 750000001},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			reg := newLocalRegistry()
			detector := newDetector("test-detector", tc.config, logr.Discard())
			endpointName := "at-limit-endpoint"
			reg.update(fullEndpointName(endpointName), func(load *attrconcurrency.InFlightLoad) {
				*load = tc.load
			})

			kept := detector.Filter(t.Context(), nil, []fwksched.Endpoint{
				newStubSchedulingEndpoint(reg, endpointName),
				newStubSchedulingEndpoint(reg, cleanEndpoint),
			})
			require.Len(t, kept, 1, "endpoint at the burst limit should be filtered")
			require.Equal(t, cleanEndpoint, kept[0].GetMetadata().ID.Name)
		})
	}
}

// TestDetector_TypedName verifies that the runtime type identification of the plugin is populated
func TestDetector_TypedName(t *testing.T) {
	t.Parallel()
	plugin, err := ConcurrencyDetectorFactory("test-plugin", fwkplugin.StrictDecoder([]byte(`{}`)), fwkplugin.NewEppHandle(
		t.Context(), func() []types.NamespacedName { return nil }))
	require.NoError(t, err, "Plugin initialization should succeed")
	require.Equal(t, "test-plugin", plugin.TypedName().Name)
	require.Equal(t, "concurrency-detector", plugin.TypedName().Type)
}

// TestDetector_Saturation evaluates the quantitative scaling of the saturation output.
func TestDetector_Saturation(t *testing.T) {
	t.Parallel()

	const maxConcurrency = 10
	config := config{mode: modeRequests, maxConcurrency: maxConcurrency}

	tests := []struct {
		name               string
		endpointLoadSetup  map[string]int // Map of EndpointName -> Request Count
		candidateEndpoints []string
		wantSaturation     float64
	}{
		{
			name:               "empty_candidate_list_fail_closed",
			endpointLoadSetup:  nil,
			candidateEndpoints: []string{},
			wantSaturation:     1.0,
		},
		{
			name:               "single_endpoint_empty",
			endpointLoadSetup:  map[string]int{"endpoint-a": 0},
			candidateEndpoints: []string{"endpoint-a"},
			wantSaturation:     0.0,
		},
		{
			name:               "single_endpoint_half_full",
			endpointLoadSetup:  map[string]int{"endpoint-a": 5},
			candidateEndpoints: []string{"endpoint-a"},
			wantSaturation:     0.5,
		},
		{
			name:               "single_endpoint_full",
			endpointLoadSetup:  map[string]int{"endpoint-a": 10},
			candidateEndpoints: []string{"endpoint-a"},
			wantSaturation:     1.0,
		},
		{
			name:               "multi_endpoint_mixed_load",
			endpointLoadSetup:  map[string]int{"endpoint-a": 10, "endpoint-b": 0},
			candidateEndpoints: []string{"endpoint-a", "endpoint-b"},
			wantSaturation:     0.5,
		},
		{
			name:               "multi_endpoint_overloaded",
			endpointLoadSetup:  map[string]int{"endpoint-a": 15, "endpoint-b": 5},
			candidateEndpoints: []string{"endpoint-a", "endpoint-b"},
			wantSaturation:     1.0,
		},
		{
			name:               "multi_endpoint_very_overloaded",
			endpointLoadSetup:  map[string]int{"endpoint-a": 15, "endpoint-b": 15},
			candidateEndpoints: []string{"endpoint-a", "endpoint-b"},
			wantSaturation:     1.5,
		},
		{
			name:               "unknown_endpoint_assumed_empty",
			endpointLoadSetup:  nil,
			candidateEndpoints: []string{"endpoint-unknown"},
			wantSaturation:     0.0,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			reg := newLocalRegistry()
			ctx := context.Background()
			detector := newDetector("test-detector", config, logr.Discard())

			for endpointName, load := range tc.endpointLoadSetup {
				driveLoad(ctx, reg, detector, endpointName, load)
			}

			candidates := make([]datalayer.Endpoint, 0, len(tc.candidateEndpoints))
			for _, name := range tc.candidateEndpoints {
				candidates = append(candidates, newFakeEndpoint(reg, name))
			}

			got := detector.Saturation(ctx, candidates)
			require.InDelta(t, tc.wantSaturation, got, 1e-6, "Saturation result mismatch")
		})
	}
}

func TestDetector_DispatchReservations(t *testing.T) {
	t.Parallel()

	ctx := context.Background()
	reg := newLocalRegistry()
	endpoint := newFakeEndpoint(reg, "endpoint-a")

	t.Run("request mode counts pending dispatches idempotently", func(t *testing.T) {
		t.Parallel()
		detector := newDetector("test", config{mode: modeRequests, maxConcurrency: 8}, logr.Discard())

		for i := range 6 {
			require.True(t, detector.ReserveDispatch(fmt.Sprintf("req-%d", i)))
		}
		require.False(t, detector.ReserveDispatch("req-0"), "duplicate reservation must be ignored")
		require.InDelta(t, 0.75, detector.Saturation(ctx, []datalayer.Endpoint{endpoint}), 1e-6)

		require.True(t, detector.ReleaseDispatch("req-0"))
		require.False(t, detector.ReleaseDispatch("req-0"), "duplicate release must be ignored")
		require.False(t, detector.ReleaseDispatch("unknown"), "unknown release must be ignored")
		require.InDelta(t, 0.625, detector.Saturation(ctx, []datalayer.Endpoint{endpoint}), 1e-6)
	})

	t.Run("hybrid mode uses pending request saturation as a lower bound", func(t *testing.T) {
		t.Parallel()
		detector := newDetector("test", config{
			mode:                modeHybrid,
			maxConcurrency:      8,
			maxTokenConcurrency: 80_000,
		}, logr.Discard())

		for i := range 6 {
			detector.ReserveDispatch(fmt.Sprintf("hybrid-%d", i))
		}
		require.InDelta(t, 0.75, detector.Saturation(ctx, []datalayer.Endpoint{endpoint}), 1e-6)
	})

	t.Run("token mode is unchanged", func(t *testing.T) {
		t.Parallel()
		detector := newDetector("test", config{
			mode:                modeTokens,
			maxTokenConcurrency: 80_000,
		}, logr.Discard())

		detector.ReserveDispatch("token-only")
		require.InDelta(t, 0.0, detector.Saturation(ctx, []datalayer.Endpoint{endpoint}), 1e-6)
	})
}

type fakePeers struct {
	dispatching uint64
	current     bool
	// reads counts the DispatchingRequests calls.
	reads int
}

func (f *fakePeers) QueuedRequests(int) (uint64, bool) { return 0, f.current }
func (f *fakePeers) DispatchingRequests() (uint64, bool) {
	f.reads++
	return f.dispatching, f.current
}
func (f *fakePeers) SyncInterval() time.Duration { return 20 * time.Millisecond }

var _ flowcontrol.PeerDemand = &fakePeers{}

func newDetectorWithLocalReservations(mode concurrencyMode) *detector {
	d := newDetector("test", config{mode: mode, maxConcurrency: 8, maxTokenConcurrency: 100}, logr.Discard())
	d.ReserveDispatch("local-1")
	d.ReserveDispatch("local-2")
	return d
}

func TestDetector_PeerDispatches(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name      string
		mode      concurrencyMode
		peers     *fakePeers
		want      float64
		wantReads int
	}{
		{name: "peer_dispatches_count_as_pending", mode: modeRequests,
			peers: &fakePeers{dispatching: 3, current: true}, want: 5.0 / 8, wantReads: 1},
		{name: "stale_peer_view_is_ignored", mode: modeRequests,
			peers: &fakePeers{dispatching: 3}, want: 2.0 / 8, wantReads: 1},
		{name: "peer_count_above_capacity_saturates_without_overflowing", mode: modeRequests,
			peers: &fakePeers{dispatching: math.MaxUint64, current: true}, want: 10.0 / 8, wantReads: 1},
		{name: "hybrid_counts_peer_dispatches_in_the_request_ratio", mode: modeHybrid,
			peers: &fakePeers{dispatching: 3, current: true}, want: 5.0 / 8, wantReads: 1},
		{name: "tokens_mode_does_not_read_peer_dispatches", mode: modeTokens,
			peers: &fakePeers{dispatching: 3, current: true}, want: 0},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			endpoint := newFakeEndpoint(newLocalRegistry(), "endpoint-a")
			d := newDetectorWithLocalReservations(tc.mode)
			d.SetPeerDemand(tc.peers)
			require.InDelta(t, tc.want, d.Saturation(context.Background(), []datalayer.Endpoint{endpoint}), 1e-6)
			require.Equal(t, tc.wantReads, tc.peers.reads)
		})
	}
}

func TestDetector_NilPeerViewClearsThePeers(t *testing.T) {
	t.Parallel()
	endpoint := newFakeEndpoint(newLocalRegistry(), "endpoint-a")
	d := newDetectorWithLocalReservations(modeRequests)
	d.SetPeerDemand(&fakePeers{dispatching: 3, current: true})
	d.SetPeerDemand(nil)
	require.InDelta(t, 2.0/8, d.Saturation(context.Background(), []datalayer.Endpoint{endpoint}), 1e-6)
}

func TestDetector_LocalInFlightLoadIgnoresPeerDispatches(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name           string
		producerName   string
		producerParams string
		detectorParams string
		want           float64
	}{
		{name: "synced_producer_counts_peer_dispatches", producerName: "inflight-load-producer",
			producerParams: `{}`, detectorParams: `{"maxConcurrency":8}`, want: 5.0 / 8},
		{name: "local_producer_ignores_peer_dispatches", producerName: "inflight-load-producer",
			producerParams: `{"syncCrossReplicaState":false}`, detectorParams: `{"maxConcurrency":8}`, want: 2.0 / 8},
		{name: "named_local_producer_ignores_peer_dispatches", producerName: "local-load",
			producerParams: `{"syncCrossReplicaState":false}`,
			detectorParams: `{"maxConcurrency":8,"inFlightLoadProducerName":"local-load"}`, want: 2.0 / 8},
		{name: "missing_producer_counts_peer_dispatches", producerName: "local-load",
			producerParams: `{"syncCrossReplicaState":false}`,
			detectorParams: `{"maxConcurrency":8,"inFlightLoadProducerName":"other"}`, want: 5.0 / 8},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			handle := fwkplugin.NewEppHandle(t.Context(), nil, fwkplugin.WithMetricsRecorder(prometheus.NewRegistry()))
			p, err := ConcurrencyDetectorFactory("test", fwkplugin.StrictDecoder([]byte(tc.detectorParams)), handle)
			require.NoError(t, err)
			d := p.(*detector)
			// The runner adds default producers to the handle after it instantiates the detector.
			producer, err := inflightload.InFlightLoadProducerFactory(tc.producerName, fwkplugin.StrictDecoder([]byte(tc.producerParams)), handle)
			require.NoError(t, err)
			handle.AddPlugin(tc.producerName, producer)
			d.ReserveDispatch("local-1")
			d.ReserveDispatch("local-2")
			d.SetPeerDemand(&fakePeers{dispatching: 3, current: true})
			endpoint := newFakeEndpoint(newLocalRegistry(), "endpoint-a")
			require.InDelta(t, tc.want, d.Saturation(context.Background(), []datalayer.Endpoint{endpoint}), 1e-6)
		})
	}
}

// TestDetector_Lifecycle verifies the full state transition cycle.
func TestDetector_Lifecycle(t *testing.T) {
	t.Parallel()

	reg := newLocalRegistry()
	detector := newDetector("test", config{maxConcurrency: 1}, logr.Discard())
	ctx := context.Background()
	endpointName := "lifecycle-endpoint"
	candidates := []datalayer.Endpoint{newFakeEndpoint(reg, endpointName)}

	// 1. Initially Empty
	require.InDelta(t, 0.0, detector.Saturation(ctx, candidates), 1e-6, "expected initially 0.0")

	// 2. Increment (Saturated)
	simulatePreRequest(ctx, reg, nil, makeSchedulingResult(reg, endpointName))
	require.InDelta(t, 1.0, detector.Saturation(ctx, candidates), 1e-6, "expected 1.0 after 1 request")

	// 3. Decrement (Available)
	targetEndpoint := newStubSchedulingEndpoint(reg, endpointName)
	simulateResponseBody(ctx, reg, nil, &fwkrh.Response{EndOfStream: true}, targetEndpoint.metadata)
	require.InDelta(t, 0.0, detector.Saturation(ctx, candidates), 1e-6, "expected 0.0 after completion")

	// 4. Increment again -> Delete -> Verify Reset
	simulatePreRequest(ctx, reg, nil, makeSchedulingResult(reg, endpointName))
	require.InDelta(t, 1.0, detector.Saturation(ctx, candidates), 1e-6, "re-saturation failed")

	simulateDeleteEndpoint(reg, fullEndpointName(endpointName))
	require.InDelta(t, 0.0, detector.Saturation(ctx, candidates), 1e-6, "expected clean state after DeleteEndpoint")
}

// TestDetector_TokenSaturation verifies saturation calculation in token mode.
func TestDetector_TokenSaturation(t *testing.T) {
	t.Parallel()

	const maxTokenConcurrency = 100
	config := config{
		mode:                modeTokens,
		maxTokenConcurrency: maxTokenConcurrency,
	}

	tests := []struct {
		name               string
		requests           []*fwksched.InferenceRequest
		candidateEndpoints []string
		wantSaturation     float64
	}{
		{
			name:               "empty_requests",
			requests:           nil,
			candidateEndpoints: []string{"endpoint-a"},
			wantSaturation:     0.0,
		},
		{
			name: "single_endpoint_partial_tokens",
			requests: []*fwksched.InferenceRequest{
				makeTokenRequest("r1", 1), // 1 input -> 3 total tokens
			},
			candidateEndpoints: []string{"endpoint-a"},
			wantSaturation:     0.03, // 3/100
		},
		{
			name: "single_endpoint_half_full",
			requests: func() []*fwksched.InferenceRequest {
				// 4 input -> 10 total tokens per request * 5 requests = 50 tokens.
				reqs := make([]*fwksched.InferenceRequest, 0, 5)
				for i := range 5 {
					reqs = append(reqs, makeTokenRequest(fmt.Sprintf("r%d", i+1), 4))
				}
				return reqs
			}(),
			candidateEndpoints: []string{"endpoint-a"},
			wantSaturation:     0.5,
		},
		{
			name: "single_endpoint_full",
			requests: func() []*fwksched.InferenceRequest {
				// 4 input -> 10 total tokens per request * 10 requests = 100 tokens.
				reqs := make([]*fwksched.InferenceRequest, 0, 10)
				for i := range 10 {
					reqs = append(reqs, makeTokenRequest(fmt.Sprintf("r%d", i+1), 4))
				}
				return reqs
			}(),
			candidateEndpoints: []string{"endpoint-a"},
			wantSaturation:     1.0,
		},
		{
			name: "multiple_endpoints_mixed_token_load",
			requests: func() []*fwksched.InferenceRequest {
				// endpoint-a: 50 tokens, endpoint-b: 0 (driveTokenLoad targets endpoint-a only)
				reqs := make([]*fwksched.InferenceRequest, 0, 5)
				for i := range 5 {
					reqs = append(reqs, makeTokenRequest(fmt.Sprintf("r%d", i+1), 4))
				}
				return reqs
			}(),
			candidateEndpoints: []string{"endpoint-a", "endpoint-b"},
			wantSaturation:     0.25, // 50 tokens / (100+100) capacity
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			reg := newLocalRegistry()
			ctx := context.Background()
			detector := newDetector("test-detector", config, logr.Discard())

			driveTokenLoad(ctx, reg, detector, "endpoint-a", tc.requests)

			candidates := make([]datalayer.Endpoint, 0, len(tc.candidateEndpoints))
			for _, name := range tc.candidateEndpoints {
				candidates = append(candidates, newFakeEndpoint(reg, name))
			}

			got := detector.Saturation(ctx, candidates)
			require.InDelta(t, tc.wantSaturation, got, 1e-6, "Token saturation mismatch")
		})
	}
}

// TestDetector_TokenSaturationClamped verifies that an endpoint whose in-flight tokens exceed
// maxTokenConcurrency contributes at most its capacity to pool saturation.
func TestDetector_TokenSaturationClamped(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name                string
		maxTokenConcurrency int64
		endpointTokens      map[string]int64
		wantSaturation      float64
	}{
		{
			name:                "oversized_request_on_one_of_four_pods",
			maxTokenConcurrency: 16_000,
			endpointTokens: map[string]int64{
				"endpoint-a": 64_000,
				"endpoint-b": 0,
				"endpoint-c": 0,
				"endpoint-d": 0,
			},
			wantSaturation: 0.25,
		},
		{
			name:                "overloaded_and_partially_loaded_pods",
			maxTokenConcurrency: 1_000,
			endpointTokens: map[string]int64{
				"endpoint-a": 1_500,
				"endpoint-b": 500,
			},
			wantSaturation: 0.75,
		},
		{
			name:                "all_pods_overloaded_caps_at_one",
			maxTokenConcurrency: 1_000,
			endpointTokens: map[string]int64{
				"endpoint-a": 1_500,
				"endpoint-b": 2_000,
			},
			wantSaturation: 1.0,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			reg := newLocalRegistry()
			ctx := t.Context()
			d := newDetector("test-detector", config{
				mode:                modeTokens,
				maxTokenConcurrency: tc.maxTokenConcurrency,
			}, logr.Discard())

			candidates := make([]datalayer.Endpoint, 0, len(tc.endpointTokens))
			for name, tokens := range tc.endpointTokens {
				reg.update(fullEndpointName(name), func(load *attrconcurrency.InFlightLoad) {
					load.Tokens = tokens
				})
				candidates = append(candidates, newFakeEndpoint(reg, name))
			}

			got := d.Saturation(ctx, candidates)
			require.InDelta(t, tc.wantSaturation, got, 1e-6, "clamped token saturation mismatch")
		})
	}
}

func TestDetector_Filter_FailOpenCounter(t *testing.T) {
	eppmetrics.Register()
	for _, mode := range []concurrencyMode{modeRequests, modeTokens, modeHybrid} {
		t.Run(string(mode), func(t *testing.T) {
			cfg := config{mode: mode, maxConcurrency: 2, maxTokenConcurrency: 100}
			d := newDetector(t.Name(), cfg, logr.Discard())
			reg := newLocalRegistry()
			a := newStubSchedulingEndpoint(reg, "a")
			b := newStubSchedulingEndpoint(reg, "b")
			for _, ep := range []*liveSchedulingEndpoint{a, b} {
				reg.update(ep.id, func(load *attrconcurrency.InFlightLoad) {
					load.Requests = 2
					load.Tokens = 90
				})
				ep.incomingTokens = 11
			}

			// The registry survives repeated test runs.
			start := failOpenCount(t, t.Name())
			ctx := t.Context()
			require.Empty(t, d.Filter(ctx, nil, nil))
			require.Empty(t, d.Filter(ctx, nil, []fwksched.Endpoint{nil}))
			clean := newStubSchedulingEndpoint(reg, cleanEndpoint)
			require.Len(t, d.Filter(ctx, nil, []fwksched.Endpoint{a, clean}), 1)
			cfg.failClosed = true
			closed := newDetector(t.Name(), cfg, logr.Discard())
			require.Empty(t, closed.Filter(ctx, nil, []fwksched.Endpoint{a, b}))
			require.Equal(t, start, failOpenCount(t, t.Name()))

			require.Len(t, d.Filter(ctx, nil, []fwksched.Endpoint{a, nil, b}), 2)
			require.Equal(t, start+1, failOpenCount(t, t.Name()))
			require.Len(t, d.Filter(ctx, nil, []fwksched.Endpoint{a, b}), 2)
			require.Equal(t, start+2, failOpenCount(t, t.Name()))
		})
	}
}

func failOpenCount(t *testing.T, detectorName string) float64 {
	t.Helper()
	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	for _, f := range families {
		if f.GetName() != "llm_d_epp_concurrency_detector_filter_fail_open_total" {
			continue
		}
		for _, m := range f.GetMetric() {
			labels := m.GetLabel()
			require.Len(t, labels, 1)
			require.Equal(t, "detector", labels[0].GetName())
			if labels[0].GetValue() == detectorName {
				return m.GetCounter().GetValue()
			}
		}
	}
	return 0
}

// TestDetector_TokenFilter verifies Filter behavior in token mode.
func TestDetector_TokenFilter(t *testing.T) {
	t.Parallel()

	config := config{
		mode:                modeTokens,
		maxTokenConcurrency: 100,
		headroom:            0.2, // Burst limit = 100 * 1.2 = 120 tokens
	}

	ctx := context.Background()
	reg := newLocalRegistry()
	detector := newDetector("test-detector", config, logr.Discard())
	endpointName := "token-filter-endpoint"
	endpoints := []fwksched.Endpoint{
		newStubSchedulingEndpoint(reg, endpointName),
		newStubSchedulingEndpoint(reg, cleanEndpoint),
	}

	// Drive 110 tokens (just below 120 burst limit) -> both endpoints should pass filter.
	// 4 input -> 10 total tokens per request * 11 requests = 110 tokens.
	reqs := make([]*fwksched.InferenceRequest, 0, 11)
	for i := range 11 {
		reqs = append(reqs, makeTokenRequest(fmt.Sprintf("r%d", i+1), 4))
	}
	driveTokenLoad(ctx, reg, detector, endpointName, reqs)

	kept := detector.Filter(ctx, nil, endpoints)
	require.Len(t, kept, 2, "endpoint should pass filter below burst limit")

	// Add one more request to reach 120 tokens -> endpointName filtered out, cleanEndpoint kept.
	driveTokenLoad(ctx, reg, detector, endpointName, []*fwksched.InferenceRequest{
		makeTokenRequest("r12", 4),
	})
	kept = detector.Filter(ctx, nil, endpoints)
	require.Len(t, kept, 1, "overloaded endpoint should be filtered at burst limit when clean endpoint available")
	require.Equal(t, cleanEndpoint, kept[0].GetMetadata().ID.Name)

	// When all endpoints are at burst limit -> fail open returns all endpoints.
	kept = detector.Filter(ctx, nil, []fwksched.Endpoint{newStubSchedulingEndpoint(reg, endpointName)})
	require.Len(t, kept, 1, "filter should fail open when all endpoints exceed burst limit")
}

// TestDetector_TokenFilterIncomingTokens verifies that the token limit applies to the endpoint's load
// plus the uncached tokens the current request would add to it.
func TestDetector_TokenFilterIncomingTokens(t *testing.T) {
	t.Parallel()

	ctx := t.Context()
	reg := newLocalRegistry()
	// Burst limit = 100 * 1.2 = 120 tokens.
	detector := newDetector("test-detector", config{mode: modeTokens, maxTokenConcurrency: 100, headroom: 0.2}, logr.Discard())
	endpointName := "incoming-endpoint"
	reg.update(fullEndpointName(endpointName), func(load *attrconcurrency.InFlightLoad) { load.Tokens = 110 })
	endpoint := newStubSchedulingEndpoint(reg, endpointName)
	candidates := []fwksched.Endpoint{endpoint, newStubSchedulingEndpoint(reg, cleanEndpoint)}

	endpoint.incomingTokens = 9
	require.Len(t, detector.Filter(ctx, nil, candidates), 2, "projected load below the limit passes")

	endpoint.incomingTokens = 10
	require.Len(t, detector.Filter(ctx, nil, candidates), 2, "projected load equal to the limit passes")

	endpoint.incomingTokens = 11
	kept := detector.Filter(ctx, nil, candidates)
	require.Len(t, kept, 1, "projected load above the limit is filtered")
	require.Equal(t, cleanEndpoint, kept[0].GetMetadata().ID.Name)

	untokenized := &fwksched.InferenceRequest{Body: &fwkrequest.InferenceRequestBody{}}
	require.Len(t, detector.Filter(ctx, untokenized, candidates), 1,
		"the published cost is counted whether or not the prompt is tokenized")
}

// TestDetector_TokenFilterOversizedRequest verifies that a request larger than the token limit is
// kept off loaded endpoints and still placed on an endpoint with no in-flight tokens.
func TestDetector_TokenFilterOversizedRequest(t *testing.T) {
	t.Parallel()

	ctx := t.Context()
	for _, mode := range []concurrencyMode{modeTokens, modeHybrid} {
		reg := newLocalRegistry()
		detector := newDetector("test-detector",
			config{mode: mode, maxConcurrency: 10, maxTokenConcurrency: 100, failClosed: true}, logr.Discard())
		loadedName := "loaded-endpoint"
		reg.update(fullEndpointName(loadedName), func(load *attrconcurrency.InFlightLoad) {
			load.Requests = 1
			load.Tokens = 1
		})
		loaded := newStubSchedulingEndpoint(reg, loadedName)
		loaded.incomingTokens = 120
		idle := newStubSchedulingEndpoint(reg, cleanEndpoint)
		idle.incomingTokens = 120

		kept := detector.Filter(ctx, nil, []fwksched.Endpoint{loaded, idle})
		require.Len(t, kept, 1, "mode %s: only the idle endpoint takes a request above the limit", mode)
		require.Equal(t, cleanEndpoint, kept[0].GetMetadata().ID.Name)

		require.Empty(t, detector.Filter(ctx, nil, []fwksched.Endpoint{loaded}),
			"mode %s: a loaded endpoint does not take a request above the limit", mode)
	}
}

// TestDetector_HybridFilterIncomingTokens verifies that hybrid mode projects tokens and keeps the
// request limit on current load.
func TestDetector_HybridFilterIncomingTokens(t *testing.T) {
	t.Parallel()

	ctx := t.Context()
	reg := newLocalRegistry()
	detector := newDetector("test-detector", config{mode: modeHybrid, maxConcurrency: 10, maxTokenConcurrency: 100}, logr.Discard())
	endpointName := "hybrid-incoming-endpoint"
	reg.update(fullEndpointName(endpointName), func(load *attrconcurrency.InFlightLoad) {
		load.Requests = 5
		load.Tokens = 50
	})
	endpoint := newStubSchedulingEndpoint(reg, endpointName)
	candidates := []fwksched.Endpoint{endpoint, newStubSchedulingEndpoint(reg, cleanEndpoint)}

	endpoint.incomingTokens = 50
	require.Len(t, detector.Filter(ctx, nil, candidates), 2, "tokens fill the limit exactly")

	endpoint.incomingTokens = 51
	require.Len(t, detector.Filter(ctx, nil, candidates), 1, "tokens exceed the limit")

	endpoint.incomingTokens = 0
	reg.update(fullEndpointName(endpointName), func(load *attrconcurrency.InFlightLoad) { load.Requests = 10 })
	require.Len(t, detector.Filter(ctx, nil, candidates), 1, "request limit reached")
}

// TestDetector_FilterFailClosed verifies that with FailOpen false the filter returns no endpoints
// when every candidate is over its limit.
func TestDetector_FilterFailClosed(t *testing.T) {
	t.Parallel()

	cfg, err := buildConfig(&apiConfig{MaxConcurrency: ptr.To(int64(2)), FailOpen: ptr.To(false)})
	require.NoError(t, err)
	require.True(t, cfg.failClosed)

	defaults, err := buildConfig(&apiConfig{})
	require.NoError(t, err)
	require.False(t, defaults.failClosed, "the filter fails open by default")

	ctx := t.Context()
	reg := newLocalRegistry()
	detector := newDetector("test-detector", *cfg, logr.Discard())
	endpointName := "busy-endpoint"
	reg.update(fullEndpointName(endpointName), func(load *attrconcurrency.InFlightLoad) { load.Requests = 2 })

	kept := detector.Filter(ctx, nil, []fwksched.Endpoint{
		newStubSchedulingEndpoint(reg, endpointName),
		newStubSchedulingEndpoint(reg, cleanEndpoint),
	})
	require.Len(t, kept, 1, "a clean endpoint is still kept")
	require.Equal(t, cleanEndpoint, kept[0].GetMetadata().ID.Name)

	kept = detector.Filter(ctx, nil, []fwksched.Endpoint{newStubSchedulingEndpoint(reg, endpointName)})
	require.Empty(t, kept, "no endpoint is returned when every candidate is over its limit")
}

// TestDetector_TokenLifecycle verifies token accounting.
func TestDetector_TokenLifecycle(t *testing.T) {
	t.Parallel()

	reg := newLocalRegistry()
	config := config{mode: modeTokens, maxTokenConcurrency: 100}
	ctx := context.Background()
	detector := newDetector("test-detector", config, logr.Discard())
	endpointName := "token-lifecycle-endpoint"
	candidates := []datalayer.Endpoint{newFakeEndpoint(reg, endpointName)}
	targetEndpoint := newStubSchedulingEndpoint(reg, endpointName)

	req1 := makeTokenRequest("req1", 4) // 4 input -> 10 total tokens
	simulatePreRequest(ctx, reg, req1, makeSchedulingResult(reg, endpointName))
	require.InDelta(t, 0.1, detector.Saturation(ctx, candidates), 1e-6)

	eos := &fwkrh.Response{EndOfStream: true}
	simulateResponseBody(ctx, reg, req1, eos, targetEndpoint.metadata)
	require.InDelta(t, 0.0, detector.Saturation(ctx, candidates), 1e-6)
}

// TestDetector_TokenDeleteEndpoint verifies clearing tokens.
func TestDetector_TokenDeleteEndpoint(t *testing.T) {
	t.Parallel()

	reg := newLocalRegistry()
	config := config{mode: modeTokens, maxTokenConcurrency: 100}
	ctx := context.Background()
	detector := newDetector("test-detector", config, logr.Discard())
	endpointName := "token-delete-endpoint"
	candidates := []datalayer.Endpoint{newFakeEndpoint(reg, endpointName)}

	req := makeTokenRequest("req1", 4) // 4 input -> 10 total tokens
	simulatePreRequest(ctx, reg, req, makeSchedulingResult(reg, endpointName))
	require.InDelta(t, 0.1, detector.Saturation(ctx, candidates), 1e-6)

	simulateDeleteEndpoint(reg, fullEndpointName(endpointName))
	require.InDelta(t, 0.0, detector.Saturation(ctx, candidates), 1e-6, "expected clean state after DeleteEndpoint")
}

// TestDetector_HybridSaturation verifies hybrid mode evaluates each endpoint as the more
// saturated of its request and token dimensions and averages the result across endpoints.
func TestDetector_HybridSaturation(t *testing.T) {
	t.Parallel()

	config := config{
		mode:                modeHybrid,
		maxConcurrency:      10,
		maxTokenConcurrency: 100,
	}

	type endpointLoad struct {
		requests int64
		tokens   int64
	}

	tests := []struct {
		name           string
		endpoints      map[string]endpointLoad
		wantSaturation float64
	}{
		{name: "empty", endpoints: map[string]endpointLoad{"endpoint-a": {0, 0}}, wantSaturation: 0.0},
		// Single endpoint: saturation is the more saturated of its two dimensions.
		{name: "tokens_dominate", endpoints: map[string]endpointLoad{"endpoint-a": {2, 80}}, wantSaturation: 0.8},   // max(0.2, 0.8)
		{name: "requests_dominate", endpoints: map[string]endpointLoad{"endpoint-a": {9, 10}}, wantSaturation: 0.9}, // max(0.9, 0.1)
		{name: "request_dimension_saturates_first", endpoints: map[string]endpointLoad{"endpoint-a": {10, 5}}, wantSaturation: 1.0},
		{name: "token_dimension_saturates_first", endpoints: map[string]endpointLoad{"endpoint-a": {1, 100}}, wantSaturation: 1.0},
		// Distinct endpoints saturated on different dimensions each report 1.0, so the pool
		// averages to 1.0.
		{
			name:           "endpoints_saturated_on_different_dimensions",
			endpoints:      map[string]endpointLoad{"endpoint-a": {10, 0}, "endpoint-b": {0, 100}},
			wantSaturation: 1.0,
		},
		// One saturated endpoint and one idle endpoint average to the midpoint.
		{
			name:           "per_endpoint_average",
			endpoints:      map[string]endpointLoad{"endpoint-a": {10, 0}, "endpoint-b": {0, 0}},
			wantSaturation: 0.5, // mean(1.0, 0.0)
		},
		// An endpoint's token load is clamped to its token capacity so one oversized
		// request does not saturate the pool while other endpoints have headroom.
		{
			name:           "token_overload_clamped_with_idle_peer",
			endpoints:      map[string]endpointLoad{"endpoint-a": {1, 400}, "endpoint-b": {0, 0}},
			wantSaturation: 0.5, // mean(max(0.1, 1.0), 0.0), agg tokens 100/200 = 0.5
		},
		{
			name:           "token_overload_clamped_with_partial_peer",
			endpoints:      map[string]endpointLoad{"endpoint-a": {1, 150}, "endpoint-b": {1, 50}},
			wantSaturation: 0.75, // mean(1.0, 0.5), agg tokens 150/200 = 0.75
		},
		// Request dimension remains unclamped.
		{
			name:           "request_overload_remains_unclamped",
			endpoints:      map[string]endpointLoad{"endpoint-a": {15, 0}, "endpoint-b": {5, 0}},
			wantSaturation: 1.0,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			reg := newLocalRegistry()
			ctx := context.Background()
			detector := newDetector("test-detector", config, logr.Discard())

			candidates := make([]datalayer.Endpoint, 0, len(tc.endpoints))
			for name, l := range tc.endpoints {
				reg.update(fullEndpointName(name), func(load *attrconcurrency.InFlightLoad) {
					load.Requests = l.requests
					load.Tokens = l.tokens
				})
				candidates = append(candidates, newFakeEndpoint(reg, name))
			}

			got := detector.Saturation(ctx, candidates)
			require.InDelta(t, tc.wantSaturation, got, 1e-6, "hybrid saturation mismatch")
		})
	}
}

// TestDetector_HybridFilter verifies hybrid mode drops an endpoint when either dimension hits its limit,
// and fails open when all endpoints hit their limits.
func TestDetector_HybridFilter(t *testing.T) {
	t.Parallel()

	// headroom 0.0 -> limits are exactly maxConcurrency (10) and maxTokenConcurrency (100).
	config := config{
		mode:                modeHybrid,
		maxConcurrency:      10,
		maxTokenConcurrency: 100,
	}
	ctx := context.Background()

	tests := []struct {
		name     string
		requests int64
		tokens   int64
		wantKept int
	}{
		{name: "below_both_limits", requests: 5, tokens: 50, wantKept: 2},
		{name: "request_limit_reached", requests: 10, tokens: 50, wantKept: 1},
		{name: "token_limit_reached", requests: 5, tokens: 100, wantKept: 1},
		{name: "both_over", requests: 20, tokens: 200, wantKept: 1},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			reg := newLocalRegistry()
			detector := newDetector("test-detector", config, logr.Discard())
			endpointName := "endpoint-a"
			reg.update(fullEndpointName(endpointName), func(load *attrconcurrency.InFlightLoad) {
				load.Requests = tc.requests
				load.Tokens = tc.tokens
			})

			kept := detector.Filter(ctx, nil, []fwksched.Endpoint{
				newStubSchedulingEndpoint(reg, endpointName),
				newStubSchedulingEndpoint(reg, cleanEndpoint),
			})
			require.Len(t, kept, tc.wantKept, "hybrid filter mismatch")
		})
	}

	t.Run("all_over_fail_open", func(t *testing.T) {
		t.Parallel()
		reg := newLocalRegistry()
		detector := newDetector("test-detector", config, logr.Discard())
		endpointA := "endpoint-a"
		endpointB := "endpoint-b"
		reg.update(fullEndpointName(endpointA), func(load *attrconcurrency.InFlightLoad) {
			load.Requests = 10
			load.Tokens = 50
		})
		reg.update(fullEndpointName(endpointB), func(load *attrconcurrency.InFlightLoad) {
			load.Requests = 5
			load.Tokens = 100
		})

		kept := detector.Filter(ctx, nil, []fwksched.Endpoint{
			newStubSchedulingEndpoint(reg, endpointA),
			newStubSchedulingEndpoint(reg, endpointB),
		})
		require.Len(t, kept, 2, "hybrid filter should fail open when all endpoints exceed limits")
	})
}

// TestDetector_ConcurrencyStress races ReserveDispatch and ReleaseDispatch for
// the same request IDs across goroutines while other goroutines read Saturation.
// Each ID must be reserved and released exactly once, and pendingDispatches must
// stay consistent with the reservation set.
func TestDetector_ConcurrencyStress(t *testing.T) {
	t.Parallel()

	const (
		numIDs      = 200
		contenders  = 8 // goroutines racing for each ID
		readers     = 4
		readsPerRun = 500
	)
	ctx := t.Context()
	detector := newDetector("stress", config{mode: modeRequests, maxConcurrency: numIDs}, logr.Discard())
	endpoints := []datalayer.Endpoint{newFakeEndpoint(newLocalRegistry(), "stress-endpoint")}
	id := func(i int) string { return fmt.Sprintf("req-%d", i) }

	// race runs op for every ID on each contender while readers call Saturation,
	// and returns how many op calls reported success.
	race := func(op func(string) bool, ids func(int) bool) (succeeded int64, outOfRange bool) {
		var wins atomic.Int64
		var badRead atomic.Bool
		var wg sync.WaitGroup
		start := make(chan struct{})
		for range contenders {
			wg.Go(func() {
				<-start
				for i := range numIDs {
					if ids(i) && op(id(i)) {
						wins.Add(1)
					}
				}
			})
		}
		for range readers {
			wg.Go(func() {
				<-start
				for range readsPerRun {
					if s := detector.Saturation(ctx, endpoints); s < 0 || s > 1 {
						badRead.Store(true)
					}
				}
			})
		}
		close(start)
		wg.Wait()
		return wins.Load(), badRead.Load()
	}

	reserved, outOfRange := race(detector.ReserveDispatch, func(int) bool { return true })
	require.Equal(t, int64(numIDs), reserved, "each ID must be reserved exactly once")
	require.False(t, outOfRange, "Saturation left [0, 1] during reservations")
	require.InDelta(t, 1.0, detector.Saturation(ctx, endpoints), 1e-9)

	released, outOfRange := race(detector.ReleaseDispatch, func(i int) bool { return i%2 == 0 })
	require.Equal(t, int64(numIDs/2), released, "each ID must be released exactly once")
	require.False(t, outOfRange, "Saturation left [0, 1] during releases")
	require.InDelta(t, 0.5, detector.Saturation(ctx, endpoints), 1e-9)
}

// TestDetector_NilMetadataEndpoint verifies that endpoints with nil metadata
// are counted toward pool capacity with zero in-flight load, not skipped.
func TestDetector_NilMetadataEndpoint(t *testing.T) {
	t.Parallel()

	detector := newDetector("test-detector", config{mode: modeRequests, maxConcurrency: 10}, logr.Discard())
	ctx := context.Background()

	t.Run("all_nil_metadata_returns_zero", func(t *testing.T) {
		t.Parallel()
		candidates := []datalayer.Endpoint{&nilMetadataEndpoint{}, &nilMetadataEndpoint{}}
		got := detector.Saturation(ctx, candidates)
		require.InDelta(t, 0.0, got, 1e-6, "endpoints with nil metadata should report zero saturation")
	})

	t.Run("mixed_nil_and_loaded", func(t *testing.T) {
		t.Parallel()
		reg := newLocalRegistry()
		driveLoad(ctx, reg, detector, "loaded", 10)
		candidates := []datalayer.Endpoint{
			newFakeEndpoint(reg, "loaded"),
			&nilMetadataEndpoint{},
		}
		got := detector.Saturation(ctx, candidates)
		require.InDelta(t, 0.5, got, 1e-6, "10 inflight / (10+10) capacity = 0.5")
	})
}

// --- Test Helpers & Mocks ---

func simulatePreRequest(_ context.Context, reg *localRegistry, req *fwksched.InferenceRequest, result *fwksched.SchedulingResult) {
	endpointName := result.ProfileResults[result.PrimaryProfileName].TargetEndpoints[0].GetMetadata().ID.Name
	id := fullEndpointName(endpointName)
	reg.update(id, func(load *attrconcurrency.InFlightLoad) {
		load.Requests++
		if req != nil {
			load.Tokens += simulatedTokenLoad(req)
		}
	})
}

func simulateResponseBody(_ context.Context, reg *localRegistry, req *fwksched.InferenceRequest, resp *fwkrh.Response, metadata *datalayer.EndpointMetadata) {
	if metadata == nil || resp == nil || !resp.EndOfStream {
		return
	}
	id := metadata.ID.String()
	reg.update(id, func(load *attrconcurrency.InFlightLoad) {
		load.Requests--
		if req != nil {
			load.Tokens -= simulatedTokenLoad(req)
		}
	})
}

func simulateDeleteEndpoint(reg *localRegistry, id string) {
	reg.delete(id)
}

func driveLoad(_ context.Context, reg *localRegistry, _ *detector, endpointName string, count int) {
	id := fullEndpointName(endpointName)
	reg.update(id, func(load *attrconcurrency.InFlightLoad) {
		load.Requests += int64(count)
	})
}

func driveTokenLoad(_ context.Context, reg *localRegistry, _ *detector, endpointName string, requests []*fwksched.InferenceRequest) {
	id := fullEndpointName(endpointName)
	var total int64
	for _, r := range requests {
		total += simulatedTokenLoad(r)
	}
	reg.update(id, func(load *attrconcurrency.InFlightLoad) {
		load.Tokens += total
		load.Requests += int64(len(requests))
	})
}

func fullEndpointName(name string) string {
	return types.NamespacedName{Name: name, Namespace: "default"}.String()
}

func makeSchedulingResult(reg *localRegistry, endpointName string) *fwksched.SchedulingResult {
	return &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"default": {
				TargetEndpoints: []fwksched.Endpoint{newStubSchedulingEndpoint(reg, endpointName)},
			},
		},
	}
}

// liveEndpoint implements datalayer.Endpoint dynamically.
type liveEndpoint struct {
	metadata *datalayer.EndpointMetadata
	reg      *localRegistry
	id       string
	// engineCapacity is the EngineCapacity attribute this endpoint reports.
	engineCapacity *attrenginecapacity.EngineCapacity
}

func (e *liveEndpoint) GetMetadata() *datalayer.EndpointMetadata     { return e.metadata }
func (e *liveEndpoint) UpdateMetadata(m *datalayer.EndpointMetadata) { e.metadata = m }
func (e *liveEndpoint) GetAttributes() datalayer.AttributeMap        { return e }
func (e *liveEndpoint) GetMetrics() *datalayer.Metrics               { return nil }
func (e *liveEndpoint) UpdateMetrics(*datalayer.Metrics)             {}
func (e *liveEndpoint) String() string                               { return e.id }

// liveEndpoint also implements AttributeMap.
func (e *liveEndpoint) Get(key fwkplugin.DataKey) (datalayer.Cloneable, bool) {
	if key == attrconcurrency.InFlightLoadDataKey {
		return e.reg.get(e.id), true
	}
	if e.engineCapacity != nil && key == engineCapacityKey() {
		return e.engineCapacity, true
	}
	return nil, false
}
func (e *liveEndpoint) Put(fwkplugin.DataKey, datalayer.Cloneable) {}
func (e *liveEndpoint) Keys() []fwkplugin.DataKey {
	return []fwkplugin.DataKey{attrconcurrency.InFlightLoadDataKey}
}
func (e *liveEndpoint) Clone() datalayer.AttributeMap { return e }

func newFakeEndpoint(reg *localRegistry, name string) datalayer.Endpoint {
	id := fullEndpointName(name)
	return &liveEndpoint{
		metadata: &datalayer.EndpointMetadata{ID: types.NamespacedName{Name: name, Namespace: "default"}},
		reg:      reg,
		id:       id,
	}
}

// liveSchedulingEndpoint is a "live" mock for scheduling.Endpoint.
type liveSchedulingEndpoint struct {
	fwksched.Endpoint
	metadata *datalayer.EndpointMetadata
	reg      *localRegistry
	id       string
	// incomingTokens is the uncached-token cost the current request would add to this endpoint.
	incomingTokens int64
	// engineCapacity is the EngineCapacity attribute this endpoint reports.
	engineCapacity *attrenginecapacity.EngineCapacity
}

func newStubSchedulingEndpoint(reg *localRegistry, name string) *liveSchedulingEndpoint {
	return &liveSchedulingEndpoint{
		metadata: &datalayer.EndpointMetadata{ID: types.NamespacedName{Name: name, Namespace: "default"}},
		reg:      reg,
		id:       fullEndpointName(name),
	}
}

func (f *liveSchedulingEndpoint) GetMetadata() *datalayer.EndpointMetadata { return f.metadata }
func (f *liveSchedulingEndpoint) Get(key fwkplugin.DataKey) (datalayer.Cloneable, bool) {
	switch key {
	case attrconcurrency.InFlightLoadDataKey:
		return f.reg.get(f.id), true
	case attrconcurrency.UncachedRequestTokensDataKey:
		return &attrconcurrency.UncachedRequestTokens{Tokens: f.incomingTokens}, true
	}
	if f.engineCapacity != nil && key == engineCapacityKey() {
		return f.engineCapacity, true
	}
	return nil, false
}
func (f *liveSchedulingEndpoint) Put(fwkplugin.DataKey, datalayer.Cloneable) {}
func (f *liveSchedulingEndpoint) Keys() []fwkplugin.DataKey {
	return []fwkplugin.DataKey{attrconcurrency.InFlightLoadDataKey, attrconcurrency.UncachedRequestTokensDataKey}
}
func (f *liveSchedulingEndpoint) String() string                { return f.id }
func (f *liveSchedulingEndpoint) Clone() datalayer.AttributeMap { return f }

// simulatedTokenLoad models the per-request token contribution these saturation
// tests rely on: input tokens plus a fixed 3:2 output allowance (1 input -> 3
// total, 4 input -> 10 total). It is deliberately local so the saturation math
// stays independent of the production in-flight token estimator's policy, which
// derives output tokens from the outlen-bucket attribute rather than a fixed ratio.
func simulatedTokenLoad(req *fwksched.InferenceRequest) int64 {
	if req == nil || req.Body == nil || req.Body.TokenizedRequest == nil {
		return 0
	}
	input := int64(req.Body.TokenizedRequest.TokenCount())
	// round(input * 1.5) via integer half-up, matching the numbers these tests assert.
	return input + (input*3+1)/2
}

// makeTokenRequest builds a request with inputTokens tokenized input tokens.
// simulatedTokenLoad then derives total tokens as inputTokens + round(inputTokens * 1.5).
func makeTokenRequest(requestID string, inputTokens int) *fwksched.InferenceRequest {
	return &fwksched.InferenceRequest{
		RequestID: requestID,
		Body: &fwkrequest.InferenceRequestBody{
			TokenizedRequest: &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{TokenIDs: make([]uint32, inputTokens)}}},
		},
	}
}

// nilMetadataEndpoint simulates a freshly registered endpoint whose metadata
// has not been populated yet.
type nilMetadataEndpoint struct{}

func (e *nilMetadataEndpoint) GetMetadata() *datalayer.EndpointMetadata          { return nil }
func (e *nilMetadataEndpoint) UpdateMetadata(m *datalayer.EndpointMetadata)      {}
func (e *nilMetadataEndpoint) GetAttributes() datalayer.AttributeMap             { return e }
func (e *nilMetadataEndpoint) GetMetrics() *datalayer.Metrics                    { return nil }
func (e *nilMetadataEndpoint) UpdateMetrics(*datalayer.Metrics)                  {}
func (e *nilMetadataEndpoint) String() string                                    { return "nil-metadata" }
func (e *nilMetadataEndpoint) Get(fwkplugin.DataKey) (datalayer.Cloneable, bool) { return nil, false }
func (e *nilMetadataEndpoint) Put(fwkplugin.DataKey, datalayer.Cloneable)        {}
func (e *nilMetadataEndpoint) Keys() []fwkplugin.DataKey                         { return nil }
func (e *nilMetadataEndpoint) Clone() datalayer.AttributeMap                     { return e }

// mapEndpoint serves attributes from a plain map, for tests that control exact data keys.
type mapEndpoint struct {
	metadata *datalayer.EndpointMetadata
	attrs    map[fwkplugin.DataKey]datalayer.Cloneable
}

func (e *mapEndpoint) GetMetadata() *datalayer.EndpointMetadata     { return e.metadata }
func (e *mapEndpoint) UpdateMetadata(m *datalayer.EndpointMetadata) { e.metadata = m }
func (e *mapEndpoint) GetAttributes() datalayer.AttributeMap        { return e }
func (e *mapEndpoint) GetMetrics() *datalayer.Metrics               { return nil }
func (e *mapEndpoint) UpdateMetrics(*datalayer.Metrics)             {}
func (e *mapEndpoint) String() string                               { return e.metadata.ID.String() }
func (e *mapEndpoint) Get(key fwkplugin.DataKey) (datalayer.Cloneable, bool) {
	v, ok := e.attrs[key]
	return v, ok
}
func (e *mapEndpoint) Put(key fwkplugin.DataKey, v datalayer.Cloneable) { e.attrs[key] = v }
func (e *mapEndpoint) Keys() []fwkplugin.DataKey {
	keys := make([]fwkplugin.DataKey, 0, len(e.attrs))
	for k := range e.attrs {
		keys = append(keys, k)
	}
	return keys
}
func (e *mapEndpoint) Clone() datalayer.AttributeMap { return e }

func TestDetector_NilEndpointInList(t *testing.T) {
	t.Parallel()
	cfg := config{mode: modeRequests, maxConcurrency: 10}
	d := newDetector("nil-test", cfg, logr.Discard())

	require.NotPanics(t, func() {
		sat := d.Saturation(t.Context(), []datalayer.Endpoint{nil})
		require.InDelta(t, 1.0, sat, 1e-9, "nil endpoint skipped, 0 capacity = fail closed")
	})

	require.NotPanics(t, func() {
		filtered := d.Filter(t.Context(), nil, []fwksched.Endpoint{nil})
		require.Empty(t, filtered, "nil endpoint should be skipped by filter")
	})
}

// TestDetector_EndpointOverrides covers per-endpoint capacities selected by pod labels: config
// validation, selector precedence, and their effect on saturation and filtering.
func TestDetector_EndpointOverrides(t *testing.T) {
	t.Parallel()

	t.Run("config validation", func(t *testing.T) {
		t.Parallel()
		for _, tc := range []struct {
			name    string
			params  string
			wantErr string
		}{
			{
				name:   "matchLabels with both limits",
				params: `{"endpointOverrides":[{"matchLabels":{"gpu":"big"},"maxConcurrency":30,"maxTokenConcurrency":3000}]}`,
			},
			{
				name:   "matchExpressions with one limit",
				params: `{"endpointOverrides":[{"matchExpressions":[{"key":"gpu","operator":"In","values":["big","huge"]}],"maxConcurrency":30}]}`,
			},
			{
				name:    "selector required",
				params:  `{"endpointOverrides":[{"maxConcurrency":30}]}`,
				wantErr: "matchLabels or matchExpressions is required",
			},
			{
				name:    "limit required",
				params:  `{"endpointOverrides":[{"matchLabels":{"gpu":"big"}}]}`,
				wantErr: "maxConcurrency or maxTokenConcurrency is required",
			},
			{
				name:    "non-positive limit",
				params:  `{"endpointOverrides":[{"matchLabels":{"gpu":"big"},"maxConcurrency":0}]}`,
				wantErr: "maxConcurrency must be strictly positive",
			},
			{
				name:    "non-positive token limit",
				params:  `{"endpointOverrides":[{"matchLabels":{"gpu":"big"},"maxTokenConcurrency":0}]}`,
				wantErr: "maxTokenConcurrency must be strictly positive",
			},
			{
				name:    "token limit only in requests mode",
				params:  `{"endpointOverrides":[{"matchLabels":{"gpu":"big"},"maxTokenConcurrency":3000}]}`,
				wantErr: `maxTokenConcurrency has no effect in "requests" mode`,
			},
			{
				name:    "request limit only in tokens mode",
				params:  `{"concurrencyMode":"tokens","endpointOverrides":[{"matchLabels":{"gpu":"big"},"maxConcurrency":30}]}`,
				wantErr: `maxConcurrency has no effect in "tokens" mode`,
			},
			{
				name:   "one limit in hybrid mode",
				params: `{"concurrencyMode":"hybrid","endpointOverrides":[{"matchLabels":{"gpu":"big"},"maxTokenConcurrency":3000}]}`,
			},
			{
				name:    "invalid expression operator",
				params:  `{"endpointOverrides":[{"matchExpressions":[{"key":"gpu","operator":"Near","values":["big"]}],"maxConcurrency":30}]}`,
				wantErr: "invalid selector",
			},
			{
				name:    "unknown field",
				params:  `{"endpointOverrides":[{"matchLabels":{"gpu":"big"},"maxRequests":30}]}`,
				wantErr: "unknown field",
			},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				handle := fwkplugin.NewEppHandle(t.Context(), func() []types.NamespacedName { return nil })
				_, err := ConcurrencyDetectorFactory("test", fwkplugin.StrictDecoder([]byte(tc.params)), handle)
				if tc.wantErr == "" {
					require.NoError(t, err)
					return
				}
				require.ErrorContains(t, err, tc.wantErr)
			})
		}
	})

	t.Run("unset limit falls through the resolution chain", func(t *testing.T) {
		t.Parallel()
		cfg, err := buildConfig(&apiConfig{
			MaxConcurrency:      ptr.To[int64](10),
			MaxTokenConcurrency: ptr.To[int64](1000),
			EndpointOverrides: []apiEndpointOverride{{
				LabelSelector:  metav1.LabelSelector{MatchLabels: map[string]string{"gpu": "big"}},
				MaxConcurrency: ptr.To[int64](30),
			}},
		})
		require.NoError(t, err)
		require.Len(t, cfg.endpointOverrides, 1)
		require.EqualValues(t, 30, *cfg.endpointOverrides[0].maxConcurrency)
		require.Nil(t, cfg.endpointOverrides[0].maxTokenConcurrency,
			"the engine-derived value and then the pool value supply an unset limit at resolution time")
	})

	// Two hardware classes: "big" endpoints take 30 requests, every other endpoint takes 10.
	cfg, err := buildConfig(&apiConfig{
		MaxConcurrency:      ptr.To[int64](10),
		MaxTokenConcurrency: ptr.To[int64](1000),
		EndpointOverrides: []apiEndpointOverride{
			{
				LabelSelector:       metav1.LabelSelector{MatchLabels: map[string]string{"gpu": "big"}},
				MaxConcurrency:      ptr.To[int64](30),
				MaxTokenConcurrency: ptr.To[int64](3000),
			},
			// Also matches "big" endpoints; never selected because the first match applies.
			{
				LabelSelector:  metav1.LabelSelector{MatchExpressions: []metav1.LabelSelectorRequirement{{Key: "gpu", Operator: metav1.LabelSelectorOpExists}}},
				MaxConcurrency: ptr.To[int64](1),
			},
		},
	})
	require.NoError(t, err)
	bigLabels := map[string]string{"gpu": "big"}

	t.Run("saturation sums per-endpoint capacity", func(t *testing.T) {
		t.Parallel()
		reg := newLocalRegistry()
		ctx := t.Context()
		d := newDetector("overrides", *cfg, logr.Discard())
		small := newFakeEndpoint(reg, "small")
		big := newFakeEndpoint(reg, "big")
		big.GetMetadata().Labels = bigLabels

		driveLoad(ctx, reg, d, "small", 5)
		driveLoad(ctx, reg, d, "big", 15)
		// 20 in flight over a capacity of 10 + 30.
		require.InDelta(t, 0.5, d.Saturation(ctx, []datalayer.Endpoint{small, big}), 1e-9)

		// Without the override the pool reads as 20 / 20.
		plain := newDetector("plain", config{mode: modeRequests, maxConcurrency: 10, maxTokenConcurrency: 1000}, logr.Discard())
		require.InDelta(t, 1.0, plain.Saturation(ctx, []datalayer.Endpoint{small, big}), 1e-9)
	})

	t.Run("hybrid saturation uses per-endpoint ratios", func(t *testing.T) {
		t.Parallel()
		hybrid := *cfg
		hybrid.mode = modeHybrid
		// Hybrid is the larger of the per-endpoint average and the aggregate ratio. With
		// capacities 10 and 30 the two differ, and each case lets a different term win.
		for _, tc := range []struct {
			name       string
			small, big int
			want       float64
		}{
			// Average (1.0 + 0) / 2 = 0.5; aggregate 10 / 40 = 0.25.
			{name: "small endpoint full", small: 10, big: 0, want: 0.5},
			// Average (0 + 1.0) / 2 = 0.5; aggregate 30 / 40 = 0.75.
			{name: "big endpoint full", small: 0, big: 30, want: 0.75},
			// Average (0.5 + 0.5) / 2 = 0.5; aggregate 20 / 40 = 0.5.
			{name: "both half full", small: 5, big: 15, want: 0.5},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				reg := newLocalRegistry()
				ctx := t.Context()
				d := newDetector("overrides-hybrid", hybrid, logr.Discard())
				small := newFakeEndpoint(reg, "small")
				big := newFakeEndpoint(reg, "big")
				big.GetMetadata().Labels = bigLabels

				driveLoad(ctx, reg, d, "small", tc.small)
				driveLoad(ctx, reg, d, "big", tc.big)
				require.InDelta(t, tc.want, d.Saturation(ctx, []datalayer.Endpoint{small, big}), 1e-9)
			})
		}
	})

	t.Run("hybrid saturation includes the aggregate token ratio", func(t *testing.T) {
		t.Parallel()
		reg := newLocalRegistry()
		ctx := t.Context()
		hybrid := *cfg
		hybrid.mode = modeHybrid
		d := newDetector("overrides-hybrid-tokens", hybrid, logr.Discard())
		small := newFakeEndpoint(reg, "small")
		big := newFakeEndpoint(reg, "big")
		big.GetMetadata().Labels = bigLabels

		// Three requests of 400 input tokens load 1000 tokens each: the big endpoint is
		// full on tokens (3000 / 3000) and nearly idle on requests (3 / 30). The
		// per-endpoint average is (0 + 1.0) / 2 = 0.5, the aggregate request ratio is
		// 3 / 40, and the aggregate token ratio is 3000 / 4000.
		reqs := make([]*fwksched.InferenceRequest, 3)
		for i := range reqs {
			reqs[i] = makeTokenRequest(fmt.Sprintf("t-%d", i), 400)
		}
		driveTokenLoad(ctx, reg, d, "big", reqs)
		require.InDelta(t, 0.75, d.Saturation(ctx, []datalayer.Endpoint{small, big}), 1e-9)
	})

	t.Run("token saturation clamps per-endpoint load to matched capacity", func(t *testing.T) {
		t.Parallel()
		for _, mode := range []concurrencyMode{modeTokens, modeHybrid} {
			t.Run(string(mode), func(t *testing.T) {
				t.Parallel()
				for _, tc := range []struct {
					name             string
					smallTok, bigTok int64
					wantSaturation   float64
				}{
					// big is clamped from 6000 to 3000; aggregate is 3000 / 4000 = 0.75.
					{name: "big_overloaded_small_idle", smallTok: 0, bigTok: 6000, wantSaturation: 0.75},
					// small is clamped from 4000 to 1000; in tokens mode aggregate is 1000 / 4000 = 0.25,
					// while in hybrid mode the per-endpoint average (1.0 + 0.0) / 2 = 0.5 wins.
					{name: "small_overloaded_big_idle", smallTok: 4000, bigTok: 0, wantSaturation: map[concurrencyMode]float64{
						modeTokens: 0.25,
						modeHybrid: 0.5,
					}[mode]},
				} {
					t.Run(tc.name, func(t *testing.T) {
						t.Parallel()
						reg := newLocalRegistry()
						ctx := t.Context()
						modeCfg := *cfg
						modeCfg.mode = mode
						d := newDetector("overrides-clamped", modeCfg, logr.Discard())
						small := newFakeEndpoint(reg, "small")
						big := newFakeEndpoint(reg, "big")
						big.GetMetadata().Labels = bigLabels

						reg.update(fullEndpointName("small"), func(load *attrconcurrency.InFlightLoad) { load.Tokens = tc.smallTok })
						reg.update(fullEndpointName("big"), func(load *attrconcurrency.InFlightLoad) { load.Tokens = tc.bigTok })
						require.InDelta(t, tc.wantSaturation, d.Saturation(ctx, []datalayer.Endpoint{small, big}), 1e-9)
					})
				}
			})
		}
	})

	t.Run("filter applies the matched limit", func(t *testing.T) {
		t.Parallel()
		reg := newLocalRegistry()
		ctx := t.Context()
		d := newDetector("overrides-filter", *cfg, logr.Discard())
		small := newStubSchedulingEndpoint(reg, "small")
		big := newStubSchedulingEndpoint(reg, "big")
		big.metadata.Labels = bigLabels

		driveLoad(ctx, reg, d, "small", 10)
		driveLoad(ctx, reg, d, "big", 10)
		kept := d.Filter(ctx, nil, []fwksched.Endpoint{small, big})
		require.Len(t, kept, 1, "the small endpoint is at its limit, the big one has room")
		require.Equal(t, "big", kept[0].GetMetadata().ID.Name)

		driveLoad(ctx, reg, d, "big", 20)
		kept = d.Filter(ctx, nil, []fwksched.Endpoint{small, big})
		require.Len(t, kept, 2, "both at their limits: fail open returns every endpoint")
	})

	t.Run("token filter applies the matched limit", func(t *testing.T) {
		t.Parallel()
		reg := newLocalRegistry()
		ctx := t.Context()
		tokens := *cfg
		tokens.mode = modeTokens
		d := newDetector("overrides-tokens", tokens, logr.Discard())
		small := newStubSchedulingEndpoint(reg, "small")
		big := newStubSchedulingEndpoint(reg, "big")
		big.metadata.Labels = bigLabels
		// 1 input token loads 3 tokens, so 500 requests put 1500 tokens on each endpoint.
		reqs := make([]*fwksched.InferenceRequest, 500)
		for i := range reqs {
			reqs[i] = makeTokenRequest(fmt.Sprintf("r-%d", i), 1)
		}
		driveTokenLoad(ctx, reg, d, "small", reqs)
		driveTokenLoad(ctx, reg, d, "big", reqs)

		kept := d.Filter(ctx, nil, []fwksched.Endpoint{small, big})
		require.Len(t, kept, 1, "1500 tokens exceed the 1000 pool limit but fit the 3000 override")
		require.Equal(t, "big", kept[0].GetMetadata().ID.Name)
	})

	t.Run("nil metadata uses the pool value", func(t *testing.T) {
		t.Parallel()
		d := newDetector("overrides-nil", *cfg, logr.Discard())
		req, tok, reqSource, tokSource := d.capacityFor(nil, nil)
		require.EqualValues(t, 10, req)
		require.EqualValues(t, 1000, tok)
		require.Equal(t, flowcontrol.CapacitySourceConfig, reqSource)
		require.Equal(t, flowcontrol.CapacitySourceConfig, tokSource)
	})

	t.Run("capacity gauge reports the evaluated sum per stage", func(t *testing.T) {
		t.Parallel()
		eppmetrics.Register()
		reg := newLocalRegistry()
		// A unique detector name isolates this test's gauge series from parallel tests.
		const detectorName = "overrides-capacity-gauge"
		d := newDetector(detectorName, *cfg, logr.Discard())
		small := newFakeEndpoint(reg, "small")
		big := newFakeEndpoint(reg, "big")
		big.GetMetadata().Labels = bigLabels

		d.Saturation(flowcontrol.WithSaturationStage(t.Context(), flowcontrol.SaturationStageDecode), []datalayer.Endpoint{small, big})
		require.Equal(t, 40.0, capacityGaugeValue(t, detectorName, flowcontrol.SaturationStageDecode, "requests"))
		require.Equal(t, -1.0, capacityGaugeValue(t, detectorName, flowcontrol.SaturationStageDecode, "tokens"),
			"requests mode does not export the token unit")

		d.Saturation(t.Context(), nil)
		require.Equal(t, 0.0, capacityGaugeValue(t, detectorName, "", "requests"), "an empty pool reports zero capacity")

		hybrid := *cfg
		hybrid.mode = modeHybrid
		hd := newDetector(detectorName+"-hybrid", hybrid, logr.Discard())
		hd.Saturation(flowcontrol.WithSaturationStage(t.Context(), flowcontrol.SaturationStageDecode), []datalayer.Endpoint{small, big})
		require.Equal(t, 40.0, capacityGaugeValue(t, detectorName+"-hybrid", flowcontrol.SaturationStageDecode, "requests"))
		require.Equal(t, 4000.0, capacityGaugeValue(t, detectorName+"-hybrid", flowcontrol.SaturationStageDecode, "tokens"))
	})
}

// TestDetector_EngineCapacity covers the engine-derived tier of the capacity resolution
// chain: an endpoint's EngineCapacity attribute supplies a limit beneath endpointOverrides
// and above the pool-level configured value.
func TestDetector_EngineCapacity(t *testing.T) {
	t.Parallel()

	// newEngineEndpoint builds a datalayer.Endpoint reporting the given EngineCapacity.
	newEngineEndpoint := func(reg *localRegistry, name string, capacity *attrenginecapacity.EngineCapacity) *liveEndpoint {
		return &liveEndpoint{
			metadata:       &datalayer.EndpointMetadata{ID: types.NamespacedName{Name: name, Namespace: "default"}},
			reg:            reg,
			id:             fullEndpointName(name),
			engineCapacity: capacity,
		}
	}

	seqs := int64(256)

	t.Run("engine value supplies the request limit when unset in config", func(t *testing.T) {
		t.Parallel()
		cfg, err := buildConfig(&apiConfig{})
		require.NoError(t, err)
		d := newDetector("engine-both", *cfg, logr.Discard())

		ep := newEngineEndpoint(newLocalRegistry(), "engine-1", &attrenginecapacity.EngineCapacity{MaxNumSeqs: &seqs})
		req, tok, reqSource, tokSource := d.capacityFor(ep.GetMetadata(), ep.GetAttributes())
		require.EqualValues(t, 256, req)
		require.Equal(t, flowcontrol.CapacitySourceEngine, reqSource)
		require.EqualValues(t, 1000000, tok)
		require.Equal(t, flowcontrol.CapacitySourceDefault, tokSource)

		// The engine-derived capacities are the saturation denominators: 20 in flight over
		// 2 x 256.
		driveLoad(t.Context(), ep.reg, d, "engine-1", 10)
		ep2 := newEngineEndpoint(ep.reg, "engine-2", &attrenginecapacity.EngineCapacity{MaxNumSeqs: &seqs})
		driveLoad(t.Context(), ep.reg, d, "engine-2", 10)
		require.InDelta(t, 20.0/512.0, d.Saturation(t.Context(), []datalayer.Endpoint{ep, ep2}), 1e-9)
	})

	t.Run("configured limits beat the engine", func(t *testing.T) {
		t.Parallel()
		cfg, err := buildConfig(&apiConfig{
			MaxConcurrency:      ptr.To[int64](10),
			MaxTokenConcurrency: ptr.To[int64](1000),
		})
		require.NoError(t, err)
		d := newDetector("engine-explicit", *cfg, logr.Discard())

		ep := newEngineEndpoint(newLocalRegistry(), "engine-1b", &attrenginecapacity.EngineCapacity{MaxNumSeqs: &seqs})
		req, tok, reqSource, tokSource := d.capacityFor(ep.GetMetadata(), ep.GetAttributes())
		require.EqualValues(t, 10, req, "the configured limit is authoritative")
		require.Equal(t, flowcontrol.CapacitySourceConfig, reqSource)
		require.EqualValues(t, 1000, tok)
		require.Equal(t, flowcontrol.CapacitySourceConfig, tokSource)
	})

	t.Run("override beats engine; limits it leaves unset fall through", func(t *testing.T) {
		t.Parallel()
		cfg, err := buildConfig(&apiConfig{
			EndpointOverrides: []apiEndpointOverride{{
				LabelSelector:  metav1.LabelSelector{MatchLabels: map[string]string{"gpu": "big"}},
				MaxConcurrency: ptr.To[int64](30),
			}},
		})
		require.NoError(t, err)
		d := newDetector("engine-override", *cfg, logr.Discard())

		ep := newEngineEndpoint(newLocalRegistry(), "big-1", &attrenginecapacity.EngineCapacity{MaxNumSeqs: &seqs})
		ep.GetMetadata().Labels = map[string]string{"gpu": "big"}
		req, tok, reqSource, tokSource := d.capacityFor(ep.GetMetadata(), ep.GetAttributes())
		require.EqualValues(t, 30, req, "the matching override supplies the request capacity")
		require.Equal(t, flowcontrol.CapacitySourceOverride, reqSource)
		// The token limit the override leaves unset falls through the configured pool value
		// (unset here) and the engine tier (requests only) to the built-in default.
		require.EqualValues(t, 1000000, tok)
		require.Equal(t, flowcontrol.CapacitySourceDefault, tokSource)
	})

	t.Run("limit the engine does not set falls back to the default", func(t *testing.T) {
		t.Parallel()
		cfg, err := buildConfig(&apiConfig{})
		require.NoError(t, err)
		d := newDetector("engine-partial", *cfg, logr.Discard())

		ep := newEngineEndpoint(newLocalRegistry(), "engine-3", &attrenginecapacity.EngineCapacity{MaxNumSeqs: &seqs})
		req, tok, reqSource, tokSource := d.capacityFor(ep.GetMetadata(), ep.GetAttributes())
		require.EqualValues(t, 256, req)
		require.Equal(t, flowcontrol.CapacitySourceEngine, reqSource)
		require.EqualValues(t, 1000000, tok)
		require.Equal(t, flowcontrol.CapacitySourceDefault, tokSource)
	})

	t.Run("named extractor instance is selected", func(t *testing.T) {
		t.Parallel()
		cfg, err := buildConfig(&apiConfig{
			EngineCapacityExtractorName: "other-extractor",
		})
		require.NoError(t, err)
		d := newDetector("engine-named", *cfg, logr.Discard())

		// The default-instance attribute is invisible to a detector pointed at "other-extractor".
		defaultInstance := newEngineEndpoint(newLocalRegistry(), "engine-4", &attrenginecapacity.EngineCapacity{MaxNumSeqs: &seqs})
		req, _, _, _ := d.capacityFor(defaultInstance.GetMetadata(), defaultInstance.GetAttributes())
		require.EqualValues(t, 100, req, "the built-in default applies when no attribute is visible")

		// An attribute published under the named instance's key is read.
		namedKey := attrenginecapacity.EngineCapacityAttributeKey.WithNonEmptyProducerName("other-extractor")
		mapped := &mapEndpoint{
			metadata: &datalayer.EndpointMetadata{ID: types.NamespacedName{Name: "engine-5", Namespace: "default"}},
			attrs:    map[fwkplugin.DataKey]datalayer.Cloneable{},
		}
		mapped.attrs[namedKey] = &attrenginecapacity.EngineCapacity{MaxNumSeqs: ptr.To(int64(64))}
		req, _, _, _ = d.capacityFor(mapped.GetMetadata(), mapped)
		require.EqualValues(t, 64, req)
	})

	t.Run("filter applies headroom to the engine-derived capacity", func(t *testing.T) {
		t.Parallel()
		reg := newLocalRegistry()
		cfg, err := buildConfig(&apiConfig{
			Headroom: ptr.To(0.5),
			// failOpen returns every endpoint when the only one is over its limit, which
			// would hide the drop this test asserts.
			FailOpen: ptr.To(false),
		})
		require.NoError(t, err)
		d := newDetector("engine-filter", *cfg, logr.Discard())

		// Engine capacity 8 with 50% headroom filters at 12.
		ep := &liveSchedulingEndpoint{
			metadata:       &datalayer.EndpointMetadata{ID: types.NamespacedName{Name: "engine-6", Namespace: "default"}},
			reg:            reg,
			id:             fullEndpointName("engine-6"),
			engineCapacity: &attrenginecapacity.EngineCapacity{MaxNumSeqs: ptr.To(int64(8))},
		}
		reqCap, _, reqSource, _ := d.capacityFor(ep.GetMetadata(), ep)
		require.EqualValues(t, 8, reqCap, "the scheduling endpoint reports its engine capacity")
		require.Equal(t, flowcontrol.CapacitySourceEngine, reqSource)

		driveLoad(t.Context(), reg, d, "engine-6", 11)
		kept := d.Filter(t.Context(), nil, []fwksched.Endpoint{ep})
		require.Len(t, kept, 1, "11 in flight is below the engine-derived limit of 12")

		driveLoad(t.Context(), reg, d, "engine-6", 1)
		kept = d.Filter(t.Context(), nil, []fwksched.Endpoint{ep})
		require.Empty(t, kept, "12 in flight reaches the engine-derived limit")
	})

	t.Run("default fallback warns once per detector", func(t *testing.T) {
		t.Parallel()
		cfg, err := buildConfig(&apiConfig{})
		require.NoError(t, err)

		var mu sync.Mutex
		var warnings []string
		logger := funcr.New(func(_, args string) {
			if strings.Contains(args, "resolved from the built-in default") {
				mu.Lock()
				warnings = append(warnings, args)
				mu.Unlock()
			}
		}, funcr.Options{Verbosity: int(logutil.DEFAULT)})
		d := newDetector("engine-warn", *cfg, logger)

		ep := newEngineEndpoint(newLocalRegistry(), "engine-7", nil)
		_, _, reqSource, _ := d.capacityFor(ep.GetMetadata(), ep.GetAttributes())
		require.Equal(t, flowcontrol.CapacitySourceDefault, reqSource)

		// A second defaulted endpoint does not warn again: the warning is once per detector.
		second := newEngineEndpoint(newLocalRegistry(), "engine-7b", nil)
		_, _, _, _ = d.capacityFor(second.GetMetadata(), second.GetAttributes())

		// A detector whose endpoints all resolve from the engine never warns.
		covered := newDetector("engine-warn-covered", *cfg, logger)
		known := newEngineEndpoint(newLocalRegistry(), "engine-8", &attrenginecapacity.EngineCapacity{MaxNumSeqs: &seqs})
		covered.capacityFor(known.GetMetadata(), known.GetAttributes())

		mu.Lock()
		defer mu.Unlock()
		require.Len(t, warnings, 1, "exactly one warning across the defaulted endpoints")
		require.Contains(t, warnings[0], "engine-7", "the warning names the first defaulted endpoint")
	})

	t.Run("tokens mode keeps the token limit off the engine", func(t *testing.T) {
		t.Parallel()
		reg := newLocalRegistry()
		cfg, err := buildConfig(&apiConfig{
			ConcurrencyMode: ptr.To(modeTokens),
			// failOpen returns every endpoint when the only one is over its limit, which
			// would hide the admission this test asserts.
			FailOpen: ptr.To(false),
		})
		require.NoError(t, err)
		d := newDetector("engine-tokens", *cfg, logr.Discard())

		ep := &liveSchedulingEndpoint{
			metadata:       &datalayer.EndpointMetadata{ID: types.NamespacedName{Name: "engine-9", Namespace: "default"}},
			reg:            reg,
			id:             fullEndpointName("engine-9"),
			engineCapacity: &attrenginecapacity.EngineCapacity{MaxNumSeqs: &seqs},
		}
		req, tok, _, tokSource := d.capacityFor(ep.GetMetadata(), ep)
		require.EqualValues(t, 256, req, "the engine-derived request limit still resolves")
		require.EqualValues(t, 1000000, tok, "the token limit stays the built-in default")
		require.Equal(t, flowcontrol.CapacitySourceDefault, tokSource)

		// 200 requests of 1 input token load 600 tokens: above a --max-num-batched-tokens
		// budget of 512, far below the configured default. The endpoint must stay admitted.
		reqs := make([]*fwksched.InferenceRequest, 200)
		for i := range reqs {
			reqs[i] = makeTokenRequest(fmt.Sprintf("tk-%d", i), 1)
		}
		driveTokenLoad(t.Context(), reg, d, "engine-9", reqs)
		kept := d.Filter(t.Context(), nil, []fwksched.Endpoint{ep})
		require.Len(t, kept, 1, "600 in-flight tokens fit the configured token limit")
	})
}

// engineLimitDetector returns a detector and a function that returns what warnEngineLimit logged so far:
// the endpoint, the detector's limit, and the requests the engine runs and lets wait.
func engineLimitDetector(t *testing.T, params *apiConfig) (*detector, func() []string) {
	t.Helper()
	cfg, err := buildConfig(params)
	require.NoError(t, err)
	var mu sync.Mutex
	var warnings []string
	logger := funcr.NewJSON(func(obj string) {
		var entry struct {
			Msg              string `json:"msg"`
			Endpoint         string `json:"endpoint"`
			RequestLimit     int64  `json:"requestLimit"`
			EngineMaxNumSeqs int64  `json:"engineMaxNumSeqs"`
			EngineQueueCap   int64  `json:"engineQueueCap"`
		}
		if json.Unmarshal([]byte(obj), &entry) != nil || !strings.HasPrefix(entry.Msg, "Request limit is above") {
			return
		}
		mu.Lock()
		defer mu.Unlock()
		warnings = append(warnings, fmt.Sprintf("%s %d %d+%d", entry.Endpoint, entry.RequestLimit, entry.EngineMaxNumSeqs, entry.EngineQueueCap))
	}, funcr.Options{})
	return newDetector("engine-limit", *cfg, logger), func() []string {
		mu.Lock()
		defer mu.Unlock()
		return slices.Clone(warnings)
	}
}

// newLimitedEndpoint returns an endpoint whose engine runs maxNumSeqs requests and lets queueCap wait.
func newLimitedEndpoint(name string, maxNumSeqs, queueCap *int64) fwksched.Endpoint {
	endpoint := fwksched.NewEndpoint(&datalayer.EndpointMetadata{
		ID:     types.NamespacedName{Name: name, Namespace: "ns"},
		Labels: map[string]string{"pod": name},
	}, nil, nil)
	endpoint.Put(engineCapacityKey(), &attrenginecapacity.EngineCapacity{MaxNumSeqs: maxNumSeqs, MaxQueuedRequests: queueCap})
	return endpoint
}

func TestDetector_Filter_EngineLimit(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name                 string
		params               apiConfig
		maxNumSeqs, queueCap *int64
		want                 []string
	}{
		{name: "above", params: apiConfig{MaxConcurrency: ptr.To[int64](13)}, maxNumSeqs: ptr.To[int64](4), queueCap: ptr.To[int64](5), want: []string{"ns/small 13 4+5"}},
		{name: "equal", params: apiConfig{MaxConcurrency: ptr.To[int64](9)}, maxNumSeqs: ptr.To[int64](4), queueCap: ptr.To[int64](5)},
		{name: "above_with_headroom", params: apiConfig{MaxConcurrency: ptr.To[int64](8), Headroom: ptr.To(0.25)}, maxNumSeqs: ptr.To[int64](4), queueCap: ptr.To[int64](5), want: []string{"ns/small 10 4+5"}},
		{name: "no_queue", params: apiConfig{MaxConcurrency: ptr.To[int64](5)}, maxNumSeqs: ptr.To[int64](4), queueCap: ptr.To[int64](0), want: []string{"ns/small 5 4+0"}},
		{name: "accepts_nothing", params: apiConfig{MaxConcurrency: ptr.To[int64](13)}, maxNumSeqs: ptr.To[int64](0), queueCap: ptr.To[int64](0), want: []string{"ns/small 13 0+0"}},
		{name: "negative_running_requests", params: apiConfig{MaxConcurrency: ptr.To[int64](math.MaxInt64)}, maxNumSeqs: ptr.To[int64](-1), queueCap: ptr.To[int64](5)},
		{name: "negative_queue_cap", params: apiConfig{MaxConcurrency: ptr.To[int64](13)}, maxNumSeqs: ptr.To[int64](4), queueCap: ptr.To[int64](-1)},
		{name: "shares_overflow", params: apiConfig{MaxConcurrency: ptr.To[int64](math.MaxInt64), DynamicBudget: ptr.To(true), ExpectedReplicas: ptr.To(2)}, maxNumSeqs: ptr.To[int64](4), queueCap: ptr.To[int64](5), want: []string{fmt.Sprintf("ns/small %d 4+5", int64(math.MaxInt64))}},
		{name: "headroom_overflow", params: apiConfig{MaxConcurrency: ptr.To[int64](13), Headroom: ptr.To(1e300)}, maxNumSeqs: ptr.To[int64](4), queueCap: ptr.To[int64](5), want: []string{fmt.Sprintf("ns/small %d 4+5", int64(math.MaxInt64))}},
		{name: "running_requests_unknown", params: apiConfig{MaxConcurrency: ptr.To[int64](13)}, queueCap: ptr.To[int64](5)},
		{name: "override", params: apiConfig{MaxConcurrency: ptr.To[int64](13), EndpointOverrides: []apiEndpointOverride{{
			LabelSelector: metav1.LabelSelector{MatchLabels: map[string]string{"pod": "small"}}, MaxConcurrency: ptr.To[int64](6),
		}}}, maxNumSeqs: ptr.To[int64](4), queueCap: ptr.To[int64](5)},
		{name: "engine_derived", maxNumSeqs: ptr.To[int64](4), queueCap: ptr.To[int64](0)},
		{name: "engine_derived_with_headroom", params: apiConfig{Headroom: ptr.To(0.5)}, maxNumSeqs: ptr.To[int64](4), queueCap: ptr.To[int64](1), want: []string{"ns/small 6 4+1"}},
		{name: "queue_cap_unknown", params: apiConfig{MaxConcurrency: ptr.To[int64](13)}, maxNumSeqs: ptr.To[int64](4)},
		{name: "queue_cap_saturated", params: apiConfig{MaxConcurrency: ptr.To[int64](13)}, maxNumSeqs: ptr.To[int64](4), queueCap: ptr.To[int64](math.MaxInt64)},
		{name: "tokens_mode", params: apiConfig{ConcurrencyMode: ptr.To(modeTokens), MaxConcurrency: ptr.To[int64](13)}, maxNumSeqs: ptr.To[int64](4), queueCap: ptr.To[int64](5)},
		{name: "oversubscribed_budget", params: apiConfig{MaxConcurrency: ptr.To[int64](8), DynamicBudget: ptr.To(true), ExpectedReplicas: ptr.To(1), BudgetOversubscription: ptr.To(1.5)}, maxNumSeqs: ptr.To[int64](4), queueCap: ptr.To[int64](5), want: []string{"ns/small 12 4+5"}},
		{name: "shares_rounded_up", params: apiConfig{MaxConcurrency: ptr.To[int64](9), DynamicBudget: ptr.To(true), ExpectedReplicas: ptr.To(2)}, maxNumSeqs: ptr.To[int64](4), queueCap: ptr.To[int64](5), want: []string{"ns/small 10 4+5"}},
		{name: "shares_equal", params: apiConfig{MaxConcurrency: ptr.To[int64](8), DynamicBudget: ptr.To(true), ExpectedReplicas: ptr.To(2)}, maxNumSeqs: ptr.To[int64](4), queueCap: ptr.To[int64](4)},
		{name: "hybrid_mode", params: apiConfig{ConcurrencyMode: ptr.To(modeHybrid), MaxConcurrency: ptr.To[int64](13)}, maxNumSeqs: ptr.To[int64](4), queueCap: ptr.To[int64](5), want: []string{"ns/small 13 4+5"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			d, warnings := engineLimitDetector(t, &tt.params)
			for range 2 {
				d.Filter(t.Context(), nil, []fwksched.Endpoint{newLimitedEndpoint("small", tt.maxNumSeqs, tt.queueCap)})
			}
			require.Equal(t, tt.want, warnings())
		})
	}
}

// TestDetector_Filter_EngineLimitOfMixedPool logs once for each distinct number of requests that an
// engine accepts, also for a larger engine behind a smaller one.
func TestDetector_Filter_EngineLimitOfMixedPool(t *testing.T) {
	t.Parallel()

	d, warnings := engineLimitDetector(t, &apiConfig{MaxConcurrency: ptr.To[int64](20)})
	pool := make([]fwksched.Endpoint, 0, 5)
	for _, seqs := range []int64{8, 10, 16, 4, 8} {
		pool = append(pool, newLimitedEndpoint(fmt.Sprintf("slots-%d", seqs), &seqs, ptr.To[int64](5)))
	}
	for range 2 {
		d.Filter(t.Context(), nil, pool)
	}
	require.Equal(t, []string{"ns/slots-8 20 8+5", "ns/slots-10 20 10+5", "ns/slots-4 20 4+5"}, warnings())
}

// engineCapacityKey returns the EngineCapacity key the detector reads when the extractor
// instance keeps its default name.
func engineCapacityKey() fwkplugin.DataKey {
	return attrenginecapacity.EngineCapacityAttributeKey.WithNonEmptyProducerName(attrenginecapacity.EngineCapacityExtractorType)
}

// capacityGaugeValue reads the llm_d_epp_flow_control_detector_capacity series for the given
// detector, stage and unit. It returns -1 when the series is absent.
func capacityGaugeValue(t *testing.T, detectorName, stage, unit string) float64 {
	t.Helper()
	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	for _, f := range families {
		if f.GetName() != "llm_d_epp_flow_control_detector_capacity" {
			continue
		}
		for _, m := range f.GetMetric() {
			got := map[string]string{}
			for _, l := range m.GetLabel() {
				got[l.GetName()] = l.GetValue()
			}
			if got["detector"] == detectorName && got["stage"] == stage && got["unit"] == unit {
				return m.GetGauge().GetValue()
			}
		}
	}
	return -1 // Series absent.
}

func TestDetector_ReservationsBoundSaturation(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name       string
		configJSON string
		want       bool
	}{
		{
			name:       "default_requests_mode",
			configJSON: `{}`,
			want:       true,
		},
		{
			name:       "explicit_requests_mode",
			configJSON: `{"concurrencyMode":"requests"}`,
			want:       true,
		},
		{
			name:       "tokens_mode",
			configJSON: `{"concurrencyMode":"tokens"}`,
			want:       false,
		},
		{
			name:       "hybrid_mode",
			configJSON: `{"concurrencyMode":"hybrid"}`,
			want:       false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			p, err := ConcurrencyDetectorFactory("test-detector",
				fwkplugin.StrictDecoder([]byte(tc.configJSON)),
				fwkplugin.NewEppHandle(t.Context(), func() []types.NamespacedName { return nil }))
			require.NoError(t, err)

			bounded, ok := p.(flowcontrol.ReservationBoundedDetector)
			require.True(t, ok, "concurrency detector must implement ReservationBoundedDetector")
			require.Equal(t, tc.want, bounded.ReservationsBoundSaturation())
		})
	}
}

// TestDetector_EndpointCapacity covers the EndpointCapacityReporter breakdown: the sum of
// resolved capacity per unit, bucketed by the source each limit resolved from. A single pool
// cannot populate all four sources at once - an explicitly configured pool-level limit wins
// over the engine value for every non-overridden endpoint - so the two scenarios cover the
// override plus engine and default sources, and the override plus explicit-config sources.
func TestDetector_EndpointCapacity(t *testing.T) {
	t.Parallel()

	seqs := int64(256)

	t.Run("engine and default sources", func(t *testing.T) {
		t.Parallel()
		cfg, err := buildConfig(&apiConfig{
			EndpointOverrides: []apiEndpointOverride{{
				LabelSelector:       metav1.LabelSelector{MatchLabels: map[string]string{"gpu": "big"}},
				MaxConcurrency:      ptr.To[int64](30),
				MaxTokenConcurrency: ptr.To[int64](3000),
			}},
		})
		require.NoError(t, err)
		d := newDetector("capacity-reporter-defaults", *cfg, logr.Discard())

		reg := newLocalRegistry()
		overrideEp := &liveEndpoint{
			metadata: &datalayer.EndpointMetadata{
				ID:     types.NamespacedName{Name: "big", Namespace: "default"},
				Labels: map[string]string{"gpu": "big"},
			},
			reg: reg,
			id:  fullEndpointName("big"),
		}
		engineEp := &liveEndpoint{
			metadata:       &datalayer.EndpointMetadata{ID: types.NamespacedName{Name: "engine", Namespace: "default"}},
			reg:            reg,
			id:             fullEndpointName("engine"),
			engineCapacity: &attrenginecapacity.EngineCapacity{MaxNumSeqs: &seqs},
		}
		plainEp := newFakeEndpoint(reg, "plain")

		requests, tokensBySource := d.EndpointCapacity([]datalayer.Endpoint{overrideEp, engineEp, plainEp, nil})
		require.Equal(t, int64(30), requests[flowcontrol.CapacitySourceOverride])
		require.Equal(t, int64(256), requests[flowcontrol.CapacitySourceEngine])
		require.Zero(t, requests[flowcontrol.CapacitySourceConfig])
		require.Equal(t, int64(100), requests[flowcontrol.CapacitySourceDefault], "the plain endpoint takes the built-in default")

		require.Equal(t, int64(3000), tokensBySource[flowcontrol.CapacitySourceOverride])
		require.Zero(t, tokensBySource[flowcontrol.CapacitySourceEngine], "the token limit never resolves from the engine")
		require.Zero(t, tokensBySource[flowcontrol.CapacitySourceConfig])
		require.Equal(t, int64(2000000), tokensBySource[flowcontrol.CapacitySourceDefault], "two endpoints at the built-in token default")
	})

	t.Run("override and explicit config sources", func(t *testing.T) {
		t.Parallel()
		cfg, err := buildConfig(&apiConfig{
			MaxConcurrency:      ptr.To[int64](10),
			MaxTokenConcurrency: ptr.To[int64](1000),
			EndpointOverrides: []apiEndpointOverride{{
				LabelSelector:  metav1.LabelSelector{MatchLabels: map[string]string{"gpu": "big"}},
				MaxConcurrency: ptr.To[int64](30),
			}},
		})
		require.NoError(t, err)
		d := newDetector("capacity-reporter-config", *cfg, logr.Discard())

		reg := newLocalRegistry()
		overrideEp := &liveEndpoint{
			metadata: &datalayer.EndpointMetadata{
				ID:     types.NamespacedName{Name: "big", Namespace: "default"},
				Labels: map[string]string{"gpu": "big"},
			},
			reg: reg,
			id:  fullEndpointName("big"),
		}
		engineEp := &liveEndpoint{
			metadata:       &datalayer.EndpointMetadata{ID: types.NamespacedName{Name: "engine", Namespace: "default"}},
			reg:            reg,
			id:             fullEndpointName("engine"),
			engineCapacity: &attrenginecapacity.EngineCapacity{MaxNumSeqs: &seqs},
		}

		requests, tokensBySource := d.EndpointCapacity([]datalayer.Endpoint{overrideEp, engineEp})
		// The override entry sets the request limit only; its token limit falls to the
		// configured pool value, as does the engine endpoint's request limit: explicit
		// configuration wins over the engine value.
		require.Equal(t, int64(30), requests[flowcontrol.CapacitySourceOverride])
		require.Zero(t, requests[flowcontrol.CapacitySourceEngine])
		require.Equal(t, int64(10), requests[flowcontrol.CapacitySourceConfig])
		require.Zero(t, requests[flowcontrol.CapacitySourceDefault])

		require.Zero(t, tokensBySource[flowcontrol.CapacitySourceOverride])
		require.Zero(t, tokensBySource[flowcontrol.CapacitySourceEngine])
		require.Equal(t, int64(2000), tokensBySource[flowcontrol.CapacitySourceConfig])
		require.Zero(t, tokensBySource[flowcontrol.CapacitySourceDefault])
	})

	t.Run("empty pool reports zero for every source", func(t *testing.T) {
		t.Parallel()
		cfg, err := buildConfig(&apiConfig{})
		require.NoError(t, err)
		d := newDetector("capacity-reporter-empty", *cfg, logr.Discard())

		requests, tokensBySource := d.EndpointCapacity(nil)
		require.Len(t, requests, 4)
		require.Len(t, tokensBySource, 4)
		for _, source := range []flowcontrol.CapacitySource{
			flowcontrol.CapacitySourceOverride,
			flowcontrol.CapacitySourceEngine,
			flowcontrol.CapacitySourceConfig,
			flowcontrol.CapacitySourceDefault,
		} {
			require.Zero(t, requests[source])
			require.Zero(t, tokensBySource[source])
		}
	})
}

func TestDetector_StageHolds(t *testing.T) {
	for _, mode := range []concurrencyMode{modeRequests, modeHybrid} {
		t.Run(string(mode), func(t *testing.T) {
			d := newDetector(t.Name(), config{mode: mode, maxConcurrency: 8, maxTokenConcurrency: 100}, logr.Discard())
			ctx := flowcontrol.WithSaturationStage(t.Context(), "decode")
			eps := []datalayer.Endpoint{newFakeEndpoint(newLocalRegistry(), "idle")}
			check := func(with, without float64, changes ...bool) {
				t.Helper()
				require.NotContains(t, changes, false)
				require.Equal(t, with, d.Saturation(ctx, eps))
				require.Equal(t, without, d.Saturation(flowcontrol.WithoutStageHolds(ctx), eps))
				require.Equal(t, without, d.Saturation(flowcontrol.WithSaturationStage(ctx, "prefill"), eps))
			}
			check(.125, .125, !d.AcquireHold("", "decode"), d.ReserveDispatch("a"), d.AcquireHold("a", "decode"), !d.AcquireHold("a", "decode"))
			check(.125, 0, d.ReleaseDispatch("a"))
			check(.25, .125, d.AcquireHold("b", "decode"), d.ReserveDispatch("b"))
			require.Equal(t, .25, d.Saturation(t.Context(), eps))
			check(.25, .125, d.ReleaseHold("b", "decode"))
			check(.125, 0, d.ReleaseDispatch("b"), !d.ReleaseHold("a", "prefill"))
			check(0, 0, d.ReleaseHold("a", "decode"), !d.ReleaseHold("a", "decode"))
			require.Empty(t, d.claims.requests)
			require.NoError(t, d.SetRunAheadLimit("decode", 2))
			check(.2, .125, d.AcquireHold("a", "decode"), d.ReserveDispatch("r"))
			d.SetPeerDemand(&fakePeers{dispatching: 1, current: true})
			check(.3, .25)
			require.Equal(t, .375, d.Saturation(flowcontrol.WithoutRunAhead(ctx), eps))
		})
	}
}
func TestDetector_RunAheadConfigAndReadOrder(t *testing.T) {
	t.Run("share_is_rounded_down", func(t *testing.T) { checkBudget(t, 3, 9, 3, 7, .6, 0, 1) })
	t.Run("limit_below_the_replica_count_is_zero", func(t *testing.T) { checkBudget(t, 3, 9, 3, 2, 1, 0, 1) })
	for limit, mode := range map[int64]concurrencyMode{0: modeTokens, 2: modeTokens, -1: modeRequests, math.MaxInt32 + 1: modeRequests} {
		require.Error(t, newDetector("test", config{mode: mode}, logr.Discard()).SetRunAheadLimit(flowcontrol.SaturationStageDecode, limit))
	}
	t.Run("placed_during_read", func(t *testing.T) {
		d := newDetector("test", config{mode: modeRequests, maxConcurrency: 8}, logr.Discard())
		require.True(t, d.ReserveDispatch("r"))
		ep := datalayer.NewEndpoint(&datalayer.EndpointMetadata{}, nil)
		ep.GetAttributes().Put(attrconcurrency.InFlightLoadDataKey, &datalayer.DynamicAttribute{Get: func() datalayer.Cloneable {
			require.False(t, d.transitionMu.TryLock())
			ep.GetAttributes().Put(attrconcurrency.InFlightLoadDataKey, &attrconcurrency.InFlightLoad{Requests: 1})
			require.True(t, d.ReleaseDispatch("r"))
			return &attrconcurrency.InFlightLoad{}
		}})
		d.WithLoadTransition(func() { require.False(t, d.transitionMu.TryRLock()) })
		require.Equal(t, .125, d.Saturation(t.Context(), []datalayer.Endpoint{ep}), "while placing")
		require.Equal(t, .125, d.Saturation(t.Context(), []datalayer.Endpoint{ep}), "after placing")
	})
}
func TestFilter_DynamicBudgetZeroCapacity(t *testing.T) {
	t.Run("zero_load_1", func(t *testing.T) { checkBudget(t, 2, 0, 1, 2, 1, 0, 0) })
	t.Run("zero_load_0", func(t *testing.T) { checkBudget(t, 2, 0, 0, 2, 1, 0, 0) })
	t.Run("unit_idle", func(t *testing.T) { checkBudget(t, 2, 1, 0, 2, 0, 1, 1) })
	t.Run("unit_busy", func(t *testing.T) { checkBudget(t, 2, 1, 1, 2, .5, 0, 1) })
	for name, limit := range map[string]int64{"hybrid_mixed_zero": 0, "hybrid_mixed_run_ahead": 2} {
		t.Run(name, func(t *testing.T) {
			reg := newLocalRegistry()
			zero, busy := newFakeEndpoint(reg, "zero").(*liveEndpoint), newFakeEndpoint(reg, "busy")
			zero.engineCapacity = &attrenginecapacity.EngineCapacity{MaxNumSeqs: new(int64)}
			reg.update(busy.GetMetadata().ID.String(), func(l *attrconcurrency.InFlightLoad) { l.Requests, l.Tokens = 1, 100 })
			d := newDetector(t.Name(), config{mode: modeHybrid, maxConcurrency: 8, maxTokenConcurrency: 100, failClosed: true}, logr.Discard())
			require.NoError(t, d.SetRunAheadLimit(flowcontrol.SaturationStageDecode, limit))
			ctx := flowcontrol.WithSaturationStage(t.Context(), flowcontrol.SaturationStageDecode)
			require.Equal(t, 1.0, d.Saturation(ctx, []datalayer.Endpoint{zero, busy}))
		})
	}
}

func TestDetector_HybridAtCeiling(t *testing.T) {
	d := newDetector(t.Name(), config{
		mode: modeHybrid, maxConcurrency: 8, maxTokenConcurrency: 100, headroom: 0.2, failClosed: true,
	}, logr.Discard())
	require.NoError(t, d.SetRunAheadLimit(flowcontrol.SaturationStageDecode, 1))
	ctx := flowcontrol.WithSaturationStage(t.Context(), flowcontrol.SaturationStageDecode)
	loads := []attrconcurrency.InFlightLoad{{Requests: 9, Tokens: 9}, {Requests: 9, Tokens: 9}, {Requests: 1, Tokens: 84}}
	eps := make([]datalayer.Endpoint, len(loads))
	for i, load := range loads {
		eps[i] = datalayer.NewEndpoint(&datalayer.EndpointMetadata{}, nil)
		eps[i].GetAttributes().Put(attrconcurrency.InFlightLoadDataKey, &load)
	}
	// Rounding (27/25 + 27/25 + 84/100) / 3 below 1 would admit prefill.
	assert.Equal(t, 1.0, d.Saturation(ctx, eps))
	assert.Equal(t, 1.03, d.Saturation(flowcontrol.WithoutRunAhead(ctx), eps))
}

func TestDetector_HybridLargeCapacity(t *testing.T) {
	cfg, err := buildConfig(&apiConfig{
		ConcurrencyMode: ptr.To(modeHybrid),
		MaxConcurrency:  ptr.To[int64](1),
		EndpointOverrides: []apiEndpointOverride{{
			LabelSelector:  metav1.LabelSelector{MatchLabels: map[string]string{"gpu": "big"}},
			MaxConcurrency: ptr.To[int64](1 << 62),
		}},
	})
	require.NoError(t, err)
	reg := newLocalRegistry()
	big := newFakeEndpoint(reg, "big")
	big.GetMetadata().Labels = map[string]string{"gpu": "big"}
	eps := make([]datalayer.Endpoint, 1, 4)
	eps[0] = big
	for _, name := range []string{"a", "b", "c"} {
		reg.update(fullEndpointName(name), func(l *attrconcurrency.InFlightLoad) { l.Requests = 1 })
		eps = append(eps, newFakeEndpoint(reg, name))
	}
	d := newDetector(t.Name(), *cfg, logr.Discard())
	ctx := flowcontrol.WithSaturationStage(t.Context(), flowcontrol.SaturationStageDecode)
	assert.Equal(t, .75, d.Saturation(ctx, eps))
	require.NoError(t, d.SetRunAheadLimit(flowcontrol.SaturationStageDecode, 0))
	assert.Equal(t, .75, d.Saturation(ctx, eps))
	require.NoError(t, d.SetRunAheadLimit(flowcontrol.SaturationStageDecode, 2))
	assert.Equal(t, .75, d.Saturation(flowcontrol.WithoutRunAhead(ctx), eps))
	assert.Equal(t, .5, d.Saturation(ctx, eps))

	// Two overrides exceed int64 in aggregate. The aggregate ratio dominates the mean.
	full := newFakeEndpoint(reg, "full")
	full.GetMetadata().Labels = big.GetMetadata().Labels
	reg.update(fullEndpointName("full"), func(l *attrconcurrency.InFlightLoad) { l.Requests = 1 << 62 })
	assert.Equal(t, .5, d.Saturation(ctx, []datalayer.Endpoint{big, full, newFakeEndpoint(reg, "idle")}))
}

func checkBudget(t *testing.T, replicas int, capacity, load, limit int64, saturation float64, normal, continued int) {
	ep := newStubSchedulingEndpoint(newLocalRegistry(), "x")
	live := newFakeEndpoint(ep.reg, "x").(*liveEndpoint)
	ep.engineCapacity = &attrenginecapacity.EngineCapacity{MaxNumSeqs: &capacity}
	live.engineCapacity = ep.engineCapacity
	d := newBudgetDetector(t, config{mode: modeRequests, dynamicBudget: true, budgetOversubscription: 1, failClosed: true, maxConcurrency: 100}, &fakeReplicaCounter{count: replicas, ok: true}, fakeLocalLoad{ep.id: load})
	require.NoError(t, d.SetRunAheadLimit(flowcontrol.SaturationStageDecode, limit))
	ctx := flowcontrol.WithSaturationStage(t.Context(), flowcontrol.SaturationStageDecode)
	require.Equal(t, saturation, d.Saturation(ctx, []datalayer.Endpoint{live}))
	require.Len(t, d.Filter(ctx, nil, []fwksched.Endpoint{ep}), normal)
	require.Len(t, d.Filter(flowcontrol.WithAdmittedDecodeContinuation(ctx), nil, []fwksched.Endpoint{ep}), continued)
}
func TestFilter_Continuation(t *testing.T) {
	for name, tc := range map[string]struct {
		mode                                        concurrencyMode
		limit, capacity, requests, tokens, incoming int64
		pods, normal, continued                     int
		queue                                       *int64
		warnings                                    []string
	}{
		"unset": {modeRequests, -1, 8, 8, 50, 2, 3, 0, 0, nil, nil}, "hybrid_unset": {modeHybrid, -1, 8, 8, 50, 2, 3, 0, 0, nil, nil},
		"nearest": {modeRequests, 0, 8, 8, 50, 2, 3, 0, 1, nil, nil}, "hybrid_nearest": {modeHybrid, 0, 8, 8, 50, 2, 3, 0, 1, nil, nil},
		"allowance": {modeRequests, 2, 8, 8, 50, 2, 3, 0, 2, nil, nil}, "hybrid_allowance": {modeHybrid, 2, 8, 8, 50, 2, 3, 0, 2, nil, nil},
		"tokens": {modeTokens, -1, 8, 8, 50, 2, 3, 3, 3, nil, nil}, "tokens_veto": {modeTokens, -1, 8, 8, 99, 2, 1, 0, 0, nil, nil},
		"zero": {modeRequests, 0, 0, 0, 0, 0, 1, 0, 0, nil, nil}, "zero_plus": {modeRequests, 2, 0, 0, 0, 0, 1, 0, 0, new(int64), nil},
		"negcap": {modeRequests, 2, -1, 0, 0, 0, 1, 0, 0, nil, nil}, "neg_input": {modeHybrid, 2, 8, 8, 100, -1, 1, 0, 0, nil, nil},
		"hybrid_veto": {modeHybrid, 2, 8, 8, 99, 2, 1, 0, 0, new(int64), nil}, "hybrid_exact": {modeHybrid, 2, 8, 8, 98, 2, 1, 0, 1, nil, nil},
		"max_requests": {modeRequests, math.MaxInt32, 8, math.MaxInt64, 0, 0, 1, 0, 1, nil, nil}, "max_hybrid": {modeHybrid, 2, 8, math.MaxInt64, 50, 2, 1, 0, 1, nil, nil},
		"wrap_hybrid": {modeHybrid, 2, 8, 8, 99, math.MaxInt64, 1, 0, 0, nil, nil}, "wrap_tokens": {modeTokens, -1, 8, 0, 99, math.MaxInt64, 1, 0, 0, nil, nil},
		"idle_oversized":                           {modeTokens, -1, 8, 0, 0, math.MaxInt64, 1, 1, 1, nil, nil},
		"limit_2_exceeds_8_0":                      {modeRequests, 2, 8, 8, 0, 0, 1, 0, 1, new(int64), []string{"default/x 10 8+0"}},
		"limit_0_post_load_exceeds_8_0":            {modeRequests, 0, 8, 8, 0, 0, 1, 0, 1, new(int64), []string{"default/x 9 8+0"}},
		"accepts_allowance_then_post_load_exceeds": {modeRequests, 2, 8, 8, 0, 0, 1, 0, 1, new(int64(2)), []string{"default/x 11 8+2"}},
	} {
		t.Run(name, func(t *testing.T) {
			d, warnings := engineLimitDetector(t, &apiConfig{ConcurrencyMode: &tc.mode, MaxTokenConcurrency: new(int64(100)), FailOpen: new(false)})
			stage := flowcontrol.SaturationStageDecode
			if tc.limit >= 0 {
				require.NoError(t, d.SetRunAheadLimit(stage, tc.limit))
			}
			reg, eps := newLocalRegistry(), make([]fwksched.Endpoint, tc.pods+1)
			for i, id := range []string{"x", "y", "z"}[:tc.pods] {
				ep := newStubSchedulingEndpoint(reg, id)
				ep.engineCapacity = &attrenginecapacity.EngineCapacity{MaxNumSeqs: &tc.capacity, MaxQueuedRequests: tc.queue}
				ep.incomingTokens, eps[i+1] = tc.incoming, ep
				reg.update(ep.id, func(l *attrconcurrency.InFlightLoad) { l.Requests, l.Tokens = tc.requests+int64(i), tc.tokens })
			}
			ctx := flowcontrol.WithAdmittedDecodeContinuation(t.Context())
			require.Equal(t, eps[1:1+tc.normal], d.Filter(t.Context(), nil, eps))
			if tc.queue != nil && *tc.queue > 0 {
				require.Len(t, d.Filter(ctx, nil, eps), 1)
				driveLoad(ctx, reg, d, "x", 2)
			}
			require.Empty(t, warnings())
			var wg sync.WaitGroup
			for range 8 {
				wg.Go(func() { assert.Len(t, d.Filter(ctx, nil, eps), tc.continued) })
			}
			d.AcquireHold("held", stage)
			d.Saturation(flowcontrol.WithSaturationStage(ctx, stage), []datalayer.Endpoint{newFakeEndpoint(reg, "x")})
			d.ReleaseHold("held", stage)
			wg.Wait()
			require.Equal(t, eps[1:1+tc.continued], d.Filter(ctx, nil, eps))
			require.Equal(t, tc.warnings, warnings())
		})
	}
}
