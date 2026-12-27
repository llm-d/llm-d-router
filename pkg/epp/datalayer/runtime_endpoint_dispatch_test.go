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

package datalayer

import (
	"context"
	"errors"
	"sync/atomic"
	"testing"
	"time"

	promtestutil "github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	extmocks "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/mocks"
	datasourcemocks "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/mocks"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/notifications"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

// TestNewEndpointDispatchesEventWithNoPollers verifies that endpoint lifecycle
// events are dispatched to EndpointSource even when no PollingDataSource is configured.
// Regression test for: endpoint-notification-source silently drops events when
// no PollingDataSource is present (NewEndpoint returned early before dispatchEndpointEvent).
func TestNewEndpointDispatchesEventWithNoPollers(t *testing.T) {
	extractor := extmocks.NewEndpointExtractor("test-extractor")
	epSrc := notifications.NewEndpointDataSource(notifications.EndpointNotificationSourceType, "ep-source")

	r := NewRuntime(1)
	logger := newTestLogger(t)
	cfg := &Config{
		Sources: []DataSourceConfig{
			{
				Plugin:     epSrc,
				Extractors: []fwkplugin.Plugin{extractor},
			},
		},
	}
	assert.NoError(t, r.Configure(cfg, logger))

	pod := &fwkdl.EndpointMetadata{
		ID:      types.NamespacedName{Name: "pod1", Namespace: "default"},
		Address: "1.2.3.4:5678",
	}

	endpoint := r.NewEndpoint(context.Background(), pod)
	assert.NotNil(t, endpoint, "NewEndpoint should return a valid endpoint")

	events := extractor.GetEvents()
	require.Len(t, events, 1, "EndpointExtractor should receive EventAddOrUpdate from NewEndpoint")
	assert.Equal(t, fwkdl.EventAddOrUpdate, events[0].Type)

	r.ReleaseEndpoint(endpoint)

	events = extractor.GetEvents()
	require.Len(t, events, 2, "EndpointExtractor should receive EventDelete from ReleaseEndpoint")
	assert.Equal(t, fwkdl.EventDelete, events[1].Type)
}

func TestReleaseEndpointContinuesWhenPublisherEndpointIsMissing(t *testing.T) {
	extractor := extmocks.NewEndpointExtractor("test-extractor")
	epSrc := notifications.NewEndpointDataSource(notifications.EndpointNotificationSourceType, "ep-source")

	r := NewRuntime(1)
	logger := newTestLogger(t)
	cfg := &Config{
		Sources: []DataSourceConfig{
			{
				Plugin:     epSrc,
				Extractors: []fwkplugin.Plugin{extractor},
			},
		},
	}
	require.NoError(t, r.Configure(cfg, logger))

	endpoint := r.NewEndpoint(context.Background(), &fwkdl.EndpointMetadata{
		ID:      types.NamespacedName{Name: "pod1", Namespace: "default"},
		Address: "1.2.3.4:5678",
	})
	require.NotNil(t, endpoint)

	r.crossReplicaPub = &crossReplicaPublisher{syncer: &fakeSyncer{}}
	r.ReleaseEndpoint(endpoint)

	events := extractor.GetEvents()
	require.Len(t, events, 2, "publisher miss must not skip endpoint cleanup")
	assert.Equal(t, fwkdl.EventDelete, events[1].Type)
}

func TestUpdateEndpointDispatchesEvent(t *testing.T) {
	extractor := extmocks.NewEndpointExtractor("test-extractor")
	epSrc := notifications.NewEndpointDataSource(notifications.EndpointNotificationSourceType, "ep-source")

	r := NewRuntime(1)
	logger := newTestLogger(t)
	cfg := &Config{
		Sources: []DataSourceConfig{
			{
				Plugin:     epSrc,
				Extractors: []fwkplugin.Plugin{extractor},
			},
		},
	}
	require.NoError(t, r.Configure(cfg, logger))

	endpoint := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID:      types.NamespacedName{Name: "pod1", Namespace: "default"},
		Address: "1.2.3.4",
	}, nil)
	endpoint.UpdateMetadata(&fwkdl.EndpointMetadata{
		ID:      types.NamespacedName{Name: "pod1", Namespace: "default"},
		Address: "5.6.7.8",
	})

	r.UpdateEndpoint(context.Background(), endpoint)

	events := extractor.GetEvents()
	require.Len(t, events, 1, "EndpointExtractor should receive EventAddOrUpdate from UpdateEndpoint")
	assert.Equal(t, fwkdl.EventAddOrUpdate, events[0].Type)
	assert.Equal(t, "5.6.7.8", events[0].Endpoint.GetMetadata().Address)
}

// TestUpdateEndpointRecordsExtractErrorMetric verifies that a failing endpoint
// extractor increments datalayer_extract_errors_total with the source and
// extractor type labels, mirroring the http polling path's recording contract.
func TestUpdateEndpointRecordsExtractErrorMetric(t *testing.T) {
	metrics.Reset()
	extractor := extmocks.NewEndpointExtractor("failing-extractor").WithExtractError(errors.New("extract failed"))
	epSrc := notifications.NewEndpointDataSource(notifications.EndpointNotificationSourceType, "ep-source")

	r := NewRuntime(1)
	logger := newTestLogger(t)
	cfg := &Config{
		Sources: []DataSourceConfig{
			{
				Plugin:     epSrc,
				Extractors: []fwkplugin.Plugin{extractor},
			},
		},
	}
	require.NoError(t, r.Configure(cfg, logger))

	endpoint := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID:      types.NamespacedName{Name: "pod1", Namespace: "default"},
		Address: "1.2.3.4",
	}, nil)
	r.UpdateEndpoint(context.Background(), endpoint)

	assert.Equal(t, 1.0, promtestutil.ToFloat64(
		metrics.LlmdDataLayerExtractErrorsTotal.WithLabelValues(epSrc.TypedName().Type, extractor.TypedName().Type)),
		"failing endpoint extractor should record one extract error")
}

// TestUpdateEndpointRecoversPanickingExtractor verifies that a panicking
// endpoint extractor is recovered, recorded in datalayer_extract_errors_total,
// and neither stops the dispatch loop nor escapes the process.
func TestUpdateEndpointRecoversPanickingExtractor(t *testing.T) {
	metrics.Reset()
	panicking := extmocks.NewEndpointExtractor("panicking").WithExtractPanic("boom")
	working := extmocks.NewEndpointExtractor("working").WithType("mock-endpoint-extractor-working")
	epSrc := notifications.NewEndpointDataSource(notifications.EndpointNotificationSourceType, "ep-source")

	r := NewRuntime(1)
	logger := newTestLogger(t)
	cfg := &Config{
		Sources: []DataSourceConfig{
			{
				Plugin:     epSrc,
				Extractors: []fwkplugin.Plugin{panicking, working},
			},
		},
	}
	require.NoError(t, r.Configure(cfg, logger))

	endpoint := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID:      types.NamespacedName{Name: "pod1", Namespace: "default"},
		Address: "1.2.3.4",
	}, nil)

	assert.NotPanics(t, func() { r.UpdateEndpoint(context.Background(), endpoint) },
		"a panicking extractor must not escape the dispatch loop")

	assert.Equal(t, 1.0, promtestutil.ToFloat64(
		metrics.LlmdDataLayerExtractErrorsTotal.WithLabelValues(epSrc.TypedName().Type, panicking.TypedName().Type)),
		"the panic should be recorded as an extract error")

	events := working.GetEvents()
	require.Len(t, events, 1, "the dispatch loop must continue to the next extractor after the panic")
}

// startablePollingSource records the context its Start was called with.
type startablePollingSource struct {
	toggleSource
	startCtx context.Context
}

func (s *startablePollingSource) Interval() time.Duration { return time.Second }
func (s *startablePollingSource) Start(ctx context.Context) error {
	s.startCtx = ctx
	return nil
}

// TestRuntimeStartStartsPollingSources verifies that Start runs the background
// work of polling sources, including ones wrapped for a slower interval.
func TestRuntimeStartStartsPollingSources(t *testing.T) {
	src := &startablePollingSource{}
	r := NewRuntime(50 * time.Millisecond)
	require.NoError(t, r.Configure(&Config{Sources: []DataSourceConfig{{Plugin: src}}}, newTestLogger(t)))
	disp, ok := r.dispatchers.Get(src.TypedName().Name)
	require.True(t, ok)
	require.IsType(t, &intervalDispatcher{}, disp, "source should be wrapped so Start must unwrap it")

	ctx := context.Background()
	require.NoError(t, r.Start(ctx, nil))
	assert.Equal(t, ctx, src.startCtx)
}

// newCrossReplicaRuntime is a runtime with one polling source, polling at the
// default interval, and a cross-replica publisher over an idle syncer.
func newCrossReplicaRuntime(t *testing.T) (*Runtime, *datasourcemocks.MetricsDataSource) {
	t.Helper()
	source := datasourcemocks.NewDataSource(fwkplugin.TypedName{Type: "mock-source", Name: "mock-source"})
	r := NewRuntime(0)
	require.NoError(t, r.Configure(&Config{Sources: []DataSourceConfig{{Plugin: source}}}, newTestLogger(t)))
	r.crossReplicaPub = testCrossReplicaPublisher(&fakeSyncer{})
	return r, source
}

// TestNewEndpointLeavesNoPublisherRegistrationWhenCollectorIsHeld covers a
// NewEndpoint that overlaps a ReleaseEndpoint of the same endpoint: the release
// has deleted the cross-replica registration but not yet removed the collector.
func TestNewEndpointLeavesNoPublisherRegistrationWhenCollectorIsHeld(t *testing.T) {
	r, _ := newCrossReplicaRuntime(t)
	pod := &fwkdl.EndpointMetadata{
		ID:      types.NamespacedName{Name: "pod1", Namespace: "default"},
		Address: "1.2.3.4:5678",
	}
	key := pod.GetID()
	require.True(t, r.collectors.Register(key, NewCollector()), "the release in progress still holds the collector")

	require.Nil(t, r.NewEndpoint(context.Background(), pod), "the endpoint cannot be tracked while its collector is held")
	assert.Empty(t, r.crossReplicaPub.endpointSnapshot(), "a NewEndpoint that returns nil must not leave a cross-replica registration")

	_, removed := r.collectors.Remove(key)
	require.True(t, removed)
	endpoint := r.NewEndpoint(context.Background(), pod)
	require.NotNil(t, endpoint, "the retry after the release completes must track the endpoint")
	r.ReleaseEndpoint(endpoint)
}

// TestNewEndpointStopsItsCollectorWhenThePublisherHoldsTheEndpoint pins the
// rollback of the collector when the cross-replica publisher already holds the
// endpoint: the collector it started must be removed and must stop polling.
func TestNewEndpointStopsItsCollectorWhenThePublisherHoldsTheEndpoint(t *testing.T) {
	r, source := newCrossReplicaRuntime(t)
	pod := &fwkdl.EndpointMetadata{
		ID:      types.NamespacedName{Name: "pod1", Namespace: "default"},
		Address: "1.2.3.4:5678",
	}
	key := pod.GetID()
	require.True(t, r.crossReplicaPub.registerEndpoint(key), "the publisher holds the endpoint")

	require.Nil(t, r.NewEndpoint(context.Background(), pod), "the endpoint cannot be tracked while the publisher holds it")
	polls := atomic.LoadInt64(&source.CallCount)
	// A collector left running polls on every tick of the runtime's interval.
	time.Sleep(3 * r.pollingInterval)
	assert.Equal(t, polls, atomic.LoadInt64(&source.CallCount), "the collector must stop polling once NewEndpoint returns nil")
	_, held := r.collectors.Remove(key)
	assert.False(t, held, "the collector must not stay registered")

	_, err := r.crossReplicaPub.delete(context.Background(), key)
	require.NoError(t, err)
	endpoint := r.NewEndpoint(context.Background(), pod)
	require.NotNil(t, endpoint, "the retry after the publisher releases the endpoint must track it")
	r.ReleaseEndpoint(endpoint)
}

type gatedDeleteExtractor struct {
	*extmocks.EndpointExtractor
	gateID                  types.NamespacedName
	deleteSeen, allowDelete chan struct{}
}

func (e *gatedDeleteExtractor) Extract(ctx context.Context, ev fwkdl.EndpointEvent) error {
	if ev.Type == fwkdl.EventDelete && ev.Endpoint.GetMetadata().GetID() == e.gateID {
		e.deleteSeen <- struct{}{}
		<-e.allowDelete
	}
	return e.EndpointExtractor.Extract(ctx, ev)
}

func (e *gatedDeleteExtractor) gateRelease(r *Runtime, ep fwkdl.Endpoint, whileGated func()) {
	done := make(chan struct{})
	go func() { defer close(done); r.ReleaseEndpoint(ep) }()
	defer func() { <-done }()
	<-e.deleteSeen
	defer close(e.allowDelete)
	whileGated()
}

func newGatedClaimRuntime(t *testing.T, gateID types.NamespacedName, withPoller, withPublisher bool) (*Runtime, *gatedDeleteExtractor) {
	t.Helper()
	ext := &gatedDeleteExtractor{EndpointExtractor: extmocks.NewEndpointExtractor("gate"), gateID: gateID, deleteSeen: make(chan struct{}, 8), allowDelete: make(chan struct{})}
	sources := []DataSourceConfig{{Plugin: notifications.NewEndpointDataSource(notifications.EndpointNotificationSourceType, "ep-source"), Extractors: []fwkplugin.Plugin{ext}}}
	if withPoller {
		sources = append(sources, DataSourceConfig{Plugin: &datasourcemocks.MetricsDataSource{}})
	}
	r := NewTestRuntimeWithConfig(t, time.Second, &Config{Sources: sources}).(*Runtime)
	if withPublisher {
		r.crossReplicaPub = testCrossReplicaPublisher(&fakeSyncer{}, fakeContributor{key: "inflight:test"})
	}
	return r, ext
}

func TestReleaseEndpoint_ReservesSameIDUntilDeleteCompletes(t *testing.T) {
	for _, tt := range []struct {
		name                      string
		withPoller, withPublisher bool
	}{
		{"nil_publisher_with_polling", true, false},
		{"nil_publisher_without_polling", false, false},
		{"non_importing_publisher_with_polling", true, true},
		{"non_importing_publisher_without_polling", false, true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			oldMeta := &fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: "pod-0-rank-0"}, Address: "10.0.0.1"}
			newMeta := &fwkdl.EndpointMetadata{ID: oldMeta.ID, Address: "10.0.0.2"}
			r, ext := newGatedClaimRuntime(t, oldMeta.ID, tt.withPoller, tt.withPublisher)
			ctx := t.Context()
			oldEp := r.NewEndpoint(ctx, oldMeta)
			require.NotNil(t, oldEp)
			ext.gateRelease(r, oldEp, func() {
				assert.Nil(t, r.NewEndpoint(ctx, newMeta))
				r.ReleaseEndpoint(oldEp)
				otherEp := r.NewEndpoint(ctx, testEndpoint("pod-b").GetMetadata())
				require.NotNil(t, otherEp)
				r.ReleaseEndpoint(otherEp)
				require.Len(t, ext.GetEvents(), 3)
			})
			newEp := r.NewEndpoint(ctx, newMeta)
			require.NotNil(t, newEp)
			defer r.ReleaseEndpoint(newEp)
			ev := ext.GetEvents()
			require.Len(t, ev, 5)
			assert.Equal(t, []fwkdl.EventType{fwkdl.EventAddOrUpdate, fwkdl.EventDelete, fwkdl.EventAddOrUpdate}, []fwkdl.EventType{ev[0].Type, ev[3].Type, ev[4].Type})
			assert.Equal(t, []string{"10.0.0.1", "10.0.0.1", "10.0.0.2"}, []string{ev[0].Endpoint.GetMetadata().Address, ev[3].Endpoint.GetMetadata().Address, ev[4].Endpoint.GetMetadata().Address})
		})
	}
}

func TestReleaseEndpoint_OwnershipAndSyntheticClaims(t *testing.T) {
	meta := testEndpoint("pod-own").GetMetadata()
	r, ext := newGatedClaimRuntime(t, meta.ID, true, true)
	ctx := t.Context()
	assertHeld := func(want bool, events int) {
		t.Helper()
		_, held := r.collectors.m.Load(meta.ID)
		assert.Equal(t, want, held)
		assert.Equal(t, want, len(r.crossReplicaPub.endpointSnapshot()) == 1)
		assert.Len(t, ext.GetEvents(), events)
	}
	ext.gateRelease(r, fwkdl.NewEndpoint(meta, nil), func() { assert.Nil(t, r.NewEndpoint(ctx, meta)) })
	assertHeld(false, 1)
	ep := r.NewEndpoint(ctx, meta)
	require.NotNil(t, ep)
	r.ReleaseEndpoint(fwkdl.NewEndpoint(meta, nil))
	assert.Nil(t, r.NewEndpoint(ctx, meta))
	assertHeld(true, 2)
	r.ReleaseEndpoint(ep)
	assertHeld(false, 3)
	recreated := r.NewEndpoint(ctx, meta)
	require.NotNil(t, recreated)
	r.ReleaseEndpoint(ep)
	r.ReleaseEndpoint(struct{ fwkdl.Endpoint }{ep})
	assert.Nil(t, r.NewEndpoint(ctx, meta))
	assertHeld(true, 4)
	r.ReleaseEndpoint(struct{ fwkdl.Endpoint }{recreated})
	assertHeld(false, 5)
}

func TestEndpointClaim_UnwindsOnFailureAndPanic(t *testing.T) {
	ctx, pod := t.Context(), testEndpoint("pod-unwind").GetMetadata()
	r := NewTestRuntime(t, time.Second).(*Runtime)
	canceledCtx, cancel := context.WithCancel(ctx)
	cancel()
	require.Nil(t, r.NewEndpoint(canceledCtx, pod))
	ep := r.NewEndpoint(ctx, pod)
	require.NotNil(t, ep)
	r.ReleaseEndpoint(ep)
	epSrc := notifications.NewEndpointDataSource(notifications.EndpointNotificationSourceType, "ep-source")
	r = NewTestRuntimeWithConfig(t, time.Second, &Config{Sources: []DataSourceConfig{{Plugin: epSrc, Extractors: []fwkplugin.Plugin{extmocks.NewEndpointExtractor("ext").WithExtractPanic("boom")}}}}).(*Runtime)
	assert.NotPanics(t, func() { r.ReleaseEndpoint(r.NewEndpoint(ctx, pod)) })
	require.NotNil(t, r.NewEndpoint(ctx, pod))
	r = NewTestRuntimeWithConfig(t, time.Second, &Config{Sources: []DataSourceConfig{{Plugin: panickingDeleteSource{epSrc}, Extractors: []fwkplugin.Plugin{extmocks.NewEndpointExtractor("ext")}}}}).(*Runtime)
	require.PanicsWithValue(t, "delete failed", func() { r.ReleaseEndpoint(r.NewEndpoint(ctx, pod)) })
	require.NotNil(t, r.NewEndpoint(ctx, pod))
}
