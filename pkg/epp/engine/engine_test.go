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

package engine

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.opentelemetry.io/otel/trace"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"
	v1 "sigs.k8s.io/gateway-api-inference-extension/api/v1"

	"github.com/llm-d/llm-d-router/pkg/epp/controller"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/screener/disaggregatedsetrollout"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling/capture"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling/decisionhistory"
)

type stubReadinessChecker struct {
	name fwkplugin.TypedName
	err  error
}

func (c *stubReadinessChecker) TypedName() fwkplugin.TypedName { return c.name }
func (c *stubReadinessChecker) CheckReady() error              { return c.err }

type stubDiscovery struct {
	name  fwkplugin.TypedName
	ready chan struct{}
}

func (d *stubDiscovery) TypedName() fwkplugin.TypedName                       { return d.name }
func (d *stubDiscovery) Start(context.Context, fwkdl.DiscoveryNotifier) error { return nil }
func (d *stubDiscovery) Ready() <-chan struct{}                               { return d.ready }

type stubParser struct {
	name      fwkplugin.TypedName
	protocols []v1.AppProtocol
}

func (p *stubParser) TypedName() fwkplugin.TypedName { return p.name }
func (p *stubParser) Claims() fwkrh.Claims           { return fwkrh.Claims{Protocols: p.protocols} }
func (p *stubParser) SupportedAppProtocols() []v1.AppProtocol {
	return p.protocols
}
func (p *stubParser) ParseRequest(context.Context, []byte, map[string]string) (*fwkrh.ParseResult, error) {
	return &fwkrh.ParseResult{Body: &fwkrequest.InferenceRequestBody{}}, nil
}
func (p *stubParser) ParseResponse(context.Context, []byte, map[string]string, bool) (*fwkrh.ParsedResponse, error) {
	return &fwkrh.ParsedResponse{}, nil
}

type stubHandlePlugins struct {
	plugins map[string]fwkplugin.Plugin
}

func (h stubHandlePlugins) Plugin(name string) fwkplugin.Plugin                 { return h.plugins[name] }
func (h stubHandlePlugins) AddPlugin(string, fwkplugin.Plugin)                  {}
func (h stubHandlePlugins) GetAllPlugins() []fwkplugin.Plugin                   { return nil }
func (h stubHandlePlugins) GetAllPluginsWithNames() map[string]fwkplugin.Plugin { return h.plugins }

type recordingDatastore struct {
	datastore.Datastore
	once      sync.Once
	refreshed chan struct{}
}

func (d *recordingDatastore) PoolGet() (*datalayer.EndpointPool, error) {
	d.once.Do(func() { close(d.refreshed) })
	return d.Datastore.PoolGet()
}

// refreshRecord is one metrics refresh: when it ran and how many endpoints
// had fresh metrics.
type refreshRecord struct {
	elapsed time.Duration
	fresh   int
}

// agingDatastore holds one endpoint whose metrics were last updated at start,
// and records every metrics refresh.
type agingDatastore struct {
	datastore.Datastore
	start    time.Time
	endpoint fwkdl.Endpoint
	mu       sync.Mutex
	records  []refreshRecord
}

func (d *agingDatastore) PoolGet() (*datalayer.EndpointPool, error) {
	return datalayer.NewEndpointPool("default", "pool"), nil
}

func (d *agingDatastore) PodList(predicate func(fwkdl.Endpoint) bool) []fwkdl.Endpoint {
	var fresh []fwkdl.Endpoint
	if predicate(d.endpoint) {
		fresh = append(fresh, d.endpoint)
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	d.records = append(d.records, refreshRecord{elapsed: time.Since(d.start), fresh: len(fresh)})
	return fresh
}

// The engine refreshes pool metrics every RefreshPrometheusMetricsInterval and
// counts an endpoint as fresh for MetricsStalenessThreshold. The two values
// differ, so the test fails if the engine swaps them. The threshold falls
// between two refreshes, so the test does not depend on whether it is inclusive.
//
// Start sets process-wide metric state, so the test is not parallel.
func TestEngineStart_RefreshIntervalAndStalenessThreshold(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		start := time.Now()
		endpointMetrics := fwkdl.NewMetrics()
		endpointMetrics.UpdateTime = start
		ds := &agingDatastore{
			start:    start,
			endpoint: fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{}, endpointMetrics),
		}
		eng := NewWithDependencies(Dependencies{
			Config: Config{
				RefreshPrometheusMetricsInterval: 10 * time.Second,
				MetricsStalenessThreshold:        25 * time.Second,
			},
			Datastore: ds,
			Logger:    logr.Discard(),
		})
		ctx, cancel := context.WithCancel(t.Context())
		done := make(chan error, 1)
		go func() { done <- eng.Start(ctx) }()

		time.Sleep(35 * time.Second)
		synctest.Wait()
		cancel()
		require.NoError(t, <-done)

		ds.mu.Lock()
		defer ds.mu.Unlock()
		assert.Equal(t, []refreshRecord{
			{elapsed: 10 * time.Second, fresh: 1},
			{elapsed: 20 * time.Second, fresh: 1},
			{elapsed: 30 * time.Second, fresh: 0},
		}, ds.records)
	})
}

// rolloutDatastore holds endpoints of two revisions of one DisaggregatedSet.
type rolloutDatastore struct {
	datastore.Datastore
	set string
}

func (d *rolloutDatastore) PoolGet() (*datalayer.EndpointPool, error) {
	return datalayer.NewEndpointPool("default", "pool"), nil
}

func (d *rolloutDatastore) PodList(func(fwkdl.Endpoint) bool) []fwkdl.Endpoint {
	endpoints := make([]fwkdl.Endpoint, 0, 2)
	for _, revision := range []string{"a", "b"} {
		endpoints = append(endpoints, fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{Labels: map[string]string{
			disaggregatedsetrollout.DefaultSetNameLabel:  d.set,
			disaggregatedsetrollout.DefaultRevisionLabel: revision,
		}}, fwkdl.NewMetrics()))
	}
	return endpoints
}

// The engine watches its pool for DisaggregatedSet rollouts only when no
// disaggregatedset-rollout-screener is configured.
//
// Start sets process-wide metric state, so the test is not parallel.
func TestEngineStart_WatchesRolloutsWithoutAScreener(t *testing.T) {
	const parameters = `{"scope":{"labelSelector":"app=my-model"},"revisionGating":{"mode":"sum","requiredRoles":["prefill","decode"]}}`
	for name, configured := range map[string]bool{"no_screener": false, "screener": true} {
		t.Run(name, func(t *testing.T) {
			ds := &rolloutDatastore{set: "engine-" + name}
			synctest.Test(t, func(t *testing.T) {
				handle := fwkplugin.NewEppHandle(t.Context(), nil)
				if configured {
					screener, err := disaggregatedsetrollout.Factory("screener", json.NewDecoder(strings.NewReader(parameters)), handle)
					require.NoError(t, err)
					handle.AddPlugin("screener", screener)
				}
				eng := NewWithDependencies(Dependencies{
					Config:       Config{RefreshPrometheusMetricsInterval: time.Second, MetricsStalenessThreshold: time.Second},
					Datastore:    ds,
					PluginHandle: handle,
					Logger:       logr.Discard(),
				})
				ctx, cancel := context.WithCancel(t.Context())
				done := make(chan error, 1)
				go func() { done <- eng.Start(ctx) }()
				time.Sleep(time.Second)
				synctest.Wait()
				cancel()
				require.NoError(t, <-done)
			})

			families, err := ctrlmetrics.Registry.Gather()
			require.NoError(t, err)
			var revisions []float64
			for _, family := range families {
				if family.GetName() != "llm_d_epp_disaggregatedset_unscreened_revisions" {
					continue
				}
				for _, metric := range family.GetMetric() {
					if metric.GetLabel()[0].GetValue() == ds.set {
						revisions = append(revisions, metric.GetGauge().GetValue())
					}
				}
			}
			if configured {
				assert.Empty(t, revisions)
			} else {
				assert.Equal(t, []float64{2}, revisions)
			}
		})
	}
}

func TestEngine_NewWithDependenciesAndSession(t *testing.T) {
	t.Parallel()

	baggageKeys := []string{" tenant.id ", "", "   ", "workload.id"}
	checker := &stubReadinessChecker{name: fwkplugin.TypedName{Type: "stub", Name: "c1"}}
	checkers := []fwkplugin.ReadinessChecker{checker}

	eng := NewWithDependencies(Dependencies{
		Config: Config{
			MaxRequestBodySize:         2048,
			RequestBodyMemoryLimit:     4096,
			EmitEndpointScores:         true,
			EnableToolCallingTelemetry: true,
			TraceBaggageKeys:           baggageKeys,
		},
		ReadinessCheckers:          checkers,
		ForwardInputControlHeaders: true,
	})

	// Mutating caller slices after construction must not affect the Engine.
	baggageKeys[0] = "mutated"
	checkers[0] = &stubReadinessChecker{name: fwkplugin.TypedName{Type: "stub", Name: "bad"}, err: errors.New("boom")}

	assert.Equal(t, 2048, eng.MaxRequestBodySize())
	assert.Equal(t, int64(4096), eng.RequestBodyMemoryLimit())
	require.NotNil(t, eng.RequestBodyBudget())
	assert.Equal(t, []string{"tenant.id", "workload.id"}, eng.sessionDeps.TraceBaggageKeys)
	assert.Equal(t, trace.SpanKindServer, eng.sessionDeps.SpanKind)
	assert.Nil(t, eng.sessionDeps.Datastore)
	assert.Same(t, checker, eng.readinessCheckers[0])

	ctx := t.Context()
	sess := eng.NewSession(ctx)
	defer sess.Close(ctx)
	assert.Equal(t, ctx, sess.Context())
	// The session shares the engine's dependencies; a copy would cost every
	// request 128 bytes.
	assert.Same(t, &eng.sessionDeps, sess.deps)
	assert.True(t, sess.EmitEndpointScores)
	assert.True(t, sess.deps.ToolCallingTelemetryEnabled)
	assert.True(t, sess.deps.ForwardInputControlHeaders)

	internal := NewWithDependencies(Dependencies{SpanKind: trace.SpanKindInternal})
	assert.Equal(t, trace.SpanKindInternal, internal.sessionDeps.SpanKind)
	assert.Nil(t, internal.RequestBodyBudget())
}

func TestEngine_Ready(t *testing.T) {
	t.Parallel()
	ctx := t.Context()

	assert.ErrorIs(t, NewWithDependencies(Dependencies{}).Ready(), errPoolNotSynced)

	unsynced := datastore.NewDatastore(ctx, nil)
	assert.ErrorIs(t, NewWithDependencies(Dependencies{Datastore: unsynced}).Ready(), errPoolNotSynced)

	pool := datalayer.NewEndpointPool("default", "pool")
	pool.AppProtocol = v1.AppProtocolH2C
	synced := datastore.NewDatastore(ctx, nil).WithEndpointPool(pool)

	h2cParser := parsing.NewParserRegistry([]fwkrh.Parser{
		&stubParser{name: fwkplugin.TypedName{Type: "p", Name: "h2c"}, protocols: []v1.AppProtocol{v1.AppProtocolH2C}},
	}, logr.Discard())
	assert.ErrorIs(t, NewWithDependencies(Dependencies{
		Datastore:      synced,
		ParserRegistry: h2cParser,
		Logger:         logr.Discard(),
	}).Ready(), errDirectorNotConfigured)
	assert.ErrorIs(t, NewWithDependencies(Dependencies{
		Datastore: synced,
		Director:  &hookDirector{},
		Logger:    logr.Discard(),
	}).Ready(), errParserRegistryNotConfigured)

	httpOnly := parsing.NewParserRegistry([]fwkrh.Parser{
		&stubParser{name: fwkplugin.TypedName{Type: "p", Name: "http"}, protocols: []v1.AppProtocol{v1.AppProtocolHTTP}},
	}, logr.Discard())
	assert.ErrorIs(t, NewWithDependencies(Dependencies{
		Datastore:      synced,
		Director:       &hookDirector{},
		ParserRegistry: httpOnly,
		Logger:         logr.Discard(),
	}).Ready(), errProtocolUnsupported)

	disc := &stubDiscovery{name: fwkplugin.TypedName{Type: "file", Name: "d1"}, ready: make(chan struct{})}
	pluginChecker := &stubReadinessChecker{name: fwkplugin.TypedName{Type: "scorer", Name: "s1"}, err: errors.New("warming")}

	eng := NewWithDependencies(Dependencies{
		Datastore:         synced,
		Director:          &hookDirector{},
		ParserRegistry:    h2cParser,
		ReadinessCheckers: []fwkplugin.ReadinessChecker{pluginChecker, DiscoveryReadiness{EndpointDiscovery: disc}},
		Logger:            logr.Discard(),
	})
	assert.ErrorContains(t, eng.Ready(), "warming")

	pluginChecker.err = nil
	assert.ErrorContains(t, eng.Ready(), "d1/file")

	close(disc.ready)
	assert.NoError(t, eng.Ready())

	assert.ErrorIs(t, DiscoveryReadiness{}.CheckReady(), errDiscoveryNotConfigured)
	unconfiguredDisc := NewWithDependencies(Dependencies{
		Datastore:         synced,
		Director:          &hookDirector{},
		ParserRegistry:    h2cParser,
		ReadinessCheckers: []fwkplugin.ReadinessChecker{DiscoveryReadiness{}},
		Logger:            logr.Discard(),
	})
	assert.ErrorIs(t, unconfiguredDisc.Ready(), errDiscoveryNotConfigured)
}

func TestEngine_AdminHandlers(t *testing.T) {
	t.Parallel()
	ctx := t.Context()

	assert.Empty(t, NewWithDependencies(Dependencies{}).AdminHandlers())
	assert.Nil(t, NewWithDependencies(Dependencies{}).ConfigDebugHandler())

	ds := datastore.NewDatastore(ctx, nil)
	ready := false
	eng := NewWithDependencies(Dependencies{
		Datastore:        ds,
		PluginHandle:     stubHandlePlugins{plugins: map[string]fwkplugin.Plugin{}},
		DecisionRecorder: decisionhistory.NewRecorder(2, 5),
		CaptureRecorder:  &capture.Recorder{},
		EndpointsReady:   func() bool { return ready },
	})
	handlers := eng.AdminHandlers()
	require.Contains(t, handlers, PluginStateDebugPath)
	require.Contains(t, handlers, EndpointsAPIPath)
	require.Contains(t, handlers, SchedulingDecisionsDebugPath)
	require.Contains(t, handlers, SchedulingCaptureStartPath)
	require.Contains(t, handlers, SchedulingCaptureStatusPath)
	require.Contains(t, handlers, SchedulingCaptureRecordsPath)
	require.Contains(t, handlers, SchedulingCaptureStopPath)

	rec := httptest.NewRecorder()
	handlers[EndpointsAPIPath].ServeHTTP(rec, httptest.NewRequest(http.MethodGet, EndpointsAPIPath, nil))
	assert.Equal(t, http.StatusServiceUnavailable, rec.Code)

	ready = true
	rec = httptest.NewRecorder()
	handlers[EndpointsAPIPath].ServeHTTP(rec, httptest.NewRequest(http.MethodGet, EndpointsAPIPath, nil))
	assert.Equal(t, http.StatusOK, rec.Code)

	// Without an explicit gate, AdminHandlers falls back to ds.PoolHasSynced.
	fallbackHandlers := NewWithDependencies(Dependencies{Datastore: ds}).AdminHandlers()
	rec = httptest.NewRecorder()
	fallbackHandlers[EndpointsAPIPath].ServeHTTP(rec, httptest.NewRequest(http.MethodGet, EndpointsAPIPath, nil))
	assert.Equal(t, http.StatusServiceUnavailable, rec.Code)

	ds.WithEndpointPool(datalayer.NewEndpointPool("default", "pool"))
	rec = httptest.NewRecorder()
	fallbackHandlers[EndpointsAPIPath].ServeHTTP(rec, httptest.NewRequest(http.MethodGet, EndpointsAPIPath, nil))
	assert.Equal(t, http.StatusOK, rec.Code)
}

func gatherMetric(t require.TestingT, name string, labels map[string]string) (float64, bool) {
	if h, ok := t.(interface{ Helper() }); ok {
		h.Helper()
	}
	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	var total float64
	var found bool
	for _, family := range families {
		if family.GetName() != name {
			continue
		}
		for _, m := range family.GetMetric() {
			matched := 0
			for _, lp := range m.GetLabel() {
				if want, ok := labels[lp.GetName()]; ok && lp.GetValue() == want {
					matched++
				}
			}
			if matched != len(labels) {
				continue
			}
			found = true
			switch {
			case m.GetCounter() != nil:
				total += m.GetCounter().GetValue()
			case m.GetGauge() != nil:
				total += m.GetGauge().GetValue()
			}
		}
	}
	return total, found
}

func TestEngine_StartAndSetupWithManager(t *testing.T) {
	metrics.Register()
	t.Cleanup(func() { metrics.SetRequestBodyBufferedBytesProvider(nil) })

	// Nil datastore and zero refresh interval must not panic, and Start must wire
	// the engine's request-body budget into llm_d_epp_request_body_buffered_bytes.
	eng := NewWithDependencies(Dependencies{
		Config: Config{RequestBodyMemoryLimit: 128},
		Logger: logr.Discard(),
	})
	require.NoError(t, eng.SetupWithManager(nil, controller.NewControllerConfig(false)))

	ctx, cancel := context.WithCancel(t.Context())
	done := make(chan error, 1)
	go func() { done <- eng.Start(ctx) }()

	require.True(t, eng.RequestBodyBudget().TryReserve(48))
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		val, ok := gatherMetric(c, "llm_d_epp_request_body_buffered_bytes", nil)
		assert.True(c, ok)
		assert.Equal(c, float64(48), val)
	}, 2*time.Second, 5*time.Millisecond, "buffered-bytes gauge should reflect active engine reservations")
	eng.RequestBodyBudget().Release(48)
	val, ok := gatherMetric(t, "llm_d_epp_request_body_buffered_bytes", nil)
	require.True(t, ok)
	require.Zero(t, val)

	cancel()
	require.NoError(t, <-done)

	// Start with an unlimited budget clears the previous provider, refreshes pool
	// metrics on the configured interval, and blocks until canceled.
	require.True(t, eng.RequestBodyBudget().TryReserve(32))
	defer eng.RequestBodyBudget().Release(32)
	refreshed := make(chan struct{})
	ds := &recordingDatastore{
		Datastore: datastore.NewDatastore(t.Context(), nil).WithEndpointPool(datalayer.NewEndpointPool("default", "pool")),
		refreshed: refreshed,
	}
	engWithMetrics := NewWithDependencies(Dependencies{
		Config: Config{
			RefreshPrometheusMetricsInterval: 5 * time.Millisecond,
			MetricsStalenessThreshold:        time.Second,
		},
		Datastore: ds,
		Logger:    logr.Discard(),
	})
	mCtx, mCancel := context.WithCancel(t.Context())
	defer mCancel()
	mDone := make(chan error, 1)
	go func() { mDone <- engWithMetrics.Start(mCtx) }()

	select {
	case <-refreshed:
	case err := <-mDone:
		t.Fatalf("Start returned before first metrics refresh: %v", err)
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for metrics refresh")
	}
	val, ok = gatherMetric(t, "llm_d_epp_request_body_buffered_bytes", nil)
	require.True(t, ok)
	require.Zero(t, val)
	select {
	case err := <-mDone:
		t.Fatalf("Start returned before context cancellation: %v", err)
	default:
	}
	mCancel()
	require.NoError(t, <-mDone)
}
