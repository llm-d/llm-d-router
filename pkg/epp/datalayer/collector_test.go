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

package datalayer

import (
	"context"
	"errors"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"

	"github.com/llm-d/llm-d-router/pkg/common/hosting"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer/mocks"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	datasourcemocks "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/mocks"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

func defaultEndpoint() fwkdl.Endpoint {
	meta := &fwkdl.EndpointMetadata{
		ID: types.NamespacedName{
			Name:      "pod-name",
			Namespace: "default",
		},
		Address: "1.2.3.4:5678",
	}
	return fwkdl.NewEndpoint(meta, nil)
}

var (
	endpoint = defaultEndpoint()
	sources  = []fwkdl.PollingDispatcher{&datasourcemocks.MetricsDataSource{}}
)

// Mock PollingDispatchers for collector tests. Each tracks its own
// invocation count and (for dataSource) runs bound extractors with metric
// instrumentation. Same behavior the framework collector did before the
// dispatcher pattern moved extractor handling into each dispatcher.

type errSource struct {
	kind      string
	err       error
	CallCount int64
}

func (e *errSource) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: e.kind, Name: e.kind}
}
func (e *errSource) Dispatch(_ context.Context, _ fwkdl.Endpoint) error {
	atomic.AddInt64(&e.CallCount, 1)
	return e.err
}
func (e *errSource) AppendExtractor(_ fwkplugin.Plugin) error { return nil }
func (e *errSource) Interval() time.Duration                  { return 0 }

type dataSource struct {
	kind      string
	CallCount int64
	mu        sync.Mutex
	exts      []*stubExtractor
}

func (d *dataSource) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: d.kind, Name: d.kind}
}
func (d *dataSource) Dispatch(ctx context.Context, ep fwkdl.Endpoint) error {
	atomic.AddInt64(&d.CallCount, 1)
	d.mu.Lock()
	exts := append([]*stubExtractor(nil), d.exts...)
	d.mu.Unlock()
	for _, ext := range exts {
		if err := ext.Extract(ctx, fwkdl.PollInput[any]{Payload: struct{}{}, Endpoint: ep}); err != nil {
			metrics.LlmdDataLayerExtractErrorsTotal.WithLabelValues(d.kind, ext.kind).Inc()
		}
	}
	return nil
}
func (d *dataSource) Interval() time.Duration { return 0 }
func (d *dataSource) AppendExtractor(p fwkplugin.Plugin) error {
	s, ok := p.(*stubExtractor)
	if !ok {
		return nil
	}
	d.mu.Lock()
	d.exts = append(d.exts, s)
	d.mu.Unlock()
	return nil
}

type stubExtractor struct {
	kind string
	err  error
}

func (s *stubExtractor) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: s.kind, Name: s.kind}
}
func (s *stubExtractor) Extract(_ context.Context, _ fwkdl.PollInput[any]) error { return s.err }

func TestCollectorStartInputs(t *testing.T) {
	tests := []struct {
		name        string
		ctxCanceled bool
		sources     []fwkdl.PollingDispatcher
		wantErr     bool
		wantErrIs   error
	}{
		{name: "valid sources, live ctx", sources: sources},
		{name: "empty sources", sources: []fwkdl.PollingDispatcher{}, wantErr: true},
		{name: "nil source", sources: []fwkdl.PollingDispatcher{nil}, wantErr: true},
		{name: "cancelled parent ctx", ctxCanceled: true, sources: sources, wantErr: true, wantErrIs: context.Canceled},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			if tt.ctxCanceled {
				cancel()
			}

			c := NewCollector()
			ticker := mocks.NewTicker()
			err := c.Start(ctx, ticker, endpoint, tt.sources)
			if tt.wantErr {
				require.Error(t, err)
				if tt.wantErrIs != nil {
					assert.ErrorIs(t, err, tt.wantErrIs)
				}
				require.NoError(t, c.Start(context.Background(), ticker, endpoint, sources),
					"retry after failed Start should succeed")
			} else {
				require.NoError(t, err)
			}
			c.Stop()
		})
	}
}

func TestCollectorCanStartOnlyOnce(t *testing.T) {
	c := NewCollector()
	ticker := mocks.NewTicker()
	ctx := context.Background()

	require.NoError(t, c.Start(ctx, ticker, endpoint, sources))
	assert.Error(t, c.Start(ctx, ticker, endpoint, sources),
		"second Start after success should error")
	c.Stop()
}

func TestCollectorStop(t *testing.T) {
	tests := []struct {
		name  string
		setup func(t *testing.T) *Collector
	}{
		{
			name:  "before any Start",
			setup: func(t *testing.T) *Collector { return NewCollector() },
		},
		{
			name: "after failed Start",
			setup: func(t *testing.T) *Collector {
				c := NewCollector()
				ticker := mocks.NewTicker()
				_ = c.Start(context.Background(), ticker, endpoint, []fwkdl.PollingDispatcher{})
				return c
			},
		},
		{
			name: "after successful Start",
			setup: func(t *testing.T) *Collector {
				c := NewCollector()
				ticker := mocks.NewTicker()
				require.NoError(t, c.Start(context.Background(), ticker, endpoint, sources))
				return c
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c := tt.setup(t)
			c.Stop()
			c.Stop()
			c.Stop()
		})
	}
}

// TestCollectorCollectsOnTicks confirms ticks drive Poll calls.
func TestCollectorCollectsOnTicks(t *testing.T) {
	source := &datasourcemocks.MetricsDataSource{}
	c := NewCollector()
	ticker := mocks.NewTicker()

	require.NoError(t, c.Start(context.Background(), ticker, endpoint, []fwkdl.PollingDispatcher{source}))
	defer c.Stop()

	ticker.Tick()
	ticker.Tick()

	require.Eventually(t, func() bool {
		return atomic.LoadInt64(&source.CallCount) == 2
	}, 1*time.Second, 2*time.Millisecond, "expected 2 collections")
}

// countingHost counts the goroutines it starts and the waits it is told of.
type countingHost struct {
	hosting.Host
	goes, parks atomic.Int64
}

func (h *countingHost) Go(fn func()) {
	h.goes.Add(1)
	h.Host.Go(fn)
}

func (h *countingHost) Park(ready func() bool) {
	h.parks.Add(1)
	h.Host.Park(ready)
}

// TestCollectorRunsOnHost checks that the collector polls on a goroutine of the host of its context, parks before
// each wait for a tick, and parks in Stop before it waits for that goroutine.
func TestCollectorRunsOnHost(t *testing.T) {
	host := &countingHost{Host: hosting.Real()}
	source := &datasourcemocks.MetricsDataSource{}
	c := NewCollector()
	ticker := mocks.NewTicker()

	require.NoError(t, c.Start(hosting.Into(context.Background(), host), ticker, endpoint, []fwkdl.PollingDispatcher{source}))
	ticker.Tick()
	require.Eventually(t, func() bool {
		return atomic.LoadInt64(&source.CallCount) == 1 && host.parks.Load() == 2
	}, time.Second, 2*time.Millisecond, "the poll loop should park before each wait for a tick")

	c.Stop()
	assert.EqualValues(t, 1, host.goes.Load(), "the poll loop should start on the host")
	assert.EqualValues(t, 3, host.parks.Load(), "Stop should park before it waits for the poll loop")
}

// TestCollectorErrorMetrics confirms Poll/Extract errors increment per-event
// counters (no transition dedup) and successes do not.
func TestCollectorErrorMetrics(t *testing.T) {
	pollErr := errors.New("poll boom")
	extErr := errors.New("extract boom")

	tests := []struct {
		name          string
		srcType       string
		srcErr        error // if non-nil, source.Poll returns it
		extType       string
		extErr        error // if extType set and this non-nil, extractor.Extract returns it
		ticks         int
		wantPollDelta float64
		wantExtDelta  float64
	}{
		{
			name:          "poll errors increment per tick",
			srcType:       "table-poll-err",
			srcErr:        pollErr,
			ticks:         3,
			wantPollDelta: 3,
		},
		{
			name:         "extract errors increment per tick",
			srcType:      "table-ext-src",
			extType:      "table-ext-err",
			extErr:       extErr,
			ticks:        2,
			wantExtDelta: 2,
		},
		{
			name:    "success records nothing",
			srcType: "table-success-src",
			extType: "table-success-ext",
			ticks:   2,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var src fwkdl.PollingDispatcher
			if tt.srcErr != nil {
				src = &errSource{kind: tt.srcType, err: tt.srcErr}
			} else {
				src = &dataSource{kind: tt.srcType}
			}

			if tt.extType != "" {
				ext := &stubExtractor{kind: tt.extType, err: tt.extErr}
				require.NoError(t, src.AppendExtractor(ext))
			}

			pollBefore := testutil.ToFloat64(metrics.LlmdDataLayerPollErrorsTotal.WithLabelValues(tt.srcType))
			var extBefore float64
			if tt.extType != "" {
				extBefore = testutil.ToFloat64(metrics.LlmdDataLayerExtractErrorsTotal.WithLabelValues(tt.srcType, tt.extType))
			}

			c := NewCollector()
			ticker := mocks.NewTicker()
			require.NoError(t, c.Start(context.Background(), ticker, endpoint, []fwkdl.PollingDispatcher{src}))
			defer c.Stop()

			for i := 0; i < tt.ticks; i++ {
				ticker.Tick()
			}

			require.Eventually(t, func() bool {
				gotPoll := testutil.ToFloat64(metrics.LlmdDataLayerPollErrorsTotal.WithLabelValues(tt.srcType)) - pollBefore
				if gotPoll != tt.wantPollDelta {
					return false
				}
				if tt.extType != "" {
					gotExt := testutil.ToFloat64(metrics.LlmdDataLayerExtractErrorsTotal.WithLabelValues(tt.srcType, tt.extType)) - extBefore
					if gotExt != tt.wantExtDelta {
						return false
					}
				}
				// For success case, also verify polls actually happened (otherwise
				// the deltas being zero is trivially satisfied).
				if d, ok := src.(*dataSource); ok && atomic.LoadInt64(&d.CallCount) < int64(tt.ticks) {
					return false
				}
				return true
			}, 1*time.Second, 5*time.Millisecond, "expected counter deltas to settle")
		})
	}
}

// toggleSource is a PollingDispatcher whose polls fail while failing is set.
type toggleSource struct {
	failing   atomic.Bool
	CallCount int64
}

func (s *toggleSource) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "toggle-type", Name: "toggle"}
}
func (s *toggleSource) Dispatch(_ context.Context, _ fwkdl.Endpoint) error {
	atomic.AddInt64(&s.CallCount, 1)
	if s.failing.Load() {
		return errors.New("poll failed")
	}
	return nil
}
func (s *toggleSource) AppendExtractor(_ fwkplugin.Plugin) error { return nil }
func (s *toggleSource) Interval() time.Duration                  { return 0 }

// readPollStatus returns the PollStatus the collector recorded for toggleSource.
func readPollStatus(ep fwkdl.Endpoint) (*fwkdl.PollStatus, bool) {
	return fwkdl.ReadAttribute[*fwkdl.PollStatus](ep.GetAttributes(), fwkdl.PollStatusDataKey("toggle"))
}

// TestCollectorRecordsPollStatus confirms the collector records each failure
// run under the source's plugin name and clears it on the next success.
func TestCollectorRecordsPollStatus(t *testing.T) {
	src := &toggleSource{}
	src.failing.Store(true)
	ep := defaultEndpoint()
	c := NewCollector()
	ticker := mocks.NewTicker()
	require.NoError(t, c.Start(context.Background(), ticker, ep, []fwkdl.PollingDispatcher{src}))
	defer c.Stop()

	ticker.Tick()
	var firstFailure time.Time
	require.Eventually(t, func() bool {
		status, ok := readPollStatus(ep)
		if !ok || status.ConsecutiveFailures != 1 {
			return false
		}
		firstFailure = status.FailingSince
		return true
	}, time.Second, 2*time.Millisecond)
	require.False(t, firstFailure.IsZero())

	ticker.Tick()
	ticker.Tick()
	require.Eventually(t, func() bool {
		status, ok := readPollStatus(ep)
		return ok && status.ConsecutiveFailures == 3
	}, time.Second, 2*time.Millisecond)
	status, _ := readPollStatus(ep)
	assert.Equal(t, firstFailure, status.FailingSince, "FailingSince marks the start of the run")

	src.failing.Store(false)
	ticker.Tick()
	require.Eventually(t, func() bool {
		status, ok := readPollStatus(ep)
		return ok && status.ConsecutiveFailures == 0 && status.FailingSince.IsZero()
	}, time.Second, 2*time.Millisecond)
}

// TestCollectorPollStatusAbsentWithoutFailures confirms a source that never
// fails leaves no PollStatus on the endpoint.
func TestCollectorPollStatusAbsentWithoutFailures(t *testing.T) {
	src := &toggleSource{}
	ep := defaultEndpoint()
	c := NewCollector()
	ticker := mocks.NewTicker()
	require.NoError(t, c.Start(context.Background(), ticker, ep, []fwkdl.PollingDispatcher{src}))

	ticker.Tick()
	ticker.Tick()
	require.Eventually(t, func() bool {
		return atomic.LoadInt64(&src.CallCount) == 2
	}, time.Second, 2*time.Millisecond)
	c.Stop()

	_, ok := readPollStatus(ep)
	assert.False(t, ok)
}

// TestCollectorPollStatusIgnoresSkippedTicks confirms the ticks an interval
// source skips neither count as failures nor end a failure run.
func TestCollectorPollStatusIgnoresSkippedTicks(t *testing.T) {
	src := &toggleSource{}
	src.failing.Store(true)
	ep := defaultEndpoint()
	c := NewCollector()
	ticker := mocks.NewTicker()
	disp := newIntervalDispatcher(src, 3)
	require.NoError(t, c.Start(context.Background(), ticker, ep, []fwkdl.PollingDispatcher{disp}))
	defer c.Stop()

	// Ticks 1 and 4 poll; ticks 2 and 3 are skipped.
	for range 4 {
		ticker.Tick()
	}
	require.Eventually(t, func() bool {
		status, ok := readPollStatus(ep)
		return ok && status.ConsecutiveFailures == 2
	}, time.Second, 2*time.Millisecond)

	// Ticks 5 and 6 are skipped while the source would succeed; tick 7 polls
	// and fails again, extending the same run.
	src.failing.Store(false)
	ticker.Tick()
	ticker.Tick()
	require.Eventually(t, func() bool {
		return len(ticker.Channel()) == 0
	}, time.Second, 2*time.Millisecond)
	src.failing.Store(true)
	ticker.Tick()
	require.Eventually(t, func() bool {
		status, ok := readPollStatus(ep)
		return ok && status.ConsecutiveFailures == 3
	}, time.Second, 2*time.Millisecond)
	assert.Equal(t, int64(3), atomic.LoadInt64(&src.CallCount))
}

// blockingSource is a PollingDispatcher whose poll blocks until its context
// ends and then fails with the context's error.
type blockingSource struct {
	started chan struct{}
}

func (s *blockingSource) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "blocking-type", Name: "blocking"}
}
func (s *blockingSource) Dispatch(ctx context.Context, _ fwkdl.Endpoint) error {
	close(s.started)
	<-ctx.Done()
	return ctx.Err()
}
func (s *blockingSource) AppendExtractor(_ fwkplugin.Plugin) error { return nil }
func (s *blockingSource) Interval() time.Duration                  { return 0 }

// TestCollectorStopDuringPollRecordsNothing confirms a poll cut short by Stop
// is neither recorded on the endpoint nor counted as a poll error.
func TestCollectorStopDuringPollRecordsNothing(t *testing.T) {
	src := &blockingSource{started: make(chan struct{})}
	ep := defaultEndpoint()
	pollErrorsBefore := testutil.ToFloat64(metrics.LlmdDataLayerPollErrorsTotal.WithLabelValues("blocking-type"))
	c := NewCollector()
	ticker := mocks.NewTicker()
	require.NoError(t, c.Start(context.Background(), ticker, ep, []fwkdl.PollingDispatcher{src}))

	ticker.Tick()
	select {
	case <-src.started:
	case <-time.After(time.Second):
		t.Fatal("poll did not start")
	}
	c.Stop()

	_, ok := fwkdl.ReadAttribute[*fwkdl.PollStatus](ep.GetAttributes(), fwkdl.PollStatusDataKey("blocking"))
	assert.False(t, ok)
	assert.Equal(t, pollErrorsBefore, testutil.ToFloat64(metrics.LlmdDataLayerPollErrorsTotal.WithLabelValues("blocking-type")))
}

// TestNewPollStatusProducer confirms the producer declares the PollStatus of
// each polling source in the configuration and of no other source.
func TestNewPollStatusProducer(t *testing.T) {
	cfg := &Config{Sources: []DataSourceConfig{
		{Plugin: &toggleSource{}},
		{Plugin: datasourcemocks.NewNotificationSource("notification-type", "notification", schema.GroupVersionKind{Kind: "Pod"})},
	}}
	assert.Equal(t, map[fwkplugin.DataKey]any{fwkdl.PollStatusDataKey("toggle"): &fwkdl.PollStatus{}},
		NewPollStatusProducer(cfg).Produces())
	assert.Empty(t, NewPollStatusProducer(nil).Produces())
}

// TestCollectorRapidStartStopRaceFree simulates the Runtime's pattern of
// ReleaseEndpoint immediately followed by NewEndpoint for the same key.
// Stop returns asynchronously, so a fresh Collector's goroutine may briefly
// coexist with a prior Collector's goroutine still exiting. -race surfaces
// any data race in the lifecycle.
func TestCollectorRapidStartStopRaceFree(t *testing.T) {
	src := &datasourcemocks.MetricsDataSource{}
	for i := 0; i < 100; i++ {
		c := NewCollector()
		ticker := mocks.NewTicker()
		require.NoError(t, c.Start(context.Background(), ticker, endpoint, []fwkdl.PollingDispatcher{src}))
		ticker.Tick()
		c.Stop()
	}
}

// TestCollectorConcurrentStopRaceFree drives multiple Stop calls in parallel
// to verify the cancel field's mutex serializes them.
func TestCollectorConcurrentStopRaceFree(t *testing.T) {
	c := NewCollector()
	ticker := mocks.NewTicker()
	require.NoError(t, c.Start(context.Background(), ticker, endpoint, sources))

	var wg sync.WaitGroup
	for i := 0; i < 10; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			c.Stop()
		}()
	}
	wg.Wait()
}
