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

package requestcontrol

import (
	"context"
	"errors"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

var (
	testKeyA    = fwkplugin.NewDataKey("keyA", "producerA")
	testKeyB    = fwkplugin.NewDataKey("keyB", "producerB")
	testKeyFail = fwkplugin.NewDataKey("keyFail", "producerFail")
)

var _ fwkrh.DataProducer = &executorMockDataProducerPlugin{}

type executorMockDataProducerPlugin struct {
	name      string
	delay     time.Duration
	returnErr error
	executed  bool
}

func (m *executorMockDataProducerPlugin) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "mock", Name: m.name}
}

func (m *executorMockDataProducerPlugin) Produce(ctx context.Context, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) error {
	m.executed = true
	if m.delay > 0 {
		select {
		case <-time.After(m.delay):
		case <-ctx.Done():
			return ctx.Err()
		}
	}
	return m.returnErr
}

func (m *executorMockDataProducerPlugin) Produces() map[fwkplugin.DataKey]any {
	return nil
}

// ctxObservingPlugin records the context it received so tests can verify the
// timeout wrapper cancels the plugin's context when the deadline fires.
type ctxObservingPlugin struct {
	name           string
	block          time.Duration
	observedCtxErr error
	wg             sync.WaitGroup
}

func (p *ctxObservingPlugin) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "mock", Name: p.name}
}

func (p *ctxObservingPlugin) Produce(ctx context.Context, _ *fwksched.InferenceRequest, _ []fwksched.Endpoint) error {
	defer p.wg.Done()
	select {
	case <-time.After(p.block):
	case <-ctx.Done():
	}
	p.observedCtxErr = ctx.Err()
	return ctx.Err()
}

func (p *ctxObservingPlugin) Produces() map[fwkplugin.DataKey]any { return nil }

// lateAttributePlugin ignores cancellation and writes after the timeout path
// has returned, modeling a producer that does not stop promptly on ctx.Done().
type lateAttributePlugin struct {
	key     fwkplugin.DataKey
	started chan struct{}
	release chan struct{}
	done    chan struct{}
}

func (p *lateAttributePlugin) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "mock", Name: "late-attribute"}
}

func (p *lateAttributePlugin) Produce(_ context.Context, request *fwksched.InferenceRequest, _ []fwksched.Endpoint) error {
	close(p.started)
	<-p.release
	request.PutAttribute(p.key, 1)
	close(p.done)
	return nil
}

func (p *lateAttributePlugin) Produces() map[fwkplugin.DataKey]any {
	return map[fwkplugin.DataKey]any{p.key: 0}
}

// TestDataProducerPluginsWithTimeout_CancelsPluginContext verifies that the
// child context passed to plugins is cancelled with DeadlineExceeded when the
// timeout fires. Without this cancellation, a slow plugin would continue
// executing past the director's deadline and potentially commit state after
// downstream hooks have already observed an "empty" state — the root cause of
// the orphan-decrement drift we're fixing in the predicted-latency producer.
func TestDataProducerPluginsWithTimeout_CancelsPluginContext(t *testing.T) {
	plugin := &ctxObservingPlugin{name: "slow", block: time.Second}
	plugin.wg.Add(1)

	err := dataProducerPluginsWithTimeout(
		context.Background(),
		fwkrh.DataProducerExtensionPoint,
		20*time.Millisecond,
		[]fwkrh.DataProducer{plugin},
		&fwksched.InferenceRequest{},
		nil,
	)
	assert.Error(t, err)
	assert.Contains(t, err.Error(), "DataProducer execution timed out")

	// Wait for the plugin goroutine to observe cancellation before asserting
	// on the recorded context error.
	plugin.wg.Wait()
	assert.ErrorIs(t, plugin.observedCtxErr, context.DeadlineExceeded,
		"plugin's context should be cancelled with DeadlineExceeded when timeout fires")
}

func TestDataProducerPluginsWithTimeout_LateAttributeWriteIsSafe(t *testing.T) {
	request := &fwksched.InferenceRequest{}
	plugin := &lateAttributePlugin{
		key:     fwkplugin.NewDataKey("late", "mock"),
		started: make(chan struct{}),
		release: make(chan struct{}),
		done:    make(chan struct{}),
	}

	err := dataProducerPluginsWithTimeout(
		context.Background(),
		fwkrh.DataProducerExtensionPoint,
		20*time.Millisecond,
		[]fwkrh.DataProducer{plugin},
		request,
		nil,
	)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "DataProducer execution timed out")
	<-plugin.started

	readerDone := make(chan struct{})
	go func() {
		defer close(readerDone)
		for {
			select {
			case <-plugin.done:
				return
			default:
				_, _ = request.GetAttribute(plugin.key)
			}
		}
	}()
	close(plugin.release)
	<-plugin.done
	<-readerDone

	value, ok := fwksched.ReadRequestAttribute[int](request, plugin.key)
	require.True(t, ok)
	assert.Equal(t, 1, value)
}

// The director assigns request fields once the timeout path returns, while the
// abandoned producer goroutine may still be running. Scoping copies the request,
// so it must happen before the goroutine starts; -race reports the overlap
// otherwise.
func TestDataProducerPluginsWithTimeout_ScopesBeforeLaunch(t *testing.T) {
	request := &fwksched.InferenceRequest{}
	plugin := &lateAttributePlugin{
		key:     fwkplugin.NewDataKey("late", "mock"),
		started: make(chan struct{}),
		release: make(chan struct{}),
		done:    make(chan struct{}),
	}

	err := dataProducerPluginsWithTimeout(
		context.Background(),
		fwkrh.DataProducerExtensionPoint,
		20*time.Millisecond,
		[]fwkrh.DataProducer{plugin},
		request,
		nil,
	)
	require.Error(t, err)
	request.SchedulingResult = &fwksched.SchedulingResult{}

	<-plugin.started
	close(plugin.release)
	<-plugin.done
}

// lateHeaderPlugin reads a header after the timeout path has returned and
// reports the value on observed, so the test goroutine makes every assertion.
type lateHeaderPlugin struct {
	header   string
	started  chan struct{}
	release  chan struct{}
	observed chan string
}

func (p *lateHeaderPlugin) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "mock", Name: "late-header"}
}

func (p *lateHeaderPlugin) Produce(_ context.Context, request *fwksched.InferenceRequest, _ []fwksched.Endpoint) error {
	close(p.started)
	<-p.release
	p.observed <- request.Headers[p.header]
	return nil
}

func (p *lateHeaderPlugin) Produces() map[fwkplugin.DataKey]any { return nil }

func (p *lateHeaderPlugin) ProduceTimeout() time.Duration { return 20 * time.Millisecond }

func TestDataProducerPluginsWithTimeout_LateHeaderReadIsIsolated(t *testing.T) {
	originalHeaders := map[string]string{"x-client": "v"}
	request := &fwksched.InferenceRequest{Headers: originalHeaders}
	plugin := &lateHeaderPlugin{
		header:   routing.KVCacheSourceHeader,
		started:  make(chan struct{}),
		release:  make(chan struct{}),
		observed: make(chan string, 1),
	}
	defer func() {
		close(plugin.release)
		select {
		case value := <-plugin.observed:
			assert.Empty(t, value)
		case <-time.After(time.Second):
			t.Error("producer did not report its header")
		}
	}()

	err := dataProducerPluginsWithTimeout(
		context.Background(),
		fwkrh.DataProducerExtensionPoint,
		plugin.ProduceTimeout(),
		[]fwkrh.DataProducer{plugin},
		request,
		nil,
	)
	require.ErrorContains(t, err, "DataProducer execution timed out")

	preRequest, _ := datalayer.ScopeRequest(logr.Discard(), fwkrh.PreRequestExtensionPoint, plugin, request)
	routing.SetRoutingHeader(preRequest.Headers, routing.KVCacheSourceHeader, "10.0.0.1:5555")

	assert.NotContains(t, originalHeaders, routing.KVCacheSourceHeader)
	assert.Equal(t, "v", request.Headers["x-client"])
	assert.Equal(t, "10.0.0.1:5555", request.Headers[routing.KVCacheSourceHeader])
}

func TestDataProducerPluginsWithTimeoutRetainsRequestBodyUntilExit(t *testing.T) {
	var refs atomic.Int32
	ctx := fwkrequest.WithRequestBodyRetention(context.Background(), func() func() {
		refs.Add(1)
		return sync.OnceFunc(func() { refs.Add(-1) })
	})
	plugin := &lateAttributePlugin{
		key:     testKeyA,
		started: make(chan struct{}),
		release: make(chan struct{}),
		done:    make(chan struct{}),
	}
	request := &fwksched.InferenceRequest{RequestID: "req-retain"}

	err := dataProducerPluginsWithTimeout(
		ctx,
		fwkrh.DataProducerExtensionPoint,
		20*time.Millisecond,
		[]fwkrh.DataProducer{plugin},
		request,
		nil,
	)
	require.Error(t, err)
	<-plugin.started
	require.Equal(t, int32(1), refs.Load(), "timed-out producer goroutine must retain request body reservation until exit")

	close(plugin.release)
	<-plugin.done
	require.Eventually(t, func() bool { return refs.Load() == 0 }, time.Second, time.Millisecond)
}

func TestDataProducerPluginsWithTimeout(t *testing.T) {
	testCases := []struct {
		name          string
		timeout       time.Duration
		plugins       []fwkrh.DataProducer
		ctxFn         func() (context.Context, context.CancelFunc)
		expectErrStr  string
		checkPlugins  func(t *testing.T, plugins []fwkrh.DataProducer)
		expectSuccess bool
	}{
		{
			name:    "success with one plugin",
			timeout: 100 * time.Millisecond,
			plugins: []fwkrh.DataProducer{
				&executorMockDataProducerPlugin{name: "p1"},
			},
			ctxFn: func() (context.Context, context.CancelFunc) {
				return context.Background(), func() {}
			},
			expectSuccess: true,
			checkPlugins: func(t *testing.T, plugins []fwkrh.DataProducer) {
				assert.True(t, plugins[0].(*executorMockDataProducerPlugin).executed)
			},
		},
		{
			name:    "plugin returns error",
			timeout: 100 * time.Millisecond,
			plugins: []fwkrh.DataProducer{
				&executorMockDataProducerPlugin{name: "p1", returnErr: errors.New("plugin failed")},
			},
			ctxFn: func() (context.Context, context.CancelFunc) {
				return context.Background(), func() {}
			},
			expectErrStr: "DataProducer \"p1/mock\" failed: plugin failed",
		},
		{
			name:    "plugins time out",
			timeout: 50 * time.Millisecond,
			plugins: []fwkrh.DataProducer{
				&executorMockDataProducerPlugin{name: "p1", delay: 100 * time.Millisecond},
			},
			ctxFn: func() (context.Context, context.CancelFunc) {
				return context.Background(), func() {}
			},
			expectErrStr: "DataProducer execution timed out",
		},
		{
			name:    "context cancelled",
			timeout: 200 * time.Millisecond,
			plugins: []fwkrh.DataProducer{
				&executorMockDataProducerPlugin{name: "p1", delay: 100 * time.Millisecond},
			},
			ctxFn: func() (context.Context, context.CancelFunc) {
				ctx, cancel := context.WithCancel(context.Background())
				time.AfterFunc(50*time.Millisecond, cancel)
				return ctx, cancel
			},
			expectErrStr: "context canceled",
		},
		{
			name:    "multiple plugins success",
			timeout: 100 * time.Millisecond,
			plugins: []fwkrh.DataProducer{
				&executorMockDataProducerPlugin{name: "p1"},
				&executorMockDataProducerPlugin{name: "p2"},
			},
			ctxFn: func() (context.Context, context.CancelFunc) {
				return context.Background(), func() {}
			},
			expectSuccess: true,
			checkPlugins: func(t *testing.T, plugins []fwkrh.DataProducer) {
				assert.True(t, plugins[0].(*executorMockDataProducerPlugin).executed)
				assert.True(t, plugins[1].(*executorMockDataProducerPlugin).executed)
			},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := tc.ctxFn()
			defer cancel()

			err := dataProducerPluginsWithTimeout(ctx, fwkrh.DataProducerExtensionPoint, tc.timeout, tc.plugins, &fwksched.InferenceRequest{}, nil)

			if tc.expectSuccess {
				assert.NoError(t, err)
			} else {
				assert.Error(t, err)
				assert.Contains(t, err.Error(), tc.expectErrStr)
			}

			if tc.checkPlugins != nil {
				tc.checkPlugins(t, tc.plugins)
			}
		})
	}
}

type dagTestPlugin struct {
	executorMockDataProducerPlugin
	produces map[fwkplugin.DataKey]any
	consumes map[fwkplugin.DataKey]any
	execTime time.Time
	mu       sync.Mutex
}

func (p *dagTestPlugin) Produce(ctx context.Context, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) error {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.execTime = time.Now()
	return p.executorMockDataProducerPlugin.Produce(ctx, request, endpoints)
}

func (p *dagTestPlugin) Produces() map[fwkplugin.DataKey]any {
	return p.produces
}

func (p *dagTestPlugin) Consumes() fwkplugin.DataDependencies {
	return fwkplugin.DataDependencies{Required: p.consumes}
}

func TestExecutePluginsAsDAG(t *testing.T) {
	pluginA := &dagTestPlugin{
		executorMockDataProducerPlugin: executorMockDataProducerPlugin{name: "A", delay: 20 * time.Millisecond},
		produces:                       map[fwkplugin.DataKey]any{testKeyA: nil},
	}
	pluginB := &dagTestPlugin{
		executorMockDataProducerPlugin: executorMockDataProducerPlugin{name: "B"},
		consumes:                       map[fwkplugin.DataKey]any{testKeyA: nil},
		produces:                       map[fwkplugin.DataKey]any{testKeyB: nil},
	}
	pluginC := &dagTestPlugin{
		executorMockDataProducerPlugin: executorMockDataProducerPlugin{name: "C"},
		consumes:                       map[fwkplugin.DataKey]any{testKeyB: nil},
	}
	pluginD := &dagTestPlugin{
		executorMockDataProducerPlugin: executorMockDataProducerPlugin{name: "D"},
		consumes:                       map[fwkplugin.DataKey]any{testKeyA: nil},
	}
	pluginE := &dagTestPlugin{
		executorMockDataProducerPlugin: executorMockDataProducerPlugin{name: "E"},
	}
	pluginFail := &dagTestPlugin{
		executorMockDataProducerPlugin: executorMockDataProducerPlugin{name: "Fail", returnErr: errors.New("plugin failed")},
		produces:                       map[fwkplugin.DataKey]any{testKeyFail: nil},
	}
	pluginDependsOnFail := &dagTestPlugin{
		executorMockDataProducerPlugin: executorMockDataProducerPlugin{name: "DependsOnFail"},
		consumes:                       map[fwkplugin.DataKey]any{testKeyFail: nil},
	}

	testCases := []struct {
		name      string
		plugins   []fwkrh.DataProducer
		expectErr bool
		checkFunc func(t *testing.T, plugins []fwkrh.DataProducer)
	}{
		{
			name:    "no plugins",
			plugins: []fwkrh.DataProducer{},
		},
		{
			name:    "simple linear dependency (A -> B -> C)",
			plugins: []fwkrh.DataProducer{pluginA, pluginB, pluginC},
			checkFunc: func(t *testing.T, plugins []fwkrh.DataProducer) {
				pA := plugins[0].(*dagTestPlugin)
				pB := plugins[1].(*dagTestPlugin)
				pC := plugins[2].(*dagTestPlugin)

				assert.True(t, pA.executed, "Plugin A should have been executed")
				assert.True(t, pB.executed, "Plugin B should have been executed")
				assert.True(t, pC.executed, "Plugin C should have been executed")

				assert.True(t, pB.execTime.After(pA.execTime), "Plugin B should execute after A")
				assert.True(t, pC.execTime.After(pB.execTime), "Plugin C should execute after B")
			},
		},
		{
			name:    "DAG with multiple dependencies (A -> B, A -> D) and one independent (E)",
			plugins: []fwkrh.DataProducer{pluginA, pluginB, pluginD, pluginE},
			checkFunc: func(t *testing.T, plugins []fwkrh.DataProducer) {
				pA := plugins[0].(*dagTestPlugin)
				pB := plugins[1].(*dagTestPlugin)
				pD := plugins[2].(*dagTestPlugin)
				pE := plugins[3].(*dagTestPlugin)

				assert.True(t, pA.executed, "Plugin A should have been executed")
				assert.True(t, pB.executed, "Plugin B should have been executed")
				assert.True(t, pD.executed, "Plugin D should have been executed")
				assert.True(t, pE.executed, "Plugin E should have been executed")

				assert.True(t, pB.execTime.After(pA.execTime), "Plugin B should execute after A")
				assert.True(t, pD.execTime.After(pA.execTime), "Plugin D should execute after A")
			},
		},
		{
			name:      "dependency fails",
			plugins:   []fwkrh.DataProducer{pluginFail, pluginDependsOnFail},
			expectErr: true,
			checkFunc: func(t *testing.T, plugins []fwkrh.DataProducer) {
				pF := plugins[0].(*dagTestPlugin)
				pDOF := plugins[1].(*dagTestPlugin)

				assert.True(t, pF.executed, "Failing plugin should have been executed")
				assert.False(t, pDOF.executed, "Plugin depending on fail should not be executed")
			},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			// Reset execution state for plugins
			for _, p := range tc.plugins {
				plugin := p.(*dagTestPlugin)
				plugin.executed = false
				plugin.execTime = time.Time{}
			}

			err := executePluginsAsDAG(context.Background(), tc.plugins, &fwksched.InferenceRequest{}, nil)

			if tc.expectErr {
				assert.Error(t, err)
			} else {
				assert.NoError(t, err)
			}

			if tc.checkFunc != nil {
				tc.checkFunc(t, tc.plugins)
			}
		})
	}
}

var _ fwkrh.TimeoutAwareProducer = &timeoutAwareMockPlugin{}

// timeoutAwareMockPlugin is a DataProducer that declares its own timeout.
type timeoutAwareMockPlugin struct {
	executorMockDataProducerPlugin
	timeout time.Duration
}

func (p *timeoutAwareMockPlugin) ProduceTimeout() time.Duration { return p.timeout }

func TestProducerTimeout(t *testing.T) {
	testCases := []struct {
		name string
		p    fwkrh.DataProducer
		want time.Duration
	}{
		{
			name: "producer without timeout awareness uses default",
			p:    &executorMockDataProducerPlugin{name: "p1"},
			want: dataProducerTimeout,
		},
		{
			name: "declared timeout overrides the default",
			p:    &timeoutAwareMockPlugin{executorMockDataProducerPlugin: executorMockDataProducerPlugin{name: "tok"}, timeout: 30 * time.Second},
			want: 30 * time.Second,
		},
		{
			name: "non-positive declared timeout uses default",
			p:    &timeoutAwareMockPlugin{executorMockDataProducerPlugin: executorMockDataProducerPlugin{name: "zero"}, timeout: 0},
			want: dataProducerTimeout,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, producerTimeout(tc.p))
		})
	}
}

// writingProducer writes a fixed key regardless of what it declares, standing
// in for a producer whose implementation has drifted from its declaration.
type writingProducer struct {
	name     string
	declares map[fwkplugin.DataKey]any
	writes   fwkplugin.DataKey
}

func (p *writingProducer) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "writing-producer", Name: p.name}
}

func (p *writingProducer) Produces() map[fwkplugin.DataKey]any { return p.declares }

func (p *writingProducer) Produce(_ context.Context, _ *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) error {
	for _, endpoint := range endpoints {
		endpoint.Put(p.writes, testCloneable("value"))
	}
	return nil
}

type testCloneable string

func (c testCloneable) Clone() fwkdl.Cloneable { return c }

func TestExecutePluginsAsDAG_EnforcesProducesDeclaration(t *testing.T) {
	declared := fwkplugin.NewDataKey("declared", "writing-producer")
	undeclared := fwkplugin.NewDataKey("undeclared", "other-producer")

	newEndpoint := func() fwksched.Endpoint {
		return fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, &fwkdl.Metrics{}, fwkdl.NewAttributes())
	}

	t.Run("declared write reaches the endpoint", func(t *testing.T) {
		endpoint := newEndpoint()
		producer := &writingProducer{name: "p", declares: map[fwkplugin.DataKey]any{declared: nil}, writes: declared}
		datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{producer})

		err := executePluginsAsDAG(context.Background(), []fwkrh.DataProducer{producer},
			&fwksched.InferenceRequest{}, []fwksched.Endpoint{endpoint})

		require.NoError(t, err)
		_, ok := endpoint.Get(declared)
		assert.True(t, ok)
	})

	t.Run("undeclared write fails the producer and leaves the endpoint untouched", func(t *testing.T) {
		endpoint := newEndpoint()
		producer := &writingProducer{name: "p", declares: map[fwkplugin.DataKey]any{declared: nil}, writes: undeclared}
		datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{producer})

		err := executePluginsAsDAG(context.Background(), []fwkrh.DataProducer{producer},
			&fwksched.InferenceRequest{}, []fwksched.Endpoint{endpoint})

		require.Error(t, err, "a write outside Produces() must fail the producer rather than be dropped silently")
		assert.Contains(t, err.Error(), "undeclared")
		_, ok := endpoint.Get(undeclared)
		assert.False(t, ok)
	})
}
