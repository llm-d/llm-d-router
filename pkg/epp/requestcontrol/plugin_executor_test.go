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
	"encoding/json"
	"errors"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/go-logr/logr"
	"github.com/go-logr/logr/funcr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"sigs.k8s.io/controller-runtime/pkg/log"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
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

// panickingPlugin panics in Produce, as a producer that reads the body of a
// bodyless request (a WebSocket upgrade, #4990) would.
type panickingPlugin struct{}

func (*panickingPlugin) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "mock", Name: "panicking"}
}

func (*panickingPlugin) Produce(context.Context, *fwksched.InferenceRequest, []fwksched.Endpoint) error {
	panic("runtime error: invalid memory address or nil pointer dereference")
}

func (*panickingPlugin) Produces() map[fwkplugin.DataKey]any { return nil }

// counterSeries returns the series of the counter called name by their labels.
func counterSeries(t *testing.T, name string) map[string]float64 {
	t.Helper()
	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	got := map[string]float64{}
	for _, family := range families {
		if family.GetName() != name {
			continue
		}
		for _, metric := range family.GetMetric() {
			var labels []string
			for _, label := range metric.GetLabel() {
				labels = append(labels, label.GetName()+"="+label.GetValue())
			}
			got[strings.Join(labels, ",")] = metric.GetCounter().GetValue()
		}
	}
	return got
}

// TestDataProducerPluginsWithTimeout_RecoversProducerPanic runs a producer that
// panics, on the producer goroutine and on the caller's (executePluginsAsDAG).
// Expects a typed error without the panic value, one count in
// plugin_panics_total and one log line with the stack, not a crashed process.
func TestDataProducerPluginsWithTimeout_RecoversProducerPanic(t *testing.T) {
	metrics.Register()
	t.Cleanup(metrics.Reset)
	producers := []fwkrh.DataProducer{&panickingPlugin{}}
	for _, tt := range []struct {
		name           string
		extensionPoint string
		run            func(ctx context.Context) error
	}{
		{
			name:           "producer_goroutine",
			extensionPoint: fwkrh.RequestHandlingDataProducerExtensionPoint,
			run: func(ctx context.Context) error {
				return dataProducerPluginsWithTimeout(ctx, log.FromContext(ctx), fwkrh.RequestHandlingDataProducerExtensionPoint,
					time.Second, &datalayer.ScopeBuffer{}, producers, &fwksched.InferenceRequest{}, nil)
			},
		},
		{
			name:           "caller_goroutine",
			extensionPoint: fwkrh.DataProducerExtensionPoint,
			run: func(ctx context.Context) error {
				return executePluginsAsDAG(ctx, producers, &fwksched.InferenceRequest{}, nil)
			},
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			metrics.Reset()
			var logs []string
			logger := funcr.New(func(_, args string) { logs = append(logs, args) }, funcr.Options{})

			err := tt.run(log.IntoContext(t.Context(), logger))

			var panicked *producerPanicError
			require.ErrorAs(t, err, &panicked)
			assert.Equal(t, errcommon.Error{
				Code: errcommon.Internal,
				Msg:  tt.extensionPoint + " plugin panicking/mock panicked",
			}, panicked.err)
			assert.ErrorContains(t, err, `DataProducer "panicking/mock" failed`)
			assert.NotContains(t, err.Error(), "nil pointer")

			assert.Equal(t, map[string]float64{
				"extension_point=" + tt.extensionPoint + ",plugin_name=panicking,plugin_type=mock": 1,
			}, counterSeries(t, "llm_d_epp_plugin_panics_total"))

			require.Len(t, logs, 1)
			assert.Contains(t, logs[0], `"extensionPoint"="`+tt.extensionPoint+`"`)
			assert.Contains(t, logs[0], "nil pointer")
			assert.Contains(t, logs[0], "(*panickingPlugin).Produce", "stack")
		})
	}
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
		logr.Discard(),
		fwkrh.DataProducerExtensionPoint,
		20*time.Millisecond,
		&datalayer.ScopeBuffer{},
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
		logr.Discard(),
		fwkrh.DataProducerExtensionPoint,
		20*time.Millisecond,
		&datalayer.ScopeBuffer{},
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
		logr.Discard(),
		fwkrh.DataProducerExtensionPoint,
		20*time.Millisecond,
		&datalayer.ScopeBuffer{},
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
		logr.Discard(),
		fwkrh.DataProducerExtensionPoint,
		plugin.ProduceTimeout(),
		&datalayer.ScopeBuffer{},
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
		logr.Discard(),
		fwkrh.DataProducerExtensionPoint,
		20*time.Millisecond,
		&datalayer.ScopeBuffer{},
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

// lateBodyPlugin runs fn on its scoped request after the timeout path returns,
// modeling an abandoned producer that keeps reading or writing request.Body.
type lateBodyPlugin struct {
	started     chan struct{}
	release     chan struct{}
	done        chan struct{}
	releaseOnce sync.Once
	fn          func(*fwksched.InferenceRequest)
}

func (p *lateBodyPlugin) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "mock", Name: "late-body"}
}

func (p *lateBodyPlugin) Produce(_ context.Context, request *fwksched.InferenceRequest, _ []fwksched.Endpoint) error {
	defer close(p.done)
	close(p.started)
	<-p.release
	p.fn(request)
	return nil
}

func (p *lateBodyPlugin) Produces() map[fwkplugin.DataKey]any { return nil }

func (p *lateBodyPlugin) ProduceTimeout() time.Duration { return 20 * time.Millisecond }

func (p *lateBodyPlugin) stop() {
	p.releaseOnce.Do(func() { close(p.release) })
}

func TestDataProducerPluginsWithTimeout_LateBodyReadIsIsolated(t *testing.T) {
	originalKV := map[string]any{"existing": true}
	originalItems := []any{map[string]any{"role": "user"}, "keep"}
	originalPayload := fwkrequest.PayloadMap{
		"model":                         "m",
		"messages":                      json.RawMessage(`[{"role":"user","content":"hi"}]`),
		"items":                         originalItems,
		reqcommon.FieldKVTransferParams: originalKV,
	}
	// RawBody is nil so WirePayload returns Payload even before Mutated is set.
	originalBody := &fwkrequest.InferenceRequestBody{
		Payload: originalPayload,
	}
	request := &fwksched.InferenceRequest{Body: originalBody}

	var (
		observedBytes []byte
		observedErr   error
	)
	plugin := &lateBodyPlugin{
		started: make(chan struct{}),
		release: make(chan struct{}),
		done:    make(chan struct{}),
		fn: func(req *fwksched.InferenceRequest) {
			marshaler, ok := req.Body.WirePayload().(fwkrequest.Marshaler)
			if !ok {
				observedErr = errors.New("wire payload is not a Marshaler")
				return
			}
			observedBytes, observedErr = marshaler.Marshal()
		},
	}
	t.Cleanup(plugin.stop)

	err := dataProducerPluginsWithTimeout(
		t.Context(),
		logr.Discard(),
		fwkrh.DataProducerExtensionPoint,
		plugin.ProduceTimeout(),
		&datalayer.ScopeBuffer{},
		[]fwkrh.DataProducer{plugin},
		request,
		nil,
	)
	require.ErrorIs(t, err, context.DeadlineExceeded)
	<-plugin.started
	t.Cleanup(func() {
		plugin.stop()
		<-plugin.done
	})

	// Release before mutating so -race observes any shared-state overlap.
	plugin.stop()

	request.Body.MutatePayloadMap(func(m fwkrequest.PayloadMap) {
		kv := m[reqcommon.FieldKVTransferParams].(map[string]any)
		kv[reqcommon.FieldRemoteKVSource] = "10.0.0.1:5555"
		m[reqcommon.FieldKVTransferParams] = kv
		items := m["items"].([]any)
		items[0].(map[string]any)["role"] = "assistant"
		items[1] = "changed"
	})
	rewritten, mutated, err := parsers.RewritePriority(
		fwkrh.PriorityRewriteContext{},
		request.Body.Payload.(fwkrequest.MarshalablePayload),
		5,
	)
	require.NoError(t, err)
	require.True(t, mutated)
	request.Body.Payload = rewritten
	request.Body.Mutated = true

	<-plugin.done
	require.NoError(t, observedErr)

	var observed map[string]any
	require.NoError(t, json.Unmarshal(observedBytes, &observed))
	assert.NotContains(t, observed, reqcommon.FieldPriority)
	observedKV, ok := observed[reqcommon.FieldKVTransferParams].(map[string]any)
	require.True(t, ok)
	assert.Equal(t, map[string]any{"existing": true}, observedKV)
	assert.Equal(t, []any{map[string]any{"role": "user"}, "keep"}, observed["items"])

	assert.False(t, originalBody.Mutated)
	assert.True(t, request.Body.Mutated)
	assert.NotContains(t, originalPayload, reqcommon.FieldPriority)
	assert.NotContains(t, originalKV, reqcommon.FieldRemoteKVSource)
	assert.Equal(t, "user", originalItems[0].(map[string]any)["role"])
	assert.Equal(t, "keep", originalItems[1])

	detachedPayload, ok := request.Body.Payload.(fwkrequest.PayloadMap)
	require.True(t, ok)
	assert.Equal(t, 5, detachedPayload[reqcommon.FieldPriority])
	detachedKV, ok := detachedPayload[reqcommon.FieldKVTransferParams].(map[string]any)
	require.True(t, ok)
	assert.Equal(t, "10.0.0.1:5555", detachedKV[reqcommon.FieldRemoteKVSource])
	assert.Equal(t, "assistant", detachedPayload["items"].([]any)[0].(map[string]any)["role"])
	assert.Equal(t, "changed", detachedPayload["items"].([]any)[1])
}

// onCancelWritePlugin runs optional hooks before and after ctx cancellation so
// tests can pin pre-deadline writes and writes overlapping with <-ctx.Done().
type onCancelWritePlugin struct {
	beforeCancel func(*fwksched.InferenceRequest)
	done         chan struct{}
	fn           func(*fwksched.InferenceRequest)
}

func (p *onCancelWritePlugin) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "mock", Name: "on-cancel-write"}
}

func (p *onCancelWritePlugin) Produce(ctx context.Context, request *fwksched.InferenceRequest, _ []fwksched.Endpoint) error {
	defer close(p.done)
	if p.beforeCancel != nil {
		p.beforeCancel(request)
	}
	<-ctx.Done()
	if p.fn != nil {
		p.fn(request)
	}
	return ctx.Err()
}

func (p *onCancelWritePlugin) Produces() map[fwkplugin.DataKey]any { return nil }

func (p *onCancelWritePlugin) ProduceTimeout() time.Duration { return 20 * time.Millisecond }

func TestDataProducerPluginsWithTimeout_LateTokenizedWriteIsIsolated(t *testing.T) {
	t.Run("nil_tokenized", func(t *testing.T) {
		request := &fwksched.InferenceRequest{
			Body: &fwkrequest.InferenceRequestBody{Model: "m"},
		}
		plugin := &lateBodyPlugin{
			started: make(chan struct{}),
			release: make(chan struct{}),
			done:    make(chan struct{}),
			fn: func(req *fwksched.InferenceRequest) {
				req.Body.TokenizedRequest = fwkrequest.NewTokenizedRequest([][]uint32{{1, 2, 3}})
			},
		}
		t.Cleanup(plugin.stop)

		err := dataProducerPluginsWithTimeout(
			t.Context(),
			logr.Discard(),
			fwkrh.DataProducerExtensionPoint,
			plugin.ProduceTimeout(),
			&datalayer.ScopeBuffer{},
			[]fwkrh.DataProducer{plugin},
			request,
			nil,
		)
		require.ErrorIs(t, err, context.DeadlineExceeded)
		<-plugin.started
		t.Cleanup(func() {
			plugin.stop()
			<-plugin.done
		})

		plugin.stop()
		view := request.Body.ResponsePhaseView()
		gotTokenized := request.Body.TokenizedRequest
		<-plugin.done

		assert.Nil(t, gotTokenized)
		assert.Nil(t, view.TokenizedRequest)
		assert.Nil(t, request.Body.TokenizedRequest)
	})

	t.Run("prepopulated_cache_salt", func(t *testing.T) {
		request := &fwksched.InferenceRequest{
			Body: &fwkrequest.InferenceRequestBody{
				Model:            "m",
				TokenizedRequest: fwkrequest.NewTokenizedRequest([][]uint32{{1, 2, 3}}),
			},
		}
		plugin := &lateBodyPlugin{
			started: make(chan struct{}),
			release: make(chan struct{}),
			done:    make(chan struct{}),
			fn: func(req *fwksched.InferenceRequest) {
				req.Body.TokenizedRequest.CacheSalt = "late-salt"
			},
		}
		t.Cleanup(plugin.stop)

		err := dataProducerPluginsWithTimeout(
			t.Context(),
			logr.Discard(),
			fwkrh.DataProducerExtensionPoint,
			plugin.ProduceTimeout(),
			&datalayer.ScopeBuffer{},
			[]fwkrh.DataProducer{plugin},
			request,
			nil,
		)
		require.ErrorIs(t, err, context.DeadlineExceeded)
		<-plugin.started
		t.Cleanup(func() {
			plugin.stop()
			<-plugin.done
		})

		plugin.stop()
		gotSalt := request.Body.TokenizedRequest.CacheSalt
		<-plugin.done

		assert.Empty(t, gotSalt)
		assert.Empty(t, request.Body.TokenizedRequest.CacheSalt)
		assert.Equal(t, []uint32{1, 2, 3}, request.Body.TokenizedRequest.Prompts[0].TokenIDs)
	})

	t.Run("write_on_cancel_uses_prelaunch_snapshot", func(t *testing.T) {
		request := &fwksched.InferenceRequest{
			Body: &fwkrequest.InferenceRequestBody{
				Model:            "m",
				TokenizedRequest: fwkrequest.NewTokenizedRequest([][]uint32{{1, 2, 3}}),
			},
		}
		plugin := &onCancelWritePlugin{
			done: make(chan struct{}),
			fn: func(req *fwksched.InferenceRequest) {
				req.Body.TokenizedRequest.CacheSalt = "late-salt"
				req.Body.TokenizedRequest = fwkrequest.NewTokenizedRequest([][]uint32{{9}})
			},
		}

		err := dataProducerPluginsWithTimeout(
			t.Context(),
			logr.Discard(),
			fwkrh.DataProducerExtensionPoint,
			plugin.ProduceTimeout(),
			&datalayer.ScopeBuffer{},
			[]fwkrh.DataProducer{plugin},
			request,
			nil,
		)
		require.ErrorIs(t, err, context.DeadlineExceeded)
		<-plugin.done

		require.NotNil(t, request.Body.TokenizedRequest)
		assert.Empty(t, request.Body.TokenizedRequest.CacheSalt)
		assert.Equal(t, []uint32{1, 2, 3}, request.Body.TokenizedRequest.Prompts[0].TokenIDs)
	})

	t.Run("pre_deadline_write_is_dropped", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			request := &fwksched.InferenceRequest{
				Body: &fwkrequest.InferenceRequestBody{Model: "m"},
			}
			wrote := make(chan struct{})
			plugin := &onCancelWritePlugin{
				beforeCancel: func(req *fwksched.InferenceRequest) {
					tp := fwkrequest.NewTokenizedRequest([][]uint32{{1, 2, 3}})
					tp.CacheSalt = "pre-deadline"
					req.Body.TokenizedRequest = tp
					close(wrote)
				},
				done: make(chan struct{}),
			}

			err := dataProducerPluginsWithTimeout(
				t.Context(),
				logr.Discard(),
				fwkrh.DataProducerExtensionPoint,
				plugin.ProduceTimeout(),
				&datalayer.ScopeBuffer{},
				[]fwkrh.DataProducer{plugin},
				request,
				nil,
			)
			require.ErrorIs(t, err, context.DeadlineExceeded)
			select {
			case <-wrote:
			default:
				t.Fatal("producer write did not complete before timeout")
			}
			<-plugin.done

			assert.Nil(t, request.Body.TokenizedRequest)
		})
	})
}

func TestDataProducerPluginsWithTimeout_BodyLifecycle(t *testing.T) {
	t.Run("nil_body_stays_nil_on_timeout", func(t *testing.T) {
		request := &fwksched.InferenceRequest{}
		plugin := &onCancelWritePlugin{
			done: make(chan struct{}),
			fn:   func(*fwksched.InferenceRequest) {},
		}

		err := dataProducerPluginsWithTimeout(
			t.Context(),
			logr.Discard(),
			fwkrh.DataProducerExtensionPoint,
			plugin.ProduceTimeout(),
			&datalayer.ScopeBuffer{},
			[]fwkrh.DataProducer{plugin},
			request,
			nil,
		)
		require.ErrorIs(t, err, context.DeadlineExceeded)
		<-plugin.done

		assert.Nil(t, request.Body)
	})

	t.Run("preserves_body_pointer_and_tokens_without_timeout", func(t *testing.T) {
		originalBody := &fwkrequest.InferenceRequestBody{Model: "m"}
		request := &fwksched.InferenceRequest{Body: originalBody}
		plugin := &lateBodyPlugin{
			started: make(chan struct{}),
			release: make(chan struct{}),
			done:    make(chan struct{}),
			fn: func(req *fwksched.InferenceRequest) {
				req.Body.TokenizedRequest = fwkrequest.NewTokenizedRequest([][]uint32{{4, 5}})
			},
		}
		close(plugin.release)

		err := dataProducerPluginsWithTimeout(
			t.Context(),
			logr.Discard(),
			fwkrh.DataProducerExtensionPoint,
			time.Second,
			&datalayer.ScopeBuffer{},
			[]fwkrh.DataProducer{plugin},
			request,
			nil,
		)
		require.NoError(t, err)
		<-plugin.done

		assert.Same(t, originalBody, request.Body)
		require.NotNil(t, request.Body.TokenizedRequest)
		assert.Equal(t, []uint32{4, 5}, request.Body.TokenizedRequest.Prompts[0].TokenIDs)
	})
}

func TestDetachRequestBody(t *testing.T) {
	t.Run("clones_nested_payload_map_and_preserves_typed_nils", func(t *testing.T) {
		nestedPayload := fwkrequest.PayloadMap{"k": "orig"}
		var nilPayloadMap fwkrequest.PayloadMap
		var nilMap map[string]any
		var nilSlice []any

		snapshot := fwkrequest.InferenceRequestBody{
			Payload: fwkrequest.PayloadMap{
				"nested_payload": nestedPayload,
				"nil_payload":    nilPayloadMap,
				"nil_map":        nilMap,
				"nil_slice":      nilSlice,
				"raw":            json.RawMessage(`{"a":1}`),
			},
		}

		detached := detachRequestBody(snapshot, fwkrequest.TokenizedRequest{})
		cloned, ok := detached.Payload.(fwkrequest.PayloadMap)
		require.True(t, ok)

		clonedNested, ok := cloned["nested_payload"].(fwkrequest.PayloadMap)
		require.True(t, ok)
		clonedNested["k"] = "mutated"
		assert.Equal(t, "orig", nestedPayload["k"])

		gotNilPayload, ok := cloned["nil_payload"].(fwkrequest.PayloadMap)
		require.True(t, ok)
		assert.Nil(t, gotNilPayload)
		_, hasMap := gotNilPayload.AsMap()
		assert.False(t, hasMap)

		gotNilMap, ok := cloned["nil_map"].(map[string]any)
		require.True(t, ok)
		assert.Nil(t, gotNilMap)

		gotNilSlice, ok := cloned["nil_slice"].([]any)
		require.True(t, ok)
		assert.Nil(t, gotNilSlice)

		assert.Equal(t, json.RawMessage(`{"a":1}`), cloned["raw"])
	})

	t.Run("preserves_nil_payload_map", func(t *testing.T) {
		var nilPayload fwkrequest.PayloadMap
		detached := detachRequestBody(fwkrequest.InferenceRequestBody{Payload: nilPayload}, fwkrequest.TokenizedRequest{})
		got, ok := detached.Payload.(fwkrequest.PayloadMap)
		require.True(t, ok)
		assert.Nil(t, got)
		_, hasMap := got.AsMap()
		assert.False(t, hasMap)
	})

	t.Run("preserves_non_map_payloads", func(t *testing.T) {
		raw := fwkrequest.RawPayload(`{"model":"m"}`)
		detachedRaw := detachRequestBody(fwkrequest.InferenceRequestBody{Payload: raw}, fwkrequest.TokenizedRequest{})
		assert.Equal(t, raw, detachedRaw.Payload)

		bytesPayload := fwkrequest.PayloadBytes{0x01, 0x02}
		detachedBytes := detachRequestBody(fwkrequest.InferenceRequestBody{Payload: bytesPayload}, fwkrequest.TokenizedRequest{})
		assert.Equal(t, bytesPayload, detachedBytes.Payload)
	})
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

			err := dataProducerPluginsWithTimeout(ctx, logr.Discard(), fwkrh.DataProducerExtensionPoint, tc.timeout, &datalayer.ScopeBuffer{}, tc.plugins, &fwksched.InferenceRequest{}, nil)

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

type scopeInspectProducer struct {
	name     string
	produces map[fwkplugin.DataKey]any
	consumes fwkplugin.DataDependencies
	timeout  time.Duration
	fn       func(ctx context.Context, endpoints []fwksched.Endpoint) error
}

func (p *scopeInspectProducer) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "scope-inspect", Name: p.name}
}

func (p *scopeInspectProducer) Produces() map[fwkplugin.DataKey]any  { return p.produces }
func (p *scopeInspectProducer) Consumes() fwkplugin.DataDependencies { return p.consumes }
func (p *scopeInspectProducer) ProduceTimeout() time.Duration        { return p.timeout }
func (p *scopeInspectProducer) Produce(ctx context.Context, _ *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) error {
	return p.fn(ctx, endpoints)
}

func TestRunDataProducers_ReusesScopeBuffer(t *testing.T) {
	keyA := fwkplugin.NewDataKey("reuse_a", "scope-inspect")
	keyB := fwkplugin.NewDataKey("reuse_b", "scope-inspect")
	endpoints := []fwksched.Endpoint{
		fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, &fwkdl.Metrics{}, fwkdl.NewAttributes()),
		fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, &fwkdl.Metrics{}, fwkdl.NewAttributes()),
	}

	var p1Wrapper, p2Wrapper, p3Wrapper *datalayer.ScopedEndpoint
	var p2SawA, p3SawA bool

	p1 := &scopeInspectProducer{
		name:     "p1",
		produces: map[fwkplugin.DataKey]any{keyA: nil},
		fn: func(_ context.Context, eps []fwksched.Endpoint) error {
			p1Wrapper = eps[0].(*datalayer.ScopedEndpoint)
			for _, ep := range eps {
				ep.Put(keyA, testCloneable("a"))
			}
			return nil
		},
	}
	p2 := &scopeInspectProducer{
		name:     "p2",
		produces: map[fwkplugin.DataKey]any{keyB: nil},
		consumes: fwkplugin.DataDependencies{Required: map[fwkplugin.DataKey]any{keyA: nil}},
		fn: func(_ context.Context, eps []fwksched.Endpoint) error {
			p2Wrapper = eps[0].(*datalayer.ScopedEndpoint)
			_, p2SawA = eps[0].Get(keyA)
			for _, ep := range eps {
				ep.Put(keyB, testCloneable("b"))
			}
			return nil
		},
	}
	p3 := &scopeInspectProducer{
		name: "p3",
		fn: func(_ context.Context, eps []fwksched.Endpoint) error {
			p3Wrapper = eps[0].(*datalayer.ScopedEndpoint)
			_, p3SawA = eps[0].Get(keyA)
			return nil
		},
	}
	datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{p1, p2, p3})

	d := &Director{}
	err := d.runDataProducers(t.Context(), fwkrh.DataProducerExtensionPoint,
		[]fwkrh.DataProducer{p1, p2, p3}, &fwksched.InferenceRequest{}, endpoints, map[string]struct{}{})
	require.NoError(t, err)

	require.NotNil(t, p1Wrapper)
	assert.Same(t, p1Wrapper, p2Wrapper, "sequential producers must reuse ScopedEndpoint wrappers")
	assert.Same(t, p1Wrapper, p3Wrapper, "sequential producers must reuse ScopedEndpoint wrappers")
	assert.True(t, p2SawA, "consumer declaring keyA must read keyA")
	assert.False(t, p3SawA, "reused wrapper must confine undeclared producer from reading keyA")
	for _, ep := range endpoints {
		_, okA := ep.Get(keyA)
		_, okB := ep.Get(keyB)
		assert.True(t, okA)
		assert.True(t, okB)
	}
}

func TestRunDataProducers_DetachesScopeBufferOnFailure(t *testing.T) {
	t.Run("abandoned_goroutine_reads_endpoints_after_timeout", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			keyA := fwkplugin.NewDataKey("detach_a", "scope-inspect")
			keyB := fwkplugin.NewDataKey("detach_b", "scope-inspect")
			endpoints := []fwksched.Endpoint{
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, &fwkdl.Metrics{}, fwkdl.NewAttributes()),
			}

			var p1Wrapper, p2Wrapper *datalayer.ScopedEndpoint
			release := make(chan struct{})
			p1Done := make(chan struct{})
			p1 := &scopeInspectProducer{
				name:     "slow-reader",
				produces: map[fwkplugin.DataKey]any{keyA: nil},
				timeout:  20 * time.Millisecond,
				fn: func(ctx context.Context, eps []fwksched.Endpoint) error {
					defer close(p1Done)
					p1Wrapper = eps[0].(*datalayer.ScopedEndpoint)
					<-ctx.Done()
					for range 100 {
						_ = eps[0].GetMetadata()
						_, _ = eps[0].Get(keyA)
					}
					<-release
					return ctx.Err()
				},
			}
			p2 := &scopeInspectProducer{
				name:     "next-producer",
				produces: map[fwkplugin.DataKey]any{keyB: nil},
				fn: func(_ context.Context, eps []fwksched.Endpoint) error {
					p2Wrapper = eps[0].(*datalayer.ScopedEndpoint)
					eps[0].Put(keyB, testCloneable("b"))
					return nil
				},
			}
			datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{p1, p2})

			d := &Director{}
			err := d.runDataProducers(t.Context(), fwkrh.DataProducerExtensionPoint,
				[]fwkrh.DataProducer{p1, p2}, &fwksched.InferenceRequest{}, endpoints, map[string]struct{}{})
			close(release)
			<-p1Done

			require.ErrorContains(t, err, "DataProducer execution timed out")
			require.ErrorIs(t, err, context.DeadlineExceeded)
			require.NotNil(t, p1Wrapper)
			require.NotNil(t, p2Wrapper)
			assert.NotSame(t, p1Wrapper, p2Wrapper, "timed-out producer must detach ScopeBuffer before next producer runs")
			_, okB := endpoints[0].Get(keyB)
			assert.True(t, okB)
		})
	})

	t.Run("producer_error_detaches_scope_buffer", func(t *testing.T) {
		keyB := fwkplugin.NewDataKey("detach_err_b", "scope-inspect")
		endpoints := []fwksched.Endpoint{
			fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, &fwkdl.Metrics{}, fwkdl.NewAttributes()),
		}

		errBoom := errors.New("producer failed")
		release := make(chan struct{})
		readerDone := make(chan struct{})
		var p1Wrapper, p2Wrapper *datalayer.ScopedEndpoint

		p1 := &scopeInspectProducer{
			name:    "error-retainer",
			timeout: time.Second,
			fn: func(_ context.Context, eps []fwksched.Endpoint) error {
				p1Wrapper = eps[0].(*datalayer.ScopedEndpoint)
				go func() {
					defer close(readerDone)
					<-release
					for range 100 {
						_ = eps[0].GetMetadata()
					}
				}()
				return errBoom
			},
		}
		p2 := &scopeInspectProducer{
			name:     "post-error-producer",
			produces: map[fwkplugin.DataKey]any{keyB: nil},
			fn: func(_ context.Context, eps []fwksched.Endpoint) error {
				p2Wrapper = eps[0].(*datalayer.ScopedEndpoint)
				eps[0].Put(keyB, testCloneable("b"))
				return nil
			},
		}
		datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{p1, p2})

		var scopeBuf datalayer.ScopeBuffer
		req := &fwksched.InferenceRequest{}
		err := dataProducerPluginsWithTimeout(t.Context(), logr.Discard(), fwkrh.DataProducerExtensionPoint,
			p1.ProduceTimeout(), &scopeBuf, []fwkrh.DataProducer{p1}, req, endpoints)
		require.ErrorIs(t, err, errBoom)

		close(release)
		err = dataProducerPluginsWithTimeout(t.Context(), logr.Discard(), fwkrh.DataProducerExtensionPoint,
			time.Second, &scopeBuf, []fwkrh.DataProducer{p2}, req, endpoints)
		<-readerDone

		require.NoError(t, err)
		require.NotNil(t, p1Wrapper)
		require.NotNil(t, p2Wrapper)
		assert.NotSame(t, p1Wrapper, p2Wrapper, "producer error must detach ScopeBuffer")
		_, okB := endpoints[0].Get(keyB)
		assert.True(t, okB)
	})
}
