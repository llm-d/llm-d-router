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

package tokenizer

import (
	"context"
	"io"
	"net/http"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func newTestLimiter(t *testing.T, cfg concurrencyLimitConfig) *renderConcurrencyLimiter {
	t.Helper()
	limiters, err := newRenderConcurrencyLimiters(&cfg, map[string]time.Duration{chatRenderPath: 4 * time.Second})
	require.NoError(t, err)
	return limiters[chatRenderPath]
}

func TestRenderConcurrencyLimit_Config(t *testing.T) {
	r, err := newVLLMHTTPRenderer(&vllmConfig{Timeout: "4s", MMTimeout: "20s", ConcurrencyLimit: &concurrencyLimitConfig{}})
	require.NoError(t, err)
	require.Len(t, r.limiters, len(renderPaths))
	// The default target latency is a quarter of each render path's budget.
	assert.Equal(t, time.Second, r.limiters[completionsRenderPath].targetLatency)
	for _, path := range []string{chatRenderPath, messagesRenderPath, responsesRenderPath} {
		assert.Equal(t, 5*time.Second, r.limiters[path].targetLatency, path)
	}
	l := r.limiters[chatRenderPath]
	assert.Equal(t, defaultConcurrencyInitialLimit, l.currentLimit())
	assert.Equal(t, float64(defaultConcurrencyMinLimit), l.minLimit)
	assert.Equal(t, float64(defaultConcurrencyMaxLimit), l.maxLimit)

	l = newTestLimiter(t, concurrencyLimitConfig{TargetLatency: "300ms", MaxLimit: 8})
	assert.Equal(t, 300*time.Millisecond, l.targetLatency)
	assert.Equal(t, 8, l.currentLimit(), "the default initial limit is capped at maxLimit")

	for _, tc := range []struct {
		name string
		cfg  concurrencyLimitConfig
	}{
		{"negative limit", concurrencyLimitConfig{MinLimit: -1}},
		{"initial below min", concurrencyLimitConfig{InitialLimit: 2, MinLimit: 4}},
		{"initial above max", concurrencyLimitConfig{InitialLimit: 50, MaxLimit: 10}},
		{"unparsable target", concurrencyLimitConfig{TargetLatency: "fast"}},
		{"zero target", concurrencyLimitConfig{TargetLatency: "0s"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := newVLLMHTTPRenderer(&vllmConfig{ConcurrencyLimit: &tc.cfg})
			require.Error(t, err)
		})
	}
}

func TestRenderConcurrencyLimit_CapsInFlightCalls(t *testing.T) {
	l := newTestLimiter(t, concurrencyLimitConfig{InitialLimit: 2})
	require.True(t, l.acquire())
	require.True(t, l.acquire())
	assert.False(t, l.acquire(), "a call over the limit is skipped")

	l.release()
	assert.Equal(t, 2, l.currentLimit(), "release does not adapt the limit")
	assert.True(t, l.acquire())
}

func TestRenderConcurrencyLimit_ConcurrentAcquireStaysWithinLimit(t *testing.T) {
	l := newTestLimiter(t, concurrencyLimitConfig{InitialLimit: 5})
	var admitted atomic.Int32
	var wg sync.WaitGroup
	for range 50 {
		wg.Go(func() {
			if l.acquire() {
				admitted.Add(1)
			}
		})
	}
	wg.Wait()
	assert.Equal(t, int32(5), admitted.Load())
}

func TestRenderConcurrencyLimit_Adapts(t *testing.T) {
	// Target latency is 1s: a quarter of the 4s budget.
	for _, tc := range []struct {
		name    string
		latency time.Duration
		result  string
		inUse   int
		want    float64
	}{
		{"timeout shrinks", 4 * time.Second, renderResultTimeout, 1, 9},
		{"slow success shrinks", 2 * time.Second, renderResultSuccess, 1, 9},
		{"fast success at half the limit grows", 100 * time.Millisecond, renderResultSuccess, 5, 10.1},
		{"fast success below half the limit holds", 100 * time.Millisecond, renderResultSuccess, 4, 10},
		{"fast failure holds", 100 * time.Millisecond, renderResultError, 5, 10},
		{"cancellation holds", 3 * time.Second, renderResultCanceled, 5, 10},
	} {
		t.Run(tc.name, func(t *testing.T) {
			l := newTestLimiter(t, concurrencyLimitConfig{InitialLimit: 10})
			for range tc.inUse {
				require.True(t, l.acquire())
			}
			l.complete(tc.latency, tc.result)
			assert.InDelta(t, tc.want, l.limit, 1e-9)
			assert.Equal(t, tc.inUse-1, l.inflight)
		})
	}
}

func TestRenderConcurrencyLimit_StaysWithinBounds(t *testing.T) {
	l := newTestLimiter(t, concurrencyLimitConfig{InitialLimit: 3, MinLimit: 2, MaxLimit: 4})
	for range 20 {
		require.True(t, l.acquire())
		l.complete(time.Hour, renderResultTimeout)
	}
	assert.Equal(t, 2, l.currentLimit())

	for range 100 {
		require.True(t, l.acquire())
		require.True(t, l.acquire())
		l.complete(time.Millisecond, renderResultSuccess)
		l.release()
	}
	assert.Equal(t, 4, l.currentLimit())
}

// TestProduce_RenderConcurrencyLimit drives the limit through the HTTP render
// path: calls over the limit skip rendering without an error and without
// reaching the endpoint, and completed calls adapt the limit.
func TestProduce_RenderConcurrencyLimit(t *testing.T) {
	var requests atomic.Int32
	release := make(chan struct{})
	r := newRenderServer(t, vllmConfig{
		MMTimeout:        "10s",
		ConcurrencyLimit: &concurrencyLimitConfig{InitialLimit: 2, TargetLatency: "1h"},
	}, func(w http.ResponseWriter, _ *http.Request) {
		requests.Add(1)
		<-release
		_, _ = io.WriteString(w, `{"token_ids":[1,2]}`)
	})
	// Registered after the server so held requests return before it closes.
	var once sync.Once
	t.Cleanup(func() { once.Do(func() { close(release) }) })
	p := newTestPlugin(r)
	limit := func() float64 {
		return testutil.ToFloat64(renderConcurrencyLimit.WithLabelValues(PluginType, r.pluginName, chatRenderPath))
	}

	var wg sync.WaitGroup
	for range 2 {
		wg.Go(func() {
			request := chatRequest()
			assert.NoError(t, p.Produce(context.Background(), request, nil))
			assert.NotNil(t, request.Body.TokenizedRequest)
		})
	}
	require.Eventually(t, func() bool { return requests.Load() == 2 }, 5*time.Second, time.Millisecond)

	request := chatRequest()
	require.NoError(t, p.Produce(context.Background(), request, nil))
	assert.Nil(t, request.Body.TokenizedRequest)
	assert.Equal(t, int32(2), requests.Load(), "the skipped call does not reach the render endpoint")
	assert.Equal(t, 1.0, testutil.ToFloat64(renderSkippedTotal.WithLabelValues(PluginType, r.pluginName, chatRenderPath, renderSkipConcurrencyLimit)))

	once.Do(func() { close(release) })
	wg.Wait()
	assert.Equal(t, 0, r.limiters[chatRenderPath].inflight)
	assert.InDelta(t, 2.5, r.limiters[chatRenderPath].limit, 1e-9, "the first call completes at the limit and grows it; the second, with half the limit idle, holds it")
	assert.Equal(t, 2.0, limit())
}

func TestRenderConcurrencyLimit_WithCircuitBreaker(t *testing.T) {
	r := newRenderServer(t, vllmConfig{
		CircuitBreaker:   &circuitBreakerConfig{ConsecutiveTimeouts: 1},
		ConcurrencyLimit: &concurrencyLimitConfig{InitialLimit: 1},
	}, func(w http.ResponseWriter, _ *http.Request) {
		_, _ = io.WriteString(w, `{"token_ids":[1]}`)
	})
	clock := &fakeClock{t: time.Unix(1_800_000_000, 0)}
	setBreakerClocks(r, clock)
	b, l := r.breakers[chatRenderPath], r.limiters[chatRenderPath]
	call(t, b, renderResultTimeout)
	require.Equal(t, circuitOpen, b.state)

	// A call the breaker skips gives its slot back.
	require.ErrorIs(t, renderPath(context.Background(), r, chatRenderPath), errRenderCircuitOpen)
	assert.Equal(t, 0, l.inflight)

	// A call the limit skips does not take the half-open probe.
	clock.advance(b.openFor())
	require.True(t, l.acquire())
	require.ErrorIs(t, renderPath(context.Background(), r, chatRenderPath), errRenderConcurrencyLimited)
	assert.Equal(t, circuitOpen, b.state)
	l.release()
	require.NoError(t, renderPath(context.Background(), r, chatRenderPath))
	assert.Equal(t, circuitClosed, b.state)
}

func TestRenderConcurrencyLimit_UnobservedCallsBypass(t *testing.T) {
	r := newRenderServer(t, vllmConfig{ConcurrencyLimit: &concurrencyLimitConfig{InitialLimit: 1}}, func(w http.ResponseWriter, _ *http.Request) {
		_, _ = io.WriteString(w, `{"token_ids":[1]}`)
	})
	l := r.limiters[chatRenderPath]
	require.True(t, l.acquire())

	require.ErrorIs(t, renderPath(context.Background(), r, chatRenderPath), errRenderConcurrencyLimited)
	require.NoError(t, renderPath(withUnobservedRender(context.Background()), r, chatRenderPath))
	assert.Equal(t, 1, l.inflight, "an unobserved call does not take or return a slot")
}
