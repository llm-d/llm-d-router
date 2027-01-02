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

package main

import (
	"context"
	"errors"
	"io"
	"net"
	"net/http"
	"runtime"
	"sync"
	"syscall"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline/builder"
	"github.com/llm-d/llm-d-router/pkg/coordinator/server"
)

// events records the order of lifecycle steps.
type events struct {
	mu   sync.Mutex
	list []string
}

func (e *events) add(s string) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.list = append(e.list, s)
}

func (e *events) get() []string {
	e.mu.Lock()
	defer e.mu.Unlock()
	return append([]string(nil), e.list...)
}

// blocking is a component that records when its context ends.
func blocking(ev *events, name string) component {
	return component{name: name, run: func(ctx context.Context) error {
		<-ctx.Done()
		ev.add(name)
		return nil
	}}
}

func newTestServer(t *testing.T) (*server.Server, config.ServerConfig, net.Listener) {
	t.Helper()
	coord, err := config.Load(writeConfig(t, "server:\n  secure_serving: false\npipeline:\n  steps: []\n"))
	require.NoError(t, err)
	coord.Server.DrainTimeout = 300 * time.Millisecond
	coord.Server.ShutdownTimeout = 5 * time.Second
	gw := gateway.NewWithRoundTripper(http.DefaultTransport, baseURL)
	p, err := builder.Build(coord, gw)
	require.NoError(t, err)
	srv, err := server.New(coord.Server, p, gw)
	require.NoError(t, err)
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	return srv, coord.Server, lis
}

// noKeepAlive opens no spare connection, which would hold Shutdown for 5s.
var noKeepAlive = &http.Client{Transport: &http.Transport{DisableKeepAlives: true}}

func readyzStatus(url string) int {
	resp, err := noKeepAlive.Get(url + "/readyz")
	if err != nil {
		return 0
	}
	_ = resp.Body.Close()
	return resp.StatusCode
}

func TestServe_ShutdownOrder(t *testing.T) {
	srv, cfg, lis := newTestServer(t)
	// Long enough for a /readyz poll on a loaded -race runner to land inside
	// the drain window.
	cfg.DrainTimeout = time.Second
	url := "http://" + lis.Addr().String()
	ev := &events{}
	ctx, cancel := context.WithCancel(t.Context())
	done := make(chan error, 1)
	go func() {
		done <- serve(ctx, srv, cfg, lis, nil, func() { ev.add("drain") },
			blocking(ev, "manager"), blocking(ev, "engine"))
	}()
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		assert.Equal(c, http.StatusOK, readyzStatus(url))
	}, 5*time.Second, 10*time.Millisecond)

	cancel()
	// The server keeps answering with /readyz failing during the drain window,
	// and no component has stopped.
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		assert.Equal(c, http.StatusServiceUnavailable, readyzStatus(url))
	}, 5*time.Second, 10*time.Millisecond)
	assert.Equal(t, []string{"drain"}, ev.get())

	require.NoError(t, <-done)
	got := ev.get()
	require.Len(t, got, 3)
	assert.Equal(t, "drain", got[0])
	assert.ElementsMatch(t, []string{"manager", "engine"}, got[1:])
}

func TestServe_ComponentFailureShutsDown(t *testing.T) {
	srv, cfg, lis := newTestServer(t)
	// ready never closes, so the listener never opens and there is nothing to
	// drain: serve must neither wait on ready nor for the drain window.
	cfg.DrainTimeout = time.Hour
	ev := &events{}
	errBoom := errors.New("boom")
	failing := component{name: "manager", run: func(context.Context) error { return errBoom }}
	done := make(chan error, 1)
	go func() {
		done <- serve(t.Context(), srv, cfg, lis, make(chan struct{}), func() { ev.add("drain") },
			failing, blocking(ev, "engine"))
	}()
	select {
	case err := <-done:
		require.ErrorIs(t, err, errBoom)
	case <-time.After(10 * time.Second):
		t.Fatal("serve did not return after the component failed")
	}
	assert.Equal(t, []string{"drain", "engine"}, ev.get())
}

func TestServe_FailureDuringDrainIsReturned(t *testing.T) {
	srv, cfg, lis := newTestServer(t)
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	errBoom := errors.New("boom")
	// The component fails inside the drain window, after the shutdown signal.
	draining := make(chan struct{})
	failing := component{name: "engine", run: func(ctx context.Context) error {
		select {
		case <-draining:
			return errBoom
		case <-ctx.Done():
			return nil
		}
	}}
	err := serve(ctx, srv, cfg, lis, nil, func() { close(draining) }, failing)
	require.ErrorIs(t, err, errBoom)
}

type errListener struct{ err error }

func (l errListener) Accept() (net.Conn, error) { return nil, l.err }
func (l errListener) Close() error              { return nil }
func (l errListener) Addr() net.Addr            { return &net.TCPAddr{} }

func waitRecv[T any](t *testing.T, ch <-chan T) T {
	t.Helper()
	require.Eventually(t, func() bool { return len(ch) > 0 }, 5*time.Second, 2*time.Millisecond)
	return <-ch
}

func assertNoServeMetricsGoroutine(t *testing.T) {
	t.Helper()
	buf := make([]byte, 1<<20)
	stack := func() string { return string(buf[:runtime.Stack(buf, true)]) }
	require.EventuallyWithT(t, func(c *assert.CollectT) { assert.NotContains(c, stack(), "serveMetricsWithTimeout.func") }, time.Second, 5*time.Millisecond)
}

func TestServeMetrics_ShutdownDrain(t *testing.T) {
	const wantBody = "router_test_metric 1\n"
	for _, tc := range []struct {
		name         string
		timeout      time.Duration
		releaseFirst bool
	}{
		{"drains_in_flight_request", 5 * time.Second, true},
		{"shutdown_timeout_bounds_drain", 50 * time.Millisecond, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			lis, err := net.Listen("tcp", "127.0.0.1:0")
			require.NoError(t, err)
			url := "http://" + lis.Addr().String()
			started, serveDone, reqBody := make(chan struct{}, 1), make(chan error, 1), make(chan string, 1)
			blocked, release := context.WithCancel(t.Context())
			ctx, cancel := context.WithCancel(t.Context())
			mux := http.NewServeMux()
			mux.HandleFunc("/metrics", func(w http.ResponseWriter, _ *http.Request) {
				started <- struct{}{}
				<-blocked.Done()
				_, _ = io.WriteString(w, wantBody)
			})
			var wg sync.WaitGroup
			wg.Go(func() { serveDone <- serveMetricsWithTimeout(ctx, "", lis, mux, tc.timeout) })
			wg.Go(func() {
				var body []byte
				if resp, getErr := noKeepAlive.Get(url + "/metrics"); getErr == nil {
					body, _ = io.ReadAll(resp.Body)
					_ = resp.Body.Close()
				}
				reqBody <- string(body)
			})
			t.Cleanup(func() { release(); cancel(); wg.Wait() })
			waitRecv(t, started)
			start := time.Now()
			cancel()
			if tc.releaseFirst {
				require.EventuallyWithT(t, func(c *assert.CollectT) { assert.Zero(c, readyzStatus(url)) }, 2*time.Second, 5*time.Millisecond)
				require.Never(t, func() bool { return len(serveDone) > 0 }, 50*time.Millisecond, 5*time.Millisecond)
				release()
				require.NoError(t, waitRecv(t, serveDone))
			} else {
				require.NoError(t, waitRecv(t, serveDone))
				assert.GreaterOrEqual(t, time.Since(start), 40*time.Millisecond)
				require.Empty(t, reqBody)
				release()
			}
			assert.Equal(t, wantBody, waitRecv(t, reqBody))
			assertNoServeMetricsGoroutine(t)
		})
	}
}

func TestServeMetrics_ExitPaths(t *testing.T) {
	blocker, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	t.Cleanup(func() { _ = blocker.Close() })
	canceledCtx, cancel := context.WithCancel(t.Context())
	cancel()
	for _, tc := range []struct {
		name, addr string
		ctx        context.Context
		lis        net.Listener
		wantErr    error
	}{
		{"pre_canceled_context", "127.0.0.1:0", canceledCtx, nil, nil},
		{"bind_failure_with_live_context", blocker.Addr().String(), t.Context(), nil, syscall.EADDRINUSE},
		{"unexpected_server_closed_with_live_context", "", t.Context(), errListener{http.ErrServerClosed}, http.ErrServerClosed},
	} {
		t.Run(tc.name, func(t *testing.T) {
			done := make(chan error, 1)
			if tc.lis != nil {
				go func() { done <- serveMetricsWithTimeout(tc.ctx, "", tc.lis, http.NewServeMux(), time.Second) }()
			} else {
				go func() { done <- serveMetrics(tc.ctx, tc.addr, http.NewServeMux()) }()
			}
			serveErr := waitRecv(t, done)
			require.ErrorIs(t, serveErr, tc.wantErr)
			if tc.wantErr != nil {
				assert.ErrorContains(t, serveErr, "metrics server:")
				assert.NoError(t, tc.ctx.Err())
			}
			assertNoServeMetricsGoroutine(t)
		})
	}
}
