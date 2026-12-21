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
	"net"
	"net/http"
	"sync"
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
	url := "http://" + lis.Addr().String()
	ev := &events{}
	ctx, cancel := context.WithCancel(t.Context())
	done := make(chan error, 1)
	go func() {
		done <- serve(ctx, srv, cfg, lis, nil, func() { ev.add("drain") },
			stage{blocking(ev, "manager")}, stage{blocking(ev, "engine")})
	}()
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		assert.Equal(c, http.StatusOK, readyzStatus(url))
	}, 5*time.Second, 10*time.Millisecond)

	cancel()
	// The server keeps answering with /readyz failing during the drain window,
	// and no stage has stopped.
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		assert.Equal(c, http.StatusServiceUnavailable, readyzStatus(url))
	}, 5*time.Second, 10*time.Millisecond)
	assert.Equal(t, []string{"drain"}, ev.get())

	require.NoError(t, <-done)
	assert.Equal(t, []string{"drain", "manager", "engine"}, ev.get())
}

func TestServe_ComponentFailureShutsDown(t *testing.T) {
	srv, cfg, lis := newTestServer(t)
	cfg.DrainTimeout = 0
	ev := &events{}
	errBoom := errors.New("boom")
	failing := component{name: "manager", run: func(context.Context) error { return errBoom }}
	// ready never closes, so the server must not wait on it to stop.
	err := serve(t.Context(), srv, cfg, lis, make(chan struct{}), func() { ev.add("drain") },
		stage{failing}, stage{blocking(ev, "engine")})
	require.ErrorIs(t, err, errBoom)
	assert.Equal(t, []string{"drain", "engine"}, ev.get())
}
