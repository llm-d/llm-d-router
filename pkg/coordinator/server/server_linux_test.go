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

package server

import (
	"context"
	"fmt"
	"net"
	"net/http"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/coordinator/common/sockopt"
	"github.com/llm-d/llm-d-router/pkg/coordinator/common/sockopt/sockopttest"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
	fwknet "github.com/llm-d/llm-d-router/test/framework/net"
)

func TestListenAndServeSetsTCPUserTimeoutOnAcceptedConns(t *testing.T) {
	port, err := fwknet.GetFreePort()
	require.NoError(t, err)
	addr := fmt.Sprintf("127.0.0.1:%d", port)

	srv, err := New(config.ServerConfig{ListenAddr: addr}, pipeline.New(nil), gateway.NewWithTransport(nil, "http://gateway-stub.invalid"))
	require.NoError(t, err)
	accepted := make(chan net.Conn, 1)
	srv.httpServer.ConnState = func(c net.Conn, state http.ConnState) {
		if state == http.StateNew {
			accepted <- c
		}
	}

	var serveErr error
	served := make(chan struct{})
	go func() {
		defer close(served)
		serveErr = srv.ListenAndServe(t.Context())
	}()
	t.Cleanup(func() {
		shutdownCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = srv.Shutdown(shutdownCtx)
		<-served
		assert.ErrorIs(t, serveErr, http.ErrServerClosed)
	})

	var client net.Conn
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		conn, dialErr := net.Dial("tcp", addr)
		if assert.NoError(c, dialErr) {
			client = conn
		}
	}, 5*time.Second, 10*time.Millisecond)
	defer func() { _ = client.Close() }()

	select {
	case conn := <-accepted:
		assert.Equal(t, sockopt.UserTimeout, sockopttest.UserTimeout(t, conn))
	case <-served:
		t.Fatalf("ListenAndServe returned early: %v", serveErr)
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for the accepted connection")
	}
}
