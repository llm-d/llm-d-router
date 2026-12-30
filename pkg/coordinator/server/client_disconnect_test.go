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

package server_test

import (
	"bufio"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/kv"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
)

// A client connection that fails mid-stream, as one to a dead Envoy does once
// TCP_USER_TIMEOUT expires, must cancel the decode request to the gateway so
// the engine stops generating.
func TestHTTPClientDisconnectCancelsUpstreamDecodeStream(t *testing.T) {
	decodeCancelled, testDone := make(chan struct{}), make(chan struct{})
	gw := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get(reqcommon.EPPProfileHeaderKey) == gateway.PhasePrefill {
			w.Header().Set(reqcommon.HeaderContentType, reqcommon.ContentTypeJSON)
			_, _ = fmt.Fprint(w, `{"id":"p","choices":[{"index":0,"message":{"role":"assistant","content":""},"finish_reason":"length"}],"kv_transfer_params":{}}`)
			return
		}
		w.Header().Set(reqcommon.HeaderContentType, "text/event-stream")
		w.WriteHeader(http.StatusOK)
		_, _ = fmt.Fprint(w, "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"first-tok\"}}]}\n\n")
		_ = http.NewResponseController(w).Flush()
		select {
		case <-r.Context().Done():
			close(decodeCancelled)
		case <-testDone:
		}
	}))
	t.Cleanup(gw.Close)

	gwClient := gateway.New(config.GatewayConfig{Address: gw.URL})
	addr := startCoordinatorH2C(t, config.ServerConfig{}, newVLLMPDPipeline(t, gwClient, kv.SharedStorage), gwClient)
	t.Cleanup(func() { close(testDone) })

	conn, err := net.Dial("tcp", addr)
	require.NoError(t, err)
	body := `{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":true}`
	_, err = fmt.Fprintf(conn, "POST /v1/chat/completions HTTP/1.1\r\nHost: coordinator\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n%s", len(body), body)
	require.NoError(t, err)
	r := bufio.NewReader(conn)
	for {
		line, err := r.ReadString('\n')
		require.NoError(t, err, "stream ended before the first token")
		if strings.Contains(line, "first-tok") {
			break
		}
	}
	require.NoError(t, conn.Close())

	select {
	case <-decodeCancelled:
	case <-testCtx(t).Done():
		t.Fatal("timed out waiting for upstream decode cancellation")
	}
}
