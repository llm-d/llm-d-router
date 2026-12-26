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

package http

import (
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/go-logr/logr/funcr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/log"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
)

// newHeaderServer returns an endpoint whose server records the Authorization
// header of each request in gotAuth.
func newHeaderServer(t *testing.T, gotAuth *atomic.Value) fwkdl.Endpoint {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotAuth.Store(r.Header.Get("Authorization"))
		_, _ = io.WriteString(w, "ok")
	}))
	t.Cleanup(srv.Close)
	host, port, err := net.SplitHostPort(srv.Listener.Addr().String())
	require.NoError(t, err)
	return fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID:          types.NamespacedName{Namespace: "default", Name: "ep"},
		Address:     host,
		Port:        port,
		MetricsHost: net.JoinHostPort(host, port),
	}, nil)
}

func stringParser(r io.Reader) (string, error) {
	b, err := io.ReadAll(r)
	return string(b), err
}

func TestHTTPDataSource_Authorization(t *testing.T) {
	tests := []struct {
		name     string
		opts     []Option
		wantAuth string
	}{
		{name: "bearer_sent", opts: []Option{WithAuthorization("Bearer secret")}, wantAuth: "Bearer secret"},
		{name: "empty_sends_no_header", opts: []Option{WithAuthorization("")}},
		{name: "unset_sends_no_header"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var gotAuth atomic.Value
			ep := newHeaderServer(t, &gotAuth)
			s, err := NewHTTPDataSource("http", "/v1/models", TLSOptions{}, "test", "auth", stringParser, tt.opts...)
			require.NoError(t, err)
			_, err = s.Poll(t.Context(), ep)
			require.NoError(t, err)
			assert.Equal(t, tt.wantAuth, gotAuth.Load())
		})
	}
}

// A poll rejected with 401 or 403 is logged at every verbosity, once per
// authFailureLogInterval per source; other failures stay at the collector's
// debug log.
func TestHTTPDataSource_AuthFailureLogged(t *testing.T) {
	tests := []struct {
		name     string
		status   int
		wantLogs int64
	}{
		{name: "unauthorized", status: http.StatusUnauthorized, wantLogs: 1},
		{name: "forbidden", status: http.StatusForbidden, wantLogs: 1},
		{name: "server_error", status: http.StatusInternalServerError, wantLogs: 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				s, err := NewHTTPDataSource("http", "/v1/models", TLSOptions{}, "test", "auth-log", stringParser)
				require.NoError(t, err)
				s.client = &fakeClient{err: &statusError{code: tt.status, url: "http://192.0.2.1:8000/v1/models"}}
				ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
					ID:          types.NamespacedName{Namespace: "default", Name: "ep"},
					MetricsHost: "192.0.2.1:8000",
				}, nil)

				var logs atomic.Int64
				logger := funcr.New(func(_, args string) {
					if strings.Contains(args, "endpoint rejected the poll") {
						logs.Add(1)
					}
				}, funcr.Options{})
				ctx := log.IntoContext(t.Context(), logger)

				require.Error(t, s.Dispatch(ctx, ep))
				require.Error(t, s.Dispatch(ctx, ep))
				assert.Equal(t, tt.wantLogs, logs.Load())

				time.Sleep(authFailureLogInterval - time.Second)
				require.Error(t, s.Dispatch(ctx, ep))
				assert.Equal(t, tt.wantLogs, logs.Load(), "logged again before the interval passed")

				time.Sleep(time.Second)
				require.Error(t, s.Dispatch(ctx, ep))
				assert.Equal(t, 2*tt.wantLogs, logs.Load())
			})
		})
	}
}
