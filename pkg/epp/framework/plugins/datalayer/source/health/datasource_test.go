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

package health

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	nethttp "net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"

	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/http"
	httpcontract "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/http/httptest"
)

func newFactorySource(t *testing.T, params string) fwkdl.PollingDispatcher {
	t.Helper()
	p, err := HealthDataSourceFactory("health", fwkplugin.StrictDecoder(json.RawMessage(params)), nil)
	require.NoError(t, err)
	return p.(fwkdl.PollingDispatcher)
}

// endpointFor returns an endpoint whose address and metrics host point at srv.
func endpointFor(t *testing.T, srv *httptest.Server) fwkdl.Endpoint {
	t.Helper()
	host, port, err := net.SplitHostPort(srv.Listener.Addr().String())
	require.NoError(t, err)
	return fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID:          types.NamespacedName{Namespace: "default", Name: "ep"},
		Address:     host,
		Port:        port,
		MetricsHost: net.JoinHostPort(host, port),
	}, nil)
}

func TestHealthDataSourceFactory(t *testing.T) {
	tests := []struct {
		name    string
		params  string
		wantErr string
		errIs   error
	}{
		{name: "defaults", params: `{}`},
		{name: "all fields", params: `{"scheme":"https","path":"/ready?x=1","port":15080,"proxyURL":"http://127.0.0.1:15081","interval":"2s"}`},
		{name: "port too low", params: `{"port":0}`, wantErr: "invalid port"},
		{name: "port too high", params: `{"port":65536}`, wantErr: "invalid port"},
		{name: "bad interval", params: `{"interval":"soon"}`, wantErr: "interval"},
		{name: "bad scheme", params: `{"scheme":"ftp"}`, wantErr: "unsupported scheme"},
		{name: "unknown field", params: `{"timeout":"1s"}`, wantErr: "unknown field"},
		{name: "client cert wired to loader", params: `{"scheme":"https","clientCertPath":"/nope/c.pem","clientKeyPath":"/nope/k.pem"}`, errIs: http.ErrLoadClientCert},
		{name: "ca path wired to loader", params: `{"scheme":"https","insecureSkipVerify":false,"caCertPath":"/nope/ca.pem"}`, errIs: http.ErrReadCACert},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			p, err := HealthDataSourceFactory("health", fwkplugin.StrictDecoder(json.RawMessage(tt.params)), nil)
			switch {
			case tt.errIs != nil:
				assert.ErrorIs(t, err, tt.errIs)
			case tt.wantErr != "":
				assert.ErrorContains(t, err, tt.wantErr)
			default:
				require.NoError(t, err)
				assert.Equal(t, fwkplugin.TypedName{Type: HealthDataSourceType, Name: "health"}, p.TypedName())
			}
		})
	}
}

func TestHealthDataSourceDispatch(t *testing.T) {
	tests := []struct {
		name    string
		status  int
		body    string
		wantErr bool
	}{
		{name: "200 with empty body", status: nethttp.StatusOK},
		{name: "200 body is not parsed", status: nethttp.StatusOK, body: `{"status":"ok"}`},
		{name: "503 fails", status: nethttp.StatusServiceUnavailable, wantErr: true},
		{name: "412 fails", status: nethttp.StatusPreconditionFailed, wantErr: true},
		{name: "204 fails", status: nethttp.StatusNoContent, wantErr: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var gotPath string
			srv := httptest.NewServer(nethttp.HandlerFunc(func(w nethttp.ResponseWriter, r *nethttp.Request) {
				gotPath = r.URL.RequestURI()
				w.WriteHeader(tt.status)
				_, _ = io.WriteString(w, tt.body)
			}))
			defer srv.Close()

			src := newFactorySource(t, `{"path":"/health?probe=1"}`)
			err := src.Dispatch(context.Background(), endpointFor(t, srv))
			if tt.wantErr {
				assert.Error(t, err)
			} else {
				assert.NoError(t, err)
			}
			assert.Equal(t, "/health?probe=1", gotPath)
		})
	}
}

func TestHealthDataSourceDefaultPath(t *testing.T) {
	var gotPath string
	srv := httptest.NewServer(nethttp.HandlerFunc(func(_ nethttp.ResponseWriter, r *nethttp.Request) {
		gotPath = r.URL.Path
	}))
	defer srv.Close()

	src := newFactorySource(t, `{}`)
	require.NoError(t, src.Dispatch(context.Background(), endpointFor(t, srv)))
	assert.Equal(t, defaultHealthPath, gotPath)
}

func TestHealthDataSourcePortOverride(t *testing.T) {
	srv := httptest.NewServer(nethttp.HandlerFunc(func(_ nethttp.ResponseWriter, _ *nethttp.Request) {}))
	defer srv.Close()
	host, port, err := net.SplitHostPort(srv.Listener.Addr().String())
	require.NoError(t, err)

	// The endpoint's own port answers nothing; the probe succeeds only on the override.
	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID:          types.NamespacedName{Namespace: "default", Name: "ep"},
		Address:     host,
		Port:        "1",
		MetricsHost: net.JoinHostPort(host, "1"),
	}, nil)
	src := newFactorySource(t, `{"port":`+port+`}`)
	assert.NoError(t, src.Dispatch(context.Background(), ep))
}

func TestHealthDataSourceProxyURL(t *testing.T) {
	var gotURL string
	proxy := httptest.NewServer(nethttp.HandlerFunc(func(_ nethttp.ResponseWriter, r *nethttp.Request) {
		gotURL = r.URL.String()
	}))
	defer proxy.Close()

	// The endpoint address is in TEST-NET-1 and never answers: the probe only
	// succeeds if it goes through the proxy.
	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID:          types.NamespacedName{Namespace: "default", Name: "ep"},
		Address:     "192.0.2.1",
		Port:        "9080",
		MetricsHost: "192.0.2.1:9080",
	}, nil)
	src := newFactorySource(t, `{"proxyURL":"`+proxy.URL+`"}`)
	require.NoError(t, src.Dispatch(context.Background(), ep))
	assert.Equal(t, "http://192.0.2.1:9080/health", gotURL)
}

func TestHealthDataSourceUnreachable(t *testing.T) {
	srv := httptest.NewServer(nethttp.HandlerFunc(func(_ nethttp.ResponseWriter, _ *nethttp.Request) {}))
	ep := endpointFor(t, srv)
	srv.Close()

	src := newFactorySource(t, `{}`)
	assert.Error(t, src.Dispatch(context.Background(), ep))
}

// Without a port, the probe targets the inference address (Address:Port), not
// a MetricsHost that points elsewhere, as multicluster-file-discovery sets it.
func TestHealthDataSourceProbesInferenceAddress(t *testing.T) {
	srv := httptest.NewServer(nethttp.HandlerFunc(func(_ nethttp.ResponseWriter, _ *nethttp.Request) {}))
	defer srv.Close()
	host, port, err := net.SplitHostPort(srv.Listener.Addr().String())
	require.NoError(t, err)

	// MetricsHost answers nothing; the probe succeeds only on Address:Port.
	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID:          types.NamespacedName{Namespace: "default", Name: "ep"},
		Address:     host,
		Port:        port,
		MetricsHost: net.JoinHostPort(host, "1"),
	}, nil)

	factorySrc := newFactorySource(t, `{}`)
	assert.NoError(t, factorySrc.Dispatch(context.Background(), ep))

	directSrc, err := NewHTTPHealthDataSource("http", defaultHealthPath, "health")
	require.NoError(t, err)
	assert.NoError(t, directSrc.Dispatch(context.Background(), ep))
}

// A health source needs no extractor: the collector records its poll outcome
// for the endpoint-health-filter.
func TestHealthDataSourceConfiguresWithoutExtractors(t *testing.T) {
	src, err := NewHTTPHealthDataSource("http", defaultHealthPath, "health", http.WithInterval(2*time.Second))
	require.NoError(t, err)

	rt := datalayer.NewRuntime(50 * time.Millisecond)
	require.NoError(t, rt.Configure(&datalayer.Config{
		Sources: []datalayer.DataSourceConfig{{Plugin: src}},
	}, logr.Discard()))
}

func TestParseHealth_Contract(t *testing.T) {
	httpcontract.ParserContract(t, parseHealth,
		[]byte(""),
		[]byte("{}"),
		[]byte("OK"),
		[]byte(strings.Repeat("x", maxResponseBytes+1)),
	)
}

// countingReader serves n bytes, then err (io.EOF when nil), and records how
// many bytes were read.
type countingReader struct {
	n    int
	read int
	err  error
}

func (c *countingReader) Read(p []byte) (int, error) {
	if c.n <= 0 {
		if c.err != nil {
			return 0, c.err
		}
		return 0, io.EOF
	}
	k := min(len(p), c.n)
	c.n -= k
	c.read += k
	return k, nil
}

// parseHealth drains a body up to maxResponseBytes, so the connection can be
// reused, and stops reading there.
func TestParseHealthDrainsBoundedBody(t *testing.T) {
	small := &countingReader{n: 1024}
	_, err := parseHealth(small)
	require.NoError(t, err)
	assert.Equal(t, 1024, small.read, "drains a body below the cap")

	large := &countingReader{n: maxResponseBytes + 4096}
	_, err = parseHealth(large)
	require.NoError(t, err)
	assert.Equal(t, maxResponseBytes, large.read, "stops at the cap")
}

func TestParseHealthWrapsReadError(t *testing.T) {
	readErr := errors.New("connection reset")
	_, err := parseHealth(&countingReader{n: 10, err: readErr})
	assert.ErrorIs(t, err, readErr)
}

// sharedScrapeTTL reaches the HTTP source: endpoints that resolve to the same
// URL share one probe per TTL, and invalid values are rejected.
func TestHealthDataSourceFactory_SharedScrapeTTL(t *testing.T) {
	var hits atomic.Int32
	srv := httptest.NewServer(nethttp.HandlerFunc(func(w nethttp.ResponseWriter, _ *nethttp.Request) {
		hits.Add(1)
		_, _ = io.WriteString(w, "")
	}))
	defer srv.Close()
	host, port, err := net.SplitHostPort(srv.Listener.Addr().String())
	require.NoError(t, err)

	p, err := HealthDataSourceFactory("shared", fwkplugin.StrictDecoder(json.RawMessage(`{"interval":"1s","sharedScrapeTTL":"500ms"}`)), nil)
	require.NoError(t, err)
	src := p.(fwkdl.PollingDispatcher)
	for i := range 2 {
		ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
			ID:      types.NamespacedName{Namespace: "default", Name: fmt.Sprintf("server-rank-%d", i)},
			Address: host,
			Port:    port,
		}, fwkdl.NewMetrics())
		require.NoError(t, src.Dispatch(t.Context(), ep))
	}
	assert.Equal(t, int32(1), hits.Load(), "two endpoints behind one URL share one probe")

	for _, params := range []string{
		`{"interval":"1s","sharedScrapeTTL":"bogus"}`,
		`{"interval":"1s","sharedScrapeTTL":"1s"}`,
		`{"sharedScrapeTTL":"500ms"}`,
		`{"interval":"1s","sharedScrapeTTL":"auto"}`,
	} {
		_, err := HealthDataSourceFactory("shared", fwkplugin.StrictDecoder(json.RawMessage(params)), nil)
		assert.Error(t, err, params)
	}
}
