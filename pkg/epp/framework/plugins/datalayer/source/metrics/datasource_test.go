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

package metrics

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net"
	nethttp "net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/http"
)

func TestMetricsDataSourceFactory_TLS(t *testing.T) {
	tests := []struct {
		name    string
		params  string
		wantErr error
	}{
		{name: "https no certs", params: `{"scheme":"https"}`},
		{name: "client cert wired to loader", params: `{"scheme":"https","clientCertPath":"/nope/c.pem","clientKeyPath":"/nope/k.pem"}`, wantErr: http.ErrLoadClientCert},
		{name: "ca path wired to loader", params: `{"scheme":"https","insecureSkipVerify":false,"caCertPath":"/nope/ca.pem"}`, wantErr: http.ErrReadCACert},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ds, err := MetricsDataSourceFactory("m", json.NewDecoder(bytes.NewBufferString(tt.params)), nil)
			if tt.wantErr != nil {
				assert.ErrorIs(t, err, tt.wantErr)
				return
			}
			assert.NoError(t, err)
			assert.NotNil(t, ds)
		})
	}
}

func TestMetricsDataSourceFactory_PortOverride(t *testing.T) {
	for _, params := range []string{`{"port":7080}`, `{}`} {
		ds, err := MetricsDataSourceFactory("m", fwkplugin.StrictDecoder(json.RawMessage(params)), nil)
		assert.NoError(t, err, params)
		assert.NotNil(t, ds, params)
	}

	for _, params := range []string{`{"port":0}`, `{"port":-1}`, `{"port":65536}`, `{"prt":7080}`} {
		_, err := MetricsDataSourceFactory("m", fwkplugin.StrictDecoder(json.RawMessage(params)), nil)
		assert.Error(t, err, params)
	}
}

func TestMetricsDataSourceFactory_ProxyURL(t *testing.T) {
	for _, params := range []string{`{"proxyURL":"http://127.0.0.1:15081"}`, `{"proxyURL":""}`, `{}`} {
		ds, err := MetricsDataSourceFactory("m", fwkplugin.StrictDecoder(json.RawMessage(params)), nil)
		assert.NoError(t, err, params)
		assert.NotNil(t, ds, params)
	}

	for _, params := range []string{`{"proxyURL":"127.0.0.1:15081"}`, `{"proxyURL":"socks5://127.0.0.1:1080"}`} {
		_, err := MetricsDataSourceFactory("m", fwkplugin.StrictDecoder(json.RawMessage(params)), nil)
		assert.Error(t, err, params)
	}
}

func TestDatasource(t *testing.T) {
	_, err := http.NewHTTPDataSource("invalid", "/metrics", http.TLSOptions{SkipVerify: true}, MetricsDataSourceType,
		"metrics-data-source", parseMetrics)
	assert.NotNil(t, err, "expected to fail with invalid scheme")

	source, err := http.NewHTTPDataSource("https", "/metrics", http.TLSOptions{SkipVerify: true}, MetricsDataSourceType,
		"metrics-data-source", parseMetrics)
	assert.Nil(t, err, "failed to create HTTP datasource")

	dsType := source.TypedName().Type
	assert.Equal(t, MetricsDataSourceType, dsType)

	ctx := context.Background()
	endpoint := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID: types.NamespacedName{
			Name:      "pod1",
			Namespace: "default",
		},
		Address: "1.2.3.4:5678",
	}, nil)
	_, err = source.Poll(ctx, endpoint)
	assert.NotNil(t, err, "expected to fail polling for metrics")
}

// sharedScrapeTTL reaches the HTTP source: endpoints that resolve to the same
// URL share one scrape per TTL, and invalid values are rejected.
func TestMetricsDataSourceFactory_SharedScrapeTTL(t *testing.T) {
	var hits atomic.Int32
	srv := httptest.NewServer(nethttp.HandlerFunc(func(w nethttp.ResponseWriter, _ *nethttp.Request) {
		hits.Add(1)
		_, _ = io.WriteString(w, "# TYPE vllm:num_requests_running gauge\nvllm:num_requests_running 1\n")
	}))
	defer srv.Close()
	host, port, err := net.SplitHostPort(srv.Listener.Addr().String())
	require.NoError(t, err)

	p, err := MetricsDataSourceFactory("shared", fwkplugin.StrictDecoder(json.RawMessage(`{"interval":"1s","sharedScrapeTTL":"500ms"}`)), nil)
	require.NoError(t, err)
	src := p.(fwkdl.PollingDispatcher)
	for i := range 2 {
		ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
			ID:          types.NamespacedName{Namespace: "default", Name: fmt.Sprintf("server-rank-%d", i)},
			MetricsHost: net.JoinHostPort(host, port),
		}, fwkdl.NewMetrics())
		require.NoError(t, src.Dispatch(t.Context(), ep))
	}
	assert.Equal(t, int32(1), hits.Load(), "two endpoints behind one URL share one scrape")

	for _, params := range []string{
		`{"interval":"1s","sharedScrapeTTL":"bogus"}`,
		`{"interval":"1s","sharedScrapeTTL":"1s"}`,
		`{"sharedScrapeTTL":"500ms"}`,
		`{"sharedScrapeTTL":"AUTO"}`,
		`{"sharedScrapeTTL":"-1s"}`,
		`{"sharedScrapeTTL":true}`,
	} {
		_, err := MetricsDataSourceFactory("shared", fwkplugin.StrictDecoder(json.RawMessage(params)), nil)
		assert.Error(t, err, params)
	}
}

func TestMetricsDataSourceFactory_AutoSharedScrape(t *testing.T) {
	tests := []struct {
		name, params string
		want         bool
	}{
		{name: "no_parameters", want: true},
		{name: "missing", params: `{}`, want: true},
		{name: "missing_with_interval", params: `{"interval":"1s"}`, want: true},
		{name: "null", params: `{"sharedScrapeTTL":null}`, want: true},
		{name: "auto", params: `{"sharedScrapeTTL":"auto"}`, want: true},
		{name: "empty", params: `{"sharedScrapeTTL":""}`},
		{name: "zero", params: `{"sharedScrapeTTL":"0s"}`},
		{name: "ttl", params: `{"interval":"1s","sharedScrapeTTL":"500ms"}`},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var params *json.Decoder
			if tc.params != "" {
				params = fwkplugin.StrictDecoder(json.RawMessage(tc.params))
			}
			p, err := MetricsDataSourceFactory("metrics", params, nil)
			require.NoError(t, err)
			host, got := p.(*http.HTTPDataSource[PrometheusMetricMap]).ScrapeHost(&fwkdl.EndpointMetadata{MetricsHost: "10.0.0.1:8000"})
			assert.Equal(t, tc.want, got)
			if tc.want {
				assert.Equal(t, "10.0.0.1:8000", host)
			}
		})
	}
}
