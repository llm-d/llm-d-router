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

// Package models
package models

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net"
	nethttp "net/http"
	"net/http/httptest"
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
	extmodels "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/models"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/http"
)

func TestModelDataSourceFactory_TLS(t *testing.T) {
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
			ds, err := ModelDataSourceFactory("m", fwkplugin.StrictDecoder(json.RawMessage(tt.params)), nil)
			if tt.wantErr != nil {
				assert.ErrorIs(t, err, tt.wantErr)
				return
			}
			assert.NoError(t, err)
			assert.NotNil(t, ds)
		})
	}
}

func TestDatasource(t *testing.T) {
	srcPlugin, err := ModelDataSourceFactory("models-data-source",
		fwkplugin.StrictDecoder(json.RawMessage(`{"scheme":"https","path":"/models","insecureSkipVerify":true}`)), nil)
	assert.Nil(t, err, "failed to create http datasource")
	source := srcPlugin.(fwkdl.PollingDispatcher)

	extPlugin, err := extmodels.ModelServerExtractorFactory("models-data-extractor", nil, nil)
	assert.Nil(t, err, "failed to create extractor")

	cfg := &datalayer.Config{
		Sources: []datalayer.DataSourceConfig{
			{
				Plugin:     source,
				Extractors: []fwkplugin.Plugin{extPlugin},
			},
		},
	}

	pollingInterval := 50 * time.Millisecond
	runtime := datalayer.NewRuntime(pollingInterval)

	err = runtime.Configure(cfg, logr.Logger{})
	assert.Nil(t, err, "failed to configure runtime")

	ctx := context.Background()
	pod := &fwkdl.EndpointMetadata{
		ID: types.NamespacedName{
			Name:      "pod1",
			Namespace: "default",
		},
		Address: "1.2.3.4:5678",
	}

	endpoint := runtime.NewEndpoint(ctx, pod)
	assert.NotNil(t, endpoint, "failed to create endpoint")

	err = source.Dispatch(ctx, endpoint)
	assert.NotNil(t, err, "expected dispatch to fail (no real HTTP target)")
}

// models-data-source targets the inference address (Address:Port), not a
// MetricsHost that points elsewhere, as multicluster-file-discovery sets it.
func TestModelsDataSourceQueriesInferenceAddress(t *testing.T) {
	srv := httptest.NewServer(nethttp.HandlerFunc(func(w nethttp.ResponseWriter, r *nethttp.Request) {
		assert.Equal(t, "/v1/models", r.URL.Path)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"object":"list","data":[{"id":"llama-3-8b"}]}`)
	}))
	defer srv.Close()

	host, port, err := net.SplitHostPort(srv.Listener.Addr().String())
	require.NoError(t, err)

	// MetricsHost answers nothing; polling succeeds only on Address:Port.
	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID:          types.NamespacedName{Namespace: "default", Name: "ep"},
		Address:     host,
		Port:        port,
		MetricsHost: net.JoinHostPort(host, "1"),
	}, nil)

	factoryPlugin, err := ModelDataSourceFactory("models", fwkplugin.StrictDecoder(json.RawMessage(`{}`)), nil)
	require.NoError(t, err)
	factorySrc := factoryPlugin.(fwkdl.PollingDispatcher)
	assert.NoError(t, factorySrc.Dispatch(t.Context(), ep))

	directSrc, err := NewHTTPModelsDataSource("http", "/v1/models", "models")
	require.NoError(t, err)
	assert.NoError(t, directSrc.Dispatch(t.Context(), ep))

	defaultSrc, err := NewDefaultHTTPModelsDataSource("models")
	require.NoError(t, err)
	assert.NoError(t, defaultSrc.Dispatch(t.Context(), ep))
}

// sharedScrapeTTL reaches the HTTP source: endpoints that resolve to the same
// URL share one fetch per TTL, and invalid values are rejected.
func TestModelDataSourceFactory_SharedScrapeTTL(t *testing.T) {
	var hits atomic.Int32
	srv := httptest.NewServer(nethttp.HandlerFunc(func(w nethttp.ResponseWriter, _ *nethttp.Request) {
		hits.Add(1)
		_, _ = io.WriteString(w, `{"object":"list","data":[{"id":"m"}]}`)
	}))
	defer srv.Close()
	host, port, err := net.SplitHostPort(srv.Listener.Addr().String())
	require.NoError(t, err)

	tests := []struct {
		name   string
		params string
		want   int32
	}{
		{name: "omitted", params: ``, want: 24},
		{name: "explicit_auto", params: `"sharedScrapeTTL":"auto"`, want: 3},
		{name: "empty", params: `"sharedScrapeTTL":""`, want: 24},
		{name: "zero", params: `"sharedScrapeTTL":"0s"`, want: 24},
		{name: "duration", params: `"interval":"20s","sharedScrapeTTL":"10s"`, want: 1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			hits.Store(0)
			params := `{` + tt.params + `}`
			p, err := ModelDataSourceFactory("shared", fwkplugin.StrictDecoder(json.RawMessage(params)), nil)
			require.NoError(t, err)
			src := p.(fwkdl.PollingDispatcher)
			for slot := range 3 {
				end := time.Now().Add(time.Minute)
				for rank := range 8 {
					meta := &fwkdl.EndpointMetadata{
						ID:           types.NamespacedName{Namespace: "default", Name: fmt.Sprintf("server-rank-%d", rank)},
						Address:      host,
						Port:         port,
						MetricsHost:  srv.Listener.Addr().String(),
						RankIndex:    rank,
						RankByHeader: true,
					}
					ctx := fwkdl.WithScrapeSlot(t.Context(), fwkdl.ScrapeSlot{Index: int64(slot), End: end, Metadata: meta})
					require.NoError(t, src.Dispatch(ctx, fwkdl.NewEndpoint(meta, fwkdl.NewMetrics())))
				}
			}
			assert.Equal(t, tt.want, hits.Load())
		})
	}

	for _, params := range []string{
		`{"interval":"1s","sharedScrapeTTL":"bogus"}`,
		`{"interval":"1s","sharedScrapeTTL":"1s"}`,
		`{"sharedScrapeTTL":"500ms"}`,
		`{"interval":"1s","sharedScrapeTTL":"AUTO"}`,
	} {
		_, err := ModelDataSourceFactory("shared", fwkplugin.StrictDecoder(json.RawMessage(params)), nil)
		assert.Error(t, err, params)
	}
}
