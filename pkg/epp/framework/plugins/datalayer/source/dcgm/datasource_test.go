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

package dcgm

import (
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

func TestDCGMDataSourceFactory_Defaults(t *testing.T) {
	p, err := DCGMDataSourceFactory("test", fwkplugin.StrictDecoder(nil), nil)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if p == nil {
		t.Fatal("expected non-nil plugin")
	}
	if got := p.TypedName().Type; got != DCGMDataSourceType {
		t.Errorf("Type = %q, want %q", got, DCGMDataSourceType)
	}
	if got := p.TypedName().Name; got != "test" {
		t.Errorf("Name = %q, want %q", got, "test")
	}
}

func TestDCGMDataSourceFactory_CustomParams(t *testing.T) {
	raw := []byte(`{"scheme":"https","path":"/gpu","port":9500,"insecureSkipVerify":false,"useNodeAddress":true}`)
	p, err := DCGMDataSourceFactory("custom", fwkplugin.StrictDecoder(raw), nil)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if p == nil {
		t.Fatal("expected non-nil plugin")
	}
	if got := p.TypedName().Name; got != "custom" {
		t.Errorf("Name = %q, want %q", got, "custom")
	}
}

func TestDCGMDataSourceFactory_InvalidScheme(t *testing.T) {
	raw := []byte(`{"scheme":"grpc"}`)
	_, err := DCGMDataSourceFactory("test", fwkplugin.StrictDecoder(raw), nil)
	if err == nil {
		t.Fatal("expected error for unsupported scheme")
	}
}

func TestDCGMDataSourceFactory_InvalidJSON(t *testing.T) {
	raw := []byte(`{invalid`)
	_, err := DCGMDataSourceFactory("test", fwkplugin.StrictDecoder(raw), nil)
	if err == nil {
		t.Fatal("expected error for malformed JSON")
	}
}

func TestDCGMDataSourceFactory_UnknownField(t *testing.T) {
	raw := []byte(`{"scheme":"http","bogus":"value"}`)
	_, err := DCGMDataSourceFactory("test", fwkplugin.StrictDecoder(raw), nil)
	if err == nil {
		t.Fatal("expected error for unknown field (strict decoding)")
	}
}

func TestNewHTTPDCGMDataSource(t *testing.T) {
	ds, err := NewHTTPDCGMDataSource("http", "/metrics", 9400, "direct")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if got := ds.TypedName().Type; got != DCGMDataSourceType {
		t.Errorf("Type = %q, want %q", got, DCGMDataSourceType)
	}
	if got := ds.TypedName().Name; got != "direct" {
		t.Errorf("Name = %q, want %q", got, "direct")
	}
}

func TestNewHTTPDCGMDataSource_WithUseNodeAddress(t *testing.T) {
	ds, err := NewHTTPDCGMDataSource("http", "/metrics", 9400, "node", http.WithUseNodeAddress())
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if ds == nil {
		t.Fatal("expected non-nil data source")
	}
}

// sharedScrapeTTL reaches the HTTP source: endpoints that resolve to the same
// URL share one scrape per TTL, and invalid values are rejected.
func TestDCGMDataSourceFactory_SharedScrapeTTL(t *testing.T) {
	var hits atomic.Int32
	srv := httptest.NewServer(nethttp.HandlerFunc(func(w nethttp.ResponseWriter, _ *nethttp.Request) {
		hits.Add(1)
		_, _ = io.WriteString(w, "# TYPE DCGM_FI_DEV_GPU_UTIL gauge\nDCGM_FI_DEV_GPU_UTIL 1\n")
	}))
	defer srv.Close()
	host, port, err := net.SplitHostPort(srv.Listener.Addr().String())
	require.NoError(t, err)

	p, err := DCGMDataSourceFactory("shared", fwkplugin.StrictDecoder(json.RawMessage(`{"port":`+port+`,"interval":"1s","sharedScrapeTTL":"500ms"}`)), nil)
	require.NoError(t, err)
	src := p.(fwkdl.PollingDispatcher)
	for i := range 2 {
		ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
			ID:      types.NamespacedName{Namespace: "default", Name: fmt.Sprintf("server-rank-%d", i)},
			Address: host,
		}, fwkdl.NewMetrics())
		require.NoError(t, src.Dispatch(t.Context(), ep))
	}
	assert.Equal(t, int32(1), hits.Load(), "two endpoints behind one URL share one scrape")

	for _, params := range []string{
		`{"interval":"1s","sharedScrapeTTL":"bogus"}`,
		`{"interval":"1s","sharedScrapeTTL":"1s"}`,
		`{"sharedScrapeTTL":"500ms"}`,
	} {
		_, err := DCGMDataSourceFactory("shared", fwkplugin.StrictDecoder(json.RawMessage(params)), nil)
		assert.Error(t, err, params)
	}
}
