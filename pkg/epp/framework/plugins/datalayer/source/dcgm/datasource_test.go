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
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	extdcgm "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/dcgm"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/http"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/metrics"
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

func TestDCGMSourceParsesFamiliesOfBoundExtractors(t *testing.T) {
	srv := httptest.NewServer(nethttp.HandlerFunc(func(w nethttp.ResponseWriter, _ *nethttp.Request) {
		_, _ = io.WriteString(w, `# TYPE DCGM_FI_DEV_GPU_UTIL gauge
DCGM_FI_DEV_GPU_UTIL{pod="worker"} 73
# TYPE DCGM_FI_DEV_GPU_TEMP gauge
DCGM_FI_DEV_GPU_TEMP{pod="worker"} 42
`)
	}))
	t.Cleanup(srv.Close)
	host, port, err := net.SplitHostPort(srv.Listener.Addr().String())
	require.NoError(t, err)
	p, err := DCGMDataSourceFactory("dcgm", fwkplugin.StrictDecoder(json.RawMessage(`{"port":`+port+`}`)), nil)
	require.NoError(t, err)
	n, err := strconv.Atoi(port)
	require.NoError(t, err)
	direct, err := NewHTTPDCGMDataSource("http", "/metrics", n, "direct")
	require.NoError(t, err)

	type opaqueExtractor struct {
		fwkdl.PollingExtractor[metrics.PrometheusMetricMap]
	}
	for _, src := range []*http.HTTPDataSource[metrics.PrometheusMetricMap]{
		p.(*http.HTTPDataSource[metrics.PrometheusMetricMap]), direct,
	} {
		t.Run(src.TypedName().Name, func(t *testing.T) {
			ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{Address: host}, nil)
			got, err := src.Poll(t.Context(), ep)
			require.NoError(t, err)
			assert.Contains(t, got, "DCGM_FI_DEV_GPU_TEMP")
			assert.Contains(t, got, "DCGM_FI_DEV_GPU_UTIL")

			require.NoError(t, src.AppendExtractor(extdcgm.NewDCGMExtractor()))
			got, err = src.Poll(t.Context(), ep)
			require.NoError(t, err)
			assert.NotContains(t, got, "DCGM_FI_DEV_GPU_TEMP")
			samples := got["DCGM_FI_DEV_GPU_UTIL"].GetMetric()
			require.Len(t, samples, 1)
			assert.InDelta(t, 73, samples[0].GetGauge().GetValue(), 0)
			require.Len(t, samples[0].GetLabel(), 1)
			assert.Equal(t, "worker", samples[0].GetLabel()[0].GetValue())

			require.NoError(t, src.AppendExtractor(opaqueExtractor{extdcgm.NewDCGMExtractor()}))
			got, err = src.Poll(t.Context(), ep)
			require.NoError(t, err)
			assert.Contains(t, got, "DCGM_FI_DEV_GPU_TEMP")
			assert.Contains(t, got, "DCGM_FI_DEV_GPU_UTIL")
		})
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

	tests := []struct {
		name   string
		params string
		want   int32
	}{
		{name: "omitted", params: ``, want: 24},
		{name: "explicit_auto", params: `,"sharedScrapeTTL":"auto"`, want: 3},
		{name: "empty", params: `,"sharedScrapeTTL":""`, want: 24},
		{name: "zero", params: `,"sharedScrapeTTL":"0s"`, want: 24},
		{name: "duration", params: `,"interval":"20s","sharedScrapeTTL":"10s"`, want: 1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			hits.Store(0)
			params := fmt.Sprintf(`{"port":%s%s}`, port, tt.params)
			p, err := DCGMDataSourceFactory("shared", fwkplugin.StrictDecoder(json.RawMessage(params)), nil)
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
		_, err := DCGMDataSourceFactory("shared", fwkplugin.StrictDecoder(json.RawMessage(params)), nil)
		assert.Error(t, err, params)
	}
}

func newDCGMTestSource(t *testing.T, body string) (*http.HTTPDataSource[metrics.PrometheusMetricMap], fwkdl.Endpoint) {
	t.Helper()
	srv := httptest.NewServer(nethttp.HandlerFunc(func(w nethttp.ResponseWriter, _ *nethttp.Request) {
		_, _ = io.WriteString(w, body)
	}))
	t.Cleanup(srv.Close)
	host, port, err := net.SplitHostPort(srv.Listener.Addr().String())
	require.NoError(t, err)
	n, err := strconv.Atoi(port)
	require.NoError(t, err)
	src, err := NewHTTPDCGMDataSource("http", "/metrics", n, "dcgm")
	require.NoError(t, err)
	return src, fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{Address: host}, fwkdl.NewMetrics())
}

func TestDCGMSourceRejectsInvalidSample(t *testing.T) {
	src, endpoint := newDCGMTestSource(t, "DCGM_FI_DEV_GPU_UTIL invalid\n")
	got, err := src.Poll(t.Context(), endpoint)
	require.Error(t, err)
	require.Empty(t, got)
}

// A scrape that reaches the cap may contain a partial sample.
func TestDCGMSourceCapsResponse(t *testing.T) {
	sample := "DCGM_FI_DEV_GPU_UTIL 42\n"
	body := sample + strings.Repeat(" ", (8<<20)-len(sample)) + "not a metrics line {{{\n"
	src, endpoint := newDCGMTestSource(t, body)

	got, err := src.Poll(t.Context(), endpoint)
	require.ErrorIs(t, err, io.ErrUnexpectedEOF)
	require.Empty(t, got)

	require.NoError(t, src.AppendExtractor(extdcgm.NewDCGMExtractor()))
	got, err = src.Poll(t.Context(), endpoint)
	require.ErrorIs(t, err, io.ErrUnexpectedEOF)
	require.Empty(t, got)
}

func BenchmarkDCGMPoll(b *testing.B) {
	var page strings.Builder
	for _, field := range []string{
		"GPU_UTIL", "GPU_TEMP", "POWER_USAGE", "SM_CLOCK", "MEM_CLOCK",
		"FB_FREE", "FB_USED", "MEM_COPY_UTIL", "ENC_UTIL", "DEC_UTIL",
	} {
		fmt.Fprintf(&page, "# TYPE DCGM_FI_DEV_%s gauge\n", field)
		for gpu := range 8 {
			fmt.Fprintf(&page, "DCGM_FI_DEV_%s{gpu=\"%d\",pod=\"worker-%d\",namespace=\"default\"} 42\n", field, gpu, gpu)
		}
	}
	body := page.String()
	srv := httptest.NewServer(nethttp.HandlerFunc(func(w nethttp.ResponseWriter, _ *nethttp.Request) {
		_, _ = io.WriteString(w, body)
	}))
	b.Cleanup(srv.Close)
	src, err := NewHTTPDCGMDataSource("http", "/metrics", 0, "dcgm")
	require.NoError(b, err)
	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{MetricsHost: srv.Listener.Addr().String()}, nil)
	poll := func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			if _, err := src.Poll(b.Context(), ep); err != nil {
				b.Fatal(err)
			}
		}
	}
	b.Run("full", poll)
	require.NoError(b, src.AppendExtractor(extdcgm.NewDCGMExtractor()))
	b.Run("filtered", poll)
}
