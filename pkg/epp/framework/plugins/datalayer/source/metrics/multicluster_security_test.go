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

package metrics

import (
	"context"
	"encoding/json"
	"encoding/pem"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	sourcehttp "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/http"
)

// countingReader serves n whitespace bytes and records how many were read.
type countingReader struct {
	n    int
	read int
}

func (c *countingReader) Read(p []byte) (int, error) {
	if c.n <= 0 {
		return 0, io.EOF
	}
	k := min(len(p), c.n)
	for i := 0; i < k; i++ {
		p[i] = ' '
	}
	c.n -= k
	c.read += k
	return k, nil
}

// A response larger than the cap is read only up to maxResponseBytes and fails the scrape.
func TestParseBoundedMetricsCapsResponse(t *testing.T) {
	cr := &countingReader{n: maxResponseBytes + 4096}
	parse, _ := newMetricsParser(nil)
	_, err := parse(cr)
	require.ErrorIs(t, err, io.ErrUnexpectedEOF)
	require.LessOrEqual(t, cr.read, maxResponseBytes, "must not read past the cap")
}

// A response that fills the cap is a parse error on both paths, wherever the cap cuts the
// last series: never a shorter value or a dropped series.
func TestMetricsParserRejectsResponseCutAtCap(t *testing.T) {
	const sample = `vllm:num_requests_waiting{engine="1"} 122` + "\n" // the series the cap cuts
	longSample := `vllm:num_requests_waiting{engine="1",pad="` + strings.Repeat("x", 128<<10) + `"} 122` + "\n"
	for _, cut := range []struct {
		name string
		last string // the line the cap cuts
		at   int    // bytes of last that fit under the cap
	}{
		{name: "in_value", last: sample, at: len(sample) - 2},             // 122 becomes 12
		{name: "in_name", last: sample, at: len("vllm:num_requests_")},    // the filter would drop the series
		{name: "after_indent", last: " " + sample, at: 1},                 // only the leading space fits
		{name: "after_newline", last: sample, at: 0},                      // the whole series is past the cap
		{name: "in_long_line", last: longSample, at: len(longSample) - 2}, // cut past the 64 KiB read buffer
		{name: "exact_cap", last: sample, at: len(sample)},                // complete, but fills the cap
	} {
		body := paddedMetrics(t, maxResponseBytes-cut.at) + cut.last

		for _, path := range []struct {
			name     string
			families []string
		}{
			{name: "filtered_families", families: []string{"vllm:num_requests_waiting"}},
			{name: "whole_response"},
		} {
			t.Run(cut.name+"_"+path.name, func(t *testing.T) {
				parse, _ := newMetricsParser(path.families)
				got, err := parse(strings.NewReader(body))
				require.ErrorIs(t, err, io.ErrUnexpectedEOF, "parsed %v from a truncated scrape", got["vllm:num_requests_waiting"])
				require.Nil(t, got)
			})
		}
	}
}

// BenchmarkMetricsParserLongLineCutAtCap measures a response whose last line is longer than the
// read buffer and is cut by the cap: the parse fails, so the final chunk should not be appended.
func BenchmarkMetricsParserLongLineCutAtCap(b *testing.B) {
	const at = 96 << 10 // bytes of the last line under the cap: one full read buffer and then some
	last := `vllm:num_requests_waiting{engine="1",pad="` + strings.Repeat("x", 128<<10) + `"} 122` + "\n"
	padLine := "# " + strings.Repeat("x", 1021) + "\n"
	body := strings.Repeat(padLine, (maxResponseBytes-at)/len(padLine)) + last[:at]
	for _, path := range []struct {
		name     string
		families []string
	}{
		{name: "filtered_families", families: []string{"vllm:num_requests_waiting"}},
		{name: "whole_response"},
	} {
		b.Run(path.name, func(b *testing.B) {
			parse, _ := newMetricsParser(path.families)
			b.ReportAllocs()
			for b.Loop() {
				if _, err := parse(strings.NewReader(body)); !errors.Is(err, io.ErrUnexpectedEOF) {
					b.Fatalf("got %v, want io.ErrUnexpectedEOF", err)
				}
			}
		})
	}
}

// A complete response one byte under the cap parses on both paths.
func TestMetricsParserKeepsResponseOneByteUnderCap(t *testing.T) {
	const sample = `vllm:num_requests_waiting{engine="1"} 122` + "\n"
	body := paddedMetrics(t, maxResponseBytes-1-len(sample)) + sample
	require.Len(t, body, maxResponseBytes-1)
	for _, path := range []struct {
		name     string
		families []string
	}{
		{name: "filtered_families", families: []string{"vllm:num_requests_waiting"}},
		{name: "whole_response"},
	} {
		t.Run(path.name, func(t *testing.T) {
			parse, _ := newMetricsParser(path.families)
			got, err := parse(strings.NewReader(body))
			require.NoError(t, err)
			series := got["vllm:num_requests_waiting"].GetMetric()
			require.Len(t, series, 2)
			require.Equal(t, "1", series[1].GetLabel()[0].GetValue())
			require.InDelta(t, 122, series[1].GetGauge().GetValue(), 0)
		})
	}
}

// paddedMetrics returns n bytes of metrics text: one engine="0" sample, then comment lines.
func paddedMetrics(t *testing.T, n int) string {
	t.Helper()
	var b strings.Builder
	b.WriteString("# TYPE vllm:num_requests_waiting gauge\n" + `vllm:num_requests_waiting{engine="0"} 1` + "\n")
	padLine := "# " + strings.Repeat("x", 1021) + "\n"
	for b.Len()+len(padLine)+3 <= n { // leave room for the last padding comment
		b.WriteString(padLine)
	}
	b.WriteString("# " + strings.Repeat("x", n-b.Len()-3) + "\n")
	require.Equal(t, n, b.Len())
	return b.String()
}

// A complete last sample without a final newline still parses on the filtered path when
// the response is under the cap.
func TestMetricsParserKeepsUnterminatedSampleUnderCap(t *testing.T) {
	parse, _ := newMetricsParser([]string{"vllm:num_requests_waiting"})
	got, err := parse(strings.NewReader("# TYPE vllm:num_requests_waiting gauge\nvllm:num_requests_waiting 123"))
	require.NoError(t, err)
	require.InDelta(t, 123, got["vllm:num_requests_waiting"].GetMetric()[0].GetGauge().GetValue(), 0)
}

// The pod metrics source applies the same cap as the multicluster source: a
// model server that streams an oversized body must not make the EPP buffer it
// in full. A body that fills the cap fails the scrape, and bytes past the cap
// are never read, so garbage there never reaches the parser.
func TestPodMetricsSourceCapsResponse(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = io.Copy(w, &countingReader{n: maxResponseBytes})
		_, _ = w.Write([]byte("not a metrics line {{{\n"))
	}))
	defer srv.Close()
	u, err := url.Parse(srv.URL)
	require.NoError(t, err)

	src, err := NewHTTPMetricsDataSource("http", "/metrics", "pod")
	require.NoError(t, err)
	endpoint := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{MetricsHost: u.Host}, fwkdl.NewMetrics())

	got, err := src.Poll(context.Background(), endpoint)
	require.ErrorIs(t, err, io.ErrUnexpectedEOF)
	require.Empty(t, got, "bytes past the cap must not be parsed")
}

type noopExtractor struct{}

func (noopExtractor) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "noop", Name: "noop"}
}

func (noopExtractor) Extract(context.Context, fwkdl.PollInput[PrometheusMetricMap]) error {
	return nil
}

func newSource(t *testing.T, params string) *sourcehttp.HTTPDataSource[PrometheusMetricMap] {
	t.Helper()
	var dec *json.Decoder
	if params != "" {
		dec = json.NewDecoder(strings.NewReader(params))
	}
	p, err := MultiClusterMetricsDataSourceFactory("mc", dec, nil)
	require.NoError(t, err)
	src := p.(*sourcehttp.HTTPDataSource[PrometheusMetricMap])
	require.NoError(t, src.AppendExtractor(noopExtractor{}))
	return src
}

// The cross-cluster source verifies the peer certificate by default (rejecting a
// self-signed server), and honors insecureSkipVerify to opt out.
func TestMultiClusterMetricsSourceVerifiesByDefault(t *testing.T) {
	srv := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte("# no metrics\n"))
	}))
	defer srv.Close()
	u, err := url.Parse(srv.URL)
	require.NoError(t, err)

	endpoint := func() fwkdl.Endpoint {
		return fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{MetricsHost: u.Host}, fwkdl.NewMetrics())
	}

	// Default: https + verify, so the self-signed cert is rejected.
	require.Error(t, newSource(t, "").Dispatch(context.Background(), endpoint()),
		"self-signed peer must be rejected by default")

	// insecureSkipVerify opts out.
	require.NoError(t, newSource(t, `{"insecureSkipVerify":true}`).Dispatch(context.Background(), endpoint()))
}

// A configured caCertPath flows through to the client, so a peer presenting a cert
// signed by that CA is accepted while verification stays on.
func TestMultiClusterMetricsSourceCACertPath(t *testing.T) {
	srv := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte("# no metrics\n"))
	}))
	defer srv.Close()
	u, err := url.Parse(srv.URL)
	require.NoError(t, err)

	caPath := filepath.Join(t.TempDir(), "ca.pem")
	require.NoError(t, os.WriteFile(caPath,
		pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: srv.Certificate().Raw}), 0o600))

	endpoint := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{MetricsHost: u.Host}, fwkdl.NewMetrics())
	src := newSource(t, fmt.Sprintf(`{"caCertPath":%q}`, caPath))
	require.NoError(t, src.Dispatch(context.Background(), endpoint),
		"peer cert signed by the configured CA must be accepted with verification on")
}
