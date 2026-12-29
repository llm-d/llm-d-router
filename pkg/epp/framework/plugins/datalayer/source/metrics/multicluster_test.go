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
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	sourcehttp "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/http"
)

// The factory returns an HTTP metrics source under the distinct multicluster type.
func TestMultiClusterMetricsDataSourceFactory(t *testing.T) {
	p, err := MultiClusterMetricsDataSourceFactory("multicluster-metrics", nil, nil)
	require.NoError(t, err)
	require.IsType(t, &sourcehttp.HTTPDataSource[PrometheusMetricMap]{}, p)
	require.Equal(t, MultiClusterMetricsDataSourceType, p.TypedName().Type)
	require.Equal(t, "multicluster-metrics", p.TypedName().Name)
}

// A malformed interval is rejected at construction rather than silently dropped.
func TestMultiClusterMetricsDataSourceFactoryRejectsBadInterval(t *testing.T) {
	dec := json.NewDecoder(strings.NewReader(`{"interval":"nope"}`))
	_, err := MultiClusterMetricsDataSourceFactory("multicluster-metrics", dec, nil)
	require.Error(t, err)
}

// The pod source's port override is not applied by this source, so setting it is
// rejected rather than silently scraping the endpoint's own port.
func TestMultiClusterMetricsDataSourceFactoryRejectsPort(t *testing.T) {
	dec := json.NewDecoder(strings.NewReader(`{"port":9090}`))
	_, err := MultiClusterMetricsDataSourceFactory("multicluster-metrics", dec, nil)
	require.ErrorContains(t, err, "metricsPort")
}

// The shared scrape does not apply to peer clusters, so setting it is rejected
// rather than silently ignored.
func TestMultiClusterMetricsDataSourceFactoryRejectsSharedScrapeTTL(t *testing.T) {
	dec := json.NewDecoder(strings.NewReader(`{"interval":"1s","sharedScrapeTTL":"500ms"}`))
	_, err := MultiClusterMetricsDataSourceFactory("multicluster-metrics", dec, nil)
	require.ErrorContains(t, err, "sharedScrapeTTL")
}

// A valid interval is parsed and reaches the source.
func TestMultiClusterMetricsDataSourceFactoryHonorsInterval(t *testing.T) {
	dec := json.NewDecoder(strings.NewReader(`{"interval":"2s"}`))
	p, err := MultiClusterMetricsDataSourceFactory("multicluster-metrics", dec, nil)
	require.NoError(t, err)
	src := p.(*sourcehttp.HTTPDataSource[PrometheusMetricMap])
	require.Equal(t, 2*time.Second, src.Interval())
}

func TestMultiClusterMetricsDataSourceFactoryFiltersFamilies(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte("# TYPE selected gauge\nselected 1\n# TYPE other gauge\nother 2\n"))
	}))
	defer srv.Close()
	u, err := url.Parse(srv.URL)
	require.NoError(t, err)

	dec := json.NewDecoder(strings.NewReader(`{"scheme":"http","families":["selected"]}`))
	p, err := MultiClusterMetricsDataSourceFactory("multicluster-metrics", dec, nil)
	require.NoError(t, err)
	src := p.(*sourcehttp.HTTPDataSource[PrometheusMetricMap])
	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{MetricsHost: u.Host}, nil)
	got, err := src.Poll(context.Background(), ep)
	require.NoError(t, err)
	require.Equal(t, []string{"selected"}, sortedKeys(got))
}

// A cluster is one endpoint, so its source has no scrape to share.
func TestMultiClusterMetricsDataSourceDoesNotShareScrapes(t *testing.T) {
	p, err := MultiClusterMetricsDataSourceFactory("mc", json.NewDecoder(strings.NewReader(`{}`)), nil)
	require.NoError(t, err)
	_, sharing := p.(*sourcehttp.HTTPDataSource[PrometheusMetricMap]).ScrapeHost(&fwkdl.EndpointMetadata{MetricsHost: "10.0.0.1:8000"})
	require.False(t, sharing)
}

// A cluster's metricsPaths label lists one path per pool, scraped into one payload; one failing
// path fails the poll. A cluster without the label is scraped on the source's path.
func TestMultiClusterMetricsDataSourceEndpointPaths(t *testing.T) {
	bodies := map[string]string{"/metrics": `held{inference_pool="one"} 3`,
		"/metrics/prefill": `held 1`, "/metrics/decode": `held 7`, // no inference_pool: pools are named by path
		"/metrics?pool=prefill": `held 2`, "/metrics?pool=decode": `held 8`, "/metrics%3Fpool=prefill": `held 5`}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if body, ok := bodies[r.RequestURI]; ok {
			_, _ = w.Write([]byte("# TYPE held gauge\n" + body + "\n"))
			return
		}
		w.WriteHeader(http.StatusNotFound)
	}))
	defer srv.Close()
	u, err := url.Parse(srv.URL)
	require.NoError(t, err)
	p, err := MultiClusterMetricsDataSourceFactory("mc", json.NewDecoder(strings.NewReader(`{"scheme":"http"}`)), nil)
	require.NoError(t, err)
	src := p.(*sourcehttp.HTTPDataSource[PrometheusMetricMap])
	poll := func(paths string) (map[string]float64, error) {
		got, err := src.Poll(context.Background(), fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{MetricsHost: u.Host,
			Labels: map[string]string{MetricsPathsLabel: paths}}, nil))
		pools := map[string]float64{}
		for _, m := range got["held"].GetMetric() {
			pool := ""
			for _, l := range m.GetLabel() {
				if l.GetName() == MetricsPathSeriesLabel || (pool == "" && l.GetName() == "inference_pool") {
					pool = l.GetValue()
				}
			}
			require.NotContains(t, pools, pool, "two series named one pool")
			pools[pool] = m.GetGauge().GetValue()
		}
		return pools, err
	}

	pools, err := poll("/metrics/prefill, /metrics/decode")
	require.NoError(t, err)
	require.Equal(t, map[string]float64{"/metrics/prefill": 1, "/metrics/decode": 7}, pools)
	pools, err = poll("/metrics?pool=prefill,/metrics?pool=decode") // pools told apart by query string
	require.NoError(t, err)
	require.Equal(t, map[string]float64{"/metrics?pool=prefill": 2, "/metrics?pool=decode": 8}, pools)
	pools, err = poll("/metrics?pool=prefill,/metrics%3Fpool=prefill") // an escaped "?" is part of the path
	require.NoError(t, err)
	require.Equal(t, map[string]float64{"/metrics?pool=prefill": 2, "/metrics%3Fpool=prefill": 5}, pools)
	pools, err = poll("/metrics/prefill,/metrics/decode,/metrics/decode?") // an empty query is the same request
	require.NoError(t, err)
	require.Equal(t, map[string]float64{"/metrics/prefill": 1, "/metrics/decode": 7}, pools)
	pools, err = poll("")
	require.NoError(t, err)
	require.Equal(t, map[string]float64{"one": 3}, pools)
	_, err = poll("/metrics/prefill,/metrics/missing")
	require.Error(t, err)
}

func TestMultiClusterMetricsDataSourceOverridesPeerPathLabel(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		pool := strings.TrimPrefix(r.URL.Path, "/metrics/")
		_, _ = w.Write([]byte(`held{llm_d_metrics_path="peer",inference_pool="` + pool + `"} 1` + "\n"))
	}))
	defer srv.Close()
	u, err := url.Parse(srv.URL)
	require.NoError(t, err)
	src, err := NewHTTPMultiClusterMetricsDataSource(u.Scheme, u.Path, "mc")
	require.NoError(t, err)
	paths := []string{"/metrics/prefill", "/metrics/decode"}
	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		MetricsHost: u.Host,
		Labels:      map[string]string{MetricsPathsLabel: strings.Join(paths, ",")},
	}, nil)
	got, err := src.Poll(t.Context(), ep)
	require.NoError(t, err)

	series := got["held"].GetMetric()
	require.Len(t, series, len(paths))
	for i, metric := range series {
		labels := map[string][]string{}
		for _, label := range metric.GetLabel() {
			labels[label.GetName()] = append(labels[label.GetName()], label.GetValue())
		}
		require.Equal(t, []string{paths[i]}, labels[MetricsPathSeriesLabel])
		require.Equal(t, []string{strings.TrimPrefix(paths[i], "/metrics/")}, labels["inference_pool"])
	}
}

// A scrape goes to the configured proxy, and the request names the endpoint.
func TestMultiClusterMetricsDataSourceFactoryHonorsProxyURL(t *testing.T) {
	const metricsHost = "peer.invalid:9090"
	proxied := make(chan string, 1)
	proxy := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		proxied <- r.Host
		_, _ = w.Write([]byte("# TYPE selected gauge\nselected 1\n"))
	}))
	defer proxy.Close()

	dec := json.NewDecoder(strings.NewReader(`{"scheme":"http","proxyURL":"` + proxy.URL + `"}`))
	p, err := MultiClusterMetricsDataSourceFactory("multicluster-metrics", dec, nil)
	require.NoError(t, err)
	src := p.(*sourcehttp.HTTPDataSource[PrometheusMetricMap])
	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{MetricsHost: metricsHost}, nil)
	got, err := src.Poll(t.Context(), ep)
	require.NoError(t, err)
	require.Equal(t, []string{"selected"}, sortedKeys(got))
	require.Equal(t, metricsHost, <-proxied)
}

// A proxy URL the HTTP source cannot use is rejected at construction.
func TestMultiClusterMetricsDataSourceFactoryRejectsBadProxyURL(t *testing.T) {
	dec := json.NewDecoder(strings.NewReader(`{"proxyURL":"socks5://127.0.0.1:1080"}`))
	_, err := MultiClusterMetricsDataSourceFactory("multicluster-metrics", dec, nil)
	require.Error(t, err)
}
