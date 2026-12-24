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
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	sourcehttp "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/http"
)

// NGINX rejects a request line longer than one 8 KiB large_client_header_buffers buffer. The
// line is "GET " + target + " HTTP/1.1" + CRLF, so the configured path and its own query count
// against the same budget as the name[] query.
func TestFilteredScrapeRequestLineStaysInNginxBuffer(t *testing.T) {
	const (
		nginxBuffer  = 8 << 10
		lineOverhead = len("GET  HTTP/1.1\r\n")
		queryBytes   = 6000
	)
	names := namesWithEncodedLen(t, "fam", queryBytes)
	// padding makes the target exactly targetLen bytes: path + separator + name[] query.
	// wirePrefix is the length prefix takes in the request target.
	pathOf := func(prefix string, wirePrefix, targetLen int) string {
		return prefix + strings.Repeat("p", targetLen-wirePrefix-1-queryBytes)
	}
	atLimit := nginxBuffer - lineOverhead

	tests := []struct {
		name         string
		path         string
		wantFiltered bool
	}{
		{name: "default_path", path: "/metrics", wantFiltered: true},
		{name: "long_path_at_limit", path: pathOf("/", 1, atLimit), wantFiltered: true},
		{name: "long_path_one_byte_over", path: pathOf("/", 1, atLimit+1)},
		{name: "existing_query_at_limit", path: pathOf("/metrics?q=", 11, atLimit), wantFiltered: true},
		{name: "existing_query_one_byte_over", path: pathOf("/metrics?q=", 11, atLimit+1)},
		// The client sends a relative path with a leading slash.
		{name: "relative_path_at_limit", path: pathOf("metrics", 8, atLimit), wantFiltered: true},
		{name: "relative_path_one_byte_over", path: pathOf("metrics", 8, atLimit+1)},
		// The client sends a space as %20.
		{name: "escaped_path_at_limit", path: pathOf("/a b/", 7, atLimit), wantFiltered: true},
		{name: "escaped_path_one_byte_over", path: pathOf("/a b/", 7, atLimit+1)},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var (
				mu       sync.Mutex
				gotURI   string
				gotNames []string
			)
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				mu.Lock()
				gotURI, gotNames = r.RequestURI, r.URL.Query()["name[]"]
				mu.Unlock()
				_, _ = w.Write([]byte("# TYPE " + names[0] + " gauge\n" + names[0] + " 1\n"))
			}))
			defer srv.Close()
			u, err := url.Parse(srv.URL)
			require.NoError(t, err)
			ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{MetricsHost: u.Host}, nil)

			params, err := json.Marshal(map[string]any{"path": tc.path, "families": names, "filterByQueryParam": true})
			require.NoError(t, err)
			p, err := MetricsDataSourceFactory("metrics", fwkplugin.StrictDecoder(params), nil)
			require.NoError(t, err)
			_, err = p.(*sourcehttp.HTTPDataSource[PrometheusMetricMap]).Poll(context.Background(), ep)
			require.NoError(t, err)

			mu.Lock()
			defer mu.Unlock()
			assert.Equal(t, tc.wantFiltered, len(gotNames) > 0, "name[] sent")
			assert.LessOrEqual(t, len(gotURI)+lineOverhead, nginxBuffer, "request line bytes")
		})
	}
}

// An http scrape through a proxy sends an absolute-form request target, so scheme and
// authority count against the same budget as the path. An https scrape tunnels through
// CONNECT and sends an origin-form target.
func TestRequestTargetBytesReservesProxyAuthority(t *testing.T) {
	tests := []struct {
		name     string
		path     string
		scheme   string
		proxyURL string
		want     int
	}{
		{name: "http_direct", path: "/metrics", scheme: "http", want: len("/metrics") + 1},
		{name: "http_direct_with_query", path: "/metrics?q=1", scheme: "http", want: len("/metrics?q=1") + 1},
		{name: "https_direct", path: "/metrics", scheme: "https", want: len("/metrics") + 1},
		{name: "http_proxy", path: "/metrics", scheme: "http", proxyURL: "http://proxy:3128", want: len("/metrics") + 1 + maxProxyAuthorityBytes},
		{name: "https_proxy", path: "/metrics", scheme: "https", proxyURL: "http://proxy:3128", want: len("/metrics") + 1},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, requestTargetBytes(tc.path, tc.scheme, tc.proxyURL))
		})
	}
	assert.GreaterOrEqual(t, maxProxyAuthorityBytes, len("https://")+253+len(":65535"))
}
