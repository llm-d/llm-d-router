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
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
)

// filteredRejectingSource serves "full" without name[] and answers a request with name[] with
// status; it counts each kind of request. opts are added to the raw query provider.
func filteredRejectingSource(t *testing.T, status int, opts ...Option) (*HTTPDataSource[string], fwkdl.Endpoint, *atomic.Int32, *atomic.Int32) {
	t.Helper()
	var filtered, plain atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Query().Has("name[]") {
			filtered.Add(1)
			w.WriteHeader(status)
			return
		}
		plain.Add(1)
		_, _ = w.Write([]byte("full"))
	}))
	t.Cleanup(srv.Close)
	parser := func(r io.Reader) (string, error) {
		b, err := io.ReadAll(r)
		return string(b), err
	}
	src, err := NewHTTPDataSource("http", "/metrics?token=s3cret", TLSOptions{}, "test-source", "test", parser,
		append([]Option{WithRawQueryProvider(func(*fwkdl.EndpointMetadata) string { return "name%5B%5D=secret_family" })}, opts...)...)
	require.NoError(t, err)
	u, err := url.Parse(srv.URL)
	require.NoError(t, err)
	return src, fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{MetricsHost: u.Host}, fwkdl.NewMetrics()), &filtered, &plain
}

// A server or proxy that rejects the name[] query as malformed or too large is scraped
// unfiltered, and the fallback is memoized; any other error status is returned as is.
func TestPollScrapesUnfilteredWhenServerRejectsNameQuery(t *testing.T) {
	tests := []struct {
		name      string
		status    int
		wantRetry bool
	}{
		{name: "400_bad_request", status: http.StatusBadRequest, wantRetry: true},
		{name: "413_content_too_large", status: http.StatusRequestEntityTooLarge, wantRetry: true},
		{name: "414_uri_too_long", status: http.StatusRequestURITooLong, wantRetry: true},
		{name: "431_header_fields_too_large", status: http.StatusRequestHeaderFieldsTooLarge, wantRetry: true},
		{name: "404_is_not_retried", status: http.StatusNotFound},
		{name: "500_is_not_retried", status: http.StatusInternalServerError},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			src, ep, filtered, plain := filteredRejectingSource(t, tc.status, WithRetryUnfilteredOnEmpty(func(*fwkdl.EndpointMetadata, any) (int, bool) { return 0, true }))
			for range 2 {
				got, err := src.Poll(context.Background(), ep)
				if !tc.wantRetry {
					require.ErrorContains(t, err, "unexpected status code")
					continue
				}
				require.NoError(t, err)
				assert.Equal(t, "full", got)
			}
			if tc.wantRetry {
				assert.Equal(t, int32(1), filtered.Load(), "the rejected query is not re-sent until the re-probe")
				assert.Equal(t, int32(2), plain.Load())
				return
			}
			assert.Equal(t, int32(2), filtered.Load())
			assert.Zero(t, plain.Load(), "a non-query error must not trigger the unfiltered retry")
		})
	}
}

// A source that sets only a raw query provider returns the rejection: the unfiltered retry
// belongs to sources that opt into it.
func TestPollReturnsRejectedNameQueryWithoutRetryOption(t *testing.T) {
	src, ep, filtered, plain := filteredRejectingSource(t, http.StatusRequestURITooLong)
	for range 2 {
		_, err := src.Poll(context.Background(), ep)
		require.ErrorContains(t, err, "unexpected status code")
	}
	assert.Equal(t, int32(2), filtered.Load())
	assert.Zero(t, plain.Load())
}

// The rejection memo expires like any other.
func TestPollReprobesRejectedNameQueryAfterTheMemoWindow(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		cl := &filterTestClient{errWhenFiltered: map[string]error{"/metrics": &statusError{code: http.StatusRequestURITooLong}}}
		ds := newFilterTestDS(cl,
			WithRawQueryProvider(func(*fwkdl.EndpointMetadata) string { return "name%5B%5D=m" }),
			WithRetryUnfilteredOnEmpty(func(*fwkdl.EndpointMetadata, any) (int, bool) { return 0, true }),
		)
		ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{MetricsHost: "10.0.0.1:30000"}, fwkdl.NewMetrics())
		filtered, plain := "http://10.0.0.1:30000/metrics?name%5B%5D=m", "http://10.0.0.1:30000/metrics"

		_, err := ds.Poll(t.Context(), ep)
		require.NoError(t, err)
		time.Sleep(filterFallbackReprobeInterval - time.Second)
		_, err = ds.Poll(t.Context(), ep)
		require.NoError(t, err)
		time.Sleep(2 * time.Second)
		_, err = ds.Poll(t.Context(), ep)
		require.NoError(t, err)
		assert.Equal(t, []string{filtered, plain, plain, filtered, plain}, cl.snapshot())
	})
}

// Scrape errors are logged and returned to callers, so they must not carry the query string,
// which holds the name[] values and any token configured in the path.
func TestPollErrorsOmitTheQueryString(t *testing.T) {
	closed := httptest.NewServer(http.NotFoundHandler())
	closed.Close()
	tests := []struct {
		name string
		ep   func(t *testing.T) (*HTTPDataSource[string], fwkdl.Endpoint)
	}{
		{name: "error_status", ep: func(t *testing.T) (*HTTPDataSource[string], fwkdl.Endpoint) {
			src, ep, _, _ := filteredRejectingSource(t, http.StatusInternalServerError)
			return src, ep
		}},
		{name: "transport_error", ep: func(t *testing.T) (*HTTPDataSource[string], fwkdl.Endpoint) {
			src, _, _, _ := filteredRejectingSource(t, http.StatusInternalServerError)
			u, err := url.Parse(closed.URL)
			require.NoError(t, err)
			return src, fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{MetricsHost: u.Host}, fwkdl.NewMetrics())
		}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			src, ep := tc.ep(t)
			_, err := src.Poll(context.Background(), ep)
			require.Error(t, err)
			assert.Contains(t, err.Error(), "/metrics")
			assert.NotContains(t, err.Error(), "secret_family")
			assert.NotContains(t, err.Error(), "s3cret")
		})
	}
}
