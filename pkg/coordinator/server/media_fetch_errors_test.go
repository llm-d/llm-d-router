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

package server

import (
	"cmp"
	"context"
	"crypto/tls"
	"fmt"
	"image"
	"image/png"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"syscall"
	"testing"

	promtestutil "github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
	"github.com/llm-d/llm-d-router/pkg/coordinator/steps"
)

const mediaRequestID = "req-media-test"

type imageHost struct {
	url       string
	transport *http.Transport
	fetched   atomic.Bool
	dialed    atomic.Bool
}

// newImageHost starts an HTTPS image host and makes it the only address the
// default transport can dial, so no private interface or DNS is needed. The
// media step clones that transport when it is built.
func newImageHost(t *testing.T, handler http.HandlerFunc) *imageHost {
	t.Helper()
	host := &imageHost{}
	server := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		host.fetched.Store(true)
		handler(w, r)
	}))
	t.Cleanup(server.Close)
	host.url = server.URL + "/image"

	original := http.DefaultTransport
	host.transport = server.Client().Transport.(*http.Transport).Clone()
	dialer := &tls.Dialer{Config: host.transport.TLSClientConfig}
	host.transport.DialTLSContext = func(ctx context.Context, network, addr string) (net.Conn, error) {
		if addr != server.Listener.Addr().String() {
			return nil, fmt.Errorf("unexpected fixture address %q", addr)
		}
		host.dialed.Store(true)
		return dialer.DialContext(ctx, network, addr)
	}
	http.DefaultTransport = host.transport
	t.Cleanup(func() { http.DefaultTransport = original })
	return host
}

func servePixel(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "image/png")
	_ = png.Encode(w, image.NewGray(image.Rect(0, 0, 1, 1)))
}

// newMediaServer builds a server that runs the media step, then any extra steps.
func newMediaServer(t *testing.T, allowedDomains []any, extra ...pipeline.Step) *Server {
	t.Helper()
	params := map[string]any{"allowed_image_content_types": []any{"image/png"}}
	if allowedDomains != nil {
		params["allowed_domains"] = allowedDomains
	}
	media, err := steps.NewReplaceMediaURLsStep(nil, params)
	require.NoError(t, err)
	gw := gateway.NewWithTransport(&http.Transport{}, stubGatewayURL)
	srv, err := New(config.ServerConfig{}, pipeline.New(append([]pipeline.Step{media}, extra...)), gw)
	require.NoError(t, err)
	return srv
}

func newImageRequest(ctx context.Context, imageURL string) *http.Request {
	body := fmt.Sprintf(`{"model":"m","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":%q}}]}]}`, imageURL)
	req := httptest.NewRequestWithContext(ctx, http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(body))
	req.Header.Set(reqcommon.RequestIDHeaderKey, mediaRequestID)
	return req
}

func TestMediaFetchErrorStatus(t *testing.T) {
	const hostMessage = "image origin requires a different credential"
	const renderMessage = "render rejected the image dimensions"
	t.Run("host_status", func(t *testing.T) {
		internal := reqcommon.InternalErrorMessage(mediaRequestID)
		for _, tc := range []struct {
			name        string
			hostStatus  int
			wantStatus  int
			wantMessage string
			wantMetric  string
		}{
			{"unauthorized", http.StatusUnauthorized, http.StatusBadGateway, internal, coordmetrics.ErrorCodeUpstream4xx},
			{"forbidden", http.StatusForbidden, http.StatusBadGateway, internal, coordmetrics.ErrorCodeUpstream4xx},
			{"not_found", http.StatusNotFound, http.StatusUnprocessableEntity, "failed to download media (request_id: " + mediaRequestID + ")", coordmetrics.ErrorCodeUpstream4xx},
			{"rate_limited", http.StatusTooManyRequests, http.StatusBadGateway, internal, coordmetrics.ErrorCodeUpstream4xx},
			{"created", http.StatusCreated, http.StatusBadGateway, internal, coordmetrics.ErrorCodeInternal},
			{"internal_server_error", http.StatusInternalServerError, http.StatusBadGateway, internal, coordmetrics.ErrorCodeUpstream5xx},
			{"service_unavailable", http.StatusServiceUnavailable, http.StatusBadGateway, internal, coordmetrics.ErrorCodeUpstream5xx},
			{"gateway_timeout", http.StatusGatewayTimeout, http.StatusBadGateway, internal, coordmetrics.ErrorCodeUpstream5xx},
		} {
			t.Run(tc.name, func(t *testing.T) {
				reg := newMetricsRegistry(t)
				host := newImageHost(t, func(w http.ResponseWriter, _ *http.Request) {
					w.Header().Set("Content-Type", "application/json")
					w.WriteHeader(tc.hostStatus)
					_, _ = fmt.Fprintf(w, `{"error":{"message":%q}}`, hostMessage)
				})
				srv := newMediaServer(t, nil)
				rec := httptest.NewRecorder()
				srv.httpServer.Handler.ServeHTTP(rec, newImageRequest(t.Context(), host.url))

				require.True(t, host.fetched.Load(), "image host reached")
				assert.Equal(t, tc.wantStatus, rec.Code, rec.Body.String())
				assert.Equal(t, tc.wantMessage, reqcommon.APIErrorMessage(rec.Body.Bytes()))
				assert.NotContains(t, rec.Body.String(), hostMessage)
				labels := map[string]string{"model_name": "m", "error_code": tc.wantMetric}
				require.InDelta(t, 1, promtestutil.ToFloat64(mustCounter(t, reg, "llm_d_coordinator_request_error_total", labels)), 1e-9)
				labels = map[string]string{"step": steps.ReplaceMediaURLsStepName, "error_code": tc.wantMetric}
				require.InDelta(t, 1, promtestutil.ToFloat64(mustCounter(t, reg, "llm_d_coordinator_step_errors_total", labels)), 1e-9)
			})
		}
	})

	t.Run("client_input", func(t *testing.T) {
		for _, tc := range []struct {
			name        string
			url         string // replaces the image host URL when set
			domains     []any
			wantFetched bool
		}{
			{name: "bad_url", url: "https://%zz/image"},
			{name: "disallowed_host", domains: []any{"different-host.invalid"}},
			{name: "wrong_content_type", wantFetched: true},
		} {
			t.Run(tc.name, func(t *testing.T) {
				host := newImageHost(t, func(w http.ResponseWriter, _ *http.Request) {
					w.Header().Set("Content-Type", "text/plain")
					_, _ = io.WriteString(w, "not an image")
				})
				srv := newMediaServer(t, tc.domains)
				rec := httptest.NewRecorder()
				srv.httpServer.Handler.ServeHTTP(rec, newImageRequest(t.Context(), cmp.Or(tc.url, host.url)))

				require.Equal(t, tc.wantFetched, host.fetched.Load(), "image host reached")
				require.Equal(t, tc.wantFetched, host.dialed.Load(), "image dial attempted")
				assert.Equal(t, http.StatusBadRequest, rec.Code, rec.Body.String())
				assert.Contains(t, rec.Body.String(), "(request_id: "+mediaRequestID+")")
			})
		}
	})

	t.Run("connection_refused", func(t *testing.T) {
		host := newImageHost(t, http.NotFound)
		var dialed atomic.Bool
		host.transport.DialTLSContext = func(context.Context, string, string) (net.Conn, error) {
			dialed.Store(true)
			return nil, syscall.ECONNREFUSED
		}
		srv := newMediaServer(t, nil)
		rec := httptest.NewRecorder()
		srv.httpServer.Handler.ServeHTTP(rec, newImageRequest(t.Context(), host.url))

		require.True(t, dialed.Load(), "image dial attempted")
		assert.Equal(t, http.StatusBadGateway, rec.Code, rec.Body.String())
		assert.Equal(t, reqcommon.InternalErrorMessage(mediaRequestID), reqcommon.APIErrorMessage(rec.Body.Bytes()))
	})

	t.Run("cancelled", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		host := newImageHost(t, http.NotFound)
		var dialed atomic.Bool
		host.transport.DialTLSContext = func(context.Context, string, string) (net.Conn, error) {
			dialed.Store(true)
			cancel()
			return nil, context.Canceled
		}
		srv := newMediaServer(t, nil)
		rec := httptest.NewRecorder()
		// The drain middleware writes a default 200 on return.
		// Check whether the inference handler itself wrote a response.
		rec.Code = 0
		srv.handleInference(rec, newImageRequest(ctx, host.url))

		require.True(t, dialed.Load(), "image dial attempted")
		assert.Zero(t, rec.Code)
		assert.Empty(t, rec.Body.String())
	})

	t.Run("valid_image", func(t *testing.T) {
		host := newImageHost(t, servePixel)
		srv := newMediaServer(t, nil)
		rec := httptest.NewRecorder()
		srv.httpServer.Handler.ServeHTTP(rec, newImageRequest(t.Context(), host.url))

		require.True(t, host.fetched.Load(), "image host reached")
		assert.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
	})

	t.Run("render_rejection", func(t *testing.T) {
		host := newImageHost(t, servePixel)
		renderHost := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusUnprocessableEntity)
			_, _ = fmt.Fprintf(w, `{"error":{"message":%q}}`, renderMessage)
		}))
		t.Cleanup(renderHost.Close)
		render, err := steps.NewRenderStep(nil, map[string]any{"address": renderHost.URL})
		require.NoError(t, err)
		srv := newMediaServer(t, nil, render)
		rec := httptest.NewRecorder()
		srv.httpServer.Handler.ServeHTTP(rec, newImageRequest(t.Context(), host.url))

		require.True(t, host.fetched.Load(), "image host reached")
		assert.Equal(t, http.StatusUnprocessableEntity, rec.Code, rec.Body.String())
		assert.Contains(t, rec.Body.String(), renderMessage)
	})

	t.Run("typed_statuses", func(t *testing.T) {
		for origin := 100; origin <= 599; origin++ {
			if origin == http.StatusOK {
				continue // A successful HTTP 200 does not produce an UpstreamError.
			}
			want := http.StatusBadGateway
			if origin == http.StatusNotFound {
				want = http.StatusUnprocessableEntity
			}
			err := fmt.Errorf("wrapped: %w", &pipeline.UpstreamError{Step: steps.ReplaceMediaURLsStepName, StatusCode: origin})
			got, _ := classifyPipelineError(err, mediaRequestID)
			assert.Equal(t, want, got, "origin HTTP %d", origin)
		}
	})

	t.Run("non_media_4xx", func(t *testing.T) {
		for _, step := range []string{steps.PrefillStepName, steps.RenderStepName} {
			for origin := http.StatusBadRequest; origin < http.StatusInternalServerError; origin++ {
				err := fmt.Errorf("wrapped: %w", &pipeline.UpstreamError{Step: step, StatusCode: origin})
				got, _ := classifyPipelineError(err, mediaRequestID)
				assert.Equal(t, origin, got, "%s origin HTTP %d", step, origin)
			}
		}
	})

	t.Run("sentinel_precedence", func(t *testing.T) {
		for _, tc := range []struct {
			sentinel error
			want     int
		}{
			{pipeline.ErrBadRequest, http.StatusBadRequest},
			{pipeline.ErrServiceUnavailable, http.StatusServiceUnavailable},
		} {
			err := fmt.Errorf("%w: %w", tc.sentinel, &pipeline.UpstreamError{
				Step: steps.ReplaceMediaURLsStepName, StatusCode: http.StatusServiceUnavailable,
			})
			got, _ := classifyPipelineError(err, mediaRequestID)
			assert.Equal(t, tc.want, got, "%v", tc.sentinel)
		}
	})
}
