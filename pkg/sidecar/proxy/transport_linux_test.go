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

package proxy

import (
	"crypto/tls"
	"net"
	"net/http"
	"net/http/httptest"
	"net/http/httptrace"
	"net/url"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpctest"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/common/sockopt"
	"github.com/llm-d/llm-d-router/pkg/coordinator/common/sockopt/sockopttest"
	"github.com/llm-d/llm-d-router/pkg/sidecar/constants"
)

func TestUpstreamTCPUserTimeout(t *testing.T) {
	ok := http.HandlerFunc(func(http.ResponseWriter, *http.Request) {})
	plain := httptest.NewServer(ok)
	t.Cleanup(plain.Close)
	// NewH2CServer also accepts HTTP/1.
	h2c := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.ProtoMajor != 2 {
			w.WriteHeader(http.StatusHTTPVersionNotSupported)
		}
	}))
	secure := httptest.NewTLSServer(ok)
	t.Cleanup(secure.Close)

	protocols := []struct {
		name        string
		url         string
		contentType string // a gRPC content type selects h2c
	}{
		{name: "http1", url: plain.URL, contentType: "application/json"},
		{name: "h2c", url: h2c.URL, contentType: grpcframe.MediaType},
		{name: "tls", url: secure.URL, contentType: "application/json"},
	}
	for _, tt := range protocols {
		upstream, err := url.Parse(tt.url)
		require.NoError(t, err)
		useTLS := upstream.Scheme == schemeHTTPS
		s := NewProxy(Config{
			DecoderURL:                     upstream,
			ECConnector:                    constants.ECExampleConnector,
			UseTLSForPrefiller:             useTLS,
			UseTLSForEncoder:               useTLS,
			InsecureSkipVerifyForPrefiller: true,
			InsecureSkipVerifyForEncoder:   true,
			InsecureSkipVerifyForDecoder:   true,
		})
		prefiller, err := s.prefillerProxyHandler(upstream.Host)
		require.NoError(t, err)
		encoder, err := s.encoderProxyHandler(upstream.Host)
		require.NoError(t, err)

		roles := []struct {
			name    string
			handler http.Handler
			want    time.Duration
		}{
			{name: "prefill", handler: prefiller, want: sockopt.UserTimeout},
			{name: "encoder", handler: encoder, want: sockopt.UserTimeout},
			{name: "decoder", handler: s.createRoutes(), want: 0},
		}
		for _, role := range roles {
			t.Run(role.name+"_"+tt.name, func(t *testing.T) {
				var conn net.Conn
				ctx := httptrace.WithClientTrace(t.Context(), &httptrace.ClientTrace{
					GotConn: func(info httptrace.GotConnInfo) { conn = info.Conn },
				})
				req := httptest.NewRequestWithContext(ctx, http.MethodPost, "/", http.NoBody)
				req.Header.Set(reqcommon.HeaderContentType, tt.contentType)
				rec := httptest.NewRecorder()

				role.handler.ServeHTTP(rec, req)
				require.Equal(t, http.StatusOK, rec.Code)

				if tlsConn, isTLS := conn.(*tls.Conn); isTLS {
					conn = tlsConn.NetConn()
				}
				assert.Equal(t, role.want, sockopttest.UserTimeout(t, conn))
			})
		}
	}
}
