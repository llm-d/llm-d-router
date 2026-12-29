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
	"bytes"
	"compress/gzip"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/sidecar/constants"
)

func TestServer_RejectsInvalidChatRequestEncoding(t *testing.T) {
	var backendCalls atomic.Int32
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		backendCalls.Add(1)
		_, _ = io.WriteString(w, "{}")
	}))
	defer backend.Close()
	backendURL, err := url.Parse(backend.URL)
	require.NoError(t, err)
	proxy := NewProxy(Config{Port: "0", DecoderURL: backendURL, KVConnector: constants.KVConnectorSharedStorage})
	proxy.allowlistValidator = &AllowlistValidator{}
	route := proxy.createRoutes()

	compress := func(body string) []byte {
		var compressed bytes.Buffer
		writer := gzip.NewWriter(&compressed)
		_, err := io.WriteString(writer, body)
		require.NoError(t, err)
		require.NoError(t, writer.Close())
		return compressed.Bytes()
	}
	// No routing fields or NULs: the decode-only path normally forwards
	// these bytes without parsing them.
	invalidJSON := compress("not JSON")
	invalidUTF8 := compress(`{"model":"m","messages":[{"role":"user","content":"` + "\xff" + `"}]}`)
	oversize := strings.Repeat("0", reqcommon.DefaultMaxGzipRequestBodySize+1)
	var stored bytes.Buffer
	// Stored blocks make the wire body exceed the limit that the decoded body meets.
	writer, err := gzip.NewWriterLevel(&stored, gzip.NoCompression)
	require.NoError(t, err)
	_, err = io.WriteString(writer, oversize[1:])
	require.NoError(t, err)
	require.NoError(t, writer.Close())
	gzipCoding := []string{"gzip"}
	const (
		badCoding = "unsupported Content-Encoding"
		badGzip   = "invalid gzip request body"
		badJSON   = "invalid JSON"
		tooLarge  = "gzip request body exceeds size limit"
	)

	for _, tc := range []struct {
		name        string
		body        []byte
		codings     []string
		wantStatus  int
		wantMessage string
		unknownSize bool
		declaredBig bool
		prefill     bool
	}{
		{name: "decoded_oversize", body: compress(oversize), codings: gzipCoding, wantStatus: http.StatusRequestEntityTooLarge, wantMessage: tooLarge},
		{name: "wire_oversize", body: stored.Bytes(), codings: gzipCoding, wantStatus: http.StatusRequestEntityTooLarge, wantMessage: tooLarge, unknownSize: true},
		{name: "unsupported", codings: []string{"br"}, wantStatus: http.StatusUnsupportedMediaType, wantMessage: badCoding},
		{name: "stacked", codings: []string{"gzip, identity"}, wantStatus: http.StatusUnsupportedMediaType, wantMessage: badCoding},
		{name: "repeated", codings: []string{"gzip", "gzip"}, wantStatus: http.StatusUnsupportedMediaType, wantMessage: badCoding},
		{name: "declared_oversize", codings: gzipCoding, wantStatus: http.StatusRequestEntityTooLarge, wantMessage: tooLarge, declaredBig: true},
		{name: "malformed", body: []byte("not compressed"), codings: gzipCoding, wantStatus: http.StatusBadRequest, wantMessage: badGzip},
		{name: "truncated_prefill", body: invalidJSON[:len(invalidJSON)-1], codings: gzipCoding, wantStatus: http.StatusBadRequest, wantMessage: badGzip, prefill: true},
		{name: "invalid_json", body: invalidJSON, codings: gzipCoding, wantStatus: http.StatusBadRequest, wantMessage: badJSON},
		{name: "invalid_utf8", body: invalidUTF8, codings: gzipCoding, wantStatus: http.StatusBadRequest, wantMessage: badJSON},
	} {
		t.Run(tc.name, func(t *testing.T) {
			backendCalls.Store(0)
			r := httptest.NewRequestWithContext(t.Context(), http.MethodPost, reqcommon.PathChatCompletions, bytes.NewReader(tc.body))
			if tc.unknownSize {
				r.ContentLength = -1
			}
			for _, coding := range tc.codings {
				r.Header.Add(reqcommon.HeaderContentEncoding, coding)
			}
			if tc.declaredBig {
				r.ContentLength = reqcommon.DefaultMaxGzipRequestBodySize + 1
			}
			if tc.prefill {
				r.Header.Set(routing.PrefillEndpointHeader, backendURL.Host)
			}
			response := httptest.NewRecorder()
			route.ServeHTTP(response, r)

			require.Equal(t, tc.wantStatus, response.Code, response.Body.String())
			var envelope reqcommon.OpenAIErrorResponse
			require.NoError(t, json.Unmarshal(response.Body.Bytes(), &envelope))
			require.Equal(t, tc.wantStatus, envelope.Error.Code)
			require.Equal(t, tc.wantMessage, envelope.Error.Message)
			require.Zero(t, backendCalls.Load())
		})
	}

	t.Run("canceled", func(t *testing.T) {
		backendCalls.Store(0)
		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		r := httptest.NewRequestWithContext(ctx, http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader("{}"))
		r.Header.Set(reqcommon.HeaderContentEncoding, "gzip")
		r.Header.Set(routing.PrefillEndpointHeader, backendURL.Host)
		response := httptest.NewRecorder()
		route.ServeHTTP(response, r)
		require.Empty(t, response.Body.String())
		require.Zero(t, backendCalls.Load())
	})
}

func TestServer_DecodedChatRequestDropsWireFraming(t *testing.T) {
	var compressed bytes.Buffer
	writer := gzip.NewWriter(&compressed)
	_, err := io.WriteString(writer, "{}")
	require.NoError(t, err)
	require.NoError(t, writer.Close())

	r := httptest.NewRequestWithContext(t.Context(), http.MethodPost, reqcommon.PathChatCompletions, &compressed)
	r.Header.Set(reqcommon.HeaderContentEncoding, "gzip")
	for _, name := range []string{"Content-Length", "Transfer-Encoding", "Trailer"} {
		r.Header.Set(name, "stale")
	}
	r.TransferEncoding = []string{"chunked"}
	r.Trailer = http.Header{"X-Checksum": nil}

	require.True(t, decodeChatRequestBody(httptest.NewRecorder(), r))
	require.Empty(t, r.Header)
	require.Empty(t, r.TransferEncoding)
	require.Empty(t, r.Trailer)
	require.EqualValues(t, 2, r.ContentLength)
}

func TestServer_LegacyEncoderHeaderGetsDecodedBody(t *testing.T) {
	const body = `{"model":"m","messages":[]}`
	var compressed bytes.Buffer
	writer := gzip.NewWriter(&compressed)
	_, err := io.WriteString(writer, body)
	require.NoError(t, err)
	require.NoError(t, writer.Close())

	s := NewProxy(Config{})
	s.allowlistValidator = &AllowlistValidator{}
	var got []byte
	s.handleECConnector = func(_ http.ResponseWriter, r *http.Request, _ string, _ []string, _ p2pRouting, _ reqcommon.APIType) {
		got, err = io.ReadAll(r.Body)
		require.NoError(t, err)
	}
	r := httptest.NewRequestWithContext(t.Context(), http.MethodPost, reqcommon.PathChatCompletions, &compressed)
	r.Header.Set(reqcommon.HeaderContentEncoding, "gzip")
	r.Header.Set(routing.DataParallelEndpointHeader, "missing:8000")
	r.Header.Set(routing.LegacyEncoderEndpointsHeader, "encoder:8000")

	s.disaggregatedPrefillHandler(reqcommon.APITypeChatCompletions)(httptest.NewRecorder(), r)

	require.Equal(t, body, string(got))
}
