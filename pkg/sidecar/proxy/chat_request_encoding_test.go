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
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/sidecar/constants"
)

func TestServer_ChatRequestEncoding(t *testing.T) {
	// Unusual spacing, so that a re-encoded body does not compare equal.
	const body = `{ "model" :"m",  "messages":[ {"role":"user","content":"hello"} ] ,"max_tokens":   16 }`
	const prefillBody = `{"model":"m","messages":[{"role":"user","content":"hello"}],"max_tokens":1,"max_completion_tokens":1,"stream":false,"cache_hit_threshold":0}`
	const sharedDecodeBody = `{"model":"m","messages":[{"role":"user","content":"hello"}],"max_tokens":16,"cache_hit_threshold":0}`

	var compressed bytes.Buffer
	zipper := gzip.NewWriter(&compressed)
	_, err := io.WriteString(zipper, body)
	require.NoError(t, err)
	require.NoError(t, zipper.Close())

	for _, tc := range []struct {
		name        string
		gzip        bool
		shared      bool
		completions bool
		chunked     bool
		grpc        bool
		slash       bool
	}{
		{name: "decode_only_plain"},
		{name: "decode_only_gzip", gzip: true},
		{name: "shared_storage_plain", shared: true},
		{name: "shared_storage_gzip", gzip: true, shared: true},
		{name: "decode_only_chunked_gzip", gzip: true, chunked: true},
		{name: "decode_only_trailing_slash_gzip", gzip: true, slash: true},
		{name: "non_chat_encoding_passthrough", completions: true},
		{name: "grpc_content_type_encoding_passthrough", grpc: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			type call struct {
				body     []byte
				err      error
				encoding string
				length   int64
				transfer []string
				trailer  http.Header
			}
			record := func() (*httptest.Server, <-chan call) {
				calls := make(chan call, 2)
				backend := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					raw, err := io.ReadAll(r.Body)
					select {
					case calls <- call{raw, err, r.Header.Get("Content-Encoding"), r.ContentLength, r.TransferEncoding, r.Trailer}:
					default:
					}
					w.Header().Set("Content-Type", "application/json")
					_, _ = io.WriteString(w, "{}")
				}))
				// The sidecar forwards gRPC content types over h2c.
				backend.Config.Protocols = new(http.Protocols)
				backend.Config.Protocols.SetHTTP1(true)
				backend.Config.Protocols.SetUnencryptedHTTP2(true)
				backend.Start()
				t.Cleanup(backend.Close)
				return backend, calls
			}
			decoder, decodeCalls := record()
			prefiller, prefillCalls := record()
			decodeURL, err := url.Parse(decoder.URL)
			require.NoError(t, err)

			proxy := NewProxy(Config{Port: "0", DecoderURL: decodeURL, KVConnector: constants.KVConnectorSharedStorage})
			proxy.allowlistValidator = &AllowlistValidator{}
			front := httptest.NewServer(proxy.createRoutes())
			t.Cleanup(front.Close)

			raw := []byte(body)
			path := reqcommon.PathChatCompletions
			var encoding string
			if tc.gzip {
				raw = compressed.Bytes()
				encoding = "gzip"
			}
			if tc.completions {
				path = reqcommon.PathCompletions
				raw = []byte(`{"model":"m","prompt":"hello"}`)
				encoding = "br"
			}
			contentType := "application/json"
			if tc.grpc {
				contentType = "application/grpc"
				raw = []byte("opaque frame")
				encoding = "br"
			}
			if tc.slash {
				path += "/"
			}
			var source io.Reader = bytes.NewReader(raw)
			if tc.chunked {
				// Hides the length so the client uploads with chunked framing.
				source = io.NopCloser(source)
			}
			r, err := http.NewRequestWithContext(t.Context(), http.MethodPost, front.URL+path, source)
			require.NoError(t, err)
			r.Header.Set("Content-Type", contentType)
			if tc.chunked {
				r.Trailer = http.Header{"X-Checksum": []string{"abc"}}
			}
			if encoding != "" {
				r.Header.Set(reqcommon.HeaderContentEncoding, encoding)
			}
			if tc.shared {
				r.Header.Set(routing.PrefillEndpointHeader, strings.TrimPrefix(prefiller.URL, "http://"))
			}

			response, err := front.Client().Do(r)
			require.NoError(t, err)
			defer response.Body.Close()
			responseBody, err := io.ReadAll(response.Body)
			require.NoError(t, err)
			require.Equal(t, http.StatusOK, response.StatusCode, "response=%s; decode calls=%d; prefill calls=%d", responseBody, len(decodeCalls), len(prefillCalls))

			check := func(calls <-chan call) call {
				t.Helper()
				require.Len(t, calls, 1)
				got := <-calls
				require.NoError(t, got.err)
				assert.Empty(t, got.encoding)
				assert.Equal(t, int64(len(got.body)), got.length)
				assert.Empty(t, got.transfer)
				assert.Empty(t, got.trailer)
				return got
			}
			switch {
			case tc.completions || tc.grpc:
				require.Len(t, decodeCalls, 1)
				got := <-decodeCalls
				require.NoError(t, got.err)
				assert.Equal(t, raw, got.body)
				assert.Equal(t, encoding, got.encoding)
				assert.Empty(t, prefillCalls)
			case tc.shared:
				assert.JSONEq(t, prefillBody, string(check(prefillCalls).body))
				assert.JSONEq(t, sharedDecodeBody, string(check(decodeCalls).body))
			default:
				assert.Empty(t, prefillCalls)
				assert.Equal(t, body, string(check(decodeCalls).body))
			}
		})
	}
}
