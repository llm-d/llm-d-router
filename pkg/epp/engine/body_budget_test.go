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

package engine

import (
	"bytes"
	"compress/gzip"
	"compress/zlib"
	"io"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/util/sets"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
)

func TestEngine_CheckRequestBodyHeaderLimits(t *testing.T) {
	t.Parallel()

	t.Run("nil_and_unlimited_engine", func(t *testing.T) {
		t.Parallel()
		var nilEng *Engine
		require.NoError(t, nilEng.CheckRequestBodyHeaderLimits(map[string]string{"content-length": "999999"}))
		unlimited := NewWithDependencies(Dependencies{})
		require.NoError(t, unlimited.CheckRequestBodyHeaderLimits(map[string]string{"content-length": "999999"}))
	})

	t.Run("per_request_limit", func(t *testing.T) {
		t.Parallel()
		eng := NewWithDependencies(Dependencies{Config: Config{MaxRequestBodySize: 100}})
		require.NoError(t, eng.CheckRequestBodyHeaderLimits(map[string]string{"content-length": "0"}))
		require.NoError(t, eng.CheckRequestBodyHeaderLimits(map[string]string{"content-length": "100"}))
		require.NoError(t, eng.CheckRequestBodyHeaderLimits(map[string]string{"content-length": "not-a-number"}))

		err := eng.CheckRequestBodyHeaderLimits(map[string]string{"content-length": " 101 "})
		var epErr errcommon.Error
		require.ErrorAs(t, err, &epErr)
		assert.Equal(t, errcommon.PayloadTooLarge, epErr.Code)
		assert.Equal(t, "request body exceeds the 100-byte limit", epErr.Msg)
	})

	t.Run("shared_budget_limits", func(t *testing.T) {
		t.Parallel()
		eng := NewWithDependencies(Dependencies{Config: Config{
			MaxRequestBodySize:     500,
			RequestBodyMemoryLimit: 1000,
		}})
		require.True(t, eng.RequestBodyBudget().TryReserve(600))
		defer eng.RequestBodyBudget().Release(600)

		require.NoError(t, eng.CheckRequestBodyHeaderLimits(map[string]string{"content-length": "400"}))

		err := eng.CheckRequestBodyHeaderLimits(map[string]string{"content-length": "401"})
		var epErr errcommon.Error
		require.ErrorAs(t, err, &epErr)
		assert.Equal(t, errcommon.ResourceExhausted, epErr.Code)

		require.True(t, eng.RequestBodyBudget().TryReserve(400))
		defer eng.RequestBodyBudget().Release(400)

		// Content-Length: 0 passes even when the budget is full.
		require.NoError(t, eng.CheckRequestBodyHeaderLimits(map[string]string{"content-length": "0"}))

		// Missing or unparsable Content-Length rejects when the budget is full.
		err = eng.CheckRequestBodyHeaderLimits(map[string]string{})
		require.ErrorAs(t, err, &epErr)
		assert.Equal(t, errcommon.ResourceExhausted, epErr.Code)
	})
}

func TestEngine_ReserveRequestBodyChunk(t *testing.T) {
	t.Parallel()

	var nilEng *Engine
	added, err := nilEng.ReserveRequestBodyChunk(0, 64)
	require.NoError(t, err)
	assert.Zero(t, added)

	eng := NewWithDependencies(Dependencies{Config: Config{
		MaxRequestBodySize:     100,
		RequestBodyMemoryLimit: 150,
	}})

	added, err = eng.ReserveRequestBodyChunk(0, 0)
	require.NoError(t, err)
	assert.Zero(t, added)

	added, err = eng.ReserveRequestBodyChunk(0, 60)
	require.NoError(t, err)
	assert.EqualValues(t, 60, added)
	assert.EqualValues(t, 60, eng.RequestBodyBudget().UsedBytes())

	// Exceeding the per-request limit fails without charging the shared budget.
	added, err = eng.ReserveRequestBodyChunk(60, 41)
	var epErr errcommon.Error
	require.ErrorAs(t, err, &epErr)
	assert.Equal(t, errcommon.PayloadTooLarge, epErr.Code)
	assert.Equal(t, "request body exceeds the 100-byte limit", epErr.Msg)
	assert.Zero(t, added)
	assert.EqualValues(t, 60, eng.RequestBodyBudget().UsedBytes())

	// Exhaust the remaining budget with another stream and check budget rejection.
	require.True(t, eng.RequestBodyBudget().TryReserve(70))
	added, err = eng.ReserveRequestBodyChunk(60, 30)
	require.ErrorAs(t, err, &epErr)
	assert.Equal(t, errcommon.ResourceExhausted, epErr.Code)
	assert.Zero(t, added)
	assert.EqualValues(t, 130, eng.RequestBodyBudget().UsedBytes())

	eng.RequestBodyBudget().Release(130)
	assert.Zero(t, eng.RequestBodyBudget().UsedBytes())
}

func TestRequestBodyReservation(t *testing.T) {
	t.Parallel()

	budget := NewRequestBodyBudget(128)
	require.NotNil(t, budget)
	require.True(t, budget.TryReserve(0))
	require.True(t, budget.TryReserve(64))

	res := budget.NewReservation(64)
	releaseExtra := res.Retain()
	res.Release()
	assert.EqualValues(t, 64, budget.UsedBytes())

	// Retained release closures are idempotent.
	releaseExtra()
	releaseExtra()
	assert.Zero(t, budget.UsedBytes())

	// Retaining after zero returns a safe no-op.
	noopRelease := res.Retain()
	noopRelease()
	assert.Zero(t, budget.UsedBytes())
}

func encodeBody(t *testing.T, w io.WriteCloser, buf *bytes.Buffer, body string) []byte {
	t.Helper()
	_, err := io.WriteString(w, body)
	require.NoError(t, err)
	require.NoError(t, w.Close())
	return buf.Bytes()
}

func gzipBody(t *testing.T, body string) []byte {
	t.Helper()
	var buf bytes.Buffer
	return encodeBody(t, gzip.NewWriter(&buf), &buf, body)
}

func deflateBody(t *testing.T, body string) []byte {
	t.Helper()
	var buf bytes.Buffer
	return encodeBody(t, zlib.NewWriter(&buf), &buf, body)
}

// newDecodeSession returns an engine with cfg and a session of it that received
// the headers of a request for path with the given Content-Encoding.
func newDecodeSession(t *testing.T, cfg Config, path, coding string, duplicates sets.Set[string]) (*Engine, *Session) {
	t.Helper()
	eng := NewWithDependencies(Dependencies{Config: cfg, ParserRegistry: grpcSessionRegistry(t)})
	sess := eng.NewSession(t.Context())
	headers := map[string]string{":method": "POST", ":path": path}
	if coding != "" {
		headers[reqcommon.HeaderContentEncoding] = coding
	}
	if strings.HasPrefix(path, "/vllm.") {
		headers[reqcommon.HeaderContentType] = "application/grpc"
	}
	_, err := sess.OnRequestHeaders(t.Context(), RequestHeadersInput{Headers: headers, Duplicates: duplicates, HasBody: true})
	require.NoError(t, err)
	t.Cleanup(func() { sess.Close(t.Context()) })
	return eng, sess
}

func TestEngine_DecodeRequestBody(t *testing.T) {
	t.Parallel()
	// Longer than one decode chunk, so the reservation is the sum of several.
	plain := `{"model":"m","messages":[{"role":"user","content":"` + strings.Repeat("a", 3*decodeChunkBytes) + `"}]}`
	tests := []struct {
		name   string
		path   string
		coding string
		body   []byte
	}{
		{name: "gzip", path: reqcommon.PathMessages, coding: "gzip", body: gzipBody(t, plain)},
		{name: "deflate", path: reqcommon.PathMessages, coding: "deflate", body: deflateBody(t, plain)},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			eng, sess := newDecodeSession(t, Config{MaxRequestBodySize: len(plain), RequestBodyMemoryLimit: 1 << 20}, tt.path, tt.coding, nil)

			decoded, reserved, err := eng.DecodeRequestBody(sess, tt.body)

			require.NoError(t, err)
			assert.Equal(t, plain, string(decoded))
			assert.Equal(t, int64(len(plain)), reserved)
			assert.Equal(t, int64(len(plain)), eng.RequestBodyBudget().UsedBytes())
			assert.NotContains(t, sess.Request.Headers, reqcommon.HeaderContentEncoding)
		})
	}
}

func TestEngine_DecodeRequestBody_LeavesBody(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name   string
		path   string
		coding string
	}{
		{name: "no_coding", path: reqcommon.PathMessages},
		{name: "identity", path: reqcommon.PathMessages, coding: "identity"},
		{name: "passthrough_parser", path: "/v1/score", coding: "gzip"},
		{name: "passthrough_parser_with_unsupported_coding", path: "/v1/score", coding: "br"},
		{name: "grpc", path: "/vllm.Inference/Generate", coding: "gzip"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			eng, sess := newDecodeSession(t, Config{RequestBodyMemoryLimit: 1 << 20}, tt.path, tt.coding, nil)

			decoded, reserved, err := eng.DecodeRequestBody(sess, gzipBody(t, "{}"))

			require.NoError(t, err)
			assert.Nil(t, decoded)
			assert.Zero(t, reserved)
			assert.Equal(t, tt.coding, sess.Request.Headers[reqcommon.HeaderContentEncoding])
		})
	}
}

func TestEngine_DecodeRequestBody_Rejects(t *testing.T) {
	t.Parallel()
	const limit = 2 * decodeChunkBytes
	bomb := gzipBody(t, strings.Repeat("a", 1<<20))
	require.Less(t, len(bomb), limit, "the compressed body must fit the limit")
	valid := gzipBody(t, "{}")
	tests := []struct {
		name       string
		cfg        Config
		coding     string
		duplicates sets.Set[string]
		body       []byte
		wantCode   string
		wantMsg    string
	}{
		{name: "unsupported_coding", coding: "br", body: valid, wantCode: errcommon.UnsupportedMediaType, wantMsg: "unsupported Content-Encoding, supported codings are gzip, deflate"},
		{name: "stacked_codings", coding: "gzip, gzip", body: valid, wantCode: errcommon.UnsupportedMediaType, wantMsg: "unsupported Content-Encoding, supported codings are gzip, deflate"},
		{name: "repeated_header", coding: "identity", duplicates: sets.New(reqcommon.HeaderContentEncoding), body: valid, wantCode: errcommon.UnsupportedMediaType, wantMsg: "unsupported Content-Encoding, supported codings are gzip, deflate"},
		{name: "plain_body_named_gzip", coding: "gzip", body: []byte("{}"), wantCode: errcommon.BadRequest, wantMsg: "invalid gzip request body: unexpected EOF"},
		{name: "truncated_body", coding: "gzip", body: bomb[:len(bomb)-1], wantCode: errcommon.BadRequest, wantMsg: "invalid gzip request body: unexpected EOF"},
		{name: "empty_body", coding: "deflate", wantCode: errcommon.BadRequest, wantMsg: "invalid deflate request body: unexpected EOF"},
		{name: "decoded_body_over_size_limit", cfg: Config{MaxRequestBodySize: limit}, coding: "gzip", body: bomb, wantCode: errcommon.PayloadTooLarge, wantMsg: "request body exceeds the 65536-byte limit"},
		{name: "decoded_body_over_shared_budget", cfg: Config{RequestBodyMemoryLimit: limit}, coding: "gzip", body: bomb, wantCode: errcommon.ResourceExhausted, wantMsg: "EPP request body memory budget exhausted"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			if tt.cfg.RequestBodyMemoryLimit == 0 {
				tt.cfg.RequestBodyMemoryLimit = 4 << 20
			}
			eng, sess := newDecodeSession(t, tt.cfg, reqcommon.PathMessages, tt.coding, tt.duplicates)

			decoded, reserved, err := eng.DecodeRequestBody(sess, tt.body)

			var epErr errcommon.Error
			require.ErrorAs(t, err, &epErr)
			assert.Equal(t, tt.wantCode, epErr.Code)
			assert.Equal(t, tt.wantMsg, epErr.Msg)
			assert.Nil(t, decoded)
			assert.Zero(t, reserved)
			assert.Zero(t, eng.RequestBodyBudget().UsedBytes())
		})
	}
}
