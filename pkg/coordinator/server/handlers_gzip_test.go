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
	"bufio"
	"bytes"
	"compress/gzip"
	"context"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	promtestutil "github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

const gzipChatJSON = `{"model":"m","messages":[{"role":"user","content":"hello"}]}`

func gzipChatBody(t *testing.T, raw []byte, level, extra int) []byte {
	t.Helper()
	var compressed bytes.Buffer
	zw, err := gzip.NewWriterLevel(&compressed, level)
	require.NoError(t, err)
	if extra > 0 {
		zw.Extra = make([]byte, extra)
	}
	_, err = zw.Write(raw)
	require.NoError(t, err)
	require.NoError(t, zw.Close())
	return compressed.Bytes()
}

func TestHandleInference_ChatRequestEncoding(t *testing.T) {
	const raw = gzipChatJSON
	compressed := gzipChatBody(t, []byte(raw), gzip.DefaultCompression, 0)
	members := append(gzipChatBody(t, []byte(raw[:10]), gzip.DefaultCompression, 0),
		gzipChatBody(t, []byte(raw[10:]), gzip.DefaultCompression, 0)...)

	for _, tc := range []struct {
		name     string
		encoding string
		body     []byte
		gzip     bool
	}{
		{name: "plain", body: []byte(raw)},
		{name: "empty", body: []byte(raw)},
		{name: "identity", encoding: " IDENTITY\t", body: []byte(raw)},
		{name: "gzip", encoding: "gzip", body: compressed, gzip: true},
		{name: "padded_mixed_case", encoding: " GziP\t", body: compressed, gzip: true},
		{name: "concatenated", encoding: "gzip", body: members, gzip: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			reg := newMetricsRegistry(t)
			srv, step := newGzipChatServer(t)

			req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, bytes.NewReader(tc.body))
			req.Header.Set("Content-Type", "application/json")
			if tc.name != "plain" {
				req.Header.Set("Content-Encoding", tc.encoding)
			}
			req.Header.Set("Content-Length", strconv.Itoa(len(tc.body)))
			rec := httptest.NewRecorder()
			srv.httpServer.Handler.ServeHTTP(rec, req)

			require.Equal(t, http.StatusOK, rec.Code, "pipeline entered=%t, response=%s", step.captured != nil, rec.Body)
			require.NotNil(t, step.captured)
			require.Equal(t, "m", step.captured.Model)
			require.Equal(t, raw, string(step.captured.OriginalBody))
			if tc.gzip {
				require.NotContains(t, step.captured.ForwardedHeaders(), "content-encoding")
				require.Empty(t, step.captured.OriginalHeaders.Values("Content-Encoding"))
				require.Empty(t, step.captured.OriginalHeaders.Values("Content-Length"))
			}
			require.Equal(t, float64(len(raw)), histogramSum(t, reg, "llm_d_coordinator_request_size_bytes", map[string]string{"model_name": "m"}))
		})
	}
}

func newGzipChatServer(t *testing.T) (*Server, *capturingStep) {
	t.Helper()
	step := &capturingStep{}
	srv, err := New(config.ServerConfig{MaxRequestBodySize: 1}, pipeline.New([]pipeline.Step{step}), gateway.NewWithTransport(nil, stubGatewayURL))
	require.NoError(t, err)
	return srv, step
}

func TestHandleInference_RejectsChatRequestEncoding(t *testing.T) {
	raw := []byte(gzipChatJSON)
	compressed := gzipChatBody(t, raw, gzip.DefaultCompression, 0)
	badCRC := bytes.Clone(compressed)
	badCRC[len(badCRC)-8] ^= 1
	reservedFirst := bytes.Clone(compressed)
	reservedFirst[3] |= 0x20
	first := gzipChatBody(t, raw[:10], gzip.DefaultCompression, 0)
	second := gzipChatBody(t, raw[10:], gzip.DefaultCompression, 0)
	second[3] |= 0x80
	reservedSecond := slices.Concat(first, second)
	for _, tc := range []struct {
		name     string
		encoding []string
		body     []byte
		status   int
		message  string
		size     int
	}{
		{"unsupported", []string{"br"}, raw, http.StatusUnsupportedMediaType, "unsupported content encoding", 0},
		{"coding_list", []string{"gzip, identity"}, compressed, http.StatusUnsupportedMediaType, "unsupported content encoding", 0},
		{"duplicate_fields", []string{"gzip", "gzip"}, compressed, http.StatusUnsupportedMediaType, "unsupported content encoding", 0},
		{"reserved_flags_first_member", []string{"gzip"}, reservedFirst, http.StatusBadRequest, "invalid gzip body", len(reservedFirst)},
		{"reserved_flags_second_member", []string{"gzip"}, reservedSecond, http.StatusBadRequest, "invalid gzip body", len(reservedSecond)},
		{"truncated", []string{"gzip"}, compressed[:len(compressed)-1], http.StatusBadRequest, "invalid gzip body", len(compressed) - 1},
		{"bad_checksum", []string{"gzip"}, badCRC, http.StatusBadRequest, "invalid gzip body", len(badCRC)},
		{"trailing_junk", []string{"gzip"}, append(bytes.Clone(compressed), 0), http.StatusBadRequest, "invalid gzip body", len(compressed) + 1},
		{"invalid_json", []string{"gzip"}, gzipChatBody(t, []byte("not JSON"), gzip.DefaultCompression, 0), http.StatusBadRequest, "invalid JSON body", len("not JSON")},
	} {
		t.Run(tc.name, func(t *testing.T) {
			reg := newMetricsRegistry(t)
			srv, step := newGzipChatServer(t)
			req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, bytes.NewReader(tc.body))
			for _, coding := range tc.encoding {
				req.Header.Add("Content-Encoding", coding)
			}
			rec := httptest.NewRecorder()
			srv.httpServer.Handler.ServeHTTP(rec, req)
			require.Equal(t, tc.status, rec.Code, rec.Body.String())
			require.Contains(t, rec.Body.String(), tc.message)
			require.Nil(t, step.captured)
			require.EqualValues(t, tc.size, histogramSum(t, reg, "llm_d_coordinator_request_size_bytes", map[string]string{"model_name": coordmetrics.ModelUnknown}))
		})
	}
}

type gzipCountingReader struct {
	r    io.Reader
	read int
}

func (r *gzipCountingReader) Read(p []byte) (int, error) {
	n, err := r.r.Read(p)
	r.read += n
	return n, err
}

func TestHandleInference_ChatGzipLimits(t *testing.T) {
	const limit = config.BytesPerMB
	atDecodedLimit := []byte(gzipChatJSON + strings.Repeat(" ", limit-len(gzipChatJSON)))
	decodedOver := append(gzipChatBody(t, atDecodedLimit, gzip.DefaultCompression, 0),
		gzipChatBody(t, []byte(" "), gzip.DefaultCompression, 0)...)

	// A gzip extra field pads the wire length without changing the decoded length.
	belowWireLimit := atDecodedLimit[:limit-1024]
	baseWire := gzipChatBody(t, belowWireLimit, gzip.NoCompression, 0)
	extra := limit - len(baseWire) - 2 // Two bytes encode the extra field length.
	require.Positive(t, extra)
	atWireLimit := gzipChatBody(t, belowWireLimit, gzip.NoCompression, extra)
	overWireLimit := gzipChatBody(t, belowWireLimit, gzip.NoCompression, extra+1)
	require.Len(t, atWireLimit, limit)
	require.Len(t, overWireLimit, limit+1)
	for _, tc := range []struct {
		name          string
		wire, decoded []byte
		length        int64
		status, read  int
	}{
		{"decoded_exactly_at_cap", gzipChatBody(t, atDecodedLimit, gzip.DefaultCompression, 0), atDecodedLimit, -1, http.StatusOK, -1},
		{"combined_members_one_over_decoded_cap", decodedOver, nil, int64(len(decodedOver)), http.StatusRequestEntityTooLarge, -1},
		{"wire_exactly_at_cap", atWireLimit, belowWireLimit, limit, http.StatusOK, limit},
		{"wire_exactly_at_cap_unknown_length", atWireLimit, belowWireLimit, -1, http.StatusOK, limit},
		{"declared_wire_one_over_cap", overWireLimit, nil, limit + 1, http.StatusRequestEntityTooLarge, 0},
		{"observed_wire_one_over_cap", overWireLimit, nil, -1, http.StatusRequestEntityTooLarge, limit + 1},
		{"unknown_length_read_is_bounded", append(bytes.Clone(overWireLimit), make([]byte, limit)...), nil, -1, http.StatusRequestEntityTooLarge, limit + 1},
		{"invalid_gzip_over_wire_cap", make([]byte, limit+2), nil, -1, http.StatusRequestEntityTooLarge, limit + 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			reg := newMetricsRegistry(t)
			srv, step := newGzipChatServer(t)
			reader := &gzipCountingReader{r: bytes.NewReader(tc.wire)}
			req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, reader)
			req.ContentLength = tc.length
			req.Header.Set("Content-Encoding", "gzip")
			rec := httptest.NewRecorder()
			srv.httpServer.Handler.ServeHTTP(rec, req)
			require.Equal(t, tc.status, rec.Code, rec.Body.String())
			if tc.read >= 0 {
				require.Equal(t, tc.read, reader.read)
			}
			if tc.decoded == nil {
				require.EqualValues(t, limit+1, histogramSum(t, reg, "llm_d_coordinator_request_size_bytes", map[string]string{"model_name": coordmetrics.ModelUnknown}))
				require.Nil(t, step.captured)
				return
			}
			require.NotNil(t, step.captured)
			require.True(t, bytes.Equal(tc.decoded, step.captured.OriginalBody), "decoded body differs")
		})
	}
}

type cancelingGzipReader struct {
	cancel context.CancelFunc
}

func (r cancelingGzipReader) Read([]byte) (int, error) {
	r.cancel()
	return 0, context.Canceled
}

func TestHandleInference_CanceledChatGzipDoesNotDispatch(t *testing.T) {
	compressed := gzipChatBody(t, []byte(gzipChatJSON), gzip.DefaultCompression, 0)
	prefix := compressed[:len(compressed)/2]
	for _, tc := range []struct {
		name      string
		wantBytes int
	}{
		{"already_canceled", 0},
		{"canceled_during_read", len(prefix)},
		{"transport_read_error", len(prefix)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			reg := newMetricsRegistry(t)
			srv, step := newGzipChatServer(t)
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			var source io.Reader = &erroringReader{prefix: prefix}
			switch tc.name {
			case "already_canceled":
				cancel()
			case "canceled_during_read":
				source = io.MultiReader(bytes.NewReader(prefix), cancelingGzipReader{cancel: cancel})
			}
			reader := &gzipCountingReader{r: source}
			req := httptest.NewRequestWithContext(ctx, http.MethodPost, reqcommon.PathChatCompletions, reader)
			req.Header.Set("Content-Encoding", "gzip")
			req.Header.Set(reqcommon.RequestIDHeaderKey, "req-1")
			rec := httptest.NewRecorder()
			srv.httpServer.Handler.ServeHTTP(rec, req)

			require.Equal(t, tc.wantBytes, reader.read)
			require.Nil(t, step.captured)
			require.EqualValues(t, tc.wantBytes, histogramSum(t, reg, "llm_d_coordinator_request_size_bytes", map[string]string{"model_name": coordmetrics.ModelUnknown}))
			require.Equal(t, http.StatusBadRequest, rec.Code, rec.Body.String())
			require.JSONEq(t, `{"error":{"message":"failed to read request body (request_id: req-1)","type":"invalid_request_error","code":400}}`, rec.Body.String())
			labels := map[string]string{"model_name": coordmetrics.ModelUnknown, "error_code": coordmetrics.ErrorCodeBadRequest}
			require.Equal(t, 1.0, promtestutil.ToFloat64(mustCounter(t, reg, "llm_d_coordinator_request_error_total", labels)))
		})
	}
}

func TestHandleInference_InterruptedChatGzipUpload(t *testing.T) {
	for _, tc := range []struct {
		name        string
		readTimeout time.Duration
		closeWrite  bool
	}{
		{name: "half_closed", closeWrite: true},
		{name: "stalled_past_read_timeout", readTimeout: 500 * time.Millisecond},
	} {
		t.Run(tc.name, func(t *testing.T) {
			reg := newMetricsRegistry(t)
			srv, step := newGzipChatServer(t)
			httpSrv := httptest.NewUnstartedServer(srv.httpServer.Handler)
			httpSrv.Config.ReadTimeout = tc.readTimeout
			httpSrv.Start()
			defer httpSrv.Close()

			addr, err := net.ResolveTCPAddr("tcp", httpSrv.Listener.Addr().String())
			require.NoError(t, err)
			conn, err := net.DialTCP("tcp", nil, addr)
			require.NoError(t, err)
			defer conn.Close()
			require.NoError(t, conn.SetDeadline(time.Now().Add(5*time.Second)))

			compressed := gzipChatBody(t, []byte(gzipChatJSON), gzip.DefaultCompression, 0)
			_, err = fmt.Fprintf(conn, "POST %s HTTP/1.1\r\nHost: %s\r\nContent-Encoding: gzip\r\nContent-Length: %d\r\nConnection: close\r\n\r\n",
				reqcommon.PathChatCompletions, addr, len(compressed))
			require.NoError(t, err)
			_, err = conn.Write(compressed[:len(compressed)/2])
			require.NoError(t, err)
			if tc.closeWrite {
				require.NoError(t, conn.CloseWrite())
			}

			resp, err := http.ReadResponse(bufio.NewReader(conn), nil)
			require.NoError(t, err)
			defer resp.Body.Close()
			body, err := io.ReadAll(resp.Body)
			require.NoError(t, err)
			require.Equal(t, http.StatusBadRequest, resp.StatusCode, string(body))
			require.Contains(t, string(body), reqcommon.ReadRequestBodyErrorMessage)
			require.Nil(t, step.captured)
			labels := map[string]string{"model_name": coordmetrics.ModelUnknown, "error_code": coordmetrics.ErrorCodeBadRequest}
			require.Equal(t, 1.0, promtestutil.ToFloat64(mustCounter(t, reg, "llm_d_coordinator_request_error_total", labels)))
		})
	}
}

func TestHandleInference_NonChatKeepsExistingEncodingBehavior(t *testing.T) {
	srv, step := newGzipChatServer(t)
	const raw = `{"model":"m","prompt":"hello"}`
	req := httptest.NewRequest(http.MethodPost, reqcommon.PathCompletions, strings.NewReader(raw))
	req.Header.Set("Content-Encoding", "br")
	rec := httptest.NewRecorder()
	srv.httpServer.Handler.ServeHTTP(rec, req)
	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
	require.NotNil(t, step.captured)
	require.Equal(t, raw, string(step.captured.OriginalBody))
	require.Equal(t, "br", step.captured.OriginalHeaders.Get("Content-Encoding"))
}

func TestHandleInference_ChatGzipLoopbackReplaysDecodedBody(t *testing.T) {
	step := &capturingStep{}
	var forwarded *http.Request
	rt := loopbackRoundTripFunc(func(r *http.Request) (*http.Response, error) {
		forwarded = r
		return &http.Response{StatusCode: http.StatusCreated, Header: make(http.Header), Body: http.NoBody, Request: r}, nil
	})
	srv, err := New(loopbackConfig("127.0.0.1:8080"), pipeline.New([]pipeline.Step{step}),
		gateway.NewWithTransport(nil, stubGatewayURL), WithWorkerProtocol(config.WorkerProtocolGRPC), WithFrontendTransport(rt))
	require.NoError(t, err)
	compressed := gzipChatBody(t, []byte(gzipChatJSON), gzip.DefaultCompression, 0)
	for _, tc := range []struct {
		name   string
		wire   []byte
		status int
	}{
		{"accepted", compressed, http.StatusCreated},
		{"rejected", compressed[:len(compressed)-1], http.StatusBadRequest},
	} {
		t.Run(tc.name, func(t *testing.T) {
			forwarded = nil
			req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, bytes.NewReader(tc.wire))
			req.Header.Set("Content-Encoding", "gzip")
			req.Header.Set("Content-Length", strconv.Itoa(len(tc.wire)))
			rec := httptest.NewRecorder()
			srv.httpServer.Handler.ServeHTTP(rec, req)
			require.Equal(t, tc.status, rec.Code, rec.Body.String())
			require.Nil(t, step.captured)
			if tc.status != http.StatusCreated {
				require.Nil(t, forwarded)
				return
			}
			require.NotNil(t, forwarded)
			require.Empty(t, forwarded.Header.Values("Content-Encoding"))
			require.Empty(t, forwarded.Header.Values("Content-Length"))
			require.EqualValues(t, len(gzipChatJSON), forwarded.ContentLength)
			require.Empty(t, forwarded.TransferEncoding)
			got, err := io.ReadAll(forwarded.Body)
			require.NoError(t, err)
			require.NoError(t, forwarded.Body.Close())
			require.Equal(t, gzipChatJSON, string(got))
			require.NotNil(t, forwarded.GetBody)
			replay, err := forwarded.GetBody()
			require.NoError(t, err)
			got, err = io.ReadAll(replay)
			require.NoError(t, err)
			require.NoError(t, replay.Close())
			require.Equal(t, gzipChatJSON, string(got))
		})
	}
}
