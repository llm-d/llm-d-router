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
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/sidecar/constants"
)

const (
	keepaliveTestInterval = 10 * time.Second
	keepaliveTestStream   = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\n" + reqcommon.SSEDone + "\n\n"
)

// newKeepaliveTestProxy returns a nixlv2 proxy whose prefill answers after
// prefillDelay and whose decode streams keepaliveTestStream.
func newKeepaliveTestProxy(t *testing.T, interval, prefillDelay time.Duration, prefill http.Handler) *Server {
	t.Helper()
	decoderURL, err := url.Parse("http://127.0.0.1:8000")
	require.NoError(t, err)
	s := NewProxy(Config{DecoderURL: decoderURL, KVConnector: constants.KVConnectorNIXLV2,
		PrefillKeepaliveInterval: interval})
	s.allowlistValidator = &AllowlistValidator{}
	s.prefillerProxies.Add("prefill:8000", http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		time.Sleep(prefillDelay)
		prefill.ServeHTTP(w, r)
	}))
	s.decoderProxy = http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set(reqcommon.HeaderContentType, reqcommon.MediaTypeEventStream)
		w.Header().Set("X-Decode", "decode")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, keepaliveTestStream)
	})
	return s
}

func keepaliveTestRequest(t *testing.T, stream bool) *http.Request {
	t.Helper()
	body := `{"model":"m","messages":[{"role":"user","content":"hi"}]}`
	if stream {
		body = `{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":true}`
	}
	return httptest.NewRequestWithContext(t.Context(), http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(body))
}

func TestNIXLV2PrefillKeepalive(t *testing.T) {
	for _, tc := range []struct {
		name             string
		interval         time.Duration
		stream           bool
		prefillDelay     time.Duration
		wantKeepalives   int
		wantDecodeHeader string
	}{
		{name: "slow_prefill_streams_keepalives", interval: keepaliveTestInterval, stream: true,
			prefillDelay: 25 * time.Second, wantKeepalives: 2},
		{name: "fast_prefill_sends_none", interval: keepaliveTestInterval, stream: true,
			prefillDelay: 5 * time.Second, wantDecodeHeader: "decode"},
		{name: "request_without_stream_gets_none", interval: keepaliveTestInterval,
			prefillDelay: 25 * time.Second, wantDecodeHeader: "decode"},
		{name: "zero_interval_sends_none", stream: true,
			prefillDelay: 25 * time.Second, wantDecodeHeader: "decode"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := newKeepaliveTestProxy(t, tc.interval, tc.prefillDelay, statusHandler(http.StatusOK, `{"kv_transfer_params":{}}`))
			r := keepaliveTestRequest(t, tc.stream)
			rec := httptest.NewRecorder()
			w, status := captureResponseStatus(rec)
			synctest.Test(t, func(*testing.T) {
				s.handleNIXLV2(w, r, "prefill:8000", p2pRouting{}, reqcommon.APITypeChatCompletions)
			})

			require.Equal(t, http.StatusOK, rec.Code)
			require.Equal(t, http.StatusOK, status.statusCode)
			require.Equal(t, reqcommon.MediaTypeEventStream, rec.Header().Get(reqcommon.HeaderContentType))
			require.Equal(t, tc.wantDecodeHeader, rec.Header().Get("X-Decode"))
			require.Equal(t, strings.Repeat(sseKeepalive, tc.wantKeepalives)+keepaliveTestStream, rec.Body.String())
		})
	}
}

// A prefill that fails after a keepalive sent the status reaches the client as
// an SSE error event, and the failure status is still recorded.
func TestNIXLV2PrefillKeepaliveThenPrefillError(t *testing.T) {
	const prefillError = `{"error":{"message":"prefill busy","type":"ServiceUnavailable","param":null,"code":503}}`
	s := newKeepaliveTestProxy(t, keepaliveTestInterval, 25*time.Second, statusHandler(http.StatusServiceUnavailable, prefillError+"\n"))
	r := keepaliveTestRequest(t, true)
	rec := httptest.NewRecorder()
	w, status := captureResponseStatus(rec)
	synctest.Test(t, func(*testing.T) {
		s.handleNIXLV2(w, r, "prefill:8000", p2pRouting{}, reqcommon.APITypeChatCompletions)
	})

	require.Equal(t, http.StatusOK, rec.Code)
	require.Equal(t, http.StatusServiceUnavailable, status.statusCode)
	require.Equal(t, reqcommon.MediaTypeEventStream, rec.Header().Get(reqcommon.HeaderContentType))
	require.Equal(t, sseKeepalive+sseKeepalive+reqcommon.SSEDataPrefix+prefillError+"\n\n"+reqcommon.SSEDone+"\n\n", rec.Body.String())
}

// No keepalive goes into a response the handler started.
func TestPrefillKeepaliveWriterStopsWhenResponseStarts(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		rec := httptest.NewRecorder()
		w, finish := startPrefillKeepalive(rec, keepaliveTestInterval)
		w.Header().Set(reqcommon.HeaderContentType, reqcommon.MediaTypeEventStream)
		w.WriteHeader(http.StatusOK)
		_, err := io.WriteString(w, "data: 1\n\n")
		require.NoError(t, err)
		time.Sleep(3 * keepaliveTestInterval)
		_, err = io.WriteString(w, "data: 2\n\n")
		require.NoError(t, err)
		require.NoError(t, finish())

		require.Equal(t, "data: 1\n\ndata: 2\n\n", rec.Body.String())
	})
}

type failingResponseWriter struct {
	header http.Header
	writes int
}

func (w *failingResponseWriter) Header() http.Header { return w.header }

func (w *failingResponseWriter) Write([]byte) (int, error) {
	w.writes++
	return 0, errors.New("client gone")
}

func (w *failingResponseWriter) WriteHeader(int) {}

func (w *failingResponseWriter) Flush() {}

// A keepalive the client cannot receive ends the keepalives.
func TestPrefillKeepaliveWriterStopsWhenClientIsGone(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		dst := &failingResponseWriter{header: http.Header{}}
		_, finish := startPrefillKeepalive(dst, keepaliveTestInterval)
		time.Sleep(5 * keepaliveTestInterval)
		require.NoError(t, finish())

		require.Equal(t, 1, dst.writes)
	})
}
