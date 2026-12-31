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
	"bufio"
	"compress/gzip"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"testing/iotest"
	"testing/synctest"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/usage"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/eviction"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

// writeChunks writes each chunk and flushes it, so the caller reads the
// chunk boundaries the pod sends.
func writeChunks(w http.ResponseWriter, contentType string, chunks ...string) {
	w.Header().Set(reqcommon.HeaderContentType, contentType)
	for _, c := range chunks {
		_, _ = io.WriteString(w, c)
		w.(http.Flusher).Flush()
	}
}

func TestResponseBody_Modes(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name            string
		path            string
		contentType     string
		chunks          []string
		rewrite         bool
		want            string
		wantLengthGone  bool
		wantContentType string
	}{
		{
			name:        "stream_rewrite_across_chunks",
			path:        chatPath,
			contentType: "text/event-stream",
			chunks:      []string{`data: {"model":"pod-mo`, `del","choices":[]}` + "\n\n", "data: [DONE]\n\n"},
			rewrite:     true,
			want:        `data: {"model":"client-model","choices":[]}` + "\n\ndata: [DONE]\n\n",
		},
		{
			name:        "stream_unchanged",
			path:        chatPath,
			contentType: "text/event-stream",
			chunks:      []string{`data: {"model":"pod-mo`, `del","choices":[]}` + "\n\n", "data: [DONE]\n\n"},
			want:        `data: {"model":"pod-model","choices":[]}` + "\n\ndata: [DONE]\n\n",
		},
		{
			name:           "buffer_rewrite",
			path:           chatPath,
			contentType:    reqcommon.ContentTypeJSON,
			chunks:         []string{`{"model":"pod-`, `model","choices":[]}`},
			rewrite:        true,
			want:           `{"model":"client-model","choices":[]}`,
			wantLengthGone: true,
		},
		{
			name:        "buffer_unchanged",
			path:        chatPath,
			contentType: reqcommon.ContentTypeJSON,
			chunks:      []string{`{"model":"pod-`, `model","choices":[]}`},
			want:        `{"model":"pod-model","choices":[]}`,
		},
		{
			name:        "opaque",
			path:        opaquePath,
			contentType: "application/octet-stream",
			chunks:      []string{`{"model":"pod-`, `model"}`},
			rewrite:     true,
			want:        `{"model":"pod-model"}`,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			pod := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = io.Copy(io.Discard, r.Body)
				writeChunks(w, tc.contentType, tc.chunks...)
			}))
			t.Cleanup(pod.Close)
			d := &director{pod: podEndpoint(t, pod.Listener.Addr().String())}
			if tc.rewrite {
				d.incoming, d.target = "client-model", "pod-model"
			}
			rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{})

			resp, err := rt.RoundTrip(newRequest(t.Context(), t, http.MethodPost, tc.path, chatBody))
			require.NoError(t, err)
			body, err := io.ReadAll(iotest.OneByteReader(resp.Body))
			require.NoError(t, err)
			require.NoError(t, resp.Body.Close())

			assert.Equal(t, tc.want, string(body))
			if tc.wantLengthGone {
				assert.Equal(t, int64(-1), resp.ContentLength)
				assert.Empty(t, resp.Header.Get("Content-Length"))
			}
			ends, cause := d.ended()
			assert.Equal(t, 1, ends)
			assert.Empty(t, cause)
		})
	}
}

// A JSON response too large for the session to hold back reaches the caller
// while the pod is still sending it, with or without a model name rewrite.
func TestResponseBody_LargeBufferReachesCaller(t *testing.T) {
	const head = `{"model":"pod-model","data":["`
	errUnfinished := errors.New("the pod did not end the body")
	tests := []struct {
		name   string
		target string
		size   int
		want   string
	}{
		{name: "rewrite", target: "pod-model", size: 128 << 10, want: `{"model":"client-model","data":["`},
		{name: "unchanged", size: 128 << 10, want: head},
		{name: "oversized_rewrite", target: "pod-model", size: 2 * engine.DefaultMaxRequestBodySize, want: `{"model":"client-model","data":["`},
		{name: "oversized_unchanged", size: 2 * engine.DefaultMaxRequestBodySize, want: head},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			pod := podFunc(func(req *http.Request) (*http.Response, error) {
				_, _ = io.Copy(io.Discard, req.Body)
				return &http.Response{
					StatusCode: http.StatusOK,
					Header:     http.Header{"Content-Type": {reqcommon.ContentTypeJSON}},
					Body: io.NopCloser(io.MultiReader(
						strings.NewReader(head),
						strings.NewReader(strings.Repeat("x", tc.size)),
						iotest.ErrReader(errUnfinished),
					)),
				}, nil
			})
			d := &director{pod: podEndpoint(t, "127.0.0.1:8000"), target: tc.target}
			if tc.target != "" {
				d.incoming = "client-model"
			}
			rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{PodTransport: pod})

			resp, err := rt.RoundTrip(newRequest(t.Context(), t, http.MethodPost, chatPath, chatBody))
			require.NoError(t, err)
			got := make([]byte, len(tc.want)+1)
			_, err = io.ReadFull(resp.Body, got)
			require.NoError(t, err)
			assert.Equal(t, tc.want+"x", string(got))

			rest, err := io.Copy(io.Discard, resp.Body)
			require.ErrorIs(t, err, errUnfinished)
			assert.Equal(t, int64(tc.size-1), rest)
			require.NoError(t, resp.Body.Close())
			ends, cause := d.ended()
			assert.Equal(t, 1, ends)
			assert.Equal(t, fwkrh.TerminationCauseError, cause)
		})
	}
}

// A prefill reply over the limit of gateway.Client fails there after that many
// bytes were read from the pod, also when the engine rewrites the model name.
func TestResponseBody_GatewayLimitStopsThePodRead(t *testing.T) {
	const head = `{"model":"pod-model","kv_transfer_params":"`
	podBody := strings.NewReader(head + strings.Repeat("x", 8*reqcommon.MaxPrefillResponseBytes))
	size := podBody.Len()
	pod := podFunc(func(req *http.Request) (*http.Response, error) {
		_, _ = io.Copy(io.Discard, req.Body)
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     http.Header{"Content-Type": {reqcommon.ContentTypeJSON}},
			Body:       io.NopCloser(podBody),
		}, nil
	})
	d := &director{pod: podEndpoint(t, "127.0.0.1:8000"), incoming: "client-model", target: "pod-model"}
	rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{PodTransport: pod})
	client := gateway.NewWithRoundTripper(rt, "http://router")

	resp, err := client.Post(t.Context(), chatPath, chatBody, map[string]string{reqcommon.EPPProfileHeaderKey: gateway.PhasePrefill})
	require.NoError(t, err)
	_, err = io.Copy(io.Discard, resp.Body)
	var limit *http.MaxBytesError
	require.ErrorAs(t, err, &limit)
	require.NoError(t, resp.Body.Close())

	assert.LessOrEqual(t, size-podBody.Len(), reqcommon.MaxPrefillResponseBytes+(1<<20))
}

func TestResponseBody_GRPCTrailers(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name       string
		body       string
		status     string
		wantStatus string
	}{
		{name: "ok", body: "\x00\x00\x00\x00\x01y", status: "0", wantStatus: "0"},
		{name: "resource_exhausted", body: "\x00\x00\x00\x00\x01y", status: "8", wantStatus: "8"},
		// Content-Length: 0 headers without END_STREAM, then the trailers.
		{name: "empty_body_with_trailers", status: "8", wantStatus: "8"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			pod := newH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = io.Copy(io.Discard, r.Body)
				w.Header().Set("Trailer", grpcframe.HeaderStatus)
				if tc.body == "" {
					w.Header().Set("Content-Length", "0")
				}
				writeChunks(w, grpcframe.MediaType, tc.body)
				w.Header().Set(grpcframe.HeaderStatus, tc.status)
			}))
			d := &director{pod: podEndpoint(t, pod.Listener.Addr().String())}
			rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{PodTransport: h2cTransport(t)})

			resp, err := rt.RoundTrip(newGRPCRequest(t.Context(), t))
			require.NoError(t, err)
			body, err := io.ReadAll(resp.Body)
			require.NoError(t, err)
			require.NoError(t, resp.Body.Close())

			assert.Equal(t, tc.body, string(body))
			assert.Equal(t, tc.status, resp.Trailer.Get(grpcframe.HeaderStatus))
			d.mu.Lock()
			assert.Equal(t, tc.wantStatus, d.grpcStatus)
			assert.Equal(t, 1, d.ends)
			d.mu.Unlock()
		})
	}
}

// TestResponseBody_SkipResponseKeepsUpgradeAlive relays a WebSocket upgrade with
// eviction enabled: closing the session early would cancel the pod call context.
func TestResponseBody_SkipResponseKeepsUpgradeAlive(t *testing.T) {
	t.Parallel()
	pod := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		conn, brw, err := w.(http.Hijacker).Hijack()
		if err != nil {
			return
		}
		defer conn.Close()
		_, _ = brw.WriteString("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n")
		_ = brw.Flush()
		line, err := brw.ReadString('\n')
		if err != nil {
			return
		}
		_, _ = brw.WriteString("echo " + line)
		_ = brw.Flush()
	}))
	t.Cleanup(pod.Close)
	d := &director{pod: podEndpoint(t, pod.Listener.Addr().String()), evictions: eviction.NewEvictionRegistry()}
	rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{})
	req := newRequest(t.Context(), t, http.MethodGet, wsPath+"?model=m", nil)
	req.Header.Set("Upgrade", "websocket")
	req.Header.Set("Connection", "Upgrade")

	resp, err := rt.RoundTrip(req)
	require.NoError(t, err)
	require.Equal(t, http.StatusSwitchingProtocols, resp.StatusCode)
	rw, ok := resp.Body.(io.ReadWriteCloser)
	require.True(t, ok, "the 101 body must stay an io.ReadWriteCloser")

	_, err = io.WriteString(rw, "ping\n")
	require.NoError(t, err)
	line, err := bufio.NewReader(rw).ReadString('\n')
	require.NoError(t, err)
	assert.Equal(t, "echo ping\n", line)
	ends, _ := d.ended()
	assert.Zero(t, ends, "the session must stay open until the body ends")

	require.NoError(t, resp.Body.Close())
	ends, cause := d.ended()
	assert.Equal(t, 1, ends)
	assert.Equal(t, fwkrh.TerminationCauseNotObserved, cause)
}

func TestResponseBody_ClientDisconnect(t *testing.T) {
	t.Parallel()
	podCancelled := make(chan struct{})
	pod := newH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		writeChunks(w, "text/event-stream", "data: {\"choices\":[]}\n\n")
		<-r.Context().Done()
		close(podCancelled)
	}))
	d := &director{pod: podEndpoint(t, pod.Listener.Addr().String())}
	rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{PodTransport: h2cTransport(t)})
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()

	resp, err := rt.RoundTrip(newRequest(ctx, t, http.MethodPost, chatPath, chatBody))
	require.NoError(t, err)
	_, err = resp.Body.Read(make([]byte, 64))
	require.NoError(t, err)
	cancel()
	_, err = io.ReadAll(resp.Body)
	require.ErrorIs(t, err, context.Canceled)
	require.NoError(t, resp.Body.Close())
	<-podCancelled

	ends, cause := d.ended()
	assert.Equal(t, 1, ends)
	assert.Equal(t, fwkrh.TerminationCauseClientDisconnect, cause)
}

func TestResponseBody_EvictionAfterResponseHeaders(t *testing.T) {
	t.Parallel()
	podCancelled := make(chan struct{})
	pod := newH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		writeChunks(w, "text/event-stream", "data: {\"choices\":[]}\n\n")
		<-r.Context().Done()
		close(podCancelled)
	}))
	d := &director{pod: podEndpoint(t, pod.Listener.Addr().String()), evictions: eviction.NewEvictionRegistry()}
	rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{PodTransport: h2cTransport(t)})

	resp, err := rt.RoundTrip(newRequest(t.Context(), t, http.MethodPost, chatPath, chatBody))
	require.NoError(t, err)
	_, err = resp.Body.Read(make([]byte, 64))
	require.NoError(t, err)
	d.evict(t)
	_, err = io.ReadAll(resp.Body)
	require.Error(t, err)
	<-podCancelled
	require.NoError(t, resp.Body.Close())

	ends, cause := d.ended()
	assert.Equal(t, 1, ends)
	assert.Equal(t, fwkrh.TerminationCauseEvicted, cause)
}

// TestResponseBody_JSONCloseBeforeEOFCompletes decodes one JSON value over
// HTTP/2, where io.EOF arrives in a separate read, and closes the body.
func TestResponseBody_JSONCloseBeforeEOFCompletes(t *testing.T) {
	t.Parallel()
	pod := newH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		writeChunks(w, reqcommon.ContentTypeJSON, `{"model":"m","choices":[]}`)
	}))
	d := &director{pod: podEndpoint(t, pod.Listener.Addr().String())}
	rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{PodTransport: h2cTransport(t)})

	resp, err := rt.RoundTrip(newRequest(t.Context(), t, http.MethodPost, chatPath, chatBody))
	require.NoError(t, err)
	require.Equal(t, 2, resp.ProtoMajor)
	var v map[string]any
	require.NoError(t, json.NewDecoder(resp.Body).Decode(&v))
	require.NoError(t, resp.Body.Close())

	ends, cause := d.ended()
	assert.Equal(t, 1, ends)
	assert.Empty(t, cause, "a drained body counts as complete")
}

// TestRoundTrip_UploadReservationFollowsBodyClose sends a body larger than the
// HTTP/2 stream window to a pod that answers before it reads the body.
func TestRoundTrip_UploadReservationFollowsBodyClose(t *testing.T) {
	t.Parallel()
	body := []byte(`{"model":"m","messages":[{"role":"user","content":"` + strings.Repeat("x", 8<<20) + `"}]}`)
	readBody := make(chan struct{})
	uploaded := make(chan struct{})
	finish := make(chan struct{})
	pod := newH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		writeChunks(w, "text/event-stream", "data: {\"choices\":[]}\n\n")
		<-readBody
		_, _ = io.Copy(io.Discard, r.Body)
		close(uploaded)
		<-finish
		writeChunks(w, "text/event-stream", "data: [DONE]\n\n")
	}))
	d := &director{pod: podEndpoint(t, pod.Listener.Addr().String())}
	eng := newEngine(t, d, engine.Config{RequestBodyMemoryLimit: 64 << 20})
	rt := NewRoundTripper(eng, Config{PodTransport: h2cTransport(t)})
	req := newRequest(t.Context(), t, http.MethodPost, chatPath, body)
	req.GetBody = nil // the proxy uploads its own copy

	resp, err := rt.RoundTrip(req)
	require.NoError(t, err)
	assert.Equal(t, int64(len(body)), eng.RequestBodyBudget().UsedBytes(), "the upload is still in flight")

	close(readBody)
	<-uploaded
	require.Eventually(t, func() bool { return eng.RequestBodyBudget().UsedBytes() == 0 }, 5e9, 1e6,
		"the reservation must go when the upload ends, not when the response ends")
	close(finish)
	_, err = io.ReadAll(resp.Body)
	require.NoError(t, err)
	require.NoError(t, resp.Body.Close())
	assert.Zero(t, eng.RequestBodyBudget().UsedBytes())
}

// TestUploadBody_RetryHoldsReservation replays the body through GetBody, as the
// HTTP/2 transport does on REFUSED_STREAM, while the first reader is either done
// or still uploading.
func TestUploadBody_RetryHoldsReservation(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name                string
		firstEOFBeforeRetry bool
	}{
		{name: "first_eof_before_retry", firstEOFBeforeRetry: true},
		{name: "first_eof_after_retry"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			var released atomic.Bool
			u := &uploadBody{data: []byte("body"), release: func() { released.Store(true) }}
			first := u.open()
			if tc.firstEOFBeforeRetry {
				_, _ = io.ReadAll(first)
			}
			retry, err := u.getBody()
			require.NoError(t, err)
			_, _ = io.ReadAll(first)
			u.roundTripDone()
			assert.False(t, released.Load(), "the retry is still uploading")

			_, _ = io.ReadAll(retry)
			assert.True(t, released.Load())
			_, err = u.getBody()
			require.ErrorIs(t, err, errBodyReleased)
		})
	}
}

// TestResponseBody_CloseBeforePayloadEndsIsIncomplete closes a stream while the
// pod still has an event to send.
func TestResponseBody_CloseBeforePayloadEndsIsIncomplete(t *testing.T) {
	t.Parallel()
	next := make(chan struct{})
	pod := newH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		writeChunks(w, "text/event-stream", "data: {\"choices\":[]}\n\n")
		<-next
		writeChunks(w, "text/event-stream", "data: [DONE]\n\n")
	}))
	d := &director{pod: podEndpoint(t, pod.Listener.Addr().String())}
	rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{PodTransport: h2cTransport(t)})

	resp, err := rt.RoundTrip(newRequest(t.Context(), t, http.MethodPost, chatPath, chatBody))
	require.NoError(t, err)
	_, err = resp.Body.Read(make([]byte, 64))
	require.NoError(t, err)
	close(next)
	require.NoError(t, resp.Body.Close())

	ends, cause := d.ended()
	assert.Equal(t, 1, ends)
	assert.Equal(t, fwkrh.TerminationCauseClientDisconnect, cause, "an unread event is not a complete response, and the pod did not fail")
}

const streamEvent = "data: {\"choices\":[]}\n\n"

// silentReader sends nothing until ctx ends. It returns the cancel cause, as the HTTP/1.1 transport does.
type silentReader struct{ ctx context.Context }

func (r silentReader) Read([]byte) (int, error) {
	<-r.ctx.Done()
	return 0, context.Cause(r.ctx)
}

// readFirstEvent calls a pod that streams streamEvent and then rest, and reads that event. A nil rest stands for a pod
// that is silent after the event. A non-nil obs makes the call one of the Coordinator in this process.
func readFirstEvent(t *testing.T, model string, rest io.Reader, obs *usage.SSEResponseObserver) (*director, *http.Response) {
	t.Helper()
	d := &director{pod: &fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "8000"}, incoming: model, target: model}
	pod := podFunc(func(req *http.Request) (*http.Response, error) {
		if rest == nil {
			rest = silentReader{ctx: req.Context()}
		}
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
			Body:       io.NopCloser(io.MultiReader(strings.NewReader(streamEvent), rest)),
		}, nil
	})
	rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{PodTransport: pod, TrustToken: trustToken})
	ctx := t.Context()
	if obs != nil {
		ctx = usage.WithSSEResponseObserver(ctx, obs)
	}
	req := newRequest(ctx, t, http.MethodPost, chatPath, chatBody)
	if obs != nil {
		req.Header.Set(reqcommon.TrustedCallerAuthHeaderKey, trustToken)
	}
	resp, err := rt.RoundTrip(req)
	require.NoError(t, err)
	_, err = io.ReadFull(resp.Body, make([]byte, len(streamEvent)))
	require.NoError(t, err)
	return d, resp
}

// TestResponseBody_CloseOutcome closes a stream after its first event. A caller that leaves a healthy pod, as
// force_stream does with a reply it cannot buffer, is cancelled. A pod that breaks off while Close drains the body is a
// failure.
func TestResponseBody_CloseOutcome(t *testing.T) {
	metrics.Register()
	broken := iotest.ErrReader(io.ErrUnexpectedEOF)
	for _, tc := range []struct {
		name        string
		rest        io.Reader
		wantCause   fwkrh.TerminationCause
		wantOutcome string
	}{
		{name: "caller_leaves", rest: strings.NewReader(streamEvent), wantCause: fwkrh.TerminationCauseClientDisconnect, wantOutcome: engine.OutcomeCancelled},
		{name: "pod_is_silent", wantCause: fwkrh.TerminationCauseClientDisconnect, wantOutcome: engine.OutcomeCancelled},
		{name: "pod_breaks_off", rest: broken, wantCause: fwkrh.TerminationCauseError, wantOutcome: engine.OutcomeFailed},
		{name: "pod_breaks_off_with_an_event", rest: iotest.DataErrReader(io.MultiReader(strings.NewReader(streamEvent), broken)), wantCause: fwkrh.TerminationCauseError, wantOutcome: engine.OutcomeFailed},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				model := "close-" + tc.name
				d, resp := readFirstEvent(t, model, tc.rest, nil)
				require.NoError(t, resp.Body.Close())

				ends, cause := d.ended()
				assert.Equal(t, 1, ends)
				assert.Equal(t, tc.wantCause, cause)
				assert.Equal(t, []string{tc.wantOutcome}, outcomesOf(t, model))
			})
		})
	}
}

// TestResponseBody_ForceStreamCloseOutcome closes a stream that the Coordinator scans in this process for force_stream.
// Its response completes on Close, and a scan that stops early marks the observer aborted.
func TestResponseBody_ForceStreamCloseOutcome(t *testing.T) {
	metrics.Register()
	broken := iotest.ErrReader(io.ErrUnexpectedEOF)
	for _, tc := range []struct {
		name        string
		rest        io.Reader
		readAll     bool
		abort       bool
		streamErr   int
		wantCause   fwkrh.TerminationCause
		wantOutcome string
	}{
		{name: "pod_ends_in_the_drain", rest: strings.NewReader("\n"), wantOutcome: engine.OutcomeCompleted},
		{name: "scan_gives_up", rest: strings.NewReader("\n"), abort: true, wantCause: fwkrh.TerminationCauseClientDisconnect, wantOutcome: engine.OutcomeCancelled},
		{name: "scan_stops_at_an_error_event", rest: strings.NewReader("\n"), abort: true, streamErr: 503, wantCause: fwkrh.TerminationCauseClientDisconnect, wantOutcome: engine.OutcomeFailed},
		{name: "pod_breaks_off_in_the_scan", rest: broken, readAll: true, abort: true, wantCause: fwkrh.TerminationCauseError, wantOutcome: engine.OutcomeFailed},
		{name: "pod_breaks_off_in_the_drain", rest: broken, wantCause: fwkrh.TerminationCauseError, wantOutcome: engine.OutcomeFailed},
	} {
		t.Run(tc.name, func(t *testing.T) {
			model := "force-stream-close-" + tc.name
			obs := usage.NewSSEResponseObserver()
			d, resp := readFirstEvent(t, model, tc.rest, obs)
			if tc.readAll {
				_, err := io.ReadAll(resp.Body)
				require.ErrorIs(t, err, io.ErrUnexpectedEOF)
			}
			obs.RecordStreamError(tc.streamErr)
			if tc.abort {
				obs.MarkAborted()
			}
			require.NoError(t, resp.Body.Close())

			ends, cause := d.ended()
			assert.Equal(t, 1, ends)
			assert.Equal(t, tc.wantCause, cause)
			assert.Equal(t, []string{tc.wantOutcome}, outcomesOf(t, model))
		})
	}
}

func TestResponseBody_ReadErrorIsFailed(t *testing.T) {
	metrics.Register()
	const model = "read-error"
	d, resp := readFirstEvent(t, model, iotest.ErrReader(io.ErrUnexpectedEOF), nil)
	_, err := io.ReadAll(resp.Body)
	require.ErrorIs(t, err, io.ErrUnexpectedEOF)
	require.NoError(t, resp.Body.Close())

	ends, cause := d.ended()
	assert.Equal(t, 1, ends)
	assert.Equal(t, fwkrh.TerminationCauseError, cause)
	assert.Equal(t, []string{engine.OutcomeFailed}, outcomesOf(t, model))
}

// outcomesOf returns the outcome labels that llm_d_epp_request_outcome_total has for model.
func outcomesOf(t *testing.T, model string) []string {
	t.Helper()
	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	var outcomes []string
	for _, family := range families {
		if family.GetName() != "llm_d_epp_request_outcome_total" {
			continue
		}
		for _, metric := range family.GetMetric() {
			labels := map[string]string{}
			for _, label := range metric.GetLabel() {
				labels[label.GetName()] = label.GetValue()
			}
			if labels["model_name"] == model {
				outcomes = append(outcomes, labels["outcome"])
			}
		}
	}
	return outcomes
}

// TestResponseBody_GzipFromPodIsDecoded sends a caller Accept-Encoding to a pod
// that gzips when asked, with a model-name rewrite on the response.
func TestResponseBody_GzipFromPodIsDecoded(t *testing.T) {
	t.Parallel()
	pod := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		w.Header().Set(reqcommon.HeaderContentType, reqcommon.ContentTypeJSON)
		if !strings.Contains(r.Header.Get("Accept-Encoding"), "gzip") {
			_, _ = io.WriteString(w, `{"model":"pod-model","choices":[]}`)
			return
		}
		w.Header().Set("Content-Encoding", "gzip")
		gz := gzip.NewWriter(w)
		_, _ = io.WriteString(gz, `{"model":"pod-model","choices":[]}`)
		_ = gz.Close()
	}))
	t.Cleanup(pod.Close)
	d := &director{pod: podEndpoint(t, pod.Listener.Addr().String()), incoming: "client-model", target: "pod-model"}
	rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{})
	req := newRequest(t.Context(), t, http.MethodPost, chatPath, chatBody)
	req.Header.Set("Accept-Encoding", "gzip")

	resp, err := rt.RoundTrip(req)
	require.NoError(t, err)
	body, err := io.ReadAll(resp.Body)
	require.NoError(t, err)
	require.NoError(t, resp.Body.Close())

	assert.JSONEq(t, `{"model":"client-model","choices":[]}`, string(body))
}
