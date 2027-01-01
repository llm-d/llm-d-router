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

package steps

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"net/http/httptrace"
	"os"
	"slices"
	"sync"
	"syscall"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/kv"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/metrics/metricstest"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

const (
	rerunChatReply   = `{"id":"r","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":3}}`
	rerunTextReply   = `{"id":"r","choices":[{"index":0,"text":"ok","finish_reason":"stop"}],"usage":{"prompt_tokens":3}}`
	rerunStreamReply = `data: {"id":"r","choices":[{"index":0,"delta":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}` + "\n\n" +
		`data: {"id":"r","choices":[],"usage":{"prompt_tokens":3}}` + "\n\n" + "data: [DONE]\n\n"
)

var (
	// errRefused is the error of a call to a pod that refuses the connection.
	errRefused = &net.OpError{Op: "dial", Net: "tcp", Err: os.NewSyscallError("connect", syscall.ECONNREFUSED)}
	// errReset is the error of a call whose connection the pod closed.
	errReset = &net.OpError{Op: "read", Net: "tcp", Err: os.NewSyscallError("read", syscall.ECONNRESET)}
)

// httpRerunGateway is an in-process gateway that records the body of each
// worker leg.
type httpRerunGateway struct {
	mu     sync.Mutex
	bodies map[string][]map[string]any
}

// newHTTPRerunGateway returns a client whose calls end in process. For each
// worker leg it records the body, then calls respond with the phase and the
// attempt number of that phase. An error from respond fails the call before
// its response headers. Every call but one that fails to dial gets a connection.
func newHTTPRerunGateway(respond func(w http.ResponseWriter, phase string, attempt int) error) (*gateway.Client, *httpRerunGateway) {
	gw := &httpRerunGateway{bodies: map[string][]map[string]any{}}
	return gateway.NewWithRoundTripper(roundTripperFunc(func(r *http.Request) (*http.Response, error) {
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			return nil, err
		}
		phase := r.Header.Get(reqcommon.EPPProfileHeaderKey)
		gw.mu.Lock()
		gw.bodies[phase] = append(gw.bodies[phase], body)
		attempt := len(gw.bodies[phase])
		gw.mu.Unlock()
		rec := httptest.NewRecorder()
		err := respond(rec, phase, attempt)
		var socket *net.OpError
		if trace := httptrace.ContextClientTrace(r.Context()); trace != nil && trace.GotConn != nil && (!errors.As(err, &socket) || socket.Op != "dial") {
			trace.GotConn(httptrace.GotConnInfo{})
		}
		if err != nil {
			return nil, err
		}
		resp := rec.Result()
		resp.Request = r
		return resp, nil
	}), "http://gateway"), gw
}

func (g *httpRerunGateway) requests(phase string) []map[string]any {
	g.mu.Lock()
	defer g.mu.Unlock()
	return slices.Clone(g.bodies[phase])
}

// writeHTTPLegOK answers a leg with success, and a decode leg with
// decodeReply. Encode and prefill report transfer params that name the attempt.
func writeHTTPLegOK(w http.ResponseWriter, phase string, attempt int, decodeReply string) {
	reply := decodeReply
	switch phase {
	case gateway.PhaseEncode:
		reply = fmt.Sprintf(`{"ec_transfer_params":{%q:{"remote_host":%q}}}`, rerunMediaHash, attemptHost(phase, attempt))
	case gateway.PhasePrefill:
		reply = fmt.Sprintf(`{"kv_transfer_params":{"remote_block_ids":[1],"remote_host":%q}}`, attemptHost(phase, attempt))
	}
	_, _ = io.WriteString(w, reply)
}

// refuseFirst refuses the first attempt of the failing phase, and answers
// every other leg with success.
func refuseFirst(failing, decodeReply string) func(http.ResponseWriter, string, int) error {
	return failFirstCall(failing, errRefused, decodeReply)
}

func failFirstCall(failing string, err error, decodeReply string) func(http.ResponseWriter, string, int) error {
	return func(w http.ResponseWriter, phase string, attempt int) error {
		if phase == failing && attempt == 1 {
			return err
		}
		writeHTTPLegOK(w, phase, attempt, decodeReply)
		return nil
	}
}

// rerunChatBody is a chat request with one image, decoded as
// replace-media-urls leaves it.
func rerunChatBody(stream bool) map[string]any {
	return map[string]any{
		"model": "m", "stream": stream, "max_tokens": 16,
		"messages": []any{map[string]any{"role": "user", "content": []any{
			map[string]any{"type": "text", "text": "hi"},
			map[string]any{"type": "image_url", "image_url": map[string]any{"url": "data:image/png;base64,AAAA"}},
		}}},
	}
}

func newHTTPRerunRequest(path string, body map[string]any) (*pipeline.RequestContext, *httptest.ResponseRecorder) {
	rec := httptest.NewRecorder()
	stream, _ := body["stream"].(bool)
	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-rerun",
		Model:            "m",
		OriginalPath:     path,
		Stream:           stream,
		TokenIDs:         []uint32{1, 2, 3},
		KVTransferParams: map[string]any{},
		Body:             body,
		ResponseWriter:   rec,
	}
	if path == reqcommon.PathChatCompletions {
		reqCtx.MultimodalEntries = []pipeline.MultimodalEntry{{Modality: reqcommon.ModalityImage, Hash: rerunMediaHash}}
	}
	return reqCtx, rec
}

// kvHost returns the prefill attempt whose KV blocks a decode body names.
func kvHost(body map[string]any) any {
	params, _ := body[reqcommon.FieldKVTransferParams].(map[string]any)
	return params["remote_host"]
}

// encodeOutput is the ec_transfer_params of a body that loads the output of one
// encode attempt.
func encodeOutput(attempt int) map[string]any {
	return map[string]any{rerunMediaHash: map[string]any{"remote_host": attemptHost(gateway.PhaseEncode, attempt)}}
}

// withoutKV returns body without the handoff, which names the prefill attempt.
func withoutKV(body map[string]any) map[string]any {
	out := make(map[string]any, len(body))
	for k, v := range body {
		if k != reqcommon.FieldKVTransferParams {
			out[k] = v
		}
	}
	return out
}

func TestHTTPRerun_RefusedDecode(t *testing.T) { testFailedDecode(t, errRefused, 1) }

func TestHTTPRerun_ResetDecode(t *testing.T) { testFailedDecode(t, errReset, 2) }

// testFailedDecode fails the first decode with err. The client gets the reply
// it gets when the first decode is served.
func testFailedDecode(t *testing.T, err error, wantPrefills int) {
	t.Helper()
	tests := []struct {
		name  string
		path  string
		body  func() map[string]any
		force bool
		reply string
	}{
		{name: "chat", path: reqcommon.PathChatCompletions, reply: rerunChatReply,
			body: func() map[string]any { return rerunChatBody(false) }},
		{name: "chat_stream", path: reqcommon.PathChatCompletions, reply: rerunStreamReply,
			body: func() map[string]any { return rerunChatBody(true) }},
		{name: "completions", path: reqcommon.PathCompletions, reply: rerunTextReply,
			body: func() map[string]any { return map[string]any{"model": "m", "prompt": "hi", "max_tokens": 16} }},
		{name: "forced_stream", path: reqcommon.PathChatCompletions, force: true, reply: rerunStreamReply,
			body: func() map[string]any { return rerunChatBody(false) }},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			run := func(failing string) (*httptest.ResponseRecorder, *httpRerunGateway) {
				gwClient, gw := newHTTPRerunGateway(failFirstCall(failing, err, tt.reply))
				p := newRerunPipeline(t, gwClient, 1)
				if tt.force {
					require.NoError(t, EnableForceStream(p.Steps(), "1GiB", "", ""))
				}
				reqCtx, rec := newHTTPRerunRequest(tt.path, tt.body())
				require.NoError(t, p.Execute(rerunTestContext(t), reqCtx))
				return rec, gw
			}
			want, _ := run("")
			require.Contains(t, want.Body.String(), `"ok"`)
			require.NotContains(t, want.Body.String(), `"choices":[]`, "the client did not ask for the usage frame")
			reg := metricstest.NewRegistry(t, coordmetrics.Register, coordmetrics.Reset)

			rec, gw := run(gateway.PhaseDecode)

			require.Equal(t, http.StatusOK, rec.Code)
			require.Equal(t, want.Body.String(), rec.Body.String())
			prefills, decodes := gw.requests(gateway.PhasePrefill), gw.requests(gateway.PhaseDecode)
			require.Len(t, prefills, wantPrefills)
			require.Len(t, decodes, 2)
			require.LessOrEqual(t, len(gw.requests(gateway.PhaseEncode)), 1, "encode does not run again")
			require.Equal(t, prefills[0], prefills[len(prefills)-1], "the edits of the first decode do not reach the second prefill")
			require.Equal(t, withoutKV(decodes[0]), withoutKV(decodes[1]))
			require.Equal(t, attemptHost(gateway.PhasePrefill, wantPrefills), kvHost(decodes[1]),
				"the second decode loads the KV blocks of the last prefill")
			require.InDelta(t, 1.0, counterValue(t, reg, stepRerunMetric, map[string]string{"step": DecodeStepName}), 1e-9)
			require.Zero(t, counterValue(t, reg, stepErrorMetric, map[string]string{"step": DecodeStepName}))
			if tt.force {
				require.InDelta(t, 1.0, forceStreamCount(t, reg, coordmetrics.ForceStreamResultForced), 1e-9)
				require.Zero(t, forceStreamCount(t, reg, coordmetrics.ForceStreamResultErrorTransport), "the request did not fail")
			}
		})
	}
}

// Decode goes over real connections to a first worker, and once a call to it
// failed, to a second one. Prefill runs again only if the first worker may have
// read the KV blocks, or if they are too old.
func TestHTTPRerun_UnusedHandoff(t *testing.T) {
	drop := func(w http.ResponseWriter) {
		conn, _, err := http.NewResponseController(w).Hijack()
		if assert.NoError(t, err) {
			_ = conn.Close()
		}
	}
	stopEarly := func(w http.ResponseWriter) {
		w.Header().Set("Connection", "close")
		_, _ = io.WriteString(w, `data: {"id":"r","choices":[{"index":0,"delta":{"content":"o"}}]}`+"\n\n")
	}
	tests := []struct {
		name         string
		force        bool
		header       http.Header
		answer       func(w http.ResponseWriter) // nil refuses every connection
		handoffAge   time.Duration
		wantPrefills int
	}{
		{name: "refused", wantPrefills: 1},
		{name: "refused_forced_stream", force: true, wantPrefills: 1},
		{name: "refused_with_old_handoff", handoffAge: maxUnusedHandoffAge, wantPrefills: 2},
		{name: "refused_after_forced_stream", force: true, answer: stopEarly, wantPrefills: 2},
		// net/http sends the request again after the drop, and only that dial is refused.
		{name: "refused_after_replay", header: http.Header{"Idempotency-Key": {"k"}}, answer: drop, wantPrefills: 2},
		{name: "dropped", answer: drop, wantPrefills: 2},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var first *httptest.Server
			first = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = io.Copy(io.Discard, r.Body)
				if r.Method == http.MethodPost {
					_ = first.Listener.Close()
					tt.answer(w)
				}
			}))
			defer first.Close()
			decoded := make(chan map[string]any, 4)
			second := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var body map[string]any
				assert.NoError(t, json.NewDecoder(r.Body).Decode(&body))
				decoded <- body
				reply := rerunChatReply
				if body[reqcommon.FieldStream] == true {
					reply = rerunStreamReply
				}
				_, _ = io.WriteString(w, reply)
			}))
			defer second.Close()
			transport := &http.Transport{}
			defer transport.CloseIdleConnections()
			// If the worker is still up, the first decode reuses this connection.
			resp, err := (&http.Client{Transport: transport}).Get(first.URL)
			require.NoError(t, err)
			_ = resp.Body.Close()
			if tt.answer == nil {
				first.Close()
				transport.CloseIdleConnections()
			}

			reqCtx, rec := newHTTPRerunRequest(reqcommon.PathChatCompletions, rerunChatBody(false))
			reqCtx.OriginalHeaders = tt.header
			prefills, target := 0, first.Listener.Addr().String()
			var failed error
			gwClient := gateway.NewWithRoundTripper(roundTripperFunc(func(r *http.Request) (*http.Response, error) {
				if r.Header.Get(reqcommon.EPPProfileHeaderKey) == gateway.PhasePrefill {
					prefills++
					rec := httptest.NewRecorder()
					writeHTTPLegOK(rec, gateway.PhasePrefill, prefills, "")
					return rec.Result(), nil
				}
				if failed == nil {
					reqCtx.KVHandoffAt = reqCtx.KVHandoffAt.Add(-tt.handoffAge)
				}
				out := r.Clone(r.Context())
				out.URL.Host = target
				resp, err := transport.RoundTrip(out)
				if err != nil {
					failed, target = err, second.Listener.Addr().String()
				}
				return resp, err
			}), "http://gateway")
			p := newRerunPipeline(t, gwClient, 1, PrefillStepName, DecodeStepName)
			if tt.force {
				require.NoError(t, EnableForceStream(p.Steps(), "1GiB", "", ""))
			}

			require.NoError(t, p.Execute(rerunTestContext(t), reqCtx))

			require.Contains(t, rec.Body.String(), `"ok"`)
			require.Equal(t, tt.name != "dropped", errors.Is(failed, syscall.ECONNREFUSED), failed)
			require.Equal(t, tt.wantPrefills, prefills)
			require.Len(t, decoded, 1)
			require.Equal(t, attemptHost(gateway.PhasePrefill, tt.wantPrefills), kvHost(<-decoded))
		})
	}
}

func TestHTTPRerun_RefusedDecodeWithoutPrefill(t *testing.T) {
	tests := []struct {
		name  string
		steps []string
	}{
		{name: "after_encode", steps: []string{EncodeStepName, DecodeStepName}},
		{name: "decode_alone", steps: []string{DecodeStepName}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			gwClient, gw := newHTTPRerunGateway(refuseFirst(gateway.PhaseDecode, rerunChatReply))
			reqCtx, rec := newHTTPRerunRequest(reqcommon.PathChatCompletions, rerunChatBody(false))

			require.NoError(t, newRerunPipeline(t, gwClient, 1, tt.steps...).Execute(rerunTestContext(t), reqCtx))

			require.Equal(t, rerunChatReply, rec.Body.String())
			encodes, decodes := gw.requests(gateway.PhaseEncode), gw.requests(gateway.PhaseDecode)
			require.Len(t, decodes, 2)
			if len(tt.steps) == 1 {
				require.Equal(t, decodes[0], decodes[1])
				return
			}
			require.Len(t, encodes, 2, "the re-run starts at encode")
			require.Equal(t, encodes[0], encodes[1])
			require.Equal(t, encodeOutput(2), decodes[1][reqcommon.FieldECTransferParams])
		})
	}
}

func TestHTTPRerun_RefusedPrefill(t *testing.T) {
	tests := []struct {
		name        string
		path        string
		body        map[string]any
		reply       string
		wantEncodes int
	}{
		{name: "after_encode", path: reqcommon.PathChatCompletions, body: rerunChatBody(false), reply: rerunChatReply, wantEncodes: 2},
		{name: "text_only", path: reqcommon.PathCompletions, body: map[string]any{"model": "m", "prompt": "hi"}, reply: rerunTextReply},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			reg := metricstest.NewRegistry(t, coordmetrics.Register, coordmetrics.Reset)
			gwClient, gw := newHTTPRerunGateway(refuseFirst(gateway.PhasePrefill, tt.reply))
			reqCtx, rec := newHTTPRerunRequest(tt.path, tt.body)

			require.NoError(t, newRerunPipeline(t, gwClient, 1).Execute(rerunTestContext(t), reqCtx))

			require.Equal(t, tt.reply, rec.Body.String())
			require.Len(t, gw.requests(gateway.PhaseEncode), tt.wantEncodes)
			prefills, decodes := gw.requests(gateway.PhasePrefill), gw.requests(gateway.PhaseDecode)
			require.Len(t, prefills, 2)
			if tt.wantEncodes > 0 {
				require.Equal(t, encodeOutput(2), prefills[1][reqcommon.FieldECTransferParams])
			}
			require.Len(t, decodes, 1)
			require.Equal(t, attemptHost(gateway.PhasePrefill, 2), kvHost(decodes[0]))
			require.InDelta(t, 1.0, counterValue(t, reg, stepRerunMetric, map[string]string{"step": PrefillStepName}), 1e-9)
			require.Zero(t, counterValue(t, reg, stepErrorMetric, map[string]string{"step": PrefillStepName}))
		})
	}
}

// Without a re-run left, a failed call ends the request as it does with
// re-runs disabled: decode answers 502 itself, and prefill leaves the answer to
// the server.
func TestHTTPRerun_WithoutRerunLeft(t *testing.T) {
	want := httptest.NewRecorder()
	writeGatewayError(logr.Discard(), want, 0, reqcommon.APITypeChatCompletions, "req-rerun")
	for _, phase := range []string{gateway.PhasePrefill, gateway.PhaseDecode} {
		for _, maxReruns := range []int{0, 2} {
			t.Run(fmt.Sprintf("%s_after_%d_reruns", phase, maxReruns), func(t *testing.T) {
				reg := metricstest.NewRegistry(t, coordmetrics.Register, coordmetrics.Reset)
				gwClient, gw := newHTTPRerunGateway(func(w http.ResponseWriter, p string, attempt int) error {
					if p == phase {
						return errRefused
					}
					writeHTTPLegOK(w, p, attempt, "")
					return nil
				})
				reqCtx, rec := newHTTPRerunRequest(reqcommon.PathChatCompletions, rerunChatBody(false))

				err := newRerunPipeline(t, gwClient, maxReruns).Execute(rerunTestContext(t), reqCtx)

				require.ErrorIs(t, err, syscall.ECONNREFUSED)
				var rerun *pipeline.StepRerunError
				require.NotErrorAs(t, err, &rerun)
				require.Len(t, gw.requests(phase), maxReruns+1)
				var streamed *pipeline.UpstreamStreamedError
				if phase == gateway.PhaseDecode {
					require.ErrorAs(t, err, &streamed)
					require.Zero(t, streamed.StatusCode)
					require.Equal(t, want.Code, rec.Code)
					require.Equal(t, want.Body.String(), rec.Body.String())
					require.Equal(t, want.Header(), rec.Header())
				} else {
					require.NotErrorAs(t, err, &streamed)
					require.Zero(t, rec.Body.Len())
				}
				require.InDelta(t, float64(maxReruns), counterValue(t, reg, stepRerunMetric, map[string]string{"step": phase}), 1e-9)
				require.InDelta(t, 1.0, counterValue(t, reg, stepErrorMetric, map[string]string{"step": phase}), 1e-9)
			})
		}
	}
}

// headerTimeoutErr fakes the header timeout of pkg/epp/proxy.
type headerTimeoutErr struct{}

func (headerTimeoutErr) Error() string { return "timeout awaiting response headers" }
func (headerTimeoutErr) Timeout() bool { return true }

func TestHTTPRerun_FailuresThatDoNotRunAgain(t *testing.T) {
	status := func(code int) func(http.ResponseWriter, context.CancelFunc) error {
		return func(w http.ResponseWriter, _ context.CancelFunc) error {
			w.WriteHeader(code)
			_, _ = io.WriteString(w, `{"error":{"message":"no"}}`)
			return nil
		}
	}
	failures := []struct {
		name       string
		fail       func(w http.ResponseWriter, leave context.CancelFunc) error
		wantAnswer int // the status that decode writes to the client; 0 for none
	}{
		{name: "caller_left", fail: func(_ http.ResponseWriter, leave context.CancelFunc) error {
			leave()
			return errRefused
		}},
		{name: "header_timeout", fail: func(http.ResponseWriter, context.CancelFunc) error { return headerTimeoutErr{} }, wantAnswer: http.StatusBadGateway},
		{name: "wrapped_header_timeout", fail: func(http.ResponseWriter, context.CancelFunc) error {
			return fmt.Errorf("send to pod: %w", headerTimeoutErr{})
		}, wantAnswer: http.StatusBadGateway},
		{name: "status_503", fail: status(http.StatusServiceUnavailable), wantAnswer: http.StatusServiceUnavailable},
		{name: "status_500", fail: status(http.StatusInternalServerError), wantAnswer: http.StatusInternalServerError},
		{name: "status_429", fail: status(http.StatusTooManyRequests), wantAnswer: http.StatusTooManyRequests},
	}
	for _, phase := range []string{gateway.PhasePrefill, gateway.PhaseDecode} {
		for _, failure := range failures {
			t.Run(phase+"_"+failure.name, func(t *testing.T) {
				reg := metricstest.NewRegistry(t, coordmetrics.Register, coordmetrics.Reset)
				ctx, leave := context.WithCancel(rerunTestContext(t))
				defer leave()
				gwClient, gw := newHTTPRerunGateway(func(w http.ResponseWriter, p string, attempt int) error {
					if p == phase {
						return failure.fail(w, leave)
					}
					writeHTTPLegOK(w, p, attempt, "")
					return nil
				})
				reqCtx, rec := newHTTPRerunRequest(reqcommon.PathChatCompletions, rerunChatBody(false))
				client := &writeRecorder{ResponseRecorder: rec}
				reqCtx.ResponseWriter = client

				err := newRerunPipeline(t, gwClient, 1).Execute(ctx, reqCtx)

				require.Error(t, err)
				var rerun *pipeline.StepRerunError
				require.NotErrorAs(t, err, &rerun)
				require.Len(t, gw.requests(phase), 1)
				require.Zero(t, counterValue(t, reg, stepRerunMetric, map[string]string{"step": phase}))
				wantAnswer := failure.wantAnswer
				if phase == gateway.PhasePrefill {
					wantAnswer = 0
				}
				require.Equal(t, wantAnswer != 0, client.wrote)
				if wantAnswer != 0 {
					require.Equal(t, wantAnswer, rec.Code)
				}
			})
		}
	}
}

// The first prefill counts 5 cached tokens. The second reports no count, so
// the client gets the count of the decode worker.
func TestHTTPRerun_PrefillRerunReplacesCounts(t *testing.T) {
	const handoff = `"kv_transfer_params":{"remote_block_ids":[1]}`
	gwClient, _ := newHTTPRerunGateway(func(w http.ResponseWriter, phase string, attempt int) error {
		switch {
		case phase == gateway.PhaseDecode && attempt == 1:
			return errReset
		case phase == gateway.PhaseDecode:
			_, _ = io.WriteString(w, `{"usage":{"prompt_tokens":3,"prompt_tokens_details":{"cached_tokens":7,"created_cache_tokens":8}}}`)
		case attempt == 1:
			_, _ = io.WriteString(w, `{`+handoff+`,"usage":{"prompt_tokens":3,"prompt_tokens_details":{"cached_tokens":5,"created_cache_tokens":6}}}`)
		default:
			_, _ = io.WriteString(w, `{`+handoff+`}`)
		}
		return nil
	})
	reqCtx, rec := newHTTPRerunRequest(reqcommon.PathCompletions, map[string]any{"model": "m", "prompt": "hi"})

	require.NoError(t, newRerunPipeline(t, gwClient, 1, PrefillStepName, DecodeStepName).Execute(rerunTestContext(t), reqCtx))

	require.Equal(t, 7, clientCachedTokens(t, rec.Body.String()))
	require.Equal(t, 8, clientCreatedCacheTokens(t, rec.Body.String()))
}

func TestHTTPRerun_FailuresBeforeHeaders(t *testing.T) {
	failures := []struct {
		name string
		err  error
	}{
		{name: "dial_timeout", err: &net.OpError{Op: "dial", Net: "tcp", Err: os.ErrDeadlineExceeded}},
		{name: "reset", err: errReset},
		{name: "closed", err: io.EOF},
	}
	for _, phase := range []string{gateway.PhasePrefill, gateway.PhaseDecode} {
		for _, failure := range failures {
			t.Run(phase+"_"+failure.name, func(t *testing.T) {
				gwClient, gw := newHTTPRerunGateway(func(w http.ResponseWriter, p string, attempt int) error {
					if p == phase && attempt == 1 {
						return fmt.Errorf("sending request to 10.0.0.1:8000: %w", failure.err)
					}
					writeHTTPLegOK(w, p, attempt, rerunChatReply)
					return nil
				})
				reqCtx, rec := newHTTPRerunRequest(reqcommon.PathChatCompletions, rerunChatBody(false))

				require.NoError(t, newRerunPipeline(t, gwClient, 1).Execute(rerunTestContext(t), reqCtx))

				require.Len(t, gw.requests(phase), 2)
				require.Equal(t, rerunChatReply, rec.Body.String())
			})
		}
	}
}

// Behind a gateway, a failed call is not a failure of the pod.
func TestHTTPRerun_BehindGateway(t *testing.T) {
	for _, name := range []string{PrefillStepName, DecodeStepName} {
		t.Run(name, func(t *testing.T) {
			dials := 0
			gwClient := gateway.NewWithTransport(&http.Transport{DialContext: func(context.Context, string, string) (net.Conn, error) {
				dials++
				return nil, errRefused
			}}, "http://gateway")
			reqCtx, _ := newHTTPRerunRequest(reqcommon.PathCompletions, map[string]any{"model": "m", "prompt": "hi"})

			err := newRerunPipeline(t, gwClient, 1, name).Execute(rerunTestContext(t), reqCtx)

			require.ErrorIs(t, err, syscall.ECONNREFUSED)
			require.Equal(t, 1, dials)
		})
	}
}

// Encode, conditional-decode and the SGLang pair keep their error handling. The
// prefill leg of the pair is still open when decode fails.
func TestHTTPRerun_OtherSteps(t *testing.T) {
	sglang := map[string]any{ParamKVConnector: kv.SGLang}
	tests := []struct {
		name    string
		failing string
		path    string
		steps   []string
		params  map[string]any
	}{
		{name: "encode", failing: gateway.PhaseEncode, path: reqcommon.PathChatCompletions, steps: []string{EncodeStepName, DecodeStepName}},
		{name: "conditional_decode", failing: gateway.PhaseDecode, path: reqcommon.PathChatCompletions, steps: []string{ConditionalDecodeStepName, DecodeStepName}},
		{name: "sglang_prefill", failing: gateway.PhasePrefill, path: reqcommon.PathSGLangGenerate, steps: []string{PrefillStepName, DecodeStepName}, params: sglang},
		{name: "sglang_decode", failing: gateway.PhaseDecode, path: reqcommon.PathSGLangGenerate, steps: []string{PrefillStepName, DecodeStepName}, params: sglang},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			gwClient, gw := newHTTPRerunGateway(func(w http.ResponseWriter, phase string, _ int) error {
				if phase == tt.failing {
					return errRefused
				}
				w.Header().Set(routing.PrefillEndpointHeader, "192.0.2.1:30000")
				_, _ = io.WriteString(w, "data: [DONE]\n\n")
				return nil
			})
			steps := make([]pipeline.Step, 0, len(tt.steps))
			for _, name := range tt.steps {
				step, err := pipeline.Build(name, gwClient, tt.params)
				require.NoError(t, err)
				steps = append(steps, step)
			}
			p := pipeline.New(steps)
			p.SetMaxStepReruns(1)
			reqCtx, _ := newHTTPRerunRequest(tt.path, rerunChatBody(false))

			require.ErrorIs(t, p.Execute(rerunTestContext(t), reqCtx), syscall.ECONNREFUSED)

			require.Len(t, gw.requests(tt.failing), 1)
		})
	}
}
