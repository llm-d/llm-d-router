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
	"context"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"slices"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpctest"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"golang.org/x/net/http2"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/metadata"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/proto"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	sglangapiv1 "github.com/llm-d/llm-d-router/pkg/common/grpc/sglang/gen/apiv1"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/sidecar/constants"
)

func startTestSidecar(t *testing.T, cfg Config) string {
	t.Helper()
	ctx, cancel := context.WithCancel(t.Context())
	srv := NewProxy(cfg)
	srv.allowlistValidator = &AllowlistValidator{enabled: false}
	done := make(chan error, 1)
	go func() {
		done <- srv.Start(ctx)
	}()
	select {
	case <-srv.readyCh:
	case err := <-done:
		require.NoError(t, err, "sidecar exited before ready")
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for sidecar listener")
	}
	t.Cleanup(func() {
		cancel()
		<-done
	})
	return "http://" + srv.addr.String()
}

func TestPlaintextH2CPassthroughStreamsFramesAndTrailers(t *testing.T) {
	frame1, err := grpcframe.FramePayload([]byte("chunk-1"))
	require.NoError(t, err)
	frame2, err := grpcframe.FramePayload([]byte("chunk-2"))
	require.NoError(t, err)

	var backendSawProtoMajor atomic.Int32
	decoder := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		backendSawProtoMajor.Store(int32(r.ProtoMajor))
		_, _ = io.Copy(io.Discard, r.Body)
		if grpcframe.IsContentType(r.Header.Get(reqcommon.HeaderContentType)) {
			w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write(frame1)
			if f, ok := w.(http.Flusher); ok {
				f.Flush()
			}
			_, _ = w.Write(frame2)
			w.Header().Set(http.TrailerPrefix+grpcframe.HeaderStatus, grpcframe.StatusOK)
			return
		}
		w.Header().Set(reqcommon.HeaderContentType, reqcommon.ContentTypeJSON)
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"ok":true}`))
	}))
	decodeURL, err := url.Parse(decoder.URL)
	require.NoError(t, err)

	baseURL := startTestSidecar(t, Config{
		Port:          "0",
		DecoderURL:    decodeURL,
		SecureServing: false,
	})

	reqPayload, err := grpcframe.FramePayload([]byte("ping"))
	require.NoError(t, err)
	req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, baseURL+"/sglang.api.v1.SglangService/HealthCheck", bytes.NewReader(reqPayload))
	require.NoError(t, err)
	req.Header.Set(reqcommon.HeaderContentType, grpcframe.MediaType)

	resp, err := grpctest.NewH2CClient().Do(req)
	require.NoError(t, err)
	defer resp.Body.Close()

	assert.Equal(t, 2, resp.ProtoMajor)
	assert.Equal(t, int32(2), backendSawProtoMajor.Load())
	got1, err := grpcframe.ReadFrame(resp.Body, 64)
	require.NoError(t, err)
	assert.Equal(t, []byte("chunk-1"), got1)
	got2, err := grpcframe.ReadFrame(resp.Body, 64)
	require.NoError(t, err)
	assert.Equal(t, []byte("chunk-2"), got2)
	_, err = grpcframe.ReadFrame(resp.Body, 64)
	require.ErrorIs(t, err, io.EOF)
	// The backend sent grpc-status as a trailer; it must arrive as one.
	status, ok := grpcframe.Status(resp.Trailer)
	require.True(t, ok)
	assert.Equal(t, grpcframe.StatusOK, status)

	// Verify HTTP/1.1 JSON requests on the same sidecar continue using HTTP/1.1 to the backend.
	jsonReq, err := http.NewRequestWithContext(t.Context(), http.MethodGet, baseURL+"/v1/models", nil)
	require.NoError(t, err)
	jsonResp, err := http.DefaultClient.Do(jsonReq)
	require.NoError(t, err)
	_ = jsonResp.Body.Close()
	assert.Equal(t, http.StatusOK, jsonResp.StatusCode)
	assert.Equal(t, int32(1), backendSawProtoMajor.Load())
}

// sglangErrorItemFrame is the whole-request failure SGLang sends in a stream
// that ends with grpc-status OK.
func sglangErrorItemFrame(t *testing.T) []byte {
	t.Helper()
	return grpctest.Frame(t, &sglangapiv1.GenerateStreamItem{
		Item: &sglangapiv1.GenerateStreamItem_Error{Error: &sglangapiv1.GenerateStreamError{
			Error: &sglangapiv1.ErrorBody{Code: http.StatusServiceUnavailable, Message: "prefill unavailable"},
		}},
	})
}

func TestRunConcurrentPDRelaysGRPCPrefillError(t *testing.T) {
	errorItem := sglangErrorItemFrame(t)
	tests := []struct {
		name        string
		writeError  func(w http.ResponseWriter)
		wantCode    string
		wantMessage string
		wantBody    []byte
		// wantInTrailer selects where the status must arrive: a trailers-only
		// response carries it in the HTTP/2 HEADERS frame, a mid-stream error
		// in the trailing HEADERS frame. The relay must not move it.
		wantInTrailer bool
	}{
		{
			name: "trailers-only gRPC error",
			writeError: func(w http.ResponseWriter) {
				grpcframe.WriteError(w, codes.InvalidArgument, "invalid input_ids")
			},
			wantCode:    "3",
			wantMessage: "invalid input_ids",
		},
		{
			name: "mid-stream gRPC trailer error",
			writeError: func(w http.ResponseWriter) {
				frame, _ := grpcframe.FramePayload([]byte("partial"))
				w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
				w.WriteHeader(http.StatusOK)
				_, _ = w.Write(frame)
				w.Header().Set(http.TrailerPrefix+grpcframe.HeaderStatus, "14")
				w.Header().Set(http.TrailerPrefix+grpcframe.HeaderMessage, "prefill unavailable")
			},
			wantCode:      "14",
			wantMessage:   "prefill unavailable",
			wantBody:      func() []byte { b, _ := grpcframe.FramePayload([]byte("partial")); return b }(),
			wantInTrailer: true,
		},
		{
			name: "sglang_error_item_with_ok_status",
			writeError: func(w http.ResponseWriter) {
				w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
				_, _ = w.Write(errorItem)
				grpctest.WriteStatusTrailer(w, codes.OK, "")
			},
			wantCode:      grpcframe.StatusOK,
			wantBody:      errorItem,
			wantInTrailer: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), concurrentPDTestWait)
			defer cancel()

			decodeStarted := make(chan struct{})
			prefill := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = io.Copy(io.Discard, r.Body)
				select {
				case <-decodeStarted:
				case <-r.Context().Done():
					return
				}
				tt.writeError(w)
			}))
			decode := grpctest.NewH2CServer(t, http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
				_, _ = io.Copy(io.Discard, r.Body)
				close(decodeStarted)
				<-r.Context().Done()
			}))

			prefillURL, err := url.Parse(prefill.URL)
			require.NoError(t, err)
			decodeURL, err := url.Parse(decode.URL)
			require.NoError(t, err)

			s := NewProxy(Config{Port: "0", DecoderURL: decodeURL})
			s.allowlistValidator = &AllowlistValidator{enabled: false}
			s.decoderProxy = s.createDecoderProxyHandler(decodeURL, false)

			// Serve runConcurrentPD over a real h2c listener so HTTP/2 headers and trailers are exercised end-to-end.
			ln, err := net.Listen("tcp", "127.0.0.1:0")
			require.NoError(t, err)
			protocols := new(http.Protocols)
			protocols.SetUnencryptedHTTP2(true)
			body, err := grpcframe.FramePayload([]byte("req"))
			require.NoError(t, err)
			front := &http.Server{
				Protocols: protocols,
				Handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					_, _ = io.Copy(io.Discard, r.Body)
					s.runConcurrentPD(w, r, body, body, prefillURL.Host, constants.KVConnectorSGLang, false, nil, nil, false)
				}),
			}
			go func() { _ = front.Serve(ln) }()
			t.Cleanup(func() { _ = front.Close() })

			before := snapshotStageMetrics(t)
			req, err := http.NewRequestWithContext(ctx, http.MethodPost, "http://"+ln.Addr().String()+"/sglang.api.v1.SglangService/Generate", bytes.NewReader(body))
			require.NoError(t, err)
			req.Header.Set(reqcommon.HeaderContentType, grpcframe.MediaType)

			resp, err := grpctest.NewH2CClient().Do(req)
			require.NoError(t, err)
			respBody, err := io.ReadAll(resp.Body)
			require.NoError(t, err)
			_ = resp.Body.Close()

			require.NoError(t, ctx.Err(), "decode must be cancelled before the client deadline")
			assert.Equal(t, http.StatusOK, resp.StatusCode)
			if len(tt.wantBody) > 0 {
				assert.Equal(t, tt.wantBody, respBody)
			} else {
				assert.Empty(t, respBody)
			}

			statusIn, statusNotIn := resp.Header, resp.Trailer
			if tt.wantInTrailer {
				statusIn, statusNotIn = resp.Trailer, resp.Header
			}
			gotStatus, ok := grpcframe.Status(statusIn)
			gotMsg := statusIn.Get(grpcframe.HeaderMessage)
			require.True(t, ok, "expected grpc-status where the backend sent it (trailer=%v)", tt.wantInTrailer)
			_, moved := grpcframe.Status(statusNotIn)
			assert.False(t, moved, "grpc-status must not be duplicated or moved")
			assert.Equal(t, tt.wantCode, gotStatus)
			assert.Equal(t, tt.wantMessage, gotMsg)

			require.Eventually(t, func() bool {
				delta := snapshotStageMetrics(t).delta(before)
				return delta.prefillCount == 1 && delta.prefillErrors == 1
			}, time.Second, 10*time.Millisecond)
		})
	}
}

func TestConcurrentPDGRPCStreamingPrefillFailureBeforeResponseCommit(t *testing.T) {
	prefillFrame := grpctest.FramePayload(t, []byte("prefill token"))
	errorItem := sglangErrorItemFrame(t)
	for _, tc := range []struct {
		name      string
		connector string
		path      string
		request   proto.Message
		// The prefill writes prefillBody and then ends with prefillStatus. The
		// SGLang relay forwards the prefill response with the status in its trailers;
		// the vLLM relay drops the frame and answers trailers-only.
		prefillBody   []byte
		prefillStatus codes.Code
		wantBody      []byte
		wantInTrailer bool
	}{
		{
			name:      "sglang",
			connector: constants.KVConnectorSGLang,
			path:      sglangapiv1.SglangService_Generate_FullMethodName,
			request: &sglangapiv1.GenerateRequest{
				Text:   &sglangapiv1.StringOrList{Value: &sglangapiv1.StringOrList_One{One: "hi"}},
				Stream: proto.Bool(true),
			},
			prefillBody:   prefillFrame,
			prefillStatus: codes.ResourceExhausted,
			wantBody:      prefillFrame,
			wantInTrailer: true,
		},
		{
			name:      "sglang_error_item_with_ok_status",
			connector: constants.KVConnectorSGLang,
			path:      sglangapiv1.SglangService_Generate_FullMethodName,
			request: &sglangapiv1.GenerateRequest{
				Text:   &sglangapiv1.StringOrList{Value: &sglangapiv1.StringOrList_One{One: "hi"}},
				Stream: proto.Bool(true),
			},
			prefillBody:   errorItem,
			prefillStatus: codes.OK,
			wantBody:      errorItem,
			wantInTrailer: true,
		},
		{
			// SGLang answers a unary request with a stream too, so decode sends
			// its headers before prefill fails.
			name:      "sglang_unary_error_item_with_ok_status",
			connector: constants.KVConnectorSGLang,
			path:      sglangapiv1.SglangService_Generate_FullMethodName,
			request: &sglangapiv1.GenerateRequest{
				Text: &sglangapiv1.StringOrList{Value: &sglangapiv1.StringOrList_One{One: "hi"}},
			},
			prefillBody:   errorItem,
			prefillStatus: codes.OK,
			wantBody:      errorItem,
			wantInTrailer: true,
		},
		{
			name:      "mooncake_vllm",
			connector: constants.KVConnectorMooncake,
			path:      vllmpb.Inference_GenerateStream_FullMethodName,
			request: &vllmpb.GenerateRequest{
				Model:  "m",
				Prompt: &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{1, 2}}},
			},
			prefillBody:   prefillFrame,
			prefillStatus: codes.ResourceExhausted,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), concurrentPDTestWait)
			defer cancel()

			decodeFrameSent := make(chan struct{})
			prefill := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = io.Copy(io.Discard, r.Body)
				select {
				case <-decodeFrameSent:
				case <-r.Context().Done():
					return
				}
				w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
				w.WriteHeader(http.StatusOK)
				_, _ = w.Write(tc.prefillBody)
				grpctest.WriteStatusTrailer(w, tc.prefillStatus, "overloaded")
			}))
			decodeFrame := grpctest.FramePayload(t, []byte("decode token"))
			decode := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = io.Copy(io.Discard, r.Body)
				w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
				w.WriteHeader(http.StatusOK)
				_, _ = w.Write(decodeFrame)
				w.(http.Flusher).Flush()
				close(decodeFrameSent)
				<-r.Context().Done()
			}))
			bootstrap := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set(reqcommon.HeaderContentType, reqcommon.ContentTypeJSON)
				_, _ = w.Write([]byte(`{"0":{"engine_id":"mc-engine-0"}}`))
			}))
			t.Cleanup(bootstrap.Close)

			prefillURL, err := url.Parse(prefill.URL)
			require.NoError(t, err)
			decodeURL, err := url.Parse(decode.URL)
			require.NoError(t, err)
			bootstrapURL, err := url.Parse(bootstrap.URL)
			require.NoError(t, err)
			bootstrapPort, err := strconv.Atoi(bootstrapURL.Port())
			require.NoError(t, err)

			sidecarAddr := startCustomSidecar(t, Config{
				Port:                  "0",
				DecoderURL:            decodeURL,
				KVConnector:           tc.connector,
				MooncakeBootstrapPort: bootstrapPort,
			}, nil)
			req, err := http.NewRequestWithContext(ctx, http.MethodPost, "http://"+sidecarAddr+tc.path,
				bytes.NewReader(grpctest.Frame(t, tc.request)))
			require.NoError(t, err)
			req.Header.Set(reqcommon.HeaderContentType, grpcframe.MediaType)
			req.Header.Set(routing.PrefillEndpointHeader, prefillURL.Host)

			resp, err := grpctest.NewH2CClient().Do(req)
			require.NoError(t, err)
			defer resp.Body.Close()
			body, err := io.ReadAll(resp.Body)
			require.NoError(t, err)

			if len(tc.wantBody) > 0 {
				assert.Equal(t, tc.wantBody, body, "decode output must not reach the client before prefill succeeds")
			} else {
				assert.Empty(t, body, "neither decode output nor partial prefill frames may reach the client")
			}
			statusIn, statusNotIn := resp.Header, resp.Trailer
			if tc.wantInTrailer {
				statusIn, statusNotIn = resp.Trailer, resp.Header
			}
			gotStatus, ok := grpcframe.Status(statusIn)
			require.True(t, ok, "expected grpc-status in the trailers=%v", tc.wantInTrailer)
			_, moved := grpcframe.Status(statusNotIn)
			assert.False(t, moved, "grpc-status must not be duplicated or moved")
			assert.Equal(t, strconv.Itoa(int(tc.prefillStatus)), gotStatus)
			assert.Equal(t, "overloaded", grpcframe.Message(statusIn))
		})
	}
}

// A prefill connection that breaks after an error item leaves no grpc-status to
// relay, so the client gets the sidecar's own.
func TestConcurrentPDGRPCPrefillResetAfterErrorItem(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), concurrentPDTestWait)
	defer cancel()
	errorItem := sglangErrorItemFrame(t)
	prefill := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
		_, _ = w.Write(errorItem)
		w.(http.Flusher).Flush()
		panic(http.ErrAbortHandler)
	}))
	decode := grpctest.NewH2CServer(t, http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		<-r.Context().Done()
	}))
	prefillURL, err := url.Parse(prefill.URL)
	require.NoError(t, err)
	decodeURL, err := url.Parse(decode.URL)
	require.NoError(t, err)
	base := startTestSidecar(t, Config{Port: "0", DecoderURL: decodeURL, KVConnector: constants.KVConnectorSGLang})
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, base+sglangapiv1.SglangService_Generate_FullMethodName,
		bytes.NewReader(grpctest.Frame(t, &sglangapiv1.GenerateRequest{Stream: proto.Bool(true)})))
	require.NoError(t, err)
	req.Header.Set(reqcommon.HeaderContentType, grpcframe.MediaType)
	req.Header.Set(routing.PrefillEndpointHeader, prefillURL.Host)

	resp, err := grpctest.NewH2CClient().Do(req)
	require.NoError(t, err)
	defer resp.Body.Close()
	body, err := io.ReadAll(resp.Body)
	require.NoError(t, err)
	assert.Empty(t, body)
	status, ok := grpcframe.Status(resp.Header)
	require.True(t, ok, "expected a grpc-status in the headers")
	assert.Equal(t, strconv.Itoa(int(codes.Unavailable)), status)
}

// SGLang ends a Generate stream that decode rejected with grpc-status OK, so
// only the error item tells the sidecar to stop waiting for prefill.
func TestConcurrentPDGRPCDecodeErrorItemCancelsPrefill(t *testing.T) {
	indexedErrorItem := func(index uint32) []byte {
		return grpctest.Frame(t, &sglangapiv1.GenerateStreamItem{
			Item: &sglangapiv1.GenerateStreamItem_Error{Error: &sglangapiv1.GenerateStreamError{
				Index: proto.Uint32(index),
				Error: &sglangapiv1.ErrorBody{Code: http.StatusBadRequest, Message: "input too long"},
			}},
		})
	}
	for _, tc := range []struct {
		name       string
		stream     bool
		decodeBody []byte
	}{
		{name: "unary", decodeBody: sglangErrorItemFrame(t)},
		{name: "streaming", stream: true, decodeBody: sglangErrorItemFrame(t)},
		{name: "unary_batch", decodeBody: slices.Concat(indexedErrorItem(0), indexedErrorItem(1))},
		{name: "streaming_batch", stream: true, decodeBody: slices.Concat(indexedErrorItem(0), indexedErrorItem(1))},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), concurrentPDTestWait)
			defer cancel()

			prefillStarted := make(chan struct{})
			prefillCancelled := make(chan struct{})
			prefill := grpctest.NewH2CServer(t, http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
				_, _ = io.Copy(io.Discard, r.Body)
				close(prefillStarted)
				<-r.Context().Done()
				close(prefillCancelled)
			}))
			decode := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = io.Copy(io.Discard, r.Body)
				select {
				case <-prefillStarted:
				case <-r.Context().Done():
					return
				}
				w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
				_, _ = w.Write(tc.decodeBody)
				grpctest.WriteStatusTrailer(w, codes.OK, "")
			}))
			prefillURL, err := url.Parse(prefill.URL)
			require.NoError(t, err)
			decodeURL, err := url.Parse(decode.URL)
			require.NoError(t, err)
			base := startTestSidecar(t, Config{Port: "0", DecoderURL: decodeURL, KVConnector: constants.KVConnectorSGLang})
			req, err := http.NewRequestWithContext(ctx, http.MethodPost, base+sglangapiv1.SglangService_Generate_FullMethodName,
				bytes.NewReader(grpctest.Frame(t, &sglangapiv1.GenerateRequest{Stream: proto.Bool(tc.stream)})))
			require.NoError(t, err)
			req.Header.Set(reqcommon.HeaderContentType, grpcframe.MediaType)
			req.Header.Set(routing.PrefillEndpointHeader, prefillURL.Host)

			before := snapshotStageMetrics(t)
			resp, err := grpctest.NewH2CClient().Do(req)
			require.NoError(t, err, "decode's error must not wait for prefill")
			defer resp.Body.Close()
			body, err := io.ReadAll(resp.Body)
			require.NoError(t, err)
			assert.Equal(t, tc.decodeBody, body)
			status, ok := grpcframe.Status(resp.Trailer)
			require.True(t, ok, "expected decode's grpc-status in the trailers")
			assert.Equal(t, strconv.Itoa(int(codes.OK)), status)
			select {
			case <-prefillCancelled:
			case <-ctx.Done():
				t.Fatal("prefill was not cancelled after the decode error item")
			}
			var delta stageMetrics
			require.Eventually(t, func() bool {
				delta = snapshotStageMetrics(t).delta(before)
				return delta.prefillCount == 1 && delta.decodeCount == 1
			}, concurrentPDTestWait, 10*time.Millisecond)
			assert.Equal(t, stageMetrics{prefillCount: 1, decodeCount: 1, decodeErrors: 1}, delta)
		})
	}
}

// SGLang decode starts only once it has prefill's KV, so a finished decode reply
// does not wait for a prefill RPC that stays open.
func TestConcurrentPDGRPCFinishedDecodeDoesNotWaitForPrefill(t *testing.T) {
	answer := grpctest.Frame(t, &sglangapiv1.GenerateStreamItem{
		Item: &sglangapiv1.GenerateStreamItem_Frame{Frame: &sglangapiv1.GenerateResponse{Text: "answer"}},
	})
	for _, tc := range []struct {
		name   string
		stream bool
	}{
		{name: "unary"},
		{name: "streaming", stream: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), concurrentPDTestWait)
			defer cancel()

			prefillStarted := make(chan struct{})
			prefillRelease := make(chan struct{})
			prefillCancelled := make(chan struct{})
			prefill := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = io.Copy(io.Discard, r.Body)
				close(prefillStarted)
				select {
				case <-prefillRelease:
				case <-r.Context().Done():
					close(prefillCancelled)
					return
				}
				w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
				w.WriteHeader(http.StatusOK)
				grpctest.WriteStatusTrailer(w, codes.OK, "")
			}))
			decode := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = io.Copy(io.Discard, r.Body)
				select {
				case <-prefillStarted:
				case <-r.Context().Done():
					return
				}
				w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
				_, _ = w.Write(answer)
				grpctest.WriteStatusTrailer(w, codes.OK, "")
			}))
			prefillURL, err := url.Parse(prefill.URL)
			require.NoError(t, err)
			decodeURL, err := url.Parse(decode.URL)
			require.NoError(t, err)
			base := startTestSidecar(t, Config{Port: "0", DecoderURL: decodeURL, KVConnector: constants.KVConnectorSGLang})
			req, err := http.NewRequestWithContext(ctx, http.MethodPost, base+sglangapiv1.SglangService_Generate_FullMethodName,
				bytes.NewReader(grpctest.Frame(t, &sglangapiv1.GenerateRequest{Stream: proto.Bool(tc.stream)})))
			require.NoError(t, err)
			req.Header.Set(reqcommon.HeaderContentType, grpcframe.MediaType)
			req.Header.Set(routing.PrefillEndpointHeader, prefillURL.Host)

			before := snapshotStageMetrics(t)
			resp, err := grpctest.NewH2CClient().Do(req)
			require.NoError(t, err, "decode's answer must not wait for prefill")
			defer resp.Body.Close()
			body, err := io.ReadAll(resp.Body)
			require.NoError(t, err)
			assert.Equal(t, answer, body)
			status, ok := grpcframe.Status(resp.Trailer)
			require.True(t, ok, "expected decode's grpc-status in the trailers")
			assert.Equal(t, strconv.Itoa(int(codes.OK)), status)
			close(prefillRelease)
			var delta stageMetrics
			require.Eventually(t, func() bool {
				delta = snapshotStageMetrics(t).delta(before)
				return delta.prefillCount == 1 && delta.decodeCount == 1
			}, concurrentPDTestWait, 10*time.Millisecond)
			assert.Equal(t, stageMetrics{prefillCount: 1, decodeCount: 1}, delta)
			select {
			case <-prefillCancelled:
				t.Fatal("prefill was cancelled although decode succeeded")
			default:
			}
		})
	}
}

// A gRPC client reads the status of a trailers-only response only when its headers
// end the stream, so relaying a held one must not flush the headers on their own.
func TestConcurrentPDGRPCRelaysTrailersOnlyDecodeError(t *testing.T) {
	for _, tc := range []struct {
		name   string
		stream bool
	}{
		{name: "unary"},
		{name: "streaming", stream: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), concurrentPDTestWait)
			defer cancel()
			prefill := grpctest.NewH2CServer(t, http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
				_, _ = io.Copy(io.Discard, r.Body)
				<-r.Context().Done()
			}))
			decode := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = io.Copy(io.Discard, r.Body)
				grpcframe.WriteError(w, codes.InvalidArgument, "bad sampling params")
			}))
			prefillURL, err := url.Parse(prefill.URL)
			require.NoError(t, err)
			decodeURL, err := url.Parse(decode.URL)
			require.NoError(t, err)
			base := startTestSidecar(t, Config{Port: "0", DecoderURL: decodeURL, KVConnector: constants.KVConnectorSGLang})
			conn, err := grpc.NewClient(strings.TrimPrefix(base, "http://"), grpc.WithTransportCredentials(insecure.NewCredentials()))
			require.NoError(t, err)
			defer conn.Close()

			ctx = metadata.AppendToOutgoingContext(ctx, routing.PrefillEndpointHeader, prefillURL.Host)
			stream, err := sglangapiv1.NewSglangServiceClient(conn).Generate(ctx, &sglangapiv1.GenerateRequest{Stream: proto.Bool(tc.stream)})
			require.NoError(t, err)
			_, err = stream.Recv()
			assert.Equal(t, codes.InvalidArgument, status.Code(err), "got %v", err)
			assert.Equal(t, "bad sampling params", status.Convert(err).Message())
		})
	}
}

// Decode can finish its stream, trailers included, before prefill commits it.
func TestConcurrentPDGRPCStreamingRelaysBufferedTrailers(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), concurrentPDTestWait)
	defer cancel()

	decodeReturned := make(chan struct{})
	prefill := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		select {
		case <-decodeReturned:
		case <-r.Context().Done():
			return
		}
		w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
		w.WriteHeader(http.StatusOK)
		grpctest.WriteStatusTrailer(w, codes.OK, "")
	}))
	frame1 := grpctest.FramePayload(t, []byte("token-1"))
	frame2 := grpctest.FramePayload(t, []byte("token-2"))
	decode := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(frame1)
		_, _ = w.Write(frame2)
		grpctest.WriteStatusTrailer(w, codes.OK, "")
	}))
	prefillURL, err := url.Parse(prefill.URL)
	require.NoError(t, err)
	decodeURL, err := url.Parse(decode.URL)
	require.NoError(t, err)

	s := NewProxy(Config{Port: "0", DecoderURL: decodeURL})
	s.allowlistValidator = &AllowlistValidator{enabled: false}
	decoderProxy := s.createDecoderProxyHandler(decodeURL, false)
	s.decoderProxy = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		defer close(decodeReturned)
		decoderProxy.ServeHTTP(w, r)
	})

	body := grpctest.FramePayload(t, []byte("req"))
	front := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		s.runConcurrentPD(w, r, body, body, prefillURL.Host, constants.KVConnectorSGLang, true, nil, nil, false)
	}))
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, front.URL+sglangapiv1.SglangService_Generate_FullMethodName, bytes.NewReader(body))
	require.NoError(t, err)
	req.Header.Set(reqcommon.HeaderContentType, grpcframe.MediaType)

	resp, err := grpctest.NewH2CClient().Do(req)
	require.NoError(t, err)
	defer resp.Body.Close()
	got, err := io.ReadAll(resp.Body)
	require.NoError(t, err)

	assert.Equal(t, append(append([]byte{}, frame1...), frame2...), got)
	gotStatus, ok := grpcframe.Status(resp.Trailer)
	require.True(t, ok, "decode's grpc-status trailer must reach the client")
	assert.Equal(t, grpcframe.StatusOK, gotStatus)
}

func TestRunConcurrentPDDecodeGRPCErrorCancelsPrefill(t *testing.T) {
	for _, tc := range []struct {
		name      string
		streaming bool
	}{
		{name: "unary", streaming: false},
		{name: "streaming", streaming: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			prefillStarted := make(chan struct{})
			var prefillCancelled atomic.Bool
			prefill := grpctest.NewH2CServer(t, http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
				_, _ = io.ReadAll(r.Body)
				close(prefillStarted)
				<-r.Context().Done()
				prefillCancelled.Store(true)
			}))
			prefillURL, err := url.Parse(prefill.URL)
			require.NoError(t, err)

			decode := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = io.ReadAll(r.Body)
				<-prefillStarted
				grpcframe.WriteError(w, codes.Internal, "decode engine failure")
			}))
			decodeURL, err := url.Parse(decode.URL)
			require.NoError(t, err)

			s := NewProxy(Config{Port: "0", DecoderURL: decodeURL})
			s.allowlistValidator = &AllowlistValidator{enabled: false}
			s.decoderProxy = s.createDecoderProxyHandler(decodeURL, false)

			body, err := grpcframe.FramePayload([]byte("req"))
			require.NoError(t, err)
			req := httptest.NewRequest(http.MethodPost, "/sglang.api.v1.SglangService/Generate", bytes.NewReader(body))
			req.Header.Set(reqcommon.HeaderContentType, grpcframe.MediaType)

			before := snapshotStageMetrics(t)
			rec := httptest.NewRecorder()
			s.runConcurrentPD(rec, req, body, body, prefillURL.Host, constants.KVConnectorSGLang, tc.streaming, nil, nil, false)

			gotStatus, ok := grpcframe.Status(rec.Header())
			require.True(t, ok, "decode's gRPC status must reach the client")
			assert.Equal(t, strconv.Itoa(int(codes.Internal)), gotStatus)
			require.Eventually(t, prefillCancelled.Load, concurrentPDTestWait, 10*time.Millisecond, "prefill was not cancelled after decode gRPC error")
			var delta stageMetrics
			require.Eventually(t, func() bool {
				delta = snapshotStageMetrics(t).delta(before)
				return delta.prefillCount == 1
			}, concurrentPDTestWait, 10*time.Millisecond)
			assert.Equal(t, stageMetrics{prefillCount: 1, decodeCount: 1, decodeErrors: 1}, delta)
		})
	}
}

// A gRPC prefill error status on concurrent P/D is a prefill failure only:
// decode was cancelled because of prefill and the client gets the prefill
// status, so no decode duration or decode error is recorded.
func TestRunConcurrentPDPrefillGRPCErrorSkipsDecodeMetrics(t *testing.T) {
	for _, tc := range []struct {
		name      string
		method    string
		streaming bool
	}{
		{name: "unary", method: vllmpb.Inference_Generate_FullMethodName},
		{name: "streaming", method: vllmpb.Inference_GenerateStream_FullMethodName, streaming: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			decodeStarted := make(chan struct{})
			prefill := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = io.ReadAll(r.Body)
				select {
				case <-decodeStarted:
				case <-r.Context().Done():
					return
				}
				grpcframe.WriteError(w, codes.Unavailable, "prefill overloaded")
			}))
			prefillURL, err := url.Parse(prefill.URL)
			require.NoError(t, err)

			decode := grpctest.NewH2CServer(t, http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
				_, _ = io.ReadAll(r.Body)
				close(decodeStarted)
				<-r.Context().Done()
			}))
			decodeURL, err := url.Parse(decode.URL)
			require.NoError(t, err)

			s := NewProxy(Config{Port: "0", DecoderURL: decodeURL})
			s.allowlistValidator = &AllowlistValidator{enabled: false}
			s.decoderProxy = s.createDecoderProxyHandler(decodeURL, false)

			generate, err := proto.Marshal(&vllmpb.GenerateRequest{
				Prompt: &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{1, 2}}},
			})
			require.NoError(t, err)
			body, err := grpcframe.FramePayload(generate)
			require.NoError(t, err)
			ctx, cancel := context.WithTimeout(t.Context(), concurrentPDTestWait)
			defer cancel()
			req := httptest.NewRequest(http.MethodPost, tc.method, bytes.NewReader(body)).WithContext(ctx)
			req.Header.Set(reqcommon.HeaderContentType, grpcframe.MediaType)

			before := snapshotStageMetrics(t)
			rec := httptest.NewRecorder()
			s.runConcurrentPD(rec, req, body, body, prefillURL.Host, constants.KVConnectorMooncake, tc.streaming, nil, nil, false)

			require.NoError(t, ctx.Err(), "decode must not wait for the client deadline")
			gotStatus, ok := grpcframe.Status(rec.Header())
			require.True(t, ok, "prefill's gRPC status must reach the client")
			assert.Equal(t, strconv.Itoa(int(codes.Unavailable)), gotStatus)
			var delta stageMetrics
			require.Eventually(t, func() bool {
				delta = snapshotStageMetrics(t).delta(before)
				return delta.prefillCount == 1
			}, concurrentPDTestWait, 10*time.Millisecond)
			assert.Equal(t, stageMetrics{prefillCount: 1, prefillErrors: 1}, delta)
		})
	}
}

// TestCloneRequestWithBodyRetriesH2CRefusedStream verifies that a request built
// with cloneRequestWithBody can be retried by Go's HTTP/2 transport when the
// upstream rejects the first stream with RST_STREAM(REFUSED_STREAM) and GOAWAY.
func TestCloneRequestWithBodyRetriesH2CRefusedStream(t *testing.T) {
	reqFrame, err := grpcframe.FramePayload([]byte("cloned-grpc-body"))
	require.NoError(t, err)
	respFrame, err := grpcframe.FramePayload([]byte("retry-ok"))
	require.NoError(t, err)

	ln, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	t.Cleanup(func() { _ = ln.Close() })

	var receivedBody atomic.Value
	var refusedCount atomic.Int32
	var servedCount atomic.Int32

	h2cProtocols := new(http.Protocols)
	h2cProtocols.SetUnencryptedHTTP2(true)
	retrySrv := &http.Server{
		Protocols:         h2cProtocols,
		ReadHeaderTimeout: 5 * time.Second,
		Handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			body, readErr := io.ReadAll(r.Body)
			if readErr != nil {
				http.Error(w, readErr.Error(), http.StatusInternalServerError)
				return
			}
			receivedBody.Store(body)
			servedCount.Add(1)
			w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write(respFrame)
			w.Header().Set(http.TrailerPrefix+grpcframe.HeaderStatus, grpcframe.StatusOK)
		}),
	}
	retryLn := newChanListener(ln.Addr())
	go func() { _ = retrySrv.Serve(retryLn) }()
	t.Cleanup(func() {
		_ = retryLn.Close()
		_ = retrySrv.Close()
	})

	// First connection rejects the first stream with REFUSED_STREAM and sends
	// GOAWAY so Go's HTTP/2 transport opens a second connection and replays the
	// request via Request.GetBody; subsequent connections are handed to retrySrv.
	testCtx := t.Context()
	go func() {
		first := true
		for {
			conn, acceptErr := ln.Accept()
			if acceptErr != nil {
				return
			}
			if first {
				first = false
				go refuseFirstH2CStream(testCtx, conn, &refusedCount)
				continue
			}
			if !retryLn.push(conn) {
				_ = conn.Close()
			}
		}
	}()

	s := NewProxy(Config{Port: "0", KVConnector: constants.KVConnectorMooncake})
	handler, err := s.prefillerProxyHandler(ln.Addr().String())
	require.NoError(t, err)

	inbound := httptest.NewRequest(http.MethodPost, "/vllm.grpc.engine.VllmEngine/Generate", bytes.NewReader([]byte("unused")))
	inbound.Header.Set(reqcommon.HeaderContentType, grpcframe.MediaType)
	cloned := cloneRequestWithBody(testCtx, inbound, reqFrame)

	w := &bufferedResponseWriter{}
	handler.ServeHTTP(w, cloned)

	assert.Equal(t, int32(1), refusedCount.Load(), "expected first stream to be refused with REFUSED_STREAM")
	assert.Equal(t, int32(1), servedCount.Load(), "expected transport to retry the request on a new connection")
	assert.Equal(t, http.StatusOK, w.statusCode)
	assert.Equal(t, reqFrame, receivedBody.Load())
	assert.Equal(t, respFrame, w.bodyBytes())
	gotStatus, ok := grpcframe.Status(w.Header())
	require.True(t, ok, "expected grpc-status trailer")
	assert.Equal(t, grpcframe.StatusOK, gotStatus)
}

// refuseFirstH2CStream performs a minimal h2c server handshake, waits for the
// client's first HEADERS frame, and replies with RST_STREAM(REFUSED_STREAM)
// followed by GOAWAY(NO_ERROR) so the client retries on a fresh connection.
func refuseFirstH2CStream(ctx context.Context, conn net.Conn, refusedCount *atomic.Int32) {
	defer func() { _ = conn.Close() }()
	stop := context.AfterFunc(ctx, func() { _ = conn.Close() })
	defer stop()
	_ = conn.SetDeadline(time.Now().Add(5 * time.Second))

	preface := make([]byte, len(http2.ClientPreface))
	if _, err := io.ReadFull(conn, preface); err != nil {
		return
	}
	fr := http2.NewFramer(conn, conn)
	if err := fr.WriteSettings(); err != nil {
		return
	}
	for {
		f, err := fr.ReadFrame()
		if err != nil {
			return
		}
		switch f := f.(type) {
		case *http2.SettingsFrame:
			if !f.IsAck() {
				_ = fr.WriteSettingsAck()
			}
		case *http2.HeadersFrame:
			refusedCount.Add(1)
			_ = fr.WriteRSTStream(f.StreamID, http2.ErrCodeRefusedStream)
			_ = fr.WriteGoAway(0, http2.ErrCodeNo, nil)
			// Keep the connection open until the client closes it so the client
			// always reads RST_STREAM and GOAWAY before EOF/RST.
			_, _ = io.Copy(io.Discard, conn)
			return
		}
	}
}

type chanListener struct {
	addr   net.Addr
	conns  chan net.Conn
	closed chan struct{}
}

func newChanListener(addr net.Addr) *chanListener {
	return &chanListener{
		addr:   addr,
		conns:  make(chan net.Conn, 4),
		closed: make(chan struct{}),
	}
}

func (l *chanListener) push(c net.Conn) bool {
	select {
	case l.conns <- c:
		return true
	case <-l.closed:
		return false
	}
}

func (l *chanListener) Accept() (net.Conn, error) {
	select {
	case c := <-l.conns:
		return c, nil
	case <-l.closed:
		return nil, net.ErrClosed
	}
}

func (l *chanListener) Close() error {
	select {
	case <-l.closed:
	default:
		close(l.closed)
	}
	return nil
}

func (l *chanListener) Addr() net.Addr { return l.addr }
