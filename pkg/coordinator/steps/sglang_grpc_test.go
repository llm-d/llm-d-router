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
	"net/http"
	"net/http/httptest"
	"strconv"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc/codes"
	"google.golang.org/protobuf/proto"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpctest"
	sglangapiv1 "github.com/llm-d/llm-d-router/pkg/common/grpc/sglang/gen/apiv1"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/kv"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

func TestGRPCAndHTTPStatusMappings(t *testing.T) {
	grpcToHTTP := []struct {
		grpcStatus string
		wantHTTP   int
	}{
		{grpcStatus: strconv.Itoa(int(codes.InvalidArgument)), wantHTTP: http.StatusBadRequest},
		{grpcStatus: strconv.Itoa(int(codes.FailedPrecondition)), wantHTTP: http.StatusBadRequest},
		{grpcStatus: strconv.Itoa(int(codes.OutOfRange)), wantHTTP: http.StatusBadRequest},
		{grpcStatus: strconv.Itoa(int(codes.Unauthenticated)), wantHTTP: http.StatusUnauthorized},
		{grpcStatus: strconv.Itoa(int(codes.PermissionDenied)), wantHTTP: http.StatusForbidden},
		{grpcStatus: strconv.Itoa(int(codes.NotFound)), wantHTTP: http.StatusNotFound},
		{grpcStatus: strconv.Itoa(int(codes.ResourceExhausted)), wantHTTP: http.StatusTooManyRequests},
		{grpcStatus: strconv.Itoa(int(codes.DeadlineExceeded)), wantHTTP: http.StatusGatewayTimeout},
		{grpcStatus: strconv.Itoa(int(codes.Internal)), wantHTTP: http.StatusBadGateway},
		{grpcStatus: strconv.Itoa(int(codes.Unavailable)), wantHTTP: http.StatusBadGateway},
		{grpcStatus: "not-a-number", wantHTTP: http.StatusBadGateway},
	}
	for _, tc := range grpcToHTTP {
		require.Equal(t, tc.wantHTTP, grpcStatusToHTTPStatus(tc.grpcStatus), "grpcStatus=%q", tc.grpcStatus)
	}

	httpToGRPC := []struct {
		httpStatus int
		wantGRPC   codes.Code
	}{
		{httpStatus: http.StatusBadRequest, wantGRPC: codes.InvalidArgument},
		{httpStatus: http.StatusUnprocessableEntity, wantGRPC: codes.InvalidArgument},
		{httpStatus: http.StatusUnauthorized, wantGRPC: codes.Unauthenticated},
		{httpStatus: http.StatusForbidden, wantGRPC: codes.PermissionDenied},
		{httpStatus: http.StatusNotFound, wantGRPC: codes.Unimplemented},
		{httpStatus: http.StatusMethodNotAllowed, wantGRPC: codes.Unimplemented},
		{httpStatus: http.StatusRequestEntityTooLarge, wantGRPC: codes.ResourceExhausted},
		{httpStatus: http.StatusTooManyRequests, wantGRPC: codes.ResourceExhausted},
		{httpStatus: http.StatusGatewayTimeout, wantGRPC: codes.DeadlineExceeded},
		{httpStatus: http.StatusBadGateway, wantGRPC: codes.Unavailable},
		{httpStatus: http.StatusServiceUnavailable, wantGRPC: codes.Unavailable},
	}
	for _, tc := range httpToGRPC {
		require.Equal(t, tc.wantGRPC, grpcframe.UpstreamHTTPStatusToCode(tc.httpStatus), "httpStatus=%d", tc.httpStatus)
	}

	errBodyToGRPC := []struct {
		code     uint32
		wantGRPC codes.Code
	}{
		{code: 0, wantGRPC: codes.Internal},
		{code: http.StatusInternalServerError, wantGRPC: codes.Internal},
		{code: http.StatusBadRequest, wantGRPC: codes.InvalidArgument},
		{code: http.StatusUnprocessableEntity, wantGRPC: codes.InvalidArgument},
		{code: http.StatusNotFound, wantGRPC: codes.NotFound},
		{code: http.StatusTooManyRequests, wantGRPC: codes.ResourceExhausted},
		{code: http.StatusServiceUnavailable, wantGRPC: codes.Unavailable},
	}
	for _, tc := range errBodyToGRPC {
		require.Equal(t, tc.wantGRPC, sglangErrorBodyGRPCCode(tc.code), "code=%d", tc.code)
	}
}

func TestRewriteDecodeFrameCachedTokens_OnlyTerminalFrames(t *testing.T) {
	ps := pipeline.NewSGLangPrefillStream(func() {}, nil)
	ps.RecordCachedTokens(0, 48)

	marshal := func(finish *sglangapiv1.FinishReason) []byte {
		framed, err := grpcframe.MarshalProto(&sglangapiv1.GenerateStreamItem{
			Item: &sglangapiv1.GenerateStreamItem_Frame{
				Frame: &sglangapiv1.GenerateResponse{
					MetaInfo: &sglangapiv1.GenerateMetaInfo{CachedTokens: 0, FinishReason: finish},
				},
			},
		})
		require.NoError(t, err)
		return framed
	}
	cachedTokens := func(framed []byte) uint32 {
		payload, err := grpcframe.ParsePayload(framed)
		require.NoError(t, err)
		var item sglangapiv1.GenerateStreamItem
		require.NoError(t, proto.Unmarshal(payload, &item))
		return item.GetFrame().GetMetaInfo().GetCachedTokens()
	}

	// A non-terminal frame is forwarded as the same slice: no copy.
	nonTerminal := marshal(nil)
	out, err := rewriteDecodeFrameCachedTokens(context.Background(), logr.Discard(), nonTerminal, ps)
	require.NoError(t, err)
	require.Same(t, &nonTerminal[0], &out[0])
	require.Equal(t, uint32(0), cachedTokens(out))
	require.Zero(t, testing.AllocsPerRun(100, func() {
		_, _ = rewriteDecodeFrameCachedTokens(context.Background(), logr.Discard(), nonTerminal, ps)
	}))

	// Without a prefill stream (decode-only), frames are also forwarded as is.
	out, err = rewriteDecodeFrameCachedTokens(context.Background(), logr.Discard(), nonTerminal, nil)
	require.NoError(t, err)
	require.Same(t, &nonTerminal[0], &out[0])

	// A malformed frame is forwarded unchanged with an error.
	malformed := []byte{0, 0, 0, 0, 1, 0xff}
	out, err = rewriteDecodeFrameCachedTokens(context.Background(), logr.Discard(), malformed, ps)
	require.Error(t, err)
	require.Equal(t, malformed, out)

	// A terminal frame gets the prefill cached_tokens.
	terminal := marshal(&sglangapiv1.FinishReason{Kind: &sglangapiv1.FinishReason_Stop{Stop: &sglangapiv1.FinishStop{}}})
	out, err = rewriteDecodeFrameCachedTokens(context.Background(), logr.Discard(), terminal, ps)
	require.NoError(t, err)
	require.Equal(t, uint32(48), cachedTokens(out))
}

func TestSGLangPrefillStreamCachedTokensPerIndex(t *testing.T) {
	ps := pipeline.NewSGLangPrefillStream(func() {}, nil)
	for _, index := range []uint32{0, 1, 7} {
		_, ok := ps.CachedTokens(index)
		require.False(t, ok, "index %d before record", index)
		_, ok = ps.PromptTokens(index)
		require.False(t, ok, "prompt tokens index %d before record", index)
	}
	ps.RecordCachedTokens(0, 10)
	ps.RecordCachedTokens(7, 70)
	ps.RecordCachedTokens(0, 11) // last value wins
	ps.RecordPromptTokens(0, 100)
	ps.RecordPromptTokens(7, 170)

	got, ok := ps.CachedTokens(0)
	require.True(t, ok)
	require.Equal(t, uint32(11), got)
	got, ok = ps.CachedTokens(7)
	require.True(t, ok)
	require.Equal(t, uint32(70), got)
	_, ok = ps.CachedTokens(1)
	require.False(t, ok)

	gotPrompt, ok := ps.PromptTokens(0)
	require.True(t, ok)
	require.Equal(t, uint32(100), gotPrompt)
	gotPrompt, ok = ps.PromptTokens(7)
	require.True(t, ok)
	require.Equal(t, uint32(170), gotPrompt)
	_, ok = ps.PromptTokens(1)
	require.False(t, ok)
}

func TestSGLangPrefillStreamLifecycle(t *testing.T) {
	parentCtx, cancelParent := context.WithCancel(context.Background())
	var prefillCancelled atomic.Bool
	prefillCtx, cancelPrefill := context.WithCancel(context.WithoutCancel(parentCtx))
	go func() {
		<-prefillCtx.Done()
		prefillCancelled.Store(true)
	}()
	stopAfter := context.AfterFunc(parentCtx, cancelPrefill)
	ps := pipeline.NewSGLangPrefillStream(cancelPrefill, stopAfter)

	// DetachRequestContext prevents parent teardown from cancelling prefill.
	ps.DetachRequestContext()
	cancelParent()
	time.Sleep(20 * time.Millisecond)
	require.False(t, prefillCancelled.Load())

	// Close explicitly cancels the prefill context.
	ps.Close()
	require.Eventually(t, prefillCancelled.Load, time.Second, 5*time.Millisecond)
}

func TestDecodeSGLangGRPC_ClassifiesTransportErrorsAsUpstreamTransport(t *testing.T) {
	// Closed gateway address triggers round-trip transport failure.
	closedSrv := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {}))
	closedURL := closedSrv.URL
	closedSrv.Close()

	gwClient := gateway.New(config.GatewayConfig{Address: closedURL})
	step, err := NewDecodeStep(gwClient, map[string]any{"kv_connector": kv.SGLang})
	require.NoError(t, err)

	rec := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:      "req-transport-1",
		GRPC:           &pipeline.SGLangGRPCRequest{Payload: []byte{}},
		ResponseWriter: rec,
	}
	execErr := step.Execute(context.Background(), reqCtx)
	require.Error(t, execErr)
	require.Equal(t, coordmetrics.ErrorCodeUpstreamTransport, coordmetrics.ClassifyErrorCode(execErr, pipeline.ClassifyOpts))

	// Truncated mid-frame response before headers commit also classifies as upstream_transport.
	truncSrv := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
		w.WriteHeader(http.StatusOK)
		// Write an incomplete 5-byte gRPC header (2 bytes) then end stream.
		_, _ = w.Write([]byte{0x00, 0x01})
	}))

	truncGW := gateway.New(config.GatewayConfig{Address: truncSrv.URL})
	truncStep, err := NewDecodeStep(truncGW, map[string]any{"kv_connector": kv.SGLang})
	require.NoError(t, err)

	rec2 := httptest.NewRecorder()
	reqCtx2 := &pipeline.RequestContext{
		RequestID:      "req-transport-2",
		GRPC:           &pipeline.SGLangGRPCRequest{Payload: []byte{}},
		ResponseWriter: rec2,
	}
	truncErr := truncStep.Execute(context.Background(), reqCtx2)
	require.Error(t, truncErr)
	require.Equal(t, coordmetrics.ErrorCodeUpstreamTransport, coordmetrics.ClassifyErrorCode(truncErr, pipeline.ClassifyOpts))
}

func TestSGLangGRPC_PrefillMMHashesHeader(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	runPrefill := func(t *testing.T, reqCtx *pipeline.RequestContext) string {
		t.Helper()
		var (
			mu        sync.Mutex
			gotHeader string
		)
		gw := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			mu.Lock()
			gotHeader = r.Header.Get(reqcommon.MMHashesHeaderKey)
			mu.Unlock()

			w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
			w.Header().Set(routing.PrefillEndpointHeader, "10.2.3.4:30000")
			w.WriteHeader(http.StatusOK)
			frameBytes, err := grpcframe.MarshalProto(&sglangapiv1.GenerateStreamItem{
				Item: &sglangapiv1.GenerateStreamItem_Frame{
					Frame: &sglangapiv1.GenerateResponse{
						MetaInfo: &sglangapiv1.GenerateMetaInfo{
							PromptTokens: 16,
							FinishReason: &sglangapiv1.FinishReason{
								Kind: &sglangapiv1.FinishReason_Stop{Stop: &sglangapiv1.FinishStop{}},
							},
						},
					},
				},
			})
			require.NoError(t, err)
			_, _ = w.Write(frameBytes)
			w.Header().Set(http.TrailerPrefix+grpcframe.HeaderStatus, grpcframe.StatusOK)
		}))

		gwClient := gateway.New(config.GatewayConfig{Address: gw.URL})
		prefillStep, err := NewPrefillStep(gwClient, map[string]any{ParamKVConnector: kv.SGLang})
		require.NoError(t, err)
		reqCtx.ResponseWriter = httptest.NewRecorder()
		require.NoError(t, prefillStep.Execute(ctx, reqCtx))
		reqCtx.ClosePrefillStream()

		mu.Lock()
		defer mu.Unlock()
		return gotHeader
	}

	marshalPayload := func(t *testing.T, pb *sglangapiv1.GenerateRequest) []byte {
		t.Helper()
		b, err := proto.Marshal(pb)
		require.NoError(t, err)
		return b
	}

	t.Run("emits_from_multimodal_entries_with_spans", func(t *testing.T) {
		payload := marshalPayload(t, &sglangapiv1.GenerateRequest{
			InputIds: &sglangapiv1.TokenIdsOrList{
				Value: &sglangapiv1.TokenIdsOrList_One{One: &sglangapiv1.TokenIds{Ids: []int64{1, 2, 3, 4}}},
			},
			MmHashes: &sglangapiv1.StringListOrList{
				Value: &sglangapiv1.StringListOrList_One{One: &sglangapiv1.StringList{Items: []string{"payload-hash"}}},
			},
		})
		reqCtx := &pipeline.RequestContext{
			RequestID: "req-sglang-ctx",
			MultimodalEntries: []pipeline.MultimodalEntry{
				{
					Modality:    reqcommon.ModalityImage,
					Hash:        "ctx-h1",
					Placeholder: pipeline.PlaceholderRange{Offset: 2, Length: 16},
				},
				{Modality: reqcommon.ModalityAudio, Hash: "ctx-h2"},
			},
			GRPC: &pipeline.SGLangGRPCRequest{Payload: payload},
		}

		got := runPrefill(t, reqCtx)
		decoded, err := reqcommon.DecodeMMHashes(got)
		require.NoError(t, err)
		require.Equal(t, []reqcommon.MMHashEntry{
			{Modality: reqcommon.ModalityImage, Hash: "ctx-h1", HasPlaceholder: true, Offset: 2, Length: 16},
			{Modality: reqcommon.ModalityAudio, Hash: "ctx-h2"},
		}, decoded)
	})

	payloadCases := []struct {
		name         string
		req          *sglangapiv1.GenerateRequest
		wantModality reqcommon.Modality
	}{
		{
			name: "inferred_image_default",
			req: &sglangapiv1.GenerateRequest{
				Text:     &sglangapiv1.StringOrList{Value: &sglangapiv1.StringOrList_One{One: "hi"}},
				MmHashes: &sglangapiv1.StringListOrList{Value: &sglangapiv1.StringListOrList_One{One: &sglangapiv1.StringList{Items: []string{"h1", "h2"}}}},
			},
			wantModality: reqcommon.ModalityImage,
		},
		{
			name: "inferred_video",
			req: &sglangapiv1.GenerateRequest{
				Text: &sglangapiv1.StringOrList{Value: &sglangapiv1.StringOrList_One{One: "hi"}},
				VideoData: &sglangapiv1.MediaInput{
					Value: &sglangapiv1.MediaInput_Item{
						Item: &sglangapiv1.MediaItem{Value: &sglangapiv1.MediaItem_Source{Source: "https://example.com/v.mp4"}},
					},
				},
				MmHashes: &sglangapiv1.StringListOrList{Value: &sglangapiv1.StringListOrList_One{One: &sglangapiv1.StringList{Items: []string{"h1", "h2"}}}},
			},
			wantModality: reqcommon.ModalityVideo,
		},
		{
			name: "inferred_audio",
			req: &sglangapiv1.GenerateRequest{
				Text: &sglangapiv1.StringOrList{Value: &sglangapiv1.StringOrList_One{One: "hi"}},
				AudioData: &sglangapiv1.MediaInput{
					Value: &sglangapiv1.MediaInput_Item{
						Item: &sglangapiv1.MediaItem{Value: &sglangapiv1.MediaItem_Source{Source: "https://example.com/a.wav"}},
					},
				},
				MmHashes: &sglangapiv1.StringListOrList{Value: &sglangapiv1.StringListOrList_One{One: &sglangapiv1.StringList{Items: []string{"h1", "h2"}}}},
			},
			wantModality: reqcommon.ModalityAudio,
		},
	}
	for _, tc := range payloadCases {
		t.Run(tc.name, func(t *testing.T) {
			reqCtx := &pipeline.RequestContext{
				RequestID: "req-sglang-" + tc.name,
				GRPC:      &pipeline.SGLangGRPCRequest{Payload: marshalPayload(t, tc.req)},
			}
			got := runPrefill(t, reqCtx)
			decoded, err := reqcommon.DecodeMMHashes(got)
			require.NoError(t, err)
			require.Equal(t, []reqcommon.MMHashEntry{
				{Modality: tc.wantModality, Hash: "h1"},
				{Modality: tc.wantModality, Hash: "h2"},
			}, decoded)
		})
	}

	t.Run("text_only_omits_header", func(t *testing.T) {
		payload := marshalPayload(t, &sglangapiv1.GenerateRequest{
			Text: &sglangapiv1.StringOrList{Value: &sglangapiv1.StringOrList_One{One: "hello"}},
		})
		reqCtx := &pipeline.RequestContext{
			RequestID: "req-sglang-text",
			GRPC:      &pipeline.SGLangGRPCRequest{Payload: payload},
		}
		require.Empty(t, runPrefill(t, reqCtx))
	})

	t.Run("oversized_entries_skip_header_without_error", func(t *testing.T) {
		entries := make([]pipeline.MultimodalEntry, reqcommon.MaxMMHashesEntries+1)
		for i := range entries {
			entries[i] = pipeline.MultimodalEntry{
				Modality: reqcommon.ModalityImage,
				Hash:     "h-" + strconv.Itoa(i),
			}
		}
		payload := marshalPayload(t, &sglangapiv1.GenerateRequest{
			Text: &sglangapiv1.StringOrList{Value: &sglangapiv1.StringOrList_One{One: "hello"}},
		})
		reqCtx := &pipeline.RequestContext{
			RequestID:         "req-sglang-oversize",
			MultimodalEntries: entries,
			GRPC:              &pipeline.SGLangGRPCRequest{Payload: payload},
		}
		require.Empty(t, runPrefill(t, reqCtx))
	})
}
