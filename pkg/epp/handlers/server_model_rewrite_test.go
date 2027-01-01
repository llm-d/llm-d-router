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

package handlers

import (
	"bytes"
	"context"
	"fmt"
	"slices"
	"strings"
	"testing"

	"cloud.google.com/go/aiplatform/apiv1beta1/aiplatformpb"
	configPb "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/go-logr/logr"
	"github.com/google/go-cmp/cmp"
	"github.com/stretchr/testify/require"
	"google.golang.org/genproto/googleapis/api/httpbody"
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/testing/protocmp"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpctest"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vertexai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vllminference"
	eppmetrics "github.com/llm-d/llm-d-router/pkg/epp/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
)

const (
	modelRewriteRequestBody = `{"model":"llama","messages":[{"role":"user","content":"hi"}],"stream":true}`

	// modelRewriteTarget is the internal backend name an InferenceModelRewrite rule
	// picks and modelRewriteIncoming is the name the client asked for.
	modelRewriteTarget   = "llama-canary"
	modelRewriteIncoming = "llama"

	modelRewriteUpstreamStream = "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"" + modelRewriteTarget + "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\n" +
		"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"" + modelRewriteTarget + "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n" +
		"data: [DONE]\n\n"

	modelRewriteClientStream = "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"" + modelRewriteIncoming + "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\n" +
		"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"" + modelRewriteIncoming + "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n" +
		"data: [DONE]\n\n"
)

type modelRewriteDirector struct {
	mockDirector
}

func (d *modelRewriteDirector) HandleRequest(_ context.Context, reqCtx *requestcontrol.RequestContext, body *fwkrequest.InferenceRequestBody) (*requestcontrol.RequestContext, error) {
	reqCtx.IncomingModelName = modelRewriteIncoming
	reqCtx.TargetModelName = modelRewriteTarget
	if body != nil {
		reqCtx.SchedulingRequest = &fwksched.InferenceRequest{Body: body}
	}
	return reqCtx, nil
}

// modelRewriteSameNameDirector models a deployment without an InferenceModelRewrite
// rule: the rewrite names are equal and non-empty, which is the case the early return
// in rewriteStreamedModelName has to cover.
type modelRewriteSameNameDirector struct {
	mockDirector
}

func (d *modelRewriteSameNameDirector) HandleRequest(_ context.Context, reqCtx *requestcontrol.RequestContext, _ *fwkrequest.InferenceRequestBody) (*requestcontrol.RequestContext, error) {
	reqCtx.IncomingModelName = modelRewriteIncoming
	reqCtx.TargetModelName = modelRewriteIncoming
	return reqCtx, nil
}

func modelRewriteResponseBody(body []byte, endOfStream bool) *extProcPb.ProcessingRequest {
	return &extProcPb.ProcessingRequest{
		Request: &extProcPb.ProcessingRequest_ResponseBody{
			ResponseBody: &extProcPb.HttpBody{Body: body, EndOfStream: endOfStream},
		},
	}
}

// modelRewriteReqs builds the ext_proc message sequence for one streamed response
// whose body is cut into two chunks at cut. cut <= 0 keeps the body in one chunk.
func modelRewriteReqs(cut int) []*extProcPb.ProcessingRequest {
	reqs := []*extProcPb.ProcessingRequest{
		newRequestHeaders(map[string]string{":path": "/v1/chat/completions", "content-type": "application/json"}),
		{Request: &extProcPb.ProcessingRequest_RequestBody{
			RequestBody: &extProcPb.HttpBody{Body: []byte(modelRewriteRequestBody), EndOfStream: true},
		}},
		{Request: &extProcPb.ProcessingRequest_ResponseHeaders{
			ResponseHeaders: &extProcPb.HttpHeaders{Headers: &configPb.HeaderMap{Headers: []*configPb.HeaderValue{
				{Key: ":status", RawValue: []byte("200")},
				{Key: "content-type", RawValue: []byte("text/event-stream")},
			}}},
		}},
	}
	stream := []byte(modelRewriteUpstreamStream)
	if cut <= 0 || cut >= len(stream) {
		return append(reqs, modelRewriteResponseBody(stream, true))
	}
	return append(reqs, modelRewriteResponseBody(stream[:cut], false), modelRewriteResponseBody(stream[cut:], true))
}

// forwardedBody concatenates the streamed response bodies the EPP sent back.
// forwardedBodies returns one entry per streamed response body the EPP sent back, so a
// test can see where a chunk was held rather than only the concatenated stream.
func forwardedBodies(resps []*extProcPb.ProcessingResponse) []string {
	var out []string
	for _, resp := range resps {
		body := resp.GetResponseBody()
		if body == nil {
			continue
		}
		out = append(out, string(body.GetResponse().GetBodyMutation().GetStreamedResponse().GetBody()))
	}
	return out
}

func forwardedBody(resps []*extProcPb.ProcessingResponse) []byte {
	var out []byte
	for _, resp := range resps {
		body := resp.GetResponseBody()
		if body == nil {
			continue
		}
		out = append(out, body.GetResponse().GetBodyMutation().GetStreamedResponse().GetBody()...)
	}
	return out
}

func runModelRewrite(t *testing.T, cut int) []byte {
	t.Helper()

	srv := &replayProcessServer{ctx: logutil.NewTestLoggerIntoContext(t.Context()), reqs: modelRewriteReqs(cut)}
	server := newTestStreamingServer(engine.Dependencies{
		Director:       &modelRewriteDirector{},
		ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard()),
	})
	require.NoError(t, server.Process(srv))
	return forwardedBody(srv.sentResponses)
}

// A streamed response keeps the client-facing model name wherever Envoy splits the
// body: the rewrite must not depend on the pattern arriving inside one chunk.
func TestStreamedResponseRewritesModelNameAcrossChunkBoundary(t *testing.T) {
	eppmetrics.Register()
	eppmetrics.Reset()
	t.Cleanup(eppmetrics.Reset)

	require.Equal(t, modelRewriteClientStream, string(runModelRewrite(t, 0)), "single chunk")

	var leaks []string
	for cut := 1; cut < len(modelRewriteUpstreamStream); cut++ {
		if got := string(runModelRewrite(t, cut)); got != modelRewriteClientStream {
			leaks = append(leaks, fmt.Sprintf("cut %d: %q", cut, got))
		}
	}
	require.Empty(t, leaks, "stream leaked the target model name when the body was split at these offsets")
}

// The carry holds back only bytes that could still become a model-name occurrence,
// so a body that is forwarded without a rewrite on the way still arrives intact.
func TestStreamedResponseWithoutModelRewriteForwardsEveryByte(t *testing.T) {
	eppmetrics.Register()
	eppmetrics.Reset()
	t.Cleanup(eppmetrics.Reset)

	stream := []byte(modelRewriteUpstreamStream)
	for cut := 1; cut < len(stream); cut++ {
		reqs := modelRewriteReqs(cut)
		srv := &replayProcessServer{ctx: logutil.NewTestLoggerIntoContext(t.Context()), reqs: reqs}
		// Equal names: the rewrite is a no-op, so each chunk must be forwarded as it arrived.
		server := newTestStreamingServer(engine.Dependencies{
			Director:       &modelRewriteSameNameDirector{},
			ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard()),
		})
		require.NoError(t, server.Process(srv))
		require.Equal(t, []string{string(stream[:cut]), string(stream[cut:])}, forwardedBodies(srv.sentResponses), "cut %d", cut)
	}
}

// A streamed body can end on the trailers rather than on an end-of-stream body chunk.
// The held-back prefix must still be forwarded instead of being dropped with the request.
func TestStreamedResponseFlushesModelRewriteCarryBeforeTrailers(t *testing.T) {
	eppmetrics.Register()
	eppmetrics.Reset()
	t.Cleanup(eppmetrics.Reset)

	// Ending the body one byte into the model-name occurrence leaves that byte held back.
	cut := strings.Index(modelRewriteUpstreamStream, `"model":"`) + 1
	reqs := modelRewriteReqs(cut)
	reqs = reqs[:len(reqs)-1]
	reqs = append(reqs, &extProcPb.ProcessingRequest{
		Request: &extProcPb.ProcessingRequest_ResponseTrailers{
			ResponseTrailers: &extProcPb.HttpTrailers{},
		},
	})

	srv := &replayProcessServer{ctx: logutil.NewTestLoggerIntoContext(t.Context()), reqs: reqs}
	server := newTestStreamingServer(engine.Dependencies{
		Director:       &modelRewriteDirector{},
		ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard()),
	})
	require.NoError(t, server.Process(srv))

	require.Equal(t, modelRewriteUpstreamStream[:cut], string(forwardedBody(srv.sentResponses)))
}

// A streamed response without a content-type header may hold a trailing quote
// before ResponseTrailers supplies grpc-status. Switching off rewriting on that
// trailer must flush the held bytes rather than dropping them.
func TestStreamedResponseFlushesModelRewriteCarryBeforeGRPCStatusTrailer(t *testing.T) {
	eppmetrics.Register()
	eppmetrics.Reset()
	t.Cleanup(eppmetrics.Reset)

	cut := strings.Index(modelRewriteUpstreamStream, `"model":"`) + 1
	reqs := []*extProcPb.ProcessingRequest{
		newRequestHeaders(map[string]string{
			":path":                     reqcommon.PathChatCompletions,
			reqcommon.HeaderContentType: reqcommon.ContentTypeJSON,
		}),
		{Request: &extProcPb.ProcessingRequest_RequestBody{
			RequestBody: &extProcPb.HttpBody{Body: []byte(modelRewriteRequestBody), EndOfStream: true},
		}},
		{Request: &extProcPb.ProcessingRequest_ResponseHeaders{
			ResponseHeaders: &extProcPb.HttpHeaders{Headers: &configPb.HeaderMap{Headers: []*configPb.HeaderValue{
				{Key: reqcommon.PseudoHeaderStatus, RawValue: []byte("200")},
			}}},
		}},
		modelRewriteResponseBody([]byte(modelRewriteUpstreamStream[:cut]), false),
		{Request: &extProcPb.ProcessingRequest_ResponseTrailers{
			ResponseTrailers: &extProcPb.HttpTrailers{Trailers: &configPb.HeaderMap{Headers: []*configPb.HeaderValue{
				{Key: grpcframe.HeaderStatus, RawValue: []byte(grpcframe.StatusOK)},
			}}},
		}},
	}

	srv := &replayProcessServer{ctx: logutil.NewTestLoggerIntoContext(t.Context()), reqs: reqs}
	server := newTestStreamingServer(engine.Dependencies{
		Director:       &modelRewriteDirector{},
		ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard()),
	})
	require.NoError(t, server.Process(srv))

	require.Equal(t, []string{modelRewriteUpstreamStream[:cut-1], `"`}, forwardedBodies(srv.sentResponses))
}

// gRPC frames carry a 5-byte length prefix and protobuf varints, so running raw
// JSON model-name byte replacement or quote carry-buffering on them corrupts the
// wire framing.
func TestProcess_SkipsModelNameRewriteForGRPCResponses(t *testing.T) {
	eppmetrics.Register()
	eppmetrics.Reset()
	t.Cleanup(eppmetrics.Reset)

	vllmReq := grpctest.Frame(t, &vllmpb.GenerateRequest{
		Model:  modelRewriteIncoming,
		Prompt: &vllmpb.GenerateRequest_Text{Text: "hello"},
	})
	vllmRespTrailingQuote := &vllmpb.GenerateResponse{
		Outputs: &vllmpb.SequenceOutput{Text: `quote:"`},
	}
	trailingQuoteFrame := grpctest.Frame(t, vllmRespTrailingQuote)
	require.Equal(t, byte('"'), trailingQuoteFrame[len(trailingQuoteFrame)-1],
		"serialized frame must end with quote byte to exercise carry suppression")

	vllmRespWithModelText := &vllmpb.GenerateResponse{
		Outputs: &vllmpb.SequenceOutput{
			Text:      `{"model":"` + modelRewriteTarget + `"}`,
			NumTokens: 1,
		},
	}

	vertexReq := grpctest.Frame(t, &aiplatformpb.ChatCompletionsRequest{
		HttpBody: &httpbody.HttpBody{
			ContentType: reqcommon.ContentTypeJSON,
			Data:        []byte(`{"model":"` + modelRewriteIncoming + `","messages":[{"role":"user","content":"hi"}]}`),
		},
	})
	vertexResp := &httpbody.HttpBody{
		ContentType: reqcommon.ContentTypeJSON,
		Data:        []byte(`{"id":"1","model":"` + modelRewriteTarget + `","choices":[]}`),
	}

	registry := parsing.NewParserRegistry([]fwkrh.Parser{
		vllminference.NewVllmInferenceParser(),
		vertexai.NewVertexAIParser(),
	}, logr.Discard())

	tests := []struct {
		name        string
		reqHeaders  map[string]string
		reqBody     []byte
		respHeaders []*configPb.HeaderValue
		chunks      [][]byte
		wantMsgs    []proto.Message
	}{
		{
			name: "unary_vllm_generate",
			reqHeaders: map[string]string{
				":path":                     vllmpb.Inference_Generate_FullMethodName,
				reqcommon.HeaderContentType: grpcframe.MediaType,
			},
			reqBody: vllmReq,
			respHeaders: []*configPb.HeaderValue{
				{Key: reqcommon.PseudoHeaderStatus, RawValue: []byte("200")},
				{Key: reqcommon.HeaderContentType, RawValue: []byte(grpcframe.MediaType)},
			},
			chunks:   [][]byte{grpctest.Frame(t, vllmRespWithModelText)},
			wantMsgs: []proto.Message{vllmRespWithModelText},
		},
		{
			name: "streaming_vllm_generate_stream",
			reqHeaders: map[string]string{
				":path":                     vllmpb.Inference_GenerateStream_FullMethodName,
				reqcommon.HeaderContentType: grpcframe.MediaType,
			},
			reqBody: vllmReq,
			respHeaders: []*configPb.HeaderValue{
				{Key: reqcommon.PseudoHeaderStatus, RawValue: []byte("200")},
				{Key: reqcommon.HeaderContentType, RawValue: []byte(grpcframe.MediaType + "+proto")},
			},
			chunks:   [][]byte{trailingQuoteFrame, grpctest.Frame(t, vllmRespWithModelText)},
			wantMsgs: []proto.Message{vllmRespTrailingQuote, vllmRespWithModelText},
		},
		{
			name: "streaming_vllm_te_trailers_without_content_type",
			reqHeaders: map[string]string{
				":path":            vllmpb.Inference_GenerateStream_FullMethodName,
				grpcframe.HeaderTE: "trailers",
			},
			reqBody: vllmReq,
			respHeaders: []*configPb.HeaderValue{
				{Key: reqcommon.PseudoHeaderStatus, RawValue: []byte("200")},
			},
			chunks:   [][]byte{trailingQuoteFrame, grpctest.Frame(t, vllmRespWithModelText)},
			wantMsgs: []proto.Message{vllmRespTrailingQuote, vllmRespWithModelText},
		},
		{
			name: "unary_vertexai_httpbody",
			reqHeaders: map[string]string{
				":path":                     "/google.cloud.aiplatform.v1beta1.PredictionService/ChatCompletions",
				reqcommon.HeaderContentType: grpcframe.MediaType,
			},
			reqBody: vertexReq,
			respHeaders: []*configPb.HeaderValue{
				{Key: reqcommon.PseudoHeaderStatus, RawValue: []byte("200")},
				{Key: reqcommon.HeaderContentType, RawValue: []byte(grpcframe.MediaType)},
			},
			chunks:   [][]byte{grpctest.Frame(t, vertexResp)},
			wantMsgs: []proto.Message{vertexResp},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			reqs := []*extProcPb.ProcessingRequest{
				newRequestHeaders(tc.reqHeaders),
				{Request: &extProcPb.ProcessingRequest_RequestBody{
					RequestBody: &extProcPb.HttpBody{Body: tc.reqBody, EndOfStream: true},
				}},
				{Request: &extProcPb.ProcessingRequest_ResponseHeaders{
					ResponseHeaders: &extProcPb.HttpHeaders{Headers: &configPb.HeaderMap{Headers: tc.respHeaders}},
				}},
			}
			for _, chunk := range tc.chunks {
				reqs = append(reqs, modelRewriteResponseBody(chunk, false))
			}
			reqs = append(reqs, &extProcPb.ProcessingRequest{
				Request: &extProcPb.ProcessingRequest_ResponseTrailers{
					ResponseTrailers: &extProcPb.HttpTrailers{Trailers: &configPb.HeaderMap{Headers: []*configPb.HeaderValue{
						{Key: grpcframe.HeaderStatus, RawValue: []byte(grpcframe.StatusOK)},
					}}},
				},
			})

			srv := &replayProcessServer{ctx: logutil.NewTestLoggerIntoContext(t.Context()), reqs: reqs}
			server := newTestStreamingServer(engine.Dependencies{
				Director:       &modelRewriteDirector{},
				ParserRegistry: registry,
			})
			require.NoError(t, server.Process(srv))

			gotChunks := forwardedBodies(srv.sentResponses)
			require.Len(t, gotChunks, len(tc.chunks), "gRPC response chunks must forward without carry buffering or extra trailer flush")
			for i, wantChunk := range tc.chunks {
				require.Equal(t, wantChunk, []byte(gotChunks[i]), "chunk %d bytes must remain unmodified", i)

				payload, err := grpcframe.ParsePayload([]byte(gotChunks[i]))
				require.NoError(t, err, "chunk %d must remain a valid gRPC frame", i)
				gotMsg := tc.wantMsgs[i].ProtoReflect().New().Interface()
				require.NoError(t, proto.Unmarshal(payload, gotMsg))
				require.Empty(t, cmp.Diff(tc.wantMsgs[i], gotMsg, protocmp.Transform()))
			}
		})
	}
}

func TestProcess_SkipsModelNameRewriteForBinaryAndCompressedHTTPResponses(t *testing.T) {
	eppmetrics.Register()
	eppmetrics.Reset()
	t.Cleanup(eppmetrics.Reset)

	nonStreamReq := []byte(`{"model":"` + modelRewriteIncoming + `","input":"hello"}`)
	streamReq := []byte(`{"model":"` + modelRewriteIncoming + `","input":"hello","stream_format":"audio"}`)
	chunk1 := []byte("\x00\x01binary-audio\"")
	chunk2 := []byte(`{"model":"` + modelRewriteTarget + `"}` + "\xff\xfe")
	combined := string(chunk1) + string(chunk2)

	tests := []struct {
		name        string
		reqBody     []byte
		respHeaders []*configPb.HeaderValue
		wantChunks  []string
	}{
		{
			name:    "audio_mpeg_non_streaming",
			reqBody: nonStreamReq,
			respHeaders: []*configPb.HeaderValue{
				{Key: reqcommon.PseudoHeaderStatus, RawValue: []byte("200")},
				{Key: reqcommon.HeaderContentType, RawValue: []byte("audio/mpeg")},
			},
			wantChunks: []string{combined},
		},
		{
			name:    "audio_pcm_streaming",
			reqBody: streamReq,
			respHeaders: []*configPb.HeaderValue{
				{Key: reqcommon.PseudoHeaderStatus, RawValue: []byte("200")},
				{Key: reqcommon.HeaderContentType, RawValue: []byte("audio/pcm")},
			},
			wantChunks: []string{string(chunk1), string(chunk2)},
		},
		{
			name:    "octet_stream_non_streaming",
			reqBody: nonStreamReq,
			respHeaders: []*configPb.HeaderValue{
				{Key: reqcommon.PseudoHeaderStatus, RawValue: []byte("200")},
				{Key: reqcommon.HeaderContentType, RawValue: []byte("application/octet-stream")},
			},
			wantChunks: []string{combined},
		},
		{
			name:    "gzip_json_non_streaming",
			reqBody: nonStreamReq,
			respHeaders: []*configPb.HeaderValue{
				{Key: reqcommon.PseudoHeaderStatus, RawValue: []byte("200")},
				{Key: reqcommon.HeaderContentType, RawValue: []byte(reqcommon.ContentTypeJSON)},
				{Key: reqcommon.HeaderContentEncoding, RawValue: []byte("gzip")},
			},
			wantChunks: []string{combined},
		},
		{
			name:    "duplicate_content_encoding_gzip_then_identity",
			reqBody: nonStreamReq,
			respHeaders: []*configPb.HeaderValue{
				{Key: reqcommon.PseudoHeaderStatus, RawValue: []byte("200")},
				{Key: reqcommon.HeaderContentType, RawValue: []byte(reqcommon.ContentTypeJSON)},
				{Key: reqcommon.HeaderContentEncoding, RawValue: []byte("gzip")},
				{Key: reqcommon.HeaderContentEncoding, RawValue: []byte("identity")},
			},
			wantChunks: []string{combined},
		},
		{
			name:    "duplicate_content_type_audio_then_json",
			reqBody: nonStreamReq,
			respHeaders: []*configPb.HeaderValue{
				{Key: reqcommon.PseudoHeaderStatus, RawValue: []byte("200")},
				{Key: reqcommon.HeaderContentType, RawValue: []byte("audio/mpeg")},
				{Key: reqcommon.HeaderContentType, RawValue: []byte(reqcommon.ContentTypeJSON)},
			},
			wantChunks: []string{combined},
		},
	}

	registry := parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard())
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			reqs := []*extProcPb.ProcessingRequest{
				newRequestHeaders(map[string]string{
					":path":                     reqcommon.PathAudioSpeech,
					reqcommon.HeaderContentType: reqcommon.ContentTypeJSON,
				}),
				{Request: &extProcPb.ProcessingRequest_RequestBody{
					RequestBody: &extProcPb.HttpBody{Body: tc.reqBody, EndOfStream: true},
				}},
				{Request: &extProcPb.ProcessingRequest_ResponseHeaders{
					ResponseHeaders: &extProcPb.HttpHeaders{Headers: &configPb.HeaderMap{Headers: tc.respHeaders}},
				}},
				modelRewriteResponseBody(chunk1, false),
				modelRewriteResponseBody(chunk2, true),
			}

			srv := &replayProcessServer{ctx: logutil.NewTestLoggerIntoContext(t.Context()), reqs: reqs}
			server := newTestStreamingServer(engine.Dependencies{
				Director:       &modelRewriteDirector{},
				ParserRegistry: registry,
			})
			require.NoError(t, server.Process(srv))
			require.Equal(t, tc.wantChunks, forwardedBodies(srv.sentResponses))
		})
	}
}

// A JSON response too large for the session to hold back goes to Envoy before
// its end, so a response that never ends does not stay in the EPP.
func TestLargeJSONResponseIsForwardedBeforeItsEnd(t *testing.T) {
	const head = `{"model":"` + modelRewriteTarget + `","data":["`
	chunk := bytes.Repeat([]byte("x"), 1<<20)
	for name, chunks := range map[string]int{
		"buffered_for_the_parser": 1,
		"over_the_buffer_limit":   engine.DefaultMaxRequestBodySize/len(chunk) + 1,
	} {
		t.Run(name, func(t *testing.T) {
			reqs := append([]*extProcPb.ProcessingRequest{
				newRequestHeaders(map[string]string{":path": "/v1/chat/completions", "content-type": "application/json"}),
				{Request: &extProcPb.ProcessingRequest_RequestBody{
					RequestBody: &extProcPb.HttpBody{Body: []byte(`{"model":"llama","messages":[{"role":"user","content":"hi"}]}`), EndOfStream: true},
				}},
				{Request: &extProcPb.ProcessingRequest_ResponseHeaders{
					ResponseHeaders: &extProcPb.HttpHeaders{Headers: &configPb.HeaderMap{Headers: []*configPb.HeaderValue{
						{Key: ":status", RawValue: []byte("200")},
						{Key: "content-type", RawValue: []byte("application/json")},
					}}},
				}},
				modelRewriteResponseBody([]byte(head), false),
			}, slices.Repeat([]*extProcPb.ProcessingRequest{modelRewriteResponseBody(chunk, false)}, chunks)...)
			srv := &replayProcessServer{ctx: logutil.NewTestLoggerIntoContext(t.Context()), reqs: reqs}
			server := newTestStreamingServer(engine.Dependencies{
				Director:       &modelRewriteDirector{},
				ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard()),
			})
			require.NoError(t, server.Process(srv))

			want := append([]byte(`{"model":"`+modelRewriteIncoming+`","data":["`), bytes.Repeat([]byte("x"), chunks*len(chunk))...)
			require.True(t, bytes.Equal(want, forwardedBody(srv.sentResponses)), "Envoy did not receive every byte the pod sent")
		})
	}
}
