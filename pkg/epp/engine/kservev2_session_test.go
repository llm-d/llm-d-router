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
	"encoding/binary"
	"net/http"
	"slices"
	"testing"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/kservev2"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
)

func kserveV2Registry() *parsing.ParserRegistry {
	return parsing.NewParserRegistry([]fwkrh.Parser{kservev2.NewKServeV2Parser()}, logr.Discard())
}

func kserveV2Frame(t *testing.T, payload []byte) []byte {
	t.Helper()
	f, err := grpcframe.FramePayload(payload)
	require.NoError(t, err)
	return f
}

func TestSessionKServeV2_OnRequestHeaders_MethodAllowlist(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct {
		name, path string
		wantAllow  bool
	}{
		{"model_infer", "/inference.GRPCInferenceService/ModelInfer", true},
		{"model_stream_infer", "/inference.GRPCInferenceService/ModelStreamInfer", true},
		{"gateway_prefixed_model_infer", "/tenant/inference.GRPCInferenceService/ModelInfer", true},
		{"unclaimed_server_live_denied", "/inference.GRPCInferenceService/ServerLive", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			ctx := t.Context()
			sess := NewSession(ctx, SessionDeps{Director: &mockRequestDirector{}, ParserRegistry: kserveV2Registry()})
			defer sess.Close(ctx)
			_, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{Method: http.MethodPost, Path: tc.path, HasBody: true, Headers: map[string]string{":method": http.MethodPost, ":path": tc.path, "content-type": grpcframe.MediaType}})
			if tc.wantAllow {
				require.NoError(t, err)
				return
			}
			assert.Equal(t, errcommon.Forbidden, errcommon.CanonicalCode(err))
			assert.Empty(t, sess.TargetEndpoint)
		})
	}
}

func TestSessionKServeV2_OnRequestBodyAndResponseHeaders(t *testing.T) {
	t.Parallel()
	// ModelInferRequest: model_name="orig", input_ids INT32 [1,2] raw LE [10,20].
	reqFrame := kserveV2Frame(t, []byte{0x0a, 0x04, 'o', 'r', 'i', 'g', 0x2a, 0x16, 0x0a, 0x09, 'i', 'n', 'p', 'u', 't', '_', 'i', 'd', 's', 0x12, 0x05, 'I', 'N', 'T', '3', '2', 0x1a, 0x02, 0x01, 0x02, 0x3a, 0x08, 0x0a, 0x00, 0x00, 0x00, 0x14, 0x00, 0x00, 0x00})
	for _, tc := range []struct {
		name, path   string
		wantStream   bool
		wantBodyMode BodyMode
	}{
		{"unary_opaque_and_rewrites_frame", "/inference.GRPCInferenceService/ModelInfer", false, BodyModeOpaque},
		{"stream_mode_and_rewrites_frame", "/inference.GRPCInferenceService/ModelStreamInfer", true, BodyModeStream},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			ctx := logutil.NewTestLoggerIntoContext(t.Context())
			sess := NewSession(ctx, SessionDeps{Director: newTrustedCallerTestDirector(t, reqcommon.BodyFieldsSanitizationPolicyStrip, nil), ParserRegistry: kserveV2Registry()})
			defer sess.Close(ctx)
			_, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{Method: http.MethodPost, Path: tc.path, HasBody: true, Headers: map[string]string{":method": http.MethodPost, ":path": tc.path, "content-type": grpcframe.MediaType, metadata.ModelNameRewriteKey: "backend-trt"}})
			require.NoError(t, err)
			decision, err := sess.OnRequestBody(sess.CallContext(), reqFrame, nil)
			require.NoError(t, err)
			require.NotEmpty(t, decision.MutatedBody)
			assert.Equal(t, tc.wantStream, sess.ModelServerStreaming)
			inner, err := parsers.ParseUnaryFrame(decision.MutatedBody)
			require.NoError(t, err)
			assert.Equal(t, uint32(len(inner)), binary.BigEndian.Uint32(decision.MutatedBody[1:grpcframe.HeaderLen]))
			parsed, err := kservev2.NewKServeV2Parser().ParseRequest(ctx, decision.MutatedBody, map[string]string{parsers.MethodPathKey: tc.path})
			require.NoError(t, err)
			assert.Equal(t, "backend-trt", parsed.Body.Model)
			assert.Equal(t, []uint32{10, 20}, parsed.Body.Generate.TokenIDs)
			respAction := sess.OnResponseHeaders(ctx, ResponseHeadersInput{StatusCode: http.StatusOK, Headers: map[string]string{":status": "200", reqcommon.HeaderContentType: grpcframe.MediaType}})
			assert.Equal(t, tc.wantBodyMode, respAction.BodyMode)
			assert.False(t, respAction.LengthChanges)
		})
	}
}

func TestSessionKServeV2_OnResponseBodyChunk_SplitAndCoalescedFrames(t *testing.T) {
	t.Parallel()
	ctx := logutil.NewTestLoggerIntoContext(t.Context())
	valid, errOnly := kserveV2Frame(t, []byte{0x12, 0x03, 0x0a, 0x01, 'm'}), kserveV2Frame(t, []byte{0x0a, 0x03, 'o', 'o', 'm'})
	mixedErr, unknownF3 := kserveV2Frame(t, []byte{0x0a, 0x03, 'e', 'r', 'r', 0x12, 0x03, 0x0a, 0x01, 'm'}), kserveV2Frame(t, []byte{0x12, 0x03, 0x0a, 0x01, 'm', 0x1a, 0x00})
	combined := slices.Concat(valid, errOnly, mixedErr, unknownF3, valid)
	sess := NewSession(ctx, SessionDeps{ParserRegistry: kserveV2Registry(), Director: &noopDirector{}})
	sess.Request.Headers = map[string]string{":path": "/inference.GRPCInferenceService/ModelStreamInfer"}
	sess.Response.Headers = map[string]string{reqcommon.HeaderContentType: grpcframe.MediaType}
	sess.SchedulingRequest = &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID}
	sess.ModelServerStreaming = true

	cut1, cut2 := len(valid)+2, len(valid)+len(errOnly)+len(mixedErr)+3
	sess.OnResponseBodyChunk(ctx, combined[:cut1], false)
	assert.Equal(t, 1, sess.StreamedEvents)
	sess.OnResponseBodyChunk(ctx, combined[cut1:cut2], false)
	assert.Equal(t, 1, sess.StreamedEvents)
	sess.OnResponseBodyChunk(ctx, combined[cut2:], false)
	sess.OnResponseBodyChunk(ctx, nil, true)
	assert.Equal(t, 3, sess.StreamedEvents)
	assert.Equal(t, fwkrequest.Usage{}, sess.Usage)
	assert.True(t, sess.ResponseComplete())
}
