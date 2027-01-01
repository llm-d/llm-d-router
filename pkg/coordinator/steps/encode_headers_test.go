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
	"net/http"
	"net/url"
	"testing"

	"github.com/stretchr/testify/require"
	"google.golang.org/grpc/codes"
	"google.golang.org/protobuf/proto"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpctest"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vllminference"
)

// runEncodeCall runs the encode step for req and returns the headers and the
// body of each call that reached the gateway. refuse makes the gateway answer
// like an EPP that needs the body.
func runEncodeCall(t *testing.T, req *vllmpb.GenerateRequest, refuse bool, opts ...gateway.Option) (headers []http.Header, bodies [][]byte) {
	t.Helper()
	server := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := grpcframe.ReadMessage(r.Body, grpcframe.MaxPayloadLen)
		if err != nil {
			t.Error(err)
			return
		}
		headers, bodies = append(headers, r.Header.Clone()), append(bodies, body)
		if refuse && r.Header.Get(reqcommon.MMHashesHeaderKey) != "" {
			w.Header().Set(reqcommon.BodyRequiredHeaderKey, "true")
			grpcframe.WriteError(w, codes.FailedPrecondition, "request body required")
			return
		}
		grpctest.WriteFrames(t, w, grpctest.DefaultVLLMResponse())
	}))
	step, err := NewEncodeStep(gateway.New(config.GatewayConfig{Address: server.URL}, opts...), nil)
	require.NoError(t, err)
	reqCtx := &pipeline.RequestContext{GRPC: &pipeline.VLLMGRPCRequest{Req: scanTestVLLMRequest(t, req)}}
	require.NoError(t, step.Execute(t.Context(), reqCtx))
	return headers, bodies
}

func encodeCallRequest(media ...*vllmpb.MediaItem) *vllmpb.GenerateRequest {
	return &vllmpb.GenerateRequest{
		Model: "base", LoraName: "adapter", Media: media,
		Prompt:   &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{1, 9, 9, 2}}},
		Stopping: &vllmpb.StoppingCriteria{MaxNewTokens: 50},
	}
}

var (
	rawImage = &vllmpb.MediaItem{Modality: vllmpb.Modality_MODALITY_IMAGE, Uuid: "raw-1", Source: &vllmpb.MediaItem_RawBytes{RawBytes: []byte("pixels")}}
	features = &vllmpb.MediaItem{Modality: vllmpb.Modality_MODALITY_AUDIO, Source: &vllmpb.MediaItem_Features{Features: &vllmpb.PreprocessedMediaFeatures{
		Identifier: "adapter-hash", MmHash: proto.String("hash"), Offset: 1, Length: 2,
	}}}
	imageURL = &vllmpb.MediaItem{Modality: vllmpb.Modality_MODALITY_IMAGE, Uuid: "url-2", Source: &vllmpb.MediaItem_Url{Url: "https://example.com/a.png"}}
)

// The EPP gets the same hashes, model and limits from the headers of an encode
// call as from its body.
func TestEncodeCallHeadersMatchBody(t *testing.T) {
	headers, bodies := runEncodeCall(t, encodeCallRequest(rawImage, features, imageURL), false)
	require.Len(t, headers, 1)
	parser := vllminference.NewVllmInferenceParser()
	path := map[string]string{":path": vllmpb.Inference_Generate_FullMethodName}
	fromBody, err := parser.ParseRequest(t.Context(), bodies[0], path)
	require.NoError(t, err)
	path[reqcommon.MMHashesHeaderKey] = headers[0].Get(reqcommon.MMHashesHeaderKey)
	path[reqcommon.RequestModelHeaderKey] = headers[0].Get(reqcommon.RequestModelHeaderKey)
	fromHeaders, err := parser.ParseRequestHeaders(t.Context(), path)
	require.NoError(t, err)

	require.Equal(t, map[string][]string{"image": {"raw-1", "url-2"}, "audio": {"adapter-hash"}}, fromHeaders.Body.Generate.Features.MMHashes)
	require.Equal(t, fromBody.Body.Generate.Features.MMHashes, fromHeaders.Body.Generate.Features.MMHashes)
	require.Equal(t, "adapter", fromHeaders.Body.Model)
	require.Equal(t, fromBody.Body.Model, fromHeaders.Body.Model)
	require.Equal(t, fromBody.Body.MaxOutputTokens, fromHeaders.Body.MaxOutputTokens)
	require.Equal(t, fromBody.Body.Stream, fromHeaders.Body.Stream)
	require.Equal(t, fromBody.Body.HasMedia, fromHeaders.Body.HasMedia)
}

// An EPP that needs the body gets the same call again, without the headers that
// stand in for it.
func TestEncodeCallSentAgainWithBody(t *testing.T) {
	headers, bodies := runEncodeCall(t, encodeCallRequest(rawImage), true)
	require.Len(t, headers, 2)
	require.Equal(t, "image:raw-1", headers[0].Get(reqcommon.MMHashesHeaderKey))
	require.Empty(t, headers[1].Get(reqcommon.MMHashesHeaderKey))
	require.Empty(t, headers[1].Get(reqcommon.RequestModelHeaderKey))
	require.Equal(t, bodies[0], bodies[1])
}

// The proof covers both headers and not the body, which the EPP may not see.
func TestEncodeCallHeadersAreSigned(t *testing.T) {
	auth, err := reqcommon.NewTrustedCallerAuth([][]byte{make([]byte, reqcommon.MinTrustedCallerAuthKeyLen)}, 0)
	require.NoError(t, err)
	headers, _ := runEncodeCall(t, encodeCallRequest(rawImage), false, gateway.WithTrustedCallerAuth(auth))
	require.Len(t, headers, 1)
	signed, err := auth.VerifyRoutingHeadersDigest(headers[0].Get(reqcommon.TrustedRoutingAuthHeaderKey), gateway.PhaseEncode, nil)
	require.NoError(t, err)
	require.Equal(t, url.Values{reqcommon.MMHashesHeaderKey: {"image:raw-1"}, reqcommon.RequestModelHeaderKey: {"adapter"}}, signed)
}

// A call that the headers cannot describe in full goes without them.
func TestEncodeCallWithoutHeaders(t *testing.T) {
	twoSequences := encodeCallRequest(rawImage)
	twoSequences.Sampling = &vllmpb.RandomSampling{NumSequences: 2}
	spaced := encodeCallRequest(rawImage)
	spaced.LoraName = " adapter"
	for name, req := range map[string]*vllmpb.GenerateRequest{
		"image_without_hash": encodeCallRequest(rawImage, &vllmpb.MediaItem{Modality: vllmpb.Modality_MODALITY_IMAGE, Source: rawImage.Source}),
		"two_sequences":      twoSequences,
		"model_with_a_space": spaced,
	} {
		t.Run(name, func(t *testing.T) {
			headers, _ := runEncodeCall(t, req, false)
			require.Len(t, headers, 1)
			require.NotContains(t, headers[0], http.CanonicalHeaderKey(reqcommon.MMHashesHeaderKey))
			require.NotContains(t, headers[0], http.CanonicalHeaderKey(reqcommon.RequestModelHeaderKey))
		})
	}
}
