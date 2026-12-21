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

package server_test

import (
	"encoding/base64"
	"net/http"
	"strconv"
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/protoadapt"
	"google.golang.org/protobuf/testing/protocmp"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpctest"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

func TestPassthrough_GRPCTrailersOnlyResponse(t *testing.T) {
	stWithDetails, err := status.New(codes.Unavailable, "worker unavailable").
		WithDetails(protoadapt.MessageV1Of(&vllmpb.TokenIds{Ids: []uint32{503}}))
	require.NoError(t, err)
	detailsBytes, err := proto.Marshal(stWithDetails.Proto())
	require.NoError(t, err)
	encodedDetails := base64.RawStdEncoding.EncodeToString(detailsBytes)

	upstream := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
		w.Header().Set(grpcframe.HeaderStatus, strconv.Itoa(int(codes.Unavailable)))
		w.Header().Set(grpcframe.HeaderMessage, grpcframe.EncodeStatusMessage("worker unavailable"))
		w.Header().Set(grpcframe.HeaderStatusDetailsBin, encodedDetails)
		w.Header().Set("X-Custom-Meta", "kept")
		w.WriteHeader(http.StatusOK)
	}))
	addr := startCoordinatorH2C(t,
		config.ServerConfig{GRPCAllowedMethods: []string{vllmpb.Inference_Generate_FullMethodName}},
		pipeline.New(nil), gateway.NewWithTransport(&http.Transport{}, upstream.URL))

	stream, err := grpctest.Dial(t, addr).NewStream(testCtx(t), &grpc.StreamDesc{ServerStreams: true}, vllmpb.Inference_Generate_FullMethodName)
	require.NoError(t, err)
	require.NoError(t, stream.SendMsg(&vllmpb.GenerateRequest{Prompt: &vllmpb.GenerateRequest_Text{Text: "hi"}}))
	require.NoError(t, stream.CloseSend())

	// In grpc-go, Header returns nil metadata and a nil error for a trailers-only
	// response and moves response headers into Trailer; RecvMsg returns the status.
	hdr, err := stream.Header()
	require.NoError(t, err)
	require.Empty(t, hdr)

	err = stream.RecvMsg(&vllmpb.GenerateResponse{})
	gotSt, ok := status.FromError(err)
	require.True(t, ok)
	require.Equal(t, codes.Unavailable, gotSt.Code())
	require.Equal(t, "worker unavailable", gotSt.Message())
	require.Equal(t, []string{"kept"}, stream.Trailer().Get("x-custom-meta"))

	rawDetails := gotSt.Proto().GetDetails()
	require.Len(t, rawDetails, 1)
	var gotDetail vllmpb.TokenIds
	require.NoError(t, rawDetails[0].UnmarshalTo(&gotDetail))
	require.Equal(t, []uint32{503}, gotDetail.GetIds())
}

func TestPassthrough_GRPCResponseWithTrailers(t *testing.T) {
	want := grpctest.DefaultVLLMResponse()
	upstream := grpctest.NewVLLMUpstream(t, grpctest.VLLMUpstreamOptions{
		Respond: func(grpctest.VLLMCall) ([]*vllmpb.GenerateResponse, error) {
			return []*vllmpb.GenerateResponse{want}, nil
		},
	})
	addr := startCoordinatorH2C(t,
		config.ServerConfig{GRPCAllowedMethods: []string{vllmpb.Inference_Generate_FullMethodName}},
		pipeline.New(nil), gateway.NewWithTransport(&http.Transport{}, upstream.URL()))

	got, err := dialVLLMClient(t, addr).Generate(testCtx(t), &vllmpb.GenerateRequest{
		Prompt: &vllmpb.GenerateRequest_Text{Text: "hi"},
	})
	require.NoError(t, err)
	require.Empty(t, cmp.Diff(want, got, protocmp.Transform()))
}
