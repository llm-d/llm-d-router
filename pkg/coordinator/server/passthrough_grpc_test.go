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
	"io"
	"net/http"
	"testing"

	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpctest"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

// heldBodyTransport blocks the reads of each response body until release is
// closed, so a test controls when the proxy reaches the end of a response.
type heldBodyTransport struct {
	base    http.RoundTripper
	release <-chan struct{}
}

func (h heldBodyTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	resp, err := h.base.RoundTrip(req)
	if err != nil {
		return nil, err
	}
	resp.Body = heldBody{ReadCloser: resp.Body, release: h.release}
	return resp, nil
}

type heldBody struct {
	io.ReadCloser
	release <-chan struct{}
}

func (b heldBody) Read(p []byte) (int, error) {
	<-b.release
	return b.ReadCloser.Read(p)
}

// A worker that fails a call before its first message answers with a
// trailers-only response, and the client must receive that status. The body is
// held until the client has the response headers: a header block flushed ahead
// of the end of the stream carries grpc-status without END_STREAM, which a gRPC
// client reports as INTERNAL.
func TestPassthrough_GRPCTrailersOnlyStatusReachesClient(t *testing.T) {
	upstream := grpctest.NewVLLMUpstream(t, grpctest.VLLMUpstreamOptions{
		Respond: func(grpctest.VLLMCall) ([]*vllmpb.GenerateResponse, error) {
			return nil, status.Error(codes.Unavailable, "worker unavailable")
		},
	})
	release := make(chan struct{})
	transport := heldBodyTransport{
		base:    gateway.NewWithTransport(&http.Transport{}, upstream.URL()).Transport(),
		release: release,
	}
	addr := startCoordinatorH2C(t,
		config.ServerConfig{GRPCAllowedMethods: []string{vllmpb.Inference_Generate_FullMethodName}},
		pipeline.New(nil), gateway.NewWithRoundTripper(transport, upstream.URL()))

	stream, err := grpctest.Dial(t, addr).NewStream(testCtx(t), &grpc.StreamDesc{ServerStreams: true}, vllmpb.Inference_Generate_FullMethodName)
	require.NoError(t, err)
	require.NoError(t, stream.SendMsg(&vllmpb.GenerateRequest{Prompt: &vllmpb.GenerateRequest_Text{Text: "hi"}}))
	require.NoError(t, stream.CloseSend())
	// Header returns the status of a trailers-only response, or nil once a
	// header block without END_STREAM arrives.
	_, err = stream.Header()
	close(release)
	if err == nil {
		err = stream.RecvMsg(&vllmpb.GenerateResponse{})
	}

	st, ok := status.FromError(err)
	require.True(t, ok)
	require.Equal(t, codes.Unavailable, st.Code())
	require.Equal(t, "worker unavailable", st.Message())
}
