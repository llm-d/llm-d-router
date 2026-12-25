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
	"context"
	"net"
	"strings"
	"testing"
	"time"

	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/go-logr/logr"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/test/bufconn"

	"github.com/llm-d/llm-d-router/pkg/common/envoy"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
)

// TestProcessResponseBodyEnvelopeOverGRPC streams response chunks through a
// real gRPC stream so Send serializes each reused response before the next
// chunk overwrites its fields.
func TestProcessResponseBodyEnvelopeOverGRPC(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	registry := parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard())
	server := newStreamingServerWithEngine(engine.NewWithDependencies(engine.Dependencies{
		Director:       &mockDirector{stream: true},
		ParserRegistry: registry,
	}), 64<<10, 0)

	lis := bufconn.Listen(1 << 20)
	grpcServer := grpc.NewServer()
	extProcPb.RegisterExternalProcessorServer(grpcServer, server)
	go func() { _ = grpcServer.Serve(lis) }()
	t.Cleanup(func() {
		grpcServer.Stop()
		_ = lis.Close()
	})

	conn, err := grpc.NewClient("passthrough:///bufnet",
		grpc.WithContextDialer(func(ctx context.Context, _ string) (net.Conn, error) {
			return lis.DialContext(ctx)
		}),
		grpc.WithTransportCredentials(insecure.NewCredentials()))
	require.NoError(t, err)
	t.Cleanup(func() { _ = conn.Close() })

	stream, err := extProcPb.NewExternalProcessorClient(conn).Process(ctx)
	require.NoError(t, err)
	send := func(req *extProcPb.ProcessingRequest) {
		t.Helper()
		require.NoError(t, stream.Send(req))
	}
	recv := func() *extProcPb.ProcessingResponse {
		t.Helper()
		resp, err := stream.Recv()
		require.NoError(t, err)
		return resp
	}

	send(newRequestHeaders(map[string]string{":path": reqcommon.PathChatCompletions, "content-type": "application/json"}))
	send(requestBodyMsg([]byte(`{"model":"m","stream":true,"messages":[{"role":"user","content":"hi"}]}`)))
	require.NotNil(t, recv().GetRequestHeaders())
	require.NotNil(t, recv().GetRequestBody())
	send(responseHeadersMsg(reqcommon.MediaTypeEventStream, false))
	require.NotNil(t, recv().GetResponseHeaders())

	chunks := make([][]byte, 0, 30)
	for i := range 30 {
		chunks = append(chunks, []byte(`data: {"id":"1","model":"m","choices":[{"delta":{"content":"`+strings.Repeat("x", i+1)+`"}}]}`+"\n\n"))
	}
	for i, chunk := range chunks {
		send(responseBodyMsg(chunk, false))
		resp := recv()
		body := streamedBody(resp)
		require.NotNil(t, body, "chunk %d: missing streamed body", i)
		require.Equal(t, chunk, body.GetBody(), "chunk %d: body changed", i)
		require.False(t, body.GetEndOfStream(), "chunk %d: unexpected end of stream", i)
	}

	// A chunk above BodyByteLimit splits into fresh frames, then the next
	// single-frame chunk reuses the envelope again.
	big := []byte(`data: {"id":"1","model":"m","choices":[{"delta":{"content":"` + strings.Repeat("y", 2*envoy.BodyByteLimit) + `"}}]}` + "\n\n")
	send(responseBodyMsg(big, false))
	var reassembled []byte
	frames := 0
	for len(reassembled) < len(big) {
		body := streamedBody(recv())
		require.NotNil(t, body)
		require.False(t, body.GetEndOfStream())
		require.LessOrEqual(t, len(body.GetBody()), envoy.BodyByteLimit)
		reassembled = append(reassembled, body.GetBody()...)
		frames++
	}
	require.Greater(t, frames, 1)
	require.Equal(t, big, reassembled)

	tail := []byte("data: [DONE]\n\n")
	send(responseBodyMsg(tail, true))
	body := streamedBody(recv())
	require.NotNil(t, body)
	require.Equal(t, tail, body.GetBody())
	require.True(t, body.GetEndOfStream())

	require.NoError(t, stream.CloseSend())
}
