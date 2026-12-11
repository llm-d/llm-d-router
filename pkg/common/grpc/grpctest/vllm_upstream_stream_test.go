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

package grpctest

import (
	"context"
	"io"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
)

// streamWait bounds the waits in these tests. Each one is released by an event,
// so the timeout only fires when the behaviour under test is broken.
const streamWait = 10 * time.Second

func textFrame(text string) *vllmpb.GenerateResponse {
	return &vllmpb.GenerateResponse{Outputs: &vllmpb.SequenceOutput{Text: text, NumTokens: 1}}
}

// A Stream handler drives the response frame by frame, and a run that ends on
// its own is not a disconnect: Cancellations stays at zero.
func TestVLLMUpstreamStreamEmitsFramesIncrementally(t *testing.T) {
	release := make(chan struct{})
	sent := make(chan struct{})

	up := NewVLLMUpstream(t, VLLMUpstreamOptions{
		Stream: func(_ context.Context, _ VLLMCall, send func(*vllmpb.GenerateResponse) error) error {
			if err := send(textFrame("a")); err != nil {
				return err
			}
			close(sent)
			<-release
			return send(textFrame("b"))
		},
	})

	client := vllmpb.NewInferenceClient(Dial(t, up.Addr()))
	stream, err := client.GenerateStream(t.Context(), &vllmpb.GenerateRequest{RequestId: "s1"})
	require.NoError(t, err)

	first, err := stream.Recv()
	require.NoError(t, err)
	require.Equal(t, "a", first.GetOutputs().GetText(), "the first frame arrives before the second is produced")

	select {
	case <-sent:
	case <-time.After(streamWait):
		t.Fatal("upstream did not send the first frame")
	}
	close(release)

	second, err := stream.Recv()
	require.NoError(t, err)
	require.Equal(t, "b", second.GetOutputs().GetText())

	_, err = stream.Recv()
	require.ErrorIs(t, err, io.EOF, "a completed stream ends with OK, not an error")
	require.Zero(t, up.Cancellations(), "normal completion must not record a disconnect")
}

// The disconnect case: the handler is still open when the client goes away, so
// the request context is what tells the upstream to stop producing.
func TestVLLMUpstreamStreamObservesClientDisconnect(t *testing.T) {
	sent := make(chan struct{})
	observed := make(chan struct{})

	up := NewVLLMUpstream(t, VLLMUpstreamOptions{
		Stream: func(ctx context.Context, _ VLLMCall, send func(*vllmpb.GenerateResponse) error) error {
			if err := send(textFrame("a")); err != nil {
				return err
			}
			close(sent)
			<-ctx.Done()
			close(observed)
			return ctx.Err()
		},
	})

	ctx, cancel := context.WithCancel(t.Context())
	client := vllmpb.NewInferenceClient(Dial(t, up.Addr()))
	stream, err := client.GenerateStream(ctx, &vllmpb.GenerateRequest{RequestId: "s-cancel"})
	require.NoError(t, err)

	first, err := stream.Recv()
	require.NoError(t, err)
	require.Equal(t, "a", first.GetOutputs().GetText())

	select {
	case <-sent:
	case <-time.After(streamWait):
		t.Fatal("upstream did not send the first frame")
	}

	cancel()

	select {
	case <-observed:
	case <-time.After(streamWait):
		t.Fatal("upstream handler did not see the request context end")
	}
	up.WaitForCancel(t, streamWait)
	require.Equal(t, 1, up.Cancellations())
}

// An error from the handler ends the response with that status, after any
// frames it already sent.
func TestVLLMUpstreamStreamErrorBecomesTrailerStatus(t *testing.T) {
	up := NewVLLMUpstream(t, VLLMUpstreamOptions{
		Stream: func(_ context.Context, _ VLLMCall, send func(*vllmpb.GenerateResponse) error) error {
			if err := send(textFrame("partial")); err != nil {
				return err
			}
			return status.Error(codes.Internal, "worker exploded")
		},
	})

	client := vllmpb.NewInferenceClient(Dial(t, up.Addr()))
	stream, err := client.GenerateStream(t.Context(), &vllmpb.GenerateRequest{RequestId: "s-err"})
	require.NoError(t, err)

	first, err := stream.Recv()
	require.NoError(t, err)
	require.Equal(t, "partial", first.GetOutputs().GetText())

	_, err = stream.Recv()
	require.Equal(t, codes.Internal, status.Code(err))
	require.Equal(t, "worker exploded", status.Convert(err).Message())
	require.Zero(t, up.Cancellations(), "a worker error is not a client disconnect")
}

// Stream and Respond can both be set; Stream owns the call, and the recorded
// call is still available to assert the request that reached the upstream.
func TestVLLMUpstreamStreamTakesPrecedenceOverRespond(t *testing.T) {
	up := NewVLLMUpstream(t, VLLMUpstreamOptions{
		Respond: func(VLLMCall) ([]*vllmpb.GenerateResponse, error) {
			return []*vllmpb.GenerateResponse{textFrame("from-respond")}, nil
		},
		Stream: func(_ context.Context, _ VLLMCall, send func(*vllmpb.GenerateResponse) error) error {
			return send(textFrame("from-stream"))
		},
	})

	client := vllmpb.NewInferenceClient(Dial(t, up.Addr()))
	resp, err := client.Generate(t.Context(), &vllmpb.GenerateRequest{RequestId: "u1"})
	require.NoError(t, err)
	require.Equal(t, "from-stream", resp.GetOutputs().GetText())

	call, ok := up.LastCall()
	require.True(t, ok)
	require.Equal(t, "u1", call.Request.GetRequestId())
	require.False(t, call.Stream)
}
