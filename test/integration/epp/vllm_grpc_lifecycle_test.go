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

package epp

import (
	"context"
	"io"
	"testing"
	"time"

	configPb "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	fwkepp "github.com/llm-d/llm-d-router/test/framework/epp"
	eppharness "github.com/llm-d/llm-d-router/test/framework/epp/harness"
)

// outcomeTotal reads llm_d_epp_request_outcome_total for one outcome and
// reason. The outcome label is how the EPP records the way a request ended, so
// it is what separates a completed request from a cancelled or a failed one: a
// successful client response does not by itself tell them apart.
func outcomeTotal(t require.TestingT, outcome, reason string) float64 {
	return gatheredValue(t, "llm_d_epp_request_outcome_total",
		map[string]string{"outcome": outcome, "reason": reason})
}

// streamedBody concatenates the body bytes the EPP forwarded to the client, so
// a test can check which frames survived the way the stream ended.
func streamedBody(responses []*extProcPb.ProcessingResponse) []byte {
	var body []byte
	for _, r := range responses {
		body = append(body, r.GetResponseBody().GetResponse().GetBodyMutation().GetStreamedResponse().GetBody()...)
	}
	return body
}

// finishStream closes the ext-proc send side and reads until the EPP closes
// its own. The EPP records the request outcome in a deferred call that runs
// when the Process handler returns, so the counters are only readable once the
// stream has ended; the clean io.EOF is also what proves the EPP closed the
// stream out rather than aborting it.
func finishStream(t *testing.T, client extProcPb.ExternalProcessor_ProcessClient) {
	t.Helper()
	require.NoError(t, client.CloseSend())
	for {
		_, err := client.Recv()
		if err != nil {
			require.ErrorIs(t, err, io.EOF, "the EPP must close the ext-proc stream cleanly")
			return
		}
	}
}

// vllmTokenRequest builds the ext-proc request phase of a token client calling
// GenerateStream, optionally with stop strings.
func vllmTokenRequest(t *testing.T, requestID string, stopStrings []string) []*extProcPb.ProcessingRequest {
	t.Helper()
	req := &vllmpb.GenerateRequest{
		Model:    modelMyModel,
		Prompt:   &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{11, 22, 33}}},
		Stopping: &vllmpb.StoppingCriteria{MaxNewTokens: 16, StopStrings: stopStrings},
	}
	payload, err := grpcframe.MarshalProto(req)
	require.NoError(t, err)
	return fwkepp.ReqRaw(map[string]string{
		reqcommon.RequestIDHeaderKey: requestID,
		":path":                      vllmpb.Inference_GenerateStream_FullMethodName,
		metadata.ObjectiveKey:        modelMyModel,
	}, string(payload))
}

func grpcResponseHeaders(extra map[string]string, endOfStream bool) *extProcPb.ProcessingRequest {
	headers := make([]*configPb.HeaderValue, 0, 1+len(extra))
	headers = append(headers, &configPb.HeaderValue{Key: reqcommon.HeaderContentType, Value: grpcframe.MediaType})
	for k, v := range extra {
		headers = append(headers, &configPb.HeaderValue{Key: k, Value: v})
	}
	return &extProcPb.ProcessingRequest{
		Request: &extProcPb.ProcessingRequest_ResponseHeaders{
			ResponseHeaders: &extProcPb.HttpHeaders{
				Headers:     &configPb.HeaderMap{Headers: headers},
				EndOfStream: endOfStream,
			},
		},
	}
}

func grpcResponseTrailers(grpcStatus string) *extProcPb.ProcessingRequest {
	return &extProcPb.ProcessingRequest{
		Request: &extProcPb.ProcessingRequest_ResponseTrailers{
			ResponseTrailers: &extProcPb.HttpTrailers{
				Trailers: &configPb.HeaderMap{Headers: []*configPb.HeaderValue{
					{Key: grpcframe.HeaderStatus, Value: grpcStatus},
				}},
			},
		},
	}
}

func newVllmHarness(t *testing.T) *eppharness.TestHarness {
	t.Helper()
	h := eppharness.NewTestHarness(t.Context(), t, eppharness.WithStandardMode(),
		eppharness.WithConfigText(testConfigWithVllmInferenceParser)).WithBaseResources()
	pods := []eppharness.PodState{eppharness.P(0, 0, 0.1)}
	h.WithPods(pods).WaitForSync(len(pods), modelMyModel)
	h.WaitForReadyPodsMetric(len(pods))
	return h
}

// A vLLM gRPC worker reports failure with a non-OK grpc-status, which the EPP
// classifies by the HTTP status that code maps to. The EPP does not call the
// worker, so the failure reaches it as a response to account for and close out
// rather than as a call that returns an error.
//
// The two subtests are the two messages the status can arrive on: a failure
// before any frame is trailers-only and carries grpc-status in the response
// headers, while a failure after a frame carries it in the trailers.
func TestVllmInference_WorkerErrorIsReportedAndStreamClosedOut(t *testing.T) {
	// 14 is UNAVAILABLE, what a worker that goes away mid-request returns.
	const grpcUnavailable = "14"

	t.Run("trailers_only_error_before_any_frame", func(t *testing.T) {
		h := newVllmHarness(t)
		beforeFailed := outcomeTotal(t, "failed", errcommon.ModelServerError)
		beforeCancelled := outcomeTotal(t, "cancelled", "")
		beforeCompleted := outcomeTotal(t, "completed", "")
		beforeErrors := gatheredValue(t, "llm_d_epp_request_error_total",
			map[string]string{"error_code": errcommon.ModelServerError})

		reqs := vllmTokenRequest(t, "vllm-err-trailers-only", nil)
		reqs = append(reqs, grpcResponseHeaders(map[string]string{grpcframe.HeaderStatus: grpcUnavailable}, true))

		_, err := fwkepp.StreamedRequest(t, h.Client, reqs, len(reqs))
		require.NoError(t, err, "the EPP must answer every ext-proc message, including a failed response")
		finishStream(t, h.Client)

		require.Equal(t, beforeFailed+1, outcomeTotal(t, "failed", errcommon.ModelServerError),
			"a worker error must end the request as failed, classified by the status the grpc code maps to")
		require.Equal(t, beforeCancelled, outcomeTotal(t, "cancelled", ""), "a worker error is not a cancellation")
		require.Equal(t, beforeCompleted, outcomeTotal(t, "completed", ""), "a failed request must not be counted complete")
		require.Equal(t, beforeErrors+1, gatheredValue(t, "llm_d_epp_request_error_total",
			map[string]string{"error_code": errcommon.ModelServerError}),
			"the mapped 5xx must also be recorded on the request error counter")
	})

	t.Run("error_after_a_frame", func(t *testing.T) {
		h := newVllmHarness(t)
		beforeFailed := outcomeTotal(t, "failed", errcommon.ModelServerError)
		beforeCancelled := outcomeTotal(t, "cancelled", "")
		beforeCompleted := outcomeTotal(t, "completed", "")

		frame, err := grpcframe.MarshalProto(&vllmpb.GenerateResponse{
			Outputs: &vllmpb.SequenceOutput{Text: "par", NumTokens: 1},
		})
		require.NoError(t, err)

		reqs := vllmTokenRequest(t, "vllm-err-after-frame", nil)
		reqs = append(reqs,
			grpcResponseHeaders(nil, false),
			&extProcPb.ProcessingRequest{
				Request: &extProcPb.ProcessingRequest_ResponseBody{
					ResponseBody: &extProcPb.HttpBody{Body: frame},
				},
			},
			grpcResponseTrailers(grpcUnavailable),
		)

		responses, err := fwkepp.StreamedRequest(t, h.Client, reqs, len(reqs))
		require.NoError(t, err)
		finishStream(t, h.Client)

		// The worker produced this frame before it failed, so the client keeps it:
		// the error ends the stream, it does not retract what was already streamed.
		require.Equal(t, frame, streamedBody(responses), "a frame sent before the error must still reach the client")

		require.Equal(t, beforeFailed+1, outcomeTotal(t, "failed", errcommon.ModelServerError),
			"a grpc-status in the trailers must end the request as failed, not as a natural end of stream")
		require.Equal(t, beforeCancelled, outcomeTotal(t, "cancelled", ""))
		require.Equal(t, beforeCompleted, outcomeTotal(t, "completed", ""))
	})
}

// A worker that ends its stream with an OK grpc-status completes the request:
// the vLLM parser path must count it as completed rather than cancelled or
// failed.
func TestVllmInference_OKTrailersCompleteTheRequest(t *testing.T) {
	h := newVllmHarness(t)
	beforeCompleted := outcomeTotal(t, "completed", "")
	beforeCancelled := outcomeTotal(t, "cancelled", "")
	beforeFailed := outcomeTotal(t, "failed", errcommon.ModelServerError)

	// The worker stopped on the configured string, so the final frame carries
	// FinishInfo with reason STOP.
	final, err := grpcframe.MarshalProto(&vllmpb.GenerateResponse{
		PromptInfo: &vllmpb.PromptInfo{NumPromptTokens: 3},
		Outputs: &vllmpb.SequenceOutput{
			Text:      "done",
			NumTokens: 1,
			FinishInfo: &vllmpb.FinishInfo{
				NumOutputTokens: 2,
				FinishReason:    vllmpb.FinishInfo_STOP,
			},
		},
	})
	require.NoError(t, err)

	reqs := vllmTokenRequest(t, "vllm-ok-trailers", []string{"<<END>>"})
	reqs = append(reqs,
		grpcResponseHeaders(nil, false),
		&extProcPb.ProcessingRequest{
			Request: &extProcPb.ProcessingRequest_ResponseBody{
				ResponseBody: &extProcPb.HttpBody{Body: final},
			},
		},
		grpcResponseTrailers(grpcframe.StatusOK),
	)

	responses, err := fwkepp.StreamedRequest(t, h.Client, reqs, len(reqs))
	require.NoError(t, err)
	require.Len(t, responses, len(reqs), "the client must receive a response for every message, ending with the trailers")
	finishStream(t, h.Client)

	require.Equal(t, beforeCompleted+1, outcomeTotal(t, "completed", ""), "an OK grpc-status is successful completion")
	require.Equal(t, beforeCancelled, outcomeTotal(t, "cancelled", ""), "a completed request must not be counted as cancelled")
	require.Equal(t, beforeFailed, outcomeTotal(t, "failed", errcommon.ModelServerError),
		"an OK grpc-status must not be counted as an error")
}

// A client that leaves mid-generation ends the request as cancelled, which is
// what separates a dropped client from a worker that finished or failed. The
// ext_proc stream is abandoned rather than closed, because that is what Envoy
// does to it when the downstream client disconnects.
func TestVllmInference_ClientDisconnectCancelsTheRequest(t *testing.T) {
	h := newVllmHarness(t)
	beforeCancelled := outcomeTotal(t, "cancelled", "")
	beforeCompleted := outcomeTotal(t, "completed", "")
	beforeFailed := outcomeTotal(t, "failed", errcommon.ModelServerError)

	streamCtx, cancel := context.WithCancel(t.Context())
	defer cancel()
	client, err := extProcPb.NewExternalProcessorClient(h.GRPCConn()).Process(streamCtx)
	require.NoError(t, err)

	frame, err := grpcframe.MarshalProto(&vllmpb.GenerateResponse{
		Outputs: &vllmpb.SequenceOutput{Text: "par", NumTokens: 1},
	})
	require.NoError(t, err)

	// One frame and no trailers, so the worker is still generating when the
	// client goes away: an ending the EPP has not observed yet.
	reqs := vllmTokenRequest(t, "vllm-client-disconnect", nil)
	reqs = append(reqs,
		grpcResponseHeaders(nil, false),
		&extProcPb.ProcessingRequest{
			Request: &extProcPb.ProcessingRequest_ResponseBody{
				ResponseBody: &extProcPb.HttpBody{Body: frame},
			},
		},
	)
	for _, req := range reqs {
		require.NoError(t, client.Send(req))
	}
	for range reqs {
		_, err := client.Recv()
		require.NoError(t, err, "the EPP must answer every message sent before the disconnect")
	}

	cancel()

	// The client is gone, so there is no response left to wait on. The outcome
	// is recorded when the abandoned stream ends on the server.
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		assert.Equal(c, beforeCancelled+1, outcomeTotal(c, "cancelled", ""),
			"a client that disconnects mid-generation must end the request as cancelled")
	}, 10*time.Second, 50*time.Millisecond)
	require.Equal(t, beforeCompleted, outcomeTotal(t, "completed", ""), "an abandoned request must not be counted complete")
	require.Equal(t, beforeFailed, outcomeTotal(t, "failed", errcommon.ModelServerError), "a client disconnect is not a worker error")
}
