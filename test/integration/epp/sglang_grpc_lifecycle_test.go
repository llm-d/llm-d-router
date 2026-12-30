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
	"testing"
	"time"

	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	sglangapiv1 "github.com/llm-d/llm-d-router/pkg/common/grpc/sglang/gen/apiv1"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	fwkepp "github.com/llm-d/llm-d-router/test/framework/epp"
	eppharness "github.com/llm-d/llm-d-router/test/framework/epp/harness"
)

// sglangTokenRequest builds the ext-proc request phase of a token client
// calling Generate, optionally with stop strings.
func sglangTokenRequest(t *testing.T, requestID string, stopStrings []string) []*extProcPb.ProcessingRequest {
	t.Helper()
	req := &sglangapiv1.GenerateRequest{
		InputIds: &sglangapiv1.TokenIdsOrList{
			Value: &sglangapiv1.TokenIdsOrList_One{
				One: &sglangapiv1.TokenIds{Ids: []int64{11, 22, 33}},
			},
		},
		Stream: proto.Bool(true),
	}
	if len(stopStrings) > 0 {
		req.SamplingParams = &sglangapiv1.SamplingParamsOrList{
			Value: &sglangapiv1.SamplingParamsOrList_One{
				One: &sglangapiv1.SamplingParams{
					Stop: &sglangapiv1.StringOrList{
						Value: &sglangapiv1.StringOrList_Many{
							Many: &sglangapiv1.StringList{Items: stopStrings},
						},
					},
				},
			},
		}
	}
	payload, err := grpcframe.MarshalProto(req)
	require.NoError(t, err)
	return fwkepp.ReqRaw(map[string]string{
		reqcommon.RequestIDHeaderKey: requestID,
		":path":                      sglangapiv1.SglangService_Generate_FullMethodName,
		metadata.ObjectiveKey:        modelMyModel,
	}, string(payload))
}

// sglangResponseFrame wraps one worker frame the way SGLang streams it, as an
// item that is either output or an error.
func sglangResponseFrame(t *testing.T, resp *sglangapiv1.GenerateResponse) []byte {
	t.Helper()
	frame, err := grpcframe.MarshalProto(&sglangapiv1.GenerateStreamItem{
		Item: &sglangapiv1.GenerateStreamItem_Frame{Frame: resp},
	})
	require.NoError(t, err)
	return frame
}

func sglangBodyMessage(frame []byte) *extProcPb.ProcessingRequest {
	return &extProcPb.ProcessingRequest{
		Request: &extProcPb.ProcessingRequest_ResponseBody{
			ResponseBody: &extProcPb.HttpBody{Body: frame},
		},
	}
}

func newSGLangHarness(t *testing.T) *eppharness.TestHarness {
	t.Helper()
	h := eppharness.NewTestHarness(t.Context(), t, eppharness.WithStandardMode(),
		eppharness.WithConfigText(testConfigWithSGLangGRPCParser)).WithBaseResources()
	pods := []eppharness.PodState{eppharness.P(0, 0, 0.1)}
	h.WithPods(pods).WaitForSync(len(pods), modelMyModel)
	h.WaitForReadyPodsMetric(len(pods))
	return h
}

// An SGLang worker reports transport failure with a non-OK grpc-status, which
// the EPP classifies by the HTTP status that code maps to. The EPP does not
// call the worker, so the failure reaches it as a response to account for and
// close out rather than as a call that returns an error.
//
// The two subtests are the two messages the status can arrive on: a failure
// before any frame is trailers-only and carries grpc-status in the response
// headers, while a failure after a frame carries it in the trailers.
func TestSGLangGenerate_WorkerErrorIsReportedAndStreamClosedOut(t *testing.T) {
	// 14 is UNAVAILABLE, what a worker that goes away mid-request returns.
	const grpcUnavailable = "14"

	t.Run("trailers_only_error_before_any_frame", func(t *testing.T) {
		h := newSGLangHarness(t)
		beforeFailed := outcomeTotal(t, "failed", errcommon.ModelServerError)
		beforeCancelled := outcomeTotal(t, "cancelled", "")
		beforeCompleted := outcomeTotal(t, "completed", "")
		beforeErrors := gatheredValue(t, "llm_d_epp_request_error_total",
			map[string]string{"error_code": errcommon.ModelServerError})

		reqs := sglangTokenRequest(t, "sglang-err-trailers-only", nil)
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
		h := newSGLangHarness(t)
		beforeFailed := outcomeTotal(t, "failed", errcommon.ModelServerError)
		beforeCancelled := outcomeTotal(t, "cancelled", "")
		beforeCompleted := outcomeTotal(t, "completed", "")

		frame := sglangResponseFrame(t, &sglangapiv1.GenerateResponse{
			Text:     "par",
			MetaInfo: &sglangapiv1.GenerateMetaInfo{PromptTokens: 3, CompletionTokens: 1},
		})

		reqs := sglangTokenRequest(t, "sglang-err-after-frame", nil)
		reqs = append(reqs,
			grpcResponseHeaders(nil, false),
			sglangBodyMessage(frame),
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
// the SGLang parser path must count it as completed rather than cancelled or
// failed.
func TestSGLangGenerate_OKTrailersCompleteTheRequest(t *testing.T) {
	const stopString = "<<END>>"

	h := newSGLangHarness(t)
	beforeCompleted := outcomeTotal(t, "completed", "")
	beforeCancelled := outcomeTotal(t, "cancelled", "")
	beforeFailed := outcomeTotal(t, "failed", errcommon.ModelServerError)

	final := sglangResponseFrame(t, &sglangapiv1.GenerateResponse{
		Text: "done",
		MetaInfo: &sglangapiv1.GenerateMetaInfo{
			PromptTokens:     3,
			CompletionTokens: 2,
			FinishReason: &sglangapiv1.FinishReason{
				Kind: &sglangapiv1.FinishReason_Stop{
					Stop: &sglangapiv1.FinishStop{
						Matched: &sglangapiv1.Matched{
							Value: &sglangapiv1.Matched_Str{Str: stopString},
						},
					},
				},
			},
		},
	})

	reqs := sglangTokenRequest(t, "sglang-ok-trailers", []string{stopString})
	reqs = append(reqs,
		grpcResponseHeaders(nil, false),
		sglangBodyMessage(final),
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
func TestSGLangGenerate_ClientDisconnectCancelsTheRequest(t *testing.T) {
	h := newSGLangHarness(t)
	beforeCancelled := outcomeTotal(t, "cancelled", "")
	beforeCompleted := outcomeTotal(t, "completed", "")
	beforeFailed := outcomeTotal(t, "failed", errcommon.ModelServerError)

	streamCtx, cancel := context.WithCancel(t.Context())
	defer cancel()
	client, err := extProcPb.NewExternalProcessorClient(h.GRPCConn()).Process(streamCtx)
	require.NoError(t, err)

	frame := sglangResponseFrame(t, &sglangapiv1.GenerateResponse{
		Text:     "par",
		MetaInfo: &sglangapiv1.GenerateMetaInfo{PromptTokens: 3, CompletionTokens: 1},
	})

	// One frame and no trailers, so the worker is still generating when the
	// client goes away: an ending the EPP has not observed yet.
	reqs := sglangTokenRequest(t, "sglang-client-disconnect", nil)
	reqs = append(reqs,
		grpcResponseHeaders(nil, false),
		sglangBodyMessage(frame),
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
