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

package predictedlatency

import (
	"context"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

func TestResponseBody_ErrorStatusSkipsTTFTTraining(t *testing.T) {
	tests := []struct {
		name        string
		status      string
		wantEntries int
	}{
		{name: "status_400", status: "400", wantEntries: 0},
		{name: "status_500", status: "500", wantEntries: 0},
		{name: "status_503", status: "503", wantEntries: 0},
		{name: "status_200", status: "200", wantEntries: 1},
		{name: "no_status_header", status: "", wantEntries: 1},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			router, predictor, request, endpoint := newErrorStatusFixture("stream-" + tt.name)
			headers := statusHeaders(tt.status)

			router.ResponseBody(context.Background(), request, &fwkrh.Response{
				Headers:        headers,
				StartOfStream:  true,
				StreamedEvents: 1,
			}, endpoint.GetMetadata())
			router.ResponseBody(context.Background(), request, &fwkrh.Response{
				Headers:          headers,
				EndOfStream:      true,
				TerminationCause: fwkrh.TerminationCauseNatural,
				StreamedEvents:   3,
				Usage:            fwkrequest.Usage{CompletionTokens: 3},
			}, endpoint.GetMetadata())

			assert.Equal(t, tt.wantEntries, countTTFTTrainingEntries(predictor))
			if tt.wantEntries == 0 {
				assert.Empty(t, predictor.capturedTrainingEntries, "an error response adds no training entry")
			}
			assertRequestReleased(t, router, request, endpoint)
		})
	}
}

func TestResponseBody_ErrorStatusSkipsTTFTTrainingNonStreaming(t *testing.T) {
	tests := []struct {
		name        string
		status      string
		grpcStatus  string
		wantEntries int
	}{
		{name: "status_400", status: "400", wantEntries: 0},
		{name: "status_500", status: "500", wantEntries: 0},
		{name: "status_503", status: "503", wantEntries: 0},
		{name: "status_200", status: "200", wantEntries: 1},
		{name: "unparsable_status", status: "error", wantEntries: 0},
		{name: "grpc_status_unavailable", status: "200", grpcStatus: "14", wantEntries: 0},
		{name: "grpc_status_ok", status: "200", grpcStatus: "0", wantEntries: 1},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			router, predictor, request, endpoint := newErrorStatusFixture("plain-" + tt.name)
			router.config.StreamingMode = false

			router.ResponseBody(context.Background(), request, &fwkrh.Response{
				Headers:          statusHeadersWithGRPC(tt.status, tt.grpcStatus),
				EndOfStream:      true,
				TerminationCause: fwkrh.TerminationCauseNatural,
			}, endpoint.GetMetadata())

			assert.Equal(t, tt.wantEntries, countTTFTTrainingEntries(predictor))
			if tt.wantEntries == 0 {
				assert.Empty(t, predictor.capturedTrainingEntries, "an error response adds no training entry")
			}
			assertRequestReleased(t, router, request, endpoint)
		})
	}
}

func TestResponseFailed(t *testing.T) {
	tests := []struct {
		name    string
		headers map[string]string
		want    bool
	}{
		{name: "pseudo_status_400", headers: map[string]string{reqcommon.PseudoHeaderStatus: "400"}, want: true},
		{name: "pseudo_status_503", headers: map[string]string{reqcommon.PseudoHeaderStatus: "503"}, want: true},
		{name: "pseudo_status_200", headers: map[string]string{reqcommon.PseudoHeaderStatus: "200"}, want: false},
		{name: "header_status_502", headers: map[string]string{reqcommon.HeaderStatus: "502"}, want: true},
		{name: "pseudo_status_wins", headers: map[string]string{reqcommon.PseudoHeaderStatus: "200", reqcommon.HeaderStatus: "500"}, want: false},
		{name: "unparsable_status_is_a_server_error", headers: map[string]string{reqcommon.PseudoHeaderStatus: "error"}, want: true},
		{name: "grpc_status_unavailable", headers: map[string]string{reqcommon.PseudoHeaderStatus: "200", grpcframe.HeaderStatus: "14"}, want: true},
		{name: "grpc_status_ok", headers: map[string]string{reqcommon.PseudoHeaderStatus: "200", grpcframe.HeaderStatus: "0"}, want: false},
		{name: "no_status", headers: nil, want: false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, responseFailed(tt.headers))
		})
	}
}

// newErrorStatusFixture returns a router whose per-request context and running-request
// entry are set up as PreRequest leaves them.
func newErrorStatusFixture(reqID string) (*PredictedLatency, *mockPredictor, *fwksched.InferenceRequest, fwksched.Endpoint) {
	predictor := &mockPredictor{}
	router := createTestRouter()
	router.latencypredictor = predictor

	endpoint := createTestEndpoint("test-pod", 1, 1, 1)
	request := createTestInferenceRequest(reqID, 100, 50)

	plCtx := newPredictedLatencyContext(request)
	plCtx.targetMetadata = endpoint.GetMetadata()
	plCtx.schedulingResult = createTestSchedulingResult(endpoint.GetMetadata())
	plCtx.targetModel = request.TargetModel
	plCtx.incomingModelName = testModelName
	plCtx.requestReceivedTimestamp = time.Now().Add(-3 * time.Millisecond)
	plCtx.lastSeenMetrics["default"] = &fwkdl.Metrics{
		KVCacheUsagePercent: 0.5,
		WaitingQueueSize:    1,
		RunningRequestsSize: 1,
	}
	router.setPredictedLatencyContextForRequest(request, plCtx)

	queue := newRequestPriorityQueue()
	queue.Add(request.RequestID, 50.0)
	router.runningRequestLists.Store(endpoint.GetMetadata().ID, queue)

	return router, predictor, request, endpoint
}

func statusHeaders(status string) map[string]string {
	if status == "" {
		return nil
	}
	return map[string]string{reqcommon.PseudoHeaderStatus: status}
}

// statusHeadersWithGRPC returns the headers of a gRPC response, whose :status
// stays 200 while grpc-status carries the outcome.
func statusHeadersWithGRPC(status, grpcStatus string) map[string]string {
	headers := statusHeaders(status)
	if grpcStatus == "" {
		return headers
	}
	if headers == nil {
		headers = map[string]string{}
	}
	headers[grpcframe.HeaderStatus] = grpcStatus
	return headers
}

func countTTFTTrainingEntries(predictor *mockPredictor) int {
	count := 0
	for _, entry := range predictor.capturedTrainingEntries {
		if entry.ActualTTFT > 0 {
			count++
		}
	}
	return count
}

// assertRequestReleased guards the end-of-stream cleanup: skipping training must not
// skip the release of the per-request context and its running-request entry.
func assertRequestReleased(t *testing.T, router *PredictedLatency, request *fwksched.InferenceRequest, endpoint fwksched.Endpoint) {
	t.Helper()
	_, err := router.getPredictedLatencyContextForRequest(request)
	assert.Error(t, err)
	assert.Nil(t, router.getRunningRequestList(endpoint.GetMetadata().ID))
}
