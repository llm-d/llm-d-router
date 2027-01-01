/*
Copyright 2025 The Kubernetes Authors.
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
	"errors"
	"fmt"
	"math"
	"sync"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/google/uuid"
	"github.com/jellydator/ttlcache/v3"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	latencypredictor "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/predictedlatency/latencypredictorclient"
)

const (
	testModelName   = "test-model"
	kvUsage         = 1
	runningRequests = 1
	waitingQueue    = 1
)

// Helper functions

func createTestSchedulingResult(metadata *fwkdl.EndpointMetadata) *fwksched.SchedulingResult {

	mockPod := createTestEndpoint(metadata.ID.Name, kvUsage, runningRequests, waitingQueue)

	return &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"default": {
				TargetEndpoints: []fwksched.Endpoint{mockPod},
			},
		},
	}
}

func createTestRouter() *PredictedLatency {
	cfg := DefaultConfig
	cfg.StreamingMode = true
	return &PredictedLatency{
		sloContextStore: ttlcache.New(
			ttlcache.WithTTL[string, *predictedLatencyCtx](cfg.ContextTTL.Duration),
		),
		// runningRequestLists is a sync.Map and needs no initialization
		latencypredictor: nil,
		config:           cfg,
	}
}

// Test cases

func TestNewPredictedLatencyContext(t *testing.T) {
	request := createTestInferenceRequest("test", 100, 50)

	ctx := newPredictedLatencyContext(request)

	assert.NotNil(t, ctx)
	assert.Equal(t, request.TargetModel, ctx.targetModel)
	assert.Equal(t, 2, ctx.inputTokenCount)
	assert.NotNil(t, ctx.lastSeenMetrics)
	assert.NotNil(t, ctx.prefixCacheScoresForEndpoints)
	assert.NotNil(t, ctx.predictionsForScheduling)
	assert.Empty(t, ctx.lastSeenMetrics)
	assert.Empty(t, ctx.prefixCacheScoresForEndpoints)
}

func TestNewPredictedLatencyContext_NilBody(t *testing.T) {
	request := &fwksched.InferenceRequest{
		Headers: map[string]string{reqcommon.RequestIDHeaderKey: "test-nil-body"},
		Body:    nil,
	}
	ctx := newPredictedLatencyContext(request)

	assert.NotNil(t, ctx)
	assert.Equal(t, 0, ctx.inputTokenCount)
}

func TestNewPredictedLatencyContext_ChatCompletionsPrompt(t *testing.T) {
	request := createTestChatCompletionsInferenceRequest("test-chat", 1.0, 0.05)
	ctx := newPredictedLatencyContext(request)

	assert.NotNil(t, ctx)
	assert.Equal(t, 8, ctx.inputTokenCount)
}

func TestNewPredictedLatencyContext_GenerateUsesTokenIDCount(t *testing.T) {
	request := createTestInferenceRequestWithBody("test-generate", 1.0, 0.05, &fwkrequest.InferenceRequestBody{
		Generate:         &fwkrequest.GenerateRequest{TokenIDs: []uint32{1, 2, 3, 4, 5}},
		TokenizedRequest: &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{TokenIDs: make([]uint32, 5)}}},
	})
	ctx := newPredictedLatencyContext(request)

	assert.NotNil(t, ctx)
	assert.Equal(t, 5, ctx.inputTokenCount)
}

func TestPredictedLatency_SetAndGetSLOContext(t *testing.T) {
	router := createTestRouter()
	request := createTestInferenceRequest("test", 100, 50)
	predictedLatencyCtx := newPredictedLatencyContext(request)

	// Set context
	router.setPredictedLatencyContextForRequest(request, predictedLatencyCtx)

	// Get context
	retrievedCtx, err := router.getPredictedLatencyContextForRequest(request)

	require.NoError(t, err)
	assert.Equal(t, predictedLatencyCtx, retrievedCtx)
}

func TestPredictedLatency_GetSLOContext_NotFound(t *testing.T) {
	router := createTestRouter()
	request := createTestInferenceRequest("test", 100, 50)

	// Try to get context that doesn't exist
	ctx, err := router.getPredictedLatencyContextForRequest(request)

	assert.Error(t, err)
	assert.Nil(t, ctx)
	assert.Contains(t, err.Error(), "SLO context not found")
}

func TestPredictedLatency_DeleteSLOContext(t *testing.T) {
	router := createTestRouter()
	request := createTestInferenceRequest("test", 100, 50)
	predictedLatencyCtx := newPredictedLatencyContext(request)

	// Set and then delete context
	router.setPredictedLatencyContextForRequest(request, predictedLatencyCtx)
	router.deletePredictedLatencyContextForRequest(request)

	// Verify it's deleted
	ctx, err := router.getPredictedLatencyContextForRequest(request)
	assert.Error(t, err)
	assert.Nil(t, ctx)
}

func TestPredictedLatency_PreRequest_NoSchedulingResult(t *testing.T) {
	router := createTestRouter()
	ctx := context.Background()
	request := createTestInferenceRequest("test", 100, 50)

	// Call PreRequest with nil scheduling result
	_ = router.PreRequest(ctx, request, nil)

	// Should not create SLO context
	_, err := router.getPredictedLatencyContextForRequest(request)
	assert.Error(t, err)
}

func TestPredictedLatency_PreRequest_EmptySchedulingResult(t *testing.T) {
	router := createTestRouter()
	ctx := context.Background()
	request := createTestInferenceRequest("test", 100, 50)

	schedulingResult := &fwksched.SchedulingResult{
		ProfileResults: map[string]*fwksched.ProfileRunResult{},
	}

	// Call PreRequest with empty scheduling result
	_ = router.PreRequest(ctx, request, schedulingResult)

	// Should not create SLO context
	_, err := router.getPredictedLatencyContextForRequest(request)
	assert.Error(t, err)
}

func TestPredictedLatency_PreRequest_Success(t *testing.T) {
	router := createTestRouter()
	mockPredictor := new(mockPredictor)
	router.latencypredictor = mockPredictor

	ctx := context.Background()
	endpoint := createTestEndpoint("test-pod", 1, 1, 1)
	request := createTestInferenceRequest("test", 100, 50)
	schedulingResult := createTestSchedulingResult(endpoint.GetMetadata())

	// Create and set initial SLO context
	predictedLatencyCtx := newPredictedLatencyContext(request)
	predictedLatencyCtx.avgTPOTSLO = 50
	router.setPredictedLatencyContextForRequest(request, predictedLatencyCtx)

	// Initialize the request priority queue
	router.runningRequestLists.Store(endpoint.GetMetadata().ID, newRequestPriorityQueue())

	beforeTime := time.Now()
	_ = router.PreRequest(ctx, request, schedulingResult)
	afterTime := time.Now()

	// Verify SLO context was updated
	retrievedCtx, err := router.getPredictedLatencyContextForRequest(request)
	require.NoError(t, err)
	assert.Equal(t, endpoint.GetMetadata(), retrievedCtx.targetMetadata)
	assert.Equal(t, schedulingResult, retrievedCtx.schedulingResult)
	assert.True(t, retrievedCtx.requestReceivedTimestamp.After(beforeTime) ||
		retrievedCtx.requestReceivedTimestamp.Equal(beforeTime))
	assert.True(t, retrievedCtx.requestReceivedTimestamp.Before(afterTime) ||
		retrievedCtx.requestReceivedTimestamp.Equal(afterTime))
}

func TestPredictedLatency_PreRequest_AddsToQueue(t *testing.T) {
	router := createTestRouter()
	mockPredictor := new(mockPredictor)
	router.latencypredictor = mockPredictor

	ctx := context.Background()
	endpoint := createTestEndpoint("test-pod", 1, 1, 1)
	request := createTestInferenceRequest("test", 100, 50)
	schedulingResult := createTestSchedulingResult(endpoint.GetMetadata())

	// Create and set initial SLO context
	predictedLatencyCtx := newPredictedLatencyContext(request)
	predictedLatencyCtx.avgTPOTSLO = 50
	router.setPredictedLatencyContextForRequest(request, predictedLatencyCtx)

	// PreRequest should create the queue
	_ = router.PreRequest(ctx, request, schedulingResult)

	// Verify queue was created and request was added
	value, exists := router.runningRequestLists.Load(endpoint.GetMetadata().ID)
	assert.True(t, exists, "Queue should be created for endpoint")
	assert.NotNil(t, value)
	queue := value.(*requestPriorityQueue)
	assert.NotNil(t, queue)
}

func TestPredictedLatency_PreRequest_QueueAlreadyExists(t *testing.T) {
	router := createTestRouter()
	mockPredictor := new(mockPredictor)
	router.latencypredictor = mockPredictor

	ctx := context.Background()
	endpoint := createTestEndpoint("test-pod", 1, 1, 1)
	request1 := createTestInferenceRequest("test-id-1", 100, 50)
	request2 := createTestInferenceRequest("test-id-2", 100, 50)
	schedulingResult := createTestSchedulingResult(endpoint.GetMetadata())

	// Create and set initial SLO contexts
	predictedLatencyCtx1 := newPredictedLatencyContext(request1)
	predictedLatencyCtx1.avgTPOTSLO = 50
	router.setPredictedLatencyContextForRequest(request1, predictedLatencyCtx1)

	predictedLatencyCtx2 := newPredictedLatencyContext(request2)
	predictedLatencyCtx2.avgTPOTSLO = 50
	router.setPredictedLatencyContextForRequest(request2, predictedLatencyCtx2)
	// Add first request
	_ = router.PreRequest(ctx, request1, schedulingResult)

	// Add second request to same pod
	_ = router.PreRequest(ctx, request2, schedulingResult)

	// Verify both are in the same queue
	value, exists := router.runningRequestLists.Load(endpoint.GetMetadata().ID)
	assert.True(t, exists)
	assert.NotNil(t, value)
}

func TestPredictedLatency_ResponseHeader_NilPredictor(t *testing.T) {
	router := createTestRouter()
	router.latencypredictor = nil

	ctx := context.Background()
	endpoint := createTestEndpoint("test-pod", 1, 1, 1)
	request := createTestInferenceRequest("test", 100, 50)
	response := &fwkrh.Response{}

	predictedLatencyCtx := newPredictedLatencyContext(request)
	router.setPredictedLatencyContextForRequest(request, predictedLatencyCtx)

	// Should not panic and should return early
	router.ResponseHeader(ctx, request, response, endpoint.GetMetadata())

	// Context should still exist
	_, err := router.getPredictedLatencyContextForRequest(request)
	assert.NoError(t, err)
}

func TestPredictedLatency_ResponseHeader_NoPod(t *testing.T) {
	router := createTestRouter()
	mockPredictor := new(mockPredictor)
	router.latencypredictor = mockPredictor

	ctx := context.Background()
	request := createTestInferenceRequest("test", 100, 50)
	response := &fwkrh.Response{}

	predictedLatencyCtx := newPredictedLatencyContext(request)
	router.setPredictedLatencyContextForRequest(request, predictedLatencyCtx)

	// Should not panic with nil pod
	router.ResponseHeader(ctx, request, response, nil)

	// Predictor should not be called

}

func TestPredictedLatency_ResponseHeader_NoContext(t *testing.T) {
	router := createTestRouter()
	mockPredictor := new(mockPredictor)
	router.latencypredictor = mockPredictor

	ctx := context.Background()
	endpoint := createTestEndpoint("test-pod", 1, 1, 1)
	request := createTestInferenceRequest("test", 100, 50)
	response := &fwkrh.Response{}

	// Don't set SLO context
	router.ResponseHeader(ctx, request, response, endpoint.GetMetadata())

	// Should handle missing context gracefully

}

func TestPredictedLatency_StreamingMode_ResponseBody_NilPredictor(t *testing.T) {
	router := createTestRouter()
	router.latencypredictor = nil

	ctx := context.Background()
	endpoint := createTestEndpoint("test-pod", 1, 1, 1)
	request := createTestInferenceRequest("test", 100, 50)
	response := &fwkrh.Response{}

	predictedLatencyCtx := newPredictedLatencyContext(request)
	router.setPredictedLatencyContextForRequest(request, predictedLatencyCtx)

	// Should not panic and should return early
	router.ResponseBody(ctx, request, response, endpoint.GetMetadata())

	// Context should still exist
	_, err := router.getPredictedLatencyContextForRequest(request)
	assert.NoError(t, err)
}
func TestPredictedLatency_StreamingMode_ResponseBody_FirstToken(t *testing.T) {
	router := createTestRouter()
	mockPredictor := new(mockPredictor)
	router.latencypredictor = mockPredictor

	ctx := context.Background()
	endpoint := createTestEndpoint("test-pod", 1, 1, 1)
	request := createTestInferenceRequest("test", 100, 50)
	response := &fwkrh.Response{}
	schedulingResult := createTestSchedulingResult(endpoint.GetMetadata())

	predictedLatencyCtx := newPredictedLatencyContext(request)
	predictedLatencyCtx.targetMetadata = endpoint.GetMetadata()
	predictedLatencyCtx.requestReceivedTimestamp = time.Now().Add(-100 * time.Millisecond)
	predictedLatencyCtx.schedulingResult = schedulingResult
	predictedLatencyCtx.targetModel = request.TargetModel
	predictedLatencyCtx.ttftSLO = 100
	predictedLatencyCtx.avgTPOTSLO = 50
	predictedLatencyCtx.incomingModelName = testModelName
	predictedLatencyCtx.predictedTTFT = 80.0
	predictedLatencyCtx.avgPredictedTPOT = 30.0

	predictedLatencyCtx.lastSeenMetrics["prefill"] = &fwkdl.Metrics{
		KVCacheUsagePercent: 0.5,
		WaitingQueueSize:    1,
		RunningRequestsSize: 1,
	}
	predictedLatencyCtx.lastSeenMetrics["default"] = &fwkdl.Metrics{
		KVCacheUsagePercent: 0.5,
		WaitingQueueSize:    1,
		RunningRequestsSize: 1,
	}

	router.setPredictedLatencyContextForRequest(request, predictedLatencyCtx)

	// Initialize the queue and add the request
	queue := newRequestPriorityQueue()
	queue.Add(request.RequestID, 50.0)
	router.runningRequestLists.Store(endpoint.GetMetadata().ID, queue)

	beforeTime := time.Now()
	router.ResponseBody(ctx, request, response, endpoint.GetMetadata())
	afterTime := time.Now()

	// Verify first token timestamp was set
	retrievedCtx, err := router.getPredictedLatencyContextForRequest(request)
	require.NoError(t, err)

	assert.GreaterOrEqual(t, retrievedCtx.ttft, float64(100), "ttft should be set to >= 100ms")

	assert.True(t, retrievedCtx.lastTokenTimestamp.After(beforeTime) ||
		retrievedCtx.lastTokenTimestamp.Equal(beforeTime))
	assert.True(t, retrievedCtx.lastTokenTimestamp.Before(afterTime) ||
		retrievedCtx.lastTokenTimestamp.Equal(afterTime))
}

func TestPredictedLatency_NonStreamingMode_ResponseBody_FirstToken(t *testing.T) {
	router := createTestRouter()
	router.config.StreamingMode = false // Non-streaming mode
	mockPredictor := new(mockPredictor)
	router.latencypredictor = mockPredictor

	ctx := context.Background()
	endpoint := createTestEndpoint("test-pod", 1, 1, 1)
	request := createTestInferenceRequest("test", 100, 50)
	response := &fwkrh.Response{} // EndOfStream is false
	schedulingResult := createTestSchedulingResult(endpoint.GetMetadata())

	predictedLatencyCtx := newPredictedLatencyContext(request)
	predictedLatencyCtx.targetMetadata = endpoint.GetMetadata()
	predictedLatencyCtx.requestReceivedTimestamp = time.Now().Add(-100 * time.Millisecond)
	predictedLatencyCtx.schedulingResult = schedulingResult
	predictedLatencyCtx.targetModel = request.TargetModel

	router.setPredictedLatencyContextForRequest(request, predictedLatencyCtx)

	router.ResponseBody(ctx, request, response, endpoint.GetMetadata())

	// Verify that in non-streaming mode it returns early and does NOT set ttft or lastTokenTimestamp
	retrievedCtx, err := router.getPredictedLatencyContextForRequest(request)
	require.NoError(t, err)

	assert.Zero(t, retrievedCtx.ttft, "ttft should not be set because it should early return in non-streaming mode")
	assert.True(t, retrievedCtx.lastTokenTimestamp.IsZero(), "lastTokenTimestamp should not be set")
}

func TestPredictedLatency_StreamingMode_ResponseBody_SubsequentTokens(t *testing.T) {
	router := createTestRouter()
	mockPredictor := new(mockPredictor)
	router.latencypredictor = mockPredictor

	ctx := context.Background()
	endpoint := createTestEndpoint("test-pod", 1, 1, 1)
	request := createTestInferenceRequest("test", 100, 50)
	response := &fwkrh.Response{}
	schedulingResult := createTestSchedulingResult(endpoint.GetMetadata())

	predictedLatencyCtx := newPredictedLatencyContext(request)
	predictedLatencyCtx.targetMetadata = endpoint.GetMetadata()
	predictedLatencyCtx.requestReceivedTimestamp = time.Now()
	predictedLatencyCtx.schedulingResult = schedulingResult
	predictedLatencyCtx.targetModel = request.TargetModel
	predictedLatencyCtx.ttftSLO = 100
	predictedLatencyCtx.avgTPOTSLO = 50
	predictedLatencyCtx.incomingModelName = testModelName
	predictedLatencyCtx.predictedTTFT = 80.0
	predictedLatencyCtx.avgPredictedTPOT = 30.0
	// ADD THIS - populate metrics
	predictedLatencyCtx.lastSeenMetrics["prefill"] = &fwkdl.Metrics{
		KVCacheUsagePercent: 0.5,
		WaitingQueueSize:    1,
		RunningRequestsSize: 1,
	}
	predictedLatencyCtx.lastSeenMetrics["default"] = &fwkdl.Metrics{
		KVCacheUsagePercent: 0.5,
		WaitingQueueSize:    1,
		RunningRequestsSize: 1,
	}
	firstTokenTime := time.Now().Add(-100 * time.Millisecond)

	router.setPredictedLatencyContextForRequest(request, predictedLatencyCtx)

	// Initialize the queue and add the request
	queue := newRequestPriorityQueue()
	queue.Add(request.RequestID, 50.0)
	router.runningRequestLists.Store(endpoint.GetMetadata().ID, queue)

	router.ResponseBody(ctx, request, response, endpoint.GetMetadata())

	// Verify token timestamp was updated
	retrievedCtx, err := router.getPredictedLatencyContextForRequest(request)
	require.NoError(t, err)
	assert.True(t, retrievedCtx.lastTokenTimestamp.After(firstTokenTime))
}

func TestPredictedLatency_StreamingMode_ResponseBody_FinalToken_QueueNotFound(t *testing.T) {
	router := createTestRouter()
	mockPredictor := new(mockPredictor)
	router.latencypredictor = mockPredictor

	ctx := context.Background()
	endpoint := createTestEndpoint("test-pod", 1, 1, 1)
	request := createTestInferenceRequest("test", 100, 50)
	response := &fwkrh.Response{EndOfStream: true}

	predictedLatencyCtx := newPredictedLatencyContext(request)
	predictedLatencyCtx.incomingModelName = testModelName
	predictedLatencyCtx.targetMetadata = endpoint.GetMetadata() // ADD THIS to avoid other issues
	router.setPredictedLatencyContextForRequest(request, predictedLatencyCtx)

	// Create an EMPTY queue (not nil, but empty) to test queue.Remove behavior
	router.runningRequestLists.Store(endpoint.GetMetadata().ID, newRequestPriorityQueue())

	// Should handle gracefully when request is not in queue
	router.ResponseBody(ctx, request, response, endpoint.GetMetadata())

	// Context should be deleted
	_, err := router.getPredictedLatencyContextForRequest(request)
	assert.Error(t, err)
}
func TestPredictedLatency_StreamingMode_ResponseBody_NoContext(t *testing.T) {
	router := createTestRouter()
	mockPredictor := new(mockPredictor)
	router.latencypredictor = mockPredictor

	ctx := context.Background()
	endpoint := createTestEndpoint("test-pod", 1, 1, 1)
	request := createTestInferenceRequest("test", 100, 50)
	response := &fwkrh.Response{}

	// Don't set SLO context - should handle gracefully
	router.ResponseBody(ctx, request, response, endpoint.GetMetadata())

	// Should not panic

}

func TestPredictedLatency_StreamingMode_ResponseBody_FinalToken_Success(t *testing.T) {
	router := createTestRouter()
	mockPredictor := new(mockPredictor)
	router.latencypredictor = mockPredictor

	ctx := context.Background()
	endpoint := createTestEndpoint("test-pod", 1, 1, 1)
	request := createTestInferenceRequest("test", 100, 50)
	response := &fwkrh.Response{EndOfStream: true}

	// Create queue and add request
	queue := newRequestPriorityQueue()
	router.runningRequestLists.Store(endpoint.GetMetadata().ID, queue)
	queue.Add(request.RequestID, 50.0)

	predictedLatencyCtx := newPredictedLatencyContext(request)
	predictedLatencyCtx.ttft = 80
	predictedLatencyCtx.avgTPOT = 30
	predictedLatencyCtx.predictedTTFT = 85
	predictedLatencyCtx.avgPredictedTPOT = 32
	predictedLatencyCtx.ttftSLO = 100
	predictedLatencyCtx.avgTPOTSLO = 50
	predictedLatencyCtx.incomingModelName = "incoming-model"
	predictedLatencyCtx.targetMetadata = endpoint.GetMetadata()
	router.setPredictedLatencyContextForRequest(request, predictedLatencyCtx)

	router.ResponseBody(ctx, request, response, endpoint.GetMetadata())

	// Verify context was deleted
	_, err := router.getPredictedLatencyContextForRequest(request)
	assert.Error(t, err)

	// Verify request was removed from queue
	assert.Equal(t, 0, queue.Len())
}

func TestPredictedLatency_StreamingMode_ResponseBody_FinalToken_NilPredictor(t *testing.T) {
	router := createTestRouter()
	router.latencypredictor = nil

	ctx := context.Background()
	endpoint := createTestEndpoint("test-pod", 1, 1, 1)
	request := createTestInferenceRequest("test", 100, 50)
	response := &fwkrh.Response{EndOfStream: true}

	predictedLatencyCtx := newPredictedLatencyContext(request)
	router.setPredictedLatencyContextForRequest(request, predictedLatencyCtx)

	// Should not panic
	router.ResponseBody(ctx, request, response, endpoint.GetMetadata())

	// Context should still exist (deletion happens only with predictor)
	_, err := router.getPredictedLatencyContextForRequest(request)
	assert.NoError(t, err)
}

func TestPredictedLatency_StreamingMode_ResponseBody_FinalToken_NoPod(t *testing.T) {
	router := createTestRouter()
	mockPredictor := new(mockPredictor)
	router.latencypredictor = mockPredictor

	ctx := context.Background()
	request := createTestInferenceRequest("test", 100, 50)
	response := &fwkrh.Response{}

	predictedLatencyCtx := newPredictedLatencyContext(request)
	router.setPredictedLatencyContextForRequest(request, predictedLatencyCtx)

	// Should not panic with nil pod
	router.ResponseBody(ctx, request, response, nil)

	// Context should still exist (deletion happens only with validpod.GetPod())
	_, err := router.getPredictedLatencyContextForRequest(request)
	assert.NoError(t, err)
}

func TestPredictedLatency_StreamingMode_ResponseBody_FinalToken_NoContext(t *testing.T) {
	router := createTestRouter()
	mockPredictor := new(mockPredictor)
	router.latencypredictor = mockPredictor

	ctx := context.Background()
	endpoint := createTestEndpoint("test-pod", 1, 1, 1)
	request := createTestInferenceRequest("test", 100, 50)
	response := &fwkrh.Response{EndOfStream: true}

	// Don't set SLO context - should handle gracefully
	router.ResponseBody(ctx, request, response, endpoint.GetMetadata())
}

func TestPredictedLatency_StreamingMode_ResponseBody_FinalToken_WithMetrics(t *testing.T) {
	router := createTestRouter()
	mockPredictor := new(mockPredictor)
	router.latencypredictor = mockPredictor

	ctx := context.Background()
	endpoint := createTestEndpoint("test-pod", 1, 1, 1)
	request := createTestInferenceRequest("test", 100, 50)
	response := &fwkrh.Response{EndOfStream: true}

	// Create queue
	queue := newRequestPriorityQueue()
	router.runningRequestLists.Store(endpoint.GetMetadata().ID, queue)
	queue.Add(request.RequestID, 50.0)

	predictedLatencyCtx := newPredictedLatencyContext(request)
	predictedLatencyCtx.ttft = 80
	predictedLatencyCtx.avgTPOT = 30
	predictedLatencyCtx.predictedTTFT = 85
	predictedLatencyCtx.avgPredictedTPOT = 32
	predictedLatencyCtx.ttftSLO = 100
	predictedLatencyCtx.avgTPOTSLO = 50
	predictedLatencyCtx.incomingModelName = "incoming-model"
	router.setPredictedLatencyContextForRequest(request, predictedLatencyCtx)

	// Should record metrics without panicking
	router.ResponseBody(ctx, request, response, endpoint.GetMetadata())

	// Verify cleanup
	_, err := router.getPredictedLatencyContextForRequest(request)
	assert.Error(t, err)
}

func TestPredictedLatency_ResponseBody_TTFTSLOViolationCountsTimeSinceReceived(t *testing.T) {
	// The request was dispatched one second ago and its first token came 700 ms later.
	// Its TTFT SLO is 800 ms.
	dispatched := time.Now().Add(-time.Second)
	tests := []struct {
		name           string
		received       time.Time // when the EPP received the request
		wantViolations float64
	}{
		{name: "received time not set", wantViolations: 0},
		{name: "first token 750 ms after the request was received", received: dispatched.Add(-50 * time.Millisecond), wantViolations: 0},
		{name: "first token 940 ms after the request was received", received: dispatched.Add(-240 * time.Millisecond), wantViolations: 1},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			router := createTestRouter()
			router.latencypredictor = new(mockPredictor)
			endpoint := createTestEndpoint("test-pod", 1, 1, 1)
			request := createTestInferenceRequest("test", 800, 0)
			request.ReceivedTimestamp = tt.received

			predictedLatencyCtx := newPredictedLatencyContext(request)
			predictedLatencyCtx.requestReceivedTimestamp = dispatched
			predictedLatencyCtx.ttft = 700
			predictedLatencyCtx.ttftSLO = 800
			predictedLatencyCtx.incomingModelName = testModelName
			router.setPredictedLatencyContextForRequest(request, predictedLatencyCtx)

			violations := llmdSloViolationCounter.WithLabelValues("", "", testModelName, "", typeTTFT)
			before := testutil.ToFloat64(violations)
			router.ResponseBody(context.Background(), request, &fwkrh.Response{EndOfStream: true}, endpoint.GetMetadata())

			assert.Equal(t, tt.wantViolations, testutil.ToFloat64(violations)-before)
			// The ttft gauge stays the endpoint's TTFT, measured from PreRequest.
			assert.Equal(t, 0.7, testutil.ToFloat64(llmdInferenceGauges.WithLabelValues("", "", testModelName, "", typeTTFT)))
		})
	}
}

func TestPredictedLatency_ResponseBody_TPOTSLOViolationWithoutTTFTSLO(t *testing.T) {
	router := createTestRouter()
	router.latencypredictor = new(mockPredictor)
	endpoint := createTestEndpoint("test-pod", 1, 1, 1)
	request := createTestInferenceRequest("test", 0, 50)

	predictedLatencyCtx := newPredictedLatencyContext(request)
	predictedLatencyCtx.ttft = 700
	predictedLatencyCtx.avgTPOT = 60
	predictedLatencyCtx.avgTPOTSLO = 50
	predictedLatencyCtx.incomingModelName = testModelName
	router.setPredictedLatencyContextForRequest(request, predictedLatencyCtx)

	violations := llmdSloViolationCounter.WithLabelValues("", "", testModelName, "", typeTPOT)
	before := testutil.ToFloat64(violations)
	router.ResponseBody(context.Background(), request, &fwkrh.Response{EndOfStream: true}, endpoint.GetMetadata())

	assert.Equal(t, 1.0, testutil.ToFloat64(violations)-before)
}

func TestResponseBodySLOEvaluations(t *testing.T) {
	tests := []struct {
		name        string
		ttftSLO     float64
		tpotSLO     float64
		ttft        float64
		tpot        float64
		status      string
		termination fwkrh.TerminationCause
		wantTTFT    float64
		wantTPOT    float64
	}{
		{name: "both", ttftSLO: 100, tpotSLO: 50, ttft: 80, tpot: 30, wantTTFT: 1, wantTPOT: 1},
		{name: "ttft_only", ttftSLO: 100, ttft: 80, tpot: 30, wantTTFT: 1},
		{name: "tpot_only", tpotSLO: 50, ttft: 80, tpot: 30, wantTPOT: 1},
		{name: "no_slos", ttft: 80, tpot: 30},
		{name: "negative_slos", ttftSLO: -1, tpotSLO: -1, ttft: 80, tpot: 30},
		{name: "no_observation", ttftSLO: 100, tpotSLO: 50},
		{name: "no_tpot_observation", ttftSLO: 100, tpotSLO: 50, ttft: 80, wantTTFT: 1},
		{name: "error_response", ttftSLO: 100, tpotSLO: 50, ttft: 80, tpot: 30, status: "500"},
		{name: "interrupted_with_observations", ttftSLO: 100, tpotSLO: 50, ttft: 80, tpot: 30,
			termination: fwkrh.TerminationCauseClientDisconnect, wantTTFT: 1, wantTPOT: 1},
		{name: "interrupted_without_observations", ttftSLO: 100, tpotSLO: 50,
			termination: fwkrh.TerminationCauseClientDisconnect},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			resetMetrics()
			t.Cleanup(resetMetrics)
			router := createTestRouter()
			router.latencypredictor = &mockPredictor{}
			endpoint := createTestEndpoint("test-pod", 1, 1, 1)
			request := createTestInferenceRequest("slo-evaluations", tt.ttftSLO, tt.tpotSLO)
			plCtx := newPredictedLatencyContext(request)
			plCtx.ttft, plCtx.avgTPOT = tt.ttft, tt.tpot
			plCtx.ttftSLO, plCtx.avgTPOTSLO = tt.ttftSLO, tt.tpotSLO
			plCtx.incomingModelName = testModelName
			router.setPredictedLatencyContextForRequest(request, plCtx)
			response := &fwkrh.Response{EndOfStream: true, Headers: statusHeaders(tt.status), TerminationCause: tt.termination}
			router.ResponseBody(t.Context(), request, response, endpoint.GetMetadata())
			router.ResponseBody(t.Context(), request, response, endpoint.GetMetadata())

			registry := prometheus.NewRegistry()
			require.NoError(t, registry.Register(llmdSloEvaluatedCounter))
			families, err := registry.Gather()
			require.NoError(t, err)
			counts := map[string]float64{}
			for _, family := range families {
				for _, metric := range family.GetMetric() {
					for _, label := range metric.GetLabel() {
						if label.GetName() == "type" {
							counts[label.GetValue()] = metric.GetCounter().GetValue()
						}
					}
				}
			}
			require.Equal(t, tt.wantTTFT, counts[typeTTFT])
			require.Equal(t, tt.wantTPOT, counts[typeTPOT])
			if tt.wantTTFT == 0 {
				require.NotContains(t, counts, typeTTFT)
			}
			if tt.wantTPOT == 0 {
				require.NotContains(t, counts, typeTPOT)
			}
		})
	}
}

func TestPredictedLatency_StreamingMode_ResponseBody_FinalToken_NoSLOs(t *testing.T) {
	router := createTestRouter()
	mockPredictor := new(mockPredictor)
	router.latencypredictor = mockPredictor

	ctx := context.Background()
	endpoint := createTestEndpoint("test-pod", 1, 1, 1)
	request := createTestInferenceRequest("test-id", 0, 0) // No SLOs
	response := &fwkrh.Response{EndOfStream: true}

	// Create queue
	queue := newRequestPriorityQueue()
	router.runningRequestLists.Store(endpoint.GetMetadata().ID, queue)
	queue.Add(request.RequestID, 0)

	predictedLatencyCtx := newPredictedLatencyContext(request)
	predictedLatencyCtx.ttft = 80
	predictedLatencyCtx.avgTPOT = 30
	predictedLatencyCtx.incomingModelName = testModelName
	router.setPredictedLatencyContextForRequest(request, predictedLatencyCtx)

	// Should handle missing SLOs gracefully
	router.ResponseBody(ctx, request, response, endpoint.GetMetadata())

	// Verify cleanup
	_, err := router.getPredictedLatencyContextForRequest(request)
	assert.Error(t, err)
}

func TestPredictedLatency_StreamingMode_ResponseBody_FinalToken(t *testing.T) {
	router := createTestRouter()
	router.config.StreamingMode = true
	mockPredictor := new(mockPredictor)
	router.latencypredictor = mockPredictor

	ctx := context.Background()
	endpoint := createTestEndpoint("test-pod", 1, 1, 1)
	request := createTestInferenceRequest("test", 100, 50)
	response := &fwkrh.Response{EndOfStream: true} // True
	schedulingResult := createTestSchedulingResult(endpoint.GetMetadata())

	predictedLatencyCtx := newPredictedLatencyContext(request)
	predictedLatencyCtx.targetMetadata = endpoint.GetMetadata()
	predictedLatencyCtx.requestReceivedTimestamp = time.Now().Add(-200 * time.Millisecond)
	predictedLatencyCtx.schedulingResult = schedulingResult
	predictedLatencyCtx.targetModel = request.TargetModel
	predictedLatencyCtx.ttft = 100 // TTFT > 0: means first token already arrived (False for FirstChunk)

	router.setPredictedLatencyContextForRequest(request, predictedLatencyCtx)

	// Initialize the queue and add the request
	queue := newRequestPriorityQueue()
	queue.Add(request.RequestID, 50.0)
	router.runningRequestLists.Store(endpoint.GetMetadata().ID, queue)

	router.ResponseBody(ctx, request, response, endpoint.GetMetadata())

	// Context should be deleted when EndOfStream is reached
	_, err := router.getPredictedLatencyContextForRequest(request)
	assert.Error(t, err)
}

func TestPredictedLatency_StreamingMode_ResponseBody_SingleChunk(t *testing.T) {
	router := createTestRouter()
	router.config.StreamingMode = true
	mockPredictor := new(mockPredictor)
	router.latencypredictor = mockPredictor

	ctx := context.Background()
	endpoint := createTestEndpoint("test-pod", 1, 1, 1)
	request := createTestInferenceRequest("test", 100, 50)
	response := &fwkrh.Response{EndOfStream: true} // True
	schedulingResult := createTestSchedulingResult(endpoint.GetMetadata())

	predictedLatencyCtx := newPredictedLatencyContext(request)
	predictedLatencyCtx.targetMetadata = endpoint.GetMetadata()
	predictedLatencyCtx.requestReceivedTimestamp = time.Now().Add(-150 * time.Millisecond)
	predictedLatencyCtx.schedulingResult = schedulingResult
	predictedLatencyCtx.targetModel = request.TargetModel
	// ttft == 0: First chunk and Final chunk at the same time

	router.setPredictedLatencyContextForRequest(request, predictedLatencyCtx)

	// Initialize the queue and add the request
	queue := newRequestPriorityQueue()
	queue.Add(request.RequestID, 50.0)
	router.runningRequestLists.Store(endpoint.GetMetadata().ID, queue)

	router.ResponseBody(ctx, request, response, endpoint.GetMetadata())

	// Context should be deleted when EndOfStream is reached
	_, err := router.getPredictedLatencyContextForRequest(request)
	assert.Error(t, err)
}

func TestPredictedLatency_NonStreamingMode_ResponseBody_FinalToken(t *testing.T) {
	router := createTestRouter()
	router.config.StreamingMode = false
	mockPredictor := new(mockPredictor)
	router.latencypredictor = mockPredictor

	ctx := context.Background()
	endpoint := createTestEndpoint("test-pod", 1, 1, 1)
	request := createTestInferenceRequest("test", 100, 50)
	response := &fwkrh.Response{EndOfStream: true} // True
	schedulingResult := createTestSchedulingResult(endpoint.GetMetadata())

	predictedLatencyCtx := newPredictedLatencyContext(request)
	predictedLatencyCtx.targetMetadata = endpoint.GetMetadata()
	predictedLatencyCtx.requestReceivedTimestamp = time.Now().Add(-300 * time.Millisecond)
	predictedLatencyCtx.schedulingResult = schedulingResult
	predictedLatencyCtx.targetModel = request.TargetModel
	// ttft == 0: For non-streaming, TTFT happens when EndOfStream is true

	router.setPredictedLatencyContextForRequest(request, predictedLatencyCtx)

	// Initialize the queue and add the request
	queue := newRequestPriorityQueue()
	queue.Add(request.RequestID, 50.0)
	router.runningRequestLists.Store(endpoint.GetMetadata().ID, queue)

	router.ResponseBody(ctx, request, response, endpoint.GetMetadata())

	// Context should be deleted when EndOfStream is reached
	_, err := router.getPredictedLatencyContextForRequest(request)
	assert.Error(t, err)
}

// TestPredictedLatency_ResponseBody_CleansUpContext_WhenPreRequestSkipped
// covers the race where the director's Produce window times out: PreRequest
// sees no SLO context and returns early, but the Produce goroutine later
// publishes the context anyway. ResponseBody must still clean up that context
// at EOS so it does not leak.
func TestPredictedLatency_ResponseBody_CleansUpContext_WhenPreRequestSkipped(t *testing.T) {
	router := createTestRouter()
	router.config.StreamingMode = false
	mockPredictor := new(mockPredictor)
	router.latencypredictor = mockPredictor

	ctx := context.Background()
	endpoint := createTestEndpoint("test-pod", 1, 1, 1)
	request := createTestInferenceRequest("orphan-test", 100, 50)
	response := &fwkrh.Response{EndOfStream: true}
	schedulingResult := createTestSchedulingResult(endpoint.GetMetadata())

	// Build an SLO context the way Produce would have, but skip the PreRequest
	// step. This mirrors the production race: Produce raced past the director's
	// timeout and published a context that PreRequest never saw.
	predictedLatencyCtx := newPredictedLatencyContext(request)
	predictedLatencyCtx.targetMetadata = endpoint.GetMetadata()
	predictedLatencyCtx.schedulingResult = schedulingResult
	predictedLatencyCtx.targetModel = request.TargetModel
	predictedLatencyCtx.requestReceivedTimestamp = time.Now().Add(-50 * time.Millisecond)
	predictedLatencyCtx.inputTokenCount = 4096
	router.setPredictedLatencyContextForRequest(request, predictedLatencyCtx)

	queue := newRequestPriorityQueue()
	queue.Add(request.RequestID, 50.0)
	router.runningRequestLists.Store(endpoint.GetMetadata().ID, queue)

	router.ResponseBody(ctx, request, response, endpoint.GetMetadata())

	// The SLO context should still be cleaned up so we don't leak memory.
	_, err := router.getPredictedLatencyContextForRequest(request)
	assert.Error(t, err, "SLO context should be removed at EOS even on the orphan path")
}

func TestPredictedLatency_CheckPredictor_NilPod(t *testing.T) {
	router := createTestRouter()
	logger := logr.Discard()

	result := router.checkPredictor(logger, nil)

	assert.False(t, result)
}

func TestPredictedLatency_CheckPredictor_NilPredictor(t *testing.T) {
	router := createTestRouter()
	router.latencypredictor = nil
	logger := logr.Discard()
	endpoint := createTestEndpoint("test-pod", 1, 1, 1)

	result := router.checkPredictor(logger, endpoint.GetMetadata())

	assert.False(t, result)
}

func TestPredictedLatency_CheckPredictor_Success(t *testing.T) {
	router := createTestRouter()
	mockPredictor := new(mockPredictor)
	router.latencypredictor = mockPredictor
	logger := logr.Discard()
	endpoint := createTestEndpoint("test-pod", 1, 1, 1)

	result := router.checkPredictor(logger, endpoint.GetMetadata())

	assert.True(t, result)
}

func TestPredictedLatencyContext_Fields(t *testing.T) {
	request := createTestInferenceRequest("test", 100, 50)
	ctx := newPredictedLatencyContext(request)

	// Test all field initialization
	assert.NotNil(t, ctx.lastSeenMetrics)
	assert.NotNil(t, ctx.prefixCacheScoresForEndpoints)
	assert.NotNil(t, ctx.predictionsForScheduling)
	assert.Empty(t, ctx.predictedTPOTObservations)
	assert.Zero(t, ctx.generatedTokenCount)
	assert.Zero(t, ctx.ttft)
	assert.Zero(t, ctx.avgTPOT)
	assert.Nil(t, ctx.targetMetadata)
	assert.Nil(t, ctx.schedulingResult)
	assert.Equal(t, 2, ctx.inputTokenCount)
}

func TestPredictedLatencyContext_UpdateMetrics(t *testing.T) {
	request := createTestInferenceRequest("test", 100, 50)
	ctx := newPredictedLatencyContext(request)

	// Add some metrics
	metricsState := &fwkdl.Metrics{
		KVCacheUsagePercent: 0.5,
		WaitingQueueSize:    3,
	}
	ctx.lastSeenMetrics["test-pod"] = metricsState

	assert.Len(t, ctx.lastSeenMetrics, 1)
	assert.Equal(t, 0.5, ctx.lastSeenMetrics["test-pod"].KVCacheUsagePercent)
	assert.Equal(t, 3, ctx.lastSeenMetrics["test-pod"].WaitingQueueSize)
}

func TestPredictedLatencyContext_PredictionData(t *testing.T) {
	request := createTestInferenceRequest("test", 100, 50)
	ctx := newPredictedLatencyContext(request)

	ctx.predictionsForScheduling = make(map[string]endpointPredictionResult)

	// Set prediction data
	ctx.predictionsForScheduling["pod1"] = endpointPredictionResult{Endpoint: createTestEndpoint("pod1", 0, 0, 0), TTFT: 80.0, TPOT: 25.0}
	ctx.predictionsForScheduling["pod2"] = endpointPredictionResult{Endpoint: createTestEndpoint("pod2", 0, 0, 0), TPOT: 30.0, TTFT: 85.0}

	assert.Len(t, ctx.predictionsForScheduling, 2)
	assert.Equal(t, 80.0, ctx.predictionsForScheduling["pod1"].TTFT)
	assert.Equal(t, 30.0, ctx.predictionsForScheduling["pod2"].TPOT)
}

func TestPredictedLatencyContext_PrefixCacheScores(t *testing.T) {
	request := createTestInferenceRequest("test", 100, 50)
	ctx := newPredictedLatencyContext(request)

	// Set prefix cache scores
	ctx.prefixCacheScoresForEndpoints["pod1"] = 0.8
	ctx.prefixCacheScoresForEndpoints["pod2"] = 0.6
	ctx.prefixCacheScoresForEndpoints["pod3"] = 0.9

	assert.Len(t, ctx.prefixCacheScoresForEndpoints, 3)
	assert.Equal(t, 0.8, ctx.prefixCacheScoresForEndpoints["pod1"])
	assert.Equal(t, 0.9, ctx.prefixCacheScoresForEndpoints["pod3"])
}

func TestPredictedLatency_ConcurrentContextAccess(t *testing.T) {
	router := createTestRouter()

	// Test concurrent access to context store
	var wg sync.WaitGroup
	numGoroutines := 100

	for range numGoroutines {
		wg.Go(func() {

			requestID := uuid.New().String()
			request := createTestInferenceRequest(requestID, 100, 50)
			predictedLatencyCtx := newPredictedLatencyContext(request)

			// Set context
			router.setPredictedLatencyContextForRequest(request, predictedLatencyCtx)

			// Get context
			retrievedCtx, err := router.getPredictedLatencyContextForRequest(request)
			assert.NoError(t, err)
			assert.NotNil(t, retrievedCtx)

			// Delete context
			router.deletePredictedLatencyContextForRequest(request)
		})
	}

	wg.Wait()
}

// A request dispatched to an endpoint while that endpoint's last running
// request completes must still be counted as running on the endpoint.
func TestPredictedLatency_RunningRequestCountSurvivesConcurrentCompletion(t *testing.T) {
	tests := []struct {
		name        string
		newRequests int
		iterations  int
	}{
		{name: "one new request while last running request completes", newRequests: 1, iterations: 3000},
		{name: "many new requests while last running request completes", newRequests: 8, iterations: 1500},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx := context.Background()
			router := createTestRouter()
			router.latencypredictor = new(mockPredictor)
			endpoint := createTestEndpoint("race-pod", 0.5, 1, 0)
			result := createTestSchedulingResult(endpoint.GetMetadata())

			start := func(id string) *fwksched.InferenceRequest {
				req := createTestInferenceRequest(id, 100, 50)
				router.setPredictedLatencyContextForRequest(req, newPredictedLatencyContext(req))
				return req
			}
			finish := func(req *fwksched.InferenceRequest) {
				router.ResponseBody(ctx, req, &fwkrh.Response{EndOfStream: true}, endpoint.GetMetadata())
			}

			for i := 0; i < tt.iterations; i++ {
				old := start(fmt.Sprintf("old-%d", i))
				if err := router.PreRequest(ctx, old, result); err != nil {
					t.Fatalf("iteration %d: PreRequest(old): %v", i, err)
				}
				news := make([]*fwksched.InferenceRequest, tt.newRequests)
				for j := range news {
					news[j] = start(fmt.Sprintf("new-%d-%d", i, j))
				}

				gate := make(chan struct{})
				var wg sync.WaitGroup
				wg.Add(1 + len(news))
				go func() { defer wg.Done(); <-gate; finish(old) }()
				for _, req := range news {
					go func() {
						defer wg.Done()
						<-gate
						if err := router.PreRequest(ctx, req, result); err != nil {
							t.Errorf("iteration %d: PreRequest(new): %v", i, err)
						}
					}()
				}
				close(gate)
				wg.Wait()

				if got := router.getEndpointRunningRequestCount(endpoint); got != tt.newRequests {
					t.Fatalf("iteration %d: running request count = %d after old request completed, want %d in-flight new requests", i, got, tt.newRequests)
				}
				for _, req := range news {
					finish(req)
				}
				if got := router.getEndpointRunningRequestCount(endpoint); got != 0 {
					t.Fatalf("iteration %d: running request count = %d after all requests completed, want 0", i, got)
				}
			}
		})
	}
}

func TestPredictedLatency_MultipleRequests_SamePod(t *testing.T) {
	router := createTestRouter()
	mockPredictor := new(mockPredictor)
	router.latencypredictor = mockPredictor

	ctx := context.Background()
	endpoint := createTestEndpoint("test-pod", 1, 1, 1)

	request1 := createTestInferenceRequest("test-id-1", 100, 50)
	request2 := createTestInferenceRequest("test-id-2", 100, 50)
	request3 := createTestInferenceRequest("test-id-3", 100, 50)

	schedulingResult := createTestSchedulingResult(endpoint.GetMetadata())

	// Create and set SLO contexts
	for _, req := range []*fwksched.InferenceRequest{request1, request2, request3} {
		predictedLatencyCtx := newPredictedLatencyContext(req)
		predictedLatencyCtx.avgTPOTSLO = 50
		router.setPredictedLatencyContextForRequest(req, predictedLatencyCtx)
	}

	// Add all requests
	_ = router.PreRequest(ctx, request1, schedulingResult)
	_ = router.PreRequest(ctx, request2, schedulingResult)
	_ = router.PreRequest(ctx, request3, schedulingResult)

	// Verify queue has all requests
	value, exists := router.runningRequestLists.Load(endpoint.GetMetadata().ID)
	assert.True(t, exists)
	assert.NotNil(t, value)
}

func TestPredictedLatency_RequestLifecycle_ResponseEndOfStream(t *testing.T) {
	router := createTestRouter()
	mockPredictor := new(mockPredictor)
	router.latencypredictor = mockPredictor

	ctx := context.Background()
	endpoint := createTestEndpoint("test-pod", 1, 1, 1)
	request := createTestInferenceRequest("test", 100, 50)
	response := &fwkrh.Response{}
	schedulingResult := createTestSchedulingResult(endpoint.GetMetadata())

	// Create initial context
	predictedLatencyCtx := newPredictedLatencyContext(request)
	predictedLatencyCtx.avgTPOTSLO = 50
	predictedLatencyCtx.incomingModelName = testModelName
	router.setPredictedLatencyContextForRequest(request, predictedLatencyCtx)

	// 1. PreRequest
	_ = router.PreRequest(ctx, request, schedulingResult)

	// Verify context exists
	retrievedCtx, err := router.getPredictedLatencyContextForRequest(request)
	require.NoError(t, err)
	assert.NotNil(t, retrievedCtx.targetMetadata)

	// 2. ResponseHeader
	router.ResponseHeader(ctx, request, response, endpoint.GetMetadata())

	// 3. ResponseBody (first token)
	router.ResponseBody(ctx, request, response, endpoint.GetMetadata())

	// 4. ResponseBody (subsequent tokens)
	retrievedCtx, _ = router.getPredictedLatencyContextForRequest(request)
	retrievedCtx.ttft = 100 // Mark first token received
	router.setPredictedLatencyContextForRequest(request, retrievedCtx)
	router.ResponseBody(ctx, request, response, endpoint.GetMetadata())

	// 5. ResponseComplete
	retrievedCtx, _ = router.getPredictedLatencyContextForRequest(request)
	retrievedCtx.ttft = 80
	retrievedCtx.avgTPOT = 30
	response = &fwkrh.Response{EndOfStream: true}
	router.setPredictedLatencyContextForRequest(request, retrievedCtx)
	router.ResponseBody(ctx, request, response, endpoint.GetMetadata())

	// Verify context was cleaned up
	_, err = router.getPredictedLatencyContextForRequest(request)
	assert.Error(t, err)
}

func TestPredictedLatency_MultipleRequests_DifferentPods(t *testing.T) {
	router := createTestRouter()
	mockPredictor := new(mockPredictor)
	router.latencypredictor = mockPredictor

	ctx := context.Background()

	endpoint1 := createTestEndpoint("test-pod-1", 1, 1, 1)
	endpoint2 := createTestEndpoint("test-pod-2", 1, 1, 1)

	request1 := createTestInferenceRequest("test-id-1", 100, 50)
	request2 := createTestInferenceRequest("test-id-2", 100, 50)

	schedulingResult1 := createTestSchedulingResult(endpoint1.GetMetadata())
	schedulingResult2 := createTestSchedulingResult(endpoint2.GetMetadata())

	// Create and set SLO contexts
	predictedLatencyCtx1 := newPredictedLatencyContext(request1)
	predictedLatencyCtx1.avgTPOTSLO = 50
	router.setPredictedLatencyContextForRequest(request1, predictedLatencyCtx1)

	predictedLatencyCtx2 := newPredictedLatencyContext(request2)
	predictedLatencyCtx2.avgTPOTSLO = 50
	router.setPredictedLatencyContextForRequest(request2, predictedLatencyCtx2)
	// Add requests to different pods
	_ = router.PreRequest(ctx, request1, schedulingResult1)
	_ = router.PreRequest(ctx, request2, schedulingResult2)

	// Verify separate queues were created
	value1, exists1 := router.runningRequestLists.Load(endpoint1.GetMetadata().ID)
	value2, exists2 := router.runningRequestLists.Load(endpoint2.GetMetadata().ID)

	assert.True(t, exists1)
	assert.True(t, exists2)
	assert.NotNil(t, value1)
	assert.NotNil(t, value2)
	queue1 := value1.(*requestPriorityQueue)
	queue2 := value2.(*requestPriorityQueue)
	assert.NotEqual(t, queue1, queue2)
}

func collectGaugeTypes(t *testing.T) map[string]float64 {
	t.Helper()
	ch := make(chan prometheus.Metric, 32)
	llmdInferenceGauges.Collect(ch)
	close(ch)
	got := make(map[string]float64)
	for m := range ch {
		var dm dto.Metric
		require.NoError(t, m.Write(&dm))
		for _, lp := range dm.GetLabel() {
			if lp.GetName() == "type" {
				got[lp.GetValue()] = dm.GetGauge().GetValue()
			}
		}
	}
	return got
}

func runStreamingRequestLifecycle(t *testing.T, pl *PredictedLatency, ep fwksched.Endpoint, req *fwksched.InferenceRequest) {
	t.Helper()
	ctx := t.Context()
	require.NoError(t, pl.Produce(ctx, req, []fwksched.Endpoint{ep}))
	require.NoError(t, pl.PreRequest(ctx, req, createTestSchedulingResult(ep.GetMetadata())))
	time.Sleep(5 * time.Millisecond)
	pl.ResponseBody(ctx, req, &fwkrh.Response{}, ep.GetMetadata())
	time.Sleep(5 * time.Millisecond)
	pl.ResponseBody(ctx, req, &fwkrh.Response{}, ep.GetMetadata())
	pl.ResponseBody(ctx, req, &fwkrh.Response{EndOfStream: true}, ep.GetMetadata())
}

func TestPredictedLatency_ResponseBody_SkipsPredictedMetricsWhenPredictionMissing(t *testing.T) {
	t.Cleanup(resetMetrics)

	tests := []struct {
		name             string
		predictInProduce bool
		neverScraped     bool
		predictor        latencypredictor.PredictorInterface
	}{
		{
			name:             "predictor_error",
			predictInProduce: true,
			predictor:        &mockPredictor{err: errors.New("connection refused")},
		},
		{
			name:             "predict_in_produce_disabled",
			predictInProduce: false,
			predictor: &mockPredictor{predictions: map[string]*latencypredictor.PredictionResponse{
				"0.1": {TTFT: 500, TPOT: 30},
			}},
		},
		{
			name:             "never_scraped_endpoint",
			predictInProduce: true,
			neverScraped:     true,
			predictor: &mockPredictor{predictions: map[string]*latencypredictor.PredictionResponse{
				"0.0": {TTFT: 500, TPOT: 30},
			}},
		},
		{
			name:             "zero_prediction",
			predictInProduce: true,
			predictor: &mockPredictor{predictions: map[string]*latencypredictor.PredictionResponse{
				"0.1": {TTFT: 0, TPOT: 0},
			}},
		},
		{
			name:             "non_finite_prediction",
			predictInProduce: true,
			predictor: &mockPredictor{predictions: map[string]*latencypredictor.PredictionResponse{
				"0.1": {TTFT: math.NaN(), TPOT: math.Inf(1)},
			}},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			resetMetrics()
			cfg := DefaultConfig
			cfg.StreamingMode = true
			cfg.PredictInProduce = tt.predictInProduce
			pl := NewPredictedLatency(tt.name, cfg, tt.predictor)

			var ep fwksched.Endpoint
			if tt.neverScraped {
				ep = createNeverScrapedTestEndpoint("pod-a")
			} else {
				ep = createTestEndpoint("pod-a", 0.1, 0, 0)
			}
			req := createTestInferenceRequest("req-"+tt.name, 0, 0)
			req.Body.Model = testModelName
			req.TargetModel = testModelName

			runStreamingRequestLifecycle(t, pl, ep, req)

			assert.Equal(t, 0, testutil.CollectAndCount(llmdRequestPredictedTTFT), "missing prediction must not emit predicted TTFT histogram")
			assert.Equal(t, 0, testutil.CollectAndCount(llmdRequestPredictedTPOT), "missing prediction must not emit predicted TPOT histogram")

			gauges := collectGaugeTypes(t)
			assert.Greater(t, gauges[typeTTFT], 0.0, "actual TTFT gauge should still be recorded")
			assert.Greater(t, gauges[typeTPOT], 0.0, "actual TPOT gauge should still be recorded")
			assert.NotContains(t, gauges, typePredictedTTFT, "missing prediction must not emit predicted TTFT gauge")
			assert.NotContains(t, gauges, typePredictedTPOT, "missing prediction must not emit predicted TPOT gauge")
		})
	}
}

func TestPredictedLatency_ResponseBody_RecordsPredictedMetricsWhenPredictionPresent(t *testing.T) {
	resetMetrics()
	t.Cleanup(resetMetrics)

	cfg := DefaultConfig
	cfg.StreamingMode = true
	pred := &mockPredictor{predictions: map[string]*latencypredictor.PredictionResponse{
		"0.1": {TTFT: 500, TPOT: 30},
	}}
	pl := NewPredictedLatency("predictor-ok", cfg, pred)

	ep := createTestEndpoint("pod-a", 0.1, 0, 0)
	req := createTestInferenceRequest("req-predictor-ok", 0, 0)
	req.Body.Model = testModelName
	req.TargetModel = testModelName

	runStreamingRequestLifecycle(t, pl, ep, req)

	ttftHist, err := getHistogram(llmdRequestPredictedTTFT, "predictor-ok", LatencyDataProviderPluginType, testModelName, testModelName)
	require.NoError(t, err)
	assert.Equal(t, uint64(1), ttftHist.GetSampleCount())
	assert.InDelta(t, 0.5, ttftHist.GetSampleSum(), 1e-9)

	tpotHist, err := getHistogram(llmdRequestPredictedTPOT, "predictor-ok", LatencyDataProviderPluginType, testModelName, testModelName)
	require.NoError(t, err)
	assert.Equal(t, uint64(1), tpotHist.GetSampleCount())
	assert.InDelta(t, 0.03, tpotHist.GetSampleSum(), 1e-9)

	gauges := collectGaugeTypes(t)
	assert.Greater(t, gauges[typeTTFT], 0.0)
	assert.Greater(t, gauges[typeTPOT], 0.0)
	assert.InDelta(t, 0.5, gauges[typePredictedTTFT], 1e-9)
	assert.InDelta(t, 0.03, gauges[typePredictedTPOT], 1e-9)
}

func TestPredictFirstTPOT_MissingPredictionDoesNotAppendZero(t *testing.T) {
	req := createTestInferenceRequest("req-missing-tpot", 0, 0)
	ep := createTestEndpoint("pod-a", 0.1, 0, 0)
	plCtx := newPredictedLatencyContext(req)
	plCtx.targetMetadata = ep.GetMetadata()

	predictFirstTPOT(t.Context(), plCtx)

	assert.Empty(t, plCtx.predictedTPOTObservations)
	assert.Zero(t, plCtx.avgPredictedTPOT)
}

// Benchmark tests

func BenchmarkPredictedLatency_PreRequest(b *testing.B) {
	router := createTestRouter()
	ctx := context.Background()
	endpoint := createTestEndpoint("test-pod", 1, 1, 1)
	schedulingResult := createTestSchedulingResult(endpoint.GetMetadata())

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		requestID := uuid.New().String()
		request := createTestInferenceRequest(requestID, 100, 50)
		predictedLatencyCtx := newPredictedLatencyContext(request)
		predictedLatencyCtx.avgTPOTSLO = 50
		router.setPredictedLatencyContextForRequest(request, predictedLatencyCtx)
		_ = router.PreRequest(ctx, request, schedulingResult)
	}
}

func BenchmarkPredictedLatency_ContextOperations(b *testing.B) {
	router := createTestRouter()
	request := createTestInferenceRequest("test", 100, 50)
	predictedLatencyCtx := newPredictedLatencyContext(request)

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		router.setPredictedLatencyContextForRequest(request, predictedLatencyCtx)
		_, _ = router.getPredictedLatencyContextForRequest(request)
		router.deletePredictedLatencyContextForRequest(request)
	}
}

func BenchmarkPredictedLatencyContext_Creation(b *testing.B) {
	request := createTestInferenceRequest("test", 100, 50)

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = newPredictedLatencyContext(request)
	}
}
