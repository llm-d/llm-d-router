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
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"math"
	"testing"
	"time"

	"github.com/jellydator/ttlcache/v3"
	latencypredictor "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/predictedlatency/latencypredictorclient"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

// mockPredictor implements PredictorInterface for testing
type mockPredictor struct {
	predictions             map[string]*latencypredictor.PredictionResponse
	err                     error
	nilBulkResponse         bool
	bulkPredictionsOverride []latencypredictor.PredictionResponse
	// delay is how long PredictBulkStrict takes.
	delay time.Duration
	// capturedBulkStrictRequests records the requests passed to the most recent
	// PredictBulkStrict call, so tests can assert what was sent to the predictor.
	capturedBulkStrictRequests []latencypredictor.PredictionRequest
	// capturedTrainingEntries records entries passed to AddTrainingDataBulk.
	capturedTrainingEntries []latencypredictor.TrainingEntry
}

func (m *mockPredictor) Predict(ctx context.Context, request latencypredictor.PredictionRequest) (*latencypredictor.PredictionResponse, error) {
	if m.err != nil {
		return nil, m.err
	}
	key := fmt.Sprintf("%.1f", request.KVCachePercentage)
	if pred, ok := m.predictions[key]; ok {
		return pred, nil
	}
	return &latencypredictor.PredictionResponse{TTFT: 0.5, TPOT: 0.03}, nil
}

func (m *mockPredictor) PredictBulk(ctx context.Context, requests []latencypredictor.PredictionRequest) (*latencypredictor.BulkPredictionResponse, error) {
	if m.err != nil {
		return nil, m.err
	}
	responses := make([]latencypredictor.PredictionResponse, 0, len(requests))
	for _, request := range requests {
		key := fmt.Sprintf("%.1f", request.KVCachePercentage)
		if pred, ok := m.predictions[key]; ok {
			responses = append(responses, *pred)
		} else {
			return nil, fmt.Errorf("no prediction for key %s", key)
		}
	}
	return &latencypredictor.BulkPredictionResponse{Predictions: responses}, nil
}

func (m *mockPredictor) PredictBulkStrict(ctx context.Context, requests []latencypredictor.PredictionRequest) (*latencypredictor.BulkPredictionResponse, error) {
	m.capturedBulkStrictRequests = requests
	time.Sleep(m.delay)
	if m.err != nil {
		return nil, m.err
	}
	if m.nilBulkResponse {
		return nil, nil //nolint:nilnil // exercises nil-response handling in bulkPredictWithMetrics
	}
	if m.bulkPredictionsOverride != nil {
		return &latencypredictor.BulkPredictionResponse{Predictions: m.bulkPredictionsOverride}, nil
	}
	responses := make([]latencypredictor.PredictionResponse, 0, len(requests))
	for _, request := range requests {
		key := fmt.Sprintf("%.1f", request.KVCachePercentage)
		if pred, ok := m.predictions[key]; ok {
			responses = append(responses, *pred)
		} else {
			return nil, fmt.Errorf("no prediction for key %s", key)
		}
	}
	return &latencypredictor.BulkPredictionResponse{Predictions: responses}, nil
}

func (m *mockPredictor) AddTrainingDataBulk(data []latencypredictor.TrainingEntry) error {
	m.capturedTrainingEntries = append(m.capturedTrainingEntries, data...)
	return nil
}

func (m *mockPredictor) AddTrainingData(data latencypredictor.TrainingEntry) error {
	return nil
}

func (m *mockPredictor) HealthCheck() error {
	return nil
}

func (m *mockPredictor) GetServerStatus(ctx context.Context) (*latencypredictor.ServerStatusResponse, error) {
	return &latencypredictor.ServerStatusResponse{}, nil
}

func TestReadInFlightLoad(t *testing.T) {
	pl := &PredictedLatency{inFlightLoadDataKey: attrconcurrency.InFlightLoadDataKey}

	// Fallback path (no InFlightLoad attribute): tokens are zero and requests
	// fall back to vLLM metrics. Both fields are always set.
	ep := createTestEndpoint("pod1", 0.5, 5, 0)
	got := pl.readInFlightLoad(ep)
	assert.Equal(t, int64(0), got.tokens, "tokens must be zero on the fallback path")
	assert.Equal(t, 5, got.requests, "requests falls back to metrics RunningRequestsSize")

	// Attribute present: both fields come from InFlightLoad.
	epWithLoad := createTestEndpoint("pod2", 0.5, 5, 0)
	epWithLoad.Put(attrconcurrency.InFlightLoadDataKey, &attrconcurrency.InFlightLoad{Tokens: 42, Requests: 3})
	got = pl.readInFlightLoad(epWithLoad)
	assert.Equal(t, int64(42), got.tokens)
	assert.Equal(t, 3, got.requests)
}

func createTestEndpoint(name string, kvCacheUsage float64, runningRequestsSize, waitingQueueSize int) fwksched.Endpoint {
	return fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
		ID: types.NamespacedName{
			Name:      name,
			Namespace: "default",
		}},
		&fwkdl.Metrics{
			KVCacheUsagePercent: kvCacheUsage,
			RunningRequestsSize: runningRequestsSize,
			WaitingQueueSize:    waitingQueueSize,
			UpdateTime:          time.Now(),
		},
		nil,
	)
}

// createNeverScrapedTestEndpoint returns an endpoint whose metrics were never scraped.
func createNeverScrapedTestEndpoint(name string) fwksched.Endpoint {
	return fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
		ID: types.NamespacedName{
			Name:      name,
			Namespace: "default",
		}},
		fwkdl.NewMetrics(),
		nil,
	)
}

func createTestInferenceRequest(reqID string, ttftSLO, tpotSLO float64) *fwksched.InferenceRequest {
	return createTestInferenceRequestWithBody(reqID, ttftSLO, tpotSLO, &fwkrequest.InferenceRequestBody{
		Completions: &fwkrequest.CompletionsRequest{
			Prompt: fwkrequest.Prompt{Raw: "test prompt"},
		},
		TokenizedRequest: &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{TokenIDs: make([]uint32, 2)}}},
	})
}

func createTestChatCompletionsInferenceRequest(reqID string, ttftSLO, tpotSLO float64) *fwksched.InferenceRequest {
	return createTestInferenceRequestWithBody(reqID, ttftSLO, tpotSLO, &fwkrequest.InferenceRequestBody{
		ChatCompletions: &fwkrequest.ChatCompletionsRequest{
			Messages: []fwkrequest.Message{
				{Role: "system", Content: fwkrequest.Content{Raw: "You are a helpful assistant."}},
				{Role: "user", Content: fwkrequest.Content{Raw: "Tell me a joke."}},
			},
		},
		TokenizedRequest: &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{TokenIDs: make([]uint32, 8)}}},
	})
}

func createTestInferenceRequestWithBody(reqID string, ttftSLO, tpotSLO float64, body *fwkrequest.InferenceRequestBody) *fwksched.InferenceRequest {
	headers := make(map[string]string)
	headers[reqcommon.RequestIDHeaderKey] = reqID
	if ttftSLO > 0 {
		headers[metadata.TTFTSLOHeaderKey] = fmt.Sprintf("%f", ttftSLO)
	}
	if tpotSLO > 0 {
		headers[metadata.TPOTSLOHeaderKey] = fmt.Sprintf("%f", tpotSLO)
	}

	return &fwksched.InferenceRequest{
		RequestID: reqID,
		Headers:   headers,
		Body:      body,
	}
}

func TestParseSLOHeaders(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name     string
		headers  map[string]string
		wantTTFT float64
		wantTPOT float64
	}{
		{
			name: "SLO headers",
			headers: map[string]string{
				metadata.TTFTSLOHeaderKey: "100",
				metadata.TPOTSLOHeaderKey: "50",
			},
			wantTTFT: 100,
			wantTPOT: 50,
		},
		{
			name: "old aliases",
			headers: map[string]string{
				metadata.OldTTFTSLOHeaderKey: "101",
				metadata.OldTPOTSLOHeaderKey: "51",
			},
			wantTTFT: 101,
			wantTPOT: 51,
		},
		{
			name: "new headers take precedence",
			headers: map[string]string{
				metadata.TTFTSLOHeaderKey:    "102",
				metadata.OldTTFTSLOHeaderKey: "999",
				metadata.TPOTSLOHeaderKey:    "52",
				metadata.OldTPOTSLOHeaderKey: "999",
			},
			wantTTFT: 102,
			wantTPOT: 52,
		},
		{
			name:     "only TTFT header",
			headers:  map[string]string{metadata.TTFTSLOHeaderKey: "100"},
			wantTTFT: 100,
		},
		{
			name:     "only TPOT header",
			headers:  map[string]string{metadata.TPOTSLOHeaderKey: "50"},
			wantTPOT: 50,
		},
		{
			name: "no SLO headers",
		},
		{
			name:     "invalid_ttft_header",
			headers:  map[string]string{metadata.TTFTSLOHeaderKey: "abc", metadata.TPOTSLOHeaderKey: "50"},
			wantTPOT: 50,
		},
		{
			name:     "invalid_tpot_header",
			headers:  map[string]string{metadata.TTFTSLOHeaderKey: "100", metadata.TPOTSLOHeaderKey: "abc"},
			wantTTFT: 100,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			pl := &PredictedLatency{}
			req := &fwksched.InferenceRequest{Headers: tt.headers}
			plCtx := &predictedLatencyCtx{}
			var logs bytes.Buffer
			ctx := log.IntoContext(context.Background(), logutil.NewTestLoggerWithWriter(&logs))

			pl.parseSLOHeaders(ctx, req, plCtx)

			assert.Equal(t, tt.wantTTFT, plCtx.ttftSLO)
			assert.Equal(t, tt.wantTPOT, plCtx.avgTPOTSLO)
			assert.NotContains(t, logs.String(), "ERROR")
		})
	}
}

func TestPredictedLatency_TypedName(t *testing.T) {
	predictor := &mockPredictor{}
	cfg := DefaultConfig
	router := NewPredictedLatency(LatencyDataProviderPluginType, cfg, predictor)

	tn := router.TypedName()
	assert.Equal(t, "predicted-latency-producer", tn.Type, "Type should be latency-predictor")
	assert.Equal(t, "predicted-latency-producer", tn.Name, "Default name should be latency-predictor")
}

func TestPredictedLatency_WithName(t *testing.T) {
	predictor := &mockPredictor{}
	cfg := DefaultConfig
	customName := "custom-router"
	router := NewPredictedLatency(customName, cfg, predictor)

	tn := router.TypedName()
	assert.Equal(t, "predicted-latency-producer", tn.Type, "Type should remain latency-predictor")
	assert.Equal(t, customName, tn.Name, "Name should be updated to custom name")
}

func TestPredictedLatency_GetPodRunningRequestCount(t *testing.T) {
	tests := []struct {
		name          string
		setupRequests func(*PredictedLatency, fwksched.Endpoint)
		expectedCount int
	}{
		{
			name:          "No running requests",
			setupRequests: func(r *PredictedLatency, p fwksched.Endpoint) {},
			expectedCount: 0,
		},
		{
			name: "One running request",
			setupRequests: func(r *PredictedLatency, p fwksched.Endpoint) {
				podName := types.NamespacedName{
					Name:      p.GetMetadata().ID.Name,
					Namespace: p.GetMetadata().ID.Namespace,
				}
				queue := newRequestPriorityQueue()
				queue.Add("req1", 0.04)
				r.runningRequestLists.Store(podName, queue)
			},
			expectedCount: 1,
		},
		{
			name: "Multiple running requests",
			setupRequests: func(r *PredictedLatency, p fwksched.Endpoint) {
				endpointName := types.NamespacedName{
					Name:      p.GetMetadata().ID.Name,
					Namespace: p.GetMetadata().ID.Namespace,
				}
				queue := newRequestPriorityQueue()
				queue.Add("req1", 0.04)
				queue.Add("req2", 0.03)
				queue.Add("req3", 0.05)
				r.runningRequestLists.Store(endpointName, queue)
			},
			expectedCount: 3,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			predictor := &mockPredictor{}
			cfg := DefaultConfig
			router := NewPredictedLatency(LatencyDataProviderPluginType, cfg, predictor)
			pod := createTestEndpoint("test-pod", 0.5, 2, 1)

			tt.setupRequests(router, pod)

			count := router.getEndpointRunningRequestCount(pod)
			assert.Equal(t, tt.expectedCount, count, "Running request count should match expected")
		})
	}
}

func TestPredictedLatency_GetPodMinTPOTSLO(t *testing.T) {
	tests := []struct {
		name          string
		setupRequests func(*PredictedLatency, fwksched.Endpoint)
		expectedSLO   float64
	}{
		{
			name:          "No running requests",
			setupRequests: func(r *PredictedLatency, p fwksched.Endpoint) {},
			expectedSLO:   0.0,
		},
		{
			name: "One running request",
			setupRequests: func(r *PredictedLatency, e fwksched.Endpoint) {
				endpointName := types.NamespacedName{
					Name:      e.GetMetadata().ID.Name,
					Namespace: e.GetMetadata().ID.Namespace,
				}
				queue := newRequestPriorityQueue()
				queue.Add("req1", 0.04)
				r.runningRequestLists.Store(endpointName, queue)
			},
			expectedSLO: 0.04,
		},
		{
			name: "Multiple running requests - should return minimum",
			setupRequests: func(r *PredictedLatency, e fwksched.Endpoint) {
				endpointName := types.NamespacedName{
					Name:      e.GetMetadata().ID.Name,
					Namespace: e.GetMetadata().ID.Namespace,
				}
				queue := newRequestPriorityQueue()
				queue.Add("req1", 0.05)
				queue.Add("req2", 0.03) // This is the minimum
				queue.Add("req3", 0.04)
				r.runningRequestLists.Store(endpointName, queue)
			},
			expectedSLO: 0.03,
		},
		{
			name: "request_without_tpot_slo_does_not_hide_the_minimum",
			setupRequests: func(r *PredictedLatency, e fwksched.Endpoint) {
				endpointName := types.NamespacedName{
					Name:      e.GetMetadata().ID.Name,
					Namespace: e.GetMetadata().ID.Namespace,
				}
				queue := newRequestPriorityQueue()
				queue.Add("req1", 20)
				queue.Add("req2", 0) // no TPOT SLO
				r.runningRequestLists.Store(endpointName, queue)
			},
			expectedSLO: 20,
		},
		{
			name: "only_requests_without_tpot_slo",
			setupRequests: func(r *PredictedLatency, e fwksched.Endpoint) {
				endpointName := types.NamespacedName{
					Name:      e.GetMetadata().ID.Name,
					Namespace: e.GetMetadata().ID.Namespace,
				}
				queue := newRequestPriorityQueue()
				queue.Add("req1", 0)
				queue.Add("req2", 20)
				queue.Remove("req2")
				r.runningRequestLists.Store(endpointName, queue)
			},
			expectedSLO: 0,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			predictor := &mockPredictor{}
			cfg := DefaultConfig
			router := NewPredictedLatency(LatencyDataProviderPluginType, cfg, predictor)
			pod := createTestEndpoint("test-pod", 0.5, 2, 1)

			tt.setupRequests(router, pod)

			minSLO := router.getEndpointMinTPOTSLO(pod)
			assert.InDelta(t, tt.expectedSLO, minSLO, 0.0001, "Min TPOT SLO should match expected")
		})
	}
}

func TestPredictedLatencyFactory(t *testing.T) {
	tests := []struct {
		name       string
		pluginName string
		jsonParams string
		expectErr  bool
	}{
		{
			name:       "valid config with all fields",
			pluginName: "full-config",
			jsonParams: `{
				"samplingMean": 150.0,
				"maxDecodeTokenSamplesForPrediction": 30,
				"sloBufferFactor": 1.2
			}`,
			expectErr: false,
		},
		{
			name:       "valid config with minimal override (uses defaults)",
			pluginName: "minimal",
			jsonParams: `{}`,
			expectErr:  false,
		},
		{
			name:       "deprecated sampling params are accepted and ignored",
			pluginName: "deprecated-sampling-params",
			jsonParams: `{"samplingMean": -1.0, "maxDecodeTokenSamplesForPrediction": -1}`,
			expectErr:  false,
		},
		{
			name:       "contextTTL as a duration string",
			pluginName: "context-ttl",
			jsonParams: `{"contextTTL": "30s"}`,
			expectErr:  false,
		},
		{
			name:       "invalid sloBufferFactor <= 0",
			pluginName: "bad-buffer",
			jsonParams: `{"sloBufferFactor": 0}`,
			expectErr:  true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			handle := testutils.NewTestHandle(context.Background())
			rawParams := json.RawMessage(tt.jsonParams)
			plugin, err := PredictedLatencyFactory(tt.pluginName, fwkplugin.StrictDecoder(rawParams), handle)

			if tt.expectErr {
				assert.Error(t, err)
				assert.Nil(t, plugin)
			} else {
				assert.NoError(t, err)
				assert.NotNil(t, plugin)
			}
		})
	}
}

func TestPredictedLatencyFactoryContextTTL(t *testing.T) {
	tests := []struct {
		name       string
		jsonParams string
		want       time.Duration
	}{
		{name: "duration string", jsonParams: `{"contextTTL": "90s"}`, want: 90 * time.Second},
		{name: "integer nanoseconds", jsonParams: `{"contextTTL": 300000000000}`, want: 5 * time.Minute},
		{name: "omitted keeps the default", jsonParams: `{}`, want: 5 * time.Minute},
		{name: "null keeps the default", jsonParams: `{"contextTTL": null}`, want: 5 * time.Minute},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			handle := testutils.NewTestHandle(context.Background())
			plugin, err := PredictedLatencyFactory("context-ttl", fwkplugin.StrictDecoder(json.RawMessage(tt.jsonParams)), handle)
			assert.NoError(t, err)
			if assert.IsType(t, &PredictedLatency{}, plugin) {
				assert.Equal(t, tt.want, plugin.(*PredictedLatency).config.ContextTTL.Duration)
			}
		})
	}
}

func TestPredictedLatencyFactoryInvalidJSON(t *testing.T) {
	invalidTests := []struct {
		name       string
		jsonParams string
	}{
		{
			name:       "malformed JSON",
			jsonParams: `{"samplingMean": 100.0, "maxDecodeTokenSamplesForPrediction":`, // incomplete
		},
		{
			name:       "samplingMean as string",
			jsonParams: `{"samplingMean": "100"}`,
		},
		{
			name:       "contextTTL as an unparsable string",
			jsonParams: `{"contextTTL": "5 minutes"}`,
		},
		{
			name:       "maxSampledTokens as float",
			jsonParams: `{"maxDecodeTokenSamplesForPrediction": 20.5}`,
		},
	}

	for _, tt := range invalidTests {
		t.Run(tt.name, func(t *testing.T) {
			handle := testutils.NewTestHandle(context.Background())
			rawParams := json.RawMessage(tt.jsonParams)
			plugin, err := PredictedLatencyFactory("test", fwkplugin.StrictDecoder(rawParams), handle)

			assert.Error(t, err)
			assert.Nil(t, plugin)
		})
	}
}

func TestSloContextStoreEviction(t *testing.T) {
	config := DefaultConfig
	config.ContextTTL.Duration = 100 * time.Millisecond
	pl := NewPredictedLatency(LatencyDataProviderPluginType, config, nil)

	requestID := "test-req-id"
	endpointName := types.NamespacedName{Name: "test-model", Namespace: "default"}

	req := &fwksched.InferenceRequest{
		RequestID: requestID,
		Headers: map[string]string{
			reqcommon.RequestIDHeaderKey: requestID,
		},
	}

	metadata := &fwkdl.EndpointMetadata{
		ID: endpointName,
	}

	sloCtx := newPredictedLatencyContext(req)
	sloCtx.targetMetadata = metadata
	sloCtx.avgTPOTSLO = 0.05

	pl.setPredictedLatencyContextForRequest(req, sloCtx)

	queue := newRequestPriorityQueue()
	queue.Add(requestID, sloCtx.avgTPOTSLO)
	pl.runningRequestLists.Store(endpointName, queue)

	assert.True(t, queue.Contains(requestID), "Request should be in queue initially")
	item := pl.sloContextStore.Get(requestID)
	assert.NotNil(t, item, "Item should be in cache initially")

	time.Sleep(300 * time.Millisecond)
	item = pl.sloContextStore.Get(requestID)
	assert.Nil(t, item, "Item should have been evicted from cache")
	assert.False(t, queue.Contains(requestID), "Request should be removed from queue via OnEviction")
}

func dumpSeedQueue(ids map[string]float64) *requestPriorityQueue {
	q := newRequestPriorityQueue()
	for id, tpot := range ids {
		q.Add(id, tpot)
	}
	return q
}

func dumpNN(name string) types.NamespacedName {
	return types.NamespacedName{Name: name, Namespace: "default"}
}

func TestPredictedLatency_DumpState(t *testing.T) {
	t.Parallel()

	t.Run("populated sorted by running requests", func(t *testing.T) {
		pl := &PredictedLatency{}
		pl.runningRequestLists.Store(dumpNN("pod-a"), dumpSeedQueue(map[string]float64{"r1": 5, "r2": 5}))
		pl.runningRequestLists.Store(dumpNN("pod-b"), dumpSeedQueue(map[string]float64{"r3": 9}))

		payload, err := pl.DumpState()
		require.NoError(t, err)
		require.True(t, json.Valid(payload))

		var state predictedLatencyState
		require.NoError(t, json.Unmarshal(payload, &state))
		require.Equal(t, predictedLatencyState{
			Endpoints: []endpointPredictedLatencyState{
				{Endpoint: dumpNN("pod-a").String(), RunningRequests: 2, MinTPOTSLO: 5},
				{Endpoint: dumpNN("pod-b").String(), RunningRequests: 1, MinTPOTSLO: 9},
			},
			TotalEndpoints: 2,
			MaxEndpoints:   fwkplugin.MaxDebugDumpEndpoints,
		}, state)
	})

	t.Run("empty", func(t *testing.T) {
		pl := &PredictedLatency{}
		payload, err := pl.DumpState()
		require.NoError(t, err)
		var state predictedLatencyState
		require.NoError(t, json.Unmarshal(payload, &state))
		require.Empty(t, state.Endpoints)
		require.Equal(t, 0, state.TotalEndpoints)
		require.Equal(t, fwkplugin.MaxDebugDumpEndpoints, state.MaxEndpoints)
		require.False(t, state.Truncated)
		require.Equal(t, 0, state.TrackedRequests)
	})

	t.Run("caps endpoints", func(t *testing.T) {
		pl := &PredictedLatency{}
		for i := range fwkplugin.MaxDebugDumpEndpoints + 5 {
			// pod-i gets i+1 running requests so the busiest sort deterministically.
			seed := map[string]float64{}
			for r := 0; r <= i; r++ {
				seed[fmt.Sprintf("r%03d", r)] = 1
			}
			pl.runningRequestLists.Store(dumpNN(fmt.Sprintf("pod-%03d", i)), dumpSeedQueue(seed))
		}
		var state predictedLatencyState
		payload, err := pl.DumpState()
		require.NoError(t, err)
		require.NoError(t, json.Unmarshal(payload, &state))
		require.True(t, state.Truncated)
		require.Equal(t, fwkplugin.MaxDebugDumpEndpoints+5, state.TotalEndpoints)
		require.Len(t, state.Endpoints, fwkplugin.MaxDebugDumpEndpoints)
		require.Equal(t, fwkplugin.MaxDebugDumpEndpoints+5, state.Endpoints[0].RunningRequests)
	})

	t.Run("tracked requests count", func(t *testing.T) {
		pl := &PredictedLatency{}
		pl.sloContextStore = ttlcache.New(ttlcache.WithTTL[string, *predictedLatencyCtx](time.Minute))
		pl.sloContextStore.Set("req-1", &predictedLatencyCtx{}, ttlcache.DefaultTTL)
		pl.sloContextStore.Set("req-2", &predictedLatencyCtx{}, ttlcache.DefaultTTL)

		var state predictedLatencyState
		payload, err := pl.DumpState()
		require.NoError(t, err)
		require.NoError(t, json.Unmarshal(payload, &state))
		require.Equal(t, 2, state.TrackedRequests)
		require.Empty(t, state.Endpoints)
	})

	// Non-finite head TPOT (NaN / +Inf) must not break json.Marshal; it is coerced to 0.
	t.Run("non-finite min tpot sanitized", func(t *testing.T) {
		for _, tc := range []struct {
			name string
			tpot float64
		}{
			{"nan", math.NaN()},
			{"posinf", math.Inf(1)},
		} {
			t.Run(tc.name, func(t *testing.T) {
				pl := &PredictedLatency{}
				pl.runningRequestLists.Store(dumpNN("pod-a"), dumpSeedQueue(map[string]float64{"r1": tc.tpot}))

				payload, err := pl.DumpState()
				require.NoError(t, err)
				require.True(t, json.Valid(payload))
				var state predictedLatencyState
				require.NoError(t, json.Unmarshal(payload, &state))
				require.Len(t, state.Endpoints, 1)
				require.Equal(t, float64(0), state.Endpoints[0].MinTPOTSLO)
				require.Equal(t, 1, state.Endpoints[0].RunningRequests)
			})
		}
	})
}

func TestParseSLOHeadersRejectsNonFiniteValues(t *testing.T) {
	for _, value := range []string{"NaN", "+Inf", "-Inf", "Infinity"} {
		t.Run(value, func(t *testing.T) {
			req := &fwksched.InferenceRequest{Headers: map[string]string{
				TTFTSLOHeaderKey: value, TPOTSLOHeaderKey: value,
			}}
			state := &predictedLatencyCtx{}
			pl := &PredictedLatency{}
			pl.parseSLOHeaders(context.Background(), req, state)
			assert.Zero(t, state.ttftSLO)
			assert.Zero(t, state.avgTPOTSLO)
			pl.config.StreamingMode = true
			pl.config.SLOBufferFactor = 1
			_, _, _, headroom, ttftHeadroom := pl.validatePrediction(&latencypredictor.PredictionResponse{TTFT: 1, TPOT: 1}, state, 0)
			assert.False(t, math.IsNaN(headroom) || math.IsInf(headroom, 0))
			assert.False(t, math.IsNaN(ttftHeadroom) || math.IsInf(ttftHeadroom, 0))
		})
	}
}

func TestParseFloatHeaderFiniteValues(t *testing.T) {
	for _, tc := range []struct {
		value string
		want  float64
	}{
		{"0", 0}, {"12.5", 12.5}, {"1e3", 1000}, {"-1", -1},
	} {
		t.Run(tc.value, func(t *testing.T) {
			req := fwksched.InferenceRequest{Headers: map[string]string{TTFTSLOHeaderKey: tc.value}}
			got, err := parseFloatHeader(req, TTFTSLOHeaderKey)
			require.NoError(t, err)
			assert.Equal(t, tc.want, got)
		})
	}
}
