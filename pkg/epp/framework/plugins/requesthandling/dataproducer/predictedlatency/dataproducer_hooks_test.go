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
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/go-logr/logr/funcr"
	promtestutil "github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"sigs.k8s.io/controller-runtime/pkg/log"

	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrlatency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/latency"
	attrmm "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/multimodal"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	latencypredictor "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/predictedlatency/latencypredictorclient"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/sloheadroomtier"
	latencyscorer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/latency"
)

func TestProducesConsumes(t *testing.T) {
	pl := NewPredictedLatency(LatencyDataProviderPluginType, DefaultConfig, nil)

	produces := pl.Produces()
	expectedProduceKey := attrlatency.LatencyPredictionInfoDataKey.WithNonEmptyProducerName(pl.TypedName().Name)
	assert.Contains(t, produces, expectedProduceKey)

	consumes := pl.Consumes()
	assert.Contains(t, consumes.Required, attrprefix.PrefixCacheMatchInfoDataKey)
	assert.NotContains(t, consumes.Required, attrmm.EncoderCacheMatchInfoKey,
		"encoder-cache match data must not be consumed when the feature is disabled")
}

func TestConsumes_EncoderCacheFeatureEnabled(t *testing.T) {
	cfg := DefaultConfig
	cfg.UseEncoderCacheFeatures = true
	pl := NewPredictedLatency(LatencyDataProviderPluginType, cfg, nil)

	consumes := pl.Consumes()
	assert.Contains(t, consumes.Required, attrmm.EncoderCacheMatchInfoKey)
}

// TestProduce_CapturesEncoderCacheSizes verifies that Produce reads the
// multimodal encoder-cache match data attached to endpoints and captures the
// request's input size plus the per-endpoint matched size, leaving endpoints
// without match data (text-only requests) at 0.
func TestProduce_CapturesEncoderCacheSizes(t *testing.T) {
	cfg := DefaultConfig
	cfg.PredictInProduce = false
	cfg.UseEncoderCacheFeatures = true
	pl := NewPredictedLatency(LatencyDataProviderPluginType, cfg, nil)

	request := createTestInferenceRequest("encoder-test", 0, 0)
	matched := createTestEndpoint("pod-matched", 0.1, 0, 0)
	unmatched := createTestEndpoint("pod-unmatched", 0.1, 0, 0)

	items := []attrmm.MatchItem{{Hash: "img-a", Size: 1}, {Hash: "img-b", Size: 1}}
	matched.Put(pl.encoderCacheDataKey, attrmm.NewEncoderCacheMatchInfo(items[:1], items))
	unmatched.Put(pl.encoderCacheDataKey, attrmm.NewEncoderCacheMatchInfo(nil, items))

	require.NoError(t, pl.Produce(context.Background(), request, []fwksched.Endpoint{matched, unmatched}))

	plCtx, err := pl.getPredictedLatencyContextForRequest(request)
	require.NoError(t, err)
	assert.Equal(t, 2, plCtx.encoderInputSize)
	assert.Equal(t, 1, plCtx.encoderMatchedSizeForEndpoints["default/pod-matched"])
	assert.Equal(t, 0, plCtx.encoderMatchedSizeForEndpoints["default/pod-unmatched"])
}

// TestProduce_ClampsInconsistentEncoderMatchData verifies that match data
// whose matched size exceeds the input size is clamped so downstream
// predictor validation (matched <= input) cannot reject the request.
func TestProduce_ClampsInconsistentEncoderMatchData(t *testing.T) {
	cfg := DefaultConfig
	cfg.PredictInProduce = false
	cfg.UseEncoderCacheFeatures = true
	pl := NewPredictedLatency(LatencyDataProviderPluginType, cfg, nil)

	request := createTestInferenceRequest("encoder-clamp-test", 0, 0)
	endpoint := createTestEndpoint("pod-a", 0.1, 0, 0)

	matched := []attrmm.MatchItem{{Hash: "img-a", Size: 3}}
	requestItems := []attrmm.MatchItem{{Hash: "img-b", Size: 1}}
	endpoint.Put(pl.encoderCacheDataKey, attrmm.NewEncoderCacheMatchInfo(matched, requestItems))

	require.NoError(t, pl.Produce(context.Background(), request, []fwksched.Endpoint{endpoint}))

	plCtx, err := pl.getPredictedLatencyContextForRequest(request)
	require.NoError(t, err)
	assert.Equal(t, 1, plCtx.encoderInputSize)
	assert.Equal(t, 1, plCtx.encoderMatchedSizeForEndpoints["default/pod-a"])
}

// TestProduce_EncoderCacheFeatureDisabledIgnoresMatchData is the negative
// control: with the feature off, attached match data is not read.
func TestProduce_EncoderCacheFeatureDisabledIgnoresMatchData(t *testing.T) {
	cfg := DefaultConfig
	cfg.PredictInProduce = false
	pl := NewPredictedLatency(LatencyDataProviderPluginType, cfg, nil)

	request := createTestInferenceRequest("encoder-disabled-test", 0, 0)
	endpoint := createTestEndpoint("pod-a", 0.1, 0, 0)
	items := []attrmm.MatchItem{{Hash: "img-a", Size: 1}}
	endpoint.Put(pl.encoderCacheDataKey, attrmm.NewEncoderCacheMatchInfo(items, items))

	require.NoError(t, pl.Produce(context.Background(), request, []fwksched.Endpoint{endpoint}))

	plCtx, err := pl.getPredictedLatencyContextForRequest(request)
	require.NoError(t, err)
	assert.Equal(t, 0, plCtx.encoderInputSize)
	assert.Empty(t, plCtx.encoderMatchedSizeForEndpoints)
}

// TestProduce_CancelledContextDoesNotPublish verifies that when the
// director's Produce window has already closed (ctx cancelled), the plugin
// does not publish the SLO context into the ttlcache. If it did, ResponseBody
// would later find the context and issue an orphan decrement against counters
// PreRequest never incremented — draining prefillTokensInFlight negative.
func TestProduce_CancelledContextDoesNotPublish(t *testing.T) {
	cfg := DefaultConfig
	cfg.PredictInProduce = false // skip the prediction sidecar path
	pl := NewPredictedLatency(LatencyDataProviderPluginType, cfg, nil)

	request := createTestInferenceRequest("cancel-test", 0, 0)
	endpoint := createTestEndpoint("pod-a", 0.1, 0, 0)

	ctx, cancel := context.WithCancel(context.Background())
	cancel() // cancel before the plugin runs

	err := pl.Produce(ctx, request, []fwksched.Endpoint{endpoint})
	assert.ErrorIs(t, err, context.Canceled, "should propagate ctx.Err() on cancelled context")

	_, getErr := pl.getPredictedLatencyContextForRequest(request)
	assert.Error(t, getErr, "SLO context should NOT be stored when ctx is cancelled")
}

// TestProduce_LivesContextPublishes is the positive control for the
// cancellation test above: with a live context, the fast-path store still fires.
func TestProduce_LiveContextPublishes(t *testing.T) {
	cfg := DefaultConfig
	cfg.PredictInProduce = false
	pl := NewPredictedLatency(LatencyDataProviderPluginType, cfg, nil)

	request := createTestInferenceRequest("live-test", 0, 0)
	endpoint := createTestEndpoint("pod-a", 0.1, 0, 0)

	err := pl.Produce(context.Background(), request, []fwksched.Endpoint{endpoint})
	assert.NoError(t, err)

	_, getErr := pl.getPredictedLatencyContextForRequest(request)
	assert.NoError(t, getErr, "SLO context should be stored on the happy path")
}

// TestProduce_TimeSinceReceivedCountsAgainstTTFT verifies that TTFT headroom subtracts the time
// from the request's arrival at the EPP until its predictions return.
func TestProduce_TimeSinceReceivedCountsAgainstTTFT(t *testing.T) {
	// The TTFT SLO is 100 ms. The prediction call takes 10 ms and returns a TTFT of 50 ms.
	tests := []struct {
		name          string
		noReceived    bool          // the request carries no received time
		beforeProduce time.Duration // from the request's arrival to Produce
		wantTTFTValid bool
		wantHeadroom  float64
	}{
		{name: "received time not set", noReceived: true, wantTTFTValid: true, wantHeadroom: 50},
		{name: "elapsed time leaves headroom", beforeProduce: 30 * time.Millisecond, wantTTFTValid: true, wantHeadroom: 10},
		{name: "elapsed time leaves exactly the predicted TTFT", beforeProduce: 40 * time.Millisecond, wantTTFTValid: false, wantHeadroom: 0},
		{name: "elapsed time leaves too little for the endpoint", beforeProduce: 50 * time.Millisecond, wantTTFTValid: false, wantHeadroom: -10},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			pl := NewPredictedLatency(LatencyDataProviderPluginType, DefaultConfig, &mockPredictor{
				delay:                   10 * time.Millisecond,
				bulkPredictionsOverride: []latencypredictor.PredictionResponse{{TTFT: 50}},
			})
			endpoint := createTestEndpoint("pod-a", 0.1, 0, 0)

			// The clock in the bubble advances only while the predictor sleeps, so the elapsed time is exact.
			synctest.Test(t, func(t *testing.T) {
				request := createTestInferenceRequest("req", 100, 0)
				if !tt.noReceived {
					request.ReceivedTimestamp = time.Now().Add(-tt.beforeProduce)
				}
				require.NoError(t, pl.Produce(context.Background(), request, []fwksched.Endpoint{endpoint}))

				raw, ok := endpoint.Get(pl.latencyPredictionInfoDataKey)
				require.True(t, ok)
				info := raw.(*attrlatency.LatencyPredictionInfo)
				assert.Equal(t, tt.wantTTFTValid, info.TTFTValid(), "TTFTValid")
				assert.InDelta(t, tt.wantHeadroom, info.TTFTHeadroom(), 1e-9, "TTFTHeadroom")
			})
		})
	}
}

func TestProduce_RunningRequestWithoutTPOTSLO(t *testing.T) {
	// The prediction is TTFT 50 ms and TPOT 25 ms, and the incoming request sets SLOs of 100 ms and 30 ms.
	tests := []struct {
		name string
		// running is the TPOT SLO of each request running on the endpoint, 0 for one that sets none.
		running       []float64
		wantTPOTValid bool
		wantHeadroom  float64
	}{
		{name: "no_running_request", wantTPOTValid: true, wantHeadroom: 5},
		{name: "one_with_a_tighter_tpot_slo", running: []float64{20}, wantHeadroom: -5},
		{name: "one_with_a_tighter_tpot_slo_and_one_without", running: []float64{20, 0}, wantHeadroom: -5},
		{name: "request_without_tpot_slo_added_first", running: []float64{0, 20}, wantHeadroom: -5},
		{name: "none_with_a_tpot_slo", running: []float64{0}, wantTPOTValid: true, wantHeadroom: 5},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := DefaultConfig
			cfg.StreamingMode = true
			pl := NewPredictedLatency(LatencyDataProviderPluginType, cfg, &mockPredictor{
				bulkPredictionsOverride: []latencypredictor.PredictionResponse{{TTFT: 50, TPOT: 25}},
			})
			endpoint := createTestEndpoint("pod-a", 0.5, 2, 0)
			endpoints := []fwksched.Endpoint{endpoint}
			for i, tpotSLO := range tt.running {
				running := createTestInferenceRequest("running-"+string(rune('a'+i)), 100, tpotSLO)
				require.NoError(t, pl.Produce(context.Background(), running, endpoints))
				require.NoError(t, pl.PreRequest(context.Background(), running, createTestSchedulingResult(endpoint.GetMetadata())))
			}

			require.NoError(t, pl.Produce(context.Background(), createTestInferenceRequest("incoming", 100, 30), endpoints))

			raw, ok := endpoint.Get(pl.latencyPredictionInfoDataKey)
			require.True(t, ok)
			info := raw.(*attrlatency.LatencyPredictionInfo)
			assert.Equal(t, tt.wantTPOTValid, info.TPOTValid(), "TPOTValid")
			assert.InDelta(t, tt.wantHeadroom, info.TPOTHeadroom(), 1e-9, "TPOTHeadroom")
		})
	}
}

// TestProduce_TPOTOnlyRequest verifies that a request with only a TPOT SLO is judged on TPOT alone by
// the endpoints that generate tokens, that the other endpoints cannot show the SLO is met, and that
// requests with both SLOs or none are judged as before.
func TestProduce_TPOTOnlyRequest(t *testing.T) {
	type endpointResult struct {
		valid                      bool
		ttftHeadroom, tpotHeadroom float64
	}
	tests := []struct {
		name             string
		nonStreaming     bool
		noRoleLabel      bool   // endpointRoleLabel unset, as in a pool without P/D
		prefillRole      string // role of the endpoint that does not serve decode; prefill when empty
		ttftSLO, tpotSLO float64
		decodeTPOT       float64
		wantPrefill      endpointResult
		wantDecode       endpointResult
	}{
		{
			name:        "decode_within_the_slo",
			tpotSLO:     50,
			decodeTPOT:  40,
			wantPrefill: endpointResult{valid: false, ttftHeadroom: -500},
			wantDecode:  endpointResult{valid: true, tpotHeadroom: 10},
		},
		{
			name:        "decode_exceeds_the_slo",
			tpotSLO:     50,
			decodeTPOT:  60,
			wantPrefill: endpointResult{valid: false, ttftHeadroom: -500},
			wantDecode:  endpointResult{valid: false, tpotHeadroom: -10},
		},
		{
			name:        "encode_prefill_endpoint_does_not_stand_in_for_decode",
			prefillRole: bylabel.RoleEncodePrefill,
			tpotSLO:     50,
			decodeTPOT:  60,
			wantPrefill: endpointResult{valid: false, ttftHeadroom: -500},
			wantDecode:  endpointResult{valid: false, tpotHeadroom: -10},
		},
		{
			name:        "encode_endpoint_does_not_stand_in_for_decode",
			prefillRole: bylabel.RoleEncode,
			tpotSLO:     50,
			decodeTPOT:  60,
			wantPrefill: endpointResult{valid: false, ttftHeadroom: -500, tpotHeadroom: 30},
			wantDecode:  endpointResult{valid: false, tpotHeadroom: -10},
		},
		{
			name:         "non_streaming_judges_no_endpoint_on_tpot",
			nonStreaming: true,
			tpotSLO:      50,
			decodeTPOT:   40,
			wantPrefill:  endpointResult{valid: false, ttftHeadroom: -500},
			wantDecode:   endpointResult{valid: false, ttftHeadroom: -100},
		},
		{
			name:        "role_label_unset_judges_every_endpoint_on_tpot",
			noRoleLabel: true,
			tpotSLO:     50,
			decodeTPOT:  60,
			wantPrefill: endpointResult{valid: true, tpotHeadroom: 30},
			wantDecode:  endpointResult{valid: false, tpotHeadroom: -10},
		},
		{
			name:        "both_slos_still_judge_decode_on_ttft",
			ttftSLO:     50,
			tpotSLO:     50,
			decodeTPOT:  40,
			wantPrefill: endpointResult{valid: false, ttftHeadroom: -450},
			wantDecode:  endpointResult{valid: false, ttftHeadroom: -50, tpotHeadroom: 10},
		},
		{
			name:        "no_slo_keeps_ttft_headroom_on_decode",
			decodeTPOT:  40,
			wantPrefill: endpointResult{valid: false, ttftHeadroom: -500},
			wantDecode:  endpointResult{valid: false, ttftHeadroom: -100, tpotHeadroom: -40},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := DefaultConfig
			cfg.StreamingMode = !tt.nonStreaming
			if !tt.noRoleLabel {
				cfg.EndpointRoleLabel = "role"
			}
			pl := NewPredictedLatency(LatencyDataProviderPluginType, cfg, &mockPredictor{
				bulkPredictionsOverride: []latencypredictor.PredictionResponse{
					{TTFT: 500, TPOT: 20},
					{TTFT: 100, TPOT: tt.decodeTPOT},
				},
			})
			prefillRole := bylabel.RolePrefill
			if tt.prefillRole != "" {
				prefillRole = tt.prefillRole
			}
			prefill := createTestEndpointWithLabels("prefill", 0.1, 0, 0, map[string]string{"role": prefillRole})
			decode := createTestEndpointWithLabels("decode", 0.1, 0, 0, map[string]string{"role": bylabel.RoleDecode})

			request := createTestInferenceRequest("req", tt.ttftSLO, tt.tpotSLO)
			require.NoError(t, pl.Produce(context.Background(), request, []fwksched.Endpoint{prefill, decode}))

			for endpoint, want := range map[fwksched.Endpoint]endpointResult{prefill: tt.wantPrefill, decode: tt.wantDecode} {
				name := endpoint.GetMetadata().ID.Name
				raw, ok := endpoint.Get(pl.latencyPredictionInfoDataKey)
				require.True(t, ok, name)
				info := raw.(*attrlatency.LatencyPredictionInfo)
				assert.Equal(t, want.valid, info.IsValid(), "%s IsValid", name)
				assert.InDelta(t, want.ttftHeadroom, info.TTFTHeadroom(), 1e-9, "%s TTFTHeadroom", name)
				assert.InDelta(t, want.tpotHeadroom, info.TPOTHeadroom(), 1e-9, "%s TPOTHeadroom", name)
			}
		})
	}
}

func TestProduce_PredictionFailureObservability(t *testing.T) {
	resetMetrics()
	t.Cleanup(resetMetrics)

	tests := []struct {
		name       string
		predictor  latencypredictor.PredictorInterface
		wantReason string
	}{
		{
			name:       "predictor unavailable",
			predictor:  nil,
			wantReason: predictionFailureReasonPredictorUnavailable,
		},
		{
			name:       "request error",
			predictor:  &mockPredictor{err: errors.New("connection refused")},
			wantReason: predictionFailureReasonRequestError,
		},
		{
			name:       "nil response",
			predictor:  &mockPredictor{nilBulkResponse: true},
			wantReason: predictionFailureReasonNilResponse,
		},
		{
			name: "length mismatch",
			predictor: &mockPredictor{
				bulkPredictionsOverride: []latencypredictor.PredictionResponse{},
			},
			wantReason: predictionFailureReasonLengthMismatch,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			pluginName := "test-" + tc.wantReason
			pl := NewPredictedLatency(pluginName, DefaultConfig, tc.predictor)

			var errorLogs []string
			logger := funcr.New(func(prefix, args string) {
				errorLogs = append(errorLogs, prefix+args)
			}, funcr.Options{Verbosity: 0})
			ctx := log.IntoContext(context.Background(), logger)

			before := promtestutil.ToFloat64(llmdRequestPredictionFailures.WithLabelValues(pluginName, LatencyDataProviderPluginType, tc.wantReason))

			endpoint := createTestEndpoint("pod-a", 0.1, 0, 0)
			req1 := createTestInferenceRequest("req-1", 0, 0)
			req2 := createTestInferenceRequest("req-2", 0, 0)

			require.NoError(t, pl.Produce(ctx, req1, []fwksched.Endpoint{endpoint}))
			require.NoError(t, pl.Produce(ctx, req2, []fwksched.Endpoint{endpoint}))

			after := promtestutil.ToFloat64(llmdRequestPredictionFailures.WithLabelValues(pluginName, LatencyDataProviderPluginType, tc.wantReason))
			assert.InDelta(t, 2.0, after-before, 1e-9, "every failed prediction must increment request_prediction_failures_total")
			assert.Len(t, errorLogs, 1, "error log must fire on first failure and rate-limit rapid follow-up failures")
		})
	}

	t.Run("context canceled ignored", func(t *testing.T) {
		resetMetrics()
		pl := NewPredictedLatency("test-canceled", DefaultConfig, &mockPredictor{err: context.Canceled})

		var errorLogs []string
		logger := funcr.New(func(prefix, args string) {
			errorLogs = append(errorLogs, prefix+args)
		}, funcr.Options{Verbosity: 0})
		ctx := log.IntoContext(context.Background(), logger)

		endpoint := createTestEndpoint("pod-a", 0.1, 0, 0)
		req := createTestInferenceRequest("req-canceled", 0, 0)

		require.NoError(t, pl.Produce(ctx, req, []fwksched.Endpoint{endpoint}))
		assert.Equal(t, 0, promtestutil.CollectAndCount(llmdRequestPredictionFailures), "context cancellation must not increment request_prediction_failures_total")
		assert.Empty(t, errorLogs, "context cancellation must not emit error log")
	})

	t.Run("coalesced HTTP length mismatch", func(t *testing.T) {
		resetMetrics()
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(latencypredictor.BulkPredictionResponse{
				Predictions: []latencypredictor.PredictionResponse{},
			})
		}))
		t.Cleanup(server.Close)

		cfg := latencypredictor.DefaultConfig()
		cfg.PredictionURLs = []string{server.URL}
		cfg.TrainingURL = server.URL
		cfg.CoalesceWindow = time.Millisecond

		var errorLogs []string
		logger := funcr.New(func(prefix, args string) {
			errorLogs = append(errorLogs, prefix+args)
		}, funcr.Options{Verbosity: 0})
		ctx := log.IntoContext(context.Background(), logger)

		predictor := latencypredictor.New(cfg, logger)
		t.Cleanup(func() { predictor.Stop(context.Background()) })

		pluginName := "test-coalesced-length-mismatch"
		pl := NewPredictedLatency(pluginName, DefaultConfig, predictor)
		endpoint := createTestEndpoint("pod-a", 0.1, 0, 0)
		req := createTestInferenceRequest("req-coalesced", 0, 0)

		require.NoError(t, pl.Produce(ctx, req, []fwksched.Endpoint{endpoint}))
		after := promtestutil.ToFloat64(llmdRequestPredictionFailures.WithLabelValues(pluginName, LatencyDataProviderPluginType, predictionFailureReasonLengthMismatch))
		assert.InDelta(t, 1.0, after, 1e-9, "coalesced length mismatch must increment length_mismatch counter")
		assert.Len(t, errorLogs, 1)
	})
}

// TestProduce_SkipsPredictionsForNeverScrapedEndpoints verifies that Produce
// neither publishes nor stores a prediction for an endpoint whose metrics were
// never scraped, since that prediction was computed from zero-value metrics.
func TestProduce_SkipsPredictionsForNeverScrapedEndpoints(t *testing.T) {
	predictor := &mockPredictor{
		predictions: map[string]*latencypredictor.PredictionResponse{
			"0.5": {TTFT: 200, TPOT: 20},
			"0.0": {TTFT: 50, TPOT: 5},
		},
	}
	pl := NewPredictedLatency(LatencyDataProviderPluginType, DefaultConfig, predictor)

	scraped := createTestEndpoint("pod-scraped", 0.5, 0, 0)
	neverScraped := createNeverScrapedTestEndpoint("pod-never-scraped")
	request := createTestInferenceRequest("never-scraped-test", 100, 0)

	require.NoError(t, pl.Produce(context.Background(), request, []fwksched.Endpoint{scraped, neverScraped}))
	require.Len(t, predictor.capturedBulkStrictRequests, 1, "the predictor should be called only for the scraped endpoint")
	assert.InDelta(t, 0.5, predictor.capturedBulkStrictRequests[0].KVCachePercentage, 1e-9)

	_, ok := scraped.Get(pl.latencyPredictionInfoDataKey)
	assert.True(t, ok, "a scraped endpoint should get a prediction")
	_, ok = neverScraped.Get(pl.latencyPredictionInfoDataKey)
	assert.False(t, ok, "a never-scraped endpoint should not get a prediction")

	plCtx, err := pl.getPredictedLatencyContextForRequest(request)
	require.NoError(t, err)
	assert.Contains(t, plCtx.predictionsForScheduling, "default/pod-scraped")
	assert.NotContains(t, plCtx.predictionsForScheduling, "default/pod-never-scraped")
}

// TestProduce_SkipsPredictorWhenNoEndpointIsScraped verifies that Produce does
// not call the predictor when no candidate endpoint has scraped metrics, and
// still stores the request context with no predictions.
func TestProduce_SkipsPredictorWhenNoEndpointIsScraped(t *testing.T) {
	predictor := &mockPredictor{}
	pl := NewPredictedLatency(LatencyDataProviderPluginType, DefaultConfig, predictor)

	endpoints := []fwksched.Endpoint{
		createNeverScrapedTestEndpoint("pod-a"),
		createNeverScrapedTestEndpoint("pod-b"),
	}
	request := createTestInferenceRequest("all-never-scraped-test", 100, 0)

	require.NoError(t, pl.Produce(context.Background(), request, endpoints))

	assert.Nil(t, predictor.capturedBulkStrictRequests, "the predictor should not be called")

	plCtx, err := pl.getPredictedLatencyContextForRequest(request)
	require.NoError(t, err)
	assert.Empty(t, plCtx.predictionsForScheduling)
}

// TestProduce_PrefillRoleNeutralizesTPOT verifies that Produce neutralizes
// untrained TPOT predictions for both prefill and encode-prefill endpoints,
// while keeping TPOT validation active for decode-capable, encode-only, and
// unlabeled endpoints.
func TestProduce_PrefillRoleNeutralizesTPOT(t *testing.T) {
	tests := []struct {
		name             string
		roleLabel        string
		labels           map[string]string
		ttftSLO, tpotSLO float64
		wantTTFTValid    bool
		wantTPOTValid    bool
		wantValid        bool
		wantTTFTHeadroom float64
		wantTPOTHeadroom float64
	}{
		{
			name:             "prefill_with_both_slos",
			roleLabel:        bylabel.RoleLabel,
			labels:           map[string]string{bylabel.RoleLabel: bylabel.RolePrefill},
			ttftSLO:          150,
			tpotSLO:          40,
			wantTTFTValid:    true,
			wantTPOTValid:    true,
			wantValid:        true,
			wantTTFTHeadroom: 85,
			wantTPOTHeadroom: 0,
		},
		{
			name:             "encode_prefill_with_both_slos",
			roleLabel:        bylabel.RoleLabel,
			labels:           map[string]string{bylabel.RoleLabel: bylabel.RoleEncodePrefill},
			ttftSLO:          150,
			tpotSLO:          40,
			wantTTFTValid:    true,
			wantTPOTValid:    true,
			wantValid:        true,
			wantTTFTHeadroom: 85,
			wantTPOTHeadroom: 0,
		},
		{
			name:             "encode_prefill_without_slos",
			roleLabel:        bylabel.RoleLabel,
			labels:           map[string]string{bylabel.RoleLabel: bylabel.RoleEncodePrefill},
			wantTTFTValid:    false,
			wantTPOTValid:    true,
			wantValid:        false,
			wantTTFTHeadroom: -65,
			wantTPOTHeadroom: 0,
		},
		{
			name:             "decode_not_neutralized",
			roleLabel:        bylabel.RoleLabel,
			labels:           map[string]string{bylabel.RoleLabel: bylabel.RoleDecode},
			ttftSLO:          150,
			tpotSLO:          40,
			wantTTFTValid:    true,
			wantTPOTValid:    false,
			wantValid:        false,
			wantTTFTHeadroom: 85,
			wantTPOTHeadroom: -32,
		},
		{
			name:             "prefill_decode_not_neutralized",
			roleLabel:        bylabel.RoleLabel,
			labels:           map[string]string{bylabel.RoleLabel: bylabel.RolePrefillDecode},
			ttftSLO:          150,
			tpotSLO:          40,
			wantTTFTValid:    true,
			wantTPOTValid:    false,
			wantValid:        false,
			wantTTFTHeadroom: 85,
			wantTPOTHeadroom: -32,
		},
		{
			name:             "encode_prefill_decode_not_neutralized",
			roleLabel:        bylabel.RoleLabel,
			labels:           map[string]string{bylabel.RoleLabel: bylabel.RoleEncodePrefillDecode},
			ttftSLO:          150,
			tpotSLO:          40,
			wantTTFTValid:    true,
			wantTPOTValid:    false,
			wantValid:        false,
			wantTTFTHeadroom: 85,
			wantTPOTHeadroom: -32,
		},
		{
			name:             "encode_not_neutralized",
			roleLabel:        bylabel.RoleLabel,
			labels:           map[string]string{bylabel.RoleLabel: bylabel.RoleEncode},
			ttftSLO:          150,
			tpotSLO:          40,
			wantTTFTValid:    true,
			wantTPOTValid:    false,
			wantValid:        false,
			wantTTFTHeadroom: 85,
			wantTPOTHeadroom: -32,
		},
		{
			name:             "unlabeled_not_neutralized",
			roleLabel:        bylabel.RoleLabel,
			ttftSLO:          150,
			tpotSLO:          40,
			wantTTFTValid:    true,
			wantTPOTValid:    false,
			wantValid:        false,
			wantTTFTHeadroom: 85,
			wantTPOTHeadroom: -32,
		},
		{
			name:             "role_label_unset_not_neutralized",
			labels:           map[string]string{bylabel.RoleLabel: bylabel.RoleEncodePrefill},
			ttftSLO:          150,
			tpotSLO:          40,
			wantTTFTValid:    true,
			wantTPOTValid:    false,
			wantValid:        false,
			wantTTFTHeadroom: 85,
			wantTPOTHeadroom: -32,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := DefaultConfig
			cfg.StreamingMode = true
			cfg.EndpointRoleLabel = tt.roleLabel
			pl := NewPredictedLatency(LatencyDataProviderPluginType, cfg, &mockPredictor{
				bulkPredictionsOverride: []latencypredictor.PredictionResponse{
					{TTFT: 65, TPOT: 72},
				},
			})

			ep := createTestEndpointWithLabels("ep-a", 0.2, 1, 0, tt.labels)
			req := createTestInferenceRequest("req-"+tt.name, tt.ttftSLO, tt.tpotSLO)
			require.NoError(t, pl.Produce(context.Background(), req, []fwksched.Endpoint{ep}))

			raw, ok := ep.Get(pl.latencyPredictionInfoDataKey)
			require.True(t, ok)
			info := raw.(*attrlatency.LatencyPredictionInfo)
			assert.Equal(t, tt.wantTTFTValid, info.TTFTValid(), "TTFTValid")
			assert.Equal(t, tt.wantTPOTValid, info.TPOTValid(), "TPOTValid")
			assert.Equal(t, tt.wantValid, info.IsValid(), "IsValid")
			assert.InDelta(t, tt.wantTTFTHeadroom, info.TTFTHeadroom(), 1e-9, "TTFTHeadroom")
			assert.InDelta(t, tt.wantTPOTHeadroom, info.TPOTHeadroom(), 1e-9, "TPOTHeadroom")
		})
	}
}

// TestProduce_EncodePrefillDownstreamTierAndScoring verifies that an
// encode-prefill endpoint with an untrained high TPOT prediction is neither
// demoted by slo-headroom-tier-filter nor penalized by latency-scorer.
func TestProduce_EncodePrefillDownstreamTierAndScoring(t *testing.T) {
	tests := []struct {
		name     string
		slowRole string
		slowTTFT float64
		slowTPOT float64
		fastRole string
		fastTTFT float64
		fastTPOT float64
	}{
		{
			name:     "pure_epd_pool_two_encode_prefill_endpoints",
			slowRole: bylabel.RoleEncodePrefill,
			slowTTFT: 120,
			slowTPOT: 28,
			fastRole: bylabel.RoleEncodePrefill,
			fastTTFT: 65,
			fastTPOT: 72,
		},
		{
			name:     "mixed_prefill_and_encode_prefill_pool",
			slowRole: bylabel.RolePrefill,
			slowTTFT: 130,
			slowTPOT: 95,
			fastRole: bylabel.RoleEncodePrefill,
			fastTTFT: 65,
			fastTPOT: 72,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := DefaultConfig
			cfg.StreamingMode = true
			cfg.EndpointRoleLabel = bylabel.RoleLabel
			pl := NewPredictedLatency(LatencyDataProviderPluginType, cfg, &mockPredictor{
				bulkPredictionsOverride: []latencypredictor.PredictionResponse{
					{TTFT: tt.fastTTFT, TPOT: tt.fastTPOT},
					{TTFT: tt.slowTTFT, TPOT: tt.slowTPOT},
				},
			})

			fast := createTestEndpointWithLabels("ep-fast", 0.2, 1, 0, map[string]string{bylabel.RoleLabel: tt.fastRole})
			slow := createTestEndpointWithLabels("ep-slow", 0.4, 3, 0, map[string]string{bylabel.RoleLabel: tt.slowRole})
			endpoints := []fwksched.Endpoint{fast, slow}
			req := createTestInferenceRequest("req-"+tt.name, 150, 40)

			require.NoError(t, pl.Produce(context.Background(), req, endpoints))

			tierPlugin, err := sloheadroomtier.Factory("tier", json.NewDecoder(strings.NewReader(`{"epsilonExploreNeg": 0}`)), nil)
			require.NoError(t, err)
			kept := tierPlugin.(fwksched.Filter).Filter(context.Background(), req, endpoints)
			assert.Len(t, kept, 2, "both prefill endpoints meet TTFT SLO and must stay in the positive tier")

			scorerCfg := latencyscorer.DefaultConfig
			scorerCfg.HeadroomSelectionStrategy = latencyscorer.StrategyMost
			scores := latencyscorer.NewPlugin(scorerCfg).Score(context.Background(), req, kept)
			assert.Greater(t, scores[fast], scores[slow], "faster TTFT encode-prefill endpoint must outscore slower endpoint")
		})
	}
}
