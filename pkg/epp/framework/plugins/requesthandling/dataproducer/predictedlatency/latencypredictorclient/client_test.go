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

package latencypredictorclient

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const bayesianRidgeMetricsBody = `
# HELP ttft_intercept Intercept for TTFT model
# TYPE ttft_intercept gauge
ttft_intercept 12.5
ttft_coef{feature="kv_cache_percentage"} 40.0
ttft_coef{feature="input_token_length"} 0.1
ttft_coef{feature="num_request_waiting"} 3.0
ttft_coef{feature="num_request_running"} 2.0
ttft_coef{feature="prefix_cache_score"} -10.0
ttft_coef{feature="encoder_input_size"} 1.5
ttft_coef{feature="encoder_matched_size"} -0.5
tpot_intercept 4.0
tpot_coef{feature="kv_cache_percentage"} 8.0
tpot_coef{feature="input_token_length"} 0.01
tpot_coef{feature="num_request_waiting"} 0.5
tpot_coef{feature="num_request_running"} 1.0
tpot_coef{feature="num_tokens_generated"} 0.05
training_samples_count{model="ttft",bucket="0"} 120
training_samples_count{model="tpot",bucket="1"} 85
`

func trainingEntry(actualTTFT, actualTPOT float64) TrainingEntry {
	return TrainingEntry{
		KVCachePercentage:  0.5,
		InputTokenLength:   256,
		NumRequestWaiting:  1,
		NumRequestRunning:  2,
		NumTokensGenerated: 32,
		ActualTTFT:         actualTTFT,
		ActualTPOT:         actualTPOT,
		PrefixCacheScore:   0.5,
		Timestamp:          time.Unix(1700000000, 0).UTC(),
	}
}

func TestStartStop(t *testing.T) {
	t.Parallel()

	var (
		mu             sync.Mutex
		flushedBatches [][]TrainingEntry
		statusHits     atomic.Int32
		modelInfoHits  atomic.Int32
		ttftTreesHits  atomic.Int32
		tpotTreesHits  atomic.Int32
	)

	mux := http.NewServeMux()
	mux.HandleFunc("GET /status", func(w http.ResponseWriter, _ *http.Request) {
		statusHits.Add(1)
		writeJSON(w, ServerStatusResponse{
			IsReady:       true,
			ModelType:     xgBoostModelType,
			ObjectiveType: ObjectiveMean,
			Quantile:      0.85,
		})
	})
	mux.HandleFunc("GET /model/download/info", func(w http.ResponseWriter, _ *http.Request) {
		modelInfoHits.Add(1)
		writeJSON(w, ModelInfo{
			ModelType:     xgBoostModelType,
			ObjectiveType: ObjectiveMean,
			Quantile:      0.85,
			ModelStatus:   map[string]bool{"ttft": true, "tpot": true},
		})
	})
	mux.HandleFunc("POST /add_training_data_bulk", func(w http.ResponseWriter, r *http.Request) {
		var payload BulkTrainingRequest
		if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		mu.Lock()
		flushedBatches = append(flushedBatches, payload.Entries)
		mu.Unlock()
		w.WriteHeader(http.StatusAccepted)
	})
	mux.HandleFunc("GET /model/ttft/xgb/json", func(w http.ResponseWriter, _ *http.Request) {
		ttftTreesHits.Add(1)
		_, _ = w.Write([]byte(`[{"nodeid":0,"leaf":1.25}]`))
	})
	mux.HandleFunc("GET /model/tpot/xgb/json", func(w http.ResponseWriter, _ *http.Request) {
		tpotTreesHits.Add(1)
		_, _ = w.Write([]byte(`[{"nodeid":0,"leaf":0.5}]`))
	})

	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)

	cfg := testConfig(srv.URL, srv.URL)
	cfg.UseNativeXGBoost = true
	p := newTestPredictor(t, cfg)

	require.NoError(t, p.Start(t.Context()))
	assert.Equal(t, int32(1), statusHits.Load())
	assert.Equal(t, int32(1), modelInfoHits.Load())
	assert.Equal(t, xgBoostModelType, p.GetCurrentModelType())
	assert.Equal(t, ObjectiveMean, p.GetCurrentObjectiveType())
	assert.Equal(t, 0.85, p.GetCurrentQuantile())
	assert.True(t, p.IsReady())
	assert.True(t, p.IsXGBoostReady())

	entries := []TrainingEntry{trainingEntry(40, 0), trainingEntry(0, 8), trainingEntry(55, 9)}
	require.NoError(t, p.AddTrainingDataBulk(entries))

	mu.Lock()
	assert.Empty(t, flushedBatches)
	mu.Unlock()
	assert.Equal(t, int32(0), ttftTreesHits.Load())

	p.Stop(t.Context())
	p.Stop(t.Context()) // idempotent: second Stop must not panic or re-flush

	mu.Lock()
	require.Len(t, flushedBatches, 1)
	assert.Empty(t, cmp.Diff(entries, flushedBatches[0]))
	mu.Unlock()

	assert.Equal(t, int32(1), ttftTreesHits.Load())
	assert.Equal(t, int32(1), tpotTreesHits.Load())

	trees, err := p.GetXGBoostTrees(t.Context())
	require.NoError(t, err)
	assert.Len(t, trees.TTFTTrees, 1)
	assert.Len(t, trees.TPOTTrees, 1)
}

func TestStop_EmptyBufferSkipsFlush(t *testing.T) {
	t.Parallel()

	var trainingPosts atomic.Int32
	mux := http.NewServeMux()
	mux.HandleFunc("POST /add_training_data_bulk", func(w http.ResponseWriter, _ *http.Request) {
		trainingPosts.Add(1)
		w.WriteHeader(http.StatusAccepted)
	})
	mux.HandleFunc("GET /status", func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, ServerStatusResponse{IsReady: true, ModelType: gbmModelType, Quantile: 0.9})
	})
	mux.HandleFunc("GET /model/download/info", func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, ModelInfo{ModelType: gbmModelType, Quantile: 0.9})
	})

	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)

	p := newTestPredictor(t, testConfig(srv.URL, srv.URL))
	require.NoError(t, p.Start(t.Context()))
	p.Stop(t.Context())

	assert.Equal(t, int32(0), trainingPosts.Load())
}

func TestStart_ServerUnavailable(t *testing.T) {
	t.Parallel()

	mux := http.NewServeMux()
	mux.HandleFunc("GET /status", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusInternalServerError)
		// Valid JSON body ensures the status-code guard itself rejects the response.
		_ = json.NewEncoder(w).Encode(ServerStatusResponse{IsReady: true, ModelType: xgBoostModelType, Quantile: 0.9})
	})
	mux.HandleFunc("GET /model/download/info", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusInternalServerError)
		_ = json.NewEncoder(w).Encode(ModelInfo{ModelType: xgBoostModelType, Quantile: 0.9})
	})

	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)

	p := newTestPredictor(t, testConfig(srv.URL, srv.URL))
	require.NoError(t, p.Start(t.Context()))
	assert.Empty(t, p.GetCurrentModelType())
	assert.False(t, p.IsReady())

	p.Stop(t.Context())
}

func TestBackgroundLoop(t *testing.T) {
	t.Parallel()

	var (
		mu             sync.Mutex
		flushedEntries []TrainingEntry
		statusHits     atomic.Int32
		metricsHits    atomic.Int32
	)

	mux := http.NewServeMux()
	mux.HandleFunc("GET /status", func(w http.ResponseWriter, _ *http.Request) {
		statusHits.Add(1)
		writeJSON(w, ServerStatusResponse{
			IsReady:       true,
			ModelType:     bayesianRidgeModelType,
			ObjectiveType: ObjectiveQuantile,
			Quantile:      0.9,
		})
	})
	mux.HandleFunc("GET /model/download/info", func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, ModelInfo{ModelType: bayesianRidgeModelType, Quantile: 0.9})
	})
	mux.HandleFunc("GET /metrics", func(w http.ResponseWriter, _ *http.Request) {
		metricsHits.Add(1)
		_, _ = w.Write([]byte(bayesianRidgeMetricsBody))
	})
	mux.HandleFunc("POST /add_training_data_bulk", func(w http.ResponseWriter, r *http.Request) {
		var payload BulkTrainingRequest
		if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		mu.Lock()
		flushedEntries = append(flushedEntries, payload.Entries...)
		mu.Unlock()
		w.WriteHeader(http.StatusAccepted)
	})

	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)

	cfg := testConfig(srv.URL, srv.URL)
	cfg.FlushInterval = 15 * time.Millisecond
	cfg.MetricsRefreshInterval = 15 * time.Millisecond
	p := newTestPredictor(t, cfg)

	want := []TrainingEntry{trainingEntry(30, 0), trainingEntry(0, 6)}
	require.NoError(t, p.AddTrainingDataBulk(want))

	require.EventuallyWithT(t, func(c *assert.CollectT) {
		mu.Lock()
		got := append([]TrainingEntry(nil), flushedEntries...)
		mu.Unlock()
		assert.Empty(c, cmp.Diff(want, got))
		assert.GreaterOrEqual(c, statusHits.Load(), int32(1))
		assert.GreaterOrEqual(c, metricsHits.Load(), int32(1))
		assert.True(c, p.IsBayesianRidgeReady())
		assert.True(c, p.IsReady())
	}, 5*time.Second, 10*time.Millisecond)

	p.Stop(t.Context())
}

func TestTrainingFlush_StratifiedSampling(t *testing.T) {
	t.Parallel()

	var (
		mu      sync.Mutex
		flushed []TrainingEntry
		posts   atomic.Int32
	)
	mux := http.NewServeMux()
	mux.HandleFunc("POST /add_training_data_bulk", func(w http.ResponseWriter, r *http.Request) {
		var payload BulkTrainingRequest
		if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		posts.Add(1)
		mu.Lock()
		flushed = append(flushed, payload.Entries...)
		mu.Unlock()
		w.WriteHeader(http.StatusAccepted)
	})
	mux.HandleFunc("/", func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, struct{}{})
	})

	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)

	cfg := testConfig(srv.URL, srv.URL)
	cfg.MaxSampleSize = 10
	p := newTestPredictor(t, cfg)

	entries := make([]TrainingEntry, 0, 30)
	for range 15 {
		entries = append(entries, trainingEntry(50, 0))
	}
	for range 10 {
		entries = append(entries, trainingEntry(0, 10))
	}
	for range 5 {
		entries = append(entries, trainingEntry(0, 0))
	}
	require.NoError(t, p.AddTrainingDataBulk(entries))

	p.Stop(t.Context())

	assert.Equal(t, int32(1), posts.Load())

	mu.Lock()
	got := append([]TrainingEntry(nil), flushed...)
	mu.Unlock()

	require.Len(t, got, 10)
	var ttftCount, tpotCount, otherCount int
	for _, e := range got {
		switch {
		case e.ActualTTFT > 0:
			ttftCount++
		case e.ActualTPOT > 0:
			tpotCount++
		default:
			otherCount++
		}
	}
	assert.Equal(t, 6, ttftCount)
	assert.Equal(t, 3, tpotCount)
	assert.Equal(t, 1, otherCount)
}

func TestPredict_HTTPModels(t *testing.T) {
	t.Parallel()

	for _, modelType := range []string{xgBoostModelType, gbmModelType} {
		t.Run(modelType, func(t *testing.T) {
			t.Parallel()

			var predictHits atomic.Int32
			mux := http.NewServeMux()
			mux.HandleFunc("GET /status", func(w http.ResponseWriter, _ *http.Request) {
				writeJSON(w, ServerStatusResponse{IsReady: true, ModelType: modelType, Quantile: 0.9})
			})
			mux.HandleFunc("GET /model/download/info", func(w http.ResponseWriter, _ *http.Request) {
				writeJSON(w, ModelInfo{ModelType: modelType, Quantile: 0.9})
			})
			mux.HandleFunc("POST /predict", func(w http.ResponseWriter, r *http.Request) {
				var req PredictionRequest
				if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
					http.Error(w, err.Error(), http.StatusBadRequest)
					return
				}
				predictHits.Add(1)
				writeJSON(w, PredictionResponse{
					TTFT:      float64(req.InputTokenLength) * 0.5,
					TPOT:      float64(req.NumTokensGenerated) * 0.25,
					ModelType: modelType,
					Quantile:  0.9,
				})
			})

			srv := httptest.NewServer(mux)
			t.Cleanup(srv.Close)

			p := newTestPredictor(t, testConfig(srv.URL, srv.URL))
			require.NoError(t, p.Start(t.Context()))
			assert.True(t, p.IsReady())
			if modelType == gbmModelType {
				assert.True(t, p.IsLightGBMReady())
			}

			resp, err := p.Predict(t.Context(), reqOf(200, 40))
			require.NoError(t, err)
			assert.Equal(t, int32(1), predictHits.Load())
			assert.Equal(t, 100.0, resp.TTFT)
			assert.Equal(t, 10.0, resp.TPOT)
			assert.Equal(t, modelType, resp.ModelType)
		})
	}
}

func TestPredict_Errors(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name          string
		modelType     string
		predictStatus int
		wantHits      int32
	}{
		{name: "missing_model_type", modelType: "", predictStatus: http.StatusOK, wantHits: 0},
		{name: "unsupported_model_type", modelType: "unknown_model", predictStatus: http.StatusOK, wantHits: 0},
		{name: "bayesian_ridge_no_coefficients", modelType: bayesianRidgeModelType, predictStatus: http.StatusOK, wantHits: 0},
		{name: "predict_non_200_status", modelType: xgBoostModelType, predictStatus: http.StatusBadGateway, wantHits: 1},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			var predictHits atomic.Int32
			mux := http.NewServeMux()
			mux.HandleFunc("GET /status", func(w http.ResponseWriter, _ *http.Request) {
				writeJSON(w, ServerStatusResponse{IsReady: tt.modelType != "", ModelType: tt.modelType, Quantile: 0.9})
			})
			mux.HandleFunc("GET /model/download/info", func(w http.ResponseWriter, _ *http.Request) {
				writeJSON(w, ModelInfo{ModelType: tt.modelType})
			})
			mux.HandleFunc("POST /predict", func(w http.ResponseWriter, _ *http.Request) {
				predictHits.Add(1)
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(tt.predictStatus)
				// Valid JSON body ensures modelType and status-code guards are what fail.
				_ = json.NewEncoder(w).Encode(PredictionResponse{TTFT: 10, TPOT: 2, ModelType: xgBoostModelType, Quantile: 0.9})
			})

			srv := httptest.NewServer(mux)
			t.Cleanup(srv.Close)

			p := newTestPredictor(t, testConfig(srv.URL, srv.URL))
			require.NoError(t, p.Start(t.Context()))

			_, err := p.Predict(t.Context(), reqOf(100, 10))
			require.Error(t, err)
			assert.Equal(t, tt.wantHits, predictHits.Load())
		})
	}
}

func TestPredict_BayesianRidge(t *testing.T) {
	t.Parallel()

	var predictHits atomic.Int32
	mux := http.NewServeMux()
	mux.HandleFunc("GET /status", func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, ServerStatusResponse{
			IsReady:       true,
			ModelType:     bayesianRidgeModelType,
			ObjectiveType: ObjectiveMean,
			Quantile:      0.95,
		})
	})
	mux.HandleFunc("GET /model/download/info", func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, ModelInfo{ModelType: bayesianRidgeModelType, Quantile: 0.95})
	})
	mux.HandleFunc("GET /metrics", func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(bayesianRidgeMetricsBody))
	})
	mux.HandleFunc("POST /predict", func(w http.ResponseWriter, _ *http.Request) {
		predictHits.Add(1)
		http.Error(w, "unexpected HTTP predict for bayesian_ridge", http.StatusInternalServerError)
	})

	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)

	p := newTestPredictor(t, testConfig(srv.URL, srv.URL))
	require.NoError(t, p.Start(t.Context()))

	coeffs, err := p.GetModelCoefficients(t.Context())
	require.NoError(t, err)
	assert.Equal(t, 12.5, coeffs.TTFTIntercept)
	assert.Equal(t, 4.0, coeffs.TPOTIntercept)

	buckets, err := p.GetBucketCounts(t.Context())
	require.NoError(t, err)
	assert.Equal(t, 120, buckets.TTFTBuckets[0])
	assert.Equal(t, 85, buckets.TPOTBuckets[1])

	req := PredictionRequest{
		KVCachePercentage:  0.5,
		InputTokenLength:   100,
		NumRequestWaiting:  2,
		NumRequestRunning:  3,
		NumTokensGenerated: 20,
		PrefixCacheScore:   0.4,
		EncoderInputSize:   10,
		EncoderMatchedSize: 4,
	}
	resp, err := p.Predict(t.Context(), req)
	require.NoError(t, err)
	assert.Equal(t, int32(0), predictHits.Load())

	wantTTFT := 12.5 + 40.0*0.5 + 0.1*100 + 3.0*2 + 2.0*3 + (-10.0)*0.4 + 1.5*10 + (-0.5)*4
	wantTPOT := 4.0 + 8.0*0.5 + 0.01*100 + 0.5*2 + 1.0*3 + 0.05*20
	assert.InDelta(t, wantTTFT, resp.TTFT, 1e-9)
	assert.InDelta(t, wantTPOT, resp.TPOT, 1e-9)
	assert.Equal(t, bayesianRidgeModelType, resp.ModelType)
	assert.Equal(t, ObjectiveMean, resp.ObjectiveType)
	assert.Equal(t, 0.95, resp.Quantile)
}

func TestPredictBulk_PartialFailures(t *testing.T) {
	t.Parallel()

	mux := http.NewServeMux()
	mux.HandleFunc("POST /predict/bulk", func(w http.ResponseWriter, _ *http.Request) {
		p0 := PredictionResponse{TTFT: 15, TPOT: 2, ModelType: xgBoostModelType}
		p2 := PredictionResponse{TTFT: 45, TPOT: 6, ModelType: xgBoostModelType}
		writeJSON(w, BulkPredictionResponseWithErrors{
			Predictions:           []*PredictionResponse{&p0, nil, &p2},
			Errors:                []BulkPredictionError{{Index: 1, Error: "bad row"}},
			TotalRequests:         3,
			SuccessfulPredictions: 2,
			FailedPredictions:     1,
			ProcessingTimeMs:      9.5,
		})
	})
	mux.HandleFunc("/", func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, struct{}{})
	})

	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)

	p := newTestPredictor(t, testConfig(srv.URL, srv.URL))
	resp, err := p.PredictBulk(t.Context(), []PredictionRequest{reqOf(100, 10), reqOf(200, 20), reqOf(300, 30)})
	require.NoError(t, err)
	require.Len(t, resp.Predictions, 2)
	assert.Equal(t, 15.0, resp.Predictions[0].TTFT)
	assert.Equal(t, 45.0, resp.Predictions[1].TTFT)
	assert.Equal(t, 3, resp.TotalRequests)
	assert.Equal(t, 2, resp.SuccessfulPredictions)
	assert.Equal(t, 1, resp.FailedPredictions)
	assert.Equal(t, 9.5, resp.ProcessingTimeMs)
}

func TestPredictBulk_Errors(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name          string
		status        int
		body          string
		wantSyntaxErr bool
	}{
		{
			name:   "non_200_status",
			status: http.StatusInternalServerError,
			// Valid JSON body ensures the status-code check itself is what fails.
			body: `{"predictions":[{"ttft_ms":10,"tpot_ms":1}],"total_requests":1,"successful_predictions":1}`,
		},
		{
			name:          "invalid_json",
			status:        http.StatusOK,
			body:          "{broken",
			wantSyntaxErr: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			mux := http.NewServeMux()
			mux.HandleFunc("POST /predict/bulk", func(w http.ResponseWriter, _ *http.Request) {
				w.WriteHeader(tt.status)
				_, _ = w.Write([]byte(tt.body))
			})
			mux.HandleFunc("/", func(w http.ResponseWriter, _ *http.Request) {
				writeJSON(w, struct{}{})
			})

			srv := httptest.NewServer(mux)
			t.Cleanup(srv.Close)

			p := newTestPredictor(t, testConfig(srv.URL, srv.URL))
			_, err := p.PredictBulk(t.Context(), []PredictionRequest{reqOf(100, 10)})
			require.Error(t, err)
			if tt.wantSyntaxErr {
				var syntaxErr *json.SyntaxError
				require.ErrorAs(t, err, &syntaxErr)
			}
		})
	}
}

func TestPredictionURLs_Fallback(t *testing.T) {
	t.Parallel()

	var hits atomic.Int32
	srv := newBulkStrictServer(t, echoBulkStrict(0, func(_ []PredictionRequest) {
		hits.Add(1)
	}))

	p := newTestPredictor(t, testConfig(srv.URL))
	resp, err := p.PredictBulkStrict(t.Context(), []PredictionRequest{reqOf(64, 8)})
	require.NoError(t, err)
	require.Len(t, resp.Predictions, 1)
	assert.Equal(t, int32(1), hits.Load())
}

func TestPredictionURLs_LoadBalancing(t *testing.T) {
	t.Parallel()

	var hitsA, hitsB atomic.Int32
	srvA := newBulkStrictServer(t, echoBulkStrict(0, func(_ []PredictionRequest) { hitsA.Add(1) }))
	srvB := newBulkStrictServer(t, echoBulkStrict(0, func(_ []PredictionRequest) { hitsB.Add(1) }))

	p := newTestPredictor(t, testConfig(srvA.URL, srvA.URL, srvB.URL))
	const totalCalls = 40
	for range totalCalls {
		resp, err := p.PredictBulkStrict(t.Context(), []PredictionRequest{reqOf(64, 8)})
		require.NoError(t, err)
		require.Len(t, resp.Predictions, 1)
	}

	assert.Positive(t, hitsA.Load())
	assert.Positive(t, hitsB.Load())
	assert.Equal(t, int32(totalCalls), hitsA.Load()+hitsB.Load())
}
