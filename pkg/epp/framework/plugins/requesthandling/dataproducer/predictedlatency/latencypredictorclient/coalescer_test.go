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
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func testConfig(trainingURL string, predictionURLs ...string) *Config {
	return &Config{
		TrainingURL:             trainingURL,
		PredictionURLs:          predictionURLs,
		MaxSampleSize:           100,
		FlushInterval:           time.Hour,
		MetricsRefreshInterval:  time.Hour,
		HTTPTimeout:             5 * time.Second,
		MaxBulkSize:             10,
		MaxConcurrentDispatches: 4,
	}
}

// stop is idempotent so tests can call it directly and still clean up on failure.
func newTestPredictor(t *testing.T, cfg *Config) (*Predictor, func(context.Context)) {
	t.Helper()
	p := New(cfg, logr.Discard())
	var once sync.Once
	stop := func(ctx context.Context) {
		once.Do(func() { p.Stop(ctx) })
	}
	t.Cleanup(func() { stop(context.Background()) })
	return p, stop
}

func writeJSON(w http.ResponseWriter, v any) {
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(v)
}

func reqOf(inputTokens, outputTokens int) PredictionRequest {
	return PredictionRequest{
		KVCachePercentage:  0.5,
		InputTokenLength:   inputTokens,
		NumRequestWaiting:  1,
		NumRequestRunning:  2,
		NumTokensGenerated: outputTokens,
		PrefixCacheScore:   0.25,
	}
}

func echoPredictions(reqs []PredictionRequest) []PredictionResponse {
	out := make([]PredictionResponse, len(reqs))
	for i, r := range reqs {
		out[i] = PredictionResponse{
			TTFT:      float64(r.InputTokenLength),
			TPOT:      float64(r.NumTokensGenerated),
			ModelType: xgBoostModelType,
			Quantile:  0.9,
		}
	}
	return out
}

func newBulkStrictServer(t *testing.T, h http.HandlerFunc) *httptest.Server {
	t.Helper()
	mux := http.NewServeMux()
	mux.HandleFunc("POST /predict/bulk/strict", h)
	mux.HandleFunc("/", func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, struct{}{})
	})
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	return srv
}

func echoBulkStrict(processingMs float64, onBatch func([]PredictionRequest)) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		var req BulkPredictionRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		if onBatch != nil {
			onBatch(req.Requests)
		}
		writeJSON(w, BulkPredictionResponse{
			Predictions:           echoPredictions(req.Requests),
			TotalRequests:         len(req.Requests),
			SuccessfulPredictions: len(req.Requests),
			ProcessingTimeMs:      processingMs,
		})
	}
}

func TestPredictBulkStrict_Direct(t *testing.T) {
	t.Parallel()

	var (
		mu       sync.Mutex
		received []PredictionRequest
		calls    atomic.Int32
	)
	srv := newBulkStrictServer(t, echoBulkStrict(12.5, func(reqs []PredictionRequest) {
		calls.Add(1)
		mu.Lock()
		received = append(received, reqs...)
		mu.Unlock()
	}))

	p, _ := newTestPredictor(t, testConfig(srv.URL, srv.URL))
	reqs := []PredictionRequest{reqOf(128, 16), reqOf(512, 64), reqOf(1024, 32)}

	resp, err := p.PredictBulkStrict(t.Context(), reqs)
	require.NoError(t, err)
	require.Len(t, resp.Predictions, len(reqs))
	assert.Equal(t, int32(1), calls.Load())
	assert.Equal(t, len(reqs), resp.TotalRequests)
	assert.Equal(t, len(reqs), resp.SuccessfulPredictions)
	assert.Equal(t, 0, resp.FailedPredictions)
	assert.Equal(t, 12.5, resp.ProcessingTimeMs)

	mu.Lock()
	assert.Equal(t, reqs, received)
	mu.Unlock()

	for i, req := range reqs {
		assert.Equal(t, float64(req.InputTokenLength), resp.Predictions[i].TTFT)
		assert.Equal(t, float64(req.NumTokensGenerated), resp.Predictions[i].TPOT)
	}
}

func TestPredictBulkStrict_DirectErrors(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name      string
		status    int
		body      string
		wantErrIs error
	}{
		{
			name:   "non_200_status",
			status: http.StatusInternalServerError,
			body:   "server failure",
		},
		{
			name:   "invalid_json",
			status: http.StatusOK,
			body:   "{not-json",
		},
		{
			name:      "response_length_mismatch",
			status:    http.StatusOK,
			body:      `{"predictions":[{"ttft_ms":10,"tpot_ms":1}],"total_requests":2,"successful_predictions":1}`,
			wantErrIs: ErrResponseLengthMismatch,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			srv := newBulkStrictServer(t, func(w http.ResponseWriter, _ *http.Request) {
				w.WriteHeader(tt.status)
				_, _ = w.Write([]byte(tt.body))
			})

			p, _ := newTestPredictor(t, testConfig(srv.URL, srv.URL))
			_, err := p.PredictBulkStrict(t.Context(), []PredictionRequest{reqOf(100, 10), reqOf(200, 20)})
			require.Error(t, err)
			if tt.wantErrIs != nil {
				require.ErrorIs(t, err, tt.wantErrIs)
			}
		})
	}
}

func TestPredictBulkStrict_Validation(t *testing.T) {
	t.Parallel()

	var calls atomic.Int32
	srv := newBulkStrictServer(t, func(w http.ResponseWriter, _ *http.Request) {
		calls.Add(1)
		writeJSON(w, struct{}{})
	})

	cfg := testConfig(srv.URL, srv.URL)
	cfg.MaxBulkSize = 2
	p, _ := newTestPredictor(t, cfg)

	tests := []struct {
		name string
		reqs []PredictionRequest
	}{
		{name: "empty_requests", reqs: nil},
		{name: "exceeds_max_bulk_size", reqs: []PredictionRequest{reqOf(10, 1), reqOf(20, 2), reqOf(30, 3)}},
		{name: "invalid_request_field", reqs: []PredictionRequest{{KVCachePercentage: 1.5, InputTokenLength: 100}}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := p.PredictBulkStrict(t.Context(), tt.reqs)
			require.Error(t, err)
		})
	}
	assert.Equal(t, int32(0), calls.Load())
}

func TestCoalescer_EarlyDispatchOnMaxRows(t *testing.T) {
	t.Parallel()

	var (
		mu         sync.Mutex
		batchSizes []int
	)
	srv := newBulkStrictServer(t, echoBulkStrict(7.25, func(reqs []PredictionRequest) {
		mu.Lock()
		batchSizes = append(batchSizes, len(reqs))
		mu.Unlock()
	}))

	// Long window ensures early dispatch is what unblocks the callers.
	cfg := testConfig(srv.URL, srv.URL)
	cfg.CoalesceWindow = 10 * time.Second
	cfg.MaxCoalescedRows = 5
	p, _ := newTestPredictor(t, cfg)

	callerReqs := [][]PredictionRequest{
		{reqOf(101, 11), reqOf(102, 12)},
		{reqOf(201, 21), reqOf(202, 22), reqOf(203, 23)},
	}
	resps := make([]*BulkPredictionResponse, len(callerReqs))
	errs := make([]error, len(callerReqs))

	ctx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
	defer cancel()

	var wg sync.WaitGroup
	for i, batch := range callerReqs {
		wg.Go(func() {
			resps[i], errs[i] = p.PredictBulkStrict(ctx, batch)
		})
	}
	wg.Wait()

	mu.Lock()
	assert.Equal(t, []int{5}, batchSizes)
	mu.Unlock()

	for i, reqs := range callerReqs {
		require.NoError(t, errs[i])
		require.Len(t, resps[i].Predictions, len(reqs))
		assert.Equal(t, len(reqs), resps[i].TotalRequests)
		assert.Equal(t, len(reqs), resps[i].SuccessfulPredictions)
		assert.Equal(t, 0, resps[i].FailedPredictions)
		assert.Equal(t, 7.25, resps[i].ProcessingTimeMs)
		for j, req := range reqs {
			assert.Equal(t, float64(req.InputTokenLength), resps[i].Predictions[j].TTFT)
			assert.Equal(t, float64(req.NumTokensGenerated), resps[i].Predictions[j].TPOT)
		}
	}
}

func TestCoalescer_WindowExpiry(t *testing.T) {
	t.Parallel()

	var (
		mu         sync.Mutex
		batchSizes []int
	)
	srv := newBulkStrictServer(t, echoBulkStrict(3.5, func(reqs []PredictionRequest) {
		mu.Lock()
		batchSizes = append(batchSizes, len(reqs))
		mu.Unlock()
	}))

	cfg := testConfig(srv.URL, srv.URL)
	cfg.CoalesceWindow = 80 * time.Millisecond
	p, _ := newTestPredictor(t, cfg)

	callerReqs := [][]PredictionRequest{
		{reqOf(110, 1)},
		{reqOf(210, 2), reqOf(220, 3)},
		{reqOf(310, 4), reqOf(320, 5), reqOf(330, 6)},
	}
	resps := make([]*BulkPredictionResponse, len(callerReqs))
	errs := make([]error, len(callerReqs))

	var ready sync.WaitGroup
	ready.Add(len(callerReqs))
	start := make(chan struct{})

	var wg sync.WaitGroup
	for i, batch := range callerReqs {
		wg.Go(func() {
			ready.Done()
			<-start
			resps[i], errs[i] = p.PredictBulkStrict(t.Context(), batch)
		})
	}
	ready.Wait()
	close(start)
	wg.Wait()

	mu.Lock()
	assert.Equal(t, []int{6}, batchSizes)
	mu.Unlock()

	for i, reqs := range callerReqs {
		require.NoError(t, errs[i])
		require.Len(t, resps[i].Predictions, len(reqs))
		for j, req := range reqs {
			assert.Equal(t, float64(req.InputTokenLength), resps[i].Predictions[j].TTFT)
			assert.Equal(t, float64(req.NumTokensGenerated), resps[i].Predictions[j].TPOT)
		}
	}
}

func TestCoalescer_ErrorFanOut(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name      string
		status    int
		body      string
		wantErrIs error
	}{
		{
			name:   "non_200_status",
			status: http.StatusServiceUnavailable,
			body:   "overloaded",
		},
		{
			name:      "response_length_mismatch",
			status:    http.StatusOK,
			body:      `{"predictions":[{"ttft_ms":1,"tpot_ms":1}],"total_requests":4,"successful_predictions":1}`,
			wantErrIs: ErrResponseLengthMismatch,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			var calls atomic.Int32
			srv := newBulkStrictServer(t, func(w http.ResponseWriter, _ *http.Request) {
				calls.Add(1)
				w.WriteHeader(tt.status)
				_, _ = w.Write([]byte(tt.body))
			})

			cfg := testConfig(srv.URL, srv.URL)
			cfg.CoalesceWindow = 10 * time.Second
			cfg.MaxCoalescedRows = 4
			p, _ := newTestPredictor(t, cfg)

			errs := make([]error, 2)
			var wg sync.WaitGroup
			for i := range errs {
				wg.Go(func() {
					_, errs[i] = p.PredictBulkStrict(t.Context(), []PredictionRequest{
						reqOf(100+i, 5),
						reqOf(200+i, 6),
					})
				})
			}
			wg.Wait()

			assert.Equal(t, int32(1), calls.Load())
			for _, err := range errs {
				require.Error(t, err)
				if tt.wantErrIs != nil {
					require.ErrorIs(t, err, tt.wantErrIs)
				}
			}
		})
	}
}

func TestCoalescer_ConcurrencyLimit(t *testing.T) {
	t.Parallel()

	const (
		maxConcurrent = 2
		totalCallers  = 4
	)

	var inFlight, maxInFlight, totalCalls atomic.Int32
	entered := make(chan struct{}, totalCallers)
	release := make(chan struct{})

	srv := newBulkStrictServer(t, echoBulkStrict(0, func(_ []PredictionRequest) {
		cur := inFlight.Add(1)
		for prev := maxInFlight.Load(); cur > prev; prev = maxInFlight.Load() {
			if maxInFlight.CompareAndSwap(prev, cur) {
				break
			}
		}
		totalCalls.Add(1)
		entered <- struct{}{}
		<-release
		inFlight.Add(-1)
	}))

	cfg := testConfig(srv.URL, srv.URL)
	cfg.CoalesceWindow = 10 * time.Second
	cfg.MaxCoalescedRows = 1
	cfg.MaxConcurrentDispatches = maxConcurrent
	p, _ := newTestPredictor(t, cfg)

	errs := make([]error, totalCallers)
	var wg sync.WaitGroup
	for i := range totalCallers {
		wg.Go(func() {
			_, errs[i] = p.PredictBulkStrict(t.Context(), []PredictionRequest{reqOf(50+i, 5)})
		})
	}

	for range maxConcurrent {
		select {
		case <-entered:
		case <-time.After(5 * time.Second):
			close(release)
			t.Fatal("timed out waiting for dispatches to fill semaphore")
		}
	}

	assert.Equal(t, int32(maxConcurrent), inFlight.Load())
	assert.Equal(t, int32(maxConcurrent), maxInFlight.Load())

	close(release)
	wg.Wait()

	for _, err := range errs {
		require.NoError(t, err)
	}
	assert.Equal(t, int32(totalCallers), totalCalls.Load())
	assert.Equal(t, int32(maxConcurrent), maxInFlight.Load())
}

func TestCoalescer_CallerCancelled(t *testing.T) {
	t.Parallel()

	var calls atomic.Int32
	srv := newBulkStrictServer(t, func(w http.ResponseWriter, _ *http.Request) {
		calls.Add(1)
		writeJSON(w, struct{}{})
	})

	cfg := testConfig(srv.URL, srv.URL)
	cfg.CoalesceWindow = 10 * time.Second
	cfg.MaxCoalescedRows = 10
	p, _ := newTestPredictor(t, cfg)

	ctx, cancel := context.WithTimeout(t.Context(), 25*time.Millisecond)
	defer cancel()

	_, err := p.PredictBulkStrict(ctx, []PredictionRequest{reqOf(100, 10)})
	require.ErrorIs(t, err, context.DeadlineExceeded)
	assert.Equal(t, int32(0), calls.Load())
}

func TestCoalescer_AfterStop(t *testing.T) {
	t.Parallel()

	var calls atomic.Int32
	srv := newBulkStrictServer(t, func(w http.ResponseWriter, _ *http.Request) {
		calls.Add(1)
		writeJSON(w, struct{}{})
	})

	cfg := testConfig(srv.URL, srv.URL)
	cfg.CoalesceWindow = 10 * time.Second
	cfg.MaxCoalescedRows = 10
	p, stop := newTestPredictor(t, cfg)

	stop(t.Context())

	ctx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
	defer cancel()

	for range 20 {
		_, err := p.PredictBulkStrict(ctx, []PredictionRequest{reqOf(100, 10)})
		require.ErrorIs(t, err, errPredictorShuttingDown)
	}
	assert.Equal(t, int32(0), calls.Load())
}

func TestCoalescer_StopRejectsPending(t *testing.T) {
	t.Parallel()

	var calls atomic.Int32
	srv := newBulkStrictServer(t, func(w http.ResponseWriter, _ *http.Request) {
		calls.Add(1)
		writeJSON(w, struct{}{})
	})

	cfg := testConfig(srv.URL, srv.URL)
	cfg.CoalesceWindow = 10 * time.Second
	cfg.MaxCoalescedRows = 10
	p, stop := newTestPredictor(t, cfg)

	started := make(chan struct{})
	errCh := make(chan error, 1)
	go func() {
		close(started)
		_, err := p.PredictBulkStrict(t.Context(), []PredictionRequest{reqOf(100, 10)})
		errCh <- err
	}()

	<-started
	stop(t.Context())

	select {
	case err := <-errCh:
		require.ErrorIs(t, err, errPredictorShuttingDown)
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for pending submission to fail on Stop")
	}
	assert.Equal(t, int32(0), calls.Load())
}

func TestCoalescer_StopUnblocksWaiter(t *testing.T) {
	t.Parallel()

	entered := make(chan struct{}, 2)
	release := make(chan struct{})
	handlerDone := make(chan struct{}, 2)
	var calls atomic.Int32

	srv := newBulkStrictServer(t, echoBulkStrict(0, func(_ []PredictionRequest) {
		calls.Add(1)
		defer func() { handlerDone <- struct{}{} }()
		entered <- struct{}{}
		<-release
	}))

	cfg := testConfig(srv.URL, srv.URL)
	cfg.CoalesceWindow = 10 * time.Second
	cfg.MaxCoalescedRows = 1
	cfg.MaxConcurrentDispatches = 1
	p, stop := newTestPredictor(t, cfg)

	firstDone := make(chan error, 1)
	go func() {
		_, err := p.PredictBulkStrict(t.Context(), []PredictionRequest{reqOf(100, 10)})
		firstDone <- err
	}()

	select {
	case <-entered:
	case <-time.After(5 * time.Second):
		close(release)
		t.Fatal("timed out waiting for first dispatch to occupy semaphore")
	}

	secondStarted := make(chan struct{})
	secondDone := make(chan error, 1)
	go func() {
		close(secondStarted)
		_, err := p.PredictBulkStrict(t.Context(), []PredictionRequest{reqOf(200, 20)})
		secondDone <- err
	}()

	<-secondStarted
	stop(t.Context())

	select {
	case err := <-secondDone:
		require.ErrorIs(t, err, errPredictorShuttingDown)
	case <-time.After(5 * time.Second):
		close(release)
		t.Fatal("timed out waiting for semaphore waiter to fail on Stop")
	}

	close(release)
	select {
	case <-firstDone:
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for first caller to return")
	}
	select {
	case <-handlerDone:
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for in-flight handler to exit")
	}
	assert.Equal(t, int32(1), calls.Load())
}
