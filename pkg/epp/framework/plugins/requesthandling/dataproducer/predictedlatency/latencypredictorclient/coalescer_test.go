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
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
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

func newTestPredictor(t *testing.T, cfg *Config) *Predictor {
	t.Helper()
	p := New(cfg, logr.Discard())
	t.Cleanup(func() { p.Stop(context.Background()) })
	return p
}

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

// newBubblePredictor swaps in an in-memory RoundTripper for synctest bubbles
// where real sockets cannot be used. Callers must defer p.Stop before returning.
func newBubblePredictor(cfg *Config, rt http.RoundTripper) *Predictor {
	p := New(cfg, logr.Discard())
	p.httpClient.Transport = rt
	return p
}

func jsonResponse(status int, v any) *http.Response {
	data, _ := json.Marshal(v)
	return &http.Response{
		StatusCode: status,
		Status:     http.StatusText(status),
		Header:     http.Header{"Content-Type": []string{"application/json"}},
		Body:       io.NopCloser(bytes.NewReader(data)),
	}
}

func echoRoundTrip(processingMs float64, onBatch func(*http.Request, []PredictionRequest) error) roundTripFunc {
	return func(r *http.Request) (*http.Response, error) {
		if r.URL.Path != "/predict/bulk/strict" {
			return jsonResponse(http.StatusOK, struct{}{}), nil
		}
		var req BulkPredictionRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			return jsonResponse(http.StatusBadRequest, struct{}{}), nil
		}
		if onBatch != nil {
			if err := onBatch(r, req.Requests); err != nil {
				return nil, err
			}
		}
		return jsonResponse(http.StatusOK, BulkPredictionResponse{
			Predictions:           echoPredictions(req.Requests),
			TotalRequests:         len(req.Requests),
			SuccessfulPredictions: len(req.Requests),
			ProcessingTimeMs:      processingMs,
		}), nil
	}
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

	p := newTestPredictor(t, testConfig(srv.URL, srv.URL))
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
		name          string
		status        int
		body          string
		wantErrIs     error
		wantSyntaxErr bool
	}{
		{
			name:   "non_200_status",
			status: http.StatusInternalServerError,
			// Valid JSON body ensures the status-code check itself is what fails.
			body: `{"predictions":[{"ttft_ms":10,"tpot_ms":1},{"ttft_ms":20,"tpot_ms":2}],"total_requests":2,"successful_predictions":2}`,
		},
		{
			name:          "invalid_json",
			status:        http.StatusOK,
			body:          "{not-json",
			wantSyntaxErr: true,
		},
		{
			name:      "response_too_few",
			status:    http.StatusOK,
			body:      `{"predictions":[{"ttft_ms":10,"tpot_ms":1}],"total_requests":2,"successful_predictions":1}`,
			wantErrIs: ErrResponseLengthMismatch,
		},
		{
			name:      "response_too_many",
			status:    http.StatusOK,
			body:      `{"predictions":[{"ttft_ms":10,"tpot_ms":1},{"ttft_ms":20,"tpot_ms":2},{"ttft_ms":30,"tpot_ms":3}],"total_requests":2,"successful_predictions":3}`,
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

			p := newTestPredictor(t, testConfig(srv.URL, srv.URL))
			_, err := p.PredictBulkStrict(t.Context(), []PredictionRequest{reqOf(100, 10), reqOf(200, 20)})
			require.Error(t, err)
			if tt.wantErrIs != nil {
				require.ErrorIs(t, err, tt.wantErrIs)
			}
			if tt.wantSyntaxErr {
				var syntaxErr *json.SyntaxError
				require.ErrorAs(t, err, &syntaxErr)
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
	p := newTestPredictor(t, cfg)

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
	p := newTestPredictor(t, cfg)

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

	synctest.Test(t, func(t *testing.T) {
		var (
			mu         sync.Mutex
			batchSizes []int
		)
		cfg := testConfig("http://predictor.local", "http://predictor.local")
		cfg.CoalesceWindow = 50 * time.Millisecond
		p := newBubblePredictor(cfg, echoRoundTrip(3.5, func(_ *http.Request, reqs []PredictionRequest) error {
			mu.Lock()
			batchSizes = append(batchSizes, len(reqs))
			mu.Unlock()
			return nil
		}))
		defer p.Stop(context.Background())

		callerReqs := [][]PredictionRequest{
			{reqOf(110, 1)},
			{reqOf(210, 2), reqOf(220, 3)},
			{reqOf(310, 4), reqOf(320, 5), reqOf(330, 6)},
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

		synctest.Wait()
		mu.Lock()
		assert.Empty(t, batchSizes)
		mu.Unlock()

		time.Sleep(cfg.CoalesceWindow)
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
	})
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
			// Valid 4-item JSON body ensures status check itself triggers error fan-out.
			body: `{"predictions":[{"ttft_ms":1,"tpot_ms":1},{"ttft_ms":2,"tpot_ms":2},{"ttft_ms":3,"tpot_ms":3},{"ttft_ms":4,"tpot_ms":4}],"total_requests":4,"successful_predictions":4}`,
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
			p := newTestPredictor(t, cfg)

			ctx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
			defer cancel()

			errs := make([]error, 2)
			var wg sync.WaitGroup
			for i := range errs {
				wg.Go(func() {
					_, errs[i] = p.PredictBulkStrict(ctx, []PredictionRequest{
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

	synctest.Test(t, func(t *testing.T) {
		const (
			maxConcurrent = 2
			totalCallers  = 4
		)

		var inFlight, maxInFlight, totalCalls atomic.Int32
		release := make(chan struct{})
		var releaseOnce sync.Once
		unblock := func() { releaseOnce.Do(func() { close(release) }) }
		defer unblock()

		cfg := testConfig("http://predictor.local", "http://predictor.local")
		cfg.CoalesceWindow = 10 * time.Second
		cfg.MaxCoalescedRows = 1
		cfg.MaxConcurrentDispatches = maxConcurrent

		p := newBubblePredictor(cfg, echoRoundTrip(0, func(r *http.Request, _ []PredictionRequest) error {
			cur := inFlight.Add(1)
			for prev := maxInFlight.Load(); cur > prev; prev = maxInFlight.Load() {
				if maxInFlight.CompareAndSwap(prev, cur) {
					break
				}
			}
			totalCalls.Add(1)
			defer inFlight.Add(-1)
			select {
			case <-release:
				return nil
			case <-r.Context().Done():
				return r.Context().Err()
			}
		}))
		defer p.Stop(context.Background())

		errs := make([]error, totalCallers)
		var wg sync.WaitGroup
		for i := range totalCallers {
			wg.Go(func() {
				_, errs[i] = p.PredictBulkStrict(t.Context(), []PredictionRequest{reqOf(50+i, 5)})
			})
		}

		synctest.Wait()
		assert.Equal(t, int32(maxConcurrent), inFlight.Load())
		assert.Equal(t, int32(maxConcurrent), maxInFlight.Load())

		unblock()
		wg.Wait()

		for _, err := range errs {
			require.NoError(t, err)
		}
		assert.Equal(t, int32(totalCallers), totalCalls.Load())
		assert.Equal(t, int32(maxConcurrent), maxInFlight.Load())
	})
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
	p := newTestPredictor(t, cfg)

	ctx, cancel := context.WithTimeout(t.Context(), 25*time.Millisecond)
	defer cancel()

	_, err := p.PredictBulkStrict(ctx, []PredictionRequest{reqOf(100, 10)})
	require.ErrorIs(t, err, context.DeadlineExceeded)
	assert.Equal(t, int32(0), calls.Load())
}

func TestCoalescer_AlreadyCancelledSkipsHTTP(t *testing.T) {
	t.Parallel()

	var calls atomic.Int32
	srv := newBulkStrictServer(t, func(w http.ResponseWriter, _ *http.Request) {
		calls.Add(1)
		writeJSON(w, struct{}{})
	})

	cfg := testConfig(srv.URL, srv.URL)
	cfg.CoalesceWindow = time.Millisecond
	cfg.MaxCoalescedRows = 1
	p := newTestPredictor(t, cfg)

	ctx, cancel := context.WithCancel(t.Context())
	cancel()

	for range 20 {
		_, err := p.PredictBulkStrict(ctx, []PredictionRequest{reqOf(100, 10)})
		require.ErrorIs(t, err, context.Canceled)
	}
	assert.Empty(t, p.coalesceCh)
	assert.Equal(t, int32(0), calls.Load())
}

func TestCoalescer_MixedCancelAndConsecutiveBatches(t *testing.T) {
	t.Parallel()

	synctest.Test(t, func(t *testing.T) {
		var (
			mu         sync.Mutex
			batchSizes []int
		)
		cfg := testConfig("http://predictor.local", "http://predictor.local")
		cfg.CoalesceWindow = 50 * time.Millisecond
		cfg.MaxCoalescedRows = 2
		p := newBubblePredictor(cfg, echoRoundTrip(1.0, func(_ *http.Request, reqs []PredictionRequest) error {
			mu.Lock()
			batchSizes = append(batchSizes, len(reqs))
			mu.Unlock()
			return nil
		}))
		defer p.Stop(context.Background())

		ctxA, cancelA := context.WithCancel(t.Context())
		errA := make(chan error, 1)
		go func() {
			_, err := p.PredictBulkStrict(ctxA, []PredictionRequest{reqOf(111, 1)})
			errA <- err
		}()

		synctest.Wait()
		cancelA()
		require.ErrorIs(t, <-errA, context.Canceled)

		// Second caller hits MaxCoalescedRows=2 and still succeeds even though caller A left.
		respB, err := p.PredictBulkStrict(t.Context(), []PredictionRequest{reqOf(222, 2)})
		require.NoError(t, err)
		require.Len(t, respB.Predictions, 1)
		assert.Equal(t, 222.0, respB.Predictions[0].TTFT)

		// Subsequent batch on the same Predictor dispatches cleanly on window expiry.
		var (
			respC *BulkPredictionResponse
			errC  error
			wg    sync.WaitGroup
		)
		wg.Go(func() {
			respC, errC = p.PredictBulkStrict(t.Context(), []PredictionRequest{reqOf(333, 3)})
		})
		synctest.Wait()
		time.Sleep(cfg.CoalesceWindow)
		wg.Wait()

		require.NoError(t, errC)
		require.Len(t, respC.Predictions, 1)
		assert.Equal(t, 333.0, respC.Predictions[0].TTFT)

		mu.Lock()
		assert.Equal(t, []int{2, 1}, batchSizes)
		mu.Unlock()
	})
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
	p := newTestPredictor(t, cfg)

	p.Stop(t.Context())

	ctx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
	defer cancel()

	for range 20 {
		_, err := p.PredictBulkStrict(ctx, []PredictionRequest{reqOf(100, 10)})
		require.ErrorIs(t, err, errPredictorShuttingDown)
	}
	assert.Empty(t, p.coalesceCh)
	assert.Equal(t, int32(0), calls.Load())
}

func TestCoalescer_StopRejectsPending(t *testing.T) {
	t.Parallel()

	synctest.Test(t, func(t *testing.T) {
		var calls atomic.Int32
		cfg := testConfig("http://predictor.local", "http://predictor.local")
		cfg.CoalesceWindow = 10 * time.Second
		cfg.MaxCoalescedRows = 10
		p := newBubblePredictor(cfg, echoRoundTrip(0, func(_ *http.Request, _ []PredictionRequest) error {
			calls.Add(1)
			return nil
		}))
		defer p.Stop(context.Background())

		errCh := make(chan error, 1)
		go func() {
			_, err := p.PredictBulkStrict(t.Context(), []PredictionRequest{reqOf(100, 10)})
			errCh <- err
		}()

		synctest.Wait()
		p.Stop(t.Context())

		require.ErrorIs(t, <-errCh, errPredictorShuttingDown)
		assert.Equal(t, int32(0), calls.Load())
	})
}

func TestCoalescer_StopUnblocksWaiter(t *testing.T) {
	t.Parallel()

	synctest.Test(t, func(t *testing.T) {
		var calls atomic.Int32
		var ctxCancelled, rtDone atomic.Bool
		release := make(chan struct{})
		var releaseOnce sync.Once
		unblock := func() { releaseOnce.Do(func() { close(release) }) }

		cfg := testConfig("http://predictor.local", "http://predictor.local")
		cfg.CoalesceWindow = 10 * time.Second
		cfg.MaxCoalescedRows = 1
		cfg.MaxConcurrentDispatches = 1

		p := newBubblePredictor(cfg, echoRoundTrip(0, func(r *http.Request, _ []PredictionRequest) error {
			calls.Add(1)
			select {
			case <-r.Context().Done():
				ctxCancelled.Store(true)
			case <-release:
				return nil
			}
			<-release
			rtDone.Store(true)
			return r.Context().Err()
		}))
		defer p.Stop(context.Background())
		defer unblock()

		firstErr := make(chan error, 1)
		go func() {
			_, err := p.PredictBulkStrict(t.Context(), []PredictionRequest{reqOf(100, 10)})
			firstErr <- err
		}()

		// Caller 1 is now parked inside the in-flight HTTP call holding the only semaphore slot.
		synctest.Wait()
		assert.Equal(t, int32(1), calls.Load())

		secondErr := make(chan error, 1)
		go func() {
			_, err := p.PredictBulkStrict(t.Context(), []PredictionRequest{reqOf(200, 20)})
			secondErr <- err
		}()

		// Caller 2's dispatch goroutine is now parked waiting on dispatchSem.
		synctest.Wait()

		// Stop cancels the in-flight dispatch, rejects the waiter, and joins all goroutines.
		stopDone := make(chan struct{})
		go func() {
			p.Stop(t.Context())
			close(stopDone)
		}()
		synctest.Wait()

		require.True(t, ctxCancelled.Load())
		require.ErrorIs(t, <-secondErr, errPredictorShuttingDown)
		select {
		case <-stopDone:
			t.Fatal("Stop returned before in-flight dispatch finished")
		default:
		}

		unblock()
		<-stopDone

		assert.True(t, rtDone.Load())
		assert.Len(t, p.dispatchSem, 1)
		require.ErrorIs(t, <-firstErr, errPredictorShuttingDown)
		assert.Equal(t, int32(1), calls.Load())
	})
}
