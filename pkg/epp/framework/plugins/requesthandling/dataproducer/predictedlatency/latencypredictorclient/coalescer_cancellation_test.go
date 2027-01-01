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
	"slices"
	"testing"
	"testing/synctest"
	"time"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/require"
)

// Echo each input length as TTFT so the caller can check its slice of the response.
type predictionRecorder struct {
	batches [][]int
	release <-chan struct{}
}

func (r *predictionRecorder) RoundTrip(req *http.Request) (*http.Response, error) {
	if req.Method == http.MethodGet {
		return &http.Response{StatusCode: http.StatusOK, Body: http.NoBody}, nil
	}
	defer req.Body.Close()
	var batch BulkPredictionRequest
	if err := json.NewDecoder(req.Body).Decode(&batch); err != nil {
		return nil, err
	}
	var lengths []int
	var response BulkPredictionResponse
	for _, row := range batch.Requests {
		lengths = append(lengths, row.InputTokenLength)
		response.Predictions = append(response.Predictions, PredictionResponse{TTFT: float64(row.InputTokenLength)})
	}
	r.batches = append(r.batches, lengths)
	if r.release != nil && lengths[0] == 1 {
		<-r.release
	}
	data, err := json.Marshal(response)
	if err != nil {
		return nil, err
	}
	return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(bytes.NewReader(data))}, nil
}

func submitPrediction(ctx context.Context, p *Predictor, lengths ...int) <-chan batchResult {
	result := make(chan batchResult, 1)
	go func() {
		rows := make([]PredictionRequest, len(lengths))
		for i, n := range lengths {
			rows[i] = PredictionRequest{InputTokenLength: n}
		}
		resp, err := p.PredictBulkStrict(ctx, rows)
		result <- batchResult{response: resp, err: err}
	}()
	synctest.Wait()
	return result
}

func TestCoalescedDeadlineWhileWaitingForDispatch(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		cfg := DefaultConfig()
		cfg.MaxConcurrentDispatches = 1
		cfg.MaxCoalescedRows = 1
		p := New(cfg, logr.Discard())
		defer p.Stop(t.Context())
		release := make(chan struct{})
		recorder := &predictionRecorder{release: release}
		p.httpClient.Transport = recorder

		first := submitPrediction(context.Background(), p, 1)
		ctx, cancel := context.WithTimeout(t.Context(), time.Second)
		defer cancel()
		expired := submitPrediction(ctx, p, 11)
		require.ErrorIs(t, (<-expired).err, context.DeadlineExceeded)
		close(release)
		require.NoError(t, (<-first).err)
		synctest.Wait()
		require.Equal(t, [][]int{{1}}, recorder.batches)

		live := <-submitPrediction(t.Context(), p, 22)
		require.NoError(t, live.err)
		require.Equal(t, [][]int{{1}, {22}}, recorder.batches)
	})
}

func TestCoalescedCancellationPreservesLivePredictions(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		p := New(DefaultConfig(), logr.Discard())
		defer p.Stop(t.Context())
		release := make(chan struct{})
		recorder := &predictionRecorder{release: release}
		p.httpClient.Transport = recorder

		ctx, cancel := context.WithCancel(t.Context())
		first := submitPrediction(t.Context(), p, 11, 12)
		middle := submitPrediction(ctx, p, 21, 22, 23)
		last := submitPrediction(t.Context(), p, 31)
		cancel()
		require.ErrorIs(t, (<-middle).err, context.Canceled)
		a, c := <-first, <-last
		require.NoError(t, a.err)
		require.NoError(t, c.err)
		require.Equal(t, [][]int{{11, 12, 31}}, recorder.batches)
		require.Len(t, a.response.Predictions, 2)
		require.Equal(t, 11.0, a.response.Predictions[0].TTFT)
		require.Equal(t, 12.0, a.response.Predictions[1].TTFT)
		require.Len(t, c.response.Predictions, 1)
		require.Equal(t, 31.0, c.response.Predictions[0].TTFT)
	})
}

// The server rejects a batch over its limit, which would fail every caller in it.
func TestCoalescedBatchWithinServerLimit(t *testing.T) {
	tests := []struct {
		name    string
		callers []int
		batches []int
	}{
		{name: "at_the_limit", callers: []int{serverMaxBulkSize - 1, 1}, batches: []int{serverMaxBulkSize}},
		{name: "over_the_limit", callers: []int{serverMaxBulkSize - 1, 2, 3}, batches: []int{serverMaxBulkSize - 1, 5}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				cfg := DefaultConfig()
				cfg.MaxConcurrentDispatches = 1
				p := New(cfg, logr.Discard())
				defer p.Stop(t.Context())
				recorder := &predictionRecorder{}
				p.httpClient.Transport = recorder

				results := make([]<-chan batchResult, 0, len(tt.callers))
				for _, rows := range tt.callers {
					results = append(results, submitPrediction(t.Context(), p, slices.Repeat([]int{rows}, rows)...))
				}
				for i, rows := range tt.callers {
					got := <-results[i]
					require.NoError(t, got.err)
					require.Len(t, got.response.Predictions, rows)
					require.Equal(t, float64(rows), got.response.Predictions[0].TTFT)
				}
				batches := make([]int, 0, len(recorder.batches))
				for _, batch := range recorder.batches {
					batches = append(batches, len(batch))
				}
				require.Equal(t, tt.batches, batches)
			})
		})
	}
}
