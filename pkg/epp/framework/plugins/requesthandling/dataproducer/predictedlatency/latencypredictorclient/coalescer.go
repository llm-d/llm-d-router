/*
Copyright 2025 The llm-d Authors.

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
	"errors"
	"fmt"
	"io"
	"net/http"
	"slices"
	"time"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
)

// ErrResponseLengthMismatch indicates that the prediction server returned a
// different number of predictions than requested.
var ErrResponseLengthMismatch = errors.New("bulk prediction count does not match request count")

var errPredictorShuttingDown = errors.New("predictor shutting down")

// batchSubmission represents a single caller's request to PredictBulkStrict
// waiting to be coalesced with other concurrent callers.
type batchSubmission struct {
	requests []PredictionRequest
	resultCh chan batchResult
	done     <-chan struct{}
}

// batchResult carries the response (or error) back to the caller.
type batchResult struct {
	response *BulkPredictionResponse
	err      error
}

// coalesceDispatcher is a background goroutine that accumulates PredictBulkStrict
// submissions and dispatches them as a single mega-batch HTTP call once either:
//   - the coalesce window expires (e.g. 5ms since first queued item), or
//   - the accumulated row count reaches MaxCoalescedRows (if > 0).
//
// Batches are dispatched asynchronously (in a goroutine) so the dispatcher
// never blocks waiting for an HTTP response. Concurrency is capped by
// MaxConcurrentDispatches via a semaphore.
func (p *Predictor) coalesceDispatcher(stopCtx context.Context) {
	defer p.wg.Done()
	defer p.stopCancel()

	var pending []*batchSubmission
	var totalRows int
	var timerCh <-chan time.Time
	var timer *time.Timer

	rejectPending := func() {
		if timer != nil {
			timer.Stop()
		}
		for _, sub := range pending {
			sub.resultCh <- batchResult{err: errPredictorShuttingDown}
		}
		for {
			select {
			case sub := <-p.coalesceCh:
				sub.resultCh <- batchResult{err: errPredictorShuttingDown}
			default:
				return
			}
		}
	}

	dispatch := func() {
		if len(pending) == 0 {
			return
		}
		batch := pending
		pending = nil
		totalRows = 0

		// Acquire semaphore slot inside a goroutine so the dispatcher is never
		// blocked and can keep accumulating new submissions while HTTP calls are
		// in flight. Adding to wg here is safe because coalesceDispatcher holds
		// a wg count until it returns.
		p.wg.Add(1)
		go func() {
			defer p.wg.Done()
			select {
			case <-p.done:
				for _, sub := range batch {
					sub.resultCh <- batchResult{err: errPredictorShuttingDown}
				}
				return
			default:
			}
			select {
			case <-p.dispatchSem:
			case <-p.done:
				for _, sub := range batch {
					sub.resultCh <- batchResult{err: errPredictorShuttingDown}
				}
				return
			}
			defer func() { p.dispatchSem <- struct{}{} }()
			select {
			case <-p.done:
				for _, sub := range batch {
					sub.resultCh <- batchResult{err: errPredictorShuttingDown}
				}
				return
			default:
			}
			p.dispatchBatch(stopCtx, batch)
		}()
	}

	for {
		select {
		case <-p.done:
			rejectPending()
			return
		default:
		}

		select {
		case sub := <-p.coalesceCh:
			pending = append(pending, sub)
			totalRows += len(sub.requests)

			// Start the coalesce window timer on the first submission
			if timer == nil {
				timer = time.NewTimer(p.config.CoalesceWindow)
				timerCh = timer.C
			}

			// Early dispatch if row cap is set and reached
			if p.config.MaxCoalescedRows > 0 && totalRows >= p.config.MaxCoalescedRows {
				timer.Stop()
				timer = nil
				timerCh = nil
				dispatch()
			}

		case <-timerCh:
			// Coalesce window expired — dispatch whatever we have
			timer = nil
			timerCh = nil
			dispatch()

		case <-p.done:
			rejectPending()
			return
		}
	}
}

// dispatchBatch merges all pending submissions into one HTTP call, then fans
// the results back to each individual caller.
func (p *Predictor) dispatchBatch(stopCtx context.Context, submissions []*batchSubmission) {
	// Callers can time out while the batch waits for a dispatch slot.
	submissions = slices.DeleteFunc(submissions, func(sub *batchSubmission) bool {
		select {
		case <-sub.done:
			return true
		default:
			return false
		}
	})
	if len(submissions) == 0 {
		return
	}

	// Merge all requests and track each caller's slice boundaries
	var totalReqs int
	for _, sub := range submissions {
		totalReqs += len(sub.requests)
	}
	allRequests := make([]PredictionRequest, 0, totalReqs)
	offsets := make([]int, len(submissions))
	counts := make([]int, len(submissions))

	offset := 0
	for i, sub := range submissions {
		offsets[i] = offset
		counts[i] = len(sub.requests)
		allRequests = append(allRequests, sub.requests...)
		offset += len(sub.requests)
	}

	p.logger.V(logutil.DEBUG).Info("Dispatching coalesced batch",
		"callers", len(submissions),
		"total_items", len(allRequests))

	// Make one HTTP call with the mega-batch
	ctx, cancel := context.WithTimeout(stopCtx, p.config.HTTPTimeout)
	defer cancel()

	resp, err := p.doPredictBulkStrictHTTP(ctx, allRequests)
	if err != nil && stopCtx.Err() != nil {
		err = errPredictorShuttingDown
	}

	// Fan out results to each caller
	for i, sub := range submissions {
		if err != nil {
			sub.resultCh <- batchResult{err: err}
			continue
		}

		start := offsets[i]
		end := start + counts[i]

		// Guard against response length mismatch
		if end > len(resp.Predictions) {
			sub.resultCh <- batchResult{err: fmt.Errorf(
				"coalesced response too short: expected items [%d:%d] but got %d predictions",
				start, end, len(resp.Predictions))}
			continue
		}

		// Slice out this caller's portion of the response
		callerPredictions := make([]PredictionResponse, counts[i])
		copy(callerPredictions, resp.Predictions[start:end])

		sub.resultCh <- batchResult{
			response: &BulkPredictionResponse{
				Predictions:           callerPredictions,
				TotalRequests:         counts[i],
				SuccessfulPredictions: counts[i],
				FailedPredictions:     0,
				ProcessingTimeMs:      resp.ProcessingTimeMs,
			},
		}
	}
}

// doPredictBulkStrictHTTP performs the raw HTTP call for a strict bulk prediction.
// This is the internal method used by both the direct and coalesced paths.
func (p *Predictor) doPredictBulkStrictHTTP(ctx context.Context, requests []PredictionRequest) (*BulkPredictionResponse, error) {
	payload := BulkPredictionRequest{Requests: requests}
	data, err := json.Marshal(payload)
	if err != nil {
		return nil, fmt.Errorf("failed to marshal bulk prediction request: %w", err)
	}

	predictionURL := p.getRandomPredictionURL()
	url := predictionURL + "/predict/bulk/strict"

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewBuffer(data))
	if err != nil {
		return nil, fmt.Errorf("failed to create bulk prediction request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := p.httpClient.Do(req) //#nosec -- URL is operator-configured in config.PredictionURLs
	if err != nil {
		return nil, fmt.Errorf("failed to call bulk prediction endpoint %s: %w", url, err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		return nil, fmt.Errorf("bulk prediction server returned non-200 status: %d %s, body: %s",
			resp.StatusCode, resp.Status, string(body))
	}

	var bulkResp BulkPredictionResponse
	if err := json.NewDecoder(resp.Body).Decode(&bulkResp); err != nil {
		return nil, fmt.Errorf("failed to decode bulk prediction response: %w", err)
	}
	if len(bulkResp.Predictions) != len(requests) {
		return nil, fmt.Errorf("%w: got %d predictions for %d requests",
			ErrResponseLengthMismatch, len(bulkResp.Predictions), len(requests))
	}

	return &bulkResp, nil
}

// submitCoalesced sends a set of prediction requests through the coalescer
// and blocks until the coalesced result is available.
func (p *Predictor) submitCoalesced(ctx context.Context, requests []PredictionRequest) (*BulkPredictionResponse, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	select {
	case <-p.done:
		return nil, errPredictorShuttingDown
	default:
	}

	done := ctx.Done()
	sub := &batchSubmission{
		done:     done,
		requests: requests,
		resultCh: make(chan batchResult, 1),
	}

	select {
	case p.coalesceCh <- sub:
	case <-done:
		return nil, ctx.Err()
	case <-p.done:
		return nil, errPredictorShuttingDown
	}

	select {
	case result := <-sub.resultCh:
		return result.response, result.err
	case <-done:
		return nil, ctx.Err()
	case <-p.done:
		select {
		case result := <-sub.resultCh:
			return result.response, result.err
		default:
			return nil, errPredictorShuttingDown
		}
	}
}
