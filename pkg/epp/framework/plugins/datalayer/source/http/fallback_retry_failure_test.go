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

package http

import (
	"context"
	"errors"
	"io"
	"net/http"
	"net/url"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
)

// scriptedClient answers a filtered request with filtered and an unfiltered one with
// unfilteredErr, or with unfiltered.
type scriptedClient struct {
	filtered      map[string]int
	filteredErr   error
	unfiltered    map[string]int
	unfilteredErr error
	// cancelPoll, when set, cancels the poll context as the unfiltered request arrives.
	cancelPoll context.CancelFunc
	// blockUnfiltered holds the unfiltered request until the poll context ends.
	blockUnfiltered bool
}

func (c scriptedClient) Get(ctx context.Context, target *url.URL, _ Addressable, _ func(io.Reader) (any, error)) (any, error) {
	if len(target.Query()["name[]"]) > 0 {
		if c.filteredErr != nil {
			return nil, c.filteredErr
		}
		return c.filtered, nil
	}
	if c.blockUnfiltered {
		<-ctx.Done()
		return nil, ctx.Err()
	}
	if c.cancelPoll != nil {
		c.cancelPoll()
		return nil, context.Cause(ctx)
	}
	if c.unfilteredErr != nil {
		return nil, c.unfilteredErr
	}
	return c.unfiltered, nil
}

// requiredOf counts the families of required a payload holds.
func requiredOf(required ...string) func(*fwkdl.EndpointMetadata, any) (int, bool) {
	return func(_ *fwkdl.EndpointMetadata, v any) (int, bool) {
		m, _ := v.(map[string]int)
		found := 0
		for _, name := range required {
			if _, ok := m[name]; ok {
				found++
			}
		}
		return found, len(m) > 0 && found == len(required)
	}
}

// The unfiltered retry replaces a filtered answer and is memoized when it holds at least as
// many required families, and a failed retry keeps the filtered answer only when it holds at least one of them.
func TestFilterFallbackRetryFailure(t *testing.T) {
	boom := errors.New("500")
	full := map[string]int{"need": 1, "also": 1, "other": 1}
	tests := []struct {
		name       string
		filtered   map[string]int
		unfiltered map[string]int
		retryErr   error
		cancel     bool // the poll context is cancelled while the retry is in flight
		want       map[string]int
		wantErr    error
		wantMemo   bool
	}{
		{name: "partial_answer_kept_when_retry_fails", filtered: map[string]int{"need": 1}, retryErr: boom, want: map[string]int{"need": 1}},
		{name: "empty_answer_errors_when_retry_fails", filtered: map[string]int{}, retryErr: boom, wantErr: boom, wantMemo: true},
		{name: "unrelated_answer_errors_when_retry_fails", filtered: map[string]int{"other_histogram": 1}, retryErr: boom, wantErr: boom, wantMemo: true},
		{name: "cancelled_poll_errors_despite_partial_answer", filtered: map[string]int{"need": 1}, cancel: true, wantErr: context.Canceled, wantMemo: true},
		// An empty filtered answer is a definitive probe verdict, whatever happens to the retry.
		{name: "cancelled_poll_after_empty_answer_errors_and_memoizes", filtered: map[string]int{}, cancel: true, wantErr: context.Canceled, wantMemo: true},
		{name: "partial_answer_replaced_when_retry_is_complete", filtered: map[string]int{"need": 1}, unfiltered: full, want: full, wantMemo: true},
		{name: "partial_answer_replaced_when_retry_is_more_complete", filtered: map[string]int{"other": 1}, unfiltered: map[string]int{"need": 1}, want: map[string]int{"need": 1}, wantMemo: true},
		{name: "partial_answer_kept_when_retry_is_empty", filtered: map[string]int{"need": 1}, unfiltered: map[string]int{}, want: map[string]int{"need": 1}},
		{name: "partial_answer_kept_when_retry_is_less_complete", filtered: map[string]int{"need": 1, "other": 1}, unfiltered: map[string]int{"other": 1, "more": 1}, want: map[string]int{"need": 1, "other": 1}},
		{name: "partial_answer_replaced_when_retry_is_equally_incomplete", filtered: map[string]int{"need": 1}, unfiltered: map[string]int{"need": 1, "other": 1}, want: map[string]int{"need": 1, "other": 1}, wantMemo: true},
		{name: "empty_answer_memoized_when_retry_is_empty", filtered: map[string]int{}, unfiltered: map[string]int{}, want: map[string]int{}, wantMemo: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			cl := scriptedClient{filtered: tc.filtered, unfiltered: tc.unfiltered, unfilteredErr: tc.retryErr}
			if tc.cancel {
				cl.cancelPoll = cancel
			}
			ds := newFilterTestDS(cl,
				WithRawQueryProvider(func(*fwkdl.EndpointMetadata) string { return "name%5B%5D=m" }),
				WithRetryUnfilteredOnEmpty(requiredOf("need", "also")),
			)
			ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{MetricsHost: "10.0.0.1:30000"}, fwkdl.NewMetrics())
			got, err := ds.Poll(ctx, ep)
			ds.filterFallbackMu.RLock()
			memoized := len(ds.filterFallbackUntil) > 0
			ds.filterFallbackMu.RUnlock()
			assert.Equal(t, tc.wantMemo, memoized, "fallback memoized")
			if tc.wantErr != nil {
				require.ErrorIs(t, err, tc.wantErr)
				return
			}
			require.NoError(t, err)
			assert.Equal(t, tc.want, got)
		})
	}
}

// With no required families, an endpoint whose filtered and unfiltered answers
// are both empty is scraped unfiltered once per poll after the first.
func TestFilterFallbackMemoizedWhenBothAnswersAreEmpty(t *testing.T) {
	cl := &countedScriptedClient{scriptedClient: scriptedClient{filtered: map[string]int{}, unfiltered: map[string]int{}}}
	ds := newFilterTestDS(cl,
		WithRawQueryProvider(func(*fwkdl.EndpointMetadata) string { return "name%5B%5D=m" }),
		WithRetryUnfilteredOnEmpty(requiredOf()),
	)
	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{MetricsHost: "10.0.0.1:30000"}, fwkdl.NewMetrics())
	for poll, want := range []int{2, 1} {
		_, err := ds.Poll(t.Context(), ep)
		require.NoError(t, err)
		assert.Equal(t, want, cl.take(), "requests on poll %d", poll+1)
	}
}

// countedScriptedClient counts the requests it answers.
type countedScriptedClient struct {
	scriptedClient
	mu sync.Mutex
	n  int
}

func (c *countedScriptedClient) Get(ctx context.Context, target *url.URL, a Addressable, parse func(io.Reader) (any, error)) (any, error) {
	c.mu.Lock()
	c.n++
	c.mu.Unlock()
	return c.scriptedClient.Get(ctx, target, a, parse)
}

func (c *countedScriptedClient) take() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	n := c.n
	c.n = 0
	return n
}

// A rejected query or an incomplete filtered answer settles the probe, so the fallback is
// memoized even when the unfiltered retry fails or runs into the poll deadline.
func TestFilterFallbackMemoizedWhenRetryDoesNotComplete(t *testing.T) {
	boom := errors.New("500")
	rejected := &statusError{code: http.StatusRequestURITooLong}
	tests := []struct {
		name        string
		filtered    map[string]int
		filteredErr error
		retryErr    error
		deadline    bool // the unfiltered retry is held until the poll deadline passes
		wantErr     error
	}{
		{name: "rejected_query_retry_fails", filteredErr: rejected, retryErr: boom, wantErr: boom},
		{name: "rejected_query_retry_hits_deadline", filteredErr: rejected, deadline: true, wantErr: context.DeadlineExceeded},
		{name: "partial_answer_retry_hits_deadline", filtered: map[string]int{"need": 1}, deadline: true, wantErr: context.DeadlineExceeded},
		{name: "empty_answer_retry_hits_deadline", filtered: map[string]int{}, deadline: true, wantErr: context.DeadlineExceeded},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				ctx, cancel := context.WithTimeout(t.Context(), time.Second)
				defer cancel()
				ds := newFilterTestDS(scriptedClient{filtered: tc.filtered, filteredErr: tc.filteredErr, unfilteredErr: tc.retryErr, blockUnfiltered: tc.deadline},
					WithRawQueryProvider(func(*fwkdl.EndpointMetadata) string { return "name%5B%5D=m" }),
					WithRetryUnfilteredOnEmpty(requiredOf("need", "also")),
				)
				ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{MetricsHost: "10.0.0.1:30000"}, fwkdl.NewMetrics())
				_, err := ds.Poll(ctx, ep)
				require.ErrorIs(t, err, tc.wantErr)
				ds.filterFallbackMu.RLock()
				defer ds.filterFallbackMu.RUnlock()
				assert.Len(t, ds.filterFallbackUntil, 1, "fallback memoized")
			})
		})
	}
}
