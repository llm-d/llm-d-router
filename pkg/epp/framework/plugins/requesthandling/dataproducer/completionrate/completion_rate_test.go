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

package completionrate

import (
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

func TestCompletionTracker(t *testing.T) {
	t0 := time.Unix(1_000_000, 0)

	tests := []struct {
		name    string
		records []time.Duration // offsets from t0
		readAt  time.Duration
		want    float64
	}{
		{
			name: "no completions",
			want: 0,
		},
		{
			name:    "enough completions in the short window",
			records: []time.Duration{0, 0, 0, 0, 0},
			want:    5.0 / completionWindowSeconds,
		},
		{
			name:    "completions spread over the short window",
			records: []time.Duration{0, 5 * time.Second, 10 * time.Second, 20 * time.Second, 29 * time.Second},
			readAt:  29 * time.Second,
			want:    5.0 / completionWindowSeconds,
		},
		{
			name:    "few completions use the fallback window",
			records: []time.Duration{0, 0, 0},
			want:    3.0 / completionFallbackWindowSeconds,
		},
		{
			name:    "fallback window includes older completions",
			records: []time.Duration{0, 0, 0, 0, 90 * time.Second},
			readAt:  100 * time.Second,
			want:    5.0 / completionFallbackWindowSeconds,
		},
		{
			name:    "completions older than the fallback window are excluded",
			records: []time.Duration{0, 5 * time.Second},
			readAt:  122 * time.Second,
			want:    1.0 / completionFallbackWindowSeconds,
		},
		{
			name:    "reused bucket starts from zero",
			records: []time.Duration{0, 0, completionFallbackWindowSeconds * time.Second},
			readAt:  completionFallbackWindowSeconds * time.Second,
			want:    1.0 / completionFallbackWindowSeconds,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tr := newCompletionTracker()
			tr.add("ep")
			for _, off := range tt.records {
				tr.record("ep", t0.Add(off))
			}
			require.InDelta(t, tt.want, tr.rate("ep", t0.Add(tt.readAt)), 1e-9)
		})
	}
}

// A completion recorded after a read in the same second shows in the next read,
// and a read in a later second recomputes the rate.
func TestCompletionWindowRateCache(t *testing.T) {
	t0 := time.Unix(1_000_000, 0)
	w := &completionWindow{}
	for range 5 {
		w.record(t0)
	}
	require.InDelta(t, 5.0/completionWindowSeconds, w.rate(t0), 1e-9)

	w.record(t0)
	require.InDelta(t, 6.0/completionWindowSeconds, w.rate(t0), 1e-9,
		"a completion recorded after a read must invalidate the cached rate")

	later := t0.Add(completionWindowSeconds * time.Second)
	require.InDelta(t, 6.0/completionFallbackWindowSeconds, w.rate(later), 1e-9,
		"a read in a later second must not return the earlier second's rate")
}

func TestCompletionTrackerEndpoints(t *testing.T) {
	t0 := time.Unix(1_000_000, 0)
	tr := newCompletionTracker()
	tr.add("a")
	tr.add("b")
	tr.record("a", t0)
	tr.record("a", t0)
	tr.record("b", t0)

	require.InDelta(t, 2.0/completionFallbackWindowSeconds, tr.rate("a", t0), 1e-9)
	require.InDelta(t, 1.0/completionFallbackWindowSeconds, tr.rate("b", t0), 1e-9)
	require.Zero(t, tr.rate("unknown", t0))

	tr.add("a")
	require.InDelta(t, 2.0/completionFallbackWindowSeconds, tr.rate("a", t0), 1e-9, "adding a registered endpoint keeps its window")

	tr.delete("a")
	require.Zero(t, tr.rate("a", t0))
	require.InDelta(t, 1.0/completionFallbackWindowSeconds, tr.rate("b", t0), 1e-9)

	tr.record("a", t0)
	require.Zero(t, tr.rate("a", t0), "a completion after delete does not recreate the window")
	require.NotContains(t, tr.windows, "a")
}

func TestCompletionTrackerConcurrent(t *testing.T) {
	t0 := time.Unix(1_000_000, 0)
	tr := newCompletionTracker()
	tr.add("ep")

	const workers, perWorker = 8, 100
	var wg sync.WaitGroup
	for range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range perWorker {
				tr.record("ep", t0)
				_ = tr.rate("ep", t0)
			}
		}()
	}
	wg.Wait()

	require.InDelta(t, float64(workers*perWorker)/completionWindowSeconds, tr.rate("ep", t0), 1e-9)
}
