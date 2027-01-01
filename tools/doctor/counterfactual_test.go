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

package main

import (
	"bytes"
	"math"
	"math/rand/v2"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/picker/maxscore"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling/capture"
)

var (
	prefixScorer = capture.Scorer{Name: "prefix/prefix-cache-scorer", Weight: 1}
	queueScorer  = capture.Scorer{Name: "queue/queue-scorer", Weight: 1}
	twoScorers   = []capture.Scorer{prefixScorer, queueScorer}
)

// scored builds the i-th decision of a trace, picked by the max-score picker
// from candidates e1, e2, ... with the given scores.
func scored(i int, pick string, scorers []capture.Scorer, scores ...[]float64) capture.Record {
	r := record(i, pick, nil, 1)
	r.Scorers = scorers
	r.Picker = maxscore.MaxScorePickerType
	for c, s := range scores {
		r.Candidates = append(r.Candidates, "e"+strconv.Itoa(c+1))
		r.Scores = append(r.Scores, s)
	}
	return r
}

func replay(t *testing.T, r capture.Record) decision {
	t.Helper()
	d, tied, skip := newDecision(&r)
	require.Empty(t, skip)
	require.False(t, tied)
	return d
}

func TestCounterfactualFlips(t *testing.T) {
	for name, tc := range map[string]struct {
		scores        [][]float64 // the pick, e1, first
		prefix, queue [len(factors) + 1]int
	}{
		// Without prefix e1 loses its lead of 0.75, and so does queue alone.
		"below_a_threshold": {
			scores: [][]float64{{1, 0}, {0, 0.25}},
			prefix: [...]int{1, 0, 0, 0}, queue: [...]int{0, 0, 0, 1},
		},
		"tie_at_double_weight": {
			scores: [][]float64{{1, 0}, {0, 0.5}},
			prefix: [...]int{1, 1, 0, 0}, queue: [...]int{0, 0, 1, 1},
		},
		// The span of prefix starts at -1.1e-15 here, although 0x leaves a tie.
		"tie_without_the_scorer": {
			scores: [][]float64{{0.3, 1}, {0.2, 1}},
			prefix: [...]int{1, 0, 0, 0}, queue: [...]int{0, 0, 0, 1},
		},
	} {
		t.Run(name, func(t *testing.T) {
			d := replay(t, scored(0, "e1", twoScorers, tc.scores...))
			var prefix, queue scorerReport
			prefix.add(d, 0)
			queue.add(d, 1)
			require.Equal(t, tc.prefix, prefix.flips)
			require.Equal(t, tc.queue, queue.flips)
		})
	}
}

func TestCounterfactualSpan(t *testing.T) {
	// e1 leads e2 by 0.75: it loses the lead below 0.25x prefix or above 4x
	// queue. e3 has e1's queue score, so queue never decides between them.
	d := replay(t, scored(0, "e1", twoScorers, []float64{1, 0}, []float64{0, 0.25}, []float64{0.5, 0}))
	lo, hi := d.span(0)
	require.Equal(t, []float64{0.25, math.Inf(1)}, []float64{lo, hi})
	lo, hi = d.span(1)
	require.Equal(t, []float64{math.Inf(-1), 4}, []float64{lo, hi})
}

func TestCounterfactualClampsScores(t *testing.T) {
	// The scheduler adds e2's queue score as 1, so e1 leads 1.5 to 1.
	d := replay(t, scored(0, "e1", twoScorers, []float64{1, 0.5}, []float64{-2, 1.5}))
	require.Equal(t, []float64{1.5, 1}, d.sums)
}

func TestCounterfactualTiedPick(t *testing.T) {
	r := scored(0, "e1", twoScorers, []float64{1, 0}, []float64{0, 1})
	_, tied, skip := newDecision(&r)
	require.Empty(t, skip)
	require.True(t, tied)
}

func TestCounterfactualSkips(t *testing.T) {
	failed := scored(0, "", twoScorers, []float64{1, 0}, []float64{0, 1})
	random := scored(0, "e1", twoScorers, []float64{1, 0}, []float64{0, 0.5})
	random.Picker = "random-picker"
	notPerCandidate := scored(0, "e1", twoScorers, []float64{1, 0}, []float64{0, 0.5})
	notPerCandidate.Scores = notPerCandidate.Scores[:1]
	notPerScorer := scored(0, "e1", twoScorers, []float64{1, 0}, []float64{0})

	for name, tc := range map[string]struct {
		record capture.Record
		reason string
	}{
		"failed":                   {failed, "failed"},
		"without_scores":           {record(0, "e1", both, 1), "without scores"},
		"other_picker":             {random, `with picker "random-picker"`},
		"one_candidate":            {scored(0, "e1", twoScorers, []float64{1, 0}), "with one candidate"},
		"scores_not_per_candidate": {notPerCandidate, "malformed"},
		"scores_not_per_scorer":    {notPerScorer, "malformed"},
		"pick_not_a_candidate":     {scored(0, "e9", twoScorers, []float64{1, 0}, []float64{0, 0.5}), "malformed"},
		"pick_below_another":       {scored(0, "e1", twoScorers, []float64{0, 0}, []float64{0, 0.5}), "with the pick below another candidate"},
	} {
		t.Run(name, func(t *testing.T) {
			_, _, skip := newDecision(&tc.record)
			require.Equal(t, tc.reason, skip)
		})
	}
}

// bruteForce picks the endpoint with the highest sum when scorer s's weight is
// scaled by k, or every other weight is 0 when alone, and reports whether it
// is the recorded pick with no tie.
func bruteForce(r capture.Record, s int, k float64, alone bool) bool {
	sums := make([]float64, len(r.Scores))
	for c, scores := range r.Scores {
		for j, x := range scores {
			w := r.Scorers[j].Weight
			switch {
			case j == s:
				w *= k
			case alone:
				w = 0
			}
			sums[c] += min(max(x, 0), 1) * w
		}
	}
	pick := slices.Index(r.Candidates, r.Endpoint)
	for c, sum := range sums {
		if c != pick && sum >= sums[pick] {
			return false
		}
	}
	return true
}

// trace returns decisions over six candidates and three scorers, picked by
// the highest sum, with scores in steps of 1/8 so that sums are exact.
func trace(n int) []capture.Record {
	rng := rand.New(rand.NewPCG(2326, 1))
	scorers := []capture.Scorer{{Name: "a", Weight: 3}, {Name: "b", Weight: 1}, {Name: "c", Weight: 0.5}}
	records := make([]capture.Record, 0, n)
	for i := range n {
		scores := make([][]float64, 6)
		for c := range scores {
			scores[c] = []float64{float64(rng.IntN(9)) / 8, float64(rng.IntN(9)) / 8, float64(rng.IntN(9)) / 8}
		}
		r := scored(i, "", scorers, scores...)
		sums := make([]float64, len(scores))
		for c, s := range scores {
			sums[c] = 3*s[0] + s[1] + 0.5*s[2]
		}
		r.Endpoint = r.Candidates[slices.Index(sums, slices.Max(sums))]
		records = append(records, r)
	}
	return records
}

func TestCounterfactualMatchesBruteForce(t *testing.T) {
	replayed := 0
	for _, r := range trace(400) {
		d, tied, skip := newDecision(&r)
		require.Empty(t, skip)
		if tied {
			continue
		}
		replayed++
		for s := range r.Scorers {
			var report scorerReport
			report.add(d, s)
			for i, k := range factors {
				require.Equal(t, bruteForce(r, s, k, false), report.flips[i] == 0, "record %s scorer %d at %vx", r.Time, s, k)
			}
			require.Equal(t, bruteForce(r, s, 1, true), report.flips[len(factors)] == 0, "record %s scorer %d alone", r.Time, s)
			for _, k := range []float64{0.25, 0.75, 1.5, 3} {
				require.Equal(t, bruteForce(r, s, k, false), report.lo[0] < k && k < report.hi[0], "record %s scorer %d at %vx", r.Time, s, k)
			}
		}
	}
	require.Greater(t, replayed, 300)
}

func TestCounterfactualBandHoldsAtMostFivePercent(t *testing.T) {
	var r scorerReport
	for _, record := range trace(400) {
		d, tied, skip := newDecision(&record)
		require.Empty(t, skip)
		if !tied {
			r.add(d, 1)
		}
	}
	lo, hi := r.band()
	require.Less(t, lo, 1.0)
	require.Greater(t, hi, 1.0)
	n := len(r.lo)
	for _, k := range []float64{lo + 1e-9, hi - 1e-9} {
		flips := 0
		for i := range r.lo {
			if k <= r.lo[i] || k >= r.hi[i] {
				flips++
			}
		}
		require.LessOrEqual(t, flips*100, 5*n, "at %vx", k)
	}
}

func TestRunCounterfactualPrintsEachProfile(t *testing.T) {
	records := []capture.Record{
		scored(0, "e1", twoScorers, []float64{1, 0}, []float64{0, 0.25}),
		scored(1, "e2", twoScorers, []float64{0, 0.25}, []float64{1, 0.5}),
		scored(2, "e1", twoScorers, []float64{1, 0}, []float64{1, 0}),
		record(3, "e1", both, 1),
		scored(4, "e1", twoScorers, []float64{1, 0.5}, []float64{0.5, 0}),
	}
	for i := range records {
		records[i].Profile = "decode"
	}
	records[4].Profile = "prefill"
	path := writeCapture(t, records...)

	var out bytes.Buffer
	require.NoError(t, run([]string{"counterfactual", path}, &out))
	require.Equal(t, strings.Join([]string{
		`COUNTERFACTUAL profile "decode" (one scorer's weight scaled at a time)`,
		`  scorer                      weight  flips at 0x  0.5x    2x  alone  95% hold`,
		`  prefix/prefix-cache-scorer       1        50.0%  0.0%  0.0%   0.0%  0.25-inf  dominant`,
		`  queue/queue-scorer               1         0.0%  0.0%  0.0%  50.0%  0.00-4.00  dead`,
		`records: 4 (2 replayed, 1 tied, 1 skipped: 1 without scores)`,
		`COUNTERFACTUAL profile "prefill" (one scorer's weight scaled at a time)`,
		`  scorer                      weight  flips at 0x  0.5x    2x  alone  95% hold`,
		`  prefix/prefix-cache-scorer       1         0.0%  0.0%  0.0%   0.0%  0.00-inf  dead  dominant`,
		`  queue/queue-scorer               1         0.0%  0.0%  0.0%   0.0%  0.00-inf  dead  dominant`,
		`records: 1 (1 replayed, 0 tied)`,
		``,
	}, "\n"), out.String())

	out.Reset()
	require.NoError(t, run([]string{"counterfactual", "--profile", "prefill", path}, &out))
	require.True(t, strings.HasPrefix(out.String(), `COUNTERFACTUAL profile "prefill"`))
}

func TestRunCounterfactualErrors(t *testing.T) {
	newer := scored(0, "e1", twoScorers, []float64{1, 0}, []float64{0, 0.25})
	newer.SchemaVersion = capture.SchemaVersion + 1
	for name, tc := range map[string]struct {
		args    []string
		wantErr string
	}{
		"no_files":               {[]string{"counterfactual"}, "usage"},
		"unknown_profile":        {[]string{"counterfactual", "--profile", "encode", writeCapture(t, record(0, "e1", both, 1))}, `no record of scheduling profile "encode"`},
		"nothing_to_replay":      {[]string{"counterfactual", writeCapture(t, record(0, "e1", both, 1), record(1, "", both))}, "no record to replay: 2 skipped (1 failed, 1 without scores)"},
		"unknown_schema_version": {[]string{"counterfactual", writeCapture(t, newer)}, "schema version"},
	} {
		t.Run(name, func(t *testing.T) {
			require.ErrorContains(t, run(tc.args, &bytes.Buffer{}), tc.wantErr)
		})
	}
}
