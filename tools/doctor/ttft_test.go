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
	"os"
	"path/filepath"
	"strconv"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/scheduling/capture"
)

// timed builds the i-th request of a trace, routed to endpoint, with its
// measured TTFT and the producers' estimates for endpoint.
func timed(i int, endpoint string, measured float64, estimates map[string]float64, hashes ...uint64) capture.Record {
	r := record(i, endpoint, both, hashes...)
	r.TTFTMs, r.TTFTEstimatesMs = &measured, estimates
	return r
}

func TestTTFTComparesProducersOnTheSameRequests(t *testing.T) {
	untimed := record(5, "e1", both, 6)
	untimed.TTFTEstimatesMs = map[string]float64{"model": 9000, "steps": 9000}
	c, err := compareTTFT([]capture.Record{
		timed(0, "e1", 100, map[string]float64{"model": 110, "steps": 50}, 1),
		timed(1, "e2", 200, map[string]float64{"model": 160, "steps": 200}, 2),
		timed(2, "e1", 400, map[string]float64{"model": 400, "steps": 100}, 3),
		// steps has no estimate, so neither producer is measured on this one.
		timed(3, "e2", 100, map[string]float64{"model": 9000}, 4),
		// The router ran no producer.
		timed(4, "e2", 100, nil, 5),
		untimed,
	}, time.Second)
	require.NoError(t, err)
	require.Equal(t, 3, c.compared)
	require.Equal(t, 1, c.untimed)
	require.Equal(t, 2, c.partial)

	require.Len(t, c.producers, 2)
	model, steps := c.producers[0], c.producers[1]
	require.Equal(t, "model", model.name)
	require.Equal(t, 4, model.estimated)
	require.Equal(t, []float64{10, 40, 0}, model.absMs)
	require.InDeltaSlice(t, []float64{0.1, 0.2, 0}, model.relative, 1e-9)
	require.InDeltaSlice(t, []float64{1.1, 0.8, 1}, model.ratio, 1e-9)
	require.Equal(t, "steps", steps.name)
	require.Equal(t, 3, steps.estimated)
	require.Equal(t, []float64{50, 0, 300}, steps.absMs)
}

func TestTTFTEndpointDifferences(t *testing.T) {
	// Both producers are within 50 ms on every request, but steps ranks the
	// endpoints of the second pair the wrong way and sees no difference in the
	// third.
	c, err := compareTTFT([]capture.Record{
		timed(0, "e1", 100, map[string]float64{"model": 120, "steps": 100}, 1, 2),
		timed(0, "e2", 300, map[string]float64{"model": 280, "steps": 300}, 1, 2),
		timed(1, "e2", 200, map[string]float64{"model": 250, "steps": 160}, 3),
		timed(1, "e1", 150, map[string]float64{"model": 150, "steps": 170}, 3),
		timed(2, "e1", 100, map[string]float64{"model": 100, "steps": 150}, 4),
		timed(2, "e2", 190, map[string]float64{"model": 200, "steps": 150}, 4),
	}, 0)
	require.NoError(t, err)
	require.Equal(t, 3, c.pairs)
	model, steps := c.producers[0], c.producers[1]
	require.Equal(t, 3, model.signRight)
	require.Equal(t, []float64{40, 50, 10}, model.pairAbsMs)
	require.Equal(t, 1, steps.signRight)
	require.Equal(t, []float64{0, 60, 90}, steps.pairAbsMs)
}

func TestPairPrompts(t *testing.T) {
	estimate := map[string]float64{"model": 1}
	at := func(ms int, endpoint string, hashes ...uint64) capture.Record {
		r := timed(0, endpoint, 1, estimate, hashes...)
		r.Time = start.Add(time.Duration(ms) * time.Millisecond)
		return r
	}
	otherBlockSize, otherProfile := at(20, "e2", 1, 2), at(20, "e2", 1, 2)
	otherBlockSize.BlockSize = 8
	otherProfile.Profile = "decode"

	for _, tc := range []struct {
		name    string
		records []capture.Record
		want    [][2]int // milliseconds of each pair's requests
	}{
		{"two_endpoints", []capture.Record{at(0, "e1", 1, 2), at(1000, "e2", 1, 2)}, [][2]int{{0, 1000}}},
		{"window_passed", []capture.Record{at(0, "e1", 1, 2), at(1001, "e2", 1, 2)}, nil},
		{"same_endpoint", []capture.Record{at(0, "e1", 1, 2), at(1, "e1", 1, 2)}, nil},
		{"prefix_of_the_prompt", []capture.Record{at(0, "e1", 1), at(1, "e2", 1, 2)}, nil},
		{"no_hashes", []capture.Record{at(0, "e1"), at(1, "e2")}, nil},
		{"other_block_size", []capture.Record{at(0, "e1", 1, 2), otherBlockSize}, nil},
		{"other_profile", []capture.Record{at(0, "e1", 1, 2), otherProfile}, nil},
		{"nearest_first", []capture.Record{at(0, "e1", 1), at(1, "e1", 1), at(2, "e2", 1)}, [][2]int{{1, 2}}},
		{"past_the_same_endpoint", []capture.Record{at(0, "e1", 1), at(1, "e2", 1), at(2, "e2", 1), at(3, "e1", 1)}, [][2]int{{0, 1}, {2, 3}}},
		{"each_request_once", []capture.Record{at(0, "e1", 1), at(1, "e2", 1), at(2, "e1", 1)}, [][2]int{{0, 1}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var got [][2]int
			for _, pair := range pairPrompts(tc.records, time.Second) {
				got = append(got, [2]int{int(pair[0].Time.Sub(start).Milliseconds()), int(pair[1].Time.Sub(start).Milliseconds())})
			}
			require.Equal(t, tc.want, got)
		})
	}
}

func TestPercentileIsNearestRank(t *testing.T) {
	values := []float64{5, 1, 4, 2, 3}
	require.InDelta(t, 3.0, percentile(values, 50), 0)
	require.InDelta(t, 5.0, percentile(values, 90), 0)
	require.InDelta(t, 2.0, percentile(values[:4], 50), 0) // 1 2 4 5
	require.InDelta(t, 7.0, percentile([]float64{7}, 90), 0)
	require.Equal(t, []float64{5, 1, 4, 2, 3}, values)
}

// TestRunTTFTReadsRecorderCapture runs the command on a capture the router's
// recorder wrote.
func TestRunTTFTReadsRecorderCapture(t *testing.T) {
	var recorder capture.Recorder
	session, err := recorder.Start(capture.Config{})
	require.NoError(t, err)
	for i, r := range []capture.Record{
		record(0, "e1", both, 1, 2), record(0, "e2", both, 1, 2), record(3, "e1", both, 3),
	} {
		r.RequestID = strconv.Itoa(i)
		r.TTFTEstimatesMs = map[string]float64{"model": []float64{110, 380, 60}[i], "steps": []float64{100, 90, 80}[i]}
		pending := session.Hold([]capture.Record{r}, r.Profile)
		pending.SetFirstToken(r.Time.Add([]time.Duration{100 * time.Millisecond, 400 * time.Millisecond, 50 * time.Millisecond}[i]))
		pending.Finish(nil)
	}
	recorder.Stop()
	path := filepath.Join(t.TempDir(), "capture.ndjson")
	f, err := os.Create(path)
	require.NoError(t, err)
	require.NoError(t, session.WriteRecords(t.Context(), f))
	require.NoError(t, f.Close())

	var out bytes.Buffer
	require.NoError(t, run([]string{"ttft", path}, &out))
	require.Equal(t, `TTFT ESTIMATES (predicted for the picked endpoint, against measured)
  producer  estimated  error p50       p90  error p50    p90  predicted/measured p50
  model             3    10.0 ms   20.0 ms      10.0%  20.0%                    1.10
  steps             3    30.0 ms  310.0 ms      60.0%  77.5%                    1.00
requests: 3 (3 compared, 0 without a measured TTFT, 0 without an estimate from every producer)

ENDPOINT DIFFERENCES (the same prompt on two endpoints within 1s)
  producer  right sign  error p50       p90
  model         100.0%    30.0 ms   30.0 ms
  steps           0.0%   310.0 ms  310.0 ms
pairs: 1
`, out.String())
}

// A request that ran prefill has a record per profile, and only the prefill one
// holds the TTFT. A request that skipped prefill is compared on its decode
// endpoint.
func TestRunTTFTOfDisaggregatedRequests(t *testing.T) {
	inProfile := func(profile string, r capture.Record) capture.Record {
		r.Profile = profile
		return r
	}
	failed := record(2, "e1", both, 3)
	failed.TTFTEstimatesMs = map[string]float64{"model": 9000}
	decodeOfFirst := record(0, "e1", both, 1)
	decodeOfFirst.TTFTEstimatesMs = map[string]float64{"model": 9000}

	var out bytes.Buffer
	require.NoError(t, run([]string{"ttft", writeCapture(t,
		inProfile("decode", decodeOfFirst),
		inProfile("prefill", timed(0, "e2", 100, map[string]float64{"model": 110}, 1)),
		inProfile("decode", timed(1, "e1", 200, map[string]float64{"model": 180}, 2)),
		inProfile("decode", failed), inProfile("prefill", failed),
	)}, &out))
	require.Equal(t, `TTFT ESTIMATES (predicted for the picked endpoint, against measured)
  producer  estimated  error p50      p90  error p50    p90  predicted/measured p50
  model             2    10.0 ms  20.0 ms      10.0%  10.0%                    0.90
requests: 3 (2 compared, 1 without a measured TTFT, 0 without an estimate from every producer)

ENDPOINT DIFFERENCES (the same prompt on two endpoints within 1s)
  no pair: send each prompt twice to measure how well the producers rank endpoints
`, out.String())
}

func TestRunTTFTErrors(t *testing.T) {
	estimate := map[string]float64{"model": 1}
	untimed := record(0, "e1", both, 1)
	untimed.TTFTEstimatesMs = estimate
	newer := timed(0, "e1", 1, estimate, 1)
	newer.SchemaVersion++

	for _, tc := range []struct {
		name    string
		args    []string
		records []capture.Record
		want    string
	}{
		{"no_capture", nil, nil, "usage:"},
		{"negative_window", []string{"--pair-window", "-1s"}, []capture.Record{untimed}, "usage:"},
		{"no_producer", nil, []capture.Record{timed(0, "e1", 1, nil, 1)}, "no latency producer ran"},
		{"no_measured_ttft", nil, []capture.Record{untimed}, "1 without a measured TTFT"},
		{"other_version", nil, []capture.Record{newer}, "schema version 2"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			args := append([]string{"ttft"}, tc.args...)
			if tc.records != nil {
				args = append(args, writeCapture(t, tc.records...))
			}
			var out bytes.Buffer
			require.ErrorContains(t, run(args, &out), tc.want)
			require.Empty(t, out.String())
		})
	}
}
