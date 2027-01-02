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
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/scheduling/capture"
)

func writeCapture(t *testing.T, records ...capture.Record) string {
	t.Helper()
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	for _, r := range records {
		require.NoError(t, enc.Encode(r))
	}
	path := filepath.Join(t.TempDir(), "capture.ndjson")
	require.NoError(t, os.WriteFile(path, buf.Bytes(), 0o600))
	return path
}

func TestReadRecordsMergesReplicasByTime(t *testing.T) {
	// Each replica's capture is in its own time order; together they are not.
	replica0 := writeCapture(t, record(0, "e1", both, 1), record(2, "e1", both, 3))
	replica1 := writeCapture(t, record(1, "e2", both, 2), record(3, "e2", both, 4))

	records, err := readRecords([]string{replica0, replica1})
	require.NoError(t, err)
	got := make([]uint64, 0, len(records))
	for _, r := range records {
		got = append(got, r.BlockHashes[0])
	}
	require.Equal(t, []uint64{1, 2, 3, 4}, got)
}

func TestReadRecordsReportsBadLine(t *testing.T) {
	path := writeCapture(t, record(0, "e1", both, 1))
	f, err := os.OpenFile(path, os.O_APPEND|os.O_WRONLY, 0)
	require.NoError(t, err)
	_, err = f.WriteString("{not json\n")
	require.NoError(t, err)
	require.NoError(t, f.Close())

	_, err = readRecords([]string{path})
	require.ErrorContains(t, err, path+":2")
}

func TestReadRecordsSkipsBlankLines(t *testing.T) {
	path := writeCapture(t, record(0, "e1", both, 1))
	f, err := os.OpenFile(path, os.O_APPEND|os.O_WRONLY, 0)
	require.NoError(t, err)
	_, err = f.WriteString("\n  \n")
	require.NoError(t, err)
	require.NoError(t, f.Close())

	records, err := readRecords([]string{path})
	require.NoError(t, err)
	require.Len(t, records, 1)
}

func TestRunAnalyzePrintsLadder(t *testing.T) {
	r0 := record(0, "e1", both, 10, 11, 1)
	r1 := record(1, "e2", both, 10, 11, 2)
	r1.PredictedCachedTokens = ptr(8)
	path := writeCapture(t, r0, r1)

	var out bytes.Buffer
	require.NoError(t, run([]string{"analyze", "--fleet-kv-blocks", "100", path}, &out))
	lines := strings.Split(out.String(), "\n")
	require.Contains(t, lines, "  Ideal              unbounded shared cache                33.3%")
	require.Contains(t, lines, "  Routed             the router's picks, same caches        0.0%")
	require.Contains(t, lines, "  Observed (router)  router-predicted cached tokens       66.7% (1 of 2 records)")
	require.Contains(t, lines, "  Observed (engine)  engine-reported cached tokens           n/a")
	require.Contains(t, lines, "records: 2 (0 failed, 0 without block hashes), endpoints: 2, blocks: 6")
	require.Contains(t, lines, "  scorers and picker                                       33.3%  in 1 of 2 records")
}

func TestRunAnalyzeReplaysOneProfile(t *testing.T) {
	prefill := record(0, "p1", []string{"p1"}, 1, 2)
	prefill.Profile = "prefill"
	decode := record(1, "d1", []string{"d1", "d2"}, 1, 2)
	decode.Profile = "decode"
	path := writeCapture(t, prefill, decode)

	err := run([]string{"analyze", "--fleet-kv-blocks", "100", path}, &bytes.Buffer{})
	require.ErrorContains(t, err, "--profile")

	var out bytes.Buffer
	require.NoError(t, run([]string{"analyze", "--fleet-kv-blocks", "100", "--profile", "decode", path}, &out))
	require.Contains(t, strings.Split(out.String(), "\n"), "records: 1 (0 failed, 0 without block hashes), endpoints: 2, blocks: 2")

	err = run([]string{"analyze", "--fleet-kv-blocks", "100", "--profile", "encode", path}, &bytes.Buffer{})
	require.ErrorContains(t, err, `no record of scheduling profile "encode"`)
}

func TestRunCompare(t *testing.T) {
	decision := func(sec int, profile, id, endpoint string, candidates []string, predicted int, hashes ...uint64) capture.Record {
		r := record(sec, endpoint, candidates, hashes...)
		r.Profile, r.RequestID, r.PredictedCachedTokens = profile, id, ptr(predicted)
		return r
	}
	envoy := writeCapture(t,
		decision(0, "prefill", "a1", "p1", []string{"p1", "p2"}, 0, 1, 2),
		decision(1, "decode", "a1", "d1", []string{"d1"}, 0, 1, 2),
		decision(2, "prefill", "a2", "p1", []string{"p1", "p2"}, 8, 1, 2))
	// The same decisions under other request IDs, with the candidates in another order.
	same := writeCapture(t,
		decision(5, "decode", "b1", "d1", []string{"d1"}, 0, 1, 2),
		decision(7, "prefill", "b2", "p1", []string{"p2", "p1"}, 8, 1, 2),
		decision(4, "prefill", "b1", "p1", []string{"p2", "p1"}, 0, 1, 2))
	other := writeCapture(t,
		decision(0, "prefill", "c1", "p2", []string{"p2"}, 0, 1, 2),
		decision(2, "prefill", "c2", "p1", []string{"p1", "p2"}, 0, 1, 3))

	var out bytes.Buffer
	require.NoError(t, run([]string{"compare", envoy, same}, &out))
	require.Equal(t, []string{
		"profile  decisions  same prompt  same candidates  same endpoint  same predicted cached tokens",
		"decode   1 | 1      1            1                1              1",
		"prefill  2 | 2      2            2                2              2",
		"",
	}, strings.Split(out.String(), "\n"))

	out.Reset()
	require.ErrorContains(t, run([]string{"compare", envoy, other}, &out), "differ in 4 places")
	require.Equal(t, []string{
		"decode   1 | 0      0            0                0              0",
		"prefill  2 | 2      1            0                0              1",
		"decode: 1 decisions | 0",
		"prefill 1 (a1 | c1): candidates [p1 p2] | [p2]",
		"prefill 1 (a1 | c1): endpoint p1 | p2",
		`prefill 2 (a2 | c2): prompt blocks differ, count 2, blockSize 4, hashScheme "prefixhash" | count 2, blockSize 4, hashScheme "prefixhash"`,
		"",
	}, strings.Split(out.String(), "\n")[1:])
}

// Each case changes one field of the second capture's only decision.
func TestRunCompareNamesTheDifference(t *testing.T) {
	for name, tc := range map[string]struct {
		change func(r *capture.Record)
		want   string
	}{
		"predicted_tokens": {
			func(r *capture.Record) { r.PredictedCachedTokens = ptr(8) },
			"predicted cached tokens 4 | 8",
		},
		"no_prediction": {
			func(r *capture.Record) { r.PredictedCachedTokens = nil },
			"predicted cached tokens 4 | none",
		},
		"block_size": {
			func(r *capture.Record) { r.BlockSize = 8 },
			`prompt blocks differ, count 2, blockSize 4, hashScheme "prefixhash" | count 2, blockSize 8, hashScheme "prefixhash"`,
		},
		"hash_scheme": {
			func(r *capture.Record) { r.HashScheme = "other" },
			`prompt blocks differ, count 2, blockSize 4, hashScheme "prefixhash" | count 2, blockSize 4, hashScheme "other"`,
		},
		"no_block_hashes": {
			func(r *capture.Record) { r.BlockHashes = nil },
			`prompt blocks differ, count 2, blockSize 4, hashScheme "prefixhash" | count 0, blockSize 4, hashScheme "prefixhash"`,
		},
	} {
		t.Run(name, func(t *testing.T) {
			before := record(0, "p1", both, 1, 2)
			before.Profile, before.PredictedCachedTokens = "prefill", ptr(4)
			after := before
			tc.change(&after)

			var out bytes.Buffer
			err := run([]string{"compare", writeCapture(t, before), writeCapture(t, after)}, &out)

			require.ErrorContains(t, err, "differ in 1 places")
			require.Contains(t, strings.Split(out.String(), "\n"), "prefill 1 (req | req): "+tc.want)
		})
	}
}

func TestRunCompareListsTheFirstDifferences(t *testing.T) {
	var before, after [maxDifferences + 5]capture.Record
	for i := range before {
		before[i], after[i] = record(i, "p1", both, 1), record(i, "p2", both, 1)
	}

	var out bytes.Buffer
	err := run([]string{"compare", writeCapture(t, before[:]...), writeCapture(t, after[:]...)}, &out)

	require.EqualError(t, err, fmt.Sprintf("the captures differ in %d places", len(before)))
	require.Equal(t, maxDifferences, strings.Count(out.String(), ": endpoint p1 | p2\n"))
	require.NotContains(t, out.String(), "none", "both captures have no prediction")
}

// A request that was not tokenized has no prompt blocks, so nothing shows that both captures saw the same one.
func TestRunCompareNeedsPromptBlocks(t *testing.T) {
	path := writeCapture(t, record(0, "p1", both), record(1, "p1", both, 1))
	var out bytes.Buffer
	require.ErrorContains(t, run([]string{"compare", path, path}, &out), "differ in 1 places")
	require.Contains(t, out.String(), "no prompt blocks to compare, counts 0 | 0")
}

func TestRunCompareRejectsCapturesItCannotCompare(t *testing.T) {
	good := writeCapture(t, record(0, "e1", both, 1))
	newer := record(0, "e1", both, 1)
	newer.SchemaVersion = capture.SchemaVersion + 1
	for name, tc := range map[string]struct{ other, wantErr string }{
		"other_schema_version": {writeCapture(t, newer), "schema version 2, this tool reads 1"},
		"no_records":           {writeCapture(t), "no record to compare"},
	} {
		t.Run(name, func(t *testing.T) {
			require.ErrorContains(t, run([]string{"compare", good, tc.other}, &bytes.Buffer{}), tc.wantErr)
			require.ErrorContains(t, run([]string{"compare", tc.other, good}, &bytes.Buffer{}), tc.wantErr)
		})
	}
}

func TestRunUsageErrors(t *testing.T) {
	path := writeCapture(t, record(0, "e1", both, 1))
	for name, args := range map[string][]string{
		"no command":      {},
		"unknown command": {"replay", path},
		"no files":        {"analyze", "--fleet-kv-blocks", "8"},
		"no capacity":     {"analyze", path},
		"one_capture":     {"compare", path},
		"three_captures":  {"compare", path, path, path},
	} {
		t.Run(name, func(t *testing.T) {
			require.Error(t, run(args, &bytes.Buffer{}))
		})
	}
}

func TestRunAnalyzeReadsRecorderCapture(t *testing.T) {
	var recorder capture.Recorder
	session, err := recorder.Start(capture.Config{})
	require.NoError(t, err)
	for i, hashes := range [][]uint64{{10, 11, 1}, {10, 11, 2}} {
		r := record(i, both[i], both, hashes...)
		session.Hold([]capture.Record{r}, r.Profile).Finish(ptr(4 * i))
	}
	recorder.Stop()
	path := filepath.Join(t.TempDir(), "capture.ndjson")
	f, err := os.Create(path)
	require.NoError(t, err)
	require.NoError(t, session.WriteRecords(t.Context(), f))
	require.NoError(t, f.Close())

	var out bytes.Buffer
	require.NoError(t, run([]string{"analyze", "--fleet-kv-blocks", "100", path}, &out))
	lines := strings.Split(out.String(), "\n")
	require.Contains(t, lines, "  Ideal              unbounded shared cache                33.3%")
	require.Contains(t, lines, "  Observed (engine)  engine-reported cached tokens         16.7%")
	require.Contains(t, lines, "records: 2 (0 failed, 0 without block hashes), endpoints: 2, blocks: 6")
}
