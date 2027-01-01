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
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/vmihailenco/msgpack/v5"

	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvcache/metrics"
	"github.com/llm-d/llm-d-router/pkg/kvevents"
	"github.com/llm-d/llm-d-router/pkg/kvevents/engineadapter"
)

// writeRecording records msgs to path through a pool's event recorder.
func writeRecording(t *testing.T, path string, msgs ...*kvevents.RawMessage) {
	t.Helper()
	index, err := kvblock.NewInMemoryIndex(kvblock.DefaultInMemoryIndexConfig())
	require.NoError(t, err)
	tokenProcessor, err := kvblock.NewChunkedTokenDatabase(nil)
	require.NoError(t, err)
	adapter, err := engineadapter.NewAdapter(kvevents.EngineTypeVLLM)
	require.NoError(t, err)
	cfg := kvevents.DefaultConfig()
	cfg.EventRecordingPath = path
	pool, err := kvevents.NewPool(cfg, index, tokenProcessor, adapter)
	require.NoError(t, err)
	for _, msg := range msgs {
		pool.AddTask(msg)
	}
	pool.Shutdown(t.Context())
}

// vllmBatch encodes events as a vLLM event batch payload.
func vllmBatch(t *testing.T, events ...any) []byte {
	t.Helper()
	payload, err := msgpack.Marshal([]any{0.0, events})
	require.NoError(t, err)
	return payload
}

// blockStored is a vLLM BlockStored event holding one 4-token block per hash.
func blockStored(hashes ...uint64) []any {
	tokens := make([]uint32, 4*len(hashes))
	for i := range tokens {
		tokens[i] = uint32(i + 1)
	}
	return []any{"BlockStored", hashes, nil, tokens, 4, nil, "GPU", nil, nil}
}

// The replay indexes a capture into the in-memory index and prints the
// counters it moved, without opening the capture configuration's recording
// path.
func TestRunReplaysRecording(t *testing.T) {
	dir := t.TempDir()
	recording := filepath.Join(dir, "events.rec")
	writeRecording(t, recording,
		&kvevents.RawMessage{Topic: "kv@pod-a@model-a", Sequence: 1, Payload: vllmBatch(t, blockStored(101, 102))},
		&kvevents.RawMessage{Topic: "kv@pod-b@model-a", Sequence: 1, Payload: vllmBatch(t, blockStored(201, 202))},
		&kvevents.RawMessage{Topic: "kv@pod-a@model-a", Sequence: 2,
			Payload: vllmBatch(t, []any{"BlockRemoved", []uint64{102}, "GPU"})},
		&kvevents.RawMessage{Topic: "kv@pod-a@model-a", Sequence: 3, Payload: vllmBatch(t, []any{"FutureEvent"})},
		&kvevents.RawMessage{Topic: "kv@pod-b@model-a", Sequence: 2, Payload: []byte{0xc1}},
	)
	capturePath := filepath.Join(dir, "capture.rec")
	config := filepath.Join(dir, "replay.json")
	require.NoError(t, os.WriteFile(config, fmt.Appendf(nil, `{
		"tokenProcessorConfig": {"blockSizeTokens": 4},
		"indexerConfig": {"kvBlockIndexConfig": {"enableMetrics": true}},
		"kvEventsConfig": {"eventRecordingPath": %q}
	}`, capturePath), 0o600))

	// The counters are process-wide, so each is checked by how much the
	// replay moved it.
	counters := []struct {
		series    string
		collector prometheus.Collector
		delta     float64
	}{
		{"llm_d_epp_kv_cache_index_admissions_total", metrics.Admissions, 4},
		{"llm_d_epp_kv_cache_index_evictions_total", metrics.Evictions, 1},
		{"llm_d_epp_kv_cache_events_dedup_removed_hashes_forwarded_total", metrics.DedupRemovedHashesForwarded, 1},
		{`llm_d_epp_kv_cache_events_dropped_total{pod_identifier="unknown",reason="decode_error"}`,
			metrics.EventsDropped.WithLabelValues("unknown", "decode_error"), 1},
		{`llm_d_epp_kv_cache_events_unknown_tags_skipped_total{tag="FutureEvent"}`,
			metrics.KVEventUnknownTagsSkipped.WithLabelValues("FutureEvent"), 1},
	}
	before := make([]float64, len(counters))
	for i, counter := range counters {
		before[i] = testutil.ToFloat64(counter.collector)
	}

	var out bytes.Buffer
	require.NoError(t, run(t.Context(), []string{"--config", config, recording}, &out))

	assert.Contains(t, out.String(), "processed 5 messages in ")
	for i, counter := range counters {
		after := testutil.ToFloat64(counter.collector)
		assert.Equal(t, counter.delta, after-before[i], counter.series)
		assert.Contains(t, out.String(), counter.series+" "+strconv.FormatFloat(after, 'f', -1, 64)+"\n")
	}
	assert.NoFileExists(t, capturePath, "the replay must not open the configuration's recording path")
}

// A recording cut short mid-record is an error, reported after the summary
// of the records before the cut.
func TestRunReportsTruncatedRecording(t *testing.T) {
	recording := filepath.Join(t.TempDir(), "events.rec")
	cleared := vllmBatch(t, []any{"AllBlocksCleared"})
	writeRecording(t, recording,
		&kvevents.RawMessage{Topic: "kv@pod-a@model-a", Sequence: 1, Payload: cleared},
		&kvevents.RawMessage{Topic: "kv@pod-a@model-a", Sequence: 2, Payload: cleared},
		&kvevents.RawMessage{Topic: "kv@pod-a@model-a", Sequence: 3, Payload: cleared},
	)
	data, err := os.ReadFile(recording)
	require.NoError(t, err)
	require.NoError(t, os.WriteFile(recording, data[:len(data)-2], 0o600))

	var out bytes.Buffer
	err = run(t.Context(), []string{recording}, &out)
	require.ErrorContains(t, err, "truncated record")
	assert.Contains(t, out.String(), "processed 2 messages in ")
}

// A publisher whose sequence went backwards or skipped ahead is named, since a
// live subscriber can clear the pod there and the replay does not. A recording
// that starts mid-stream has no break, and the batches of a snapshot, which are
// recorded with sequence 0, are none either.
func TestRunReportsSequenceBreaks(t *testing.T) {
	const engine = "10.0.0.1:8000"
	tests := []struct {
		name      string
		source    string
		sequences []uint64
		want      string
	}{
		{name: "gap_and_restart", source: engine, sequences: []uint64{5, 6, 9, 0, 1}, want: "resets=1 gaps=1"},
		{name: "restart_after_one_event", source: engine, sequences: []uint64{0, 1, 0, 1}, want: "resets=1 gaps=0"},
		{name: "snapshot_after_a_gap", source: engine, sequences: []uint64{3, 0, 0, 6, 7}, want: "resets=0 gaps=1"},
		{name: "snapshot_on_join", source: engine, sequences: []uint64{0, 0, 7, 8}},
		{name: "starts_mid_stream", source: engine, sequences: []uint64{7, 8}},
		{name: "global_socket", sequences: []uint64{5, 6, 9, 0, 1}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			recording := filepath.Join(t.TempDir(), "events.rec")
			cleared := vllmBatch(t, []any{"AllBlocksCleared"})
			msgs := make([]*kvevents.RawMessage, len(tt.sequences))
			for i, seq := range tt.sequences {
				msgs[i] = &kvevents.RawMessage{Topic: "kv@pod-a@model-a", SourceEndpoint: tt.source, Sequence: seq, Payload: cleared}
			}
			writeRecording(t, recording, msgs...)

			var out bytes.Buffer
			require.NoError(t, run(t.Context(), []string{recording}, &out))
			prefix := fmt.Sprintf("sequence breaks{topic=%q,source=%q} ", msgs[0].Topic, tt.source)
			var got string
			for line := range strings.Lines(out.String()) {
				if rest, ok := strings.CutPrefix(line, prefix); ok {
					got = strings.TrimSpace(rest)
				}
			}
			assert.Equal(t, tt.want, got)
		})
	}
}

type failingWriter struct{}

func (failingWriter) Write([]byte) (int, error) { return 0, errors.New("disk full") }

// A report that cannot be written fails the run.
func TestRunReturnsReportWriteError(t *testing.T) {
	recording := filepath.Join(t.TempDir(), "events.rec")
	writeRecording(t, recording)

	err := run(t.Context(), []string{recording}, failingWriter{})
	require.ErrorContains(t, err, "disk full")
}

// A misspelled key fails the run instead of leaving its section at the
// defaults.
func TestRunRejectsUnknownConfigKeys(t *testing.T) {
	dir := t.TempDir()
	recording := filepath.Join(dir, "events.rec")
	writeRecording(t, recording)
	config := filepath.Join(dir, "replay.json")
	require.NoError(t, os.WriteFile(config, []byte(`{"kvEventConfig": {"engineType": "sglang"}}`), 0o600))

	err := run(t.Context(), []string{"--config", config, recording}, io.Discard)
	require.ErrorContains(t, err, `unknown field "kvEventConfig"`)
}

// The sliding-window index takes the prefix index's size, as in the producer,
// unless the file sizes it.
func TestLoadConfigWindowIndexSize(t *testing.T) {
	for _, tc := range []struct {
		name, windowIndex string
		want              int
	}{
		{"follows_prefix_index", "", 1000},
		{"set_in_file", `, "windowIndexConfig": {"size": 20}`, 20},
	} {
		t.Run(tc.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "replay.json")
			require.NoError(t, os.WriteFile(path, fmt.Appendf(nil, `{
				"indexerConfig": {"kvBlockIndexConfig": {"inMemoryConfig": {"size": 1000}}},
				"kvEventsConfig": {"indexSlidingWindowGroups": true%s}
			}`, tc.windowIndex), 0o600))

			cfg, err := loadConfig(path)
			require.NoError(t, err)
			require.NotNil(t, cfg.KVEventsConfig.WindowIndexConfig)
			assert.Equal(t, tc.want, cfg.KVEventsConfig.WindowIndexConfig.Size)
		})
	}
}
