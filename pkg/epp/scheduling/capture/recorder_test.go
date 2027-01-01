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

package capture

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

// testRecord returns a single-profile record whose NDJSON line has the same
// length for every i below 10000.
func testRecord(i int) Record {
	return Record{
		SchemaVersion: SchemaVersion,
		Time:          time.Unix(int64(i), 0).UTC(),
		RequestID:     fmt.Sprintf("request-%04d", i),
		Profile:       "default",
		Candidates:    []string{"ns/pod-a", "ns/pod-b"},
		Endpoint:      "ns/pod-a",
		HashScheme:    HashSchemePrefixHash,
		BlockSize:     DefaultBlockSize,
		BlockHashes:   []uint64{1, 2, 3},
	}
}

// readAll reads a capture until it has stopped and its last record is
// written.
func readAll(t *testing.T, s *Session) []Record {
	t.Helper()
	var out bytes.Buffer
	require.NoError(t, s.WriteRecords(t.Context(), &out))
	var records []Record
	scanner := bufio.NewScanner(&out)
	for scanner.Scan() {
		var r Record
		require.NoError(t, json.Unmarshal(scanner.Bytes(), &r))
		records = append(records, r)
	}
	require.NoError(t, scanner.Err())
	return records
}

// waitStopped fails the test when s does not stop within ten seconds.
func waitStopped(t *testing.T, s *Session) {
	t.Helper()
	select {
	case <-s.Done():
	case <-time.After(10 * time.Second):
		t.Fatal("capture did not stop")
	}
}

func TestRecorder_StartAppliesDefaults(t *testing.T) {
	var r Recorder
	s, err := r.Start(Config{})
	require.NoError(t, err)
	defer r.Stop()

	status := s.Status()
	require.Equal(t, StateRunning, status.State)
	require.Equal(t, DefaultSampleRate, status.SampleRate)
	require.Equal(t, DefaultDuration.String(), status.Duration)
	require.Equal(t, int64(DefaultMaxBytes), status.MaxBytes)
	require.Equal(t, DefaultBlockSize, status.BlockSize)
	require.Equal(t, "approx-prefix-cache-producer", status.PrefixProducer)
}

func TestRecorder_StartRejectsBadBounds(t *testing.T) {
	tests := []struct {
		name string
		cfg  Config
	}{
		{name: "sample_rate_above_one", cfg: Config{SampleRate: 1.5}},
		{name: "negative_sample_rate", cfg: Config{SampleRate: -0.5}},
		{name: "nan_sample_rate", cfg: Config{SampleRate: math.NaN()}},
		{name: "negative_duration", cfg: Config{Duration: -time.Second}},
		{name: "negative_max_bytes", cfg: Config{MaxBytes: -1}},
		{name: "negative_block_size", cfg: Config{BlockSize: -16}},
		{name: "duration_above_limit", cfg: Config{Duration: MaxDuration + 1}},
		{name: "max_bytes_above_limit", cfg: Config{MaxBytes: DefaultMaxBytes + 1}},
		{name: "block_size_below_limit", cfg: Config{BlockSize: MinBlockSize - 1}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var r Recorder
			_, err := r.Start(tt.cfg)
			require.Error(t, err)
			require.Nil(t, r.Last())
			require.Equal(t, StateIdle, r.Status().State)
		})
	}
}

func TestRecorder_StartWhileRunning(t *testing.T) {
	var r Recorder
	first, err := r.Start(Config{})
	require.NoError(t, err)
	_, err = r.Start(Config{})
	require.ErrorIs(t, err, ErrRunning)

	require.Same(t, first, r.Stop())
	require.Equal(t, StopRequested, first.Status().StopReason)
	second, err := r.Start(Config{})
	require.NoError(t, err)
	defer r.Stop()
	require.Same(t, second, r.Last())
}

func TestRecorder_Sample(t *testing.T) {
	var disabled *Recorder
	require.Nil(t, disabled.Sample())

	var r Recorder
	require.Nil(t, r.Sample())
	s, err := r.Start(Config{})
	require.NoError(t, err)
	require.Same(t, s, r.Sample())
	r.Stop()
	require.Nil(t, r.Sample())

	status := s.Status()
	require.Equal(t, int64(1), status.Decisions)
	require.Equal(t, int64(1), status.Sampled)
}

func TestRecorder_SampleRateSkipsDecisions(t *testing.T) {
	var r Recorder
	s, err := r.Start(Config{SampleRate: 1e-12})
	require.NoError(t, err)
	defer r.Stop()
	for range 1000 {
		require.Nil(t, r.Sample())
	}
	status := s.Status()
	require.Equal(t, int64(1000), status.Decisions)
	require.Equal(t, int64(0), status.Sampled)
}

func TestRecorder_SampleWithoutCaptureAllocatesNothing(t *testing.T) {
	var r Recorder
	require.Zero(t, testing.AllocsPerRun(100, func() { _ = r.Sample() }))
}

func TestSession_ByteCapStopsCaptureWithoutGaps(t *testing.T) {
	line, err := json.Marshal(testRecord(0))
	require.NoError(t, err)
	lineLen := int64(len(line) + 1)

	var r Recorder
	// Room for four records of testRecord's length: the fourth decision is
	// longer and does not fit, and the fifth would.
	s, err := r.Start(Config{MaxBytes: 4 * lineLen})
	require.NoError(t, err)
	for i := range 10 {
		record := testRecord(i)
		if i == 3 {
			record.BlockHashes = append(record.BlockHashes, 4, 5, 6)
		}
		s.Hold([]Record{record}, "default").Finish(nil)
	}
	waitStopped(t, s)

	records := readAll(t, s)
	require.Len(t, records, 3)
	for i, record := range records {
		require.Equal(t, testRecord(i).RequestID, record.RequestID)
	}
	status := s.Status()
	require.Equal(t, StopMaxBytes, status.StopReason)
	require.Equal(t, int64(3), status.Records)
	require.Equal(t, 3*lineLen, status.Bytes)
	require.Positive(t, status.Dropped)
	require.Equal(t, int64(10), status.Records+status.Dropped+status.Unfinished)
}

func TestSession_AcceptsTheLimits(t *testing.T) {
	var r Recorder
	_, err := r.Start(Config{Duration: MaxDuration, MaxBytes: DefaultMaxBytes, BlockSize: MinBlockSize})
	require.NoError(t, err)
	r.Stop()
}

func TestSession_ByteCapHoldsUnderBurst(t *testing.T) {
	const maxBytes = 4 << 10
	var r Recorder
	s, err := r.Start(Config{MaxBytes: maxBytes})
	require.NoError(t, err)

	var wg sync.WaitGroup
	for g := range 32 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range 50 {
				s.Hold([]Record{testRecord(g*50 + i)}, "default").Finish(nil)
			}
		}()
	}
	wg.Wait()
	waitStopped(t, s)

	records := readAll(t, s)
	status := s.Status()
	require.Equal(t, StopMaxBytes, status.StopReason)
	require.LessOrEqual(t, status.Bytes, int64(maxBytes))
	require.LessOrEqual(t, cap(s.buf), 2*maxBytes)
	require.Equal(t, int64(len(records)), status.Records)
	require.Equal(t, int64(32*50), status.Records+status.Dropped+status.Unfinished)
}

func TestPending_FinishDropsWhenQueueIsFull(t *testing.T) {
	cfg, err := Config{}.withDefaults()
	require.NoError(t, err)
	// No writer runs, so the queue fills and stays full.
	s := newSession(&Recorder{}, cfg)

	finished := make(chan struct{})
	go func() {
		defer close(finished)
		for i := range queueLen + 5 {
			s.Hold([]Record{testRecord(i)}, "default").Finish(nil)
		}
	}()
	select {
	case <-finished:
	case <-time.After(10 * time.Second):
		t.Fatal("Finish blocked on a full queue")
	}
	require.Equal(t, int64(5), s.Status().Dropped)
}

func TestPending_FinishSetsEngineCachedTokensOnMeasuredProfile(t *testing.T) {
	var r Recorder
	s, err := r.Start(Config{})
	require.NoError(t, err)
	decode, prefill := testRecord(0), testRecord(0)
	decode.Profile, prefill.Profile = "decode", "prefill"
	cached := 48
	s.Hold([]Record{decode, prefill}, "prefill").Finish(&cached)
	r.Stop()

	records := readAll(t, s)
	require.Len(t, records, 2)
	require.Equal(t, "decode", records[0].Profile)
	require.Nil(t, records[0].EngineCachedTokens)
	require.Equal(t, "prefill", records[1].Profile)
	require.Equal(t, &cached, records[1].EngineCachedTokens)
}

func TestPending_FinishAfterStopCountsUnfinished(t *testing.T) {
	var r Recorder
	s, err := r.Start(Config{})
	require.NoError(t, err)
	pending := r.Sample().Hold([]Record{testRecord(0)}, "default")
	r.Stop()
	pending.Finish(nil)

	require.Empty(t, readAll(t, s))
	require.Equal(t, int64(1), s.Status().Unfinished)
}

func TestSession_StopsAtDuration(t *testing.T) {
	var r Recorder
	s, err := r.Start(Config{Duration: 10 * time.Millisecond})
	require.NoError(t, err)
	waitStopped(t, s)
	require.Equal(t, StopDuration, s.Status().StopReason)
	require.Nil(t, r.Sample())
}

func TestSession_WriteRecordsFollowsRunningCapture(t *testing.T) {
	var r Recorder
	s, err := r.Start(Config{})
	require.NoError(t, err)
	s.Hold([]Record{testRecord(0)}, "default").Finish(nil)

	reader, writer := io.Pipe()
	done := make(chan error, 1)
	go func() {
		done <- s.WriteRecords(t.Context(), writer)
		_ = writer.Close()
	}()
	lines := bufio.NewReader(reader)
	line, err := lines.ReadBytes('\n')
	require.NoError(t, err)
	require.Contains(t, string(line), testRecord(0).RequestID)

	s.Hold([]Record{testRecord(1)}, "default").Finish(nil)
	line, err = lines.ReadBytes('\n')
	require.NoError(t, err)
	require.Contains(t, string(line), testRecord(1).RequestID)

	r.Stop()
	_, err = lines.ReadBytes('\n')
	require.ErrorIs(t, err, io.EOF)
	require.NoError(t, <-done)
}

func TestSession_WriteRecordsStopsCaptureWhenClientGoes(t *testing.T) {
	var r Recorder
	s, err := r.Start(Config{})
	require.NoError(t, err)
	ctx, cancel := context.WithCancel(t.Context())
	done := make(chan error, 1)
	go func() { done <- s.WriteRecords(ctx, io.Discard) }()
	cancel()

	require.ErrorIs(t, <-done, context.Canceled)
	require.Equal(t, StopClientGone, s.Status().StopReason)
	require.Nil(t, r.Sample())
}

// BenchmarkSample measures what the recorder adds to a scheduling decision:
// nothing configured, configured with no capture running, and a capture
// running at sample rate 1.
func BenchmarkSample(b *testing.B) {
	b.Run("disabled", func(b *testing.B) {
		var r *Recorder
		b.ReportAllocs()
		for b.Loop() {
			_ = r.Sample()
		}
	})
	b.Run("idle", func(b *testing.B) {
		var r Recorder
		b.ReportAllocs()
		for b.Loop() {
			_ = r.Sample()
		}
	})
	b.Run("running", func(b *testing.B) {
		var r Recorder
		_, err := r.Start(Config{Duration: time.Hour})
		require.NoError(b, err)
		defer r.Stop()
		b.ReportAllocs()
		for b.Loop() {
			_ = r.Sample()
		}
	})
}
