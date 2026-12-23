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

package loadsnapshot

import (
	"encoding/binary"
	"math"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/vmihailenco/msgpack/v5"

	attrloadsnapshot "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/loadsnapshot"
)

func buildLoadStatFrames(t testing.TB, seq uint64, elems []any) [][]byte {
	t.Helper()
	seqBytes := make([]byte, 8)
	binary.BigEndian.PutUint64(seqBytes, seq)
	payload, err := msgpack.Marshal(elems)
	require.NoError(t, err)
	return [][]byte{[]byte(DefaultSGLangLoadTopic), seqBytes, payload}
}

func TestDecodeSGLangLoadStatFullPayload(t *testing.T) {
	now := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
	ttl := 3 * time.Second
	assert.Equal(t, "load", DefaultSGLangLoadTopic)

	// Full 18-element LoadStat wire shape (tag + 17 fields) matching upstream
	// sglang/srt/managers/scheduler_components/load_publisher.py.
	elems := []any{
		"LoadStat",
		int64(4),        // 1: num_running_reqs
		int64(7),        // 2: num_waiting_reqs
		int64(25000),    // 3: num_tokens
		int64(100000),   // 4: max_total_num_tokens
		int64(2),        // 5: attn_dp_rank
		int64(12288),    // 6: num_waiting_uncached_tokens
		int64(40000),    // 7: num_total_tokens
		int64(256),      // 8: max_running_requests
		int64(500000),   // 9: total_prefill_uncached_tokens
		int64(12500000), // 10: total_prefill_busy_us
		int64(2048),     // 11: num_waiting_prefetch_tokens
		int64(90000),    // 12: total_prefetch_tokens
		int64(450000),   // 13: total_prefetch_busy_us
		int64(150),      // 14: total_prefill_steps
		int64(3200),     // 15: total_decode_steps
		int64(64000000), // 16: total_decode_busy_us
		int64(18),       // 17: total_prefetch_reqs
	}

	snap, err := decodeSGLangLoadStat(buildLoadStatFrames(t, 99, elems), now, ttl)
	require.NoError(t, err)
	assert.True(t, now.Equal(snap.ObservedAt))
	assert.Equal(t, ttl, snap.StalenessTTL)
	assert.Equal(t, uint64(99), snap.Sequence)

	assert.Equal(t, int64(4), snap.RunningReqs)
	assert.Equal(t, int64(7), snap.WaitingReqs)
	assert.Equal(t, int64(25000), snap.KVUsedTokens)
	assert.Equal(t, int64(100000), snap.KVMaxTokens)
	assert.InDelta(t, 0.25, snap.KVCacheUsage, 1e-9)
	assert.True(t, snap.Has(attrloadsnapshot.FieldKVCacheUsage|attrloadsnapshot.FieldDPRank))
	assert.Equal(t, 2, snap.DPRank)
	assert.Equal(t, int64(12288), snap.WaitingUncachedTokens)
	assert.Equal(t, int64(40000), snap.TotalTokens)
	assert.Equal(t, int64(256), snap.MaxRunningReqs)
	assert.Equal(t, int64(500000), snap.TotalPrefillUncachedTokens)
	assert.Equal(t, int64(12500000), snap.TotalPrefillBusyMicros)
	assert.Equal(t, int64(2048), snap.WaitingPrefetchTokens)
	assert.Equal(t, int64(90000), snap.TotalPrefetchTokens)
	assert.Equal(t, int64(450000), snap.TotalPrefetchBusyMicros)
	assert.Equal(t, int64(150), snap.TotalPrefillSteps)
	assert.Equal(t, int64(3200), snap.TotalDecodeSteps)
	assert.Equal(t, int64(64000000), snap.TotalDecodeBusyMicros)
	assert.Equal(t, int64(18), snap.TotalPrefetchReqs)
	assert.True(t, snap.Has(
		attrloadsnapshot.FieldWaitingUncachedTokens|
			attrloadsnapshot.FieldTotalPrefillUncachedTokens|
			attrloadsnapshot.FieldTotalPrefillBusyMicros|
			attrloadsnapshot.FieldTotalDecodeSteps|
			attrloadsnapshot.FieldTotalDecodeBusyMicros|
			attrloadsnapshot.FieldTotalPrefetchReqs,
	))
}

func TestDecodeSGLangLoadStatPrefixAndForwardCompatibility(t *testing.T) {
	now := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)

	t.Run("minimal_six_element_prefix_with_nil_rank_and_zero_kv_max", func(t *testing.T) {
		elems := []any{"LoadStat", int64(2), int64(3), int64(1000), int64(0), nil}
		snap, err := decodeSGLangLoadStat(buildLoadStatFrames(t, 1, elems), now, time.Second)
		require.NoError(t, err)
		assert.Equal(t, int64(2), snap.RunningReqs)
		assert.Equal(t, int64(3), snap.WaitingReqs)
		assert.False(t, snap.Has(attrloadsnapshot.FieldDPRank))
		assert.False(t, snap.Has(attrloadsnapshot.FieldKVCacheUsage))
		assert.False(t, snap.Has(attrloadsnapshot.FieldWaitingUncachedTokens))
	})

	t.Run("minimal_six_element_prefix_with_zero_counters_and_nil_rank", func(t *testing.T) {
		elems := []any{"LoadStat", int64(0), int64(0), int64(0), int64(0), nil}
		snap, err := decodeSGLangLoadStat(buildLoadStatFrames(t, 2, elems), now, time.Second)
		require.NoError(t, err)
		assert.Equal(t, int64(0), snap.RunningReqs)
		assert.Equal(t, int64(0), snap.WaitingReqs)
		assert.Equal(t, int64(0), snap.KVUsedTokens)
		assert.Equal(t, int64(0), snap.KVMaxTokens)
		assert.True(t, snap.Has(
			attrloadsnapshot.FieldRunningReqs|
				attrloadsnapshot.FieldWaitingReqs|
				attrloadsnapshot.FieldKVUsedTokens|
				attrloadsnapshot.FieldKVMaxTokens,
		))
		assert.False(t, snap.Has(attrloadsnapshot.FieldDPRank))
		assert.False(t, snap.Has(attrloadsnapshot.FieldKVCacheUsage))
	})

	t.Run("uint64_within_int64_bounds_valid", func(t *testing.T) {
		elems := []any{"LoadStat", uint64(math.MaxInt64), uint64(0), uint64(100), uint64(200), uint64(3)}
		snap, err := decodeSGLangLoadStat(buildLoadStatFrames(t, 3, elems), now, time.Second)
		require.NoError(t, err)
		assert.Equal(t, int64(math.MaxInt64), snap.RunningReqs)
		assert.Equal(t, 3, snap.DPRank)
		assert.True(t, snap.Has(attrloadsnapshot.FieldRunningReqs|attrloadsnapshot.FieldDPRank))
	})

	t.Run("trailing_unknown_fields_ignored", func(t *testing.T) {
		elems := []any{
			"LoadStat", int64(1), int64(2), int64(500), int64(1000), int64(0),
			int64(100), int64(600), int64(64), int64(10000), int64(500000),
			int64(0), int64(0), int64(0), int64(5), int64(10), int64(200000), int64(0),
			"future_string_field", map[string]int{"future_map": 1},
		}
		snap, err := decodeSGLangLoadStat(buildLoadStatFrames(t, 7, elems), now, time.Second)
		require.NoError(t, err)
		assert.Equal(t, int64(100), snap.WaitingUncachedTokens)
		assert.InDelta(t, 0.5, snap.KVCacheUsage, 1e-9)
	})
}

func TestDecodeSGLangLoadStatErrorCases(t *testing.T) {
	now := time.Now()

	tests := []struct {
		name   string
		frames [][]byte
	}{
		{name: "too_few_frames", frames: [][]byte{[]byte("load"), make([]byte, 8)}},
		{name: "invalid_seq_length", frames: [][]byte{[]byte("load"), {1, 2, 3}, {0x91}}},
		{name: "malformed_msgpack", frames: [][]byte{[]byte("load"), make([]byte, 8), {0xff, 0xff}}},
		{name: "array_too_short", frames: buildLoadStatFrames(t, 1, []any{"LoadStat", 1, 2})},
		{name: "wrong_tag", frames: buildLoadStatFrames(t, 1, []any{"OtherType", 1, 2, 3, 4, 0})},
		{name: "nil_tag", frames: buildLoadStatFrames(t, 1, []any{nil, int64(1), int64(2), int64(3), int64(4), nil})},
		{name: "binary_tag", frames: buildLoadStatFrames(t, 1, []any{[]byte("LoadStat"), int64(1), int64(2), int64(3), int64(4), nil})},
		{name: "oversized_str32_tag", frames: [][]byte{[]byte("load"), make([]byte, 8), {0x96, 0xdb, 0xff, 0xff, 0xff, 0xff}}},
		{name: "nil_running_reqs", frames: buildLoadStatFrames(t, 1, []any{"LoadStat", nil, int64(0), int64(0), int64(0), nil})},
		{name: "nil_waiting_reqs", frames: buildLoadStatFrames(t, 1, []any{"LoadStat", int64(0), nil, int64(0), int64(0), nil})},
		{name: "nil_kv_used_tokens", frames: buildLoadStatFrames(t, 1, []any{"LoadStat", int64(0), int64(0), nil, int64(0), nil})},
		{name: "nil_kv_max_tokens", frames: buildLoadStatFrames(t, 1, []any{"LoadStat", int64(0), int64(0), int64(0), nil, nil})},
		{name: "nil_extended_counter", frames: buildLoadStatFrames(t, 1, []any{"LoadStat", int64(1), int64(2), int64(500), int64(1000), nil, nil})},
		{name: "uint64_overflow_running_reqs", frames: buildLoadStatFrames(t, 1, []any{"LoadStat", uint64(math.MaxInt64) + 1, int64(0), int64(0), int64(0), nil})},
		{name: "uint64_overflow_dp_rank", frames: buildLoadStatFrames(t, 1, []any{"LoadStat", int64(1), int64(0), int64(0), int64(0), uint64(math.MaxInt64) + 1})},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, err := decodeSGLangLoadStat(tc.frames, now, time.Second)
			require.Error(t, err)
		})
	}
}

func BenchmarkDecodeSGLangLoadStat(b *testing.B) {
	now := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
	frames := buildLoadStatFrames(b, 42, []any{
		"LoadStat", int64(3), int64(5), int64(12000), int64(24000), int64(0),
		int64(4096), int64(16096), int64(64), int64(90000), int64(123456),
		int64(0), int64(0), int64(0), int64(10), int64(20), int64(654321), int64(0),
	})

	b.ReportAllocs()
	b.ResetTimer()
	b.RunParallel(func(pb *testing.PB) {
		for pb.Next() {
			snap, err := decodeSGLangLoadStat(frames, now, 3*time.Second)
			if err != nil || snap == nil {
				b.Errorf("unexpected decode error: %v", err)
				return
			}
		}
	})
}
