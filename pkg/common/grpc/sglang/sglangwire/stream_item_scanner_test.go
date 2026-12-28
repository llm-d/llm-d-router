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

package sglangwire

import (
	"bytes"
	"math"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/encoding/protowire"
	"google.golang.org/protobuf/proto"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/protoscan"
	sglangapiv1 "github.com/llm-d/llm-d-router/pkg/common/grpc/sglang/gen/apiv1"
)

const unknownField protowire.Number = 1000

var (
	respText                = protoscan.FieldNum(&sglangapiv1.GenerateResponse{}, "text")
	respOutputIDs           = protoscan.FieldNum(&sglangapiv1.GenerateResponse{}, "output_ids")
	metaID                  = protoscan.FieldNum(&sglangapiv1.GenerateMetaInfo{}, "id")
	metaOutputTokenLogprobs = protoscan.FieldNum(&sglangapiv1.GenerateMetaInfo{}, "output_token_logprobs")
	metaOutputTopLogprobs   = protoscan.FieldNum(&sglangapiv1.GenerateMetaInfo{}, "output_top_logprobs")
	metaInputTopLogprobs    = protoscan.FieldNum(&sglangapiv1.GenerateMetaInfo{}, "input_top_logprobs")
)

func scanInChunks(payload []byte, size int) (StreamItem, error) {
	scanner := NewStreamItemScanner()
	for start := 0; start < len(payload); start += size {
		scanner.Feed(payload[start:min(start+size, len(payload))])
	}
	return scanner.Finish()
}

func chunkSizes(payloadLen int) []int {
	return []int{1, 2, 3, 7, 64, 4096, max(payloadLen-1, 1), max(payloadLen, 1)}
}

func wireBytes(num protowire.Number, parts ...[]byte) []byte {
	b := protowire.AppendTag(nil, num, protowire.BytesType)
	return protowire.AppendBytes(b, bytes.Join(parts, nil))
}

func wireVarint(num protowire.Number, v uint64) []byte {
	return protowire.AppendVarint(protowire.AppendTag(nil, num, protowire.VarintType), v)
}

func wireUnknownFixed32(v uint32) []byte {
	return protowire.AppendFixed32(protowire.AppendTag(nil, unknownField, protowire.Fixed32Type), v)
}

func wireUnknownFixed64(v uint64) []byte {
	return protowire.AppendFixed64(protowire.AppendTag(nil, unknownField, protowire.Fixed64Type), v)
}

func wire(parts ...[]byte) []byte {
	return bytes.Join(parts, nil)
}

func stopReason() *sglangapiv1.FinishReason {
	return &sglangapiv1.FinishReason{Kind: &sglangapiv1.FinishReason_Stop{Stop: &sglangapiv1.FinishStop{}}}
}

func topLogprobRows(rows, width int) []*sglangapiv1.NullableTopLogprobs {
	entries := make([]*sglangapiv1.LogprobEntry, width)
	for i := range entries {
		entries[i] = &sglangapiv1.LogprobEntry{Logprob: proto.Float64(-1.25), TokenId: int64(1000 + i), Text: proto.String("tok")}
	}
	row := &sglangapiv1.NullableTopLogprobs{Row: &sglangapiv1.TopLogprobRow{Entries: entries}}
	out := make([]*sglangapiv1.NullableTopLogprobs, rows)
	for i := range out {
		out[i] = row
	}
	return out
}

func logprobEntries(n int) *sglangapiv1.LogprobEntries {
	entries := make([]*sglangapiv1.LogprobEntry, n)
	for i := range entries {
		entries[i] = &sglangapiv1.LogprobEntry{Logprob: proto.Float64(-0.5), TokenId: int64(i), Text: proto.String("t")}
	}
	return &sglangapiv1.LogprobEntries{Entries: entries}
}

func tokenIDs(ids ...int64) *sglangapiv1.TokenIds {
	out := new(sglangapiv1.TokenIds)
	out.Ids = ids
	return out
}

func fullTerminalItem() *sglangapiv1.GenerateStreamItem {
	return &sglangapiv1.GenerateStreamItem{Item: &sglangapiv1.GenerateStreamItem_Frame{Frame: &sglangapiv1.GenerateResponse{
		Text:           "hello world",
		OutputIds:      tokenIDs(11, 12, 13),
		PromptTokenIds: tokenIDs(1, 2, 3, 4),
		Index:          proto.Uint32(3),
		MetaInfo: &sglangapiv1.GenerateMetaInfo{
			Id:                        "rid-1",
			PromptTokens:              71,
			CompletionTokens:          64,
			CachedTokens:              12,
			ReasoningTokens:           9,
			E2ELatency:                proto.Float64(1.5),
			FinishReason:              stopReason(),
			OutputTokenLogprobs:       logprobEntries(4),
			InputTokenLogprobs:        logprobEntries(5),
			OutputTopLogprobs:         topLogprobRows(4, 3),
			InputTopLogprobs:          topLogprobRows(5, 3),
			OutputTokenIdsLogprobs:    topLogprobRows(2, 2),
			InputTokenIdsLogprobs:     topLogprobRows(2, 2),
			HiddenStates:              []*sglangapiv1.HiddenStateRow{{Values: []float64{0.5, 0.25}}},
			OutputTokenLogprobsLength: proto.Uint64(4),
		},
	}}}
}

func requireScannerMatches(t *testing.T, payload []byte, want StreamItem) {
	t.Helper()
	scanned, err := ScanStreamItem(payload)
	require.NoError(t, err)
	require.Equal(t, want, scanned)
	for _, size := range chunkSizes(len(payload)) {
		got, err := scanInChunks(payload, size)
		require.NoError(t, err, "chunk size %d", size)
		require.Equal(t, want, got, "chunk size %d", size)
	}
}

func TestStreamItemScannerMatchesScanStreamItem(t *testing.T) {
	tests := []struct {
		name string
		item *sglangapiv1.GenerateStreamItem
		want StreamItem
	}{
		{
			name: "terminal_frame_with_every_field",
			item: fullTerminalItem(),
			want: StreamItem{HasFrame: true, Index: 3, HasMetaInfo: true, Finished: true, PromptTokens: 71, CompletionTokens: 64, CachedTokens: 12},
		},
		{
			name: "non_terminal_frame",
			item: &sglangapiv1.GenerateStreamItem{Item: &sglangapiv1.GenerateStreamItem_Frame{Frame: &sglangapiv1.GenerateResponse{
				Text:     "hi",
				MetaInfo: &sglangapiv1.GenerateMetaInfo{PromptTokens: 9, CompletionTokens: 1, OutputTopLogprobs: topLogprobRows(1, 4)},
			}}},
			want: StreamItem{HasFrame: true, HasMetaInfo: true, PromptTokens: 9, CompletionTokens: 1},
		},
		{
			name: "frame_without_meta_info",
			item: &sglangapiv1.GenerateStreamItem{Item: &sglangapiv1.GenerateStreamItem_Frame{Frame: &sglangapiv1.GenerateResponse{Text: "x"}}},
			want: StreamItem{HasFrame: true},
		},
		{
			name: "empty_frame",
			item: &sglangapiv1.GenerateStreamItem{Item: &sglangapiv1.GenerateStreamItem_Frame{Frame: &sglangapiv1.GenerateResponse{}}},
			want: StreamItem{HasFrame: true},
		},
		{
			name: "empty_meta_info",
			item: &sglangapiv1.GenerateStreamItem{Item: &sglangapiv1.GenerateStreamItem_Frame{Frame: &sglangapiv1.GenerateResponse{
				MetaInfo: &sglangapiv1.GenerateMetaInfo{},
			}}},
			want: StreamItem{HasFrame: true, HasMetaInfo: true},
		},
		{
			name: "empty_finish_reason",
			item: &sglangapiv1.GenerateStreamItem{Item: &sglangapiv1.GenerateStreamItem_Frame{Frame: &sglangapiv1.GenerateResponse{
				MetaInfo: &sglangapiv1.GenerateMetaInfo{FinishReason: &sglangapiv1.FinishReason{}},
			}}},
			want: StreamItem{HasFrame: true, HasMetaInfo: true, Finished: true},
		},
		{
			name: "error_item",
			item: &sglangapiv1.GenerateStreamItem{Item: &sglangapiv1.GenerateStreamItem_Error{Error: &sglangapiv1.GenerateStreamError{
				Error: &sglangapiv1.ErrorBody{Message: "boom", Code: 500},
				Index: proto.Uint32(1),
			}}},
			want: StreamItem{IsError: true},
		},
		{
			name: "empty_error_item",
			item: &sglangapiv1.GenerateStreamItem{Item: &sglangapiv1.GenerateStreamItem_Error{Error: &sglangapiv1.GenerateStreamError{}}},
			want: StreamItem{IsError: true},
		},
		{
			name: "empty_item",
			item: &sglangapiv1.GenerateStreamItem{},
			want: StreamItem{},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			payload, err := proto.Marshal(tc.item)
			require.NoError(t, err)
			requireScannerMatches(t, payload, tc.want)
		})
	}
}

func TestStreamItemScannerMatchesScanStreamItemOnRawWire(t *testing.T) {
	terminalMeta := wire(wireVarint(metaPromptTokens, 7), wireVarint(metaComplTokens, 5), wireBytes(metaFinishReason))
	tests := []struct {
		name    string
		payload []byte
		want    StreamItem
	}{
		{
			name: "unknown_fields_of_every_wire_type_at_every_level",
			payload: wire(
				wireVarint(unknownField, 1),
				wireUnknownFixed32(2),
				wireUnknownFixed64(3),
				wireBytes(unknownField, []byte("top")),
				wireBytes(itemFrame,
					wireVarint(unknownField, 4),
					wireUnknownFixed64(5),
					wireBytes(unknownField, []byte("frame")),
					wireUnknownFixed32(6),
					wireBytes(respMetaInfo,
						wireUnknownFixed32(7),
						wireBytes(unknownField, []byte("meta")),
						terminalMeta,
						wireUnknownFixed64(8),
						wireVarint(unknownField, 9),
					),
					wireVarint(protowire.MaxValidNumber, 10),
				),
				wireVarint(protowire.MaxValidNumber, 11),
			),
			want: StreamItem{HasFrame: true, HasMetaInfo: true, Finished: true, PromptTokens: 7, CompletionTokens: 5},
		},
		{
			name: "zero_length_frame_keeps_earlier_frame_fields",
			payload: wire(
				wireBytes(itemFrame, wireVarint(respIndex, 2), wireBytes(respMetaInfo, terminalMeta)),
				wireBytes(itemFrame),
			),
			want: StreamItem{HasFrame: true, Index: 2, HasMetaInfo: true, Finished: true, PromptTokens: 7, CompletionTokens: 5},
		},
		{
			name:    "zero_length_frame_clears_error",
			payload: wire(wireBytes(itemError, []byte("boom")), wireBytes(itemFrame)),
			want:    StreamItem{HasFrame: true},
		},
		{
			name: "error_after_frame_discards_frame",
			payload: wire(
				wireBytes(itemFrame, wireBytes(respMetaInfo, terminalMeta)),
				wireBytes(itemError),
			),
			want: StreamItem{IsError: true},
		},
		{
			name: "frame_after_error_discards_error",
			payload: wire(
				wireBytes(itemError, wireBytes(unknownField, []byte("boom"))),
				wireBytes(itemFrame, wireBytes(respMetaInfo, terminalMeta)),
			),
			want: StreamItem{HasFrame: true, HasMetaInfo: true, Finished: true, PromptTokens: 7, CompletionTokens: 5},
		},
		{
			name: "repeated_frames_merge",
			payload: wire(
				wireBytes(itemFrame, wireVarint(respIndex, 1), wireBytes(respMetaInfo, wireVarint(metaPromptTokens, 3))),
				wireBytes(itemFrame, wireBytes(respMetaInfo, wireVarint(metaComplTokens, 4), wireBytes(metaFinishReason))),
			),
			want: StreamItem{HasFrame: true, Index: 1, HasMetaInfo: true, Finished: true, PromptTokens: 3, CompletionTokens: 4},
		},
		{
			name: "repeated_meta_info_merges_and_last_scalar_wins",
			payload: wireBytes(itemFrame,
				wireBytes(respMetaInfo, wireVarint(metaPromptTokens, 3), wireVarint(metaCachedTokens, 2)),
				wireBytes(respMetaInfo, wireVarint(metaPromptTokens, 8), wireBytes(metaFinishReason)),
			),
			want: StreamItem{HasFrame: true, HasMetaInfo: true, Finished: true, PromptTokens: 8, CachedTokens: 2},
		},
		{
			name: "uint32_fields_truncate",
			payload: wireBytes(itemFrame,
				wireVarint(respIndex, 1<<32|5),
				wireBytes(respMetaInfo,
					wireVarint(metaPromptTokens, 1<<32|6),
					wireVarint(metaCachedTokens, 1<<33|7),
					wireVarint(metaComplTokens, 1<<40),
				),
			),
			want: StreamItem{HasFrame: true, Index: 5, HasMetaInfo: true, PromptTokens: 6, CachedTokens: 7, CompletionTokens: 1 << 40},
		},
		{
			name:    "frame_number_with_varint_type_is_ignored",
			payload: wire(wireVarint(itemFrame, 1), wireVarint(itemError, 2)),
			want:    StreamItem{},
		},
		{
			name: "finish_reason_ends_on_last_byte_of_meta_info_and_frame",
			payload: wire(
				wireBytes(itemFrame, wireVarint(respIndex, 4), wireBytes(respMetaInfo,
					wireVarint(metaPromptTokens, 7132),
					wireVarint(metaComplTokens, 64),
					wireBytes(metaFinishReason, wireBytes(unknownField, []byte("stop"))),
				)),
				wireVarint(metaPromptTokens, 99),
			),
			want: StreamItem{HasFrame: true, Index: 4, HasMetaInfo: true, Finished: true, PromptTokens: 7132, CompletionTokens: 64},
		},
		{
			name: "skipped_logprobs_end_on_last_byte_of_meta_info_and_frame",
			payload: wire(
				wireBytes(itemFrame, wireBytes(respMetaInfo,
					wireBytes(metaFinishReason),
					wireVarint(metaComplTokens, 64),
					wireBytes(metaInputTopLogprobs, bytes.Repeat([]byte{0x08, 0x01}, 300)),
				)),
				wireVarint(metaComplTokens, 99),
			),
			want: StreamItem{HasFrame: true, HasMetaInfo: true, Finished: true, CompletionTokens: 64},
		},
		{
			name: "count_ends_on_last_byte_of_meta_info_and_frame",
			payload: wire(
				wireBytes(itemFrame, wireBytes(respMetaInfo, wireBytes(metaFinishReason), wireVarint(metaCachedTokens, 300))),
				wireVarint(metaCachedTokens, 99),
			),
			want: StreamItem{HasFrame: true, HasMetaInfo: true, Finished: true, CachedTokens: 300},
		},
		{
			name: "index_ends_on_last_byte_of_frame",
			payload: wire(
				wireBytes(itemFrame, wireBytes(respMetaInfo, terminalMeta), wireVarint(respIndex, 1)),
				wireVarint(respIndex, 99),
			),
			want: StreamItem{HasFrame: true, Index: 1, HasMetaInfo: true, Finished: true, PromptTokens: 7, CompletionTokens: 5},
		},
		{
			name: "counts_before_and_after_large_arrays",
			payload: wireBytes(itemFrame, wireBytes(respMetaInfo,
				wireVarint(metaPromptTokens, 7132),
				wireBytes(metaOutputTopLogprobs, bytes.Repeat([]byte{0x01}, 70000)),
				wireVarint(metaComplTokens, 64),
				wireBytes(metaInputTopLogprobs, bytes.Repeat([]byte{0x02}, 70000)),
				wireVarint(metaCachedTokens, 12),
				wireBytes(metaFinishReason),
			)),
			want: StreamItem{HasFrame: true, HasMetaInfo: true, Finished: true, PromptTokens: 7132, CompletionTokens: 64, CachedTokens: 12},
		},
		{
			name: "encoded_counts_inside_skipped_fields_are_ignored",
			payload: wireBytes(itemFrame,
				wireBytes(respText, wireBytes(respMetaInfo, terminalMeta)),
				wireBytes(respOutputIDs, terminalMeta),
				wireBytes(respMetaInfo,
					wireBytes(metaID, terminalMeta),
					wireBytes(metaOutputTokenLogprobs, wireBytes(metaFinishReason), wireVarint(metaPromptTokens, 5)),
					wireVarint(metaComplTokens, 2),
				),
			),
			want: StreamItem{HasFrame: true, HasMetaInfo: true, CompletionTokens: 2},
		},
		{
			name: "field_four_stays_within_its_message",
			payload: wireBytes(itemFrame,
				wireBytes(respIndex),
				wireBytes(respMetaInfo, wireVarint(metaFinishReason, 6)),
			),
			want: StreamItem{HasFrame: true, HasMetaInfo: true},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			requireScannerMatches(t, tc.payload, tc.want)
		})
	}
}

func TestStreamItemScannerMatchesScanStreamItemOnEveryPrefix(t *testing.T) {
	payload, err := proto.Marshal(fullTerminalItem())
	require.NoError(t, err)
	payload = wire(payload, wireUnknownFixed64(1), wireBytes(itemFrame, wireBytes(respMetaInfo, wireVarint(metaCachedTokens, 300))))
	for end := 0; end <= len(payload); end++ {
		prefix := payload[:end]
		want, wantErr := ScanStreamItem(prefix)
		for _, size := range []int{1, 5, max(end, 1)} {
			got, err := scanInChunks(prefix, size)
			if wantErr != nil {
				require.ErrorIs(t, err, ErrMalformed, "prefix %d chunk size %d", end, size)
				require.Equal(t, StreamItem{}, got)
				continue
			}
			require.NoError(t, err, "prefix %d chunk size %d", end, size)
			require.Equal(t, want, got, "prefix %d chunk size %d", end, size)
		}
	}
}

func requireMalformed(t *testing.T, payload []byte) {
	t.Helper()
	_, err := ScanStreamItem(payload)
	require.ErrorIs(t, err, ErrMalformed)
	for _, size := range chunkSizes(len(payload)) {
		got, err := scanInChunks(payload, size)
		require.ErrorIs(t, err, ErrMalformed, "chunk size %d", size)
		require.Equal(t, StreamItem{}, got)
	}
}

func TestStreamItemScannerRejectsTruncatedPayload(t *testing.T) {
	tests := []struct {
		name    string
		payload []byte
	}{
		{name: "truncated_tag", payload: protowire.AppendTag(nil, unknownField, protowire.VarintType)[:1]},
		{name: "truncated_ten_byte_varint", payload: wire(protowire.AppendTag(nil, unknownField, protowire.VarintType), bytes.Repeat([]byte{0xff}, 9))},
		{name: "truncated_length_prefix", payload: wire(protowire.AppendTag(nil, itemFrame, protowire.BytesType), []byte{0x80})},
		{name: "truncated_fixed64", payload: wire(protowire.AppendTag(nil, unknownField, protowire.Fixed64Type), []byte{1, 2})},
		{name: "truncated_frame", payload: wireBytes(itemFrame, wireBytes(respMetaInfo, wireVarint(metaPromptTokens, 7)))[:5]},
		{
			name:    "truncated_skipped_field_with_length_near_uint32_max",
			payload: wire(protowire.AppendVarint(protowire.AppendTag(nil, unknownField, protowire.BytesType), math.MaxUint32-1), []byte("partial")),
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			requireMalformed(t, tc.payload)
		})
	}
}

func TestStreamItemScannerSkipsDeclaredLengthWithoutAllocating(t *testing.T) {
	header := protowire.AppendVarint(protowire.AppendTag(nil, unknownField, protowire.BytesType), math.MaxUint32-1)
	chunk := make([]byte, 64<<10)
	scanner := NewStreamItemScanner()
	allocs := testing.AllocsPerRun(10, func() {
		scanner.Feed(header)
		scanner.Feed(chunk)
	})
	require.Zero(t, allocs)
	_, err := scanner.Finish()
	require.ErrorIs(t, err, ErrMalformed)
}

func TestStreamItemScannerRejectsNestedLengthOnRead(t *testing.T) {
	scanner := NewStreamItemScanner()
	scanner.Feed(wireBytes(itemFrame, wireBytes(respMetaInfo)))
	require.False(t, scanner.dead)

	tag := protowire.AppendTag(nil, respMetaInfo, protowire.BytesType)
	scanner.Feed(wireBytes(itemFrame, protowire.AppendVarint(tag, 1)))
	require.True(t, scanner.dead)
}

func TestStreamItemScannerRejectsInvalidWire(t *testing.T) {
	overflow := append(bytes.Repeat([]byte{0xff}, 9), 0x02)
	tests := []struct {
		name    string
		payload []byte
	}{
		{name: "varint_overflows_on_tenth_byte", payload: wire(protowire.AppendTag(nil, unknownField, protowire.VarintType), overflow)},
		{name: "varint_longer_than_ten_bytes", payload: wire(protowire.AppendTag(nil, unknownField, protowire.VarintType), bytes.Repeat([]byte{0xff}, 10), []byte{0x01})},
		{name: "tag_overflows_on_tenth_byte", payload: overflow},
		{name: "field_number_above_int32", payload: wire(bytes.Repeat([]byte{0xff}, 9), []byte{0x01, 0x00})},
		{name: "field_number_zero", payload: wireVarint(0, 1)},
		{name: "wire_type_six", payload: wire(protowire.AppendVarint(nil, uint64(unknownField)<<3|6), []byte{0x00})},
		{name: "wire_type_seven", payload: wire(protowire.AppendVarint(nil, uint64(unknownField)<<3|7), []byte{0x00})},
		{name: "end_group_wire_type", payload: protowire.AppendTag(nil, unknownField, protowire.EndGroupType)},
		{name: "end_group_inside_meta_info", payload: wireBytes(itemFrame, wireBytes(respMetaInfo, protowire.AppendTag(nil, unknownField, protowire.EndGroupType)))},
		{name: "field_number_zero_inside_frame", payload: wireBytes(itemFrame, wireVarint(0, 1))},
		{name: "wire_type_six_inside_meta_info", payload: wireBytes(itemFrame, wireBytes(respMetaInfo, protowire.AppendVarint(nil, uint64(unknownField)<<3|6), []byte{0x00}))},
		{name: "overflow_inside_meta_info", payload: wireBytes(itemFrame, wireBytes(respMetaInfo, protowire.AppendTag(nil, metaPromptTokens, protowire.VarintType), overflow))},
		{
			name: "meta_info_longer_than_frame",
			payload: wireBytes(itemFrame,
				protowire.AppendTag(nil, respMetaInfo, protowire.BytesType),
				protowire.AppendVarint(nil, 50),
				[]byte{0x10, 0x01},
			),
		},
		{
			name: "varint_crosses_end_of_meta_info",
			payload: wire(
				wireBytes(itemFrame,
					wireBytes(respMetaInfo, protowire.AppendTag(nil, metaPromptTokens, protowire.VarintType), []byte{0x81}),
					[]byte{0x01},
				),
				wireVarint(unknownField, 1),
			),
		},
		{
			name: "tag_crosses_end_of_meta_info",
			payload: wire(
				wireBytes(itemFrame,
					wireBytes(respMetaInfo, protowire.AppendTag(nil, unknownField, protowire.VarintType)[:1]),
					protowire.AppendTag(nil, unknownField, protowire.VarintType)[1:],
					[]byte{0x01},
				),
				wireVarint(unknownField, 1),
			),
		},
		{name: "fixed64_longer_than_meta_info", payload: wireBytes(itemFrame, wireBytes(respMetaInfo, protowire.AppendTag(nil, unknownField, protowire.Fixed64Type), []byte{1, 2, 3}))},
		{name: "fixed32_longer_than_frame", payload: wireBytes(itemFrame, protowire.AppendTag(nil, unknownField, protowire.Fixed32Type), []byte{1})},
		{
			name: "length_near_uint32_max_inside_meta_info",
			payload: wireBytes(itemFrame, wireBytes(respMetaInfo,
				protowire.AppendVarint(protowire.AppendTag(nil, metaFinishReason, protowire.BytesType), math.MaxUint32-1),
				[]byte{0x00},
			)),
		},
		{
			name: "meta_info_overruns_frame_into_outer_fields",
			payload: wire(
				wireBytes(itemFrame,
					protowire.AppendTag(nil, respMetaInfo, protowire.BytesType),
					protowire.AppendVarint(nil, 4),
					wireVarint(metaPromptTokens, 7),
				),
				wireVarint(metaComplTokens, 5),
				wireVarint(unknownField, 1),
			),
		},
		{
			name: "text_overruns_frame_into_outer_fields",
			payload: wire(
				wireBytes(itemFrame,
					protowire.AppendTag(nil, respText, protowire.BytesType),
					protowire.AppendVarint(nil, 5),
					[]byte("ab"),
				),
				wireVarint(unknownField, 1),
				wireVarint(unknownField, 2),
			),
		},
		{
			name: "finish_reason_overruns_meta_info_into_frame_fields",
			payload: wire(
				wireBytes(itemFrame,
					wireBytes(respMetaInfo,
						protowire.AppendTag(nil, metaFinishReason, protowire.BytesType),
						protowire.AppendVarint(nil, 4),
						[]byte{0x08, 0x01},
					),
					wireVarint(respIndex, 3),
				),
				wireVarint(respIndex, 9),
				wireVarint(unknownField, 1),
			),
		},
		{
			name: "fixed32_overruns_frame_into_outer_fields",
			payload: wire(
				wireBytes(itemFrame, protowire.AppendTag(nil, unknownField, protowire.Fixed32Type), []byte{0x01}),
				wireVarint(unknownField, 1),
				wireVarint(unknownField, 2),
			),
		},
		{
			name: "fixed64_overruns_frame_into_outer_fields",
			payload: wire(
				wireBytes(itemFrame, protowire.AppendTag(nil, unknownField, protowire.Fixed64Type), []byte{0x01}),
				wireVarint(unknownField, 1),
				wireVarint(unknownField, 300),
				wireVarint(unknownField, 2),
			),
		},
		{
			name: "fixed64_overruns_meta_info_into_outer_fields",
			payload: wire(
				wireBytes(itemFrame, wireBytes(respMetaInfo, protowire.AppendTag(nil, unknownField, protowire.Fixed64Type), []byte{1, 2, 3})),
				wireVarint(unknownField, 1),
				wireVarint(respIndex, 2),
				wireVarint(unknownField, 3),
			),
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			requireMalformed(t, tc.payload)

			scanner := NewStreamItemScanner()
			scanner.Feed(tc.payload)
			_, err := scanner.Finish()
			require.ErrorIs(t, err, ErrMalformed)
			scanner.Feed(wireBytes(itemFrame, wireBytes(respMetaInfo, wireVarint(metaPromptTokens, 3))))
			scanner.Feed(nil)
			got, err := scanner.Finish()
			require.ErrorIs(t, err, ErrMalformed)
			require.Equal(t, StreamItem{}, got)
		})
	}
}

func TestStreamItemScannerRejectsGroups(t *testing.T) {
	group := wire(
		protowire.AppendTag(nil, unknownField, protowire.StartGroupType),
		wireVarint(1, 5),
		protowire.AppendTag(nil, unknownField, protowire.EndGroupType),
	)
	tests := []struct {
		name    string
		payload []byte
	}{
		{name: "group_in_item", payload: wire(group, wireBytes(itemFrame))},
		{name: "group_in_frame", payload: wireBytes(itemFrame, group)},
		{name: "group_in_meta_info", payload: wireBytes(itemFrame, wireBytes(respMetaInfo, group, wireBytes(metaFinishReason)))},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, err := ScanStreamItem(tc.payload)
			require.NoError(t, err)
			for _, size := range chunkSizes(len(tc.payload)) {
				_, err := scanInChunks(tc.payload, size)
				require.ErrorIs(t, err, ErrMalformed, "chunk size %d", size)
			}
		})
	}
}

func TestStreamItemScannerFinishIsRepeatable(t *testing.T) {
	payload, err := proto.Marshal(fullTerminalItem())
	require.NoError(t, err)
	scanner := NewStreamItemScanner()
	scanner.Feed(payload)
	first, err := scanner.Finish()
	require.NoError(t, err)
	scanner.Feed(nil)
	second, err := scanner.Finish()
	require.NoError(t, err)
	require.Equal(t, first, second)
	require.Equal(t, StreamItem{HasFrame: true, Index: 3, HasMetaInfo: true, Finished: true, PromptTokens: 71, CompletionTokens: 64, CachedTokens: 12}, second)
}

func TestStreamItemScannerLargeTerminalFrame(t *testing.T) {
	payload, err := proto.Marshal(&sglangapiv1.GenerateStreamItem{Item: &sglangapiv1.GenerateStreamItem_Frame{Frame: &sglangapiv1.GenerateResponse{
		Text:      strings.Repeat("a", 256),
		OutputIds: tokenIDs(make([]int64, 64)...),
		MetaInfo: &sglangapiv1.GenerateMetaInfo{
			PromptTokens:        7132,
			OutputTokenLogprobs: logprobEntries(64),
			InputTopLogprobs:    topLogprobRows(7132, 40),
			OutputTopLogprobs:   topLogprobRows(64, 40),
			CompletionTokens:    64,
			CachedTokens:        12,
			FinishReason:        stopReason(),
		},
	}}})
	require.NoError(t, err)
	require.Greater(t, len(payload), 4<<20)
	want := StreamItem{HasFrame: true, HasMetaInfo: true, Finished: true, PromptTokens: 7132, CompletionTokens: 64, CachedTokens: 12}

	scanned, err := ScanStreamItem(payload)
	require.NoError(t, err)
	require.Equal(t, want, scanned)
	for _, size := range []int{1, 7, 4096, 64 << 10, 1 << 20, len(payload) - 1, len(payload)} {
		got, err := scanInChunks(payload, size)
		require.NoError(t, err, "chunk size %d", size)
		require.Equal(t, want, got, "chunk size %d", size)
	}

	const runs = 5
	scanners := make([]StreamItemScanner, runs+1)
	next := 0
	allocs := testing.AllocsPerRun(runs, func() {
		scanner := &scanners[next]
		next++
		for start := 0; start < len(payload); start += 64 << 10 {
			scanner.Feed(payload[start:min(start+64<<10, len(payload))])
		}
	})
	require.Zero(t, allocs)
	for i := range scanners {
		got, err := scanners[i].Finish()
		require.NoError(t, err)
		require.Equal(t, want, got)
	}
}

func TestStreamItemScannerLargeErrorItem(t *testing.T) {
	payload, err := proto.Marshal(&sglangapiv1.GenerateStreamItem{Item: &sglangapiv1.GenerateStreamItem_Error{Error: &sglangapiv1.GenerateStreamError{
		Error: &sglangapiv1.ErrorBody{Message: strings.Repeat("e", 5<<20), Code: 500},
	}}})
	require.NoError(t, err)
	for _, size := range []int{64 << 10, 1 << 20, len(payload)} {
		got, err := scanInChunks(payload, size)
		require.NoError(t, err, "chunk size %d", size)
		require.Equal(t, StreamItem{IsError: true}, got, "chunk size %d", size)
	}
}

func BenchmarkStreamItemScanner(b *testing.B) {
	item := fullTerminalItem()
	item.GetFrame().MetaInfo.InputTopLogprobs = topLogprobRows(7132, 40)
	payload, err := proto.Marshal(item)
	require.NoError(b, err)
	b.SetBytes(int64(len(payload)))
	b.ReportAllocs()
	for b.Loop() {
		if _, err := scanInChunks(payload, 64<<10); err != nil {
			b.Fatal(err)
		}
	}
}
