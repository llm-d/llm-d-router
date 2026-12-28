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

package engine

import (
	"bytes"
	"context"
	"maps"
	"runtime"
	"strings"
	"testing"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	sglangapiv1 "github.com/llm-d/llm-d-router/pkg/common/grpc/sglang/gen/apiv1"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/sglanggrpc"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vllmgrpc"
	pb "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vllmgrpc/api/gen"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
)

const (
	salvagePromptTokens = 7132
	salvageCachedTokens = 12
	maxSmallFrameLen    = 1024
)

type recordingSGLangParser struct {
	*sglanggrpc.SGLangGRPCParser
	sizes   []int
	parsed  []*fwkrh.ParsedResponse
	samples []map[int]int
}

func (p *recordingSGLangParser) ParseResponse(ctx context.Context, body []byte, headers map[string]string, endOfStream bool) (*fwkrh.ParsedResponse, error) {
	p.sizes = append(p.sizes, len(body))
	res, err := p.SGLangGRPCParser.ParseResponse(ctx, body, headers, endOfStream)
	if res != nil {
		p.parsed = append(p.parsed, res)
		p.samples = append(p.samples, maps.Clone(res.SampleCompletionTokens))
	}
	return res, err
}

func newGRPCSession(parser fwkrh.Parser, path string, streaming bool) *Session {
	return &Session{
		deps: &SessionDeps{
			ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{parser}, logr.Discard()),
			Director:       &noopDirector{},
		},
		RequestContext: requestcontrol.RequestContext{
			Request:              &requestcontrol.Request{Headers: map[string]string{":path": path}},
			Response:             &requestcontrol.Response{Headers: map[string]string{reqcommon.HeaderContentType: grpcframe.MediaType + "+proto"}},
			SchedulingRequest:    &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID},
			ModelServerStreaming: streaming,
		},
	}
}

func newSGLangGRPCSession(streaming bool) *Session {
	return newGRPCSession(sglanggrpc.NewSGLangGRPCParser(), sglangapiv1.SglangService_Generate_FullMethodName, streaming)
}

func stopFinishReason() *sglangapiv1.FinishReason {
	return &sglangapiv1.FinishReason{Kind: &sglangapiv1.FinishReason_Stop{Stop: &sglangapiv1.FinishStop{}}}
}

func inputTopLogprobRows() []*sglangapiv1.NullableTopLogprobs {
	entries := make([]*sglangapiv1.LogprobEntry, 40)
	for i := range entries {
		entries[i] = &sglangapiv1.LogprobEntry{Logprob: proto.Float64(-1.25), TokenId: int64(1000 + i), Text: proto.String("tok")}
	}
	row := &sglangapiv1.NullableTopLogprobs{Row: &sglangapiv1.TopLogprobRow{Entries: entries}}
	rows := make([]*sglangapiv1.NullableTopLogprobs, salvagePromptTokens)
	for i := range rows {
		rows[i] = row
	}
	return rows
}

func marshalFrame(t *testing.T, item *sglangapiv1.GenerateStreamItem) []byte {
	t.Helper()
	framed, err := grpcframe.MarshalProto(item)
	require.NoError(t, err)
	return framed
}

func responseItem(resp *sglangapiv1.GenerateResponse) *sglangapiv1.GenerateStreamItem {
	return &sglangapiv1.GenerateStreamItem{Item: &sglangapiv1.GenerateStreamItem_Frame{Frame: resp}}
}

func terminalMetaInfo(completion uint64) *sglangapiv1.GenerateMetaInfo {
	return &sglangapiv1.GenerateMetaInfo{
		PromptTokens:     salvagePromptTokens,
		CompletionTokens: completion,
		CachedTokens:     salvageCachedTokens,
		FinishReason:     stopFinishReason(),
	}
}

func oversizedTerminalFrame(t *testing.T, index uint32, completion uint64) []byte {
	t.Helper()
	meta := terminalMetaInfo(completion)
	meta.InputTopLogprobs = inputTopLogprobRows()
	framed := marshalFrame(t, responseItem(&sglangapiv1.GenerateResponse{Index: proto.Uint32(index), MetaInfo: meta}))
	require.Greater(t, len(framed)-grpcframe.HeaderLen, maxGRPCFrameBytes)
	return framed
}

func oversizedNonTerminalFrame(t *testing.T) []byte {
	t.Helper()
	meta := &sglangapiv1.GenerateMetaInfo{PromptTokens: salvagePromptTokens, CompletionTokens: 1, InputTopLogprobs: inputTopLogprobRows()}
	framed := marshalFrame(t, responseItem(&sglangapiv1.GenerateResponse{Text: "hi", MetaInfo: meta}))
	require.Greater(t, len(framed)-grpcframe.HeaderLen, maxGRPCFrameBytes)
	return framed
}

func smallTerminalFrame(t *testing.T, index uint32, completion uint64) []byte {
	t.Helper()
	framed := marshalFrame(t, responseItem(&sglangapiv1.GenerateResponse{Index: proto.Uint32(index), MetaInfo: terminalMetaInfo(completion)}))
	require.Less(t, len(framed), maxSmallFrameLen)
	return framed
}

func smallNonTerminalFrame(t *testing.T) []byte {
	t.Helper()
	framed := marshalFrame(t, responseItem(&sglangapiv1.GenerateResponse{
		Text:     "hi",
		MetaInfo: &sglangapiv1.GenerateMetaInfo{PromptTokens: salvagePromptTokens, CompletionTokens: 1},
	}))
	require.Less(t, len(framed), maxSmallFrameLen)
	return framed
}

func paddedTerminalFrame(t *testing.T, payloadLen int) []byte {
	t.Helper()
	resp := &sglangapiv1.GenerateResponse{MetaInfo: terminalMetaInfo(64)}
	item := responseItem(resp)
	resp.Text = strings.Repeat("a", payloadLen)
	resp.Text = resp.Text[:payloadLen-(proto.Size(item)-payloadLen)]
	framed := marshalFrame(t, item)
	require.Equal(t, payloadLen, len(framed)-grpcframe.HeaderLen)
	return framed
}

func oversizedErrorFrame(t *testing.T) []byte {
	t.Helper()
	framed := marshalFrame(t, &sglangapiv1.GenerateStreamItem{Item: &sglangapiv1.GenerateStreamItem_Error{Error: &sglangapiv1.GenerateStreamError{
		Error: &sglangapiv1.ErrorBody{Message: strings.Repeat("e", maxGRPCFrameBytes+1), Code: 500},
	}}})
	require.Greater(t, len(framed)-grpcframe.HeaderLen, maxGRPCFrameBytes)
	return framed
}

func joinFrames(frames ...[]byte) []byte {
	return bytes.Join(frames, nil)
}

func splitEvery(b []byte, size int) [][]byte {
	var parts [][]byte
	for start := 0; start < len(b); start += size {
		parts = append(parts, b[start:min(start+size, len(b))])
	}
	return parts
}

func splitAt(b []byte, cuts ...int) [][]byte {
	parts := make([][]byte, 0, len(cuts)+1)
	start := 0
	for _, cut := range cuts {
		parts = append(parts, b[start:cut])
		start = cut
	}
	return append(parts, b[start:])
}

func handleStreamParts(t *testing.T, s *Session, parts [][]byte) {
	t.Helper()
	for _, part := range parts {
		s.handleResponseBody(t.Context(), part, false)
		require.Less(t, len(s.grpcFrameCarry), maxSmallFrameLen)
	}
}

func salvagedUsage(completion int) fwkrequest.Usage {
	return fwkrequest.Usage{
		PromptTokens:       salvagePromptTokens,
		CompletionTokens:   completion,
		TotalTokens:        salvagePromptTokens + completion,
		PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: salvageCachedTokens},
	}
}

func requireGRPCSalvageIdle(t *testing.T, s *Session) {
	t.Helper()
	require.Nil(t, s.grpcSkip)
	require.Empty(t, s.grpcFrameCarry)
}

func TestSessionFitsAllocatorSizeClass(t *testing.T) {
	result := testing.Benchmark(BenchmarkNewSession)
	require.Equal(t, int64(1), result.AllocsPerOp())
	require.LessOrEqual(t, result.AllocedBytesPerOp(), int64(1024))
}

func BenchmarkNewSession(b *testing.B) {
	deps := &SessionDeps{}
	ctx := b.Context()
	b.ReportAllocs()
	var session *Session
	for b.Loop() {
		session = newSession(ctx, deps)
	}
	runtime.KeepAlive(session)
}

func TestHandleResponseBody_SalvagesOversizedGRPCFrame(t *testing.T) {
	small := smallNonTerminalFrame(t)
	stream := joinFrames(small, oversizedTerminalFrame(t, 0, 64))
	tests := []struct {
		name  string
		parts [][]byte
	}{
		{name: "one_mib_chunks", parts: splitEvery(stream, 1<<20)},
		{name: "sixty_four_kib_chunks", parts: splitEvery(stream, 64<<10)},
		{name: "split_inside_header_and_payload", parts: splitAt(stream, len(small)+3, len(small)+grpcframe.HeaderLen+100, 3<<20)},
		{name: "single_chunk", parts: [][]byte{stream}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			s := newSGLangGRPCSession(true)
			handleStreamParts(t, s, tc.parts)
			require.Equal(t, salvagedUsage(64), s.Usage)
			require.Equal(t, 2, s.StreamedEvents)

			s.handleResponseBody(t.Context(), nil, true)
			require.Equal(t, salvagedUsage(64), s.Usage)
			require.Equal(t, 2, s.StreamedEvents)
			requireGRPCSalvageIdle(t, s)
		})
	}
}

func TestHandleResponseBody_KeepsScannerAcrossChunks(t *testing.T) {
	frame := oversizedTerminalFrame(t, 0, 64)
	s := newSGLangGRPCSession(true)

	s.handleResponseBody(t.Context(), frame[:1<<20], false)
	require.NotNil(t, s.grpcSkip)
	require.NotNil(t, s.grpcSkip.scanner)
	require.Equal(t, uint64(len(frame)-1<<20), s.grpcSkip.remaining)
	require.Empty(t, s.grpcFrameCarry)
	require.Equal(t, fwkrequest.Usage{}, s.Usage)

	s.handleResponseBody(t.Context(), frame[1<<20:], false)
	require.Equal(t, salvagedUsage(64), s.Usage)
	require.Equal(t, 1, s.StreamedEvents)
	requireGRPCSalvageIdle(t, s)
}

func TestHandleResponseBody_SalvagesOversizedGRPCFrameWithoutStreaming(t *testing.T) {
	frame := oversizedTerminalFrame(t, 0, 64)

	t.Run("buffered_body_chunks", func(t *testing.T) {
		s := newSGLangGRPCSession(false)
		out, _ := s.OnResponseBodyChunk(t.Context(), frame[:1<<20], false)
		require.Nil(t, out)
		out, _ = s.OnResponseBodyChunk(t.Context(), frame[1<<20:], true)
		require.True(t, bytes.Equal(frame, out))
		require.Equal(t, salvagedUsage(64), s.Usage)
		require.Equal(t, 1, s.StreamedEvents)
		requireGRPCSalvageIdle(t, s)
	})

	t.Run("single_call", func(t *testing.T) {
		s := newSGLangGRPCSession(false)
		s.handleResponseBody(t.Context(), frame, true)
		require.Equal(t, salvagedUsage(64), s.Usage)
		require.Equal(t, 1, s.StreamedEvents)
		requireGRPCSalvageIdle(t, s)
	})
}

func TestHandleResponseBody_MergesSalvagedGRPCSamples(t *testing.T) {
	smallFirst := smallTerminalFrame(t, 0, 5)
	oversizedSecond := oversizedTerminalFrame(t, 1, 64)
	oversizedFirst := oversizedTerminalFrame(t, 0, 32)
	smallSecond := smallTerminalFrame(t, 1, 5)
	everyFrameOversized := joinFrames(oversizedFirst, oversizedSecond)
	normalMeta := terminalMetaInfo(5)
	normalMeta.PromptTokens, normalMeta.CachedTokens = 19, 3
	normal := marshalFrame(t, responseItem(&sglangapiv1.GenerateResponse{MetaInfo: normalMeta}))
	completionOnly := marshalFrame(t, responseItem(&sglangapiv1.GenerateResponse{MetaInfo: &sglangapiv1.GenerateMetaInfo{CompletionTokens: 7, FinishReason: stopFinishReason()}}))
	normalLast := joinFrames(oversizedFirst, normal)
	oversizedLast := joinFrames(normal, oversizedFirst)
	lastUsage := fwkrequest.Usage{PromptTokens: 19, CompletionTokens: 5, TotalTokens: 24, PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 3}}
	tests := []struct {
		name  string
		parts [][]byte
		want  fwkrequest.Usage
	}{
		{name: "same_index_completion_only_last", parts: [][]byte{joinFrames(oversizedFirst, completionOnly)}, want: salvagedUsage(7)},
		{name: "same_index_completion_only_last_split", parts: [][]byte{oversizedFirst, completionOnly}, want: salvagedUsage(7)},
		{name: "same_index_normal_last", parts: [][]byte{normalLast}, want: lastUsage},
		{name: "same_index_normal_last_split", parts: [][]byte{oversizedFirst, normal}, want: lastUsage},
		{name: "same_index_normal_last_carried", parts: splitAt(normalLast, 3, 1<<20), want: lastUsage},
		{name: "same_index_oversized_last", parts: [][]byte{oversizedLast}, want: salvagedUsage(32)},
		{name: "same_index_oversized_last_split", parts: [][]byte{normal, oversizedFirst}, want: salvagedUsage(32)},
		{name: "small_then_oversized_terminal_frames", parts: [][]byte{joinFrames(smallFirst, oversizedSecond)}, want: salvagedUsage(69)},
		{name: "oversized_then_small_terminal_frames", parts: [][]byte{joinFrames(oversizedFirst, smallSecond)}, want: salvagedUsage(37)},
		{name: "every_frame_oversized_in_one_chunk", parts: [][]byte{everyFrameOversized}, want: salvagedUsage(96)},
		{name: "every_frame_oversized_across_chunks", parts: splitEvery(everyFrameOversized, 1<<20), want: salvagedUsage(96)},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			parser := &recordingSGLangParser{SGLangGRPCParser: sglanggrpc.NewSGLangGRPCParser()}
			s := newGRPCSession(parser, sglangapiv1.SglangService_Generate_FullMethodName, true)
			handleStreamParts(t, s, tc.parts)
			require.Equal(t, tc.want, s.Usage)
			require.Equal(t, 2, s.StreamedEvents)

			s.handleResponseBody(t.Context(), nil, true)
			require.Equal(t, tc.want, s.Usage)
			require.Equal(t, 2, s.StreamedEvents)
			requireGRPCSalvageIdle(t, s)
			require.NotEmpty(t, parser.parsed)
			s.sampleCompletionTokens[0] = 99
			for i, parsed := range parser.parsed {
				require.Equal(t, parser.samples[i], parsed.SampleCompletionTokens)
			}
		})
	}
}

func TestHandleResponseBody_GRPCFrameAtLimit(t *testing.T) {
	parser := &recordingSGLangParser{SGLangGRPCParser: sglanggrpc.NewSGLangGRPCParser()}
	s := newGRPCSession(parser, sglangapiv1.SglangService_Generate_FullMethodName, true)
	frame := paddedTerminalFrame(t, 4<<20)
	s.handleResponseBody(t.Context(), frame, true)
	require.Equal(t, []int{len(frame)}, parser.sizes)
	require.Equal(t, salvagedUsage(64), s.Usage)
	require.Equal(t, 1, s.StreamedEvents)
	requireGRPCSalvageIdle(t, s)
}

func TestHandleResponseBody_OversizedGRPCFrameBoundaries(t *testing.T) {
	tests := []struct {
		name       string
		stream     []byte
		wantUsage  fwkrequest.Usage
		wantEvents int
	}{
		{name: "empty_terminal_after_salvaged", stream: joinFrames(paddedTerminalFrame(t, maxGRPCFrameBytes+1), marshalFrame(t, responseItem(&sglangapiv1.GenerateResponse{MetaInfo: &sglangapiv1.GenerateMetaInfo{FinishReason: stopFinishReason()}}))), wantUsage: salvagedUsage(64), wantEvents: 2},
		{name: "empty_after_salvaged", stream: joinFrames(paddedTerminalFrame(t, maxGRPCFrameBytes+1), make([]byte, grpcframe.HeaderLen)), wantUsage: salvagedUsage(64), wantEvents: 1},
		{name: "frame_over_limit_is_salvaged", stream: paddedTerminalFrame(t, maxGRPCFrameBytes+1), wantUsage: salvagedUsage(64), wantEvents: 1},
		{name: "oversized_non_terminal_then_small_terminal", stream: joinFrames(oversizedNonTerminalFrame(t), smallTerminalFrame(t, 0, 64)), wantUsage: salvagedUsage(64), wantEvents: 2},
		{name: "oversized_frames_in_one_chunk", stream: joinFrames(oversizedNonTerminalFrame(t), oversizedTerminalFrame(t, 0, 64)), wantUsage: salvagedUsage(64), wantEvents: 2},
		{name: "oversized_error_item", stream: oversizedErrorFrame(t), wantUsage: fwkrequest.Usage{}, wantEvents: 0},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			s := newSGLangGRPCSession(true)
			handleStreamParts(t, s, [][]byte{tc.stream})
			s.handleResponseBody(t.Context(), nil, true)
			require.Equal(t, tc.wantUsage, s.Usage)
			require.Equal(t, tc.wantEvents, s.StreamedEvents)
			requireGRPCSalvageIdle(t, s)
		})
	}
}

func TestHandleResponseBody_OversizedGRPCFrameTruncatedAtEndOfStream(t *testing.T) {
	frame := oversizedTerminalFrame(t, 0, 64)
	tests := []struct {
		name  string
		first []byte
		last  []byte
	}{
		{name: "truncated_after_carry_across_chunks", first: frame[:1<<20], last: frame[1<<20 : 2<<20]},
		{name: "truncated_inside_final_chunk", first: nil, last: frame[:2<<20]},
		{name: "truncated_one_byte_short", first: frame[:1<<20], last: frame[1<<20 : len(frame)-1]},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			s := newSGLangGRPCSession(true)
			s.handleResponseBody(t.Context(), tc.first, false)
			s.handleResponseBody(t.Context(), tc.last, true)
			require.Equal(t, fwkrequest.Usage{}, s.Usage)
			require.Zero(t, s.StreamedEvents)
			requireGRPCSalvageIdle(t, s)
		})
	}
}

func TestHandleResponseBody_OversizedGRPCFrameWithoutSalvagerIsSkipped(t *testing.T) {
	frame := oversizedTerminalFrame(t, 0, 64)
	s := newGRPCSession(vllmgrpc.NewVllmGRPCParser(), pb.VllmEngine_Generate_FullMethodName, true)
	parser, err := s.deps.ParserRegistry.Resolve(pb.VllmEngine_Generate_FullMethodName)
	require.NoError(t, err)
	_, salvages := parser.(fwkrh.OversizedGRPCUsageSalvager)
	require.False(t, salvages)

	s.handleResponseBody(t.Context(), frame[:1<<20], false)
	require.NotNil(t, s.grpcSkip)
	require.Nil(t, s.grpcSkip.scanner)
	require.Equal(t, uint64(len(frame)-1<<20), s.grpcSkip.remaining)

	s.handleResponseBody(t.Context(), frame[1<<20:], true)
	require.Equal(t, fwkrequest.Usage{}, s.Usage)
	require.Zero(t, s.StreamedEvents)
	requireGRPCSalvageIdle(t, s)
}

func TestHandleResponseBody_GRPCCorruptionKeepsSalvagedFrames(t *testing.T) {
	frame := oversizedTerminalFrame(t, 0, 64)
	compressed := []byte{1, 0, 0, 0, 3, 'a', 'b', 'c'}
	stream := joinFrames(frame, compressed)
	tests := []struct {
		name  string
		parts [][]byte
	}{
		{name: "complete_frame_then_compressed_frame", parts: [][]byte{stream}},
		{name: "carried_frame_then_compressed_frame", parts: splitAt(stream, 1<<20)},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			s := newSGLangGRPCSession(true)
			handleStreamParts(t, s, tc.parts)
			require.True(t, s.grpcStreamCorrupted)
			require.Nil(t, s.grpcSkip)

			s.handleResponseBody(t.Context(), smallTerminalFrame(t, 0, 99), true)
			require.Equal(t, salvagedUsage(64), s.Usage)
			require.Equal(t, 1, s.StreamedEvents)
			require.Nil(t, s.grpcSkip)
		})
	}
}
