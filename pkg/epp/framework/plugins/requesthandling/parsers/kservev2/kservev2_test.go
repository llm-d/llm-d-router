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

package kservev2

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"math"
	"runtime"
	"slices"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/encoding/protowire"
	"k8s.io/utils/ptr"
	v1 "sigs.k8s.io/gateway-api-inference-extension/api/v1"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/protoscan"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/inflightload"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/prefixhash"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/requestheader/outlenbucket"
)

const (
	testModelInferPath       = "/inference.GRPCInferenceService/ModelInfer"
	testModelStreamInferPath = "/inference.GRPCInferenceService/ModelStreamInfer"
)

func pbBytes(d []byte, n protowire.Number, b []byte) []byte {
	return protowire.AppendBytes(protowire.AppendTag(d, n, protowire.BytesType), b)
}
func pbStr(d []byte, n protowire.Number, s string) []byte {
	return protowire.AppendString(protowire.AppendTag(d, n, protowire.BytesType), s)
}
func pbVar(d []byte, n protowire.Number, v uint64) []byte {
	return protowire.AppendVarint(protowire.AppendTag(d, n, protowire.VarintType), v)
}

func pbPacked(d []byte, n protowire.Number, vals ...uint64) []byte {
	var buf []byte
	for _, v := range vals {
		buf = protowire.AppendVarint(buf, v)
	}
	return pbBytes(d, n, buf)
}

func pbTensor(name, dt string, shape []int64, contents ...[]byte) []byte {
	var b []byte
	if name != "" {
		b = pbStr(b, fieldInputTensorName, name)
	}
	if dt != "" {
		b = pbStr(b, fieldInputTensorDatatype, dt)
	}
	if len(shape) > 0 {
		u := make([]uint64, len(shape))
		for i, d := range shape {
			u[i] = uint64(d)
		}
		b = pbPacked(b, fieldInputTensorShape, u...)
	}
	for _, c := range contents {
		b = pbBytes(b, fieldInputTensorContents, c)
	}
	return b
}

func pbReq(model string, inputs, raws [][]byte) []byte {
	var b []byte
	if model != "" {
		b = pbStr(b, fieldModelInferReqModelName, model)
	}
	for _, in := range inputs {
		b = pbBytes(b, fieldModelInferReqInputs, in)
	}
	for _, raw := range raws {
		b = pbBytes(b, fieldModelInferReqRawInputContents, raw)
	}
	return b
}

func pbSingle(name, dt string, shape []int64, raw []byte, contents ...[]byte) []byte {
	var raws [][]byte
	if raw != nil {
		raws = [][]byte{raw}
	}
	return pbReq("m", [][]byte{pbTensor(name, dt, shape, contents...)}, raws)
}

func mustFrame(t testing.TB, payload []byte) []byte {
	t.Helper()
	framed, err := grpcframe.FramePayload(payload)
	require.NoError(t, err)
	return framed
}

func rawInts(width int, vals ...uint64) []byte {
	buf := make([]byte, len(vals)*width)
	for i, v := range vals {
		switch off := i * width; width {
		case 1:
			buf[off] = byte(v)
		case 2:
			binary.LittleEndian.PutUint16(buf[off:], uint16(v))
		case 4:
			binary.LittleEndian.PutUint32(buf[off:], uint32(v))
		case 8:
			binary.LittleEndian.PutUint64(buf[off:], v)
		}
	}
	return buf
}

func rawBytes(items ...string) []byte {
	buf := make([]byte, 0, len(items)*8)
	for _, s := range items {
		buf = append(binary.LittleEndian.AppendUint32(buf, uint32(len(s))), s...)
	}
	return buf
}

func pbStreamResp(errMsg string, inferResp []byte, hasInfer bool) []byte {
	var b []byte
	if errMsg != "" {
		b = pbStr(b, fieldStreamRespErrorMessage, errMsg)
	}
	if hasInfer {
		b = pbBytes(b, fieldStreamRespInferResponse, inferResp)
	}
	return b
}

func measureTotalAlloc(fn func()) uint64 {
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	fn()
	runtime.ReadMemStats(&after)
	return after.TotalAlloc - before.TotalAlloc
}

func TestKServeV2Parser_DescriptorLiteralFixtures(t *testing.T) {
	t.Parallel()
	parser, ctx := NewKServeV2Parser(), t.Context()
	// Hardcoded descriptor wire bytes independent of production field constants.
	for _, tc := range []struct {
		name, path, wantText string
		payload              []byte
		wantStream           bool
		wantIDs              []uint32
	}{
		{"typed_int64", testModelInferPath, "", []byte{0x0a, 0x01, 'm', 0x2a, 0x1c, 0x0a, 0x09, 'i', 'n', 'p', 'u', 't', '_', 'i', 'd', 's', 0x12, 0x05, 'I', 'N', 'T', '6', '4', 0x1a, 0x02, 0x01, 0x02, 0x2a, 0x04, 0x1a, 0x02, 0x0b, 0x16}, false, []uint32{11, 22}},
		{"raw_int32_stream", testModelStreamInferPath, "", []byte{0x0a, 0x01, 'm', 0x2a, 0x16, 0x0a, 0x09, 'i', 'n', 'p', 'u', 't', '_', 'i', 'd', 's', 0x12, 0x05, 'I', 'N', 'T', '3', '2', 0x1a, 0x02, 0x01, 0x02, 0x3a, 0x08, 0x0a, 0x00, 0x00, 0x00, 0x14, 0x00, 0x00, 0x00}, true, []uint32{10, 20}},
		{"shape_batch_clears", testModelInferPath, "", []byte{0x0a, 0x01, 'm', 0x2a, 0x1e, 0x0a, 0x09, 'i', 'n', 'p', 'u', 't', '_', 'i', 'd', 's', 0x12, 0x05, 'I', 'N', 'T', '3', '2', 0x1a, 0x02, 0x02, 0x02, 0x2a, 0x06, 0x12, 0x04, 0x01, 0x02, 0x03, 0x04}, false, nil},
		{"int32_field2", testModelInferPath, "", []byte{0x0a, 0x01, 'm', 0x2a, 0x18, 0x0a, 0x09, 'i', 'n', 'p', 'u', 't', '_', 'i', 'd', 's', 0x12, 0x05, 'I', 'N', 'T', '3', '2', 0x2a, 0x04, 0x12, 0x02, 0x15, 0x2a}, false, []uint32{21, 42}},
		{"uint32_field4", testModelInferPath, "", []byte{0x0a, 0x01, 'm', 0x2a, 0x19, 0x0a, 0x09, 'i', 'n', 'p', 'u', 't', '_', 'i', 'd', 's', 0x12, 0x06, 'U', 'I', 'N', 'T', '3', '2', 0x2a, 0x04, 0x22, 0x02, 0x1f, 0x20}, false, []uint32{31, 32}},
		{"uint64_field5", testModelInferPath, "", []byte{0x0a, 0x01, 'm', 0x2a, 0x19, 0x0a, 0x09, 'i', 'n', 'p', 'u', 't', '_', 'i', 'd', 's', 0x12, 0x06, 'U', 'I', 'N', 'T', '6', '4', 0x2a, 0x04, 0x2a, 0x02, 0x29, 0x2a}, false, []uint32{41, 42}},
		{"bytes_field8", testModelInferPath, "hello", []byte{0x0a, 0x01, 'm', 0x2a, 0x1c, 0x0a, 0x0a, 't', 'e', 'x', 't', '_', 'i', 'n', 'p', 'u', 't', 0x12, 0x05, 'B', 'Y', 'T', 'E', 'S', 0x2a, 0x07, 0x42, 0x05, 'h', 'e', 'l', 'l', 'o'}, false, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			got, err := parser.ParseRequest(ctx, mustFrame(t, tc.payload), map[string]string{parsers.MethodPathKey: tc.path})
			require.NoError(t, err)
			require.Equal(t, "m", got.Body.Model)
			require.Equal(t, tc.wantStream, got.Body.Stream)
			require.Equal(t, tc.wantIDs, got.Body.Generate.TokenIDs)
			require.Equal(t, tc.wantText, got.Body.Generate.Text)
			if tc.wantIDs == nil {
				require.Nil(t, got.Body.TokenizedRequest)
			}
		})
	}
	validF, mixedErrF := mustFrame(t, []byte{0x12, 0x03, 0x0a, 0x01, 'm'}), mustFrame(t, []byte{0x0a, 0x03, 'o', 'o', 'm', 0x12, 0x03, 0x0a, 0x01, 'm'})
	unknownF3, unknownF7 := mustFrame(t, []byte{0x12, 0x03, 0x0a, 0x01, 'm', 0x1a, 0x00}), mustFrame(t, []byte{0x12, 0x03, 0x0a, 0x01, 'm', 0x3a, 0x02, 'x', 'y'})
	for _, body := range [][]byte{slices.Concat(validF, mixedErrF, validF), slices.Concat(unknownF3, unknownF7)} {
		resp, err := parser.ParseResponse(ctx, body, map[string]string{parsers.MethodPathKey: testModelStreamInferPath}, true)
		require.NoError(t, err)
		require.Equal(t, &fwkrh.ParsedResponse{StreamedEvents: 2}, resp)
	}
}

func TestKServeV2Parser_TypedExactLimits(t *testing.T) {
	t.Parallel()
	parser, ctx, hdrs := NewKServeV2Parser(), t.Context(), map[string]string{parsers.MethodPathKey: testModelInferPath}
	half := bytes.Repeat([]byte{'a'}, maxTextInputBytes/2)
	for _, tc := range []struct {
		name      string
		payload   []byte
		wantLenID int
	}{
		{"packed_ids_at_limit", pbSingle("input_ids", "INT32", nil, nil, pbBytes(nil, fieldContentsInt, bytes.Repeat([]byte{0x01}, maxTokenIDs))), maxTokenIDs},
		{"split_bytes_at_limit", pbSingle("text_input", "BYTES", []int64{2}, nil, pbBytes(pbBytes(nil, fieldContentsBytes, half), fieldContentsBytes, half)), 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			res, err := parser.ParseRequest(ctx, mustFrame(t, tc.payload), hdrs)
			require.NoError(t, err)
			require.Len(t, res.Body.Generate.TokenIDs, tc.wantLenID)
			require.Empty(t, res.Body.Generate.Text)
			if tc.wantLenID == 0 {
				require.Nil(t, res.Body.TokenizedRequest)
			}
		})
	}
	for _, tc := range []struct {
		name, wantErr string
		payload       []byte
	}{
		{"packed_ids_over_limit", "element count exceeds limit 2097152", pbSingle("input_ids", "INT32", nil, nil, pbBytes(nil, fieldContentsInt, bytes.Repeat([]byte{0x01}, maxTokenIDs+1)))},
		{"split_bytes_over_limit", "text input bytes exceed limit 16777216", pbSingle("text_input", "BYTES", []int64{2}, nil, pbBytes(pbBytes(nil, fieldContentsBytes, half), fieldContentsBytes, bytes.Repeat([]byte{'b'}, maxTextInputBytes/2+1)))},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			_, err := parser.ParseRequest(ctx, mustFrame(t, tc.payload), hdrs)
			require.ErrorIs(t, err, errInvalidRequest)
			require.ErrorContains(t, err, tc.wantErr)
		})
	}
}

func TestKServeV2Parser_MemoryBounds(t *testing.T) {
	parser, ctx, hdrs := NewKServeV2Parser(), t.Context(), map[string]string{parsers.MethodPathKey: testModelInferPath}
	for _, tc := range []struct {
		name, wantContains string
		frame              []byte
	}{
		{"empty_typed_max_shape", "does not match shape count", mustFrame(t, pbSingle("input_ids", "INT32", []int64{1, maxTokenIDs}, nil))},
		{"empty_raw_max_shape", "does not match shape count", mustFrame(t, pbSingle("input_ids", "INT32", []int64{1, maxTokenIDs}, []byte{}))},
		{"short_typed_max_shape", "too short for shape count", mustFrame(t, pbSingle("input_ids", "INT32", []int64{1, maxTokenIDs}, nil, pbPacked(nil, fieldContentsInt, 1, 2, 3)))},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var parseErr error
			require.Less(t, measureTotalAlloc(func() { _, parseErr = parser.ParseRequest(ctx, tc.frame, hdrs) }), uint64(64<<10))
			require.ErrorIs(t, parseErr, errInvalidRequest)
			require.ErrorContains(t, parseErr, tc.wantContains)
		})
	}
	const repeats = 65_536
	t.Run("request_repeated_empty_contents", func(t *testing.T) {
		tensor := pbTensor("input_ids", "INT32", []int64{0})
		for range repeats {
			tensor = pbBytes(tensor, fieldInputTensorContents, nil)
		}
		frame := mustFrame(t, pbReq("m", [][]byte{tensor}, nil))
		var parseErr error
		require.Less(t, measureTotalAlloc(func() { _, parseErr = parser.ParseRequest(ctx, frame, hdrs) }), uint64(256<<10))
		require.NoError(t, parseErr)
	})
	t.Run("response_repeated_empty_infer_response", func(t *testing.T) {
		var payload []byte
		for range repeats {
			payload = pbBytes(payload, fieldStreamRespInferResponse, nil)
		}
		frame := mustFrame(t, payload)
		var resp *fwkrh.ParsedResponse
		var parseErr error
		require.Less(t, measureTotalAlloc(func() {
			resp, parseErr = parser.ParseResponse(ctx, frame, map[string]string{parsers.MethodPathKey: testModelStreamInferPath}, true)
		}), uint64(256<<10))
		require.NoError(t, parseErr)
		require.Equal(t, &fwkrh.ParsedResponse{StreamedEvents: 1}, resp)
	})
}

func TestKServeV2Parser_ClaimsAndFactory(t *testing.T) {
	t.Parallel()
	p, err := KServeV2ParserPluginFactory("triton-kserve", nil, nil)
	require.NoError(t, err)
	parser := p.(*KServeV2Parser)
	require.Equal(t, fwkplugin.TypedName{Type: KServeV2ParserType, Name: "triton-kserve"}, parser.TypedName())
	require.Empty(t, cmp.Diff(fwkrh.Claims{Paths: []string{modelInferPath, modelStreamInferPath}, Protocols: []v1.AppProtocol{v1.AppProtocolH2C}}, parser.Claims()))

	for _, tc := range []struct {
		name, raw   string
		nilDecoder  bool
		wantTensors tensorNames
	}{
		{"nil_decoder", "", true, defaultTensors},
		{"empty_reader", "", false, defaultTensors},
		{"empty_object", `{}`, false, defaultTensors},
		{"custom_all", `{"inputIdsTensor":"tokens","textInputTensor":"prompt","inputLengthsTensor":"lengths","requestOutputLenTensor":"max_new"}`, false, tensorNames{"tokens", "prompt", "lengths", "max_new"}},
		{"partial_override", `{"inputIdsTensor":"prompt_ids"}`, false, tensorNames{"prompt_ids", "text_input", "input_lengths", "request_output_len"}},
	} {
		t.Run("valid_"+tc.name, func(t *testing.T) {
			t.Parallel()
			var dec *json.Decoder
			if !tc.nilDecoder {
				dec = json.NewDecoder(strings.NewReader(tc.raw))
			}
			got, decErr := KServeV2ParserPluginFactory("cfg", dec, nil)
			require.NoError(t, decErr)
			require.Equal(t, tc.wantTensors, got.(*KServeV2Parser).tensors)
		})
	}
	for _, tc := range []struct{ name, raw string }{
		{"unknown_field", `{"inputIdsTensor":"ids","unknownField":"x"}`},
		{"trailing_json_token", `{"inputIdsTensor":"ids"} {}`},
		{"trailing_json_garbage", `{"inputIdsTensor":"ids"} garbage`},
		{"malformed_json", `{"inputIdsTensor":`},
		{"whitespace_only", `{"inputIdsTensor":"   "}`},
		{"leading_space", `{"textInputTensor":" text_input"}`},
		{"trailing_space", `{"inputLengthsTensor":"input_lengths\t"}`},
		{"dup_with_default", `{"textInputTensor":"input_ids"}`},
		{"dup_two_overrides", `{"inputIdsTensor":"same","requestOutputLenTensor":"same"}`},
	} {
		t.Run("invalid_"+tc.name, func(t *testing.T) {
			t.Parallel()
			_, decErr := KServeV2ParserPluginFactory("cfg", json.NewDecoder(strings.NewReader(tc.raw)), nil)
			require.Error(t, decErr)
		})
	}
}

func TestKServeV2Parser_ParseRequest_Success(t *testing.T) {
	t.Parallel()
	rawFirst := pbStr(pbBytes(pbBytes(nil, fieldModelInferReqRawInputContents, rawInts(4, 5, 6, 7)), fieldModelInferReqInputs, pbTensor("input_ids", "INT32", []int64{1, 3})), fieldModelInferReqModelName, "trtllm-reordered")
	unpackedInt64 := pbBytes(pbVar(pbStr(pbStr(nil, fieldInputTensorName, "input_ids"), fieldInputTensorDatatype, "INT64"), fieldInputTensorShape, 3), fieldInputTensorContents, pbVar(pbVar(pbVar(nil, fieldContentsInt64, 1), fieldContentsInt64, 2), fieldContentsInt64, math.MaxUint32))
	scalar1025Vals := make([]uint64, 1025)
	for i := range scalar1025Vals {
		scalar1025Vals[i] = 1
	}

	for _, tc := range []struct {
		name, path, wantModel, wantText string
		cfg                             Parameters
		payload                         []byte
		wantStream                      bool
		wantIDs                         []uint32
		wantMaxOut                      int64
	}{
		{name: "typed_int32_length_slice_and_max_out", wantModel: "tensorrt_llm", wantIDs: []uint32{10, 20, 30}, wantMaxOut: 128, payload: pbReq("tensorrt_llm", [][]byte{pbTensor("input_ids", "INT32", []int64{1, 5}, pbPacked(nil, fieldContentsInt, 10, 20, 30, 0, 0)), pbTensor("input_lengths", "INT32", []int64{1, 1}, pbPacked(nil, fieldContentsInt, 3)), pbTensor("request_output_len", "UINT32", []int64{1, 1}, pbPacked(nil, fieldContentsUint, 128))}, nil)},
		{name: "gateway_prefixed_model_infer", path: "/tenant/inference.GRPCInferenceService/ModelInfer", wantIDs: []uint32{4, 5}, payload: pbSingle("input_ids", "INT32", []int64{1, 2}, nil, pbPacked(nil, fieldContentsInt, 4, 5))},
		{name: "gateway_prefixed_model_stream_infer", path: "/tenant/inference.GRPCInferenceService/ModelStreamInfer", wantStream: true, wantIDs: []uint32{6, 7}, payload: pbSingle("input_ids", "INT32", []int64{1, 2}, nil, pbPacked(nil, fieldContentsInt, 6, 7))},
		{name: "stream_trailing_slash_unpacked_int64", path: modelStreamInferPath + "/", wantModel: "tensorrt_llm", wantStream: true, wantIDs: []uint32{1, 2, math.MaxUint32}, payload: pbReq("tensorrt_llm", [][]byte{unpackedInt64}, nil)},
		{name: "typed_int8_int16_uint64", wantIDs: []uint32{7, 127}, wantMaxOut: math.MaxInt64, payload: pbReq("m", [][]byte{pbTensor("input_ids", "INT8", []int64{2}, pbPacked(nil, fieldContentsInt, 7, 127)), pbTensor("input_lengths", "INT16", []int64{1}, pbPacked(nil, fieldContentsInt, 2)), pbTensor("request_output_len", "UINT64", []int64{1, 1}, pbPacked(nil, fieldContentsUint64, math.MaxInt64))}, nil)},
		{name: "typed_uint8_ids_and_uint16_length", wantIDs: []uint32{0, 128}, payload: pbReq("m", [][]byte{pbTensor("input_ids", "UINT8", []int64{3}, pbPacked(nil, fieldContentsUint, 0, 128, 255)), pbTensor("input_lengths", "UINT16", []int64{1}, pbPacked(nil, fieldContentsUint, 2))}, nil)},
		{name: "typed_uint16_merged_contents_fragments", wantIDs: []uint32{100, 150, 200, 65535}, payload: pbSingle("input_ids", "UINT16", []int64{1, 4}, nil, pbVar(nil, fieldContentsUint, 100), pbVar(nil, fieldContentsUint, 150), pbPacked(nil, fieldContentsUint, 200, 65535))},
		{name: "empty_packed_other_contents_ignored", wantIDs: []uint32{8, 9}, payload: pbSingle("input_ids", "INT32", []int64{2}, nil, pbBytes(pbPacked(nil, fieldContentsInt, 8, 9), fieldContentsInt64, nil))},
		{name: "typed_bytes_ensemble_rank2", path: testModelStreamInferPath, wantModel: "ensemble", wantStream: true, wantText: "hello triton", wantMaxOut: 64, payload: pbReq("ensemble", [][]byte{pbTensor("text_input", "BYTES", []int64{1, 1}, pbStr(nil, fieldContentsBytes, "hello triton")), pbTensor("request_output_len", "INT32", []int64{1, 1}, pbVar(nil, fieldContentsInt, 64))}, nil)},
		{name: "raw_positional_ignored_tensor_and_bytes", wantModel: "ensemble", wantText: "hello raw", wantMaxOut: 256, payload: pbReq("ensemble", [][]byte{pbTensor("stop_words", "FP32", []int64{1, 2}), pbTensor("text_input", "BYTES", []int64{1, 1}), pbTensor("request_output_len", "INT64", []int64{1, 1})}, [][]byte{make([]byte, 8), rawBytes("hello raw"), rawInts(8, 256)})},
		{name: "raw_uint64_int8_uint16", wantIDs: []uint32{42}, wantMaxOut: 512, payload: pbReq("m", [][]byte{pbTensor("input_ids", "UINT64", []int64{1, 2}), pbTensor("input_lengths", "INT8", []int64{1}), pbTensor("request_output_len", "UINT16", []int64{1})}, [][]byte{rawInts(8, 42, math.MaxUint32), rawInts(1, 1), rawInts(2, 512)})},
		{name: "raw_int16_and_uint8", wantIDs: []uint32{3, 4}, payload: pbReq("m", [][]byte{pbTensor("input_ids", "INT16", []int64{3}), pbTensor("input_lengths", "UINT8", []int64{1})}, [][]byte{rawInts(2, 3, 4, 5), rawInts(1, 2)})},
		{name: "raw_before_inputs_wire_order", wantModel: "trtllm-reordered", wantIDs: []uint32{5, 6, 7}, payload: rawFirst},
		{name: "empty_typed_ids_shape_0_suppresses_text", payload: pbReq("m", [][]byte{pbTensor("input_ids", "INT32", []int64{0}), pbTensor("text_input", "BYTES", []int64{1}, pbStr(nil, fieldContentsBytes, "abc")), pbTensor("request_output_len", "INT32", []int64{1}, pbVar(nil, fieldContentsInt, 32))}, nil)},
		{name: "empty_typed_ids_shape_1_0_suppresses_text", payload: pbReq("m", [][]byte{pbTensor("input_ids", "INT32", []int64{1, 0}), pbTensor("text_input", "BYTES", []int64{1, 1}, pbStr(nil, fieldContentsBytes, "abc"))}, nil)},
		{name: "empty_raw_ids_shape_0_suppresses_text", payload: pbReq("m", [][]byte{pbTensor("input_ids", "INT32", []int64{0}), pbTensor("text_input", "BYTES", []int64{1})}, [][]byte{{}, rawBytes("abc")})},
		{name: "empty_raw_ids_shape_1_0_suppresses_text", payload: pbReq("m", [][]byte{pbTensor("input_ids", "INT32", []int64{1, 0}), pbTensor("text_input", "BYTES", []int64{1, 1})}, [][]byte{{}, rawBytes("abc")})},
		{name: "input_ids_precedence_over_text", wantIDs: []uint32{11, 22}, payload: pbReq("m", [][]byte{pbTensor("text_input", "BYTES", []int64{1, 1}, pbStr(nil, fieldContentsBytes, "ignored")), pbTensor("input_ids", "INT32", []int64{1, 2}, pbPacked(nil, fieldContentsInt, 11, 22))}, nil)},
		{name: "input_lengths_clamps_above_len", wantIDs: []uint32{1, 2, 3}, payload: pbReq("m", [][]byte{pbTensor("input_ids", "INT32", []int64{3}, pbPacked(nil, fieldContentsInt, 1, 2, 3)), pbTensor("input_lengths", "INT64", []int64{1}, pbVar(nil, fieldContentsInt64, 99))}, nil)},
		{name: "input_lengths_zero_clears_prompt_and_max_out", payload: pbReq("m", [][]byte{pbTensor("input_ids", "INT32", []int64{1, 3}, pbPacked(nil, fieldContentsInt, 1, 2, 3)), pbTensor("input_lengths", "INT32", []int64{1, 1}, pbVar(nil, fieldContentsInt, 0)), pbTensor("request_output_len", "INT32", []int64{1, 1}, pbVar(nil, fieldContentsInt, 32))}, nil)},
		{name: "request_output_len_only_leaves_max_out_nil", payload: pbSingle("request_output_len", "INT32", []int64{1}, nil, pbVar(nil, fieldContentsInt, 32))},
		{name: "empty_text_leaves_max_out_nil", payload: pbReq("m", [][]byte{pbTensor("text_input", "BYTES", []int64{1}, pbStr(nil, fieldContentsBytes, "")), pbTensor("request_output_len", "INT32", []int64{1}, pbVar(nil, fieldContentsInt, 32))}, nil)},
		{name: "rank0_scalars_and_zero_max_out", wantText: "scalar prompt", payload: pbReq("m", [][]byte{pbTensor("text_input", "BYTES", nil, pbStr(nil, fieldContentsBytes, "scalar prompt")), pbTensor("request_output_len", "INT32", nil, pbVar(nil, fieldContentsInt, 0))}, nil)},
		{name: "unmatched_4d_tensor_empty_generate", wantModel: "resnet", payload: pbReq("resnet", [][]byte{pbTensor("pixel_values", "FP32", []int64{1, 3, 224, 224})}, nil)},
		{name: "batched_2x2_input_ids", payload: pbReq("m", [][]byte{pbTensor("input_ids", "INT32", []int64{2, 2}, pbPacked(nil, fieldContentsInt, 1, 2, 3, 4)), pbTensor("text_input", "BYTES", []int64{1, 1}, pbStr(nil, fieldContentsBytes, "x")), pbTensor("request_output_len", "INT32", []int64{1, 1}, pbVar(nil, fieldContentsInt, 32))}, nil)},
		{name: "batched_2x1_text_input_raw", payload: pbReq("m", [][]byte{pbTensor("input_ids", "INT32", []int64{1, 1}), pbTensor("text_input", "BYTES", []int64{2, 1}), pbTensor("request_output_len", "INT32", []int64{1, 1})}, [][]byte{rawInts(4, 7), rawBytes("a", "b"), rawInts(4, 32)})},
		{name: "batched_2x1_input_lengths", payload: pbReq("m", [][]byte{pbTensor("input_ids", "INT32", []int64{1, 1}, pbVar(nil, fieldContentsInt, 7)), pbTensor("input_lengths", "INT32", []int64{2, 1}, pbPacked(nil, fieldContentsInt, 1, 1)), pbTensor("request_output_len", "INT32", []int64{1, 1}, pbVar(nil, fieldContentsInt, 32))}, nil)},
		{name: "batched_2x1_request_output_len", payload: pbReq("m", [][]byte{pbTensor("input_ids", "INT32", []int64{1, 1}, pbVar(nil, fieldContentsInt, 7)), pbTensor("request_output_len", "INT32", []int64{2, 1}, pbPacked(nil, fieldContentsInt, 16, 32))}, nil)},
		{name: "batched_2x0_input_ids", payload: pbReq("m", [][]byte{pbTensor("input_ids", "INT32", []int64{2, 0}), pbTensor("text_input", "BYTES", []int64{1, 1}, pbStr(nil, fieldContentsBytes, "hi")), pbTensor("request_output_len", "INT32", []int64{1, 1}, pbVar(nil, fieldContentsInt, 32))}, nil)},
		{name: "batched_2x0_text_input", payload: pbReq("m", [][]byte{pbTensor("input_ids", "INT32", []int64{1, 1}, pbVar(nil, fieldContentsInt, 7)), pbTensor("text_input", "BYTES", []int64{2, 0}), pbTensor("request_output_len", "INT32", []int64{1, 1}, pbVar(nil, fieldContentsInt, 32))}, nil)},
		{name: "batched_2x0_input_lengths", payload: pbReq("m", [][]byte{pbTensor("input_ids", "INT32", []int64{1, 1}, pbVar(nil, fieldContentsInt, 7)), pbTensor("input_lengths", "INT32", []int64{2, 0}), pbTensor("request_output_len", "INT32", []int64{1, 1}, pbVar(nil, fieldContentsInt, 32))}, nil)},
		{name: "batched_2x0_request_output_len", payload: pbReq("m", [][]byte{pbTensor("input_ids", "INT32", []int64{1, 1}, pbVar(nil, fieldContentsInt, 7)), pbTensor("request_output_len", "INT32", []int64{2, 0})}, nil)},
		{name: "batched_scalar_input_lengths_1025_raw", payload: pbReq("m", [][]byte{pbTensor("input_ids", "INT32", []int64{1, 1}), pbTensor("input_lengths", "UINT8", []int64{1025}), pbTensor("request_output_len", "INT32", []int64{1, 1})}, [][]byte{rawInts(4, 7), bytes.Repeat([]byte{1}, 1025), rawInts(4, 32)})},
		{name: "batched_scalar_request_output_len_1025_typed", payload: pbReq("m", [][]byte{pbTensor("input_ids", "INT32", []int64{1, 1}, pbVar(nil, fieldContentsInt, 7)), pbTensor("request_output_len", "UINT8", []int64{1025}, pbPacked(nil, fieldContentsUint, scalar1025Vals...))}, nil)},
		{name: "batched_omitted_shape_scalar_two_elements", payload: pbReq("m", [][]byte{pbTensor("text_input", "BYTES", nil, pbStr(nil, fieldContentsBytes, "one")), pbTensor("request_output_len", "INT32", nil, pbPacked(nil, fieldContentsInt, 10, 20))}, nil)},
		{name: "batched_omitted_shape_text_two_elements", payload: pbReq("m", [][]byte{pbTensor("input_ids", "INT32", []int64{1, 1}, pbVar(nil, fieldContentsInt, 7)), pbTensor("text_input", "BYTES", nil, pbStr(pbStr(nil, fieldContentsBytes, "a"), fieldContentsBytes, "b"))}, nil)},
		{name: "custom_tensor_names", cfg: Parameters{InputIDsTensor: "prompt_ids", InputLengthsTensor: "prompt_lens", RequestOutputLenTensor: "max_tokens"}, wantModel: "custom", wantIDs: []uint32{9, 8}, wantMaxOut: 44, payload: pbReq("custom", [][]byte{pbTensor("prompt_ids", "UINT32", []int64{1, 4}, pbPacked(nil, fieldContentsUint, 9, 8, 7, 6)), pbTensor("prompt_lens", "UINT32", []int64{1, 1}, pbVar(nil, fieldContentsUint, 2)), pbTensor("max_tokens", "INT32", []int64{1, 1}, pbVar(nil, fieldContentsInt, 44))}, nil)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			parser, err := NewKServeV2ParserWithConfig(tc.cfg)
			require.NoError(t, err)
			path, wantModel := tc.path, tc.wantModel
			if path == "" {
				path = testModelInferPath
			}
			if wantModel == "" {
				wantModel = "m"
			}
			framed := mustFrame(t, tc.payload)
			res, err := parser.ParseRequest(t.Context(), framed, map[string]string{parsers.MethodPathKey: path})
			require.NoError(t, err)
			require.False(t, res.SkipResponseProcessing)
			require.Equal(t, !tc.wantStream, res.OpaqueResponse)
			require.Equal(t, wantModel, res.Body.Model)
			require.Equal(t, tc.wantStream, res.Body.Stream)
			require.Equal(t, framed, res.Body.RawBody)
			require.Equal(t, fwkrequest.PayloadBytes(framed), res.Body.Payload)
			require.Empty(t, cmp.Diff(&fwkrequest.GenerateRequest{TokenIDs: tc.wantIDs, Text: tc.wantText}, res.Body.Generate))
			if len(tc.wantIDs) == 0 {
				require.Nil(t, res.Body.TokenizedRequest)
			} else {
				require.Equal(t, fwkrequest.NewTokenizedRequest([][]uint32{tc.wantIDs}), res.Body.TokenizedRequest)
			}
			var wantMax *int64
			if tc.wantMaxOut > 0 {
				wantMax = ptr.To(tc.wantMaxOut)
			}
			require.Empty(t, cmp.Diff(wantMax, res.Body.MaxOutputTokens))
		})
	}
}

func TestKServeV2Parser_ParseRequest_Errors(t *testing.T) {
	t.Parallel()
	tooManyInputs, tooManyRaws, deepShape := make([][]byte, maxInputTensors+1), make([][]byte, maxInputTensors+1), make([]int64, maxTensorRank+1)
	for i := range tooManyInputs {
		tooManyInputs[i] = pbTensor("other", "FP32", []int64{1})
	}
	for i := range deepShape {
		deepShape[i] = 1
	}
	twoFrameReq := slices.Concat(mustFrame(t, pbSingle("input_ids", "INT32", []int64{1}, rawInts(4, 1))), mustFrame(t, pbSingle("input_ids", "INT32", []int64{1}, rawInts(4, 2))))
	mixedUnknownRawFirst := pbBytes(pbBytes(pbBytes(pbBytes(nil, fieldModelInferReqRawInputContents, rawInts(1, 7)), fieldModelInferReqRawInputContents, rawInts(1, 2)), fieldModelInferReqInputs, pbTensor("input_ids", "UINT8", []int64{1})), fieldModelInferReqInputs, pbTensor("other", "UINT8", []int64{1}, pbVar(nil, fieldContentsUint, 2)))
	parser := NewKServeV2Parser()
	for _, tc := range []struct {
		name, path, wantContains string
		rawBody, payload         []byte
		wantIs                   error
	}{
		{name: "unsupported_path", path: "/inference.GRPCInferenceService/ServerLive", payload: pbReq("m", nil, nil), wantContains: "unsupported gRPC path"},
		{name: "near_miss_suffix", path: "/inference.GRPCInferenceService/ModelInferExtra", payload: pbReq("m", nil, nil), wantContains: "unsupported gRPC path"},
		{name: "near_miss_prefix", path: "/xinference.GRPCInferenceService/ModelInfer", payload: pbReq("m", nil, nil), wantContains: "unsupported gRPC path"},
		{name: "two_frames_on_stream", path: testModelStreamInferPath, rawBody: twoFrameReq, wantIs: grpcframe.ErrMalformed, wantContains: "after the frame"},
		{name: "compressed_grpc_frame", rawBody: []byte{1, 0, 0, 0, 1, 0x08}, wantIs: grpcframe.ErrCompressed},
		{name: "truncated_grpc_frame", rawBody: []byte{0, 0, 0, 0, 10, 0x0a}, wantContains: "invalid gRPC model infer request"},
		{name: "trailing_bytes_after_frame", rawBody: append(mustFrame(t, pbReq("m", nil, nil)), 0x00), wantIs: grpcframe.ErrMalformed},
		{name: "corrupt_protobuf_wire", payload: []byte{0x00}, wantIs: protoscan.ErrMalformed},
		{name: "wrong_wire_type_model_name", payload: pbVar(nil, fieldModelInferReqModelName, 1), wantIs: errInvalidRequest, wantContains: "model_name must be string"},
		{name: "wrong_wire_type_inputs", payload: pbVar(nil, fieldModelInferReqInputs, 1), wantIs: errInvalidRequest, wantContains: "inputs entry must be message"},
		{name: "missing_datatype", payload: pbSingle("input_ids", "", []int64{1}, nil, pbVar(nil, fieldContentsInt, 1)), wantIs: errInvalidRequest, wantContains: "missing datatype"},
		{name: "unsupported_datatype_fp32", payload: pbSingle("input_ids", "FP32", []int64{1}, nil), wantIs: errInvalidRequest, wantContains: "unsupported datatype"},
		{name: "lowercase_datatype", payload: pbSingle("input_ids", "int32", []int64{1}, nil, pbVar(nil, fieldContentsInt, 1)), wantIs: errInvalidRequest, wantContains: "unsupported datatype"},
		{name: "wrong_datatype_for_text", payload: pbSingle("text_input", "INT32", []int64{1}, nil, pbVar(nil, fieldContentsInt, 1)), wantIs: errInvalidRequest, wantContains: "expected datatype BYTES"},
		{name: "bytes_datatype_for_ids", payload: pbSingle("input_ids", "BYTES", []int64{1}, nil, pbStr(nil, fieldContentsBytes, "a")), wantIs: errInvalidRequest, wantContains: "unexpected datatype BYTES"},
		{name: "wrong_contents_int64_for_int32", payload: pbSingle("input_ids", "INT32", []int64{1}, nil, pbVar(nil, fieldContentsInt64, 1)), wantIs: errInvalidRequest, wantContains: "unexpected contents field"},
		{name: "unexpected_bytes_contents_for_int32", payload: pbSingle("input_ids", "INT32", []int64{1}, nil, pbVar(pbStr(nil, fieldContentsBytes, ""), fieldContentsInt, 1)), wantIs: errInvalidRequest, wantContains: "unexpected contents field"},
		{name: "unexpected_int_contents_for_bytes", payload: pbSingle("text_input", "BYTES", []int64{1}, nil, pbVar(pbStr(nil, fieldContentsBytes, "hi"), fieldContentsInt, 1)), wantIs: errInvalidRequest, wantContains: "unexpected contents field"},
		{name: "raw_count_mismatch", payload: pbReq("m", [][]byte{pbTensor("input_ids", "INT32", []int64{2}), pbTensor("input_lengths", "INT32", []int64{1})}, [][]byte{rawInts(4, 1, 2)}), wantIs: errInvalidRequest, wantContains: "does not match inputs count"},
		{name: "mixed_contents_and_raw", payload: pbSingle("input_ids", "INT32", []int64{1}, rawInts(4, 1), pbVar(nil, fieldContentsInt, 1)), wantIs: errInvalidRequest, wantContains: "mixes contents and raw_input_contents"},
		{name: "mixed_raw_and_typed_unrecognized_after", payload: pbReq("m", [][]byte{pbTensor("input_ids", "UINT8", []int64{1}), pbTensor("other", "UINT8", []int64{1}, pbVar(nil, fieldContentsUint, 2))}, [][]byte{rawInts(1, 7), rawInts(1, 2)}), wantIs: errInvalidRequest, wantContains: "mixes contents and raw_input_contents"},
		{name: "mixed_raw_and_typed_unrecognized_before", payload: mixedUnknownRawFirst, wantIs: errInvalidRequest, wantContains: "mixes contents and raw_input_contents"},
		{name: "duplicate_matched_tensor", payload: pbReq("m", [][]byte{pbTensor("input_ids", "INT32", []int64{1}, pbVar(nil, fieldContentsInt, 1)), pbTensor("input_ids", "INT32", []int64{1}, pbVar(nil, fieldContentsInt, 2))}, nil), wantIs: errInvalidRequest, wantContains: "duplicate input tensor"},
		{name: "rank_3_matched_tensor", payload: pbSingle("input_ids", "INT32", []int64{1, 1, 2}, nil, pbPacked(nil, fieldContentsInt, 1, 2)), wantIs: errInvalidRequest, wantContains: "unsupported tensor rank 3"},
		{name: "rank_exceeds_max_tensor_rank", payload: pbSingle("input_ids", "INT32", deepShape, nil), wantIs: errInvalidRequest, wantContains: "tensor rank exceeds limit"},
		{name: "negative_shape_dimension", payload: pbSingle("input_ids", "INT32", []int64{-1}, nil), wantIs: errInvalidRequest, wantContains: "non-negative"},
		{name: "shape_overflow", payload: pbSingle("input_ids", "INT32", []int64{1 << 32, 1 << 32}, nil), wantIs: errInvalidRequest, wantContains: "overflows int"},
		{name: "too_many_input_tensors", payload: pbReq("m", tooManyInputs, nil), wantIs: errInvalidRequest, wantContains: "input tensor count exceeds limit"},
		{name: "too_many_raw_input_contents", payload: pbReq("m", nil, tooManyRaws), wantIs: errInvalidRequest, wantContains: "raw_input_contents count exceeds limit"},
		{name: "too_many_token_ids_shape", payload: pbSingle("input_ids", "INT32", []int64{1, maxTokenIDs + 1}, nil), wantIs: errInvalidRequest, wantContains: "exceeds limit 2097152"},
		{name: "too_many_token_ids_omitted_raw", payload: pbSingle("input_ids", "UINT8", nil, bytes.Repeat([]byte{1}, maxTokenIDs+1)), wantIs: errInvalidRequest, wantContains: "exceeds limit 2097152"},
		{name: "truncated_raw_int32", payload: pbSingle("input_ids", "INT32", []int64{2}, []byte{1, 2, 3, 4, 5}), wantIs: errInvalidRequest, wantContains: "not divisible"},
		{name: "shape_count_too_short", payload: pbSingle("input_ids", "INT32", []int64{3}, nil, pbPacked(nil, fieldContentsInt, 1, 2)), wantIs: errInvalidRequest, wantContains: "too short for shape count"},
		{name: "shape_count_multibyte_varint", payload: pbSingle("input_ids", "INT32", []int64{3}, nil, pbPacked(nil, fieldContentsInt, 128, 129)), wantIs: errInvalidRequest, wantContains: "does not match shape count"},
		{name: "oversized_raw_bytes_uint32_max", payload: pbSingle("text_input", "BYTES", []int64{1}, append(rawInts(4, math.MaxUint32), 'a')), wantIs: errInvalidRequest, wantContains: "exceeds limit"},
		{name: "oversized_raw_bytes_cap", payload: pbSingle("text_input", "BYTES", []int64{1}, rawInts(4, maxTextInputBytes+1)), wantIs: errInvalidRequest, wantContains: "exceeds limit"},
		{name: "truncated_raw_bytes_prefix", payload: pbSingle("text_input", "BYTES", []int64{1}, []byte{1, 2}), wantIs: errInvalidRequest, wantContains: "truncated BYTES length prefix"},
		{name: "negative_varint_int32", payload: pbSingle("input_ids", "INT32", []int64{1}, nil, pbVar(nil, fieldContentsInt, ^uint64(0))), wantIs: errInvalidRequest, wantContains: "out of range"},
		{name: "overflow_int8", payload: pbSingle("input_ids", "INT8", []int64{1}, nil, pbVar(nil, fieldContentsInt, 128)), wantIs: errInvalidRequest, wantContains: "out of range"},
		{name: "overflow_int16", payload: pbSingle("input_ids", "INT16", []int64{1}, nil, pbVar(nil, fieldContentsInt, 32768)), wantIs: errInvalidRequest, wantContains: "out of range"},
		{name: "overflow_int32", payload: pbSingle("input_ids", "INT32", []int64{1}, nil, pbVar(nil, fieldContentsInt, uint64(math.MaxInt32)+1)), wantIs: errInvalidRequest, wantContains: "out of range"},
		{name: "overflow_uint8", payload: pbSingle("input_ids", "UINT8", []int64{1}, nil, pbVar(nil, fieldContentsUint, 256)), wantIs: errInvalidRequest, wantContains: "out of range"},
		{name: "overflow_uint16", payload: pbSingle("input_ids", "UINT16", []int64{1}, nil, pbVar(nil, fieldContentsUint, 65536)), wantIs: errInvalidRequest, wantContains: "out of range"},
		{name: "uint64_ids_exceeds_uint32", payload: pbSingle("input_ids", "UINT64", []int64{1}, nil, pbVar(nil, fieldContentsUint64, uint64(math.MaxUint32)+1)), wantIs: errInvalidRequest, wantContains: "out of range"},
		{name: "uint64_max_out_exceeds_int64", payload: pbSingle("request_output_len", "UINT64", []int64{1}, nil, pbVar(nil, fieldContentsUint64, uint64(math.MaxInt64)+1)), wantIs: errInvalidRequest, wantContains: "out of range"},
		{name: "raw_negative_int8", payload: pbSingle("input_ids", "INT8", []int64{1}, []byte{0xff}), wantIs: errInvalidRequest, wantContains: "negative value"},
		{name: "raw_negative_int16", payload: pbSingle("input_ids", "INT16", []int64{1}, rawInts(2, math.MaxUint16)), wantIs: errInvalidRequest, wantContains: "negative value"},
		{name: "raw_negative_int32_length", payload: pbSingle("input_lengths", "INT32", []int64{1}, rawInts(4, math.MaxUint32)), wantIs: errInvalidRequest, wantContains: "negative value"},
		{name: "raw_negative_int64_length", payload: pbSingle("input_lengths", "INT64", []int64{1}, rawInts(8, math.MaxUint64)), wantIs: errInvalidRequest, wantContains: "negative value"},
		{name: "batched_malformed_raw", payload: pbSingle("input_ids", "INT32", []int64{2, 2}, []byte{1, 2, 3}), wantIs: errInvalidRequest, wantContains: "not divisible"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			path, body := tc.path, tc.rawBody
			if path == "" {
				path = testModelInferPath
			}
			if body == nil {
				body = mustFrame(t, tc.payload)
			}
			_, err := parser.ParseRequest(t.Context(), body, map[string]string{parsers.MethodPathKey: path})
			require.Error(t, err)
			if tc.wantIs != nil {
				require.ErrorIs(t, err, tc.wantIs)
			}
			if tc.wantContains != "" {
				require.ErrorContains(t, err, tc.wantContains)
			}
		})
	}
}

func TestKServeV2Parser_RewriteModelName(t *testing.T) {
	t.Parallel()
	parser := NewKServeV2Parser()
	basePayload := pbReq("old-model", [][]byte{pbTensor("input_ids", "INT32", []int64{1, 2}, pbPacked(nil, fieldContentsInt, 10, 20)), pbTensor("request_output_len", "INT32", []int64{1, 1}, pbVar(nil, fieldContentsInt, 32))}, nil)
	noModelPayload := pbReq("", [][]byte{pbTensor("input_ids", "INT32", []int64{1, 2}, pbPacked(nil, fieldContentsInt, 10, 20))}, nil)
	require.Equal(t, byte(0x2a), noModelPayload[0])
	for _, tc := range []struct {
		name, newModel string
		payload        []byte
	}{
		{"replace_longer", "meta-llama/Llama-3.1-8B-Instruct", basePayload},
		{"replace_shorter", "m1", basePayload},
		{"replace_equal_length", "new-model", basePayload},
		{"insert_when_absent", "added-model", noModelPayload},
		{"replace_repeated_field", "single-model", pbStr(basePayload, fieldModelInferReqModelName, "dup-model")},
		{"clear_with_empty", "", basePayload},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			got, err := parser.RewriteModelName(fwkrequest.PayloadBytes(mustFrame(t, tc.payload)), tc.newModel)
			require.NoError(t, err)
			rewritten := got.(fwkrequest.PayloadBytes)
			inner, err := parsers.ParseUnaryFrame(rewritten)
			require.NoError(t, err)
			require.Equal(t, uint32(len(inner)), binary.BigEndian.Uint32(rewritten[1:grpcframe.HeaderLen]))
			res, err := parser.ParseRequest(t.Context(), rewritten, map[string]string{parsers.MethodPathKey: testModelInferPath})
			require.NoError(t, err)
			require.Equal(t, tc.newModel, res.Body.Model)
			require.Equal(t, []uint32{10, 20}, res.Body.Generate.TokenIDs)
		})
	}
	t.Run("noop_clone_non_bytes_and_errors", func(t *testing.T) {
		t.Parallel()
		orig := []byte{0, 0, 0, 0, 0}
		got, err := parser.RewriteModelName(fwkrequest.PayloadBytes(orig), "")
		require.NoError(t, err)
		got.(fwkrequest.PayloadBytes)[0] = 0x7f
		require.Equal(t, []byte{0, 0, 0, 0, 0}, orig)
		raw := fwkrequest.PayloadMap{"model": "x"}
		got, err = parser.RewriteModelName(raw, "y")
		require.NoError(t, err)
		require.Equal(t, raw, got)
		_, err = parser.RewriteModelName(fwkrequest.PayloadBytes([]byte{1, 0, 0, 0, 1, 0x08}), "m")
		require.ErrorIs(t, err, grpcframe.ErrCompressed)
		_, err = parser.RewriteModelName(fwkrequest.PayloadBytes(append(mustFrame(t, basePayload), 0x00)), "m")
		require.ErrorIs(t, err, grpcframe.ErrMalformed)
	})
}

func TestKServeV2Parser_ParseResponse(t *testing.T) {
	t.Parallel()
	parser, unaryResp := NewKServeV2Parser(), pbStr(pbStr(nil, 1, "tensorrt_llm"), 2, "1")
	goodF, errF := mustFrame(t, pbStreamResp("", unaryResp, true)), mustFrame(t, pbStreamResp("out of memory", nil, false))
	mixedErrF := mustFrame(t, pbStreamResp("failed", unaryResp, true))
	clearedErrF := mustFrame(t, pbStr(pbStreamResp("initial", unaryResp, true), fieldStreamRespErrorMessage, ""))
	for _, tc := range []struct {
		name, path string
		body       []byte
		want       *fwkrh.ParsedResponse
	}{
		{"nil_trailers_only", "", nil, nil},
		{"empty_trailers_only", "", []byte{}, nil},
		{"unary_model_infer_ignored", testModelInferPath, mustFrame(t, unaryResp), nil},
		{"unary_prefixed_ignored", "/tenant/inference.GRPCInferenceService/ModelInfer", mustFrame(t, unaryResp), nil},
		{"stream_single", testModelStreamInferPath, goodF, &fwkrh.ParsedResponse{StreamedEvents: 1}},
		{"stream_coalesced", "", slices.Concat(goodF, goodF, goodF), &fwkrh.ParsedResponse{StreamedEvents: 3}},
		{"stream_error_only", "", errF, &fwkrh.ParsedResponse{StreamedEvents: 0}},
		{"stream_cleared_error_last_wins", "", clearedErrF, &fwkrh.ParsedResponse{StreamedEvents: 1}},
		{"stream_mixed_good_and_error", "", slices.Concat(goodF, mixedErrF, goodF), &fwkrh.ParsedResponse{StreamedEvents: 2}},
	} {
		t.Run("ok_"+tc.name, func(t *testing.T) {
			t.Parallel()
			var hdrs map[string]string
			if tc.path != "" {
				hdrs = map[string]string{parsers.MethodPathKey: tc.path}
			}
			res, err := parser.ParseResponse(t.Context(), tc.body, hdrs, true)
			require.NoError(t, err)
			require.Equal(t, tc.want, res)
		})
	}
	for _, tc := range []struct {
		name, wantContains string
		body               []byte
		wantIs             error
		want               *fwkrh.ParsedResponse
	}{
		{"malformed_nested_preserves_valid", "", slices.Concat(goodF, mustFrame(t, pbStreamResp("", []byte{0x00}, true)), goodF), protoscan.ErrMalformed, &fwkrh.ParsedResponse{StreamedEvents: 2}},
		{"second_malformed_infer_response", "", mustFrame(t, pbBytes(pbBytes(nil, fieldStreamRespInferResponse, unaryResp), fieldStreamRespInferResponse, []byte{0x00})), protoscan.ErrMalformed, nil},
		{"wrong_wire_type_stream_field", "", mustFrame(t, pbVar(nil, fieldStreamRespInferResponse, 1)), protoscan.ErrMalformed, nil},
		{"compressed_frame", "", []byte{1, 0, 0, 0, 1, 0x08}, grpcframe.ErrCompressed, nil},
		{"truncated_trailing_preserves_valid", "parsing gRPC response payload", slices.Concat(goodF, []byte{0, 0, 0}), nil, &fwkrh.ParsedResponse{StreamedEvents: 1}},
	} {
		t.Run("err_"+tc.name, func(t *testing.T) {
			t.Parallel()
			res, err := parser.ParseResponse(t.Context(), tc.body, nil, true)
			require.Error(t, err)
			if tc.wantIs != nil {
				require.ErrorIs(t, err, tc.wantIs)
			}
			if tc.wantContains != "" {
				require.ErrorContains(t, err, tc.wantContains)
			}
			require.Equal(t, tc.want, res)
		})
	}
}

func TestKServeV2Parser_DownstreamSignals(t *testing.T) {
	t.Parallel()
	parser, ctx := NewKServeV2Parser(), t.Context()
	t.Run("input_ids_bypass_tokenizer_hash_and_inflight_load", func(t *testing.T) {
		t.Parallel()
		payload := pbReq("tensorrt_llm", [][]byte{pbTensor("input_ids", "INT32", []int64{1, 6}), pbTensor("input_lengths", "INT32", []int64{1, 1}), pbTensor("request_output_len", "INT32", []int64{1, 1})}, [][]byte{rawInts(4, 101, 202, 303, 404, 0, 0), rawInts(4, 4), rawInts(4, 250)})
		handle := fwkplugin.NewEppHandle(ctx, nil)
		for _, backend := range []string{"passthrough", "estimate"} {
			parsed, err := parser.ParseRequest(ctx, mustFrame(t, payload), map[string]string{parsers.MethodPathKey: testModelStreamInferPath})
			require.NoError(t, err)
			origTP := parsed.Body.TokenizedRequest
			require.NotNil(t, origTP)
			tpRaw, err := tokenizer.PluginFactory("tok-"+backend, fwkplugin.StrictDecoder(json.RawMessage(`{"backend":"`+backend+`"}`)), handle)
			require.NoError(t, err)
			req := &fwksched.InferenceRequest{TargetModel: "tensorrt_llm", Body: parsed.Body}
			require.NoError(t, tpRaw.(fwkrh.DataProducer).Produce(ctx, req, nil))
			require.Same(t, origTP, req.Body.TokenizedRequest)
			require.Equal(t, []uint32{101, 202, 303, 404}, req.Body.TokenizedRequest.Prompts[0].TokenIDs)
			hashes := prefixhash.GetBlockHashes(ctx, req, 4, 8)
			require.NotEmpty(t, hashes)
			require.Equal(t, hashes, prefixhash.GetBlockHashes(ctx, req, 4, 8))
			require.NotEqual(t, hashes, prefixhash.GetBlockHashes(ctx, &fwksched.InferenceRequest{TargetModel: "other-model", Body: parsed.Body}, 4, 8))
			est := inflightload.NewSimpleTokenEstimator(nil)
			require.Equal(t, int64(4), est.EstimateInput(req))
			require.Equal(t, int64(250), est.EstimateOutputFromRequest(req))
			require.Equal(t, int64(120), inflightload.NewSimpleTokenEstimator(ptr.To(int64(120))).EstimateOutputFromRequest(req))
			est.ObserveOutput(outlenbucket.Unknown, 0)
			require.Equal(t, inflightload.UnknownOutputTokens, est.EstimateOutputFromRequest(&fwksched.InferenceRequest{TargetModel: "tensorrt_llm", Body: &fwkrequest.InferenceRequestBody{}}))
		}
	})
	t.Run("text_input_tokenized_by_estimate_and_hashed", func(t *testing.T) {
		t.Parallel()
		parsed, err := parser.ParseRequest(ctx, mustFrame(t, pbReq("ensemble", [][]byte{pbTensor("text_input", "BYTES", []int64{1, 1})}, [][]byte{rawBytes("kserve v2 ensemble prompt for prefix hashing")})), map[string]string{parsers.MethodPathKey: testModelInferPath})
		require.NoError(t, err)
		require.Nil(t, parsed.Body.TokenizedRequest)
		tpRaw, err := tokenizer.PluginFactory("tok-est", fwkplugin.StrictDecoder(json.RawMessage(`{"backend":"estimate"}`)), fwkplugin.NewEppHandle(ctx, nil))
		require.NoError(t, err)
		req := &fwksched.InferenceRequest{TargetModel: "ensemble", Body: parsed.Body}
		require.NoError(t, tpRaw.(fwkrh.DataProducer).Produce(ctx, req, nil))
		require.NotNil(t, req.Body.TokenizedRequest)
		require.NotEmpty(t, prefixhash.GetBlockHashes(ctx, req, 4, 8))
	})
}

func BenchmarkParseRequestRawInputIDs(b *testing.B) {
	ids := make([]uint64, 4096)
	for i := range ids {
		ids[i] = uint64(i + 1)
	}
	framed := mustFrame(b, pbReq("tensorrt_llm", [][]byte{pbTensor("input_ids", "INT32", []int64{1, int64(len(ids))}), pbTensor("input_lengths", "INT32", []int64{1, 1}), pbTensor("request_output_len", "INT32", []int64{1, 1})}, [][]byte{rawInts(4, ids...), rawInts(4, uint64(len(ids))), rawInts(4, 256)}))
	parser, hdrs, ctx := NewKServeV2Parser(), map[string]string{parsers.MethodPathKey: testModelStreamInferPath}, b.Context()
	b.ReportAllocs()
	b.SetBytes(int64(len(framed)))
	for b.Loop() {
		if _, err := parser.ParseRequest(ctx, framed, hdrs); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkParseResponseStreamFrame(b *testing.B) {
	framed := mustFrame(b, pbStreamResp("", pbBytes(pbStr(nil, 1, "tensorrt_llm"), 5, bytes.Repeat([]byte{0x0a}, 16)), true))
	parser, hdrs, ctx := NewKServeV2Parser(), map[string]string{parsers.MethodPathKey: testModelStreamInferPath}, b.Context()
	b.ReportAllocs()
	b.SetBytes(int64(len(framed)))
	for b.Loop() {
		if _, err := parser.ParseResponse(ctx, framed, hdrs, false); err != nil {
			b.Fatal(err)
		}
	}
}
