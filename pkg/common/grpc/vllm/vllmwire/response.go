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

package vllmwire

import (
	"fmt"
	"math"
	"slices"

	"google.golang.org/protobuf/encoding/protowire"
	"google.golang.org/protobuf/proto"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/protoscan"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
)

// ResponseInfo holds the fields scanned from a GenerateResponse message.
// ScanGenerateResponse fills it without allocating on canonical frames. It
// holds sub-slices of the scanned payload, so call its accessors while the
// payload is alive and unchanged.
type ResponseInfo struct {
	HasPromptInfo   bool
	NumPromptTokens uint32

	HasOutputs bool

	HasFinishInfo   bool
	FinishReason    vllmpb.FinishInfo_FinishReason
	NumOutputTokens uint32
	HasCachedTokens bool
	NumCachedTokens uint32

	promptInfoRaw           []byte
	hasKVTransferParams     bool
	kvTransferRaw           []byte
	hasKVTransferParamsJSON bool
	kvTransferJSON          []byte
	hasECTransferParams     bool
	ecTransferRaw           []byte
	hasECTransferParamsJSON bool
	ecTransferJSON          []byte

	outputsCount    int
	finishInfoCount int
	promptCopied    bool
	kvCopied        bool
	ecCopied        bool
}

// PreparedPrompt owns the token IDs and media an encoder returned in PromptInfo.
type PreparedPrompt struct {
	TokenIDsPacked []byte   // packed varints for TokenIds.ids
	MediaBodies    [][]byte // MediaItem bodies in wire order
}

// PreparedPrompt extracts prompt_info.token_ids and prompt_info.media.
func (info *ResponseInfo) PreparedPrompt() (PreparedPrompt, error) {
	var out PreparedPrompt
	err := protoscan.ForEachField(info.promptInfoRaw, func(num protowire.Number, wt protowire.Type, value, _ []byte) error {
		switch num {
		case promptTokenIDs:
			if wt != protowire.BytesType && wt != protowire.VarintType {
				return ErrMalformed
			}
			out.TokenIDsPacked = slices.Grow(out.TokenIDsPacked, len(value))
			for len(value) > 0 {
				v, n := protowire.ConsumeVarint(value)
				if n < 0 || v > math.MaxUint32 {
					return ErrMalformed
				}
				out.TokenIDsPacked = protowire.AppendVarint(out.TokenIDsPacked, v)
				value = value[n:]
			}
		case promptMedia:
			if wt != protowire.BytesType {
				return ErrMalformed
			}
			if _, err := parseMediaItem(value); err != nil {
				return err
			}
			out.MediaBodies = append(out.MediaBodies, slices.Clone(value))
		}
		return nil
	})
	if err != nil {
		return PreparedPrompt{}, err
	}
	return out, nil
}

// LastTokenNeedsMedia reports whether the last prompt token, which decode
// recomputes after a full KV hit, is an embedding position of a prepared
// media item. A missing or short is_embed mask marks the uncovered positions
// as embeddings.
func (p *PreparedPrompt) LastTokenNeedsMedia() bool {
	n := protoscan.CountVarints(p.TokenIDsPacked)
	if n <= 0 {
		return true
	}
	last := uint64(n) - 1
	items, err := p.MediaItems()
	if err != nil {
		return true
	}
	for _, item := range items {
		if item.Offset > last || last-item.Offset >= item.Length {
			continue
		}
		var msg vllmpb.MediaItem
		if err := proto.Unmarshal(item.Body, &msg); err != nil {
			return true
		}
		mask := msg.GetFeatures().GetIsEmbed()
		if i := last - item.Offset; i >= uint64(len(mask)) || mask[i] {
			return true
		}
	}
	return false
}

// CoveredByECDescriptors reports whether ec_transfer_params carries a
// descriptor for every prepared media item under features.identifier, the key
// the EC consumer reads. The consumer cannot encode an uncovered item from
// prepared media, which omits the encoder input.
func (p *PreparedPrompt) CoveredByECDescriptors(params map[string]any) bool {
	items, err := p.MediaItems()
	if err != nil {
		return false
	}
	for _, item := range items {
		if _, ok := reqcommon.ECDescriptor(params, string(item.Identifier)); !ok {
			return false
		}
	}
	return true
}

// KVTransferParams decodes finish_info.kv_transfer_params_json when present,
// falling back to finish_info.kv_transfer_params. It returns nil when the
// frame carries neither.
func (info *ResponseInfo) KVTransferParams() (map[string]any, error) {
	if info.hasKVTransferParamsJSON {
		m, err := decodeJSONObject(info.kvTransferJSON)
		if err != nil {
			return nil, fmt.Errorf("vllmwire: finish_info kv_transfer_params_json: %w", err)
		}
		return m, nil
	}
	if !info.hasKVTransferParams {
		return nil, nil //nolint:nilnil // a nil map reports absence without an allocation
	}
	return protoscan.DecodeStruct(info.kvTransferRaw)
}

// ECTransferParams decodes finish_info.ec_transfer_params_json when present,
// falling back to finish_info.ec_transfer_params. It returns nil when the
// frame carries neither.
func (info *ResponseInfo) ECTransferParams() (map[string]any, error) {
	if info.hasECTransferParamsJSON {
		m, err := decodeJSONObject(info.ecTransferJSON)
		if err != nil {
			return nil, fmt.Errorf("vllmwire: finish_info ec_transfer_params_json: %w", err)
		}
		return m, nil
	}
	if !info.hasECTransferParams {
		return nil, nil //nolint:nilnil // a nil map reports absence without an allocation
	}
	return protoscan.DecodeStruct(info.ecTransferRaw)
}

// OnlyPrefillProgress reports whether body is a sequence of complete frames that carry nothing but
// GenerateResponse.prefill_progress. A vLLM server that runs with --enable-prefill-progress streams
// them before the first output.
func OnlyPrefillProgress(body []byte) bool {
	fields := 0
	only := true
	err := grpcframe.ForEachPayload(body, func(payload []byte) {
		err := protoscan.ForEachField(payload, func(num protowire.Number, _ protowire.Type, _, _ []byte) error {
			fields++
			only = only && num == respPrefillProgress
			return nil
		})
		only = only && err == nil
	})
	return err == nil && only && fields > 0
}

// ScanGenerateResponse reads the routing-relevant fields from a
// GenerateResponse payload without a full decode.
func ScanGenerateResponse(payload []byte) (ResponseInfo, error) {
	var info ResponseInfo
	err := protoscan.ForEachField(payload, func(num protowire.Number, wt protowire.Type, value, _ []byte) error {
		switch num {
		case respPromptInfo:
			if wt != protowire.BytesType {
				return ErrMalformed
			}
			info.promptInfoRaw = mergeRaw(info.promptInfoRaw, value, info.HasPromptInfo, &info.promptCopied)
			info.HasPromptInfo = true
			return scanPromptInfo(value, &info)
		case respOutputs:
			if wt != protowire.BytesType {
				return ErrMalformed
			}
			info.HasOutputs = true
			info.outputsCount++
			return scanSequenceOutput(value, &info)
		default:
			return nil
		}
	})
	return info, err
}

func scanPromptInfo(b []byte, info *ResponseInfo) error {
	return protoscan.ForEachField(b, func(num protowire.Number, wt protowire.Type, value, _ []byte) error {
		if num == promptNumTokens {
			if wt != protowire.VarintType {
				return ErrMalformed
			}
			v, _ := protowire.ConsumeVarint(value)
			info.NumPromptTokens = uint32(v) //#nosec G115 -- uint32 field, protobuf truncates the same way
		}
		return nil
	})
}

func scanSequenceOutput(b []byte, info *ResponseInfo) error {
	return protoscan.ForEachField(b, func(num protowire.Number, wt protowire.Type, value, _ []byte) error {
		if num != seqFinishInfo {
			return nil
		}
		if wt != protowire.BytesType {
			return ErrMalformed
		}
		info.HasFinishInfo = true
		info.finishInfoCount++
		return scanFinishInfo(value, info)
	})
}

func scanFinishInfo(b []byte, info *ResponseInfo) error {
	return protoscan.ForEachField(b, func(num protowire.Number, wt protowire.Type, value, _ []byte) error {
		switch num {
		case finishReason:
			if wt != protowire.VarintType {
				return ErrMalformed
			}
			v, _ := protowire.ConsumeVarint(value)
			info.FinishReason = vllmpb.FinishInfo_FinishReason(v) //#nosec G115 -- enum field, protobuf truncates the same way
		case finishNumOutputTokens:
			if wt != protowire.VarintType {
				return ErrMalformed
			}
			v, _ := protowire.ConsumeVarint(value)
			info.NumOutputTokens = uint32(v) //#nosec G115 -- uint32 field, protobuf truncates the same way
		case finishNumCachedTokens:
			if wt != protowire.VarintType {
				return ErrMalformed
			}
			v, _ := protowire.ConsumeVarint(value)
			info.HasCachedTokens = true
			info.NumCachedTokens = uint32(v) //#nosec G115 -- uint32 field, protobuf truncates the same way
		case finishKVTransferParams:
			if wt != protowire.BytesType {
				return ErrMalformed
			}
			info.kvTransferRaw = mergeRaw(info.kvTransferRaw, value, info.hasKVTransferParams, &info.kvCopied)
			info.hasKVTransferParams = true
		case finishKVTransferParamsJSON:
			if wt != protowire.BytesType {
				return ErrMalformed
			}
			info.kvTransferJSON = value
			info.hasKVTransferParamsJSON = true
		case finishECTransferParams:
			if wt != protowire.BytesType {
				return ErrMalformed
			}
			info.ecTransferRaw = mergeRaw(info.ecTransferRaw, value, info.hasECTransferParams, &info.ecCopied)
			info.hasECTransferParams = true
		case finishECTransferParamsJSON:
			if wt != protowire.BytesType {
				return ErrMalformed
			}
			info.ecTransferJSON = value
			info.hasECTransferParamsJSON = true
		}
		return nil
	})
}

// mergeRaw aliases body on the first occurrence and concatenates on repeats,
// which is the protobuf merge rule for an embedded message.
func mergeRaw(cur, body []byte, seen bool, copied *bool) []byte {
	if !seen {
		return body
	}
	return appendDetached(cur, body, copied)
}

// RewriteTerminalCachedTokens substitutes cachedTokens onto
// outputs.finish_info.num_cached_tokens when frame is a terminal
// GenerateResponse frame whose cached token count differs from cachedTokens.
//
// Non-terminal frames (no FinishInfo) and terminal frames that already carry
// cachedTokens return frame itself with zero allocations.
func RewriteTerminalCachedTokens(frame []byte, cachedTokens uint32) ([]byte, error) {
	payload, err := grpcframe.ParsePayload(frame)
	if err != nil {
		return nil, err
	}
	info, err := ScanGenerateResponse(payload)
	if err != nil {
		return nil, err
	}
	if !info.HasFinishInfo {
		return frame, nil
	}
	if info.HasCachedTokens && info.NumCachedTokens == cachedTokens {
		return frame, nil
	}
	if info.outputsCount == 1 && info.finishInfoCount == 1 {
		if rewritten, ok := rewriteSingleTerminalFrame(payload, cachedTokens); ok {
			return rewritten, nil
		}
	}
	return rewriteFallback(frame, payload, cachedTokens)
}

// rewriteFallback handles wire inputs with repeated outputs or finish_info
// messages through a full decode.
func rewriteFallback(frame, payload []byte, cachedTokens uint32) ([]byte, error) {
	var resp vllmpb.GenerateResponse
	if err := proto.Unmarshal(payload, &resp); err != nil {
		return nil, err
	}
	if resp.GetOutputs().GetFinishInfo() == nil {
		return frame, nil
	}
	resp.Outputs.FinishInfo.NumCachedTokens = proto.Uint32(cachedTokens)
	return grpcframe.MarshalProto(&resp)
}

// fieldSpan locates the single field num in b and returns its start, end,
// and (for BytesType) its body.
func fieldSpan(b []byte, want protowire.Number) (start, end int, body []byte, ok bool) {
	pos := 0
	for pos < len(b) {
		num, wt, n := protowire.ConsumeTag(b[pos:])
		if n < 0 {
			return 0, 0, nil, false
		}
		m := protowire.ConsumeFieldValue(num, wt, b[pos+n:])
		if m < 0 {
			return 0, 0, nil, false
		}
		if num == want {
			if wt != protowire.BytesType {
				return 0, 0, nil, false
			}
			body, _ = protowire.ConsumeBytes(b[pos+n : pos+n+m])
			return pos, pos + n + m, body, true
		}
		pos += n + m
	}
	return 0, 0, nil, false
}

func rewriteSingleTerminalFrame(payload []byte, cachedTokens uint32) ([]byte, bool) {
	seqStart, seqEnd, seqBody, ok := fieldSpan(payload, respOutputs)
	if !ok {
		return nil, false
	}
	finStart, finEnd, finBody, ok := fieldSpan(seqBody, seqFinishInfo)
	if !ok {
		return nil, false
	}

	keptFinLen, _ := protoscan.SizeWithout(finBody, finishNumCachedTokens)
	newFinBodyLen := keptFinLen + protowire.SizeTag(finishNumCachedTokens) + protowire.SizeVarint(uint64(cachedTokens))
	newFinFieldLen := protowire.SizeTag(seqFinishInfo) + protowire.SizeBytes(newFinBodyLen)
	newSeqBodyLen := finStart + newFinFieldLen + (len(seqBody) - finEnd)
	newSeqFieldLen := protowire.SizeTag(respOutputs) + protowire.SizeBytes(newSeqBodyLen)
	newPayloadLen := seqStart + newSeqFieldLen + (len(payload) - seqEnd)
	if newPayloadLen > grpcframe.MaxPayloadLen {
		return nil, false
	}

	out := make([]byte, grpcframe.HeaderLen, grpcframe.HeaderLen+newPayloadLen)
	out = append(out, payload[:seqStart]...)
	out = protowire.AppendTag(out, respOutputs, protowire.BytesType)
	out = protoscan.AppendLen(out, newSeqBodyLen)
	out = append(out, seqBody[:finStart]...)
	out = protowire.AppendTag(out, seqFinishInfo, protowire.BytesType)
	out = protoscan.AppendLen(out, newFinBodyLen)
	out, _ = protoscan.AppendWithout(out, finBody, finishNumCachedTokens)
	out = protowire.AppendTag(out, finishNumCachedTokens, protowire.VarintType)
	out = protowire.AppendVarint(out, uint64(cachedTokens))
	out = append(out, seqBody[finEnd:]...)
	out = append(out, payload[seqEnd:]...)
	out, err := grpcframe.FinishFrame(out)
	return out, err == nil
}
