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
	HasPromptInfo          bool
	NumPromptTokens        uint32
	HasCacheCreationTokens bool
	NumCacheCreationTokens uint32

	HasOutputs bool

	HasFinishInfo   bool
	NumOutputTokens uint32
	HasCachedTokens bool
	NumCachedTokens uint32

	hasPromptCachedTokens   bool
	promptCachedTokens      uint32
	promptInfoRaw           []byte
	hasKVTransferParams     bool
	kvTransferRaw           []byte
	hasKVTransferParamsJSON bool
	kvTransferJSON          []byte
	hasECTransferParams     bool
	ecTransferRaw           []byte
	hasECTransferParamsJSON bool
	ecTransferJSON          []byte

	promptCopied bool
	kvCopied     bool
	ecCopied     bool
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
			return scanSequenceOutput(value, &info)
		default:
			return nil
		}
	})
	return info, err
}

func scanPromptInfo(b []byte, info *ResponseInfo) error {
	return protoscan.ForEachField(b, func(num protowire.Number, wt protowire.Type, value, _ []byte) error {
		switch num {
		case promptNumTokens:
			if wt != protowire.VarintType {
				return ErrMalformed
			}
			v, _ := protowire.ConsumeVarint(value)
			info.NumPromptTokens = uint32(v) //#nosec G115 -- uint32 field, protobuf truncates the same way
		case promptNumCachedTokens:
			if wt != protowire.VarintType {
				return ErrMalformed
			}
			v, _ := protowire.ConsumeVarint(value)
			info.hasPromptCachedTokens = true
			info.promptCachedTokens = uint32(v) //#nosec G115 -- uint32 field, protobuf truncates the same way
		case promptNumCacheCreationTokens:
			if wt != protowire.VarintType {
				return ErrMalformed
			}
			v, _ := protowire.ConsumeVarint(value)
			info.HasCacheCreationTokens = true
			info.NumCacheCreationTokens = uint32(v) //#nosec G115 -- uint32 field, protobuf truncates the same way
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
		return scanFinishInfo(value, info)
	})
}

func scanFinishInfo(b []byte, info *ResponseInfo) error {
	return protoscan.ForEachField(b, func(num protowire.Number, wt protowire.Type, value, _ []byte) error {
		switch num {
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

// CacheCounts holds the prompt-cache counts a prefill worker reported. A nil
// count was not reported.
type CacheCounts struct {
	CachedTokens        *uint32
	CacheCreationTokens *uint32
}

// maxCacheCountsGrowth bounds the bytes RewriteCacheCounts adds to a frame
// with one prompt_info and one finish_info: three count fields of at most six
// bytes and the longer length prefixes of the three messages around them.
const maxCacheCountsGrowth = 32

// RewriteCacheCounts writes counts into the messages of a GenerateResponse
// frame that report them: the cached count into prompt_info and
// outputs.finish_info, the creation count into prompt_info. In a stream the
// first frame carries prompt_info and the last one finish_info. A nil count
// leaves its fields as they are, and a missing message is not added.
//
// A frame that needs no change is returned as is, with zero allocations.
func RewriteCacheCounts(frame []byte, counts CacheCounts) ([]byte, error) {
	payload, err := grpcframe.ParsePayload(frame)
	if err != nil {
		return nil, err
	}
	info, err := ScanGenerateResponse(payload)
	if err != nil {
		return nil, err
	}
	promptDiffers := info.HasPromptInfo &&
		(countDiffers(counts.CachedTokens, info.hasPromptCachedTokens, info.promptCachedTokens) ||
			countDiffers(counts.CacheCreationTokens, info.HasCacheCreationTokens, info.NumCacheCreationTokens))
	finishDiffers := info.HasFinishInfo && countDiffers(counts.CachedTokens, info.HasCachedTokens, info.NumCachedTokens)
	if !promptDiffers && !finishDiffers {
		return frame, nil
	}

	promptCounts := [...]countField{
		{promptNumCachedTokens, counts.CachedTokens},
		{promptNumCacheCreationTokens, counts.CacheCreationTokens},
	}
	out := make([]byte, grpcframe.HeaderLen, len(frame)+maxCacheCountsGrowth)
	err = protoscan.ForEachField(payload, func(num protowire.Number, _ protowire.Type, value, field []byte) error {
		switch num {
		case respPromptInfo:
			out = appendWithCounts(out, respPromptInfo, value, promptCounts[:])
		case respOutputs:
			out = appendOutputsWithCachedTokens(out, value, counts.CachedTokens)
		default:
			out = append(out, field...)
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	return grpcframe.FinishFrame(out)
}

func countDiffers(want *uint32, has bool, got uint32) bool {
	return want != nil && (!has || got != *want)
}

// countField is an optional uint32 field to set. A nil value keeps the field
// as the message has it.
type countField struct {
	num   protowire.Number
	value *uint32
}

// appendWithCounts appends message field num with the given body to dst, with
// every non-nil count set. body must be well-formed.
func appendWithCounts(dst []byte, num protowire.Number, body []byte, counts []countField) []byte {
	dst = protowire.AppendTag(dst, num, protowire.BytesType)
	dst = protoscan.AppendLen(dst, sizeWithCounts(body, counts))
	_ = protoscan.ForEachField(body, func(num protowire.Number, _ protowire.Type, _, field []byte) error {
		if !setsCount(counts, num) {
			dst = append(dst, field...)
		}
		return nil
	})
	for _, c := range counts {
		if c.value != nil {
			dst = protowire.AppendTag(dst, c.num, protowire.VarintType)
			dst = protowire.AppendVarint(dst, uint64(*c.value))
		}
	}
	return dst
}

func sizeWithCounts(body []byte, counts []countField) int {
	size := 0
	_ = protoscan.ForEachField(body, func(num protowire.Number, _ protowire.Type, _, field []byte) error {
		if !setsCount(counts, num) {
			size += len(field)
		}
		return nil
	})
	for _, c := range counts {
		if c.value != nil {
			size += protowire.SizeTag(c.num) + protowire.SizeVarint(uint64(*c.value))
		}
	}
	return size
}

func setsCount(counts []countField, num protowire.Number) bool {
	for _, c := range counts {
		if c.num == num {
			return c.value != nil
		}
	}
	return false
}

// appendOutputsWithCachedTokens appends an outputs field with the given body
// to dst, with cachedTokens set in its finish_info.
func appendOutputsWithCachedTokens(dst, body []byte, cachedTokens *uint32) []byte {
	counts := [...]countField{{finishNumCachedTokens, cachedTokens}}
	size := 0
	_ = protoscan.ForEachField(body, func(num protowire.Number, _ protowire.Type, value, field []byte) error {
		if num == seqFinishInfo {
			size += protowire.SizeTag(num) + protowire.SizeBytes(sizeWithCounts(value, counts[:]))
		} else {
			size += len(field)
		}
		return nil
	})
	dst = protowire.AppendTag(dst, respOutputs, protowire.BytesType)
	dst = protoscan.AppendLen(dst, size)
	_ = protoscan.ForEachField(body, func(num protowire.Number, _ protowire.Type, value, field []byte) error {
		if num == seqFinishInfo {
			dst = appendWithCounts(dst, num, value, counts[:])
		} else {
			dst = append(dst, field...)
		}
		return nil
	})
	return dst
}
