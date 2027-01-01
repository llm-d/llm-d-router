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
	"encoding/binary"
	"slices"

	"google.golang.org/protobuf/encoding/protowire"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
)

const (
	streamItemDepth = iota
	responseDepth
	metaInfoDepth
	scannerDepths
)

const (
	fixed32Len uint64 = 4
	fixed64Len uint64 = 8
)

type scanState uint8

const (
	scanTag scanState = iota
	scanVarint
	scanLength
)

// StreamItemScanner reads the StreamItem of one GenerateStreamItem payload fed
// in pieces, in constant memory and without retaining the fed bytes. Finish
// matches ScanStreamItem on the whole payload, except that deprecated group
// wire types 3 and 4 return ErrMalformed so a scan never walks an unbounded
// group.
type StreamItemScanner struct {
	item      StreamItem
	remaining [scannerDepths]uint64
	skip      uint64
	field     protowire.Number
	varint    [binary.MaxVarintLen64]byte
	varintLen uint8
	depth     uint8
	state     scanState
	dead      bool
}

// NewStreamItemScanner returns a scanner positioned at the start of a payload.
func NewStreamItemScanner() *StreamItemScanner {
	return &StreamItemScanner{}
}

// Feed consumes the next payload bytes.
func (s *StreamItemScanner) Feed(data []byte) {
	for len(data) > 0 && !s.dead {
		if s.skip > 0 {
			n := min(uint64(len(data)), s.skip)
			data = data[n:]
			s.skip -= n
			if s.skip == 0 {
				s.popEnded()
			}
			continue
		}
		s.readByte(data[0])
		data = data[1:]
	}
}

// Finish returns the item read from the payload fed so far, or ErrMalformed
// when the payload is malformed or ends inside a field.
func (s *StreamItemScanner) Finish() (StreamItem, error) {
	if s.dead || s.skip > 0 || s.varintLen > 0 || s.state != scanTag || s.depth > streamItemDepth {
		return StreamItem{}, ErrMalformed
	}
	return s.item, nil
}

func (s *StreamItemScanner) readByte(c byte) {
	if s.depth > streamItemDepth {
		if s.remaining[s.depth] == 0 {
			s.dead = true
			return
		}
		s.remaining[s.depth]--
	}
	s.varint[s.varintLen] = c
	s.varintLen++
	if c&0x80 != 0 && int(s.varintLen) < len(s.varint) {
		return
	}
	b := s.varint[:s.varintLen]
	s.varintLen = 0
	if s.state == scanTag {
		num, wireType, n := protowire.ConsumeTag(b)
		if n < 0 {
			s.dead = true
			return
		}
		s.startField(num, wireType)
		return
	}
	v, n := protowire.ConsumeVarint(b)
	if n < 0 {
		s.dead = true
		return
	}
	if s.state == scanLength {
		s.startBytes(v)
		return
	}
	s.setVarint(v)
}

func (s *StreamItemScanner) startField(num protowire.Number, wireType protowire.Type) {
	switch wireType {
	case protowire.VarintType:
		s.field, s.state = num, scanVarint
	case protowire.BytesType:
		s.field, s.state = num, scanLength
	case protowire.Fixed32Type:
		s.skipValue(fixed32Len)
	case protowire.Fixed64Type:
		s.skipValue(fixed64Len)
	default:
		s.dead = true
	}
}

func (s *StreamItemScanner) setVarint(v uint64) {
	s.state = scanTag
	switch {
	case s.depth == responseDepth && s.field == respIndex:
		s.item.Index = uint32(v) //#nosec G115 -- uint32 field, protobuf truncates the same way
	case s.depth == metaInfoDepth && s.field == metaPromptTokens:
		s.item.PromptTokens = uint32(v) //#nosec G115 -- uint32 field, protobuf truncates the same way
	case s.depth == metaInfoDepth && s.field == metaComplTokens:
		s.item.CompletionTokens = v
	case s.depth == metaInfoDepth && s.field == metaCachedTokens:
		s.item.CachedTokens = uint32(v) //#nosec G115 -- uint32 field, protobuf truncates the same way
	}
	s.popEnded()
}

func (s *StreamItemScanner) startBytes(length uint64) {
	if !s.claim(length) {
		return
	}
	s.state = scanTag
	switch {
	case s.depth == streamItemDepth && s.field == itemFrame:
		if s.item.IsError {
			s.item = StreamItem{}
		}
		s.item.HasFrame = true
		s.push(length)
	case s.depth == streamItemDepth && s.field == itemError:
		s.item = StreamItem{IsError: true}
		s.skip = length
	case s.depth == responseDepth && s.field == respMetaInfo:
		s.item.HasMetaInfo = true
		s.push(length)
	case s.depth == metaInfoDepth && s.field == metaFinishReason:
		s.item.Finished = true
		s.skip = length
	default:
		s.skip = length
	}
	if s.skip == 0 {
		s.popEnded()
	}
}

func (s *StreamItemScanner) skipValue(length uint64) {
	if !s.claim(length) {
		return
	}
	s.skip = length
}

func (s *StreamItemScanner) claim(length uint64) bool {
	if s.depth == streamItemDepth {
		return true
	}
	if length > s.remaining[s.depth] {
		s.dead = true
		return false
	}
	s.remaining[s.depth] -= length
	return true
}

func (s *StreamItemScanner) push(length uint64) {
	if length == 0 {
		return
	}
	s.depth++
	s.remaining[s.depth] = length
}

func (s *StreamItemScanner) popEnded() {
	for s.depth > streamItemDepth && s.remaining[s.depth] == 0 {
		s.depth--
	}
}

func (s *StreamItemScanner) AppendUsageFrame(dst []byte) []byte {
	item, err := s.Finish()
	if err != nil || !item.HasFrame {
		return dst
	}
	var frameBuf, metaBuf [64]byte
	frame := frameBuf[:0]
	if item.Finished {
		meta := protowire.AppendTag(metaBuf[:0], metaFinishReason, protowire.BytesType)
		meta = protowire.AppendBytes(meta, nil)
		meta = protowire.AppendTag(meta, metaPromptTokens, protowire.VarintType)
		meta = protowire.AppendVarint(meta, uint64(item.PromptTokens))
		meta = protowire.AppendTag(meta, metaComplTokens, protowire.VarintType)
		meta = protowire.AppendVarint(meta, item.CompletionTokens)
		meta = protowire.AppendTag(meta, metaCachedTokens, protowire.VarintType)
		meta = protowire.AppendVarint(meta, uint64(item.CachedTokens))
		frame = protowire.AppendTag(frame, respIndex, protowire.VarintType)
		frame = protowire.AppendVarint(frame, uint64(item.Index))
		frame = protowire.AppendTag(frame, respMetaInfo, protowire.BytesType)
		frame = protowire.AppendBytes(frame, meta)
	}
	size := protowire.SizeTag(itemFrame) + protowire.SizeBytes(len(frame))
	n := len(dst)
	dst = slices.Grow(dst, grpcframe.HeaderLen+size)[:n+grpcframe.HeaderLen]
	if err := grpcframe.PutHeader(dst[n:], size); err != nil {
		return dst[:n]
	}
	dst = protowire.AppendTag(dst, itemFrame, protowire.BytesType)
	return protowire.AppendBytes(dst, frame)
}
