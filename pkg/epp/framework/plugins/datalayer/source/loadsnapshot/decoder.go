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
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"time"

	"github.com/vmihailenco/msgpack/v5"
	"github.com/vmihailenco/msgpack/v5/msgpcode"

	attrloadsnapshot "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/loadsnapshot"
)

const (
	// DefaultSGLangLoadTopic is the default ZMQ PUB topic used by SGLang's
	// SchedulerLoadPublisher (sglang/srt/disaggregation/kv_events.py LOAD_TOPIC).
	DefaultSGLangLoadTopic = "load"

	sglangLoadStatTag       = "LoadStat"
	minSGLangLoadStatFields = 6  // tag + 5 required fields (sgl-project/sglang#34608)
	maxSGLangLoadStatFields = 18 // tag + 17 known fields (sgl-project/sglang#38139, sgl-project/sglang#56952)
)

// decodeSGLangLoadStat decodes SGLang's per-scheduler ZMQ PUB LoadStat wire
// message:
//
//	[topic, big-endian uint64 seq, msgpack(["LoadStat", fields...])]
//
// Both the 6-element sgl-project/sglang#34608 prefix and the 18-element payload
// (sgl-project/sglang#38139 and sgl-project/sglang#56952) are supported;
// trailing fields beyond position 17 are ignored without calling
// msgpack.Decoder.Skip().
func decodeSGLangLoadStat(
	frames [][]byte,
	observedAt time.Time,
	stalenessTTL time.Duration,
) (*attrloadsnapshot.LoadSnapshot, error) {
	if len(frames) < 3 {
		return nil, fmt.Errorf("expected at least 3 ZMQ frames, got %d", len(frames))
	}
	if len(frames[1]) != 8 {
		return nil, fmt.Errorf("expected 8-byte sequence frame, got %d bytes", len(frames[1]))
	}
	seq := binary.BigEndian.Uint64(frames[1])

	dec := msgpack.GetDecoder()
	defer msgpack.PutDecoder(dec)
	var reader bytes.Reader
	reader.Reset(frames[2])
	dec.Reset(&reader)
	arrLen, err := dec.DecodeArrayLen()
	if err != nil {
		return nil, fmt.Errorf("decode LoadStat msgpack array header: %w", err)
	}
	if arrLen < minSGLangLoadStatFields {
		return nil, fmt.Errorf("decoded LoadStat array length %d below minimum %d", arrLen, minSGLangLoadStatFields)
	}

	tagCode, err := dec.PeekCode()
	if err != nil {
		return nil, fmt.Errorf("peek LoadStat tag: %w", err)
	}
	if !msgpcode.IsFixedString(tagCode) && tagCode != msgpcode.Str8 {
		return nil, fmt.Errorf("invalid LoadStat tag msgpack code %#x, want short string", tagCode)
	}
	tag, err := dec.DecodeString()
	if err != nil {
		return nil, fmt.Errorf("decode LoadStat tag: %w", err)
	}
	if tag != sglangLoadStatTag {
		return nil, fmt.Errorf("unexpected LoadStat tag %q, want %q", tag, sglangLoadStatTag)
	}

	snap := &attrloadsnapshot.LoadSnapshot{
		ObservedAt:   observedAt,
		StalenessTTL: stalenessTTL,
		Sequence:     seq,
	}

	limit := min(arrLen, maxSGLangLoadStatFields)
	for pos := 1; pos < limit; pos++ {
		code, peekErr := dec.PeekCode()
		if peekErr != nil {
			return nil, fmt.Errorf("peek LoadStat field %d: %w", pos, peekErr)
		}
		if pos == 5 {
			if code == msgpcode.Nil {
				if nilErr := dec.DecodeNil(); nilErr != nil {
					return nil, fmt.Errorf("decode nil attn_dp_rank: %w", nilErr)
				}
				continue
			}
			v64, intErr := decodeLoadStatInt64(dec, code)
			if intErr != nil {
				return nil, fmt.Errorf("decode LoadStat field %d (attn_dp_rank): %w", pos, intErr)
			}
			if v64 < math.MinInt || v64 > math.MaxInt {
				return nil, fmt.Errorf("decode LoadStat field %d (attn_dp_rank): value %d overflows int", pos, v64)
			}
			snap.DPRank = int(v64) //#nosec G115 -- guarded by [MinInt, MaxInt] check above
			snap.Present |= attrloadsnapshot.FieldDPRank
			continue
		}

		v, intErr := decodeLoadStatInt64(dec, code)
		if intErr != nil {
			return nil, fmt.Errorf("decode LoadStat field %d: %w", pos, intErr)
		}
		if err := assignLoadStatField(snap, pos, v); err != nil {
			return nil, err
		}
	}

	if snap.Has(attrloadsnapshot.FieldKVUsedTokens|attrloadsnapshot.FieldKVMaxTokens) && snap.KVMaxTokens > 0 {
		usage := float64(snap.KVUsedTokens) / float64(snap.KVMaxTokens)
		if usage < 0 {
			usage = 0
		} else if usage > 1 {
			usage = 1
		}
		snap.KVCacheUsage = usage
		snap.Present |= attrloadsnapshot.FieldKVCacheUsage
	}

	return snap, nil
}

// decodeLoadStatInt64 decodes a signed 64-bit integer field while rejecting
// msgpack nil (which DecodeInt64 otherwise silently coerces to 0) and uint64
// values above math.MaxInt64 (which DecodeInt64 otherwise wraps to negative).
func decodeLoadStatInt64(dec *msgpack.Decoder, code byte) (int64, error) {
	if code == msgpcode.Nil {
		return 0, errors.New("value must not be nil")
	}
	if code == msgpcode.Uint64 {
		u, err := dec.DecodeUint64()
		if err != nil {
			return 0, err
		}
		if u > math.MaxInt64 {
			return 0, fmt.Errorf("uint64 value %d overflows int64", u)
		}
		return int64(u), nil //#nosec G115 -- guarded by MaxInt64 check above
	}
	return dec.DecodeInt64()
}

func assignLoadStatField(snap *attrloadsnapshot.LoadSnapshot, pos int, v int64) error {
	switch pos {
	case 1:
		snap.RunningReqs = v
		snap.Present |= attrloadsnapshot.FieldRunningReqs
	case 2:
		snap.WaitingReqs = v
		snap.Present |= attrloadsnapshot.FieldWaitingReqs
	case 3:
		snap.KVUsedTokens = v
		snap.Present |= attrloadsnapshot.FieldKVUsedTokens
	case 4:
		snap.KVMaxTokens = v
		snap.Present |= attrloadsnapshot.FieldKVMaxTokens
	case 6:
		snap.WaitingUncachedTokens = v
		snap.Present |= attrloadsnapshot.FieldWaitingUncachedTokens
	case 7:
		snap.TotalTokens = v
		snap.Present |= attrloadsnapshot.FieldTotalTokens
	case 8:
		snap.MaxRunningReqs = v
		snap.Present |= attrloadsnapshot.FieldMaxRunningReqs
	case 9:
		snap.TotalPrefillUncachedTokens = v
		snap.Present |= attrloadsnapshot.FieldTotalPrefillUncachedTokens
	case 10:
		snap.TotalPrefillBusyMicros = v
		snap.Present |= attrloadsnapshot.FieldTotalPrefillBusyMicros
	case 11:
		snap.WaitingPrefetchTokens = v
		snap.Present |= attrloadsnapshot.FieldWaitingPrefetchTokens
	case 12:
		snap.TotalPrefetchTokens = v
		snap.Present |= attrloadsnapshot.FieldTotalPrefetchTokens
	case 13:
		snap.TotalPrefetchBusyMicros = v
		snap.Present |= attrloadsnapshot.FieldTotalPrefetchBusyMicros
	case 14:
		snap.TotalPrefillSteps = v
		snap.Present |= attrloadsnapshot.FieldTotalPrefillSteps
	case 15:
		snap.TotalDecodeSteps = v
		snap.Present |= attrloadsnapshot.FieldTotalDecodeSteps
	case 16:
		snap.TotalDecodeBusyMicros = v
		snap.Present |= attrloadsnapshot.FieldTotalDecodeBusyMicros
	case 17:
		snap.TotalPrefetchReqs = v
		snap.Present |= attrloadsnapshot.FieldTotalPrefetchReqs
	default:
		return errors.New("unexpected LoadStat field position")
	}
	return nil
}
