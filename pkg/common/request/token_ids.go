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

package request

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"strconv"
)

// ParseTokenIDs converts a JSON-decoded array of numbers into token IDs.
// Each element is read by NonNegativeInt and must also be at most MaxUint32;
// the error names the offending index.
func ParseTokenIDs(values []any) ([]uint32, error) {
	ids := make([]uint32, len(values))
	for i, v := range values {
		n, err := NonNegativeInt(v)
		if err != nil {
			return nil, fmt.Errorf("token id at index %d: %w", i, err)
		}
		// int64 keeps the comparison compilable where int is 32 bits.
		if int64(n) > math.MaxUint32 {
			return nil, fmt.Errorf("token id at index %d is above the uint32 range: %d", i, n)
		}
		ids[i] = uint32(n) //#nosec G115 -- guarded by [0, MaxUint32] above
	}
	return ids, nil
}

// RawTokenIDs holds a validated, nonempty array until the caller checks its token limit.
type RawTokenIDs struct {
	data  []byte
	count int
}

// The JSON visitor already validated the array. A string or nested value
// fails the first-byte check before any comma inside it can split a token.
func tokenNumber(elem []byte) (float64, bool) {
	if len(elem) == 0 || (elem[0] != '-' && (elem[0] < '0' || elem[0] > '9')) {
		return 0, false
	}
	// Strip redundant padding before converting to string. Leave long
	// significant literals to the standard decoder.
	var buf [32]byte
	if len(elem) > len(buf) {
		if i := bytes.IndexAny(elem, "eE"); i >= 0 {
			start := i + 1
			if elem[start] == '+' || elem[start] == '-' {
				start++
			}
			digits := bytes.TrimLeft(elem[start:], "0")
			if len(digits) == 0 {
				elem = elem[:i]
			} else if start+len(digits) <= len(buf) {
				elem = append(append(buf[:0], elem[:start]...), digits...)
			}
		}
		if len(elem) > len(buf) && bytes.IndexByte(elem, '.') >= 0 && !bytes.ContainsAny(elem, "eE") {
			elem = bytes.TrimRight(elem, "0")
		}
		if len(elem) > len(buf) {
			return 0, false
		}
	}
	n, err := strconv.ParseFloat(string(elem), 64)
	return n, err == nil && n >= 0 && n <= min(math.MaxInt, math.MaxUint32) && n == math.Trunc(n)
}

func scanTokenIDs(raw json.RawMessage) (RawTokenIDs, bool) {
	// Validate before allocating. An invalid last token sends the whole
	// array through the standard decoder for the original indexed error.
	parts := bytes.SplitSeq(raw[1:len(raw)-1], []byte{','})
	count := 0
	for part := range parts {
		if _, ok := tokenNumber(bytes.TrimSpace(part)); !ok {
			return RawTokenIDs{}, false
		}
		count++
	}

	// Own the array independently of stripped request fields. Plain integer
	// arrays already have the wire representation we need, including -0.
	if !bytes.ContainsAny(raw, " \t\r\n.eE") {
		return RawTokenIDs{data: bytes.Clone(raw), count: count}, true
	}
	data := make([]byte, 1, count*2+1)
	data[0] = '['
	for part := range bytes.SplitSeq(raw[1:len(raw)-1], []byte{','}) {
		if len(data) > 1 {
			data = append(data, ',')
		}
		n, _ := tokenNumber(bytes.TrimSpace(part))
		data = strconv.AppendFloat(data, n, 'f', -1, 64)
	}
	return RawTokenIDs{data: append(data, ']'), count: count}, true
}

// Len returns the number of tokens without allocating the ID slice.
func (a RawTokenIDs) Len() int { return a.count }

// IDs returns an independent slice of the validated tokens.
func (a RawTokenIDs) IDs() []uint32 {
	if a.count == 0 {
		return []uint32{}
	}

	// Bound the upfront allocation to 128 KiB. Longer arrays grow as
	// their validated tokens are materialized. Choose a fixed capacity
	// rather than passing the request-derived count to make.
	var capacity int
	switch {
	case a.count <= 16:
		capacity = 16
	case a.count <= 64:
		capacity = 64
	case a.count <= 256:
		capacity = 256
	case a.count <= 1024:
		capacity = 1024
	case a.count <= 4096:
		capacity = 4096
	case a.count <= 16384:
		capacity = 16384
	default:
		capacity = 32768
	}
	ids := make([]uint32, 0, capacity)
	for elem := range bytes.SplitSeq(a.data[1:len(a.data)-1], []byte{','}) {
		n, _ := strconv.ParseFloat(string(elem), 64)
		ids = append(ids, uint32(n))
	}
	return ids
}

// MarshalJSON preserves negative zero and does not materialize the token slice.
func (a RawTokenIDs) MarshalJSON() ([]byte, error) {
	if a.count == 0 {
		return []byte("[]"), nil
	}
	return bytes.Clone(a.data), nil
}
