/*
Copyright 2026 The Kubernetes Authors.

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
	"io"
	"math"
)

// parseCanonicalTokenIDArrays parses a non-empty JSON array of token-ID arrays.
// It reads a token written as a whole decimal ("12345.0") as ParseWholeDecimalTokenIDs
// does: both of its callers fall back through reqcommon.ParseTokenIDs.
func parseCanonicalTokenIDArrays(data []byte) ([][]uint32, bool) {
	i := skipJSONSpace(data, 0)
	if i >= len(data) || data[i] != '[' {
		return nil, false
	}
	i = skipJSONSpace(data, i+1)
	if i >= len(data) || data[i] == ']' {
		return nil, false
	}

	if data[i] != '[' {
		tokenIDs, ok := parseCanonicalTokenIDs(data, true)
		if !ok {
			return nil, false
		}
		return [][]uint32{tokenIDs}, true
	}

	tokenCapacity, arrayCapacity := 1, 0
	for _, c := range data {
		switch c {
		case ',':
			tokenCapacity++
		case '[':
			arrayCapacity++
		}
	}

	tokenIDs := make([]uint32, 0, tokenCapacity)
	arrays := make([][]uint32, 0, arrayCapacity-1)
	for {
		i = skipJSONSpace(data, i)
		if i >= len(data) || data[i] != '[' {
			return nil, false
		}

		start := len(tokenIDs)
		var ok bool
		tokenIDs, i, ok = parseCanonicalTokenIDArray(data, i+1, tokenIDs, true)
		if !ok {
			return nil, false
		}
		end := len(tokenIDs)
		arrays = append(arrays, tokenIDs[start:end:end])

		i = skipJSONSpace(data, i)
		switch {
		case i >= len(data):
			return nil, false
		case data[i] == ']':
			i = skipJSONSpace(data, i+1)
			if i != len(data) {
				return nil, false
			}
			return arrays, true
		case data[i] == ',':
			i++
		default:
			return nil, false
		}
	}
}

// ParseCanonicalTokenIDs parses a non-empty JSON array of canonical uint32 values:
// plain decimal integers, the form a token ID has on the wire. A token written as
// a whole decimal ("12345.0") is not canonical here; see
// ParseWholeDecimalTokenIDs for the callers that read it.
func ParseCanonicalTokenIDs(data []byte) ([]uint32, bool) {
	return parseCanonicalTokenIDs(data, false)
}

// ParseWholeDecimalTokenIDs parses the same arrays as ParseCanonicalTokenIDs, plus
// tokens written as a whole decimal ("12345.0"), the form a client that serializes
// token IDs from float data produces.
//
// It is for a caller whose fallback reads that form too, which is a fallback
// through reqcommon.ParseTokenIDs. A caller whose fallback decodes into []uint32
// rejects every decimal form, so accepting one here would pass on input it would
// otherwise have refused, and it must keep using ParseCanonicalTokenIDs.
func ParseWholeDecimalTokenIDs(data []byte) ([]uint32, bool) {
	return parseCanonicalTokenIDs(data, true)
}

func parseCanonicalTokenIDs(data []byte, allowWholeDecimal bool) ([]uint32, bool) {
	i := skipJSONSpace(data, 0)
	if i >= len(data) || data[i] != '[' {
		return nil, false
	}
	i = skipJSONSpace(data, i+1)
	if i >= len(data) || data[i] == ']' || data[i] == '[' {
		return nil, false
	}

	capacity := 1
	for _, c := range data {
		if c == ',' {
			capacity++
		}
	}
	tokenIDs, i, ok := parseCanonicalTokenIDArray(data, i, make([]uint32, 0, capacity), allowWholeDecimal)
	if !ok || skipJSONSpace(data, i) != len(data) {
		return nil, false
	}
	return tokenIDs, true
}

func parseCanonicalTokenIDArray(data []byte, i int, tokenIDs []uint32, allowWholeDecimal bool) ([]uint32, int, bool) {
	i = skipJSONSpace(data, i)
	if i >= len(data) || data[i] < '0' || data[i] > '9' {
		return nil, 0, false
	}

	for {
		start := i
		value := uint64(0)
		for i < len(data) && data[i] >= '0' && data[i] <= '9' {
			value = value*10 + uint64(data[i]-'0')
			if value > math.MaxUint32 {
				return nil, 0, false
			}
			i++
		}
		if data[start] == '0' && i-start > 1 {
			return nil, 0, false
		}
		// A client that serializes token IDs from float data writes "12345.0".
		// The value is the same integer, so read it here rather than let the
		// caller fall back to decoding the whole array into []any, which
		// allocates a float64 and a slice slot per token.
		if allowWholeDecimal && i < len(data) && data[i] == '.' {
			i++
			fractionStart := i
			for i < len(data) && data[i] == '0' {
				i++
			}
			// Reject an empty fraction ("1.") or a non-zero first digit ("1.5").
			// Digits or exponents after zeros ("1.01", "1.0e-1") fail the
			// delimiter check below.
			if i == fractionStart {
				return nil, 0, false
			}
		}
		tokenIDs = append(tokenIDs, uint32(value))

		i = skipJSONSpace(data, i)
		switch {
		case i >= len(data):
			return nil, 0, false
		case data[i] == ']':
			return tokenIDs, i + 1, true
		case data[i] == ',':
			i = skipJSONSpace(data, i+1)
			if i >= len(data) || data[i] < '0' || data[i] > '9' {
				return nil, 0, false
			}
		default:
			return nil, 0, false
		}
	}
}

func skipJSONSpace(data []byte, i int) int {
	for i < len(data) {
		switch data[i] {
		case ' ', '\t', '\n', '\r':
			i++
		default:
			return i
		}
	}
	return i
}

// looksLikeTokenIDArray reports whether data opens an array whose first element
// could be a token ID: '[' followed by '-' or a digit, with a second '[' first
// when nested rows are allowed. Every RFC 8259 number starts with '-' or '0'-'9',
// so a payload that fails this check is not a token-ID array. The check runs
// before a decoder exists, so a text prompt — the common shape — is refused
// without dec.Token() buffering and discarding it. An empty array fails the
// number check too, and its owners give it a meaning of their own.
func looksLikeTokenIDArray(data []byte, allowNested bool) (nested bool, ok bool) {
	i := skipJSONSpace(data, 0)
	if i >= len(data) || data[i] != '[' {
		return false, false
	}
	i = skipJSONSpace(data, i+1)
	if i >= len(data) {
		return false, false
	}
	if allowNested && data[i] == '[' {
		nested = true
		i = skipJSONSpace(data, i+1)
		if i >= len(data) {
			return false, false
		}
	}
	c := data[i]
	return nested, c == '-' || (c >= '0' && c <= '9')
}

// parseTokenIDRows decodes a non-empty JSON array of token IDs one number at a
// time, in any form encoding/json reads — "1", "1.0", "1e0" — and keeps the values
// reqcommon.ParseTokenIDs keeps: an integral number in [0, MaxUint32].
//
// It is the fallback for an array the canonical scanner refuses, and it replaces
// decoding the array into []any, which allocates a float64 and a slice slot per
// token: 112 MB for a million-token array whose single element is written as
// "1e0". A flat array yields one row, a nested one a row per array, the shape
// Prompt and EmbeddingsInput keep. Nothing is decoded for a payload of another
// shape, so the caller still owns those.
func parseTokenIDRows(data []byte) ([][]uint32, bool) {
	nested, ok := looksLikeTokenIDArray(data, true)
	if !ok {
		return nil, false
	}
	dec := json.NewDecoder(bytes.NewReader(data))
	if !expectJSONDelim(dec, '[') {
		return nil, false
	}
	if nested {
		var rows [][]uint32
		for dec.More() {
			if !expectJSONDelim(dec, '[') {
				return nil, false
			}
			ids, ok := decodeTokenIDNumbers(dec, 0)
			if !ok || !expectJSONDelim(dec, ']') {
				return nil, false
			}
			rows = append(rows, ids)
		}
		if !expectJSONDelim(dec, ']') || !jsonDrained(dec) {
			return nil, false
		}
		return rows, true
	}
	ids, ok := decodeTokenIDNumbers(dec, jsonTokenCount(data))
	if !ok || !expectJSONDelim(dec, ']') || !jsonDrained(dec) {
		return nil, false
	}
	return [][]uint32{ids}, true
}

// parseTokenIDListTokens decodes one flat, non-empty JSON array of token IDs, for
// a field that holds a list rather than a list of lists (token_ids).
func parseTokenIDListTokens(data []byte) ([]uint32, bool) {
	if _, ok := looksLikeTokenIDArray(data, false); !ok {
		return nil, false
	}
	dec := json.NewDecoder(bytes.NewReader(data))
	if !expectJSONDelim(dec, '[') {
		return nil, false
	}
	ids, ok := decodeTokenIDNumbers(dec, jsonTokenCount(data))
	if !ok || !expectJSONDelim(dec, ']') || !jsonDrained(dec) {
		return nil, false
	}
	return ids, true
}

// jsonTokenCount is the comma count of a flat array plus one: the number of
// elements it holds.
func jsonTokenCount(data []byte) int {
	return bytes.Count(data, []byte{','}) + 1
}

// decodeTokenIDNumbers reads the numbers of one array, up to the closing bracket
// its caller consumes. capacity sizes the result; a flat array passes its own
// token count, since growing to a million tokens reallocates the slice five times.
func decodeTokenIDNumbers(dec *json.Decoder, capacity int) ([]uint32, bool) {
	// The destination is reused across elements: declaring it per element makes
	// the address handed to the decoder a heap allocation per token.
	var f float64
	ids := make([]uint32, 0, capacity)
	for dec.More() {
		// Decoding a JSON null into a number succeeds and leaves the destination
		// untouched, so the destination starts as a NaN no number literal can
		// produce, and a null is the value that survives.
		f = math.NaN()
		if err := dec.Decode(&f); err != nil || math.IsNaN(f) {
			return nil, false
		}
		// The bounds reqcommon.ParseTokenIDs applies: an integral value that an
		// int holds and that a uint32 holds. Every such value fits a float64
		// exactly, so the conversion below cannot move it.
		if f < 0 || f != math.Trunc(f) || f > math.MaxUint32 || f > float64(math.MaxInt) {
			return nil, false
		}
		ids = append(ids, uint32(f)) //#nosec G115 -- integral and in [0, MaxUint32] above
	}
	if len(ids) == 0 {
		return nil, false
	}
	return ids, true
}

// expectJSONDelim consumes the next token and reports whether it is delim. The
// decoder owns the separators, so a caller reads elements in a loop and this
// handles the brackets around them.
func expectJSONDelim(dec *json.Decoder, delim json.Delim) bool {
	token, err := dec.Token()
	return err == nil && token == delim
}

// jsonDrained reports whether the decoder reached the end of its input, which
// fails on trailing bytes the array it read does not cover.
func jsonDrained(dec *json.Decoder) bool {
	_, err := dec.Token()
	return err == io.EOF
}
