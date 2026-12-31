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
	"fmt"
	"math"
	"strconv"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
)

// isTokenIDStart reports whether c can begin a JSON number in the form the
// caller reads. The canonical form is a plain decimal integer, so only a
// digit starts one; the non-canonical forms the []any fallback reads — whole
// decimals ("12345.0"), exponents ("1e0"), negative zero ("-0.0") — can begin
// with '-' as well.
func isTokenIDStart(c byte, allowNonCanonical bool) bool {
	return (c >= '0' && c <= '9') || (allowNonCanonical && c == '-')
}

// parseCanonicalTokenIDArrays parses a non-empty JSON array of token-ID
// arrays. It reads the non-canonical number forms ParseTokenIDList reads,
// because both of its callers fall back through reqcommon.ParseTokenIDs.
//
// ok is false when data is not token IDs. err is non-nil only when data opens
// an array whose first element is a number and a later element is not a token
// ID: the error is the one the []any fallback produces for that element, so
// the caller can return it without that decode.
func parseCanonicalTokenIDArrays(data []byte) ([][]uint32, bool, error) {
	i := skipJSONSpace(data, 0)
	if i >= len(data) || data[i] != '[' {
		return nil, false, nil
	}
	i = skipJSONSpace(data, i+1)
	if i >= len(data) || data[i] == ']' {
		return nil, false, nil
	}

	// The first element decides the shape before anything is scanned or
	// allocated: a text array — the common shape that reaches this parser —
	// is refused without counting its commas.
	if data[i] != '[' {
		if !isTokenIDStart(data[i], true) {
			return nil, false, nil
		}
		tokenIDs, ok, err := parseCanonicalTokenIDs(data, true)
		if !ok {
			return nil, false, err
		}
		return [][]uint32{tokenIDs}, true, nil
	}
	j := skipJSONSpace(data, i+1)
	if j >= len(data) || !isTokenIDStart(data[j], true) {
		return nil, false, nil
	}

	tokenIDs := make([]uint32, 0, jsonTokenCount(data[i:]))
	arrays := make([][]uint32, 0, bytes.Count(data[i:], []byte{'['}))
	for {
		i = skipJSONSpace(data, i)
		if i >= len(data) || data[i] != '[' {
			return nil, false, nil
		}

		start := len(tokenIDs)
		var ok bool
		var err error
		tokenIDs, i, ok, err = parseCanonicalTokenIDArray(data, i+1, tokenIDs, true)
		if !ok {
			return nil, false, err
		}
		end := len(tokenIDs)
		arrays = append(arrays, tokenIDs[start:end:end])

		i = skipJSONSpace(data, i)
		switch {
		case i >= len(data):
			return nil, false, nil
		case data[i] == ']':
			i = skipJSONSpace(data, i+1)
			if i != len(data) {
				return nil, false, nil
			}
			return arrays, true, nil
		case data[i] == ',':
			i++
		default:
			return nil, false, nil
		}
	}
}

// ParseCanonicalTokenIDs parses a non-empty JSON array of canonical uint32
// values: plain decimal integers, the form a token ID has on the wire. A
// token written in any other number form — a whole decimal ("12345.0"), an
// exponent ("1e0") — is not canonical here; see ParseTokenIDList for the
// callers that read them.
func ParseCanonicalTokenIDs(data []byte) ([]uint32, bool) {
	tokenIDs, ok, _ := parseCanonicalTokenIDs(data, false)
	return tokenIDs, ok
}

// ParseTokenIDList parses a non-empty JSON array of token IDs in any number
// form encoding/json reads — the canonical integers, plus whole decimals
// ("12345.0") and exponents ("1e0") — and keeps the values
// reqcommon.ParseTokenIDs keeps: an integral number in [0, MaxUint32].
//
// It is for a caller whose fallback reads those forms too, which is a
// fallback through reqcommon.ParseTokenIDs. A caller whose fallback decodes
// into []uint32 rejects every other form, so reading one here would pass on
// input it would otherwise have refused, and it must keep using
// ParseCanonicalTokenIDs.
func ParseTokenIDList(data []byte) ([]uint32, bool) {
	tokenIDs, ok, _ := parseCanonicalTokenIDs(data, true)
	return tokenIDs, ok
}

// ScanTokenIDList is ParseTokenIDList for an array that starts at data[i], with
// the rest of the request body after it. It also returns the index after the
// array, so that a reqcommon.FieldScanner can read the IDs while the body is
// validated. ok is false when the value there is not such an array.
func ScanTokenIDList(data []byte, i int) (tokenIDs []uint32, end int, ok bool) {
	return scanTokenIDs(data, i, true)
}

// ScanCanonicalTokenIDs is ScanTokenIDList for the IDs that
// ParseCanonicalTokenIDs reads.
func ScanCanonicalTokenIDs(data []byte, i int) (tokenIDs []uint32, end int, ok bool) {
	return scanTokenIDs(data, i, false)
}

func scanTokenIDs(data []byte, i int, allowNonCanonical bool) ([]uint32, int, bool) {
	if i >= len(data) || data[i] != '[' {
		return nil, 0, false
	}
	i = skipJSONSpace(data, i+1)
	if i >= len(data) || !isTokenIDStart(data[i], allowNonCanonical) {
		return nil, 0, false
	}
	// Token IDs hold no bracket, so the array ends at the first one.
	length := bytes.IndexByte(data[i:], ']')
	if length < 0 {
		return nil, 0, false
	}
	tokenIDs, end, ok, _ := parseCanonicalTokenIDArray(data, i, make([]uint32, 0, jsonTokenCount(data[i:i+length])), allowNonCanonical)
	return tokenIDs, end, ok
}

// parseCanonicalTokenIDs parses one flat array. ok is false when data is not
// one; err is non-nil only when the array opened with a number and a later
// element is not a token ID, the error the []any fallback produces.
func parseCanonicalTokenIDs(data []byte, allowNonCanonical bool) ([]uint32, bool, error) {
	i := skipJSONSpace(data, 0)
	if i >= len(data) || data[i] != '[' {
		return nil, false, nil
	}
	i = skipJSONSpace(data, i+1)
	if i >= len(data) || data[i] == ']' || data[i] == '[' || !isTokenIDStart(data[i], allowNonCanonical) {
		return nil, false, nil
	}

	tokenIDs, i, ok, err := parseCanonicalTokenIDArray(data, i, make([]uint32, 0, jsonTokenCount(data[i:])), allowNonCanonical)
	if !ok || skipJSONSpace(data, i) != len(data) {
		return nil, false, err
	}
	return tokenIDs, true, nil
}

// parseCanonicalTokenIDArray reads the elements of one JSON array into
// tokenIDs, starting at data[i] and returning the offset just past the
// closing ']'. The canonical form is a plain decimal integer; with
// allowNonCanonical the other JSON number forms are read where the scanner
// meets them, with the values reqcommon.ParseTokenIDs keeps, so a client
// that serializes token IDs from float data ("12345.0") or writes an
// exponent ("1e0") costs no more than an integer client.
//
// ok is false when the array is not token IDs. err is non-nil only when the
// array opened with a number and an element is not a token ID: the wrapped
// error is the one the []any fallback produces for that element, so an
// owner can return it without that decode. A payload that is not valid
// JSON keeps err nil, so the owner's json.Unmarshal reports it.
func parseCanonicalTokenIDArray(data []byte, i int, tokenIDs []uint32, allowNonCanonical bool) ([]uint32, int, bool, error) {
	i = skipJSONSpace(data, i)
	if i >= len(data) || !isTokenIDStart(data[i], allowNonCanonical) {
		return nil, 0, false, nil
	}

	for index := 0; ; index++ {
		start := i
		routed := false
		if allowNonCanonical && data[i] == '-' {
			// A negative literal: read the whole number the way the fallback
			// does, and let the value checks reject it.
			routed = true
		} else {
			value := uint64(0)
			for i < len(data) && data[i] >= '0' && data[i] <= '9' {
				value = value*10 + uint64(data[i]-'0')
				if value > math.MaxUint32 {
					// The digits alone are past the range, but an exponent
					// can bring the value back down ("10000000000e-9"): re-read
					// the whole literal. The canonical reader refuses the
					// element instead.
					if !allowNonCanonical {
						return nil, 0, false, nil
					}
					routed = true
					break
				}
				i++
			}
			if !routed {
				if data[start] == '0' && i-start > 1 {
					// Leading zeros are not valid JSON; the fallback reports
					// the syntax error.
					return nil, 0, false, nil
				}
				if allowNonCanonical && i < len(data) {
					switch data[i] {
					case '.':
						// A client that serializes token IDs from float data
						// writes "12345.0". The value is the same integer, so
						// read it here rather than falling back to decoding the
						// whole array into []any, which allocates a float64 and
						// a slice slot per token. Only zeros may follow the
						// dot, and a delimiter must end them: digits or an
						// exponent ("1.01", "1.0e-1") re-read the literal.
						i++
						fractionStart := i
						for i < len(data) && data[i] == '0' {
							i++
						}
						if i == fractionStart || (i < len(data) && !isJSONNumberDelimiter(data[i])) {
							routed = true
						}
					case 'e', 'E':
						routed = true
					}
				}
				if !routed {
					if value > math.MaxUint32 {
						// Unreachable: the digit loop routes on overflow.
						return nil, 0, false, nil
					}
					tokenIDs = append(tokenIDs, uint32(value))
				}
			}
		}
		if routed {
			id, end, ok := parseJSONNumberTokenID(data, start)
			if !ok {
				return nil, 0, false, invalidTokenIDError(data, start, index)
			}
			tokenIDs = append(tokenIDs, id)
			i = end
		}

		i = skipJSONSpace(data, i)
		switch {
		case i >= len(data):
			return nil, 0, false, nil
		case data[i] == ']':
			return tokenIDs, i + 1, true, nil
		case data[i] == ',':
			i = skipJSONSpace(data, i+1)
			if i >= len(data) || !isTokenIDStart(data[i], allowNonCanonical) {
				return nil, 0, false, nil
			}
		default:
			return nil, 0, false, nil
		}
	}
}

// parseJSONNumberTokenID reads the JSON number at data[start] and reports
// whether its value is a token ID: an integral number in [0, MaxUint32],
// the values reqcommon.ParseTokenIDs keeps. It returns the offset of the
// first byte past the literal.
func parseJSONNumberTokenID(data []byte, start int) (uint32, int, bool) {
	end := start
	for end < len(data) && !isJSONNumberDelimiter(data[end]) {
		end++
	}
	raw := data[start:end]
	if !json.Valid(raw) {
		return 0, 0, false
	}
	v, err := strconv.ParseFloat(string(raw), 64)
	if err != nil || v < 0 || v != math.Trunc(v) || v > math.MaxUint32 || v > float64(math.MaxInt) {
		return 0, 0, false
	}
	return uint32(v), end, true //#nosec G115 -- integral and in [0, MaxUint32] above
}

// isJSONNumberDelimiter reports whether c can follow a JSON number inside an
// array: an element separator, the closing bracket, or whitespace.
func isJSONNumberDelimiter(c byte) bool {
	switch c {
	case ' ', '\t', '\n', '\r', ',', ']':
		return true
	}
	return false
}

// invalidTokenIDsError reports that a JSON array whose first element is a
// number holds an element that is not a token ID. It wraps the error the
// []any fallback produces for that element, so an owner can return it
// without that fallback's per-token allocation; GenerateRequest tells it
// from the other decode errors with errors.As and skips its own fallback.
type invalidTokenIDsError struct {
	err error
}

func (e *invalidTokenIDsError) Error() string { return e.err.Error() }
func (e *invalidTokenIDsError) Unwrap() error { return e.err }

// invalidTokenIDError reports the error reqcommon.ParseTokenIDs produces for
// the JSON number at data[start] at the given index, or nil when the fallback
// reports something else instead: a literal that is not valid JSON, or a
// value no float64 holds, which json.Unmarshal reports.
func invalidTokenIDError(data []byte, start, index int) error {
	end := start
	for end < len(data) && !isJSONNumberDelimiter(data[end]) {
		end++
	}
	raw := data[start:end]
	if !json.Valid(raw) {
		return nil
	}
	v, err := strconv.ParseFloat(string(raw), 64)
	if err != nil {
		return nil
	}
	if n, err := reqcommon.NonNegativeInt(v); err != nil {
		return &invalidTokenIDsError{fmt.Errorf("token id at index %d: %w", index, err)}
	} else if int64(n) > math.MaxUint32 {
		return &invalidTokenIDsError{fmt.Errorf("token id at index %d is above the uint32 range: %d", index, n)}
	}
	return nil
}

// jsonTokenCount is an upper bound on the elements of a token-ID array: its
// comma count plus one. Commas inside a string element only size the result
// larger.
func jsonTokenCount(data []byte) int {
	return bytes.Count(data, []byte{','}) + 1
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
