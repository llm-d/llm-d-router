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
	"errors"
	"fmt"
	"math"
	"strconv"
	"strings"
	"unicode/utf8"
)

const (
	// MaxMMHashesHeaderBytes caps the encoded byte length of MMHashesHeaderKey.
	MaxMMHashesHeaderBytes = 16 * 1024
	// MaxMMHashesEntries caps the number of multimodal entries carried in MMHashesHeaderKey.
	MaxMMHashesEntries = 128
)

var (
	// ErrMMHashesTooLarge reports a header value that exceeds MaxMMHashesHeaderBytes.
	ErrMMHashesTooLarge = errors.New("mm_hashes header exceeds byte limit")
	// ErrMMHashesTooManyEntries reports an entry list that exceeds MaxMMHashesEntries.
	ErrMMHashesTooManyEntries = errors.New("mm_hashes header exceeds entry limit")
	// ErrMMHashesInvalid reports malformed syntax or invalid field values in MMHashesHeaderKey.
	ErrMMHashesInvalid = errors.New("mm_hashes header is malformed")
)

// MMHashEntry carries one multimodal item's modality, content hash, and
// optional placeholder token span for MMHashesHeaderKey.
type MMHashEntry struct {
	Modality       Modality
	Hash           string
	HasPlaceholder bool
	Offset         int
	Length         int
}

// EncodeMMHashes serializes entries into the ASCII wire value for
// MMHashesHeaderKey. Each entry is formatted as "<modality>:<hash>" or
// "<modality>:<hash>@<offset>:<length>" and joined with commas. Delimiters,
// percent signs, whitespace, and non-printable bytes inside modality and hash
// are percent-encoded so the result stays valid HTTP/2 and gRPC ASCII metadata.
//
// An empty slice returns an empty string and nil error. Inputs that exceed
// MaxMMHashesEntries or MaxMMHashesHeaderBytes, or contain invalid fields,
// return an error.
func EncodeMMHashes(entries []MMHashEntry) (string, error) {
	if len(entries) == 0 {
		return "", nil
	}
	if len(entries) > MaxMMHashesEntries {
		return "", fmt.Errorf("%w: %d > %d", ErrMMHashesTooManyEntries, len(entries), MaxMMHashesEntries)
	}

	totalLen := 0
	for i, e := range entries {
		if e.Modality == "" {
			return "", fmt.Errorf("%w: entry %d has empty modality", ErrMMHashesInvalid, i)
		}
		if e.Hash == "" {
			return "", fmt.Errorf("%w: entry %d has empty hash", ErrMMHashesInvalid, i)
		}
		if !utf8.ValidString(string(e.Modality)) || !utf8.ValidString(e.Hash) {
			return "", fmt.Errorf("%w: entry %d contains invalid UTF-8", ErrMMHashesInvalid, i)
		}
		if i > 0 {
			totalLen++
		}
		totalLen += escapedMMTokenLen(string(e.Modality)) + 1 + escapedMMTokenLen(e.Hash)
		if e.HasPlaceholder {
			if e.Offset < 0 || e.Length < 0 || e.Offset > math.MaxInt-e.Length {
				return "", fmt.Errorf("%w: entry %d has invalid placeholder (%d, %d)", ErrMMHashesInvalid, i, e.Offset, e.Length)
			}
			totalLen += 1 + decimalIntLen(e.Offset) + 1 + decimalIntLen(e.Length)
		}
		if totalLen > MaxMMHashesHeaderBytes {
			return "", fmt.Errorf("%w: exceeds %d bytes", ErrMMHashesTooLarge, MaxMMHashesHeaderBytes)
		}
	}

	var b strings.Builder
	b.Grow(totalLen)
	var numBuf [24]byte
	for i, e := range entries {
		if i > 0 {
			b.WriteByte(',')
		}
		writeEscapedMMToken(&b, string(e.Modality))
		b.WriteByte(':')
		writeEscapedMMToken(&b, e.Hash)
		if e.HasPlaceholder {
			b.WriteByte('@')
			b.Write(strconv.AppendInt(numBuf[:0], int64(e.Offset), 10))
			b.WriteByte(':')
			b.Write(strconv.AppendInt(numBuf[:0], int64(e.Length), 10))
		}
	}
	return b.String(), nil
}

// DecodeMMHashes parses a wire value produced by EncodeMMHashes. An empty
// string returns nil with no error. Values that exceed MaxMMHashesHeaderBytes
// or MaxMMHashesEntries, or contain malformed syntax or out-of-range spans,
// return an error.
func DecodeMMHashes(header string) ([]MMHashEntry, error) {
	if header == "" {
		return nil, nil
	}
	if len(header) > MaxMMHashesHeaderBytes {
		return nil, fmt.Errorf("%w: %d > %d", ErrMMHashesTooLarge, len(header), MaxMMHashesHeaderBytes)
	}

	entryCount := strings.Count(header, ",") + 1
	if entryCount > MaxMMHashesEntries {
		return nil, fmt.Errorf("%w: %d > %d", ErrMMHashesTooManyEntries, entryCount, MaxMMHashesEntries)
	}

	entries := make([]MMHashEntry, 0, entryCount)
	rest := header
	for {
		var rawEntry string
		if idx := strings.IndexByte(rest, ','); idx >= 0 {
			rawEntry = rest[:idx]
			rest = rest[idx+1:]
		} else {
			rawEntry = rest
			rest = ""
		}

		entry, err := decodeMMHashEntry(rawEntry)
		if err != nil {
			return nil, err
		}
		entries = append(entries, entry)

		if len(entries) == entryCount {
			break
		}
	}
	return entries, nil
}

func decodeMMHashEntry(raw string) (MMHashEntry, error) {
	if raw == "" {
		return MMHashEntry{}, fmt.Errorf("%w: empty entry", ErrMMHashesInvalid)
	}
	rawMod, afterMod, ok := strings.Cut(raw, ":")
	if !ok || rawMod == "" || afterMod == "" {
		return MMHashEntry{}, fmt.Errorf("%w: expected modality:hash", ErrMMHashesInvalid)
	}

	rawHash, rawSpan, hasSpan := strings.Cut(afterMod, "@")
	if rawHash == "" {
		return MMHashEntry{}, fmt.Errorf("%w: empty hash", ErrMMHashesInvalid)
	}
	if strings.IndexByte(rawHash, ':') >= 0 {
		return MMHashEntry{}, fmt.Errorf("%w: unexpected ':' in hash", ErrMMHashesInvalid)
	}

	mod, err := unescapeMMToken(rawMod)
	if err != nil {
		return MMHashEntry{}, err
	}
	hash, err := unescapeMMToken(rawHash)
	if err != nil {
		return MMHashEntry{}, err
	}
	if mod == "" || hash == "" {
		return MMHashEntry{}, fmt.Errorf("%w: empty modality or hash", ErrMMHashesInvalid)
	}

	entry := MMHashEntry{
		Modality: Modality(mod),
		Hash:     hash,
	}
	if hasSpan {
		rawOff, rawLen, ok := strings.Cut(rawSpan, ":")
		if !ok || rawOff == "" || rawLen == "" {
			return MMHashEntry{}, fmt.Errorf("%w: expected @offset:length", ErrMMHashesInvalid)
		}
		offset, err := parseStrictNonNegativeInt(rawOff)
		if err != nil {
			return MMHashEntry{}, err
		}
		length, err := parseStrictNonNegativeInt(rawLen)
		if err != nil {
			return MMHashEntry{}, err
		}
		if offset > math.MaxInt-length {
			return MMHashEntry{}, fmt.Errorf("%w: placeholder span overflows int", ErrMMHashesInvalid)
		}
		entry.HasPlaceholder = true
		entry.Offset = offset
		entry.Length = length
	}
	return entry, nil
}

func isUnescapedMMByte(c byte) bool {
	return c > 0x20 && c <= 0x7E && c != '%' && c != ',' && c != ':' && c != '@'
}

func escapedMMTokenLen(s string) int {
	n := len(s)
	for i := 0; i < len(s); i++ {
		if !isUnescapedMMByte(s[i]) {
			n += 2
		}
	}
	return n
}

func writeEscapedMMToken(b *strings.Builder, s string) {
	const hexUpper = "0123456789ABCDEF"
	for i := 0; i < len(s); i++ {
		c := s[i]
		if isUnescapedMMByte(c) {
			b.WriteByte(c)
			continue
		}
		b.WriteByte('%')
		b.WriteByte(hexUpper[c>>4])
		b.WriteByte(hexUpper[c&0x0F])
	}
}

func unescapeMMToken(s string) (string, error) {
	if strings.IndexByte(s, '%') < 0 {
		for i := 0; i < len(s); i++ {
			if !isUnescapedMMByte(s[i]) {
				return "", fmt.Errorf("%w: invalid character in token", ErrMMHashesInvalid)
			}
		}
		return s, nil
	}

	buf := make([]byte, 0, len(s))
	for i := 0; i < len(s); i++ {
		c := s[i]
		if c == '%' {
			if i+2 >= len(s) {
				return "", fmt.Errorf("%w: truncated percent escape", ErrMMHashesInvalid)
			}
			hi, okHi := fromHexByte(s[i+1])
			lo, okLo := fromHexByte(s[i+2])
			if !okHi || !okLo {
				return "", fmt.Errorf("%w: invalid percent escape", ErrMMHashesInvalid)
			}
			buf = append(buf, (hi<<4)|lo)
			i += 2
			continue
		}
		if !isUnescapedMMByte(c) {
			return "", fmt.Errorf("%w: invalid character in token", ErrMMHashesInvalid)
		}
		buf = append(buf, c)
	}
	if !utf8.Valid(buf) {
		return "", fmt.Errorf("%w: decoded token is not valid UTF-8", ErrMMHashesInvalid)
	}
	return string(buf), nil
}

func fromHexByte(c byte) (byte, bool) {
	switch {
	case c >= '0' && c <= '9':
		return c - '0', true
	case c >= 'A' && c <= 'F':
		return c - 'A' + 10, true
	case c >= 'a' && c <= 'f':
		return c - 'a' + 10, true
	default:
		return 0, false
	}
}

func parseStrictNonNegativeInt(s string) (int, error) {
	if s == "" {
		return 0, fmt.Errorf("%w: empty integer", ErrMMHashesInvalid)
	}
	for i := 0; i < len(s); i++ {
		if s[i] < '0' || s[i] > '9' {
			return 0, fmt.Errorf("%w: non-digit in placeholder span", ErrMMHashesInvalid)
		}
	}
	v, err := strconv.ParseInt(s, 10, 0)
	if err != nil || v < 0 {
		return 0, fmt.Errorf("%w: placeholder span out of range", ErrMMHashesInvalid)
	}
	return int(v), nil
}

func decimalIntLen(n int) int {
	l := 1
	for n >= 10 {
		n /= 10
		l++
	}
	return l
}
