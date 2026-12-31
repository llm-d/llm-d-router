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
	"encoding/binary"
	"math/bits"
	"strings"
)

// literalLetterRarity ranks lowercase ASCII letters by how often they appear
// in JSON text, so a literal search can anchor on its least frequent letter.
const literalLetterRarity = "etaoinshrdlcumwfgypbvkjxqz"

// LiteralAnchor picks the byte of literal that is expected to occur least
// often in JSON text. The anchor only decides how many candidate positions
// IndexLiteral verifies; it never changes the result.
func LiteralAnchor(literal []byte) int {
	// literalLetterRarity lists letters most frequent first, so the letter
	// with the highest index occurs least often.
	best, bestRank := 0, -1
	found := false
	for i, c := range literal {
		if c < 'a' || c > 'z' {
			continue
		}
		rank := strings.IndexByte(literalLetterRarity, c)
		if rank > bestRank {
			best, bestRank, found = i, rank, true
		}
	}
	if !found {
		return len(literal) / 2
	}
	return best
}

// LiteralMatcher holds precomputed SWAR masks for a short literal so repeated
// Index calls skip rebuilding the pattern, mask, and anchor broadcast.
type LiteralMatcher struct {
	literal    []byte
	pattern    uint64
	mask       uint64
	anchorMask uint64
	anchor     int
	fast       bool
}

// NewLiteralMatcher precomputes a SWAR matcher for literal. Literals outside
// the 3-8 byte fast path fall back to bytes.Index.
func NewLiteralMatcher(literal []byte) LiteralMatcher {
	m := LiteralMatcher{literal: literal}
	n := len(literal)
	if n < 3 || n > 8 {
		return m
	}
	anchor := LiteralAnchor(literal)
	var pattern uint64
	for j := range n {
		pattern |= uint64(literal[j]) << (8 * j)
	}
	mask := ^uint64(0)
	if n < 8 {
		mask = uint64(1)<<(8*n) - 1
	}
	m.pattern = pattern
	m.mask = mask
	m.anchorMask = uint64(literal[anchor]) * literalLowBitMask
	m.anchor = anchor
	m.fast = true
	return m
}

// Index returns the byte index of the first occurrence of the matcher's literal
// in data, or -1. It is equivalent to bytes.Index.
func (m LiteralMatcher) Index(data []byte) int {
	n := len(m.literal)
	if !m.fast || len(data) < n {
		return bytes.Index(data, m.literal)
	}
	last := len(data) - n
	i := 0
	for ; i+8 <= len(data); i += 8 {
		matches := literalAnchorMatches(binary.LittleEndian.Uint64(data[i:]), m.anchorMask)
		for matches != 0 {
			k := bits.TrailingZeros64(matches) >> 3
			matches &= matches - 1
			if s := literalMatchAt(data, m.literal, i+k-m.anchor, last, m.pattern, m.mask); s >= 0 {
				return s
			}
		}
	}
	// The word loop only verified anchors in the words it read. A match still
	// possible at the end has its anchor in the unread tail, so its start can
	// lie up to anchor bytes before i.
	tail := max(i-m.anchor, 0)
	if tail <= last {
		if j := bytes.Index(data[tail:], m.literal); j >= 0 {
			return tail + j
		}
	}
	return -1
}

// IndexLiteral returns the byte index of the first occurrence of literal in
// data, or -1. It is equivalent to bytes.Index, but scans eight bytes at a
// time for literal[anchor] and verifies each candidate, which is faster for
// short literals in small JSON fragments. anchor must index literal; pass the
// result of LiteralAnchor computed once per literal.
func IndexLiteral(data, literal []byte, anchor int) int {
	n := len(literal)
	if n < 3 || n > 8 || len(data) < n || anchor < 0 || anchor >= n {
		return bytes.Index(data, literal)
	}
	var pattern uint64
	for j := range n {
		pattern |= uint64(literal[j]) << (8 * j)
	}
	mask := ^uint64(0)
	if n < 8 {
		mask = uint64(1)<<(8*n) - 1
	}
	m := LiteralMatcher{
		literal:    literal,
		pattern:    pattern,
		mask:       mask,
		anchorMask: uint64(literal[anchor]) * literalLowBitMask,
		anchor:     anchor,
		fast:       true,
	}
	return m.Index(data)
}

// literalAnchorMatches returns a high bit in every lane of w that holds the
// anchor byte.
func literalAnchorMatches(w, anchorMask uint64) uint64 {
	x := w ^ anchorMask
	return (x - literalLowBitMask) & ^x & literalHighBitMask
}

// literalMatchAt reports start if literal occurs at start in data, else -1.
func literalMatchAt(data, literal []byte, start, last int, pattern, mask uint64) int {
	if start < 0 || start > last {
		return -1
	}
	if start+8 <= len(data) {
		if binary.LittleEndian.Uint64(data[start:])&mask == pattern {
			return start
		}
		return -1
	}
	if bytes.Equal(data[start:start+len(literal)], literal) {
		return start
	}
	return -1
}

const (
	literalLowBitMask  = 0x0101010101010101
	literalHighBitMask = 0x8080808080808080
)
