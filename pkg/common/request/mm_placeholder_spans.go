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
	"strconv"
	"strings"

	"golang.org/x/net/http/httpguts"
)

// MMPlaceholderSpansHeaderKey describes the collapsed multimodal placeholder
// spans of a /inference/v1/generate request whose content_parts carry raw
// media (render with mm_payload: none). Each collapsed span is one token
// standing for a run of copies of itself, so the EPP can rebuild the expanded
// prompt and its multimodal features without the media. The coordinator sets
// it on outbound calls, drops a client copy on ingress, and the EPP removes it
// before forwarding to a model server.
const MMPlaceholderSpansHeaderKey = "x-llm-d-mm-placeholder-spans"

// MMPlaceholderSpan is one collapsed placeholder span of a prompt.
type MMPlaceholderSpan struct {
	// CollapsedOffset is the index of the span's single token in the
	// collapsed token_ids.
	CollapsedOffset int
	// ExpandedLength is the number of tokens the span stands for once the
	// model server expands it.
	ExpandedLength int
	// Modality of the item, as in the render step's mm_hashes keys.
	Modality Modality
	// Hash is the render step's mm_hashes value for the item, unchanged, so
	// the KV block keys it feeds match the blocks the engine reports.
	Hash string
}

// FormatMMPlaceholderSpans encodes spans as the header value: comma-separated
// collapsed_offset:expanded_length:modality:hash entries in prompt order. It
// rejects a negative offset, a length below 1, an empty modality or hash, one
// with a separator, and a hash that HTTP would not deliver unchanged: one that
// ends in a space or tab, which readers trim, or holds a control character. A
// value longer than maxBytes is rejected before anything is allocated for it.
func FormatMMPlaceholderSpans(spans []MMPlaceholderSpan, maxBytes int) (string, error) {
	size := max(len(spans)-1, 0) // commas
	for i, s := range spans {
		if s.CollapsedOffset < 0 || s.ExpandedLength < 1 {
			return "", fmt.Errorf("span %d: offset must be non-negative and length at least 1", i)
		}
		size += 3 + decimalLen(s.CollapsedOffset) + decimalLen(s.ExpandedLength) + len(s.Modality) + len(s.Hash)
		if size > maxBytes {
			return "", fmt.Errorf("%d spans need more than %d bytes", len(spans), maxBytes)
		}
		if err := checkMMEntry(s.Modality, s.Hash); err != nil {
			return "", fmt.Errorf("span %d: %w", i, err)
		}
	}
	var b strings.Builder
	b.Grow(size)
	var digits [20]byte
	for i, s := range spans {
		if i > 0 {
			b.WriteByte(',')
		}
		b.Write(strconv.AppendInt(digits[:0], int64(s.CollapsedOffset), 10))
		b.WriteByte(':')
		b.Write(strconv.AppendInt(digits[:0], int64(s.ExpandedLength), 10))
		b.WriteByte(':')
		b.WriteString(string(s.Modality))
		b.WriteByte(':')
		b.WriteString(s.Hash)
	}
	return b.String(), nil
}

// checkMMEntry reports whether a modality and a hash survive in a list header.
// The hash can be a client's uuid, so the error does not repeat it.
func checkMMEntry(modality Modality, hash string) error {
	if modality == "" || hash == "" || strings.ContainsAny(string(modality), ":,") || strings.Contains(hash, ",") {
		return errors.New("the modality or hash is empty or holds a separator")
	}
	if strings.HasSuffix(hash, " ") || strings.HasSuffix(hash, "\t") || !httpguts.ValidHeaderFieldValue(hash) {
		return errors.New("the hash cannot be sent in a header unchanged")
	}
	return nil
}

// decimalLen returns the length of n in decimal digits. n is not negative.
func decimalLen(n int) int {
	digits := 1
	for ; n >= 10; n /= 10 {
		digits++
	}
	return digits
}

// ParseMMPlaceholderSpans decodes a header value for a request whose
// collapsed token_ids hold collapsedLen tokens. It rejects the whole value
// when an entry is malformed, the offsets are not strictly ascending or fall
// outside the prompt, a length is below 1, a modality or hash is empty, or
// the expanded prompt would exceed maxExpanded tokens. The entry count is
// checked against collapsedLen before anything is allocated.
func ParseMMPlaceholderSpans(value string, collapsedLen, maxExpanded int) ([]MMPlaceholderSpan, error) {
	if value == "" {
		return nil, errors.New("empty value")
	}
	if collapsedLen > maxExpanded {
		return nil, fmt.Errorf("a prompt of %d tokens exceeds %d tokens", collapsedLen, maxExpanded)
	}
	n := strings.Count(value, ",") + 1
	if n > collapsedLen {
		return nil, fmt.Errorf("%d spans for a prompt of %d tokens", n, collapsedLen)
	}
	spans := make([]MMPlaceholderSpan, 0, n)
	expanded := collapsedLen
	for entry := range strings.SplitSeq(value, ",") {
		i := len(spans)
		// Only the first three colons separate fields: a hash can hold colons.
		offsetText, rest, _ := strings.Cut(entry, ":")
		lengthText, rest, _ := strings.Cut(rest, ":")
		modality, hash, ok := strings.Cut(rest, ":")
		if !ok {
			return nil, fmt.Errorf("span %d: want offset:length:modality:hash, got %q", i, entry)
		}
		offset, err := strconv.Atoi(offsetText)
		if err != nil || offset < 0 || offset >= collapsedLen {
			return nil, fmt.Errorf("span %d: offset %q outside a prompt of %d tokens", i, offsetText, collapsedLen)
		}
		if i > 0 && offset <= spans[i-1].CollapsedOffset {
			return nil, fmt.Errorf("span %d: offset %d does not follow %d", i, offset, spans[i-1].CollapsedOffset)
		}
		length, err := strconv.Atoi(lengthText)
		if err != nil || length < 1 {
			return nil, fmt.Errorf("span %d: length %q is not a positive integer", i, lengthText)
		}
		if length-1 > maxExpanded-expanded {
			return nil, fmt.Errorf("span %d: the expanded prompt exceeds %d tokens", i, maxExpanded)
		}
		expanded += length - 1
		if modality == "" || hash == "" {
			return nil, fmt.Errorf("span %d: empty modality or hash", i)
		}
		spans = append(spans, MMPlaceholderSpan{CollapsedOffset: offset, ExpandedLength: length, Modality: Modality(modality), Hash: hash})
	}
	return spans, nil
}

// ExpandMMPlaceholderSpans returns the prompt that collapsed stands for: the
// token of each span repeated ExpandedLength times, and one feature per span
// at its place in the expanded prompt. spans come from ParseMMPlaceholderSpans
// for a prompt of len(collapsed) tokens.
func ExpandMMPlaceholderSpans(collapsed []uint32, spans []MMPlaceholderSpan) PromptTokens {
	expanded := len(collapsed)
	for _, s := range spans {
		expanded += s.ExpandedLength - 1
	}
	tokenIDs := make([]uint32, 0, expanded)
	features := make([]MultiModalFeature, len(spans))
	pos := 0
	for i, s := range spans {
		tokenIDs = append(tokenIDs, collapsed[pos:s.CollapsedOffset]...)
		features[i] = MultiModalFeature{Modality: s.Modality, Hash: s.Hash, Offset: len(tokenIDs), Length: s.ExpandedLength}
		for range s.ExpandedLength {
			tokenIDs = append(tokenIDs, collapsed[s.CollapsedOffset])
		}
		pos = s.CollapsedOffset + 1
	}
	return PromptTokens{TokenIDs: append(tokenIDs, collapsed[pos:]...), MultiModalFeatures: features}
}
