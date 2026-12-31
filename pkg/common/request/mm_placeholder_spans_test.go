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
	"bufio"
	"bytes"
	"net/http"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestMMPlaceholderSpansRoundTrip(t *testing.T) {
	spans := []MMPlaceholderSpan{
		{CollapsedOffset: 3, ExpandedLength: 4096, Modality: ModalityImage, Hash: "9f2c"},
		{CollapsedOffset: 7, ExpandedLength: 1, Modality: ModalityAudio, Hash: "uuid:a:b"},
	}
	value, err := FormatMMPlaceholderSpans(spans, 100)
	require.NoError(t, err)
	assert.Equal(t, "3:4096:image:9f2c,7:1:audio:uuid:a:b", value)

	got, err := ParseMMPlaceholderSpans(value, 10, 10+4095)
	require.NoError(t, err)
	assert.Equal(t, spans, got)
}

func TestFormatMMPlaceholderSpansLimit(t *testing.T) {
	spans := []MMPlaceholderSpan{
		{CollapsedOffset: 9, ExpandedLength: 10, Modality: ModalityImage, Hash: "h0"},
		{CollapsedOffset: 1234, ExpandedLength: 99999, Modality: ModalityAudio, Hash: "h1"},
	}
	const want = "9:10:image:h0,1234:99999:audio:h1"
	value, err := FormatMMPlaceholderSpans(spans, len(want))
	require.NoError(t, err)
	assert.Equal(t, want, value)
	_, err = FormatMMPlaceholderSpans(spans, len(want)-1)
	require.EqualError(t, err, "2 spans need more than 32 bytes")

	value, err = FormatMMPlaceholderSpans(nil, 0)
	require.NoError(t, err)
	assert.Empty(t, value)
}

// The reader of the header gets every hash as the render step returned it.
func TestMMPlaceholderSpansHTTPRoundTrip(t *testing.T) {
	spans := []MMPlaceholderSpan{
		{CollapsedOffset: 0, ExpandedLength: 2, Modality: ModalityImage, Hash: " frame 1"},
		{CollapsedOffset: 1, ExpandedLength: 3, Modality: ModalityVideo, Hash: "frame\t2 é"},
	}
	value, err := FormatMMPlaceholderSpans(spans, 100)
	require.NoError(t, err)
	sent, err := http.NewRequestWithContext(t.Context(), http.MethodPost, "http://epp/", nil)
	require.NoError(t, err)
	sent.Header.Set(MMPlaceholderSpansHeaderKey, value)
	var wire bytes.Buffer
	require.NoError(t, sent.Write(&wire))

	received, err := http.ReadRequest(bufio.NewReader(&wire))
	require.NoError(t, err)
	got, err := ParseMMPlaceholderSpans(received.Header.Get(MMPlaceholderSpansHeaderKey), 2, 100)
	require.NoError(t, err)
	assert.Equal(t, spans, got)
}

func TestFormatMMPlaceholderSpansRejects(t *testing.T) {
	tests := []struct {
		name     string
		modality Modality
		hash     string
	}{
		{name: "separator_in_hash", modality: ModalityImage, hash: "a,b"},
		{name: "separator_in_modality", modality: "im:age", hash: "a"},
		{name: "comma_in_modality", modality: "im,age", hash: "a"},
		{name: "empty_modality", hash: "a"},
		{name: "empty_hash", modality: ModalityImage},
		{name: "trailing_space", modality: ModalityImage, hash: "frame 2 "},
		{name: "trailing_tab", modality: ModalityImage, hash: "frame 2\t"},
		{name: "newline", modality: ModalityImage, hash: "frame\n2"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, err := FormatMMPlaceholderSpans([]MMPlaceholderSpan{{CollapsedOffset: 0, ExpandedLength: 2, Modality: tc.modality, Hash: tc.hash}}, 100)
			require.Error(t, err)
		})
	}
	for _, span := range []MMPlaceholderSpan{
		{CollapsedOffset: -1, ExpandedLength: 2, Modality: ModalityImage, Hash: "abc"},
		{CollapsedOffset: 0, ExpandedLength: 0, Modality: ModalityImage, Hash: "abc"},
	} {
		_, err := FormatMMPlaceholderSpans([]MMPlaceholderSpan{span}, 100)
		require.EqualError(t, err, "span 0: offset must be non-negative and length at least 1")
	}
}

func TestParseMMPlaceholderSpansRejects(t *testing.T) {
	tests := []struct {
		name         string
		value        string
		collapsedLen int
		maxExpanded  int
		wantErr      string
	}{
		{name: "empty", value: "", collapsedLen: 4, maxExpanded: 100},
		{name: "missing_field", value: "1:4:image", collapsedLen: 4, maxExpanded: 100},
		{name: "offset_not_a_number", value: "x:4:image:h", collapsedLen: 4, maxExpanded: 100},
		{name: "negative_offset", value: "-1:4:image:h", collapsedLen: 4, maxExpanded: 100},
		{name: "offset_past_prompt", value: "4:4:image:h", collapsedLen: 4, maxExpanded: 100},
		{name: "unsorted", value: "2:4:image:h,1:4:image:h", collapsedLen: 4, maxExpanded: 100},
		{name: "duplicate_offset", value: "1:4:image:h,1:4:image:h", collapsedLen: 4, maxExpanded: 100},
		{name: "zero_length", value: "1:0:image:h", collapsedLen: 4, maxExpanded: 100},
		{name: "length_not_a_number", value: "1:4k:image:h", collapsedLen: 4, maxExpanded: 100},
		{name: "empty_modality", value: "1:4::h", collapsedLen: 4, maxExpanded: 100},
		{name: "empty_hash", value: "1:4:image:", collapsedLen: 4, maxExpanded: 100},
		{name: "expanded_over_cap", value: "0:60:image:h,2:42:image:h", collapsedLen: 4, maxExpanded: 100},
		{name: "length_overflows", value: "0:9223372036854775807:image:h", collapsedLen: 4, maxExpanded: 100},
		{name: "collapsed_over_cap", value: "0:1:image:h", collapsedLen: 101, maxExpanded: 100},
		{name: "more_spans_than_tokens", value: "0:2:image:h,1:2:image:h,2:2:image:h", collapsedLen: 2, maxExpanded: 100, wantErr: "3 spans for a prompt of 2 tokens"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := ParseMMPlaceholderSpans(tc.value, tc.collapsedLen, tc.maxExpanded)
			require.ErrorContains(t, err, tc.wantErr)
			assert.Nil(t, got)
		})
	}
}

func TestParseMMPlaceholderSpansAcceptsExactCap(t *testing.T) {
	// 4 collapsed tokens, two of them spans of 60 and 38: 2 + 60 + 38 = 100.
	got, err := ParseMMPlaceholderSpans("0:60:image:h0,2:38:video:h1", 4, 100)
	require.NoError(t, err)
	assert.Equal(t, []MMPlaceholderSpan{
		{CollapsedOffset: 0, ExpandedLength: 60, Modality: ModalityImage, Hash: "h0"},
		{CollapsedOffset: 2, ExpandedLength: 38, Modality: ModalityVideo, Hash: "h1"},
	}, got)
}

func TestExpandMMPlaceholderSpans(t *testing.T) {
	collapsed := []uint32{9, 1, 2, 8, 9, 3}
	got := ExpandMMPlaceholderSpans(collapsed, []MMPlaceholderSpan{
		{CollapsedOffset: 0, ExpandedLength: 3, Modality: ModalityImage, Hash: "h0"},
		{CollapsedOffset: 3, ExpandedLength: 2, Modality: ModalityAudio, Hash: "h1"},
		{CollapsedOffset: 4, ExpandedLength: 1, Modality: ModalityImage, Hash: "h2"},
	})
	assert.Equal(t, PromptTokens{
		TokenIDs: []uint32{9, 9, 9, 1, 2, 8, 8, 9, 3},
		MultiModalFeatures: []MultiModalFeature{
			{Modality: ModalityImage, Hash: "h0", Offset: 0, Length: 3},
			{Modality: ModalityAudio, Hash: "h1", Offset: 5, Length: 2},
			{Modality: ModalityImage, Hash: "h2", Offset: 7, Length: 1},
		},
	}, got)
	assert.Equal(t, []uint32{9, 1, 2, 8, 9, 3}, collapsed, "the wire token_ids must not change")
}
