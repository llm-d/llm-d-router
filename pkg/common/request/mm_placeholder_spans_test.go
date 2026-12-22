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
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestMMPlaceholderSpansRoundTrip(t *testing.T) {
	spans := []MMPlaceholderSpan{
		{CollapsedOffset: 3, ExpandedLength: 4096, Modality: ModalityImage, Hash: "9f2c"},
		{CollapsedOffset: 7, ExpandedLength: 1, Modality: ModalityAudio, Hash: "uuid:a:b"},
	}
	value, err := FormatMMPlaceholderSpans(spans)
	require.NoError(t, err)
	assert.Equal(t, "3:4096:image:9f2c,7:1:audio:uuid:a:b", value)

	got, err := ParseMMPlaceholderSpans(value, 10, 10+4095)
	require.NoError(t, err)
	assert.Equal(t, spans, got)
}

func TestFormatMMPlaceholderSpansRejectsSeparators(t *testing.T) {
	_, err := FormatMMPlaceholderSpans([]MMPlaceholderSpan{{CollapsedOffset: 0, ExpandedLength: 2, Modality: ModalityImage, Hash: "a,b"}})
	require.Error(t, err)
	_, err = FormatMMPlaceholderSpans([]MMPlaceholderSpan{{CollapsedOffset: 0, ExpandedLength: 2, Modality: "im:age", Hash: "a"}})
	require.Error(t, err)
}

func TestParseMMPlaceholderSpansRejects(t *testing.T) {
	tests := []struct {
		name         string
		value        string
		collapsedLen int
		maxExpanded  int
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
		{name: "more_spans_than_tokens", value: "0:2:image:h,1:2:image:h,2:2:image:h", collapsedLen: 2, maxExpanded: 100},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := ParseMMPlaceholderSpans(tc.value, tc.collapsedLen, tc.maxExpanded)
			require.Error(t, err)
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
