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
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
)

func TestEncodeDecodeMMHashes_RoundTrip(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name    string
		entries []MMHashEntry
		wantRaw string
	}{
		{
			name:    "empty_slice",
			entries: nil,
			wantRaw: "",
		},
		{
			name: "single_entry_with_placeholder",
			entries: []MMHashEntry{
				{Modality: ModalityImage, Hash: "blake3_abc123", HasPlaceholder: true, Offset: 1, Length: 256},
			},
			wantRaw: "image:blake3_abc123@1:256",
		},
		{
			name: "single_entry_without_placeholder",
			entries: []MMHashEntry{
				{Modality: ModalityAudio, Hash: "audio-uuid-1"},
			},
			wantRaw: "audio:audio-uuid-1",
		},
		{
			name: "zero_offset_and_zero_length_placeholder",
			entries: []MMHashEntry{
				{Modality: ModalityImage, Hash: "h0", HasPlaceholder: true, Offset: 0, Length: 0},
			},
			wantRaw: "image:h0@0:0",
		},
		{
			name: "mixed_modalities_and_placeholders",
			entries: []MMHashEntry{
				{Modality: ModalityImage, Hash: "img-1", HasPlaceholder: true, Offset: 2, Length: 16},
				{Modality: ModalityVideo, Hash: "vid-1"},
				{Modality: ModalityAudio, Hash: "aud-1", HasPlaceholder: true, Offset: 24, Length: 8},
			},
			wantRaw: "image:img-1@2:16,video:vid-1,audio:aud-1@24:8",
		},
		{
			name: "escapes_delimiters_whitespace_control_and_utf8",
			entries: []MMHashEntry{
				{
					Modality:       Modality("custom:mod,1@%"),
					Hash:           "sha256:a,b@c%d e\r\né",
					HasPlaceholder: true,
					Offset:         5,
					Length:         10,
				},
			},
			wantRaw: "custom%3Amod%2C1%40%25:sha256%3Aa%2Cb%40c%25d%20e%0D%0A%C3%A9@5:10",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			encoded, err := EncodeMMHashes(tc.entries)
			if err != nil {
				t.Fatalf("EncodeMMHashes() unexpected error: %v", err)
			}
			if encoded != tc.wantRaw {
				t.Fatalf("EncodeMMHashes() = %q, want %q", encoded, tc.wantRaw)
			}
			for i := 0; i < len(encoded); i++ {
				if encoded[i] <= 0x20 || encoded[i] > 0x7E {
					t.Fatalf("encoded byte %d (%x) is outside printable non-space ASCII", i, encoded[i])
				}
			}

			decoded, err := DecodeMMHashes(encoded)
			if err != nil {
				t.Fatalf("DecodeMMHashes() unexpected error: %v", err)
			}
			if diff := cmp.Diff(tc.entries, decoded); diff != "" {
				t.Fatalf("round-trip mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestEncodeDecodeMMHashes_ExactBounds(t *testing.T) {
	t.Parallel()

	t.Run("max_entries_succeeds", func(t *testing.T) {
		t.Parallel()
		entries := make([]MMHashEntry, MaxMMHashesEntries)
		for i := range entries {
			entries[i] = MMHashEntry{
				Modality:       ModalityImage,
				Hash:           fmt.Sprintf("h%d", i),
				HasPlaceholder: true,
				Offset:         i * 4,
				Length:         4,
			}
		}
		encoded, err := EncodeMMHashes(entries)
		if err != nil {
			t.Fatalf("EncodeMMHashes(MaxMMHashesEntries) error: %v", err)
		}
		decoded, err := DecodeMMHashes(encoded)
		if err != nil {
			t.Fatalf("DecodeMMHashes(MaxMMHashesEntries) error: %v", err)
		}
		if diff := cmp.Diff(entries, decoded); diff != "" {
			t.Fatalf("mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("max_header_bytes_succeeds", func(t *testing.T) {
		t.Parallel()
		prefix := "image:"
		hash := strings.Repeat("a", MaxMMHashesHeaderBytes-len(prefix))
		want := []MMHashEntry{{Modality: ModalityImage, Hash: hash}}
		encoded, err := EncodeMMHashes(want)
		if err != nil {
			t.Fatalf("EncodeMMHashes(exact byte limit) error: %v", err)
		}
		if len(encoded) != MaxMMHashesHeaderBytes {
			t.Fatalf("len(encoded) = %d, want %d", len(encoded), MaxMMHashesHeaderBytes)
		}
		decoded, err := DecodeMMHashes(encoded)
		if err != nil {
			t.Fatalf("DecodeMMHashes(exact byte limit) error: %v", err)
		}
		if diff := cmp.Diff(want, decoded); diff != "" {
			t.Fatalf("mismatch (-want +got):\n%s", diff)
		}
	})
}

func TestEncodeMMHashes_Errors(t *testing.T) {
	t.Parallel()

	tooMany := make([]MMHashEntry, MaxMMHashesEntries+1)
	for i := range tooMany {
		tooMany[i] = MMHashEntry{Modality: ModalityImage, Hash: "h"}
	}

	tests := []struct {
		name    string
		entries []MMHashEntry
		wantErr error
	}{
		{
			name:    "empty_modality",
			entries: []MMHashEntry{{Hash: "h1"}},
			wantErr: ErrMMHashesInvalid,
		},
		{
			name:    "empty_hash",
			entries: []MMHashEntry{{Modality: ModalityImage}},
			wantErr: ErrMMHashesInvalid,
		},
		{
			name:    "invalid_utf8_hash",
			entries: []MMHashEntry{{Modality: ModalityImage, Hash: "\xff"}},
			wantErr: ErrMMHashesInvalid,
		},
		{
			name:    "negative_offset",
			entries: []MMHashEntry{{Modality: ModalityImage, Hash: "h1", HasPlaceholder: true, Offset: -1, Length: 4}},
			wantErr: ErrMMHashesInvalid,
		},
		{
			name:    "negative_length",
			entries: []MMHashEntry{{Modality: ModalityImage, Hash: "h1", HasPlaceholder: true, Offset: 1, Length: -1}},
			wantErr: ErrMMHashesInvalid,
		},
		{
			name:    "span_overflow",
			entries: []MMHashEntry{{Modality: ModalityImage, Hash: "h1", HasPlaceholder: true, Offset: math.MaxInt, Length: 1}},
			wantErr: ErrMMHashesInvalid,
		},
		{
			name:    "too_many_entries",
			entries: tooMany,
			wantErr: ErrMMHashesTooManyEntries,
		},
		{
			name:    "exceeds_max_header_bytes",
			entries: []MMHashEntry{{Modality: ModalityImage, Hash: strings.Repeat("a", MaxMMHashesHeaderBytes)}},
			wantErr: ErrMMHashesTooLarge,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			encoded, err := EncodeMMHashes(tc.entries)
			if !errors.Is(err, tc.wantErr) {
				t.Fatalf("EncodeMMHashes() err = %v, want %v (encoded=%q)", err, tc.wantErr, encoded)
			}
			if encoded != "" {
				t.Fatalf("EncodeMMHashes() returned non-empty string on error: %q", encoded)
			}
		})
	}
}

func TestDecodeMMHashes_Errors(t *testing.T) {
	t.Parallel()

	tooMany := strings.Repeat("image:h,", MaxMMHashesEntries) + "image:h"

	tests := []struct {
		name    string
		header  string
		wantErr error
	}{
		{
			name:    "exceeds_max_header_bytes",
			header:  "image:" + strings.Repeat("a", MaxMMHashesHeaderBytes),
			wantErr: ErrMMHashesTooLarge,
		},
		{
			name:    "exceeds_max_entries",
			header:  tooMany,
			wantErr: ErrMMHashesTooManyEntries,
		},
		{
			name:    "comma_flood",
			header:  strings.Repeat(",", MaxMMHashesEntries+5),
			wantErr: ErrMMHashesTooManyEntries,
		},
		{
			name:    "missing_colon",
			header:  "imagehash",
			wantErr: ErrMMHashesInvalid,
		},
		{
			name:    "empty_modality",
			header:  ":hash1",
			wantErr: ErrMMHashesInvalid,
		},
		{
			name:    "empty_hash",
			header:  "image:",
			wantErr: ErrMMHashesInvalid,
		},
		{
			name:    "empty_hash_before_span",
			header:  "image:@1:2",
			wantErr: ErrMMHashesInvalid,
		},
		{
			name:    "trailing_comma",
			header:  "image:h1,",
			wantErr: ErrMMHashesInvalid,
		},
		{
			name:    "leading_comma",
			header:  ",image:h1",
			wantErr: ErrMMHashesInvalid,
		},
		{
			name:    "double_comma",
			header:  "image:h1,,image:h2",
			wantErr: ErrMMHashesInvalid,
		},
		{
			name:    "extra_colon_in_hash",
			header:  "image:foo:bar",
			wantErr: ErrMMHashesInvalid,
		},
		{
			name:    "extra_at_in_span",
			header:  "image:h1@1:2@3:4",
			wantErr: ErrMMHashesInvalid,
		},
		{
			name:    "span_missing_length",
			header:  "image:h1@1",
			wantErr: ErrMMHashesInvalid,
		},
		{
			name:    "span_empty_offset",
			header:  "image:h1@:2",
			wantErr: ErrMMHashesInvalid,
		},
		{
			name:    "span_empty_length",
			header:  "image:h1@1:",
			wantErr: ErrMMHashesInvalid,
		},
		{
			name:    "span_negative_offset",
			header:  "image:h1@-1:2",
			wantErr: ErrMMHashesInvalid,
		},
		{
			name:    "span_plus_sign",
			header:  "image:h1@+1:2",
			wantErr: ErrMMHashesInvalid,
		},
		{
			name:    "span_non_digit",
			header:  "image:h1@1:2x",
			wantErr: ErrMMHashesInvalid,
		},
		{
			name:    "span_int_overflow",
			header:  "image:h1@99999999999999999999999999:1",
			wantErr: ErrMMHashesInvalid,
		},
		{
			name:    "span_sum_overflow",
			header:  fmt.Sprintf("image:h1@%d:1", math.MaxInt),
			wantErr: ErrMMHashesInvalid,
		},
		{
			name:    "truncated_percent_escape",
			header:  "image:abc%2",
			wantErr: ErrMMHashesInvalid,
		},
		{
			name:    "invalid_percent_hex",
			header:  "image:abc%ZZ",
			wantErr: ErrMMHashesInvalid,
		},
		{
			name:    "decoded_invalid_utf8",
			header:  "image:%FF",
			wantErr: ErrMMHashesInvalid,
		},
		{
			name:    "raw_space",
			header:  "image:a b",
			wantErr: ErrMMHashesInvalid,
		},
		{
			name:    "raw_newline",
			header:  "image:a\nb",
			wantErr: ErrMMHashesInvalid,
		},
		{
			name:    "raw_non_ascii",
			header:  "image:é",
			wantErr: ErrMMHashesInvalid,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			entries, err := DecodeMMHashes(tc.header)
			if !errors.Is(err, tc.wantErr) {
				t.Fatalf("DecodeMMHashes(%q) err = %v, want %v (entries=%v)", tc.header, err, tc.wantErr, entries)
			}
			if entries != nil {
				t.Fatalf("DecodeMMHashes(%q) returned non-nil entries on error: %v", tc.header, entries)
			}
		})
	}
}
