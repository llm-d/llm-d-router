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

package kvblock

import (
	"hash/fnv"
	"math"
	"math/rand/v2"
	"strconv"
	"strings"
	"testing"

	"github.com/fxamacker/cbor/v2"
	"github.com/stretchr/testify/require"
)

// hashCBORFNVBlock must equal the marshaled CBOR-FNV hash for nil tokens and
// for every CBOR head size of the parent, of each token, and of the token
// count.
func TestHashCBORFNVBlockMatchesMarshaledHash(t *testing.T) {
	processor, err := NewChunkedTokenDatabase(nil)
	require.NoError(t, err)
	db := processor.(*chunkedTokenDatabase)

	boundaries := []uint64{
		0, 23, 24, math.MaxUint8, math.MaxUint8 + 1, math.MaxUint16, math.MaxUint16 + 1,
		math.MaxUint32, math.MaxUint32 + 1, math.MaxUint64,
	}
	rng := rand.New(rand.NewPCG(1, 2))
	for _, parent := range boundaries {
		require.Equal(t, db.hash(parent, nil, []MMHash(nil)), hashCBORFNVBlock(parent, nil, nil), "parent=%d nil tokens", parent)
		for _, n := range []int{1, 16, 23, 24, 255, 256, 300, math.MaxUint16 + 1} {
			tokens := make([]uint32, n)
			for i := range tokens {
				b := boundaries[rng.IntN(len(boundaries))]
				tokens[i] = uint32(min(b, math.MaxUint32))
			}
			want := db.hash(parent, tokens, []MMHash(nil))
			require.Equal(t, want, hashCBORFNVBlock(parent, tokens, nil), "parent=%d tokens=%d", parent, n)
		}
	}
}

// The default chain must produce the keys of a chain built only from the
// marshaled hash, across text-only blocks, blocks with empty extra features,
// and multimodal blocks.
func TestTokensToKVBlockKeysCBORFNVMatchesMarshaledChain(t *testing.T) {
	processor, err := NewChunkedTokenDatabase(&TokenProcessorConfig{BlockSizeTokens: 4})
	require.NoError(t, err)
	db := processor.(*chunkedTokenDatabase)

	tokens := make([]uint32, 4*6)
	for i := range tokens {
		tokens[i] = uint32(i * 1000)
	}
	extras := []*BlockExtraFeatures{
		nil,
		{},
		{MMHashes: []MMHash{}},
		{MMHashes: []MMHash{{Hash: "img-a"}}},
		nil,
		{MMHashes: []MMHash{{Hash: "img-a"}, {Hash: "img-b"}}},
	}

	got, err := db.TokensToKVBlockKeys(EmptyBlockHash, tokens, "model", extras)
	require.NoError(t, err)

	want := make([]BlockHash, len(extras))
	parent := db.hash(db.initHash, nil, "model")
	for i, ef := range extras {
		var mm []MMHash
		if ef != nil {
			mm = ef.MMHashes
		}
		parent = db.hash(parent, tokens[i*4:(i+1)*4], mm)
		want[i] = BlockHash(parent)
	}
	require.Equal(t, want, got)
}

// marshaledHash is the reference block hash: FNV-64a over the canonical CBOR
// encoding of [parent, tokens, extra].
func marshaledHash(t *testing.T, parent uint64, tokens []uint32, extra any) uint64 {
	t.Helper()
	encoder, err := cbor.CanonicalEncOptions().EncMode()
	require.NoError(t, err)
	b, err := encoder.Marshal([]any{parent, tokens, extra})
	require.NoError(t, err)
	h := fnv.New64a()
	_, _ = h.Write(b)
	return h.Sum64()
}

// Keys of blocks with extra features must stay equal to the marshaled
// reference, or replicas sharing an index stop matching each other's keys.
func TestTokensToKVBlockKeysExtrasMatchMarshaledHash(t *testing.T) {
	entries := func(n int) []MMHash {
		out := make([]MMHash, n)
		for i := range out {
			out[i].Hash = "img-" + strconv.Itoa(i)
		}
		return out
	}
	tests := []struct {
		name     string
		features *BlockExtraFeatures
		want     []MMHash
	}{
		{"nil_features", nil, nil},
		{"nil_hashes", &BlockExtraFeatures{}, nil},
		{"empty_hashes", &BlockExtraFeatures{MMHashes: []MMHash{}}, []MMHash{}},
		{"salt_only", &BlockExtraFeatures{CacheSalt: "tenant"}, []MMHash{{Hash: "tenant"}}},
		{
			"hashes_and_salt",
			&BlockExtraFeatures{MMHashes: entries(2), CacheSalt: "tenant"},
			append(entries(2), MMHash{Hash: "tenant"}),
		},
	}
	add := func(name string, hashes []MMHash) {
		tests = append(tests, struct {
			name     string
			features *BlockExtraFeatures
			want     []MMHash
		}{name, &BlockExtraFeatures{MMHashes: hashes}, hashes})
	}
	for _, n := range []int{1, 23, 24, 255, 256, 65535, 65536} {
		add("entries_"+strconv.Itoa(n), entries(n))
	}
	for _, n := range []int{0, 1, 23, 24, 255, 256, 65535, 65536} {
		add("string_length_"+strconv.Itoa(n), []MMHash{{Hash: strings.Repeat("a", n)}})
	}
	add("unicode", []MMHash{{Hash: "\u00e9 \u65e5\u672c \U0001f600"}})
	add("invalid_utf8", []MMHash{{Hash: "\xff\xfe\x00\xc3"}})

	processor, err := NewChunkedTokenDatabase(&TokenProcessorConfig{BlockSizeTokens: 4})
	require.NoError(t, err)
	tokens := []uint32{0, 23, 24, math.MaxUint32}
	parents := []uint64{1, 23, 24, 255, 256, 65535, 65536, math.MaxUint32, math.MaxUint32 + 1, math.MaxUint64}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			for _, parent := range parents {
				got, err := processor.TokensToKVBlockKeys(
					BlockHash(parent), tokens, "model", []*BlockExtraFeatures{tt.features})
				require.NoError(t, err)
				want := []BlockHash{BlockHash(marshaledHash(t, parent, tokens, tt.want))}
				require.Equal(t, want, got, "parent=%d", parent)
			}
		})
	}
}

// The seed hash carries the model or LoRA adapter name as a string, and the
// bigram format block carries two entries with nil tokens.
func TestBlockKeySeedsMatchMarshaledHash(t *testing.T) {
	processor, err := NewChunkedTokenDatabase(&TokenProcessorConfig{BlockSizeTokens: 2})
	require.NoError(t, err)
	db := processor.(*chunkedTokenDatabase)
	tokens := []uint32{7, 8, 9}
	features := []*BlockExtraFeatures{{MMHashes: []MMHash{{Hash: "img"}}}}

	for _, tt := range []struct{ name, model string }{
		{"empty", ""},
		{"lora_adapter", "sql-lora"},
		{"long", strings.Repeat("m", 256)},
		{"unicode", "mod\u00e8le"},
		{"invalid_utf8", "\xff"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			seed := marshaledHash(t, db.initHash, nil, tt.model)

			got, err := db.TokensToKVBlockKeys(EmptyBlockHash, tokens, tt.model, features)
			require.NoError(t, err)
			want := marshaledHash(t, seed, tokens[:2], features[0].MMHashes)
			require.Equal(t, []BlockHash{BlockHash(want)}, got)

			got, err = db.TokensToBigramKVBlockKeys(EmptyBlockHash, tokens, 2, tt.model, features)
			require.NoError(t, err)
			format := marshaledHash(t, seed, nil, []MMHash{{Hash: "sglang-bigram"}, {Hash: "2"}})
			want = marshaledHash(t, format, tokens, features[0].MMHashes)
			require.Equal(t, []BlockHash{BlockHash(want)}, got)
		})
	}
}
