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

package hash

import (
	"encoding/hex"
	"testing"
)

// Vectors from lmcache.v1.multiprocess.token_hasher.TokenHasher in
// lmcache/vllm-openai:v0.5.6 (blake3).
const noneHashHex = "7e3eff9ef7613a50340eb12677ee03b83ac759fcba9bb32705f07248d56d473b"

func TestNoneHash(t *testing.T) {
	h := New(256)
	if got := hex.EncodeToString(h.NoneHash()); got != noneHashHex {
		t.Fatalf("none hash = %s, want %s", got, noneHashHex)
	}
}

func TestChunkHashes256(t *testing.T) {
	// tokens 1..599: two complete chunks, the partial third is dropped
	toks := make([]uint32, 599)
	for i := range toks {
		toks[i] = uint32(i + 1)
	}
	want := []string{
		"3c8582932142a7d831a2a6150bbd9cc64dc3a55070cae822a3d527ff5b8dbe6e",
		"0b709854b9759133e1c54f017a552f33944b3316376c97e3d9798eba1ce64c81",
	}
	got := New(256).ChunkHashes(toks)
	if len(got) != len(want) {
		t.Fatalf("got %d hashes, want %d", len(got), len(want))
	}
	for i := range want {
		if hex.EncodeToString(got[i][:]) != want[i] {
			t.Errorf("chunk %d = %x, want %s", i, got[i], want[i])
		}
	}
}

func TestChunkHashes4(t *testing.T) {
	toks := []uint32{10, 20, 30, 40, 50, 60, 70, 80, 90}
	want := []string{
		"646a608c96e8c46e1c2c8e0d1cf9c1fe87a9467aa80240240361dcc90259fe7b",
		"40da439b1801c62661f95a3ab2219a85c8ce1fa6eee2d0003a3ae32fe07fbbb6",
	}
	got := New(4).ChunkHashes(toks)
	if len(got) != 2 {
		t.Fatalf("got %d hashes, want 2", len(got))
	}
	for i := range want {
		if hex.EncodeToString(got[i][:]) != want[i] {
			t.Errorf("chunk %d = %x, want %s", i, got[i], want[i])
		}
	}
}

func TestShortPromptHasNoChunk(t *testing.T) {
	if got := New(256).ChunkHashes(make([]uint32, 255)); len(got) != 0 {
		t.Fatalf("got %d hashes for 255 tokens, want 0", len(got))
	}
}
