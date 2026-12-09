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

// Package hash is a Go port of the LMCache multiprocess TokenHasher
// (lmcache/v1/multiprocess/token_hasher.py, blake3 variant).
//
// Each chunk hash is blake3(prefix || tokens) where prefix is the 32-byte
// hash of the previous chunk (NONE_HASH for the first) and tokens are the
// chunk's token IDs packed big-endian as uint32. NONE_HASH is
// blake3(int64(0) big-endian || uint32(0)). A partial last chunk gets no
// hash. The chunk size and algorithm must equal the LMCache server's.
package hash

import (
	"encoding/binary"
	"encoding/hex"

	"lukechampine.com/blake3"
)

// Size is the hash length in bytes.
const Size = 32

// Digest is one chunk hash.
type Digest [Size]byte

// Hasher computes LMCache chunk hashes for one chunk size.
type Hasher struct {
	chunkSize int
	none      Digest
}

// New returns a blake3 hasher for the given chunk size (tokens).
func New(chunkSize int) *Hasher {
	h := &Hasher{chunkSize: chunkSize}
	var seed [12]byte // int64(0) big-endian signed + uint32(0)
	h.none = blake3.Sum256(seed[:])
	return h
}

// ChunkSize returns the chunk size in tokens.
func (h *Hasher) ChunkSize() int { return h.chunkSize }

// NoneHash returns the chain seed.
func (h *Hasher) NoneHash() []byte { return h.none[:] }

// ChunkHashes returns the hash of every complete chunk of tokens, in order.
func (h *Hasher) ChunkHashes(tokens []uint32) []Digest {
	n := len(tokens) / h.chunkSize
	out := make([]Digest, 0, n)
	prev := h.none
	buf := make([]byte, Size+4*h.chunkSize)
	for i := 0; i < n; i++ {
		copy(buf[:Size], prev[:])
		chunk := tokens[i*h.chunkSize : (i+1)*h.chunkSize]
		for j, t := range chunk {
			binary.BigEndian.PutUint32(buf[Size+4*j:], t)
		}
		prev = blake3.Sum256(buf)
		out = append(out, prev)
	}
	return out
}

// Hex returns the digest as the coordinator's chunk_hash_hex.
func (d Digest) Hex() string { return hex.EncodeToString(d[:]) }
