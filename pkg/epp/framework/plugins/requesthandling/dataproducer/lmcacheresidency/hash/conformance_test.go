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
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

// fixture holds chunk hashes computed by the Python TokenHasher of one
// LMCache release for known token sequences.
type fixture struct {
	LMCacheVersion string `json:"lmcache_version"`
	HashAlgorithm  string `json:"hash_algorithm"`
	NoneHash       string `json:"none_hash"`
	Cases          []struct {
		Name      string   `json:"name"`
		ChunkSize int      `json:"chunk_size"`
		Tokens    []uint32 `json:"tokens"`
		Hashes    []string `json:"hashes"`
	} `json:"cases"`
}

// TestConformance replays every fixture in testdata against the Go hasher.
// A hasher that diverges from the Python TokenHasher matches no chunk.
func TestConformance(t *testing.T) {
	files, err := filepath.Glob(filepath.Join("testdata", "token_hasher_*.json"))
	if err != nil {
		t.Fatal(err)
	}
	if len(files) == 0 {
		t.Fatal("no fixture in testdata")
	}
	for _, f := range files {
		t.Run(filepath.Base(f), func(t *testing.T) {
			raw, err := os.ReadFile(f)
			if err != nil {
				t.Fatal(err)
			}
			var fx fixture
			if err := json.Unmarshal(raw, &fx); err != nil {
				t.Fatal(err)
			}
			if fx.HashAlgorithm != "blake3" {
				t.Skipf("algorithm %q not implemented", fx.HashAlgorithm)
			}
			if got := hex.EncodeToString(New(256).NoneHash()); got != fx.NoneHash {
				t.Fatalf("NONE_HASH = %s, LMCache %s has %s", got, fx.LMCacheVersion, fx.NoneHash)
			}
			cases, hashes := 0, 0
			for _, c := range fx.Cases {
				got := New(c.ChunkSize).ChunkHashes(c.Tokens)
				if len(got) != len(c.Hashes) {
					t.Errorf("%s: %d hashes, LMCache %s has %d", c.Name, len(got), fx.LMCacheVersion, len(c.Hashes))
					continue
				}
				for i := range got {
					if h := hex.EncodeToString(got[i][:]); h != c.Hashes[i] {
						t.Errorf("%s: chunk %d = %s, LMCache %s has %s", c.Name, i, h, fx.LMCacheVersion, c.Hashes[i])
						break
					}
				}
				cases++
				hashes += len(got)
			}
			t.Logf("LMCache %s: %d cases, %d chunk hashes match", fx.LMCacheVersion, cases, hashes)
		})
	}
}
