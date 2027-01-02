/*
Copyright 2025 The llm-d Authors.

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

package usage

import (
	"bytes"
	"io"
	"strings"
	"testing"
)

func TestNonStreamingUsageBoundary(t *testing.T) {
	const limit = 32 << 20
	const prefix = `{"text":"`
	const split = `","usage":{"prompt_tokens":64,"prompt_tokens_details":{"cached_tok`
	const tail = `ens":64}}}`
	const rewritten = `ens":7,"created_cache_tokens":4}}}`
	for _, tc := range []struct {
		name         string
		size         int
		readFromOnly bool
	}{
		{name: "read_from_only", size: 1 << 10, readFromOnly: true},
		{name: "below", size: limit - 1},
		{name: "at", size: limit},
		{name: "above", size: limit + 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dst := &readerFromResponseWriter{}
			cached, created, calls := 7, 4, 0
			w, flush := NewResponseWriter(dst, Options{CachedTokens: &cached, CreatedCacheTokens: &created, OnUsage: func(block map[string]any) {
				calls++
				if n, ok := CachedTokens(block); !ok || n != 64 {
					t.Errorf("observer saw %d cached tokens (present %t), want 64", n, ok)
				}
			}}, false)
			padding := bytes.Repeat([]byte("x"), tc.size-len(prefix)-len(split)-len(tail))
			remaining := tail
			if tc.readFromOnly {
				remaining = prefix + string(padding) + split + tail
			} else {
				for _, p := range [][]byte{[]byte(prefix), padding, []byte(split)} {
					if n, err := w.Write(p); err != nil || n != len(p) {
						t.Fatalf("Write = %d, %v, want %d, nil", n, err, len(p))
					}
				}
			}
			if n, err := w.(io.ReaderFrom).ReadFrom(strings.NewReader(remaining)); err != nil || n != int64(len(remaining)) {
				t.Fatalf("ReadFrom = %d, %v, want %d, nil", n, err, len(remaining))
			}
			if err := flush(); err != nil {
				t.Fatal(err)
			}
			if calls != 1 {
				t.Errorf("observer calls = %d, want 1", calls)
			}
			body := dst.body.Bytes()
			if len(body) != tc.size-len(tail)+len(rewritten) || !bytes.HasPrefix(body, []byte(prefix)) || !bytes.Equal(body[len(prefix):len(prefix)+len(padding)], padding) || !bytes.HasSuffix(body, []byte(split+rewritten)) {
				t.Errorf("unexpected response (%d bytes), tail = %q", len(body), body[max(0, len(body)-100):])
			}
		})
	}
}
