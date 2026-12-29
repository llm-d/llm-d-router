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
	"compress/gzip"
	"errors"
	"testing"
)

func FuzzReadGzipBody(f *testing.F) {
	f.Add([]byte(""), uint16(0))
	f.Add([]byte("hello"), uint16(5))
	f.Add([]byte("hello"), uint16(4))
	f.Add([]byte("hello"), uint16(64))
	f.Add(bytes.Repeat([]byte("a"), 512), uint16(256))
	f.Fuzz(func(t *testing.T, data []byte, size uint16) {
		if len(data) > 4096 {
			t.Skip()
		}
		var wire bytes.Buffer
		z := gzip.NewWriter(&wire)
		if _, err := z.Write(data); err != nil {
			t.Fatal(err)
		}
		if err := z.Close(); err != nil {
			t.Fatal(err)
		}
		compressed := wire.Bytes()
		cap := int64(size % 8192)
		got, _, err := ReadGzipBody(t.Context(), bytes.NewReader(compressed), -1, cap)
		switch {
		case int64(len(compressed)) > cap || int64(len(data)) > cap:
			if !errors.Is(err, ErrGzipBodyTooLarge) {
				t.Fatalf("want size error, got length %d and error %v", len(got), err)
			}
		case err != nil || int64(len(got)) > cap || !bytes.Equal(got, data):
			t.Fatalf("want %d decoded bytes under cap %d, got %d bytes and error %v", len(data), cap, len(got), err)
		}

		// Isolate trailer validation from the representation limits.
		cap = int64(max(len(compressed), len(data)))
		for missing := 1; missing <= 8; missing++ {
			if _, _, err := ReadGzipBody(t.Context(), bytes.NewReader(compressed[:len(compressed)-missing]), -1, cap); err == nil {
				t.Fatalf("accepted gzip member with %d trailer bytes missing", missing)
			}
		}
		compressed[len(compressed)-8] ^= 1
		if _, _, err := ReadGzipBody(t.Context(), bytes.NewReader(compressed), -1, cap); !errors.Is(err, gzip.ErrChecksum) {
			t.Fatalf("want checksum error, got %v", err)
		}
	})
}
