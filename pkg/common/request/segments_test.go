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
	"errors"
	"io"
	"net/http"
	"reflect"
	"testing"
)

func TestSegmentsReader(t *testing.T) {
	segs := [][]byte{[]byte("head"), nil, []byte("-payload-"), {}, []byte("tail")}
	want := bytes.Join(segs, nil)
	if got := SegmentsLen(segs); got != int64(len(want)) {
		t.Fatalf("SegmentsLen = %d, want %d", got, len(want))
	}

	for _, chunk := range []int{1, 3, 7, 64} {
		r := NewSegmentsReader(segs)
		var out bytes.Buffer
		buf := make([]byte, chunk)
		for {
			n, err := r.Read(buf)
			out.Write(buf[:n])
			if errors.Is(err, io.EOF) {
				break
			}
			if err != nil {
				t.Fatalf("chunk %d: unexpected read error: %v", chunk, err)
			}
		}
		if err := r.Close(); err != nil {
			t.Fatalf("chunk %d: Close: %v", chunk, err)
		}
		if !bytes.Equal(want, out.Bytes()) {
			t.Errorf("chunk %d: got %q, want %q", chunk, out.Bytes(), want)
		}
	}

	n, err := NewSegmentsReader(nil).Read(make([]byte, 4))
	if n != 0 || !errors.Is(err, io.EOF) {
		t.Fatalf("empty reader: got (%d, %v), want (0, io.EOF)", n, err)
	}
}

func TestSetSegmentedBody(t *testing.T) {
	nopBytesReaderType := reflect.TypeOf(io.NopCloser(bytes.NewReader(nil)))

	t.Run("multiple_segments_stream_and_replay", func(t *testing.T) {
		req, err := http.NewRequest(http.MethodPost, "http://example.invalid/", nil)
		if err != nil {
			t.Fatalf("NewRequest: %v", err)
		}
		head, payload, tail := []byte(`{"messages":`), []byte(`["hi"]`), []byte(`}`)
		want := `{"messages":["hi"]}`

		n := SetSegmentedBody(req, [][]byte{head, nil, payload, {}, tail})
		if n != int64(len(want)) || req.ContentLength != n {
			t.Fatalf("length = %d, ContentLength = %d, want %d", n, req.ContentLength, len(want))
		}
		body, err := io.ReadAll(req.Body)
		if err != nil {
			t.Fatalf("ReadAll: %v", err)
		}
		if string(body) != want {
			t.Fatalf("body = %q, want %q", body, want)
		}
		if req.GetBody == nil {
			t.Fatal("GetBody must be set")
		}
		for i := range 2 {
			rc, err := req.GetBody()
			if err != nil {
				t.Fatalf("replay %d GetBody: %v", i, err)
			}
			replay, err := io.ReadAll(rc)
			if err != nil {
				t.Fatalf("replay %d ReadAll: %v", i, err)
			}
			if string(replay) != want {
				t.Errorf("replay %d = %q, want %q", i, replay, want)
			}
		}
	})

	t.Run("single_non_empty_segment_uses_bytes_reader", func(t *testing.T) {
		req, err := http.NewRequest(http.MethodPost, "http://example.invalid/", nil)
		if err != nil {
			t.Fatalf("NewRequest: %v", err)
		}
		single := []byte(`{"model":"m"}`)

		n := SetSegmentedBody(req, [][]byte{nil, single, {}})
		if n != int64(len(single)) || req.ContentLength != n {
			t.Fatalf("length = %d, ContentLength = %d, want %d", n, req.ContentLength, len(single))
		}
		if got := reflect.TypeOf(req.Body); got != nopBytesReaderType {
			t.Fatalf("Body type = %v, want %v so HTTP/1.1 keeps headers and body together", got, nopBytesReaderType)
		}
		body, err := io.ReadAll(req.Body)
		if err != nil {
			t.Fatalf("ReadAll: %v", err)
		}
		if !bytes.Equal(body, single) {
			t.Fatalf("body = %q, want %q", body, single)
		}
		for i := range 2 {
			rc, err := req.GetBody()
			if err != nil {
				t.Fatalf("replay %d GetBody: %v", i, err)
			}
			if got := reflect.TypeOf(rc); got != nopBytesReaderType {
				t.Fatalf("replay %d type = %v, want %v", i, got, nopBytesReaderType)
			}
			replay, err := io.ReadAll(rc)
			if err != nil {
				t.Fatalf("replay %d ReadAll: %v", i, err)
			}
			if !bytes.Equal(replay, single) {
				t.Errorf("replay %d = %q, want %q", i, replay, single)
			}
		}
	})

	t.Run("empty_segments_install_no_body", func(t *testing.T) {
		req, err := http.NewRequest(http.MethodPost, "http://example.invalid/", nil)
		if err != nil {
			t.Fatalf("NewRequest: %v", err)
		}
		n := SetSegmentedBody(req, [][]byte{nil, {}})
		if n != 0 || req.ContentLength != 0 {
			t.Fatalf("length = %d, ContentLength = %d, want 0", n, req.ContentLength)
		}
		if req.Body != http.NoBody {
			t.Fatalf("Body = %T, want http.NoBody", req.Body)
		}
		rc, err := req.GetBody()
		if err != nil {
			t.Fatalf("GetBody: %v", err)
		}
		if rc != http.NoBody {
			t.Fatalf("GetBody() = %T, want http.NoBody", rc)
		}
	})
}

func TestJoinSegments(t *testing.T) {
	if got := JoinSegments(nil); got != nil {
		t.Fatalf("JoinSegments(nil) = %v, want nil", got)
	}
	if got := JoinSegments([][]byte{nil, {}}); got != nil {
		t.Fatalf("JoinSegments(empty) = %v, want nil", got)
	}

	single := []byte("single-segment")
	gotSingle := JoinSegments([][]byte{nil, single, {}})
	if !bytes.Equal(gotSingle, single) {
		t.Fatalf("JoinSegments(single) = %q, want %q", gotSingle, single)
	}
	if &gotSingle[0] != &single[0] {
		t.Error("JoinSegments must return a single non-empty segment without copying")
	}

	gotMulti := JoinSegments([][]byte{[]byte("ab"), nil, []byte("cd"), []byte("ef")})
	if string(gotMulti) != "abcdef" {
		t.Fatalf("JoinSegments(multi) = %q, want %q", gotMulti, "abcdef")
	}
}
