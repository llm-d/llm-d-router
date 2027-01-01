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
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"net/http/httputil"
	"reflect"
	"runtime"
	"strings"
	"testing"
	"time"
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

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(req *http.Request) (*http.Response, error) { return f(req) }

func newInProcessRequest(t *testing.T, segments ...[]byte) *http.Request {
	t.Helper()
	req, err := http.NewRequest(http.MethodPost, "http://example.invalid/", nil)
	if err != nil {
		t.Fatalf("NewRequest: %v", err)
	}
	SetInProcessSegmentedBody(req, segments)
	return req
}

func TestSetInProcessSegmentedBody(t *testing.T) {
	nopBytesReaderType := reflect.TypeOf(io.NopCloser(bytes.NewReader(nil)))

	t.Run("single_segment_replays_bytes_reader", func(t *testing.T) {
		single := []byte(`{"model":"m"}`)
		req := newInProcessRequest(t, nil, single)
		if req.ContentLength != int64(len(single)) {
			t.Fatalf("ContentLength = %d, want %d", req.ContentLength, len(single))
		}
		replay, err := req.GetBody()
		if err != nil {
			t.Fatalf("GetBody: %v", err)
		}
		if got := reflect.TypeOf(replay); got != nopBytesReaderType {
			t.Errorf("GetBody type = %v, want %v", got, nopBytesReaderType)
		}
		for name, r := range map[string]io.Reader{"body": req.Body, "replay": replay} {
			got, err := io.ReadAll(r)
			if err != nil || !bytes.Equal(got, single) {
				t.Errorf("%s = (%q, %v), want %q", name, got, err, single)
			}
		}
	})

	t.Run("multiple_segments_match_set_segmented_body", func(t *testing.T) {
		req := newInProcessRequest(t, []byte("ab"), []byte("cd"))
		if _, ok := req.Body.(*segmentsReader); !ok || req.ContentLength != 4 {
			t.Fatalf("Body = %T with ContentLength %d, want *segmentsReader with 4", req.Body, req.ContentLength)
		}
	})

	t.Run("context_does_not_retain_segment", func(t *testing.T) {
		payload := make([]byte, 1<<20)
		collected := make(chan struct{})
		runtime.AddCleanup(&payload[0], func(ch chan struct{}) { close(ch) }, collected)
		req := newInProcessRequest(t, payload)
		ctx := req.Context()
		req, payload = nil, nil
		runtime.GC()
		runtime.GC()
		select {
		case <-collected:
		case <-time.After(5 * time.Second):
			t.Fatal("the request context kept the segment reachable")
		}
		runtime.KeepAlive(ctx)
	})
}

func TestSegmentedBody(t *testing.T) {
	t.Run("single_segment_zero_copy_and_zero_alloc", func(t *testing.T) {
		single := []byte(`{"model":"m","messages":[{"role":"user","content":"hi"}]}`)
		req := newInProcessRequest(t, nil, single, []byte{})

		segs, ok := SegmentedBody(req)
		if !ok || len(segs) != 1 || &segs[0][0] != &single[0] || len(segs[0]) != len(single) {
			t.Fatalf("SegmentedBody = (%d segments, %v), want the single segment without copying", len(segs), ok)
		}
		allocs := testing.AllocsPerRun(50, func() {
			if _, ok := SegmentedBody(req); !ok {
				t.Fatal("SegmentedBody returned ok=false")
			}
		})
		if allocs != 0 {
			t.Errorf("SegmentedBody single-segment allocs = %v, want 0", allocs)
		}
	})

	t.Run("multi_segment_zero_copy_and_zero_alloc", func(t *testing.T) {
		in := [][]byte{[]byte(`{"a":`), nil, []byte(`1`), []byte(`}`)}
		req := newInProcessRequest(t, in...)

		segs, ok := SegmentedBody(req)
		if !ok || len(segs) != len(in) || &segs[0] != &in[0] {
			t.Fatalf("SegmentedBody = (%d segments, %v), want the caller's segments without copying", len(segs), ok)
		}
		allocs := testing.AllocsPerRun(50, func() {
			if _, ok := SegmentedBody(req); !ok {
				t.Fatal("SegmentedBody returned ok=false")
			}
		})
		if allocs != 0 {
			t.Errorf("SegmentedBody multi-segment allocs = %v, want 0", allocs)
		}
	})

	t.Run("new_segments_reader", func(t *testing.T) {
		in := [][]byte{[]byte("ab"), nil, []byte("cd")}
		req, err := http.NewRequest(http.MethodPost, "http://example.invalid/", NewSegmentsReader(in))
		if err != nil {
			t.Fatalf("NewRequest: %v", err)
		}
		req.ContentLength = 4
		segs, ok := SegmentedBody(req)
		if !ok || len(segs) != len(in) || &segs[0] != &in[0] {
			t.Fatalf("SegmentedBody = (%d segments, %v), want the reader's segments", len(segs), ok)
		}
	})
}

func TestSegmentedBody_Rejects(t *testing.T) {
	var one [1]byte

	plain := httptest.NewRequest(http.MethodPost, "http://example.invalid/", strings.NewReader(`{"model":"m"}`))
	empty := newInProcessRequest(t, nil, []byte{})

	readSingle := newInProcessRequest(t, []byte("hello"))
	_, _ = readSingle.Body.Read(one[:])
	readMulti := newInProcessRequest(t, []byte("he"), []byte("llo"))
	_, _ = readMulti.Body.Read(one[:])

	replacedBoth := newInProcessRequest(t, []byte("hello"))
	replacedBoth.Body = io.NopCloser(strings.NewReader("world"))
	replacedBoth.GetBody = func() (io.ReadCloser, error) { return io.NopCloser(strings.NewReader("world")), nil }

	changedLength := newInProcessRequest(t, []byte("hello"))
	changedLength.ContentLength = 99
	changedLengthMulti := newInProcessRequest(t, []byte("he"), []byte("llo"))
	changedLengthMulti.ContentLength = 99

	// SetSegmentedBody keeps the io.NopCloser(*bytes.Reader) body for network calls.
	notInProcess, err := http.NewRequest(http.MethodPost, "http://example.invalid/", nil)
	if err != nil {
		t.Fatalf("NewRequest: %v", err)
	}
	SetSegmentedBody(notInProcess, [][]byte{[]byte("hello")})

	// Body replaced while GetBody and the context still belong to SetInProcessSegmentedBody.
	bodyReplaced := newInProcessRequest(t, []byte("hello"))
	bodyReplaced.Body = io.NopCloser(strings.NewReader("WORLD"))

	// The context of request a with the GetBody of request b.
	a := newInProcessRequest(t, []byte("hello"))
	b := newInProcessRequest(t, []byte("world"))
	otherGetBody := a.Clone(a.Context())
	otherGetBody.Body = io.NopCloser(strings.NewReader("WORLD"))
	otherGetBody.GetBody = b.GetBody

	// The context of request a with the Body and GetBody of request b.
	otherBody := a.Clone(a.Context())
	otherBody.Body, otherBody.GetBody = b.Body, b.GetBody

	tests := []struct {
		name string
		req  *http.Request
	}{
		{name: "nil_request", req: nil},
		{name: "plain_body", req: plain},
		{name: "empty_body", req: empty},
		{name: "partially_read_single_segment", req: readSingle},
		{name: "partially_read_multi_segment", req: readMulti},
		{name: "replaced_body_and_get_body", req: replacedBoth},
		{name: "changed_content_length", req: changedLength},
		{name: "changed_content_length_multi_segment", req: changedLengthMulti},
		{name: "set_segmented_body_single_segment", req: notInProcess},
		{name: "replaced_body_kept_get_body", req: bodyReplaced},
		{name: "other_request_get_body", req: otherGetBody},
		{name: "other_request_body", req: otherBody},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if segs, ok := SegmentedBody(tc.req); ok {
				t.Fatalf("SegmentedBody = (%q, true), want ok=false", segs)
			}
		})
	}
}

func TestSegmentedBody_ThroughReverseProxy(t *testing.T) {
	for _, tc := range []struct {
		name string
		segs [][]byte
	}{
		{name: "single", segs: [][]byte{[]byte(`{"model":"m"}`)}},
		{name: "multi", segs: [][]byte{[]byte(`{"model":`), []byte(`"m"}`)}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			req := newInProcessRequest(t, tc.segs...)
			var gotSegs [][]byte
			var gotOK bool
			rp := &httputil.ReverseProxy{
				Rewrite: func(*httputil.ProxyRequest) {},
				Transport: roundTripFunc(func(out *http.Request) (*http.Response, error) {
					gotSegs, gotOK = SegmentedBody(out)
					return &http.Response{StatusCode: http.StatusOK, Header: make(http.Header), Body: http.NoBody}, nil
				}),
			}
			rp.ServeHTTP(httptest.NewRecorder(), req)

			if !gotOK || len(gotSegs) != len(tc.segs) {
				t.Fatalf("SegmentedBody through ReverseProxy = (%d segments, %v), want (%d, true)", len(gotSegs), gotOK, len(tc.segs))
			}
			for i := range tc.segs {
				if &gotSegs[i][0] != &tc.segs[i][0] {
					t.Errorf("segment %d copied through ReverseProxy", i)
				}
			}
		})
	}
}

func BenchmarkSetSegmentedBody(b *testing.B) {
	for _, tc := range []struct {
		name string
		set  func(*http.Request, [][]byte) int64
		segs [][]byte
	}{
		{name: "single", set: SetSegmentedBody, segs: [][]byte{[]byte(`{"model":"m"}`)}},
		{name: "multi", set: SetSegmentedBody, segs: [][]byte{[]byte(`{"model":`), []byte(`"m"}`)}},
		{name: "in_process_single", set: SetInProcessSegmentedBody, segs: [][]byte{[]byte(`{"model":"m"}`)}},
	} {
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				req, err := http.NewRequest(http.MethodPost, "http://example.invalid/", nil)
				if err != nil {
					b.Fatal(err)
				}
				tc.set(req, tc.segs)
			}
		})
	}
}

type benchContextKey int

// withBenchValues wraps ctx in n context values.
func withBenchValues(ctx context.Context, n int) context.Context {
	if n == 0 {
		return ctx
	}
	return withBenchValues(context.WithValue(ctx, benchContextKey(n), n), n-1)
}

func BenchmarkSegmentedBody(b *testing.B) {
	ctx := withBenchValues(context.Background(), 16)
	plain, err := http.NewRequestWithContext(ctx, http.MethodPost, "http://example.invalid/", bytes.NewReader([]byte(`{"model":"m"}`)))
	if err != nil {
		b.Fatal(err)
	}
	inProcess, err := http.NewRequestWithContext(ctx, http.MethodPost, "http://example.invalid/", nil)
	if err != nil {
		b.Fatal(err)
	}
	SetInProcessSegmentedBody(inProcess, [][]byte{[]byte(`{"model":"m"}`)})
	for _, tc := range []struct {
		name   string
		req    *http.Request
		wantOK bool
	}{
		{name: "plain_body_16_context_values", req: plain},
		{name: "in_process_single_16_context_values", req: inProcess, wantOK: true},
	} {
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				if _, ok := SegmentedBody(tc.req); ok != tc.wantOK {
					b.Fatalf("SegmentedBody ok = %v, want %v", ok, tc.wantOK)
				}
			}
		})
	}
}

func TestVisitSegmentedJSONObject(t *testing.T) {
	messages := json.RawMessage(`[{"role":"user","content":"` + strings.Repeat("a", segmentSplitThreshold) + `"}]`)
	segments, err := MarshalRequestBodySegments(map[string]any{
		"model": "m", "n": 2, "stream": nil, "k\"\u00e9": true, "small": json.RawMessage(`{"a":[1]}`),
		"messages": messages,
		"template": json.RawMessage(`"` + strings.Repeat(`\n`, segmentSplitThreshold) + `"`),
		"xargs":    map[string]any{"ids": strings.Repeat("b", segmentSplitThreshold)},
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(segments) != 7 {
		t.Fatalf("got %d segments, want three split values between four others", len(segments))
	}

	var want, got [][2]string
	if ok, _, err := VisitJSONObjectNumbers(JoinSegments(segments), nil, func(key []byte, raw json.RawMessage, _ bool) error {
		want = append(want, [2]string{string(key), string(raw)})
		return nil
	}); !ok || err != nil {
		t.Fatalf("joined body: ok = %v, err = %v", ok, err)
	}
	ok, float64Safe, err := VisitSegmentedJSONObject(segments, func(key []byte, raw json.RawMessage, _ bool) error {
		got = append(got, [2]string{string(key), string(raw)})
		if string(key) == FieldMessages && (&raw[0] != &messages[0] || cap(raw) != len(raw)) {
			t.Error("a split value must share memory with its segment, and an append to it must not reach past it")
		}
		return nil
	})
	if !ok || !float64Safe || err != nil {
		t.Fatalf("ok = %v, float64Safe = %v, err = %v", ok, float64Safe, err)
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("members differ from those of the joined body:\n got %.300v\nwant %.300v", got, want)
	}
}

func TestVisitSegmentedJSONObject_Rejects(t *testing.T) {
	for name, segments := range map[string][]string{
		"nested_value":    {`{"a":{"b":`, `[1]`, `}}`},
		"key":             {`{`, `"a"`, `:1}`},
		"split_anywhere":  {`{"messages":[{"role":`, `"user"}]}`},
		"grpc_frame":      {"\x00\x00\x00\x00\x02", "\x0a\x00"},
		"truncated":       {`{"a":`, `[1]`},
		"value_then_junk": {`{"a":`, `[1]`, `}x`},
	} {
		t.Run(name, func(t *testing.T) {
			var raw [][]byte
			for _, s := range segments {
				raw = append(raw, []byte(s))
			}
			ok, _, _ := VisitSegmentedJSONObject(raw, func([]byte, json.RawMessage, bool) error { return nil })
			if ok {
				t.Error("ok = true, want false")
			}
		})
	}
}
