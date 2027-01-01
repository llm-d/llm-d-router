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

package grpcframe

import (
	"bytes"
	"encoding/binary"
	"errors"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"runtime"
	"strconv"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc/codes"
	"google.golang.org/protobuf/proto"

	sglangapiv1 "github.com/llm-d/llm-d-router/pkg/common/grpc/sglang/gen/apiv1"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
)

func TestParsePayload(t *testing.T) {
	tests := []struct {
		name    string
		data    []byte
		want    []byte
		wantErr string
	}{
		{
			name:    "too short header",
			data:    []byte{0, 0, 0, 0},
			want:    nil,
			wantErr: "invalid gRPC frame: expected at least 5 bytes for header, got 4",
		},
		{
			name:    "compressed payload not supported",
			data:    []byte{1, 0, 0, 0, 0},
			want:    nil,
			wantErr: "compressed gRPC payload is not supported",
		},
		{
			name: "incomplete payload",
			data: func() []byte {
				b := make([]byte, 10)
				binary.BigEndian.PutUint32(b[1:5], 10)
				copy(b[5:], []byte("12345"))
				return b
			}(),
			want:    nil,
			wantErr: "incomplete gRPC payload: header indicates 10 bytes, but only 5 bytes are available",
		},
		{
			name: "success exact size",
			data: func() []byte {
				b, err := FramePayload([]byte("hello"))
				require.NoError(t, err)
				return b
			}(),
			want: []byte("hello"),
		},
		{
			name:    "length header overflows uint32",
			data:    []byte{0, 0xFF, 0xFF, 0xFF, 0xFF, 0xAA, 0xBB, 0xCC, 0xDD},
			want:    nil,
			wantErr: "incomplete gRPC payload: header indicates 4294967295 bytes, but only 4 bytes are available",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := ParsePayload(tt.data)
			if tt.wantErr != "" {
				require.EqualError(t, err, tt.wantErr)
				return
			}
			require.NoError(t, err)
			if diff := cmp.Diff(tt.want, got); diff != "" {
				t.Errorf("ParsePayload() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestParsePayloads(t *testing.T) {
	frame := func(payload string) []byte {
		b, err := FramePayload([]byte(payload))
		require.NoError(t, err)
		return b
	}
	tests := []struct {
		name    string
		data    []byte
		want    [][]byte
		wantErr string
	}{
		{
			name: "no frames",
			data: nil,
		},
		{
			name: "one frame",
			data: frame("hello"),
			want: [][]byte{[]byte("hello")},
		},
		{
			name: "two frames",
			data: append(frame("hello"), frame("world")...),
			want: [][]byte{[]byte("hello"), []byte("world")},
		},
		{
			name:    "incomplete trailing frame keeps the frames before it",
			data:    append(frame("hello"), frame("world")[:8]...),
			want:    [][]byte{[]byte("hello")},
			wantErr: "incomplete gRPC payload: header indicates 5 bytes, but only 3 bytes are available",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := ParsePayloads(tt.data)
			if tt.wantErr != "" {
				require.EqualError(t, err, tt.wantErr)
			} else {
				require.NoError(t, err)
			}
			if diff := cmp.Diff(tt.want, got); diff != "" {
				t.Errorf("ParsePayloads() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestMarshalProtoRoundTrip(t *testing.T) {
	_, err := MarshalProto(nil)
	require.EqualError(t, err, "nil protobuf message")

	priority := int64(7)
	req := &sglangapiv1.GenerateRequest{
		Text:     &sglangapiv1.StringOrList{Value: &sglangapiv1.StringOrList_One{One: "hello sglang"}},
		Priority: &priority,
	}
	framed, err := MarshalProto(req)
	require.NoError(t, err)

	payload, err := ParsePayload(framed)
	require.NoError(t, err)

	var decoded sglangapiv1.GenerateRequest
	require.NoError(t, proto.Unmarshal(payload, &decoded))
	require.True(t, proto.Equal(req, &decoded))
}

func TestFinishFrame(t *testing.T) {
	buf := make([]byte, HeaderLen, HeaderLen+3)
	buf[0] = 1 // a stale compression flag is cleared
	buf = append(buf, 'a', 'b', 'c')
	got, err := FinishFrame(buf)
	require.NoError(t, err)
	payload, err := ParsePayload(got)
	require.NoError(t, err)
	require.Equal(t, "abc", string(payload))
	require.Equal(t, byte(0), got[0])

	_, err = FinishFrame([]byte{0, 0})
	require.Error(t, err)
}

func TestPutHeader(t *testing.T) {
	buf := []byte{0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 'a', 'b', 'c'}
	require.NoError(t, PutHeader(buf, 3))
	require.Equal(t, []byte{0, 0, 0, 0, 3, 'a', 'b', 'c'}, buf)

	require.ErrorContains(t, PutHeader(make([]byte, HeaderLen-1), 0), "less than 5")
	require.ErrorContains(t, PutHeader(buf, -1), "exceeds maximum")
	if int64(MaxPayloadLen) < math.MaxInt {
		require.ErrorContains(t, PutHeader(buf, MaxPayloadLen+1), "exceeds maximum")
	}
}

func TestIsContentType(t *testing.T) {
	tests := []struct {
		contentType string
		want        bool
	}{
		{contentType: "application/grpc", want: true},
		{contentType: "application/grpc+proto", want: true},
		{contentType: "application/grpc+json", want: true},
		{contentType: "APPLICATION/GRPC; charset=utf-8", want: true},
		{contentType: "APPLICATION/GRPC+PROTO", want: true},
		{contentType: "application/grpc-web", want: false},
		{contentType: "application/grpc-web+proto", want: false},
		{contentType: "text/event-stream", want: false},
		{contentType: "application/json", want: false},
		{contentType: "", want: false},
	}
	for _, tt := range tests {
		t.Run(tt.contentType, func(t *testing.T) {
			require.Equal(t, tt.want, IsContentType(tt.contentType))
		})
	}

	allocs := testing.AllocsPerRun(100, func() {
		_ = IsContentType("APPLICATION/GRPC+PROTO; charset=utf-8")
	})
	require.Zero(t, allocs)
}

func TestHasTETrailers(t *testing.T) {
	tests := []struct {
		value string
		want  bool
	}{
		{value: "trailers", want: true},
		{value: "TRAILERS", want: true},
		{value: " trailers ", want: true},
		{value: "trailers;q=1", want: true},
		{value: "gzip, trailers", want: true},
		{value: "deflate, TRAILERS;q=0.5", want: true},
		{value: "gzip", want: false},
		{value: "trailers-extra", want: false},
		{value: "", want: false},
	}
	for _, tt := range tests {
		t.Run(tt.value, func(t *testing.T) {
			require.Equal(t, tt.want, HasTETrailers(tt.value))
		})
	}
	require.Zero(t, testing.AllocsPerRun(100, func() { _ = HasTETrailers("gzip, trailers") }))
}

func TestHasPackageQualifiedMethodPath(t *testing.T) {
	tests := []struct {
		name string
		path string
		want bool
	}{
		{name: "vllm_control", path: "/vllm.Control/Shutdown", want: true},
		{name: "prefixed_vllm_control", path: "/openai/vllm.Control/Shutdown", want: true},
		{name: "multi_prefixed_sglang", path: "/a/b/sglang.api.v1.SglangService/Abort", want: true},
		{name: "sglang_service", path: "/sglang.api.v1.SglangService/Abort", want: true},
		{name: "grpc_health", path: "/grpc.health.v1.Health/Check", want: true},
		{name: "vllm_engine", path: "/vllm.grpc.engine.VllmEngine/HealthCheck", want: true},
		{name: "http_models", path: "/v1/models", want: false},
		{name: "prefixed_http_models", path: "/openai/v1/models", want: false},
		{name: "http_model_id_with_dot", path: "/v1/models/gpt-4.1", want: false},
		{name: "http_embeddings", path: "/v1/embeddings", want: false},
		{name: "http_three_segments", path: "/v1/messages/count_tokens", want: false},
		{name: "leading_dot_segment", path: "/.well-known/openid-configuration", want: false},
		{name: "prefixed_leading_dot_segment", path: "/prefix/.well-known/openid-configuration", want: false},
		{name: "trailing_dot_segment", path: "/v1./models", want: false},
		{name: "trailing_dot_after_package", path: "/vllm.Control./Shutdown", want: false},
		{name: "unqualified_service", path: "/Service/Method", want: false},
		{name: "trailing_slash", path: "/vllm.Control/Shutdown/", want: false},
		{name: "extra_segment", path: "/vllm.Control/Shutdown/extra", want: false},
		{name: "empty_method", path: "/vllm.Control/", want: false},
		{name: "single_segment", path: "/vllm.Control", want: false},
		{name: "missing_leading_slash", path: "vllm.Control/Shutdown", want: false},
		{name: "empty_service", path: "//Shutdown", want: false},
		{name: "empty", path: "", want: false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			require.Equal(t, tt.want, HasPackageQualifiedMethodPath(tt.path))
		})
	}
	require.Zero(t, testing.AllocsPerRun(100, func() { _ = HasPackageQualifiedMethodPath("/openai/vllm.Control/Shutdown") }))
}

func TestStatusAndHasErrorStatus(t *testing.T) {
	require.False(t, HasErrorStatus(nil))

	okHeader := make(http.Header)
	okHeader.Set(HeaderStatus, StatusOK)
	code, ok := Status(okHeader)
	require.True(t, ok)
	require.Equal(t, StatusOK, code)
	require.False(t, HasErrorStatus(okHeader))

	trailerErr := make(http.Header)
	trailerErr.Add(http.TrailerPrefix+HeaderStatus, "14")
	code, ok = Status(trailerErr)
	require.True(t, ok)
	require.Equal(t, "14", code)
	require.True(t, HasErrorStatus(trailerErr))

	reverseProxyTrailerErr := make(http.Header)
	reverseProxyTrailerErr.Add(http.TrailerPrefix+http.CanonicalHeaderKey(HeaderStatus), "3")
	code, ok = Status(reverseProxyTrailerErr)
	require.True(t, ok)
	require.Equal(t, "3", code)
	require.True(t, HasErrorStatus(reverseProxyTrailerErr))
}

func TestStatusDoesNotAllocate(t *testing.T) {
	h := http.Header{http.TrailerPrefix + HeaderStatus: {"0"}}
	allocs := testing.AllocsPerRun(100, func() {
		if _, ok := Status(h); !ok {
			t.Fatal("status not found")
		}
	})
	require.Zero(t, allocs)
}

func TestCopyTrailersAndWriteError(t *testing.T) {
	rec := httptest.NewRecorder()
	WriteError(rec, codes.InvalidArgument, "bad request: 50% done\nretry")
	require.Equal(t, http.StatusOK, rec.Code)
	require.Equal(t, MediaType, rec.Header().Get(reqcommon.HeaderContentType))
	require.Equal(t, "3", rec.Header().Get(HeaderStatus))
	require.Equal(t, "bad request: 50%25 done%0Aretry", rec.Header().Get(HeaderMessage))

	dst := make(http.Header)
	CopyTrailers(dst, rec.Header())
	require.Equal(t, "3", dst.Get(http.TrailerPrefix+HeaderStatus))
	require.Equal(t, "bad request: 50%25 done%0Aretry", dst.Get(http.TrailerPrefix+HeaderMessage))

	fromReverseProxy := make(http.Header)
	fromReverseProxy.Add(http.TrailerPrefix+http.CanonicalHeaderKey(HeaderStatus), "14")
	dstFromProxy := make(http.Header)
	CopyTrailers(dstFromProxy, fromReverseProxy)
	require.Equal(t, "14", dstFromProxy.Get(http.TrailerPrefix+HeaderStatus))
}

func TestStatusMessageAndDetailsBin(t *testing.T) {
	direct := make(http.Header)
	direct.Set(HeaderMessage, " boom ")
	direct.Set(HeaderStatusDetailsBin, "AAEC")
	require.Equal(t, "boom", Message(direct))
	require.Equal(t, "AAEC", StatusDetailsBin(direct))

	// httputil.ReverseProxy stores unannounced trailers under a canonical
	// key, and direct callers under the raw key.
	trailers := make(http.Header)
	trailers[http.TrailerPrefix+http.CanonicalHeaderKey(HeaderMessage)] = []string{"proxied"}
	trailers[http.TrailerPrefix+HeaderStatusDetailsBin] = []string{"raw"}
	require.Equal(t, "proxied", Message(trailers))
	require.Equal(t, "raw", StatusDetailsBin(trailers))

	require.Empty(t, Message(http.Header{}))
	require.Empty(t, StatusDetailsBin(http.Header{}))
	require.Zero(t, testing.AllocsPerRun(100, func() {
		_ = Message(trailers)
		_ = StatusDetailsBin(trailers)
	}))
}

func TestCopyStatusHeaders(t *testing.T) {
	src := make(http.Header)
	src[http.TrailerPrefix+http.CanonicalHeaderKey(HeaderStatus)] = []string{"14"}
	src[http.TrailerPrefix+HeaderMessage] = []string{"unavailable"}
	src.Set(HeaderStatusDetailsBin, "AAEC")
	src.Set("X-Other", "ignored")

	dst := make(http.Header)
	CopyStatusHeaders(dst, src)
	require.Equal(t, http.Header{
		"Grpc-Status":             {"14"},
		"Grpc-Message":            {"unavailable"},
		"Grpc-Status-Details-Bin": {"AAEC"},
	}, dst)
}

func TestForEachPayload(t *testing.T) {
	f1, err := FramePayload([]byte("first"))
	require.NoError(t, err)
	f2, err := FramePayload(nil)
	require.NoError(t, err)
	f3, err := FramePayload([]byte("third"))
	require.NoError(t, err)

	var got []string
	require.NoError(t, ForEachPayload(bytes.Join([][]byte{f1, f2, f3}, nil), func(p []byte) {
		got = append(got, string(p))
	}))
	require.Equal(t, []string{"first", "", "third"}, got)

	// A truncated frame stops the walk after the frames before it.
	got = nil
	err = ForEachPayload(append(append([]byte{}, f1...), f3[:4]...), func(p []byte) {
		got = append(got, string(p))
	})
	require.Error(t, err)
	require.Equal(t, []string{"first"}, got)

	require.NoError(t, ForEachPayload(nil, func([]byte) { t.Fatal("unexpected call") }))
}

func TestReadFrame(t *testing.T) {
	f1, err := FramePayload([]byte("first"))
	require.NoError(t, err)
	f2, err := FramePayload([]byte("second"))
	require.NoError(t, err)

	r := bytes.NewReader(append(append([]byte{}, f1...), f2...))
	got1, err := ReadFrame(r, 64)
	require.NoError(t, err)
	require.Equal(t, []byte("first"), got1)

	got2, err := ReadFrame(r, 64)
	require.NoError(t, err)
	require.Equal(t, []byte("second"), got2)

	_, err = ReadFrame(r, 64)
	require.ErrorIs(t, err, io.EOF)

	_, err = ReadFrame(bytes.NewReader(f2), 3)
	require.ErrorContains(t, err, "exceeds limit 3")

	_, err = ReadFrame(bytes.NewReader([]byte{1, 0, 0, 0, 0}), 64)
	require.ErrorIs(t, err, ErrCompressed)

	_, err = ReadFrame(bytes.NewReader(f1[:3]), 64)
	require.ErrorContains(t, err, "read gRPC frame header")
}

func TestEncodeStatusMessage(t *testing.T) {
	require.Equal(t, "plain ascii", EncodeStatusMessage("plain ascii"))
	require.Equal(t, "50%25\x20bad%0Aline2%0D%00%C3%A9", EncodeStatusMessage("50% bad\nline2\r\x00é"))
}

func TestDecodeStatusMessage(t *testing.T) {
	const msg = "50% bad+\nline2\r\x00\u00e9"
	require.Equal(t, msg, DecodeStatusMessage(EncodeStatusMessage(msg)))
	require.Equal(t, "50% of %C3%A9", DecodeStatusMessage("50% of %C3%A9"), "an invalid escape keeps the raw value")
}

func TestMarshalProtoAllocatesOnce(t *testing.T) {
	req := &sglangapiv1.GenerateRequest{
		Text: &sglangapiv1.StringOrList{Value: &sglangapiv1.StringOrList_One{One: "hello sglang"}},
	}
	allocs := testing.AllocsPerRun(100, func() {
		if _, err := MarshalProto(req); err != nil {
			t.Fatal(err)
		}
	})
	require.Equal(t, 1.0, allocs)
}

func TestReader(t *testing.T) {
	f1, err := FramePayload([]byte("first"))
	require.NoError(t, err)
	big := bytes.Repeat([]byte("x"), 8192) // larger than the initial buffer
	f2, err := FramePayload(big)
	require.NoError(t, err)

	fr := NewReader(bytes.NewReader(append(append([]byte{}, f1...), f2...)), 1<<20)
	defer fr.Release()
	got, err := fr.Next()
	require.NoError(t, err)
	require.Equal(t, f1, got, "Next returns the frame with its header")
	got, err = fr.Next()
	require.NoError(t, err)
	require.Equal(t, f2, got)
	_, err = fr.Next()
	require.ErrorIs(t, err, io.EOF)

	_, err = NewReader(bytes.NewReader(f1), 3).Next()
	require.ErrorContains(t, err, "exceeds limit 3")
	_, err = NewReader(bytes.NewReader([]byte{1, 0, 0, 0, 0}), 64).Next()
	require.ErrorIs(t, err, ErrCompressed)
	_, err = NewReader(bytes.NewReader(f1[:3]), 64).Next()
	require.ErrorContains(t, err, "read gRPC frame header")
	_, err = NewReader(bytes.NewReader(f1[:7]), 64).Next()
	require.ErrorContains(t, err, "read gRPC frame payload")

	// Steady state reuses the buffer: no allocation per frame.
	stream := bytes.Repeat(f1, 100)
	r := bytes.NewReader(stream)
	fr = NewReader(r, 64)
	allocs := testing.AllocsPerRun(10, func() {
		r.Reset(stream)
		for {
			if _, err := fr.Next(); err != nil {
				break
			}
		}
	})
	require.Zero(t, allocs)
}

func TestReaderRelease(t *testing.T) {
	// A released Reader with a large buffer is not reused; a small one may be.
	// sync.Pool gives no reuse guarantee, so only check that both paths are
	// safe and that a fresh Reader starts with an empty buffer.
	huge, err := FramePayload(bytes.Repeat([]byte("x"), readerMaxPooledBuf+1))
	require.NoError(t, err)
	fr := NewReader(bytes.NewReader(huge), 0)
	_, err = fr.Next()
	require.NoError(t, err)
	fr.Release()

	small, err := FramePayload([]byte("small"))
	require.NoError(t, err)
	fr = NewReader(bytes.NewReader(small), 0)
	got, err := fr.Next()
	require.NoError(t, err)
	require.Equal(t, small, got)
	fr.Release()

	fr = NewReader(bytes.NewReader(nil), 0)
	defer fr.Release()
	require.Len(t, fr.buf, HeaderLen)
	require.LessOrEqual(t, cap(fr.buf), readerMaxPooledBuf)
	_, err = fr.Next()
	require.ErrorIs(t, err, io.EOF)
}

type errReader struct{}

func (errReader) Read([]byte) (int, error) { return 0, io.ErrClosedPipe }

func TestReadMessage(t *testing.T) {
	frame, err := FramePayload([]byte("payload"))
	require.NoError(t, err)
	const limit = 64

	got, err := ReadMessage(bytes.NewReader(frame), limit)
	require.NoError(t, err)
	require.Equal(t, frame, got)
	require.Equal(t, len(frame), cap(got), "allocated at the exact size")

	tooLargeDeclared, err := FramePayload(bytes.Repeat([]byte("x"), limit))
	require.NoError(t, err)
	tests := []struct {
		name string
		body []byte
		want error
	}{
		{name: "empty", body: nil, want: ErrMalformed},
		{name: "short header", body: []byte{0, 1}, want: ErrMalformed},
		{name: "truncated payload", body: frame[:len(frame)-1], want: ErrMalformed},
		{name: "trailing data", body: append(append([]byte{}, frame...), 0), want: ErrMalformed},
		{name: "compressed", body: []byte{1, 0, 0, 0, 0}, want: ErrCompressed},
		{name: "declared over limit, short body", body: []byte{0, 0, 0, 1, 0}, want: ErrTooLarge},
		{name: "declared over limit", body: tooLargeDeclared, want: ErrTooLarge},
		{name: "compression flag on a large body", body: bytes.Repeat([]byte("x"), limit+1), want: ErrCompressed},
		{name: "trailing data over limit", body: append(append([]byte{}, frame...), make([]byte, limit)...), want: ErrMalformed},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, err := ReadMessage(bytes.NewReader(tc.body), limit)
			require.ErrorIs(t, err, tc.want)
		})
	}

	_, err = ReadMessage(errReader{}, limit)
	require.ErrorIs(t, err, io.ErrClosedPipe)

	// An oversized or compressed header is rejected before any payload read.
	for _, header := range [][]byte{{0, 0, 0, 1, 0}, {1, 0, 0, 0, 1}} {
		_, err = ReadMessage(io.MultiReader(bytes.NewReader(header), errReader{}), limit)
		require.NotErrorIs(t, err, io.ErrClosedPipe, "header %v", header)
	}

	// The largest limit does not overflow.
	got, err = ReadMessage(bytes.NewReader(frame), math.MaxInt64)
	require.NoError(t, err)
	require.Equal(t, frame, got)
}

// stallReader yields prefix and then blocks until the test ends, like a client
// that sends a frame header and stops.
// stallReader serves prefix, then blocks until done. It closes blocked once,
// on the first read past prefix, so a test knows the reader is stalled.
type stallReader struct {
	prefix  []byte
	done    <-chan struct{}
	blocked chan struct{}
}

func (r *stallReader) Read(p []byte) (int, error) {
	if len(r.prefix) > 0 {
		n := copy(p, r.prefix)
		r.prefix = r.prefix[n:]
		return n, nil
	}
	if r.blocked != nil {
		close(r.blocked)
		r.blocked = nil
	}
	<-r.done
	return 0, io.ErrClosedPipe
}

// A 5-byte header that declares a large frame must not reserve the declared
// size before the payload arrives: a stalled client would pin that memory
// until the read timeout, once per HTTP/2 stream.
func TestReadMessageDoesNotPreallocateDeclaredSize(t *testing.T) {
	const declared = 64 << 20
	header := []byte{0, 0, 0, 0, 0}
	binary.BigEndian.PutUint32(header[1:], declared)

	done := make(chan struct{})
	defer close(done)
	blocked := make(chan struct{})
	var before, after runtime.MemStats
	runtime.GC()
	runtime.ReadMemStats(&before)
	go func() {
		_, _ = ReadMessage(&stallReader{prefix: header, done: done, blocked: blocked}, 2*declared)
	}()
	// ReadMessage has read the header and allocated its buffer once the
	// reader blocks on the payload.
	select {
	case <-blocked:
	case <-time.After(5 * time.Second):
		t.Fatal("ReadMessage did not block on the payload read")
	}
	runtime.ReadMemStats(&after)
	grew := int64(after.HeapAlloc) - int64(before.HeapAlloc)
	require.Less(t, grew, int64(readMessageInitialCap)*2, "stalled header must not reserve the declared %d bytes", declared)
}

// A frame larger than the initial capacity is read whole and ends at its exact size.
func TestReadMessageGrowsToDeclaredSize(t *testing.T) {
	payload := bytes.Repeat([]byte("p"), 3*readMessageInitialCap+17)
	frame, err := FramePayload(payload)
	require.NoError(t, err)
	got, err := ReadMessage(bytes.NewReader(frame), int64(len(frame)))
	require.NoError(t, err)
	require.Equal(t, frame, got)
	require.Equal(t, len(frame), cap(got), "last allocation is exact")

	// Truncated after growing past the initial capacity.
	_, err = ReadMessage(bytes.NewReader(frame[:2*readMessageInitialCap]), int64(len(frame)))
	require.ErrorIs(t, err, ErrMalformed)
}

// A header followed by end of stream is a truncated frame, not a clean end.
func TestReadFrameHeaderWithoutPayloadIsUnexpectedEOF(t *testing.T) {
	header := []byte{0, 0, 0, 0, 7}
	_, err := ReadFrame(bytes.NewReader(header), 64)
	require.ErrorIs(t, err, io.ErrUnexpectedEOF)
	require.NotErrorIs(t, err, io.EOF)

	fr := NewReader(bytes.NewReader(header), 64)
	defer fr.Release()
	_, err = fr.Next()
	require.ErrorIs(t, err, io.ErrUnexpectedEOF)
	require.NotErrorIs(t, err, io.EOF)

	// A complete frame followed by a bare header: the frame is returned, then
	// the truncation is reported.
	frame, err := FramePayload([]byte("ok"))
	require.NoError(t, err)
	fr2 := NewReader(bytes.NewReader(append(frame, header...)), 64)
	defer fr2.Release()
	got, err := fr2.Next()
	require.NoError(t, err)
	require.Equal(t, frame, got)
	_, err = fr2.Next()
	require.ErrorIs(t, err, io.ErrUnexpectedEOF)
}

type closeTrackingReader struct {
	io.Reader
	closed bool
}

func (c *closeTrackingReader) Close() error {
	c.closed = true
	return nil
}

func TestReadUnaryRequest(t *testing.T) {
	frame, err := FramePayload([]byte("hello"))
	require.NoError(t, err)
	const limit = 64

	for _, enc := range []string{"", "identity", "IDENTITY"} {
		body := &closeTrackingReader{Reader: bytes.NewReader(frame)}
		req := httptest.NewRequest(http.MethodPost, "/vllm.Inference/Generate", body)
		if enc != "" {
			req.Header.Set(HeaderEncoding, enc)
		}
		got, code, rErr := ReadUnaryRequest(req, limit)
		require.NoError(t, rErr)
		require.Equal(t, codes.OK, code)
		require.Equal(t, frame, got)
		require.True(t, body.closed)
	}

	tests := []struct {
		name     string
		encoding string
		body     []byte
		wantCode codes.Code
		wantErr  error
	}{
		{
			name:     "gzip encoding header",
			encoding: "gzip",
			body:     frame,
			wantCode: codes.Unimplemented,
			wantErr:  ErrCompressed,
		},
		{
			name:     "compressed frame flag",
			body:     []byte{1, 0, 0, 0, 0},
			wantCode: codes.Unimplemented,
			wantErr:  ErrCompressed,
		},
		{
			name:     "oversized frame",
			body:     []byte{0, 0, 0, 1, 0},
			wantCode: codes.ResourceExhausted,
			wantErr:  ErrTooLarge,
		},
		{
			name:     "truncated frame",
			body:     []byte{0, 0, 0},
			wantCode: codes.InvalidArgument,
			wantErr:  ErrMalformed,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			body := &closeTrackingReader{Reader: bytes.NewReader(tc.body)}
			req := httptest.NewRequest(http.MethodPost, "/vllm.Inference/Generate", body)
			if tc.encoding != "" {
				req.Header.Set(HeaderEncoding, tc.encoding)
			}
			_, code, rErr := ReadUnaryRequest(req, limit)
			require.ErrorIs(t, rErr, tc.wantErr)
			require.Equal(t, tc.wantCode, code)
			require.Equal(t, tc.wantErr.Error(), ReadErrorMessage(rErr))
			require.True(t, body.closed)
		})
	}

	require.Equal(t, "failed to read request body", ReadErrorMessage(errors.New("secret socket detail")))
}

func TestHTTPStatusToCodeMappings(t *testing.T) {
	require.Equal(t, codes.InvalidArgument, UpstreamHTTPStatusToCode(http.StatusBadRequest))
	require.Equal(t, codes.InvalidArgument, UpstreamHTTPStatusToCode(http.StatusUnprocessableEntity))
	require.Equal(t, codes.Unauthenticated, UpstreamHTTPStatusToCode(http.StatusUnauthorized))
	require.Equal(t, codes.PermissionDenied, UpstreamHTTPStatusToCode(http.StatusForbidden))
	require.Equal(t, codes.Unimplemented, UpstreamHTTPStatusToCode(http.StatusNotFound))
	require.Equal(t, codes.Unimplemented, UpstreamHTTPStatusToCode(http.StatusMethodNotAllowed))
	require.Equal(t, codes.ResourceExhausted, UpstreamHTTPStatusToCode(http.StatusRequestEntityTooLarge))
	require.Equal(t, codes.ResourceExhausted, UpstreamHTTPStatusToCode(http.StatusTooManyRequests))
	require.Equal(t, codes.DeadlineExceeded, UpstreamHTTPStatusToCode(http.StatusGatewayTimeout))
	require.Equal(t, codes.Unavailable, UpstreamHTTPStatusToCode(http.StatusInternalServerError))
	require.Equal(t, codes.Unavailable, UpstreamHTTPStatusToCode(http.StatusBadGateway))

	require.Equal(t, codes.InvalidArgument, LocalHTTPStatusToCode(http.StatusBadRequest))
	require.Equal(t, codes.PermissionDenied, LocalHTTPStatusToCode(http.StatusForbidden))
	require.Equal(t, codes.Unavailable, LocalHTTPStatusToCode(http.StatusBadGateway))
	require.Equal(t, codes.Unavailable, LocalHTTPStatusToCode(http.StatusServiceUnavailable))
	require.Equal(t, codes.DeadlineExceeded, LocalHTTPStatusToCode(http.StatusGatewayTimeout))
	require.Equal(t, codes.Internal, LocalHTTPStatusToCode(http.StatusInternalServerError))
}

func TestHTTPStatus(t *testing.T) {
	for code, want := range map[codes.Code]int{
		codes.OK:                 http.StatusOK,
		codes.Canceled:           499,
		codes.Unknown:            http.StatusInternalServerError,
		codes.InvalidArgument:    http.StatusBadRequest,
		codes.DeadlineExceeded:   http.StatusGatewayTimeout,
		codes.NotFound:           http.StatusNotFound,
		codes.AlreadyExists:      http.StatusConflict,
		codes.PermissionDenied:   http.StatusForbidden,
		codes.ResourceExhausted:  http.StatusTooManyRequests,
		codes.FailedPrecondition: http.StatusBadRequest,
		codes.Aborted:            http.StatusConflict,
		codes.OutOfRange:         http.StatusBadRequest,
		codes.Unimplemented:      http.StatusNotImplemented,
		codes.Internal:           http.StatusInternalServerError,
		codes.Unavailable:        http.StatusServiceUnavailable,
		codes.DataLoss:           http.StatusInternalServerError,
		codes.Unauthenticated:    http.StatusUnauthorized,
	} {
		require.Equal(t, want, HTTPStatus(strconv.FormatUint(uint64(code), 10)), "code %d", code)
	}

	// A value that does not name a code is a server error, not a success.
	require.Equal(t, http.StatusInternalServerError, HTTPStatus(""))
	require.Equal(t, http.StatusInternalServerError, HTTPStatus("not a number"))
	require.Equal(t, http.StatusInternalServerError, HTTPStatus("-1"))
	require.Equal(t, http.StatusInternalServerError, HTTPStatus("99"))
}

func TestNewH2CAwareTransport(t *testing.T) {
	protocols := new(http.Protocols)
	protocols.SetHTTP1(true)
	protocols.SetUnencryptedHTTP2(true)

	srv := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("X-Proto-Major", string(rune('0'+r.ProtoMajor)))
		w.WriteHeader(http.StatusOK)
	}))
	srv.Config.Protocols = protocols
	srv.Start()
	defer srv.Close()

	client := &http.Client{Transport: NewH2CAwareTransport(&http.Transport{})}

	httpReq, err := http.NewRequestWithContext(t.Context(), http.MethodPost, srv.URL+"/v1/completions", nil)
	require.NoError(t, err)
	httpReq.Header.Set(reqcommon.HeaderContentType, reqcommon.ContentTypeJSON)
	httpResp, err := client.Do(httpReq)
	require.NoError(t, err)
	_ = httpResp.Body.Close()
	require.Equal(t, "1", httpResp.Header.Get("X-Proto-Major"))

	grpcReq, err := http.NewRequestWithContext(t.Context(), http.MethodPost, srv.URL+"/vllm.Inference/Generate", nil)
	require.NoError(t, err)
	grpcReq.Header.Set(reqcommon.HeaderContentType, MediaType)
	grpcResp, err := client.Do(grpcReq)
	require.NoError(t, err)
	_ = grpcResp.Body.Close()
	require.Equal(t, "2", grpcResp.Header.Get("X-Proto-Major"))
}
