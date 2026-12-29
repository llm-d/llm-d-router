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
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"
	"testing/iotest"

	"github.com/stretchr/testify/require"
)

func gzipBytes(t testing.TB, data []byte) []byte {
	t.Helper()
	var buf bytes.Buffer
	writer := gzip.NewWriter(&buf)
	_, err := writer.Write(data)
	require.NoError(t, err)
	require.NoError(t, writer.Close())
	return buf.Bytes()
}

func gzipRequest(t *testing.T, body io.Reader) *http.Request {
	t.Helper()
	r := httptest.NewRequestWithContext(t.Context(), http.MethodPost, PathChatCompletions, body)
	r.Header.Set(HeaderContentEncoding, "gzip")
	return r
}

type gzipReadFunc func([]byte) (int, error)

func (f gzipReadFunc) Read(p []byte) (int, error) { return f(p) }

func TestReadGzipRequestBodyCoding(t *testing.T) {
	for _, tc := range []struct {
		name   string
		fields []string
		want   error
	}{
		{name: "absent"},
		{name: "empty", fields: []string{" \t"}},
		{name: "identity", fields: []string{" \tIdEnTiTy "}},
		{name: "unsupported", fields: []string{"br"}, want: ErrUnsupportedContentEncoding},
		{name: "non_http_whitespace", fields: []string{"\u00a0gzip"}, want: ErrUnsupportedContentEncoding},
		{name: "stacked", fields: []string{"gzip, identity"}, want: ErrUnsupportedContentEncoding},
		{name: "repeated", fields: []string{"gzip", "gzip"}, want: ErrUnsupportedContentEncoding},
		{name: "repeated_empty", fields: []string{"", ""}, want: ErrUnsupportedContentEncoding},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := gzipRequest(t, gzipReadFunc(func([]byte) (int, error) {
				t.Fatal("body was read")
				return 0, io.EOF
			}))
			r.Header[http.CanonicalHeaderKey(HeaderContentEncoding)] = tc.fields
			got, err := ReadGzipRequestBody(r, 10, 10)
			require.ErrorIs(t, err, tc.want)
			require.Nil(t, got)
		})
	}
}

func TestReadGzipRequestBodyLimits(t *testing.T) {
	const payload = " decoded payload "
	data := gzipBytes(t, []byte(payload))
	wireSize, decodedSize := int64(len(data)), int64(len(payload))
	for _, tc := range []struct {
		name      string
		wire      int64
		decoded   int64
		wantLimit int64
	}{
		{name: "exact_wire", wire: wireSize, decoded: decodedSize + 1},
		{name: "exact_decoded", wire: wireSize + 1, decoded: decodedSize},
		{name: "wire_over", wire: wireSize - 1, decoded: decodedSize + 1, wantLimit: wireSize - 1},
		{name: "decoded_over", wire: wireSize + 1, decoded: decodedSize - 1, wantLimit: decodedSize - 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := gzipRequest(t, iotest.DataErrReader(bytes.NewReader(data)))
			require.EqualValues(t, -1, r.ContentLength)
			r.Header.Set(HeaderContentEncoding, " \tGzIp\t ")
			got, err := ReadGzipRequestBody(r, tc.wire, tc.decoded)
			if tc.wantLimit != 0 {
				var sizeErr *http.MaxBytesError
				require.ErrorAs(t, err, &sizeErr)
				require.Equal(t, tc.wantLimit, sizeErr.Limit)
				require.Nil(t, got)
				return
			}
			require.NoError(t, err)
			require.Equal(t, payload, string(got))
		})
	}

	t.Run("declared_wire_over", func(t *testing.T) {
		r := gzipRequest(t, gzipReadFunc(func([]byte) (int, error) {
			t.Fatal("body was read")
			return 0, io.EOF
		}))
		r.ContentLength = wireSize + 1
		_, err := ReadGzipRequestBody(r, wireSize, decodedSize)
		var sizeErr *http.MaxBytesError
		require.ErrorAs(t, err, &sizeErr)
		require.Equal(t, wireSize, sizeErr.Limit)
	})
}

func TestReadGzipRequestBodyInvalid(t *testing.T) {
	data := gzipBytes(t, []byte("{}"))
	badChecksum := bytes.Clone(data)
	badChecksum[len(data)-8] ^= 1
	for _, tc := range []struct {
		name string
		body []byte
		want error
	}{
		{name: "empty", want: io.EOF},
		{name: "bad_header", body: []byte("not compressed"), want: gzip.ErrHeader},
		{name: "truncated", body: data[:len(data)-1], want: io.ErrUnexpectedEOF},
		{name: "bad_checksum", body: badChecksum, want: gzip.ErrChecksum},
		{name: "trailing_junk", body: append(bytes.Clone(data), '!'), want: io.ErrUnexpectedEOF},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := gzipRequest(t, bytes.NewReader(tc.body))
			got, err := ReadGzipRequestBody(r, int64(len(tc.body)), 2)
			require.ErrorIs(t, err, tc.want)
			require.Nil(t, got)
		})
	}
}

func TestReadGzipRequestBodyWireError(t *testing.T) {
	transportErr := errors.New("broken request stream")
	for _, tc := range []struct {
		name string
		body string
		over bool
	}{
		{name: "read_error_at_limit", body: "0123456789"},
		{name: "size_error_with_read_error", body: "0123456789!", over: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := gzipRequest(t, gzipReadFunc(func(p []byte) (int, error) {
				return copy(p, tc.body), transportErr
			}))
			// A full, invalid gzip header masks the read error in gzip.NewReader.
			_, err := ReadGzipRequestBody(r, 10, 2)
			if tc.over {
				var sizeErr *http.MaxBytesError
				require.ErrorAs(t, err, &sizeErr)
			} else {
				require.ErrorIs(t, err, transportErr)
			}
		})
	}
}

func TestReadGzipRequestBodyDecodedLimitBeatsWireError(t *testing.T) {
	data := gzipBytes(t, []byte("decoded payload"))
	r := gzipRequest(t, gzipReadFunc(func(p []byte) (int, error) {
		return copy(p, data), errors.New("broken request stream")
	}))
	_, err := ReadGzipRequestBody(r, int64(len(data)), 2)
	var sizeErr *http.MaxBytesError
	require.ErrorAs(t, err, &sizeErr)
	require.EqualValues(t, 2, sizeErr.Limit)
}

func TestReadGzipRequestBodyCancellation(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	var reads int
	r := gzipRequest(t, gzipReadFunc(func(p []byte) (int, error) {
		reads++
		cancel()
		return copy(p, "\x1f"), nil
	})).WithContext(ctx)
	got, err := ReadGzipRequestBody(r, 32, 32)
	require.ErrorIs(t, err, context.Canceled)
	require.Nil(t, got)
	require.Equal(t, 1, reads)
}

func FuzzReadGzipRequestBodyMembers(f *testing.F) {
	f.Add([]byte(""), []byte("{}"))
	f.Add([]byte("{"), []byte("}"))
	f.Fuzz(func(t *testing.T, left, right []byte) {
		if len(left) > 1024 || len(right) > 1024 {
			t.Skip()
		}
		wire := append(gzipBytes(t, left), gzipBytes(t, right)...)
		decodedLimit := int64(len(left) + len(right))
		r := gzipRequest(t, bytes.NewReader(wire))
		got, err := ReadGzipRequestBody(r, int64(len(wire)), decodedLimit)
		require.NoError(t, err)
		require.Equal(t, bytes.Join([][]byte{left, right}, nil), got)

		// The members must share a cap, including when a read returns the
		// last decoded byte and EOF together.
		if decodedLimit > 0 {
			r = gzipRequest(t, bytes.NewReader(wire))
			_, err = ReadGzipRequestBody(r, int64(len(wire)), decodedLimit-1)
			var sizeErr *http.MaxBytesError
			require.ErrorAs(t, err, &sizeErr)
		}
		wire[len(wire)-8] ^= 1
		r = gzipRequest(t, bytes.NewReader(wire))
		_, err = ReadGzipRequestBody(r, int64(len(wire)), decodedLimit)
		require.ErrorIs(t, err, gzip.ErrChecksum)
	})
}
