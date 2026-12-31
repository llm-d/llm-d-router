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
	"compress/flate"
	"compress/gzip"
	"compress/zlib"
	"io"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const plainBody = `{"model":"m","prompt":"hi"}`

func compress(t *testing.T, newWriter func(io.Writer) io.WriteCloser, body string) []byte {
	t.Helper()
	var buf bytes.Buffer
	w := newWriter(&buf)
	_, err := io.WriteString(w, body)
	require.NoError(t, err)
	require.NoError(t, w.Close())
	return buf.Bytes()
}

func gzipWriter(w io.Writer) io.WriteCloser { return gzip.NewWriter(w) }

func zlibWriter(w io.Writer) io.WriteCloser { return zlib.NewWriter(w) }

func TestIsIdentityContentEncoding(t *testing.T) {
	t.Parallel()
	for value, want := range map[string]bool{
		"":               true,
		" ":              true,
		"identity":       true,
		" Identity ":     true,
		"gzip":           false,
		"identity, gzip": false,
	} {
		assert.Equal(t, want, IsIdentityContentEncoding(value), "value %q", value)
	}
}

func TestNewContentDecoder(t *testing.T) {
	t.Parallel()
	member := compress(t, gzipWriter, plainBody)
	tests := []struct {
		name  string
		value string
		body  []byte
		want  string
	}{
		{name: "gzip", value: "gzip", body: member, want: plainBody},
		{name: "gzip_with_two_members", value: "gzip", body: append(bytes.Clone(member), member...), want: plainBody + plainBody},
		{name: "deflate_is_zlib", value: "deflate", body: compress(t, zlibWriter, plainBody), want: plainBody},
		{name: "value_ignores_case_and_spaces", value: " GZip ", body: member, want: plainBody},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			r, err := NewContentDecoder(tt.value, bytes.NewReader(tt.body))
			require.NoError(t, err)
			got, err := io.ReadAll(r)
			require.NoError(t, err)
			assert.Equal(t, tt.want, string(got))
		})
	}
}

func TestNewContentDecoder_Unsupported(t *testing.T) {
	t.Parallel()
	for _, value := range []string{"br", "zstd", "x-gzip", "gzip, gzip", "gzip, identity", "utf-8", ""} {
		_, err := NewContentDecoder(value, bytes.NewReader(nil))
		require.ErrorIs(t, err, ErrUnsupportedContentEncoding, "value %q", value)
	}
}

func TestNewContentDecoder_InvalidHeader(t *testing.T) {
	t.Parallel()
	rawDeflate := compress(t, func(w io.Writer) io.WriteCloser {
		fw, err := flate.NewWriter(w, flate.DefaultCompression)
		require.NoError(t, err)
		return fw
	}, plainBody)
	_, err := NewContentDecoder("gzip", bytes.NewReader([]byte(plainBody)))
	require.ErrorIs(t, err, gzip.ErrHeader)
	_, err = NewContentDecoder("deflate", bytes.NewReader(rawDeflate))
	require.ErrorIs(t, err, zlib.ErrHeader)
}
