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
	"compress/gzip"
	"compress/zlib"
	"errors"
	"io"
	"strings"
)

// SupportedContentCodings lists the codings NewContentDecoder decodes, in the
// form of an Accept-Encoding value.
const SupportedContentCodings = "gzip, deflate"

// ErrUnsupportedContentEncoding reports a Content-Encoding value that
// NewContentDecoder does not decode.
var ErrUnsupportedContentEncoding = errors.New("unsupported Content-Encoding")

// IsIdentityContentEncoding reports whether a Content-Encoding value leaves the
// body as it is.
func IsIdentityContentEncoding(value string) bool {
	value = strings.TrimSpace(value)
	return value == "" || strings.EqualFold(value, "identity")
}

// NewContentDecoder returns a reader of the decoded form of r for a
// Content-Encoding value that names one coding. The decoded length is not
// bounded, so the caller must limit what it reads. The value "deflate" selects
// the zlib format, as RFC 9110 defines it.
func NewContentDecoder(value string, r io.Reader) (io.Reader, error) {
	switch strings.ToLower(strings.TrimSpace(value)) {
	case "gzip":
		return gzip.NewReader(r)
	case "deflate":
		return zlib.NewReader(r)
	default:
		return nil, ErrUnsupportedContentEncoding
	}
}
