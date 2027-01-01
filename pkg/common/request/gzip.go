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
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
)

// DefaultMaxGzipRequestBodySize is the default cap for each representation of
// a gzip request body, matching the default request body cap in the coordinator.
const DefaultMaxGzipRequestBodySize = 64 << 20

// ErrUnsupportedContentEncoding reports a content coding other than a single
// gzip or identity coding.
var ErrUnsupportedContentEncoding = errors.New("unsupported Content-Encoding")

// ReadGzipRequestBody reads and verifies a gzip body under independent wire and
// decoded byte limits. A size rejection wraps *http.MaxBytesError. A nil body
// and nil error means no decoding is needed. The caller owns r.Body and any
// changes to the request.
func ReadGzipRequestBody(r *http.Request, wireLimit, decodedLimit int64) ([]byte, error) {
	codings := r.Header.Values(HeaderContentEncoding)
	if len(codings) == 0 {
		return nil, nil
	}
	if len(codings) != 1 {
		return nil, ErrUnsupportedContentEncoding
	}
	coding := strings.Trim(codings[0], " \t")
	if coding == "" || strings.EqualFold(coding, "identity") {
		return nil, nil
	}
	if !strings.EqualFold(coding, "gzip") {
		return nil, ErrUnsupportedContentEncoding
	}

	ctx := r.Context()
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if r.ContentLength > wireLimit {
		return nil, fmt.Errorf("gzip wire body: %w", &http.MaxBytesError{Limit: wireLimit})
	}
	if r.Body == nil {
		return nil, gzip.ErrHeader
	}

	wire := &gzipContextReader{ctx: ctx, reader: http.MaxBytesReader(nil, r.Body, wireLimit)}
	body, err := inflateGzip(ctx, wire, decodedLimit)
	if ctxErr := ctx.Err(); ctxErr != nil {
		return nil, ctxErr
	}
	// The gzip reader can report a format error or EOF before consuming an
	// error buffered alongside wire bytes. A decoded size error still wins
	// over a wire read error.
	var tooLarge *http.MaxBytesError
	if !errors.As(err, &tooLarge) && wire.err != nil && wire.err != io.EOF {
		return nil, fmt.Errorf("gzip wire body: %w", wire.err)
	}
	return body, err
}

func inflateGzip(ctx context.Context, wire io.Reader, limit int64) ([]byte, error) {
	zr, err := gzip.NewReader(wire)
	if err != nil {
		return nil, fmt.Errorf("read gzip header: %w", err)
	}
	defer zr.Close()

	decoded := &gzipContextReader{ctx: ctx, reader: zr}
	body, err := io.ReadAll(http.MaxBytesReader(nil, io.NopCloser(decoded), limit))
	if err != nil {
		return nil, fmt.Errorf("read decoded gzip body: %w", err)
	}
	return body, nil
}

type gzipContextReader struct {
	ctx    context.Context
	reader io.Reader
	err    error
}

func (r *gzipContextReader) Read(p []byte) (int, error) {
	if err := r.ctx.Err(); err != nil {
		return 0, err
	}
	n, err := r.reader.Read(p)
	r.err = err
	return n, err
}
