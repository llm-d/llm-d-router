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
	"bufio"
	"bytes"
	"compress/gzip"
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"strings"
)

// ErrUnsupportedContentEncoding indicates that the body has no supported single coding.
var ErrUnsupportedContentEncoding = errors.New("unsupported content encoding")

// ErrGzipBodyTooLarge indicates that the wire or decoded representation exceeds the cap.
var ErrGzipBodyTooLarge = errors.New("request body too large")

// ErrGzipBodyRead identifies cancellation or a transport read failure.
var ErrGzipBodyRead = errors.New(ReadRequestBodyErrorMessage)

// IsGzipContentEncoding accepts a single gzip, identity, or empty field value.
// An absent, empty, or identity value leaves the body on its original read path.
func IsGzipContentEncoding(values []string) (bool, error) {
	if len(values) == 0 {
		return false, nil
	}
	if len(values) == 1 {
		coding := strings.Trim(values[0], " \t")
		switch {
		case coding == "" || strings.EqualFold(coding, "identity"):
			return false, nil
		case strings.EqualFold(coding, "gzip"):
			return true, nil
		}
	}
	return false, ErrUnsupportedContentEncoding
}

// ReadGzipBody validates a gzip stream and returns its decoded bytes. All
// members share one decoded limit. The wire and decoded reads each allow one
// extra byte to distinguish an exact fit from overflow. The reported size is
// the decoded length on success, the cap plus one on overflow, or the wire
// bytes read on other failures. A negative contentLength means the wire
// length is unknown. maxBytes must be non-negative and below math.MaxInt64.
func ReadGzipBody(ctx context.Context, r io.Reader, contentLength, maxBytes int64) ([]byte, int, error) {
	if err := ctx.Err(); err != nil {
		return nil, 0, fmt.Errorf("%w: %w", ErrGzipBodyRead, err)
	}
	limit := maxBytes + 1
	if contentLength > maxBytes {
		return nil, int(min(limit, math.MaxInt)), ErrGzipBodyTooLarge
	}
	source := &gzipContextReader{ctx: ctx, r: r}
	wire := io.LimitedReader{R: source, N: limit}
	body, err := decodeGzipBody(ctx, &wire, limit)
	// A malformed stream can fail before the wire limit is known. Finish
	// checking that limit without buffering or decoding the remaining bytes.
	if err != nil && source.readErr == nil && ctx.Err() == nil && int64(len(body)) <= maxBytes && wire.N > 0 {
		_, _ = io.Copy(io.Discard, &wire)
	}
	wireSize := int(min(limit-wire.N, math.MaxInt))
	if ctxErr := ctx.Err(); ctxErr != nil {
		return nil, wireSize, fmt.Errorf("%w: %w", ErrGzipBodyRead, ctxErr)
	}
	if int64(len(body)) > maxBytes {
		return nil, len(body), ErrGzipBodyTooLarge
	}
	if wire.N == 0 {
		return nil, wireSize, ErrGzipBodyTooLarge
	}
	if source.readErr != nil {
		return nil, wireSize, fmt.Errorf("%w: %w", ErrGzipBodyRead, source.readErr)
	}
	if err != nil {
		return nil, wireSize, err
	}
	return body, len(body), nil
}

func decodeGzipBody(ctx context.Context, wire io.Reader, limit int64) ([]byte, error) {
	const reservedFlags = 0xe0
	br := bufio.NewReader(wire)
	var z gzip.Reader
	var decoded bytes.Buffer
	budget := io.LimitedReader{R: &gzipContextReader{ctx: ctx, r: &z}, N: limit}
	first := true
	for budget.N > 0 {
		// Read one member at a time: compress/gzip does not reject reserved
		// flags, and a buffered input preserves the next member's header.
		header, err := br.Peek(4)
		if err != nil {
			if err == io.EOF {
				if len(header) > 0 {
					err = io.ErrUnexpectedEOF
				} else if !first {
					break
				}
			}
			return decoded.Bytes(), err
		}
		if header[3]&reservedFlags != 0 {
			return decoded.Bytes(), gzip.ErrHeader
		}
		if err := z.Reset(br); err != nil {
			return decoded.Bytes(), err
		}
		if first {
			defer z.Close()
			first = false
		}
		z.Multistream(false)
		if _, err := decoded.ReadFrom(&budget); err != nil {
			return decoded.Bytes(), err
		}
	}
	return decoded.Bytes(), nil
}

type gzipContextReader struct {
	ctx     context.Context
	r       io.Reader
	readErr error
}

func (r *gzipContextReader) Read(p []byte) (int, error) {
	if err := r.ctx.Err(); err != nil {
		return 0, err
	}
	n, err := r.r.Read(p)
	if err != nil && err != io.EOF {
		r.readErr = err
	}
	return n, err
}
