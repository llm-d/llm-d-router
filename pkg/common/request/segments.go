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
	"io"
	"net/http"
)

// SetSegmentedBody installs the concatenation of segments as the body of req
// and returns its total length. Multiple non-empty segments are streamed in
// order without joining them, so large slices can be shared across requests.
// When only one segment is non-empty, it wraps that slice in bytes.NewReader so
// HTTP/1.1 keeps headers and body in one write instead of flushing headers
// early. It sets ContentLength and GetBody so the HTTP/2 transport can replay
// the body after a GOAWAY. http.NewRequest sets GetBody only for standard
// readers such as bytes.Reader. Empty segments add nothing.
func SetSegmentedBody(req *http.Request, segments [][]byte) int64 {
	var total int64
	var nonEmpty int
	var single []byte
	for _, s := range segments {
		if len(s) == 0 {
			continue
		}
		total += int64(len(s))
		nonEmpty++
		single = s
	}
	if total == 0 {
		req.Body = http.NoBody
		req.GetBody = func() (io.ReadCloser, error) { return http.NoBody, nil }
		req.ContentLength = 0
		return 0
	}
	if nonEmpty == 1 {
		req.Body = io.NopCloser(bytes.NewReader(single))
		req.GetBody = func() (io.ReadCloser, error) { return io.NopCloser(bytes.NewReader(single)), nil }
		req.ContentLength = total
		return total
	}
	req.Body = NewSegmentsReader(segments)
	req.GetBody = func() (io.ReadCloser, error) { return NewSegmentsReader(segments), nil }
	req.ContentLength = total
	return total
}

// inProcessBodyKey is the context key under which SetInProcessSegmentedBody
// records the identity marker of the body it installs.
type inProcessBodyKey struct{}

// inProcessBody is a single-segment body that SegmentedBody can return without
// copying. id is allocated on its own, so the context can hold the marker
// without keeping the segment reachable.
type inProcessBody struct {
	seg [1][]byte
	r   bytes.Reader
	id  *byte
}

func (b *inProcessBody) Read(p []byte) (int, error) { return b.r.Read(p) }

func (b *inProcessBody) Close() error { return nil }

func (b *inProcessBody) getBody() (io.ReadCloser, error) {
	return io.NopCloser(bytes.NewReader(b.seg[0])), nil
}

// SetInProcessSegmentedBody installs segments as the body of req like
// SetSegmentedBody, for a request served by an in-process RoundTripper. A
// single non-empty segment becomes a reader that SegmentedBody returns without
// copying, and req's context is replaced with a child that records the
// reader's identity marker. net/http does not treat that reader as in-memory,
// so an HTTP/1.1 transport would flush headers before the body; requests sent
// over the network should use SetSegmentedBody.
func SetInProcessSegmentedBody(req *http.Request, segments [][]byte) int64 {
	var single []byte
	for _, s := range segments {
		if len(s) == 0 {
			continue
		}
		if single != nil {
			return SetSegmentedBody(req, segments)
		}
		single = s
	}
	if single == nil {
		return SetSegmentedBody(req, segments)
	}
	b := &inProcessBody{seg: [1][]byte{single}, id: new(byte)}
	b.r.Reset(single)
	req.Body = b
	req.GetBody = b.getBody
	req.ContentLength = int64(len(single))
	*req = *req.WithContext(context.WithValue(req.Context(), inProcessBodyKey{}, b.id))
	return req.ContentLength
}

// SegmentedBody returns the segments backing req.Body when req.Body is the
// unread reader that SetInProcessSegmentedBody installed on req, or an unread
// reader from NewSegmentsReader, and ContentLength still matches it. It returns
// false after the body is read or replaced. The result may contain empty
// segments. Callers must not modify the returned slices.
func SegmentedBody(req *http.Request) ([][]byte, bool) {
	if req == nil {
		return nil, false
	}
	switch r := req.Body.(type) {
	case *segmentsReader:
		if r.idx != 0 || r.off != 0 || req.ContentLength != SegmentsLen(r.segs) {
			return nil, false
		}
		return r.segs, true
	case *inProcessBody:
		n := int64(len(r.seg[0]))
		if int64(r.r.Len()) != n || req.ContentLength != n {
			return nil, false
		}
		if id, _ := req.Context().Value(inProcessBodyKey{}).(*byte); id != r.id {
			return nil, false
		}
		return r.seg[:], true
	}
	return nil, false
}

// SegmentsLen returns the total length of segments.
func SegmentsLen(segments [][]byte) int64 {
	var total int64
	for _, s := range segments {
		total += int64(len(s))
	}
	return total
}

// JoinSegments returns segments concatenated into one byte slice. It returns
// nil when every segment is empty, and returns the single non-empty segment
// without copying.
func JoinSegments(segments [][]byte) []byte {
	var nonEmpty int
	var single []byte
	for _, s := range segments {
		if len(s) == 0 {
			continue
		}
		nonEmpty++
		single = s
	}
	if nonEmpty == 0 {
		return nil
	}
	if nonEmpty == 1 {
		return single
	}
	return bytes.Join(segments, nil)
}

// VisitSegmentedJSONObject is VisitJSONObjectNumbers for an object that
// MarshalRequestBodySegments split. It passes the values in segments of their own
// to fn without scanning or joining them: they were valid JSON when that function
// wrote them. Do not use it for segments from any other source. ok is false when
// such a segment is not the value of a top-level member.
func VisitSegmentedJSONObject(segments [][]byte,
	fn func(key []byte, raw json.RawMessage, plainASCII bool) error) (ok, float64Safe bool, err error) {
	// Scan the small rest of the object with null in place of each split value.
	var rest []byte
	split := make(map[int]json.RawMessage, len(segments)/2)
	for i, segment := range segments {
		if i%2 == 1 {
			split[len(rest)] = segment
			segment = jsonNull
		}
		rest = append(rest, segment...)
	}
	var value json.RawMessage
	found := 0
	atValue := func(_ []byte, i int) (int, bool) {
		value = split[i]
		return i, true
	}
	ok, float64Safe, err = VisitJSONObjectNumbers(rest, atValue, func(key []byte, raw json.RawMessage, plainASCII bool) error {
		if value == nil {
			return fn(key, raw, plainASCII)
		}
		found++
		return fn(key, value[:len(value):len(value)], false)
	})
	return ok && found == len(split), float64Safe, err
}

// NewSegmentsReader returns a reader over the concatenation of segments. It
// does not copy the segments. Close has no effect.
func NewSegmentsReader(segments [][]byte) io.ReadCloser {
	return &segmentsReader{segs: segments}
}

type segmentsReader struct {
	segs [][]byte
	idx  int
	off  int
}

func (r *segmentsReader) Read(p []byte) (int, error) {
	total := 0
	for len(p) > 0 {
		for r.idx < len(r.segs) && r.off >= len(r.segs[r.idx]) {
			r.idx++
			r.off = 0
		}
		if r.idx >= len(r.segs) {
			if total > 0 {
				return total, nil
			}
			return 0, io.EOF
		}
		n := copy(p, r.segs[r.idx][r.off:])
		r.off += n
		total += n
		p = p[n:]
	}
	return total, nil
}

func (r *segmentsReader) Close() error { return nil }
