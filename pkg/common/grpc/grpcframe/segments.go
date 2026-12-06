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
	"io"
	"net/http"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
)

// SetSegmentedBody installs the concatenation of segments as the body of req
// and returns its length. It delegates to request.SetSegmentedBody.
func SetSegmentedBody(req *http.Request, segments [][]byte) int64 {
	return reqcommon.SetSegmentedBody(req, segments)
}

// SegmentsLen returns the total length of segments.
func SegmentsLen(segments [][]byte) int64 {
	return reqcommon.SegmentsLen(segments)
}

// NewSegmentsReader returns a reader over the concatenation of segments. It
// does not copy the segments. Close has no effect.
func NewSegmentsReader(segments [][]byte) io.ReadCloser {
	return reqcommon.NewSegmentsReader(segments)
}
