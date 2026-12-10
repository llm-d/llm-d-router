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

package handlers

import (
	"net/http"
	"strconv"

	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/llm-d/llm-d-router/pkg/common/envoy"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

// Unusable headers leave classification to the terminal unknown fallback.
func scalingResponseClass(headers *extProcPb.HttpHeaders) (metrics.ScalingRequestClass, bool) {
	code := 0
	for _, header := range headers.GetHeaders().GetHeaders() {
		value := envoy.GetHeaderValue(header)
		switch header.Key {
		case reqcommon.PseudoHeaderStatus, reqcommon.HeaderStatus:
			n, err := strconv.Atoi(value)
			if err != nil || len(value) != 3 || n < 100 || n > 599 || (code != 0 && code != n) {
				return metrics.ScalingRequestUnknown, false
			}
			code = n
		case reqcommon.HeaderContentType:
			if grpcframe.IsContentType(value) {
				return metrics.ScalingRequestUnknown, false
			}
		}
	}
	if code < http.StatusOK || grpcStatusFromHeaders(headers) != "" {
		return metrics.ScalingRequestUnknown, false
	}
	switch code {
	case http.StatusBadRequest, http.StatusNotFound:
		return metrics.ScalingRequestRefused, true
	case http.StatusTooManyRequests, http.StatusServiceUnavailable:
		return metrics.ScalingRequestCapacity, true
	default:
		return metrics.ScalingRequestRetained, true
	}
}
