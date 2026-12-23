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

package proxy

import (
	"net/http"
	"net/textproto"
	"strings"
	"sync"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	"github.com/llm-d/llm-d-router/pkg/epp/util/request"
)

const maxPooledHeaderMapLen = 64

var (
	// canonicalHeaderNames maps known lowercase HTTP/EPP header keys to their
	// textproto.CanonicalMIMEHeaderKey form so hot-path Set/Del avoid per-call
	// canonicalization allocations.
	canonicalHeaderNames map[string]string
	// lowerHeaderNames maps known canonical header keys to their lowercase form
	// so requestHeaders/lowerHeaders avoid per-call strings.ToLower allocations.
	lowerHeaderNames map[string]string

	headerMapPool = sync.Pool{
		New: func() any { return make(map[string]string, 8) },
	}
)

func init() {
	canonicalHeaderNames = make(map[string]string, 96)
	lowerHeaderNames = make(map[string]string, 96)

	add := func(k string) {
		lower := strings.ToLower(k)
		canon := textproto.CanonicalMIMEHeaderKey(lower)
		canonicalHeaderNames[lower] = canon
		lowerHeaderNames[canon] = lower
	}

	for k := range request.InputControlHeaders {
		add(k)
	}
	for k := range request.ScreeningHeaders {
		add(k)
	}
	for k := range request.CallerAuthHeaders {
		add(k)
	}
	for k := range request.OutputInjectionHeaders {
		add(k)
	}
	for k := range request.InternalRoutingHeaders {
		add(k)
	}
	for k := range request.TracePropagationHeaders {
		add(k)
	}

	for _, k := range []string{
		metadata.DestinationEndpointKey,
		reqcommon.HeaderContentType,
		reqcommon.RequestIDHeaderKey,
		reqcommon.TraceparentHeaderKey,
		reqcommon.TrustedCallerAuthHeaderKey,
		grpcframe.HeaderTE,
		grpcframe.HeaderStatus,
		grpcframe.HeaderMessage,
		"accept",
		"accept-encoding",
		"accept-language",
		"authorization",
		"baggage",
		"cache-control",
		"connection",
		"content-encoding",
		"content-length",
		"date",
		"host",
		"keep-alive",
		"origin",
		"pragma",
		"referer",
		"server",
		"tracestate",
		"transfer-encoding",
		"upgrade",
		"user-agent",
		"vary",
		"x-forwarded-for",
		"x-forwarded-host",
		"x-forwarded-proto",
		"x-went-into-resp-headers",
	} {
		add(k)
	}
}

func canonicalHeaderKey(k string) string {
	if canon, ok := canonicalHeaderNames[k]; ok {
		return canon
	}
	return textproto.CanonicalMIMEHeaderKey(k)
}

func lowerHeaderKey(k string) string {
	if lower, ok := lowerHeaderNames[k]; ok {
		return lower
	}
	for i := 0; i < len(k); i++ {
		if k[i] >= 'A' && k[i] <= 'Z' || k[i] >= 0x80 {
			return strings.ToLower(k)
		}
	}
	return k
}

func delHeader(h http.Header, k string) {
	delete(h, canonicalHeaderKey(k))
}

func setHeader(h http.Header, k, v string) {
	h[canonicalHeaderKey(k)] = []string{v}
}

func getHeaderMap() map[string]string {
	return headerMapPool.Get().(map[string]string)
}

func putHeaderMap(m map[string]string) {
	if m == nil || len(m) > maxPooledHeaderMapLen {
		return
	}
	clear(m)
	headerMapPool.Put(m)
}
