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

package engine

import (
	"maps"
	"strings"

	"go.opentelemetry.io/otel/trace"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
)

// CorrelationHeaders returns the values that tie a reply back to the EPP's logs
// and traces: the resolved request ID, and the request span's W3C trace context.
// Either is empty when its option is off, and the trace context is also empty
// before the request span starts and when tracing is disabled.
//
// The ID is the one error bodies quote, so a client-supplied x-request-id that
// fails reqcommon.ValidRequestID is replaced by the EPP's own. The logs record both.
func (s *Session) CorrelationHeaders() (requestID, traceparent string) {
	if s.deps.RequestIDResponseHeader {
		requestID = s.RequestID()
	}
	if s.deps.TraceparentResponseHeader && s.span != nil {
		traceparent = formatTraceparent(s.span.SpanContext())
	}
	return requestID, traceparent
}

// withCorrelationHeaders returns a reply's headers carrying the correlation
// headers. The input map is cloned rather than written to, since a responder
// plugin may reuse the map it returned.
func (s *Session) withCorrelationHeaders(headers map[string]string) map[string]string {
	requestID, traceparent := s.CorrelationHeaders()
	if requestID == "" && traceparent == "" {
		return headers
	}
	merged := maps.Clone(headers)
	if merged == nil {
		merged = make(map[string]string, 2)
	}
	setCorrelationHeaders(merged, requestID, traceparent)
	return merged
}

// setCorrelationHeaders writes the correlation values into set under the keys a
// client reads them from. A value already there under another spelling of the
// same key is dropped, so the client receives one of each: a model server sets
// its own x-request-id, and a responder plugin owns the headers it returns.
func setCorrelationHeaders(set map[string]string, requestID, traceparent string) {
	for key := range set {
		if (requestID != "" && strings.EqualFold(key, reqcommon.RequestIDHeaderKey)) ||
			(traceparent != "" && strings.EqualFold(key, reqcommon.TraceparentHeaderKey)) {
			delete(set, key)
		}
	}
	if requestID != "" {
		set[reqcommon.RequestIDHeaderKey] = requestID
	}
	if traceparent != "" {
		set[reqcommon.TraceparentHeaderKey] = traceparent
	}
}

// formatTraceparent renders a span context as a W3C traceparent, or an empty
// string when the span context is not valid. The propagator is not used: it also
// serializes tracestate and baggage, which can hold internal values that do not
// belong in a client response. "00" is the trace context version, and the flag
// mask is the one the W3C propagator writes.
func formatTraceparent(sc trace.SpanContext) string {
	if !sc.IsValid() {
		return ""
	}
	flags := sc.TraceFlags() & (trace.FlagsSampled | trace.FlagsRandom)
	return "00-" + sc.TraceID().String() + "-" + sc.SpanID().String() + "-" + flags.String()
}
