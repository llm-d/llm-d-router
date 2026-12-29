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

package retryavoidance

import (
	"cmp"
	"context"
	"fmt"
	"net"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/go-logr/logr"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	k8stypes "k8s.io/apimachinery/pkg/types"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/log"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	sessionutil "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/util/sessionaffinity"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
)

const (
	requestIDConfig = `{"sources":[{"header":"x-request-id"}]}`

	// traceparent is a valid W3C traceparent header; its trace ID is traceIDA.
	traceparent = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"
	traceIDA    = "0af7651916cd43dd8448eb211c80319c"
	// retryOfTraceparent is a later attempt of the same trace: a new span ID.
	retryOfTraceparent = "00-0af7651916cd43dd8448eb211c80319c-53995c3f42cd8ad8-01"
)

var (
	podA = endpointAt("a", "10.0.0.1")
	podB = endpointAt("b", "10.0.0.2")
	podC = endpointAt("c", "10.0.0.3")
)

func endpointAt(name, address string) *fwkdl.EndpointMetadata {
	return &fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: name, Namespace: "default"}, Address: address, Port: "8000"}
}

func candidates(mds ...*fwkdl.EndpointMetadata) []fwksched.Endpoint {
	out := make([]fwksched.Endpoint, len(mds))
	for i, md := range mds {
		out[i] = fwksched.NewEndpoint(md, fwkdl.NewMetrics(), fwkdl.NewAttributes())
	}
	return out
}

// picked returns the scheduling result of a request the EPP sent to the given
// endpoints, first one first.
func picked(mds ...*fwkdl.EndpointMetadata) *fwksched.SchedulingResult {
	return &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults:     map[string]*fwksched.ProfileRunResult{"default": {TargetEndpoints: candidates(mds...)}},
	}
}

func names(endpoints []fwksched.Endpoint) []string {
	out := make([]string, 0, len(endpoints))
	for _, ep := range endpoints {
		out = append(out, ep.GetMetadata().ID.Name)
	}
	return out
}

func hostPort(md *fwkdl.EndpointMetadata) string {
	return net.JoinHostPort(md.GetIPAddress(), md.GetPort())
}

func servedBy(md *fwkdl.EndpointMetadata) map[string]any {
	return map[string]any{metadata.DestinationEndpointNamespace: map[string]any{
		metadata.DestinationEndpointServedKey: hostPort(md),
	}}
}

// withKey returns a request attempt: requestID is the EPP's own ID, new for
// every attempt; key is the x-request-id the client repeats on every attempt.
func withKey(requestID, key string) *fwksched.InferenceRequest {
	return &fwksched.InferenceRequest{RequestID: requestID, Headers: map[string]string{reqcommon.RequestIDHeaderKey: key}}
}

func metav1Duration(d time.Duration) metav1.Duration { return metav1.Duration{Duration: d} }

func newTestFilter(t testing.TB, params parameters) *RetryAvoidanceFilter {
	t.Helper()
	resetMetrics()
	t.Cleanup(resetMetrics)
	if params.Sources == nil {
		params.Sources = []keySource{{SessionIDSource: sessionutil.SessionIDSource{Header: reqcommon.RequestIDHeaderKey}}}
	}
	f, err := NewRetryAvoidanceFilter("retry", params)
	require.NoError(t, err)
	return f
}

// respondedOn sends the attempt to target and completes it with status.
func respondedOn(f *RetryAvoidanceFilter, request *fwksched.InferenceRequest, target *fwkdl.EndpointMetadata, status string) {
	request.SchedulingResult = picked(target)
	f.ResponseBody(context.Background(), request, &fwkrh.Response{RequestID: request.RequestID, EndOfStream: true,
		Headers:          map[string]string{reqcommon.PseudoHeaderStatus: status},
		TerminationCause: fwkrh.TerminationCauseNatural}, target)
}

func filterFor(f *RetryAvoidanceFilter, request *fwksched.InferenceRequest, mds ...*fwkdl.EndpointMetadata) []string {
	return names(f.Filter(context.Background(), request, candidates(mds...)))
}

func TestRetryAvoidsEndpointOfFailedAttempt(t *testing.T) {
	f := newTestFilter(t, parameters{RecordDisconnects: true})
	first := withKey("epp-1", "req-1")
	first.SchedulingResult = picked(podA)
	f.ResponseBody(t.Context(), first, &fwkrh.Response{EndOfStream: true, TerminationCause: fwkrh.TerminationCauseClientDisconnect}, podA)

	assert.Equal(t, []string{"b", "c"}, filterFor(f, withKey("epp-2", "req-1"), podA, podB, podC))
	assert.Equal(t, []string{"a", "b", "c"}, filterFor(f, withKey("epp-3", "req-2"), podA, podB, podC), "another request is not affected")
	assert.Equal(t, 1.0, testutil.ToFloat64(failures.WithLabelValues("retry", reasonDisconnect)))
	assert.Equal(t, 1.0, testutil.ToFloat64(exclusions.WithLabelValues("retry")))
}

func TestAttemptOutcomes(t *testing.T) {
	disconnects := parameters{RecordDisconnects: true}
	tests := []struct {
		name     string
		params   parameters
		status   string // response status, or "" for no response headers
		body     bool   // a response body chunk arrived before the end
		cause    fwkrh.TerminationCause
		opaque   bool
		excluded bool
	}{
		{name: "disconnect_by_default", cause: fwkrh.TerminationCauseClientDisconnect},
		{name: "disconnect_before_any_body", params: disconnects, cause: fwkrh.TerminationCauseClientDisconnect, excluded: true},
		{name: "disconnect_after_streaming_headers", params: disconnects, status: "200", cause: fwkrh.TerminationCauseClientDisconnect, excluded: true},
		{name: "error_before_any_body", params: disconnects, cause: fwkrh.TerminationCauseError},
		{name: "opaque_disconnect_after_body", params: disconnects, status: "200", cause: fwkrh.TerminationCauseClientDisconnect, body: true, opaque: true},
		{name: "disconnect_after_400", params: disconnects, status: "400", cause: fwkrh.TerminationCauseClientDisconnect},
		{name: "disconnect_after_excluded_503", params: parameters{FailureCodes: []int{502}, RecordDisconnects: true}, status: "503",
			cause: fwkrh.TerminationCauseClientDisconnect},
		{name: "disconnect_after_body", params: disconnects, status: "200", body: true, cause: fwkrh.TerminationCauseClientDisconnect},
		{name: "evicted_by_epp", params: disconnects, cause: fwkrh.TerminationCauseEvicted},
		{name: "not_observed", params: disconnects, cause: fwkrh.TerminationCauseNotObserved},
		{name: "success", status: "200", body: true, cause: fwkrh.TerminationCauseNatural},
		{name: "status_502", status: "502", cause: fwkrh.TerminationCauseNatural, excluded: true},
		{name: "status_503", status: "503", body: true, cause: fwkrh.TerminationCauseNatural, excluded: true},
		{name: "status_504", status: "504", cause: fwkrh.TerminationCauseNatural, excluded: true},
		{name: "status_429", status: "429", body: true, cause: fwkrh.TerminationCauseNatural},
		{name: "status_500", status: "500", body: true, cause: fwkrh.TerminationCauseNatural},
		{name: "configured_429", params: parameters{FailureCodes: []int{429}}, status: "429", cause: fwkrh.TerminationCauseNatural, excluded: true},
		{name: "configured_500", params: parameters{FailureCodes: []int{500}}, status: "500", cause: fwkrh.TerminationCauseNatural, excluded: true},
		{name: "status_400", status: "400", body: true, cause: fwkrh.TerminationCauseNatural},
		{name: "custom_codes_exclude_default", params: parameters{FailureCodes: []int{502}}, status: "503", body: true,
			cause: fwkrh.TerminationCauseNatural},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			f := newTestFilter(t, tt.params)
			first := withKey("epp-1", "req-1")
			first.SchedulingResult = picked(podA)
			end := &fwkrh.Response{RequestID: first.RequestID, EndOfStream: true, TerminationCause: tt.cause}
			if tt.status != "" {
				end.Headers = map[string]string{reqcommon.PseudoHeaderStatus: tt.status}
			}
			if tt.body && !tt.opaque {
				f.ResponseBody(t.Context(), first, &fwkrh.Response{RequestID: first.RequestID, Headers: end.Headers}, podA)
				assert.Empty(t, f.failures.excluded("req-1"))
			}
			if tt.body {
				end.FirstTokenTimestamp = time.Now()
			}
			f.ResponseBody(t.Context(), first, end, podA)

			want := []string{"a", "b"}
			if tt.excluded {
				want = []string{"b"}
			}
			assert.Equal(t, want, filterFor(f, withKey("epp-2", "req-1"), podA, podB))
		})
	}
}

func TestStreamErrorAtEndOfStream(t *testing.T) {
	f := newTestFilter(t, parameters{})
	first := withKey("epp-1", "req-1")
	first.SchedulingResult = picked(podA)
	response := &fwkrh.Response{
		RequestID: first.RequestID,
		Headers: map[string]string{
			reqcommon.HeaderContentType:  reqcommon.MediaTypeEventStream,
			reqcommon.PseudoHeaderStatus: "200",
		},
	}
	f.ResponseBody(t.Context(), first, response, podA)
	assert.Empty(t, f.failures.excluded("req-1"))

	// The director exposes the error event's status only on the final callback.
	response.Headers[reqcommon.PseudoHeaderStatus] = "503"
	response.FirstTokenTimestamp = time.Now()
	response.EndOfStream = true
	response.TerminationCause = fwkrh.TerminationCauseNatural
	f.ResponseBody(t.Context(), first, response, podA)
	assert.Equal(t, []string{"b"}, filterFor(f, withKey("epp-2", "req-1"), podA, podB))
}

func TestGRPCStatusAtEndOfStream(t *testing.T) {
	ctx := context.Background()
	grpcHeaders := func(status string) map[string]string {
		headers := map[string]string{reqcommon.PseudoHeaderStatus: "200", reqcommon.HeaderContentType: grpcframe.MediaType}
		if status != "" {
			headers[grpcframe.HeaderStatus] = status
		}
		return headers
	}
	tests := []struct {
		name     string
		status   string
		excluded bool
	}{
		{name: "unavailable", status: "14", excluded: true},
		{name: "ok", status: grpcframe.StatusOK},
		{name: "no_status", status: ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			f := newTestFilter(t, parameters{})
			first := withKey("epp-1", "req-1")
			first.SchedulingResult = picked(podA)
			f.ResponseBody(ctx, first, &fwkrh.Response{RequestID: "epp-1"}, podA)
			f.ResponseBody(ctx, first, &fwkrh.Response{RequestID: "epp-1", Headers: grpcHeaders(tt.status), EndOfStream: true,
				TerminationCause: fwkrh.TerminationCauseNatural}, podA)

			want := []string{"a", "b"}
			if tt.excluded {
				want = []string{"b"}
			}
			assert.Equal(t, want, filterFor(f, withKey("epp-2", "req-1"), podA, podB))
		})
	}
}

func TestKeySources(t *testing.T) {
	attribute := fwkplugin.NewDataKey("agent-identity", "")
	tests := []struct {
		name    string
		sources []keySource
		first   map[string]string
		retry   map[string]string
		attr    string
		avoided bool
	}{
		{name: "stable_x_request_id", first: map[string]string{reqcommon.RequestIDHeaderKey: "r1"}, retry: map[string]string{reqcommon.RequestIDHeaderKey: "r1"}, avoided: true},
		{name: "different_x_request_id", first: map[string]string{reqcommon.RequestIDHeaderKey: "r1"}, retry: map[string]string{reqcommon.RequestIDHeaderKey: "r2"}},
		{name: "no_key", first: map[string]string{}, retry: map[string]string{}},
		{name: "custom_header_case_insensitive", sources: []keySource{{SessionIDSource: sessionutil.SessionIDSource{Header: "X-Call-ID"}}},
			first: map[string]string{"x-call-id": "call-7"}, retry: map[string]string{"x-call-id": "call-7"}, avoided: true},
		{name: "trace_id_across_span_ids", sources: []keySource{{TraceID: true}},
			first: map[string]string{"traceparent": traceparent}, retry: map[string]string{"traceparent": retryOfTraceparent}, avoided: true},
		{name: "invalid_traceparent_is_no_key", sources: []keySource{{TraceID: true}},
			first: map[string]string{"traceparent": "00-00000000000000000000000000000000-b7ad6b7169203331-01"},
			retry: map[string]string{"traceparent": "00-00000000000000000000000000000000-b7ad6b7169203331-01"}},
		{name: "falls_back_to_later_source", sources: []keySource{{TraceID: true}, {SessionIDSource: sessionutil.SessionIDSource{Header: reqcommon.RequestIDHeaderKey}}},
			first: map[string]string{reqcommon.RequestIDHeaderKey: "r1"}, retry: map[string]string{reqcommon.RequestIDHeaderKey: "r1"}, avoided: true},
		{name: "first_source_wins_same_trace", sources: []keySource{{TraceID: true}, {SessionIDSource: sessionutil.SessionIDSource{Header: reqcommon.RequestIDHeaderKey}}},
			first: map[string]string{"traceparent": traceparent, reqcommon.RequestIDHeaderKey: "r1"},
			retry: map[string]string{"traceparent": retryOfTraceparent, reqcommon.RequestIDHeaderKey: "r2"}, avoided: true},
		{name: "first_source_wins_other_trace", sources: []keySource{{TraceID: true}, {SessionIDSource: sessionutil.SessionIDSource{Header: reqcommon.RequestIDHeaderKey}}},
			first: map[string]string{"traceparent": traceparent, reqcommon.RequestIDHeaderKey: "r1"},
			retry: map[string]string{"traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-53995c3f42cd8ad8-01", reqcommon.RequestIDHeaderKey: "r1"}},
		{name: "request_attribute", sources: []keySource{{SessionIDSource: sessionutil.SessionIDSource{Attribute: "agent-identity"}}},
			first: map[string]string{}, retry: map[string]string{}, attr: "agent-1", avoided: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			f := newTestFilter(t, parameters{Sources: tt.sources})
			first := &fwksched.InferenceRequest{RequestID: "epp-1", Headers: tt.first}
			retry := &fwksched.InferenceRequest{RequestID: "epp-2", Headers: tt.retry}
			if tt.attr != "" {
				first.PutAttribute(attribute, tt.attr)
				retry.PutAttribute(attribute, tt.attr)
			}
			respondedOn(f, first, podA, "503")

			want := []string{"a", "b"}
			if tt.avoided {
				want = []string{"b"}
			}
			assert.Equal(t, want, filterFor(f, retry, podA, podB))
		})
	}
}

func TestTraceID(t *testing.T) {
	assert.Equal(t, traceIDA, traceID(map[string]string{"traceparent": traceparent}))
	assert.Empty(t, traceID(map[string]string{"traceparent": "not-a-traceparent"}))
	assert.Empty(t, traceID(nil))
}

func TestResponseStatus(t *testing.T) {
	tests := []struct {
		name string
		raw  string
		code int
		ok   bool
	}{
		{name: "valid", raw: "503", code: 503, ok: true},
		{name: "not_a_number", raw: "abc"},
		{name: "below_range", raw: "99"},
		{name: "above_range", raw: "600"},
		{name: "beyond_int32", raw: "9999999999"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			code, ok := responseStatus(map[string]string{reqcommon.PseudoHeaderStatus: tt.raw})
			assert.Equal(t, tt.ok, ok)
			assert.Equal(t, tt.code, code)
		})
	}
}

func TestFailureChargedToServedEndpoint(t *testing.T) {
	ctx := context.Background()
	f := newTestFilter(t, parameters{})
	first := withKey("epp-1", "req-1")
	first.SchedulingResult = picked(podA, podB)
	f.ResponseBody(ctx, first, &fwkrh.Response{RequestID: "epp-1", EndOfStream: true,
		Headers: map[string]string{reqcommon.PseudoHeaderStatus: "503"}, ReqMetadata: servedBy(podB)}, podA)

	assert.Equal(t, []string{"a", "c"}, filterFor(f, withKey("epp-2", "req-1"), podA, podB, podC))
}

func TestFailureNotChargedWhenServerUnknown(t *testing.T) {
	ctx := context.Background()
	f := newTestFilter(t, parameters{})
	first := withKey("epp-1", "req-1")
	first.SchedulingResult = picked(podA)
	f.ResponseBody(ctx, first, &fwkrh.Response{RequestID: "epp-1", EndOfStream: true,
		Headers: map[string]string{reqcommon.PseudoHeaderStatus: "503"}, ReqMetadata: servedBy(podC)}, podA)

	assert.Equal(t, []string{"a", "c"}, filterFor(f, withKey("epp-2", "req-1"), podA, podC))
	assert.Zero(t, testutil.ToFloat64(failures.WithLabelValues("retry", reasonStatus)))
}

func TestSharedAddressIdentifiesNoEndpoint(t *testing.T) {
	ctx := context.Background()
	f := newTestFilter(t, parameters{})
	rank0 := endpointAt("pod-rank-0", "10.0.0.9")
	rank1 := endpointAt("pod-rank-1", "10.0.0.9")
	first := withKey("epp-1", "req-1")
	first.SchedulingResult = picked(rank0, rank1)
	f.ResponseBody(ctx, first, &fwkrh.Response{RequestID: "epp-1", EndOfStream: true,
		Headers: map[string]string{reqcommon.PseudoHeaderStatus: "503"}, ReqMetadata: servedBy(rank1)}, rank0)

	assert.Equal(t, []string{"pod-rank-0", "pod-rank-1"}, filterFor(f, withKey("epp-2", "req-1"), rank0, rank1))
}

func TestFailureRecordedOnce(t *testing.T) {
	ctx := context.Background()
	f := newTestFilter(t, parameters{})
	first := withKey("epp-1", "req-1")
	first.SchedulingResult = picked(podA)
	// A proxy answers 503 and the trailers carry UNAVAILABLE: two failure signals for one attempt.
	headers := map[string]string{reqcommon.PseudoHeaderStatus: "503", reqcommon.HeaderContentType: grpcframe.MediaType}
	f.ResponseBody(ctx, first, &fwkrh.Response{RequestID: "epp-1", Headers: headers}, podA)
	assert.Zero(t, testutil.ToFloat64(failures.WithLabelValues("retry", reasonStatus)))
	trailers := map[string]string{reqcommon.PseudoHeaderStatus: "503", reqcommon.HeaderContentType: grpcframe.MediaType, grpcframe.HeaderStatus: "14"}
	f.ResponseBody(ctx, first, &fwkrh.Response{RequestID: "epp-1", Headers: trailers, EndOfStream: true,
		TerminationCause: fwkrh.TerminationCauseNatural}, podA)

	assert.Equal(t, 1.0, testutil.ToFloat64(failures.WithLabelValues("retry", reasonStatus)))
}

func TestFailOpenWhenEveryCandidateFailed(t *testing.T) {
	f := newTestFilter(t, parameters{})
	respondedOn(f, withKey("epp-1", "req-1"), podA, "503")
	respondedOn(f, withKey("epp-2", "req-1"), podB, "503")

	assert.Equal(t, []string{"a", "b"}, filterFor(f, withKey("epp-3", "req-1"), podA, podB))
	assert.Equal(t, 1.0, testutil.ToFloat64(failOpens.WithLabelValues("retry")))
}

func TestStopsExcludingAfterMaxExcludedEndpoints(t *testing.T) {
	f := newTestFilter(t, parameters{})
	respondedOn(f, withKey("epp-1", "req-1"), podA, "503")
	respondedOn(f, withKey("epp-2", "req-1"), podB, "503")
	assert.Equal(t, []string{"c"}, filterFor(f, withKey("epp-3", "req-1"), podA, podB, podC))

	// A failure on a third endpoint exhausts the key, which stops excluding until it expires.
	respondedOn(f, withKey("epp-4", "req-1"), podC, "503")
	podD := endpointAt("d", "10.0.0.4")
	assert.Equal(t, []string{"a", "b", "c", "d"}, filterFor(f, withKey("epp-5", "req-1"), podA, podB, podC, podD))
	assert.Equal(t, 1.0, testutil.ToFloat64(exhaustions.WithLabelValues("retry")))
}

func TestRejectsRequestAfterInternalErrorsOnTwoEndpoints(t *testing.T) {
	f := newTestFilter(t, parameters{RejectAfterInternalErrors: 2})
	respondedOn(f, withKey("epp-1", "req-1"), podA, "500")
	require.NoError(t, f.Admit(t.Context(), withKey("epp-2", "req-1"), nil))
	assert.Equal(t, []string{"b", "c"}, filterFor(f, withKey("epp-2", "req-1"), podA, podB, podC))

	respondedOn(f, withKey("epp-2", "req-1"), podB, "500")
	var denial errcommon.Error
	require.ErrorAs(t, f.Admit(t.Context(), withKey("epp-3", "req-1"), nil), &denial)
	assert.Equal(t, errcommon.BadRequest, denial.Code)
	assert.Equal(t, string(errcommon.RequestDroppedReasonFailedAttempts), denial.Headers[errcommon.RequestDroppedReasonHeaderKey])
	assert.Equal(t, 1.0, testutil.ToFloat64(rejections.WithLabelValues("retry")))
	require.NoError(t, f.Admit(t.Context(), withKey("epp-4", "req-2"), nil), "another request is not affected")
	require.NoError(t, f.Admit(t.Context(), &fwksched.InferenceRequest{RequestID: "epp-5"}, nil), "a request without a key is not affected")
	require.NoError(t, f.Admit(t.Context(), nil, nil))
}

func TestAttemptsCountedTowardRejection(t *testing.T) {
	grpcStatus := func(status string) map[string]string {
		return map[string]string{reqcommon.PseudoHeaderStatus: "200", reqcommon.HeaderContentType: grpcframe.MediaType, grpcframe.HeaderStatus: status}
	}
	httpStatus := func(status string) map[string]string {
		return map[string]string{reqcommon.PseudoHeaderStatus: status}
	}
	tests := []struct {
		name     string
		params   parameters
		first    map[string]string
		second   map[string]string
		secondOn *fwkdl.EndpointMetadata
		rejected bool
	}{
		{name: "internal_errors_on_two_endpoints", params: parameters{RejectAfterInternalErrors: 2},
			first: httpStatus("500"), second: httpStatus("500"), secondOn: podB, rejected: true},
		{name: "grpc_internal_on_two_endpoints", params: parameters{RejectAfterInternalErrors: 2},
			first: grpcStatus("13"), second: grpcStatus("13"), secondOn: podB, rejected: true},
		{name: "internal_errors_on_one_endpoint", params: parameters{RejectAfterInternalErrors: 2},
			first: httpStatus("500"), second: httpStatus("500"), secondOn: podA},
		{name: "internal_error_then_unreachable_endpoint", params: parameters{RejectAfterInternalErrors: 2},
			first: httpStatus("500"), second: httpStatus("503"), secondOn: podB},
		{name: "unreachable_endpoints", params: parameters{RejectAfterInternalErrors: 2},
			first: httpStatus("503"), second: httpStatus("503"), secondOn: podB},
		{name: "one_endpoint_below_limit_of_three", params: parameters{RejectAfterInternalErrors: 3},
			first: httpStatus("500"), second: httpStatus("500"), secondOn: podB},
		{name: "not_configured", params: parameters{FailureCodes: []int{500}},
			first: httpStatus("500"), second: httpStatus("500"), secondOn: podB},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			f := newTestFilter(t, tt.params)
			first := withKey("epp-1", "req-1")
			first.SchedulingResult = picked(podA)
			f.ResponseBody(t.Context(), first, &fwkrh.Response{EndOfStream: true, Headers: tt.first,
				TerminationCause: fwkrh.TerminationCauseNatural}, podA)
			second := withKey("epp-2", "req-1")
			second.SchedulingResult = picked(tt.secondOn)
			f.ResponseBody(t.Context(), second, &fwkrh.Response{EndOfStream: true, Headers: tt.second,
				TerminationCause: fwkrh.TerminationCauseNatural}, tt.secondOn)

			err := f.Admit(t.Context(), withKey("epp-3", "req-1"), nil)
			assert.Equal(t, tt.rejected, err != nil)
		})
	}
}

func TestRejectsAfterOneInternalError(t *testing.T) {
	f := newTestFilter(t, parameters{RejectAfterInternalErrors: 1})
	respondedOn(f, withKey("epp-1", "req-1"), podA, "500")
	require.Error(t, f.Admit(t.Context(), withKey("epp-2", "req-1"), nil))
}

func TestRejectionExpiresAfterTTL(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		resetMetrics()
		t.Cleanup(resetMetrics)
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		handle := fwkplugin.NewEppHandle(ctx, func() []k8stypes.NamespacedName { return []k8stypes.NamespacedName{podA.ID, podB.ID} },
			fwkplugin.WithMetricsRecorder(prometheus.NewRegistry()))
		plugin, err := Factory("retry", fwkplugin.StrictDecoder([]byte(`{"sources":[{"header":"x-request-id"}],"rejectAfterInternalErrors":2}`)), handle)
		require.NoError(t, err)
		f := plugin.(*RetryAvoidanceFilter)
		respondedOn(f, withKey("epp-1", "req-1"), podA, "500")
		respondedOn(f, withKey("epp-2", "req-1"), podB, "500")

		time.Sleep(defaultTTL - time.Second)
		require.Error(t, f.Admit(t.Context(), withKey("epp-3", "req-1"), nil))
		time.Sleep(2 * time.Second)
		require.NoError(t, f.Admit(t.Context(), withKey("epp-4", "req-1"), nil))

		time.Sleep(pruneInterval)
		synctest.Wait()
		assert.False(t, f.internalErrors.hasEntries(), "the prune loop frees the expired record")
		cancel()
	})
}

func TestRecreatedEndpointIsNotExcluded(t *testing.T) {
	f := newTestFilter(t, parameters{})
	respondedOn(f, withKey("epp-1", "req-1"), podA, "503")
	restarted := endpointAt("a", "10.0.0.7")

	assert.Equal(t, []string{"a", "b"}, filterFor(f, withKey("epp-2", "req-1"), restarted, podB))
}

func TestDisaggregatedFailureChargedToFailedStage(t *testing.T) {
	without504 := []int{502, 503}
	tests := []struct {
		name         string
		stage        string // x-llm-d-failed-stage on the decode endpoint's response; "" sends none
		status       string // "" is 503
		failureCodes []int
		want         []string
	}{
		{name: "prefill_stage_charges_prefill_endpoint", stage: routing.StagePrefill, want: []string{"a"}},
		{name: "decode_stage_charges_decode_endpoint", stage: routing.StageDecode, want: []string{"b"}},
		{name: "none_charges_decode_endpoint", stage: routing.StageNone, want: []string{"b"}},
		{name: "none_prefilled_charges_decode_endpoint", stage: routing.StageNonePrefilled, want: []string{"b"}},
		{name: "encode_stage_charges_no_endpoint", stage: routing.StageEncode, want: []string{"a", "b"}},
		{name: "unattributed_stage_charges_no_endpoint", stage: routing.StageUnattributed, want: []string{"a", "b"}},
		{name: "no_stage_marker_charges_no_endpoint", want: []string{"a", "b"}},
		{name: "prefill_timeout_outside_failure_codes", stage: routing.StagePrefill, status: "504", failureCodes: without504, want: []string{"a"}},
		{name: "decode_timeout_outside_failure_codes", stage: routing.StageDecode, status: "504", failureCodes: without504, want: []string{"b"}},
		{name: "unattributed_504_outside_failure_codes", stage: routing.StageNone, status: "504", failureCodes: without504, want: []string{"a", "b"}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			f := newTestFilter(t, parameters{FailureCodes: tc.failureCodes})
			first := withKey("epp-1", "req-1")
			first.Headers[routing.PrefillEndpointHeader] = hostPort(podB)
			result := picked(podA)
			result.ProfileResults["prefill"] = &fwksched.ProfileRunResult{TargetEndpoints: candidates(podB)}
			first.SchedulingResult = result
			headers := map[string]string{reqcommon.PseudoHeaderStatus: cmp.Or(tc.status, "503")}
			if tc.stage != "" {
				headers[routing.FailedStageHeader] = tc.stage
			}
			f.ResponseBody(t.Context(), first, &fwkrh.Response{RequestID: "epp-1", EndOfStream: true, Headers: headers}, podA)

			assert.Equal(t, tc.want, filterFor(f, withKey("epp-2", "req-1"), podA, podB))
		})
	}
}

func TestDisaggregatedPrefillOnSharedAddressChargesNoEndpoint(t *testing.T) {
	f := newTestFilter(t, parameters{})
	rank0, rank1 := endpointAt("p0", "10.0.0.2"), endpointAt("p1", "10.0.0.2")
	rank1.RankIndex = 1
	first := withKey("epp-1", "req-1")
	first.Headers[routing.PrefillEndpointHeader] = hostPort(rank0)
	result := picked(podA)
	result.ProfileResults["prefill"] = &fwksched.ProfileRunResult{TargetEndpoints: candidates(rank0, rank1)}
	first.SchedulingResult = result
	f.ResponseBody(t.Context(), first, &fwkrh.Response{RequestID: "epp-1", EndOfStream: true,
		Headers: map[string]string{reqcommon.PseudoHeaderStatus: "503", routing.FailedStageHeader: routing.StagePrefill}}, podA)

	assert.Equal(t, []string{"p0", "p1"}, filterFor(f, withKey("epp-2", "req-1"), rank0, rank1))
}

func TestPruneDropsEndpointsThatLeftThePool(t *testing.T) {
	f := newTestFilter(t, parameters{})
	assert.False(t, f.failures.hasEntries())
	respondedOn(f, withKey("epp-1", "req-1"), podA, "503")
	respondedOn(f, withKey("epp-2", "req-1"), podB, "503")

	f.failures.prune([]fwkdl.ID{podA.ID, podB.ID})
	assert.Equal(t, []string{"c"}, filterFor(f, withKey("retry", "req-1"), podA, podB, podC))
	f.failures.prune([]fwkdl.ID{podB.ID, podC.ID})
	assert.Equal(t, []string{"a", "c"}, filterFor(f, withKey("epp-3", "req-1"), podA, podB, podC))

	f.failures.prune([]fwkdl.ID{podC.ID})
	assert.Nil(t, f.failures.excluded("req-1"))
	assert.False(t, f.failures.hasEntries())
}

func TestFailuresExpireAfterTTL(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		f := newTestFilter(t, parameters{TTL: ptr.To(metav1Duration(time.Minute))})
		respondedOn(f, withKey("epp-1", "req-1"), podA, "503")

		time.Sleep(59 * time.Second)
		assert.Equal(t, []string{"b"}, filterFor(f, withKey("epp-2", "req-1"), podA, podB))
		time.Sleep(2 * time.Second)
		assert.Equal(t, []string{"a", "b"}, filterFor(f, withKey("epp-3", "req-1"), podA, podB))
		f.failures.pruneExpired()
		assert.False(t, f.failures.hasEntries())
		respondedOn(f, withKey("epp-4", "req-1"), podB, "503")
		assert.Equal(t, []string{"a"}, filterFor(f, withKey("epp-5", "req-1"), podA, podB))
	})
}

func TestLeastRecentlyUsedKeyDroppedWhenFull(t *testing.T) {
	f := newTestFilter(t, parameters{MaxKeys: ptr.To(1)})
	respondedOn(f, withKey("epp-1", "req-1"), podA, "503")
	respondedOn(f, withKey("epp-2", "req-2"), podA, "503")

	assert.Equal(t, []string{"a", "b"}, filterFor(f, withKey("epp-3", "req-1"), podA, podB))
	assert.Equal(t, []string{"b"}, filterFor(f, withKey("epp-4", "req-2"), podA, podB))
}

func TestFactory(t *testing.T) {
	raw := `{"sources":[{"traceId":true},{"header":"x-call-id"},{"attribute":"agent-identity","producer":"p"}],
		"failureCodes":[503],"recordDisconnects":false,"ttl":"30s","maxKeys":5,"maxExcludedEndpoints":1}`
	plugin, err := Factory("retry", fwkplugin.StrictDecoder([]byte(raw)), nil)
	require.NoError(t, err)
	f := plugin.(*RetryAvoidanceFilter)

	assert.Equal(t, fwkplugin.TypedName{Type: RetryAvoidanceFilterType, Name: "retry"}, f.TypedName())
	assert.Equal(t, config{
		sources: []keySource{
			{TraceID: true},
			{SessionIDSource: sessionutil.SessionIDSource{Header: "x-call-id"}},
			{SessionIDSource: sessionutil.SessionIDSource{Attribute: "agent-identity", Producer: "p"}},
		},
		failureCodes:         map[int]struct{}{503: {}},
		ttl:                  30 * time.Second,
		maxKeys:              5,
		maxExcludedEndpoints: 1,
	}, f.cfg)
	assert.Equal(t, map[fwkplugin.DataKey]any{fwkplugin.NewDataKey("agent-identity", "").WithNonEmptyProducerName("p"): nil},
		f.Consumes().Optional)
}

func TestFactoryRejectsUnknownField(t *testing.T) {
	_, err := Factory("retry", fwkplugin.StrictDecoder([]byte(`{"ttlSeconds":30}`)), nil)
	require.ErrorContains(t, err, "ttlSeconds")
}

func TestDefaults(t *testing.T) {
	f := newTestFilter(t, parameters{})
	assert.Equal(t, config{
		sources:              []keySource{{SessionIDSource: sessionutil.SessionIDSource{Header: reqcommon.RequestIDHeaderKey}}},
		failureCodes:         map[int]struct{}{502: {}, 503: {}, 504: {}},
		ttl:                  defaultTTL,
		maxKeys:              defaultMaxKeys,
		maxExcludedEndpoints: defaultMaxExcludedEndpoints,
	}, f.cfg)
	assert.Empty(t, f.Consumes().Optional)
}

func TestInvalidParameters(t *testing.T) {
	tests := []struct {
		name   string
		params parameters
		errMsg string
	}{
		{name: "missing_sources", params: parameters{}, errMsg: "sources"},
		{name: "empty_sources", params: parameters{Sources: []keySource{}}, errMsg: "sources"},
		{name: "source_with_two_kinds", params: parameters{Sources: []keySource{{SessionIDSource: sessionutil.SessionIDSource{Header: "h"}, TraceID: true}}},
			errMsg: "sources[0]: exactly one of header, attribute or traceId must be set"},
		{name: "empty_source", params: parameters{Sources: []keySource{{}}}, errMsg: "sources[0]"},
		{name: "status_not_4xx_or_5xx", params: parameters{FailureCodes: []int{200}}, errMsg: "failureCodes must be 4xx or 5xx statuses, got 200"},
		{name: "nothing_recorded", params: parameters{FailureCodes: []int{}}, errMsg: "would record no failure"},
		{name: "zero_ttl", params: parameters{TTL: ptr.To(metav1Duration(0))}, errMsg: "ttl must be positive"},
		{name: "zero_max_keys", params: parameters{MaxKeys: ptr.To(0)}, errMsg: "maxKeys must be at least 1"},
		{name: "zero_max_excluded", params: parameters{MaxExcludedEndpoints: ptr.To(0)}, errMsg: "maxExcludedEndpoints must be at least 1"},
		{name: "blank_header", params: parameters{Sources: []keySource{{SessionIDSource: sessionutil.SessionIDSource{Header: "  "}}}}, errMsg: "sources[0]: exactly one"},
		{name: "blank_attribute", params: parameters{Sources: []keySource{{SessionIDSource: sessionutil.SessionIDSource{Attribute: " "}}}}, errMsg: "sources[0]: exactly one"},
		{name: "producer_without_attribute", params: parameters{Sources: []keySource{{SessionIDSource: sessionutil.SessionIDSource{Header: "h", Producer: "p"}}}},
			errMsg: "producer is only valid with attribute"},
		{name: "status_above_5xx", params: parameters{FailureCodes: []int{600}}, errMsg: "got 600"},
		{name: "negative_reject_after", params: parameters{RejectAfterInternalErrors: -1}, errMsg: "rejectAfterInternalErrors must not be negative"},
		{name: "negative_ttl", params: parameters{TTL: ptr.To(metav1Duration(-time.Second))}, errMsg: "ttl must be positive"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := NewRetryAvoidanceFilter("retry", tt.params)
			require.ErrorContains(t, err, tt.errMsg)
		})
	}
}

func TestGRPCWithoutStatus(t *testing.T) {
	ctx := context.Background()
	grpcAccepted := map[string]string{reqcommon.PseudoHeaderStatus: "200", reqcommon.HeaderContentType: grpcframe.MediaType}
	grpcUnavailable := map[string]string{reqcommon.PseudoHeaderStatus: "503", reqcommon.HeaderContentType: grpcframe.MediaType}
	tests := []struct {
		name     string
		headers  map[string]string
		cause    fwkrh.TerminationCause
		excluded bool
	}{
		{name: "accepted_then_disconnect_before_body", headers: grpcAccepted, cause: fwkrh.TerminationCauseClientDisconnect, excluded: true},
		{name: "http_503_from_proxy", headers: grpcUnavailable, cause: fwkrh.TerminationCauseNatural, excluded: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			f := newTestFilter(t, parameters{RecordDisconnects: true})
			first := withKey("epp-1", "req-1")
			first.SchedulingResult = picked(podA)
			f.ResponseBody(ctx, first, &fwkrh.Response{RequestID: "epp-1", Headers: tt.headers, EndOfStream: true, TerminationCause: tt.cause}, podA)

			want := []string{"a", "b"}
			if tt.excluded {
				want = []string{"b"}
			}
			assert.Equal(t, want, filterFor(f, withKey("epp-2", "req-1"), podA, podB))
		})
	}
}

func TestRepeatedFailuresOnOneEndpointDoNotExhaust(t *testing.T) {
	f := newTestFilter(t, parameters{MaxExcludedEndpoints: ptr.To(1)})
	for i := range 3 {
		respondedOn(f, withKey(fmt.Sprintf("epp-%d", i), "req-1"), podA, "503")
	}
	assert.Equal(t, []string{"b"}, filterFor(f, withKey("epp-9", "req-1"), podA, podB))
	assert.Zero(t, testutil.ToFloat64(exhaustions.WithLabelValues("retry")))
}

func TestExhaustedKeyExpiresWithoutRefresh(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		f := newTestFilter(t, parameters{TTL: ptr.To(metav1Duration(time.Minute)), MaxExcludedEndpoints: ptr.To(1)})
		respondedOn(f, withKey("epp-1", "req-1"), podA, "503")
		respondedOn(f, withKey("epp-2", "req-1"), podB, "503") // exhausts the key

		time.Sleep(50 * time.Second)
		respondedOn(f, withKey("epp-3", "req-1"), podC, "503") // does not extend the exhausted key
		time.Sleep(11 * time.Second)

		// The exhausted record expired a minute after it was exhausted, so a new
		// failure starts a fresh history.
		respondedOn(f, withKey("epp-4", "req-1"), podA, "503")
		assert.Equal(t, []string{"b"}, filterFor(f, withKey("epp-5", "req-1"), podA, podB))
	})
}

func TestEPPGeneratedRequestIDIsNoKey(t *testing.T) {
	f := newTestFilter(t, parameters{})
	// The EPP sets x-request-id to its own request ID when the client sent none.
	request := withKey("epp-1", "epp-1")
	respondedOn(f, request, podA, "503")
	assert.False(t, f.failures.hasEntries())
}

func TestLongKeyIsHashed(t *testing.T) {
	f := newTestFilter(t, parameters{})
	key := strings.Repeat("k", 4096)
	respondedOn(f, withKey("epp-1", key), podA, "503")

	assert.Equal(t, []string{"b"}, filterFor(f, withKey("epp-2", key), podA, podB))
	assert.Len(t, boundedKey(key), len("sha256:")+64)
	assert.Equal(t, "short-key", boundedKey("short-key"))
}

func TestOtherRankIsNotExcluded(t *testing.T) {
	f := newTestFilter(t, parameters{})
	respondedOn(f, withKey("epp-1", "req-1"), podA, "503")
	otherRank := *podA
	otherRank.RankIndex = 1

	assert.Equal(t, []string{"a", "b"}, filterFor(f, withKey("epp-2", "req-1"), &otherRank, podB))
}

func TestConcurrentAttempts(t *testing.T) {
	f := newTestFilter(t, parameters{})
	var wg sync.WaitGroup
	for i := range 32 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			key := fmt.Sprintf("req-%d", i%4)
			for j := range 50 {
				id := fmt.Sprintf("epp-%d-%d", i, j)
				respondedOn(f, withKey(id, key), podA, "503")
				respondedOn(f, withKey(id+"-r", key), podB, "200")
				f.Filter(context.Background(), withKey(id+"-f", key), candidates(podA, podB, podC))
				f.failures.prune([]fwkdl.ID{podA.ID, podB.ID, podC.ID})
				f.failures.pruneExpired()
			}
		}()
	}
	wg.Wait()
	for k := range 4 {
		assert.Equal(t, []string{"b", "c"}, filterFor(f, withKey("final", fmt.Sprintf("req-%d", k)), podA, podB, podC))
	}
}

func TestFactoryWithCancelledContextLeavesNoGoroutine(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		handle := fwkplugin.NewEppHandle(ctx, func() []k8stypes.NamespacedName { return nil })
		_, err := Factory("retry", fwkplugin.StrictDecoder([]byte(requestIDConfig)), handle)
		require.NoError(t, err)
		// synctest.Test fails if a goroutine started here is still running.
	})
}

func TestPruneLoopDropsEndpointsThatLeftThePool(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		resetMetrics()
		t.Cleanup(resetMetrics)
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		pool := []k8stypes.NamespacedName{podB.ID}
		handle := fwkplugin.NewEppHandle(ctx, func() []k8stypes.NamespacedName { return pool },
			fwkplugin.WithMetricsRecorder(prometheus.NewRegistry()))
		plugin, err := Factory("retry", fwkplugin.StrictDecoder([]byte(requestIDConfig)), handle)
		require.NoError(t, err)
		f := plugin.(*RetryAvoidanceFilter)
		respondedOn(f, withKey("epp-1", "req-1"), podA, "503")
		require.Equal(t, []string{"b"}, filterFor(f, withKey("epp-2", "req-1"), podA, podB))

		time.Sleep(pruneInterval)
		synctest.Wait()
		assert.Equal(t, []string{"a", "b"}, filterFor(f, withKey("epp-3", "req-1"), podA, podB),
			"the failed endpoint left the pool, so its record was pruned")
		cancel()
	})
}

func TestRegisterMetrics(t *testing.T) {
	registry := prometheus.NewRegistry()
	require.NoError(t, registerMetrics(registry))
	require.NoError(t, registerMetrics(registry), "registering the same collectors twice is tolerated")
	require.NoError(t, registerMetrics(nil))
}

// BenchmarkFilter measures a request over 100 candidates: without recorded
// failures, with the store full of other keys, and as a retry of a request that
// failed on as many endpoints as the filter excludes.
func BenchmarkFilter(b *testing.B) {
	pool := make([]*fwkdl.EndpointMetadata, 100)
	for i := range pool {
		pool[i] = endpointAt(fmt.Sprintf("pod-%d", i), fmt.Sprintf("10.0.1.%d", i))
	}
	endpoints := candidates(pool...)
	ctx := log.IntoContext(b.Context(), logr.Discard())
	for _, tc := range []struct {
		name           string
		others, failed int
	}{
		{name: "no_failures"},
		{name: "first_attempt", others: defaultMaxKeys},
		{name: "retry", others: defaultMaxKeys - 1, failed: defaultMaxExcludedEndpoints},
	} {
		b.Run(tc.name, func(b *testing.B) {
			f := newTestFilter(b, parameters{})
			for i := range tc.others {
				respondedOn(f, withKey("other", fmt.Sprintf("other-%d", i)), pool[i%len(pool)], "503")
			}
			for i := range tc.failed {
				respondedOn(f, withKey("attempt", "key"), pool[i], "503")
			}
			retry := withKey("retry", "key")
			require.Len(b, f.Filter(ctx, retry, endpoints), len(pool)-tc.failed)
			b.ReportAllocs()
			for b.Loop() {
				f.Filter(ctx, retry, endpoints)
			}
		})
	}
}

// BenchmarkAdmit measures a request that is admitted: with
// rejectAfterInternalErrors unset, and with it set and the store full of other
// keys.
func BenchmarkAdmit(b *testing.B) {
	ctx := log.IntoContext(b.Context(), logr.Discard())
	for _, tc := range []struct {
		name   string
		params parameters
	}{
		{name: "not_configured"},
		{name: "other_keys_recorded", params: parameters{RejectAfterInternalErrors: 2}},
	} {
		b.Run(tc.name, func(b *testing.B) {
			f := newTestFilter(b, tc.params)
			for i := range defaultMaxKeys {
				respondedOn(f, withKey("other", fmt.Sprintf("other-%d", i)), podA, "500")
			}
			request := withKey("attempt", "key")
			require.NoError(b, f.Admit(ctx, request, nil))
			b.ReportAllocs()
			for b.Loop() {
				_ = f.Admit(ctx, request, nil)
			}
		})
	}
}

// BenchmarkResponseBody measures the end of a successful and of a failed
// attempt. status_503 records the same key and endpoint each time, so it writes
// no new entry. status_503_evict records a new key in a full store, which
// evicts the oldest one.
func BenchmarkResponseBody(b *testing.B) {
	ctx := log.IntoContext(b.Context(), logr.Discard())
	for _, status := range []string{"200", "503"} {
		b.Run("status_"+status, func(b *testing.B) {
			f := newTestFilter(b, parameters{})
			request := withKey("attempt", "key")
			request.SchedulingResult = picked(podA)
			response := &fwkrh.Response{RequestID: request.RequestID, EndOfStream: true,
				Headers:          map[string]string{reqcommon.PseudoHeaderStatus: status},
				TerminationCause: fwkrh.TerminationCauseNatural}
			b.ReportAllocs()
			for b.Loop() {
				f.ResponseBody(ctx, request, response, podA)
			}
		})
	}
	b.Run("status_503_evict", func(b *testing.B) {
		f := newTestFilter(b, parameters{})
		for i := range defaultMaxKeys {
			respondedOn(f, withKey("init", fmt.Sprintf("init-%d", i)), podA, "503")
		}
		// More keys than the store holds, so each one is gone when its turn
		// comes again.
		requests := make([]*fwksched.InferenceRequest, defaultMaxKeys+1)
		for i := range requests {
			requests[i] = withKey("attempt", fmt.Sprintf("key-%d", i))
			requests[i].SchedulingResult = picked(podA)
		}
		response := &fwkrh.Response{RequestID: "attempt", EndOfStream: true,
			Headers:          map[string]string{reqcommon.PseudoHeaderStatus: "503"},
			TerminationCause: fwkrh.TerminationCauseNatural}
		i := 0
		b.ReportAllocs()
		for b.Loop() {
			f.ResponseBody(ctx, requests[i%len(requests)], response, podA)
			i++
		}
	})
}
