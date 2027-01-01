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

package endpointhealth

import (
	"fmt"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/go-logr/logr/funcr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	sourcemetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
)

const stallDuration = 5 * time.Second

var (
	podA = &fwkdl.EndpointMetadata{ID: id("a"), Address: "10.0.0.1", Port: "8000"}
	podB = &fwkdl.EndpointMetadata{ID: id("b"), Address: "10.0.0.2", Port: "8000"}
)

// newStallFilter returns a filter with stall health enabled and a
// stallDuration of 5s. The other parameters keep their defaults unless params
// sets them.
func newStallFilter(t *testing.T, params parameters) (*EndpointHealthFilter, *testClock) {
	t.Helper()
	if params.StallDuration == nil {
		params.StallDuration = durationPtr(stallDuration)
	}
	return newTestFilter(t, params)
}

// kept returns the names of the candidates the filter keeps. The candidates
// default to podA and podB.
func kept(t *testing.T, f *EndpointHealthFilter, endpoints ...fwksched.Endpoint) []string {
	t.Helper()
	if len(endpoints) == 0 {
		endpoints = []fwksched.Endpoint{endpointAt("a", podA.Address), endpointAt("b", podB.Address)}
	}
	return names(f.Filter(t.Context(), nil, endpoints))
}

// result returns a scheduling result whose primary profile picked target.
func result(target *fwkdl.EndpointMetadata) *fwksched.SchedulingResult {
	return &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"default": {TargetEndpoints: []fwksched.Endpoint{fwksched.NewEndpoint(target, fwkdl.NewMetrics(), fwkdl.NewAttributes())}},
		},
	}
}

func dispatch(t *testing.T, f *EndpointHealthFilter, requestID string, target *fwkdl.EndpointMetadata) {
	t.Helper()
	require.NoError(t, f.PreRequest(t.Context(), &fwksched.InferenceRequest{RequestID: requestID}, result(target)))
}

func httpHeaders(status string) map[string]string {
	return map[string]string{reqcommon.PseudoHeaderStatus: status}
}

func grpcStreamHeaders(grpcStatus string) map[string]string {
	h := map[string]string{reqcommon.HeaderContentType: grpcframe.MediaType, reqcommon.PseudoHeaderStatus: "200"}
	if grpcStatus != "" {
		h[grpcframe.HeaderStatus] = grpcStatus
	}
	return h
}

// header delivers the response headers of a request.
func header(tb testing.TB, f *EndpointHealthFilter, requestID string, target *fwkdl.EndpointMetadata, headers map[string]string) {
	tb.Helper()
	f.ResponseHeader(tb.Context(), nil, &fwkrh.Response{RequestID: requestID, Headers: headers}, target)
}

// chunk delivers an intermediate response body chunk of a request.
func chunk(t *testing.T, f *EndpointHealthFilter, requestID string, target *fwkdl.EndpointMetadata, headers map[string]string) {
	t.Helper()
	f.ResponseBody(t.Context(), nil, &fwkrh.Response{RequestID: requestID, Headers: headers}, target)
}

// end delivers the end of a request's response.
func end(t *testing.T, f *EndpointHealthFilter, requestID string, target *fwkdl.EndpointMetadata,
	headers map[string]string, cause fwkrh.TerminationCause) {
	t.Helper()
	f.ResponseBody(t.Context(), nil, &fwkrh.Response{
		RequestID: requestID, Headers: headers, EndOfStream: true, TerminationCause: cause,
	}, target)
}

// stall sends two requests to target and lets them wait stallDuration.
func stall(t *testing.T, f *EndpointHealthFilter, clock *testClock, target *fwkdl.EndpointMetadata, prefix string) {
	t.Helper()
	dispatch(t, f, prefix+"1", target)
	dispatch(t, f, prefix+"2", target)
	clock.advance(stallDuration)
}

func failResponses(tb testing.TB, f *EndpointHealthFilter, target *fwkdl.EndpointMetadata) {
	tb.Helper()
	for range defaultResponseFailureThreshold {
		header(tb, f, "", target, httpHeaders("502"))
	}
}

func TestStallEjectsEndpointWithoutProgress(t *testing.T) {
	f, clock := newStallFilter(t, parameters{})
	dispatch(t, f, "r1", podA)
	dispatch(t, f, "r2", podA)

	clock.advance(stallDuration - time.Millisecond)
	require.Equal(t, []string{"a", "b"}, kept(t, f), "the requests have not waited stallDuration yet")

	clock.advance(time.Millisecond)
	assert.Equal(t, []string{"b"}, kept(t, f))
	assert.InDelta(t, 1, counterValue(t, ejections, "health", reasonStall), 0)
	assert.InDelta(t, 1, gaugeValue(t, excludedEndpoints, "health"), 0)
}

func TestStallNeedsMinRequests(t *testing.T) {
	f, clock := newStallFilter(t, parameters{})
	dispatch(t, f, "r1", podA)
	clock.advance(time.Hour)
	assert.Equal(t, []string{"a", "b"}, kept(t, f), "one slow request alone is below stallMinRequests")
}

func TestStallMinRequestsOfOne(t *testing.T) {
	f, clock := newStallFilter(t, parameters{StallMinRequests: intPtr(1)})
	dispatch(t, f, "r1", podA)
	clock.advance(stallDuration)
	assert.Equal(t, []string{"b"}, kept(t, f))
}

// TestStallCountsEachRequestFromItsDispatch covers an endpoint that was idle
// before the requests arrived: its silence before then is not a stall, so the
// endpoint is ejected once the second request has waited stallDuration.
func TestStallCountsEachRequestFromItsDispatch(t *testing.T) {
	f, clock := newStallFilter(t, parameters{})
	dispatch(t, f, "r0", podA)
	end(t, f, "r0", podA, httpHeaders("200"), fwkrh.TerminationCauseNatural)

	clock.advance(time.Hour)
	dispatch(t, f, "r1", podA)
	clock.advance(3 * time.Second)
	dispatch(t, f, "r2", podA)

	clock.advance(stallDuration - 3*time.Second)
	require.Equal(t, []string{"a", "b"}, kept(t, f), "only the first request has waited stallDuration")

	clock.advance(3 * time.Second)
	assert.Equal(t, []string{"b"}, kept(t, f))
}

// TestProgressOfAnyRequestPreventsStall covers a working endpoint serving
// long requests among short ones: a response of any request on the endpoint
// restarts the stall clock.
func TestProgressOfAnyRequestPreventsStall(t *testing.T) {
	f, clock := newStallFilter(t, parameters{})
	dispatch(t, f, "r1", podA)
	dispatch(t, f, "r2", podA)

	clock.advance(4 * time.Second)
	dispatch(t, f, "r3", podA)
	end(t, f, "r3", podA, httpHeaders("200"), fwkrh.TerminationCauseNatural)

	clock.advance(stallDuration - time.Millisecond)
	require.Equal(t, []string{"a", "b"}, kept(t, f), "r3 completed less than stallDuration ago")

	clock.advance(time.Millisecond)
	assert.Equal(t, []string{"b"}, kept(t, f), "no progress since r3 while r1 and r2 still wait")
}

// TestProgressDoesNotMoveBack covers chunks of concurrent streams recorded out
// of order: a chunk observed at an earlier time leaves the later progress.
func TestProgressDoesNotMoveBack(t *testing.T) {
	f, clock := newStallFilter(t, parameters{})
	dispatch(t, f, "r1", podA)
	dispatch(t, f, "r2", podA)
	dispatch(t, f, "r3", podA)
	start := clock.now()

	clock.advance(4 * time.Second)
	chunk(t, f, "r3", podA, httpHeaders("200"))
	progressed := clock.now()
	clock.t = start.Add(time.Second)
	chunk(t, f, "r3", podA, httpHeaders("200"))
	clock.t = progressed

	clock.advance(stallDuration - time.Millisecond)
	require.Equal(t, []string{"a", "b"}, kept(t, f), "the progress at 4s holds")

	clock.advance(time.Millisecond)
	assert.Equal(t, []string{"b"}, kept(t, f))
}

// TestResponseHeadersAreNotProgress covers a server that accepts streaming
// requests and returns their headers while its engine produces nothing.
func TestResponseHeadersAreNotProgress(t *testing.T) {
	f, clock := newStallFilter(t, parameters{})
	dispatch(t, f, "r1", podA)
	dispatch(t, f, "r2", podA)

	clock.advance(time.Second)
	header(t, f, "r1", podA, httpHeaders("200"))
	header(t, f, "r2", podA, httpHeaders("200"))

	clock.advance(stallDuration - time.Second)
	assert.Equal(t, []string{"b"}, kept(t, f))
}

func TestFailedResponsesAreNotProgress(t *testing.T) {
	for _, status := range []string{"400", "500", "502", "503", "504"} {
		t.Run(status, func(t *testing.T) {
			f, clock := newStallFilter(t, parameters{ResponseFailureThreshold: intPtr(0)})
			dispatch(t, f, "r1", podA)
			dispatch(t, f, "r2", podA)
			dispatch(t, f, "r3", podA)

			clock.advance(4 * time.Second)
			chunk(t, f, "r3", podA, httpHeaders(status))
			end(t, f, "r3", podA, httpHeaders(status), fwkrh.TerminationCauseNatural)

			clock.advance(time.Second)
			assert.Equal(t, []string{"b"}, kept(t, f), "a %s response delivers no output", status)
		})
	}
}

func TestMidStreamStall(t *testing.T) {
	f, clock := newStallFilter(t, parameters{})
	dispatch(t, f, "r1", podA)
	dispatch(t, f, "r2", podA)
	for range 10 {
		clock.advance(time.Second)
		chunk(t, f, "r1", podA, httpHeaders("200"))
		chunk(t, f, "r2", podA, httpHeaders("200"))
	}

	clock.advance(stallDuration - time.Millisecond)
	require.Equal(t, []string{"a", "b"}, kept(t, f))

	clock.advance(time.Millisecond)
	assert.Equal(t, []string{"b"}, kept(t, f), "both streams stopped stallDuration ago")
}

// TestEndedRequestsNoLongerWait covers requests that end before stallDuration:
// they stop waiting and do not count toward a stall.
func TestEndedRequestsNoLongerWait(t *testing.T) {
	tests := []struct {
		name  string
		cause fwkrh.TerminationCause
	}{
		{"client_disconnect", fwkrh.TerminationCauseClientDisconnect},
		{"error", fwkrh.TerminationCauseError},
		{"evicted", fwkrh.TerminationCauseEvicted},
		{"not_observed", fwkrh.TerminationCauseNotObserved},
		{"natural", fwkrh.TerminationCauseNatural},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			f, clock := newStallFilter(t, parameters{})
			dispatch(t, f, "r1", podA)
			dispatch(t, f, "r2", podA)
			clock.advance(time.Second)
			end(t, f, "r1", podA, nil, tt.cause)
			end(t, f, "r2", podA, nil, tt.cause)

			clock.advance(time.Hour)
			assert.Equal(t, []string{"a", "b"}, kept(t, f))
		})
	}
}

func servedBy(target *fwkdl.EndpointMetadata) map[string]any {
	return map[string]any{metadata.DestinationEndpointNamespace: map[string]any{
		metadata.DestinationEndpointServedKey: hostPort(target),
	}}
}

func TestRequestsServedByAnotherEndpointAreForgotten(t *testing.T) {
	f, clock := newStallFilter(t, parameters{})
	dispatch(t, f, "r1", podA)
	dispatch(t, f, "r2", podA)
	f.ResponseHeader(t.Context(), nil,
		&fwkrh.Response{RequestID: "r1", Headers: httpHeaders("200"), ReqMetadata: servedBy(podB)}, podA)
	f.ResponseBody(t.Context(), nil,
		&fwkrh.Response{RequestID: "r2", Headers: httpHeaders("200"), ReqMetadata: servedBy(podB)}, podA)

	clock.advance(time.Hour)
	assert.Equal(t, []string{"a", "b"}, kept(t, f), "neither request waits on the picked endpoint")
}

func TestOutputServedByAnotherEndpointIsNotProgress(t *testing.T) {
	f, clock := newStallFilter(t, parameters{})
	dispatch(t, f, "r1", podA)
	dispatch(t, f, "r2", podA)
	clock.advance(stallDuration - time.Millisecond)
	f.ResponseBody(t.Context(), nil,
		&fwkrh.Response{RequestID: "r3", Headers: httpHeaders("200"), ReqMetadata: servedBy(podB)}, podA)

	clock.advance(time.Millisecond)
	assert.Equal(t, []string{"b"}, kept(t, f))
}

func TestGRPCServedByAnotherEndpointIsForgottenAtHeaders(t *testing.T) {
	f, clock := newStallFilter(t, parameters{})
	dispatch(t, f, "r1", podA)
	dispatch(t, f, "r2", podA)
	f.ResponseHeader(t.Context(), nil,
		&fwkrh.Response{RequestID: "r1", Headers: grpcStreamHeaders(""), ReqMetadata: servedBy(podB)}, podA)

	clock.advance(time.Hour)
	assert.Equal(t, []string{"a", "b"}, kept(t, f), "only r2 waits on the picked endpoint")
}

func TestGRPCStallProgress(t *testing.T) {
	f, clock := newStallFilter(t, parameters{})
	dispatch(t, f, "r1", podA)
	dispatch(t, f, "r2", podA)
	dispatch(t, f, "r3", podA)

	clock.advance(4 * time.Second)
	chunk(t, f, "r3", podA, grpcStreamHeaders(""))
	clock.advance(stallDuration - time.Millisecond)
	require.Equal(t, []string{"a", "b"}, kept(t, f), "a gRPC message before the status is progress")

	end(t, f, "r3", podA, grpcStreamHeaders("14"), fwkrh.TerminationCauseNatural)
	clock.advance(time.Millisecond)
	assert.Equal(t, []string{"b"}, kept(t, f), "a stream that ends with a failed status delivers no output")
	assert.InDelta(t, 0, counterValue(t, ejections, "health", reasonResponse), 0,
		"one failed status is below responseFailureThreshold")
}

func TestDisaggregatedRequestsAreNotTrackedAtPreRequest(t *testing.T) {
	f, clock := newStallFilter(t, parameters{})
	prefill := &fwkdl.EndpointMetadata{ID: id("p"), Address: "10.0.0.3", Port: "8000"}
	for _, requestID := range []string{"r1", "r2"} {
		request := pdRequest(podA, prefill)
		request.RequestID = requestID
		require.NoError(t, f.PreRequest(t.Context(), request, request.SchedulingResult))
	}
	require.Empty(t, f.tracker.endpoints, "nothing was recorded at PreRequest")

	clock.advance(time.Hour)
	assert.Equal(t, []string{"a", "b"}, kept(t, f))
}

func pdStreamHeaders(status, stage string) map[string]string {
	h := map[string]string{
		reqcommon.PseudoHeaderStatus: status,
		reqcommon.HeaderContentType:  "text/event-stream; charset=utf-8",
	}
	if stage != "" {
		h[routing.FailedStageHeader] = stage
	}
	return h
}

func TestUnattributedOutputIsNotProgress(t *testing.T) {
	f, clock := newStallFilter(t, parameters{})
	dispatch(t, f, "r1", podA)
	dispatch(t, f, "r2", podA)
	clock.advance(stallDuration - time.Millisecond)
	f.ResponseBody(t.Context(), pdRequest(podA, podB),
		&fwkrh.Response{RequestID: "r3", Headers: pdStreamHeaders("200", routing.StageUnattributed)}, podA)

	clock.advance(time.Millisecond)
	assert.Equal(t, []string{"b"}, kept(t, f))
}

func TestDisaggregatedStreamingHandoffStallEjectsDecode(t *testing.T) {
	f, clock := newStallFilter(t, parameters{})
	prefill := &fwkdl.EndpointMetadata{ID: id("prefill"), Address: "10.0.0.3", Port: "8000"}

	for _, reqID := range []string{"r1", "r2"} {
		req := pdRequest(podA, prefill)
		req.RequestID = reqID
		require.NoError(t, f.PreRequest(t.Context(), req, req.SchedulingResult))
		f.ResponseHeader(t.Context(), req, &fwkrh.Response{
			RequestID: reqID,
			Headers:   pdStreamHeaders("200", routing.StageNonePrefilled),
		}, podA)
	}

	clock.advance(stallDuration - time.Millisecond)
	require.Equal(t, []string{"a", "b"}, kept(t, f), "requests have not waited stallDuration since handoff")

	clock.advance(time.Millisecond)
	assert.Equal(t, []string{"b"}, kept(t, f))
	assert.InDelta(t, 1, counterValue(t, ejections, "health", reasonStall), 0)
}

func TestDisaggregatedStreamingStallEjectsSingleDecode(t *testing.T) {
	f, clock := newStallFilter(t, parameters{})
	prefill := &fwkdl.EndpointMetadata{ID: id("prefill"), Address: "10.0.0.3", Port: "8000"}

	for _, reqID := range []string{"r1", "r2"} {
		req := pdRequest(podA, prefill)
		req.RequestID = reqID
		require.NoError(t, f.PreRequest(t.Context(), req, req.SchedulingResult))
		f.ResponseHeader(t.Context(), req, &fwkrh.Response{
			RequestID: reqID,
			Headers:   pdStreamHeaders("200", routing.StageNonePrefilled),
		}, podA)
	}

	clock.advance(stallDuration)
	assert.Equal(t, []string{"a"}, kept(t, f, endpointAt("a", podA.Address)),
		"1P+1D fails open on the sole decode candidate")
	assert.InDelta(t, 1, counterValue(t, ejections, "health", reasonStall), 0,
		"the decode endpoint was still stall-ejected")
	assert.InDelta(t, 1, counterValue(t, failOpens, "health"), 0)
}

func TestDisaggregatedLongPrefillPromptFirstByteDoesNotEject(t *testing.T) {
	f, clock := newStallFilter(t, parameters{})
	prefill := &fwkdl.EndpointMetadata{ID: id("prefill"), Address: "10.0.0.3", Port: "8000"}

	reqs := make([]*fwksched.InferenceRequest, 2)
	for i, reqID := range []string{"r1", "r2"} {
		req := pdRequest(podA, prefill)
		req.RequestID = reqID
		require.NoError(t, f.PreRequest(t.Context(), req, req.SchedulingResult))
		reqs[i] = req
	}

	// Prefill takes longer than stallDuration.
	clock.advance(3 * stallDuration)

	for _, req := range reqs {
		f.ResponseHeader(t.Context(), req, &fwkrh.Response{
			RequestID: req.RequestID,
			Headers:   pdStreamHeaders("200", routing.StageNonePrefilled),
		}, podA)
	}
	require.Equal(t, []string{"a", "b"}, kept(t, f),
		"wait starts at header time so prefill latency is not charged to decode")

	clock.advance(stallDuration - time.Millisecond)
	chunk(t, f, "r1", podA, pdStreamHeaders("200", routing.StageNonePrefilled))
	clock.advance(2 * time.Second)
	assert.Equal(t, []string{"a", "b"}, kept(t, f),
		"prompt first byte after handoff prevents decode ejection")
}

// TestDisaggregatedKeepaliveBodyBytesCountAsProgress pins the body-byte
// liveness contract for disaggregated streaming decode: headers without body
// bytes eject after stallDuration, while intermediate 2xx body chunks with
// zero parsed SSE data events (such as SSE keepalive comments ": keepalive\n\n")
// count as progress alongside token-bearing chunks.
func TestDisaggregatedKeepaliveBodyBytesCountAsProgress(t *testing.T) {
	prefill := &fwkdl.EndpointMetadata{ID: id("prefill"), Address: "10.0.0.3", Port: "8000"}

	tests := []struct {
		name           string
		deliverChunk   bool
		streamedEvents int
		wantKept       []string
		wantEjections  float64
	}{
		{
			name:          "headers_followed_by_silence",
			wantKept:      []string{"b"},
			wantEjections: 1,
		},
		{
			name:           "headers_followed_by_sse_keepalive_only",
			deliverChunk:   true,
			streamedEvents: 0,
			wantKept:       []string{"a", "b"},
			wantEjections:  0,
		},
		{
			name:           "headers_followed_by_token_stream",
			deliverChunk:   true,
			streamedEvents: 1,
			wantKept:       []string{"a", "b"},
			wantEjections:  0,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			f, clock := newStallFilter(t, parameters{})
			headers := pdStreamHeaders("200", routing.StageNonePrefilled)
			reqs := make([]*fwksched.InferenceRequest, 2)
			for i, reqID := range []string{"r1", "r2"} {
				req := pdRequest(podA, prefill)
				req.RequestID = reqID
				require.NoError(t, f.PreRequest(t.Context(), req, req.SchedulingResult))
				f.ResponseHeader(t.Context(), req, &fwkrh.Response{
					RequestID: reqID,
					Headers:   headers,
				}, podA)
				reqs[i] = req
			}

			clock.advance(stallDuration - time.Second)
			if tt.deliverChunk {
				f.ResponseBody(t.Context(), reqs[0], &fwkrh.Response{
					RequestID:      reqs[0].RequestID,
					Headers:        headers,
					StreamedEvents: tt.streamedEvents,
				}, podA)
			}

			clock.advance(2 * time.Second)
			assert.Equal(t, tt.wantKept, kept(t, f))
			assert.InDelta(t, tt.wantEjections, counterValue(t, ejections, "health", reasonStall), 0)
		})
	}
}

func TestDisaggregatedNonStreamingDoesNotEjectDecode(t *testing.T) {
	f, clock := newStallFilter(t, parameters{})
	prefill := &fwkdl.EndpointMetadata{ID: id("prefill"), Address: "10.0.0.3", Port: "8000"}

	for _, reqID := range []string{"r1", "r2"} {
		req := pdRequest(podA, prefill)
		req.RequestID = reqID
		require.NoError(t, f.PreRequest(t.Context(), req, req.SchedulingResult))
		clock.advance(2 * stallDuration)
		headers := map[string]string{
			reqcommon.PseudoHeaderStatus: "200",
			reqcommon.HeaderContentType:  "application/json",
			routing.FailedStageHeader:    routing.StageNonePrefilled,
		}
		f.ResponseHeader(t.Context(), req, &fwkrh.Response{RequestID: reqID, Headers: headers}, podA)
		f.ResponseBody(t.Context(), req, &fwkrh.Response{
			RequestID: reqID, Headers: headers, EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural,
		}, podA)
	}

	clock.advance(time.Hour)
	assert.Equal(t, []string{"a", "b"}, kept(t, f))
	assert.Empty(t, f.tracker.endpoints[podA.ID].pending)
}

func TestDisaggregatedUntrackedHeaderCases(t *testing.T) {
	prefill := &fwkdl.EndpointMetadata{ID: id("prefill"), Address: "10.0.0.3", Port: "8000"}
	grpcFailedHeaders := grpcStreamHeaders("14")
	grpcFailedHeaders[routing.FailedStageHeader] = routing.StageNonePrefilled
	grpcTrailersOnlyOK := grpcStreamHeaders(grpcframe.StatusOK)
	grpcTrailersOnlyOK[routing.FailedStageHeader] = routing.StageNonePrefilled

	tests := []struct {
		name        string
		disagg      bool
		headers     map[string]string
		reqMetadata map[string]any
	}{
		{
			name:    "legacy_sidecar_missing_marker",
			disagg:  true,
			headers: pdStreamHeaders("200", ""),
		},
		{
			name:    "non_pd_spoofed_marker",
			disagg:  false,
			headers: pdStreamHeaders("200", routing.StageNonePrefilled),
		},
		{
			name:    "non_2xx_status",
			disagg:  true,
			headers: pdStreamHeaders("503", routing.StageNonePrefilled),
		},
		{
			name:    "failed_stage_prefill",
			disagg:  true,
			headers: pdStreamHeaders("200", routing.StagePrefill),
		},
		{
			name:    "unattributed",
			disagg:  true,
			headers: pdStreamHeaders("200", routing.StageUnattributed),
		},
		{
			name:    "grpc_failed_status_header",
			disagg:  true,
			headers: grpcFailedHeaders,
		},
		{
			name:    "grpc_trailers_only_ok_header",
			disagg:  true,
			headers: grpcTrailersOnlyOK,
		},
		{
			name:        "served_elsewhere_at_header",
			disagg:      true,
			headers:     pdStreamHeaders("200", routing.StageNonePrefilled),
			reqMetadata: servedBy(podB),
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			f, clock := newStallFilter(t, parameters{ResponseFailureThreshold: intPtr(0)})
			for _, reqID := range []string{"r1", "r2"} {
				var req *fwksched.InferenceRequest
				if tt.disagg {
					req = pdRequest(podA, prefill)
					req.RequestID = reqID
				} else {
					req = &fwksched.InferenceRequest{RequestID: reqID, Headers: map[string]string{}}
				}
				f.ResponseHeader(t.Context(), req, &fwkrh.Response{
					RequestID:   reqID,
					Headers:     tt.headers,
					ReqMetadata: tt.reqMetadata,
				}, podA)
			}
			clock.advance(time.Hour)
			assert.Equal(t, []string{"a", "b"}, kept(t, f))
		})
	}
}

func TestNonPDSpoofedMarkerDoesNotResetPreRequestClock(t *testing.T) {
	f, clock := newStallFilter(t, parameters{})
	for _, reqID := range []string{"r1", "r2"} {
		dispatch(t, f, reqID, podA)
	}
	clock.advance(4 * time.Second)
	for _, reqID := range []string{"r1", "r2"} {
		req := &fwksched.InferenceRequest{RequestID: reqID, Headers: map[string]string{}}
		f.ResponseHeader(t.Context(), req, &fwkrh.Response{
			RequestID: reqID,
			Headers:   pdStreamHeaders("200", routing.StageNonePrefilled),
		}, podA)
	}

	clock.advance(time.Second)
	assert.Equal(t, []string{"b"}, kept(t, f),
		"spoofed marker on a non-PD request must not reset its PreRequest timestamp")
}

func TestDisaggregatedDecodeFirstCacheHitTracksStall(t *testing.T) {
	f, clock := newStallFilter(t, parameters{})
	prefill := &fwkdl.EndpointMetadata{ID: id("prefill"), Address: "10.0.0.3", Port: "8000"}

	for _, reqID := range []string{"r1", "r2"} {
		req := pdRequest(podA, prefill)
		req.RequestID = reqID
		require.NoError(t, f.PreRequest(t.Context(), req, req.SchedulingResult))
		f.ResponseHeader(t.Context(), req, &fwkrh.Response{
			RequestID: reqID,
			Headers:   pdStreamHeaders("200", routing.StageNone),
		}, podA)
	}

	clock.advance(stallDuration)
	assert.Equal(t, []string{"b"}, kept(t, f))
}

func TestDisaggregatedGRPCStreamingStallEjectsDecode(t *testing.T) {
	f, clock := newStallFilter(t, parameters{})
	prefill := &fwkdl.EndpointMetadata{ID: id("prefill"), Address: "10.0.0.3", Port: "8000"}

	for _, reqID := range []string{"r1", "r2"} {
		req := pdRequest(podA, prefill)
		req.RequestID = reqID
		require.NoError(t, f.PreRequest(t.Context(), req, req.SchedulingResult))
		h := grpcStreamHeaders("")
		h[routing.FailedStageHeader] = routing.StageNonePrefilled
		f.ResponseHeader(t.Context(), req, &fwkrh.Response{RequestID: reqID, Headers: h}, podA)
	}

	clock.advance(stallDuration)
	assert.Equal(t, []string{"b"}, kept(t, f))
}

func TestSilentTimeoutRetainsStallStrike(t *testing.T) {
	f, clock := newStallFilter(t, parameters{})
	dispatch(t, f, "r1", podA)
	clock.advance(stallDuration)
	end(t, f, "r1", podA, httpHeaders("200"), fwkrh.TerminationCauseClientDisconnect)

	dispatch(t, f, "r2", podA)
	clock.advance(stallDuration - time.Millisecond)
	require.Equal(t, []string{"a", "b"}, kept(t, f), "only one strike and one young request")

	clock.advance(time.Millisecond)
	end(t, f, "r2", podA, httpHeaders("200"), fwkrh.TerminationCauseClientDisconnect)
	assert.Equal(t, []string{"b"}, kept(t, f),
		"two retained silent-timeout strikes eject even after pending empties")
}

func TestSilentStrikeCombinesWithPendingRequest(t *testing.T) {
	f, clock := newStallFilter(t, parameters{})
	dispatch(t, f, "r1", podA)
	clock.advance(stallDuration)
	end(t, f, "r1", podA, httpHeaders("200"), fwkrh.TerminationCauseClientDisconnect)

	dispatch(t, f, "r2", podA)
	clock.advance(stallDuration - time.Millisecond)
	require.Equal(t, []string{"a", "b"}, kept(t, f), "one strike and one young request stay below stallMinRequests")

	clock.advance(time.Millisecond)
	assert.Equal(t, []string{"b"}, kept(t, f), "one retained strike plus one aged pending request ejects")
}

func TestProgressResetsSilentStallStrike(t *testing.T) {
	f, clock := newStallFilter(t, parameters{})
	dispatch(t, f, "r1", podA)
	clock.advance(stallDuration)
	end(t, f, "r1", podA, httpHeaders("200"), fwkrh.TerminationCauseClientDisconnect)

	// Body progress clears the retained strike.
	dispatch(t, f, "r2", podA)
	chunk(t, f, "r2", podA, httpHeaders("200"))
	end(t, f, "r2", podA, httpHeaders("200"), fwkrh.TerminationCauseNatural)

	clock.advance(stallDuration)
	dispatch(t, f, "r3", podA)
	clock.advance(stallDuration)
	end(t, f, "r3", podA, httpHeaders("200"), fwkrh.TerminationCauseClientDisconnect)

	assert.Equal(t, []string{"a", "b"}, kept(t, f),
		"only one strike remains after progress reset the prior strike")
}

func TestHealthyLongStreamDisconnectDoesNotAddStrike(t *testing.T) {
	f, clock := newStallFilter(t, parameters{})
	dispatch(t, f, "r1", podA)
	dispatch(t, f, "r2", podA)

	clock.advance(4 * time.Second)
	chunk(t, f, "r1", podA, httpHeaders("200"))
	chunk(t, f, "r2", podA, httpHeaders("200"))

	// Requests end after stallDuration since dispatch, while the endpoint progressed within stallDuration.
	clock.advance(2 * time.Second)
	end(t, f, "r1", podA, httpHeaders("200"), fwkrh.TerminationCauseClientDisconnect)
	end(t, f, "r2", podA, httpHeaders("200"), fwkrh.TerminationCauseClientDisconnect)

	clock.advance(time.Hour)
	assert.Equal(t, []string{"a", "b"}, kept(t, f))
}

func TestNonSilentTerminationsDoNotAddStallStrike(t *testing.T) {
	tests := []struct {
		name    string
		headers map[string]string
		cause   fwkrh.TerminationCause
	}{
		{name: "natural_400", headers: httpHeaders("400"), cause: fwkrh.TerminationCauseNatural},
		{name: "natural_500", headers: httpHeaders("500"), cause: fwkrh.TerminationCauseNatural},
		{name: "natural_504", headers: httpHeaders("504"), cause: fwkrh.TerminationCauseNatural},
		{name: "flow_control_evicted", headers: httpHeaders("200"), cause: fwkrh.TerminationCauseEvicted},
		{name: "error_status_disconnect", headers: httpHeaders("500"), cause: fwkrh.TerminationCauseClientDisconnect},
		{name: "grpc_error_disconnect", headers: grpcStreamHeaders("14"), cause: fwkrh.TerminationCauseClientDisconnect},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			f, clock := newStallFilter(t, parameters{ResponseFailureThreshold: intPtr(0)})
			for _, reqID := range []string{"r1", "r2"} {
				dispatch(t, f, reqID, podA)
				clock.advance(stallDuration)
				end(t, f, reqID, podA, tt.headers, tt.cause)
			}
			assert.Equal(t, []string{"a", "b"}, kept(t, f))
			assert.Empty(t, f.tracker.endpoints[podA.ID].silentStalls)
		})
	}
}

func TestSilentStallStrikesExpireAndAreBounded(t *testing.T) {
	t.Run("expires_in_evaluate", func(t *testing.T) {
		f, clock := newStallFilter(t, parameters{})
		dispatch(t, f, "r1", podA)
		clock.advance(stallDuration)
		end(t, f, "r1", podA, httpHeaders("200"), fwkrh.TerminationCauseClientDisconnect)

		// After 2*stallDuration, the strike from r1 expires before r2 ages.
		clock.advance(stallDuration)
		dispatch(t, f, "r2", podA)
		clock.advance(stallDuration)
		assert.Equal(t, []string{"a", "b"}, kept(t, f), "expired strike cannot combine with one aged request")
		assert.Empty(t, f.tracker.endpoints[podA.ID].silentStalls)
	})

	t.Run("expires_in_prune_pending", func(t *testing.T) {
		f, clock := newStallFilter(t, parameters{})
		dispatch(t, f, "r1", podA)
		clock.advance(stallDuration)
		end(t, f, "r1", podA, httpHeaders("200"), fwkrh.TerminationCauseClientDisconnect)
		require.Len(t, f.tracker.endpoints[podA.ID].silentStalls, 1)

		clock.advance(2 * stallDuration)
		f.tracker.prunePending(clock.now(), time.Hour)
		assert.Empty(t, f.tracker.endpoints[podA.ID].silentStalls)
	})

	t.Run("bounded_under_ejection_cap_and_ignored_when_poll_unhealthy", func(t *testing.T) {
		f, clock := newStallFilter(t, parameters{MaxEjectionPercent: intPtr(50), StallMinRequests: intPtr(2)})
		failResponses(t, f, podB)
		require.Equal(t, []string{"a"}, kept(t, f))

		// End 5 concurrent requests at the same timestamp so all 5 are within
		// strikeTTL and the cap at stallMinRequests (2) must evict older entries.
		for i := range 5 {
			prefill := &fwkdl.EndpointMetadata{
				ID: id(fmt.Sprintf("prefill-%d", i)), Address: fmt.Sprintf("10.0.1.%d", i+1), Port: "8000",
			}
			req := pdRequest(podA, prefill)
			req.RequestID = fmt.Sprintf("r%d", i)
			f.ResponseHeader(t.Context(), req, &fwkrh.Response{
				RequestID: req.RequestID,
				Headers:   pdStreamHeaders("200", routing.StageNonePrefilled),
			}, podA)
		}
		clock.advance(stallDuration)
		for i := range 5 {
			end(t, f, fmt.Sprintf("r%d", i), podA, pdStreamHeaders("200", routing.StageNonePrefilled),
				fwkrh.TerminationCauseClientDisconnect)
		}
		strikes := f.tracker.endpoints[podA.ID].silentStalls
		require.Len(t, strikes, 2, "strikes are capped at stallMinRequests")
		assert.Equal(t, id("prefill-3"), strikes[0].peer)
		assert.Equal(t, id("prefill-4"), strikes[1].peer)

		// Mark podA poll-unhealthy and confirm further silent timeouts are ignored.
		attrs := fwkdl.NewAttributes()
		attrs.Put(fwkdl.PollStatusDataKey(sourcemetrics.MetricsDataSourceType), failing(3, clock.now().Add(-time.Minute)))
		f.Filter(t.Context(), nil, []fwksched.Endpoint{
			fwksched.NewEndpoint(podA, fwkdl.NewMetrics(), attrs),
			endpointAt("b", podB.Address),
		})
		f.tracker.endpoints[podA.ID].clearSilentStalls()
		dispatch(t, f, "excluded-r1", podA)
		clock.advance(stallDuration)
		end(t, f, "excluded-r1", podA, httpHeaders("200"), fwkrh.TerminationCauseClientDisconnect)
		assert.Empty(t, f.tracker.endpoints[podA.ID].silentStalls, "excluded endpoints do not accumulate strikes")
	})
}

func TestReadmissionClearsSilentStallStrikes(t *testing.T) {
	f, clock := newStallFilter(t, parameters{})
	dispatch(t, f, "r1", podA)
	dispatch(t, f, "r2", podA)
	clock.advance(stallDuration)
	end(t, f, "r1", podA, httpHeaders("200"), fwkrh.TerminationCauseClientDisconnect)
	end(t, f, "r2", podA, httpHeaders("200"), fwkrh.TerminationCauseClientDisconnect)
	require.Equal(t, []string{"b"}, kept(t, f))

	clock.advance(defaultEjectionDuration)
	require.Equal(t, []string{"a", "b"}, kept(t, f))
	clock.advance(time.Hour)
	assert.Equal(t, []string{"a", "b"}, kept(t, f),
		"prior strikes do not re-eject after readmission")
}

func TestDisaggregatedStallEjectionLogsPrefillPeers(t *testing.T) {
	var lines []string
	logger := funcr.New(func(_, args string) { lines = append(lines, args) }, funcr.Options{})
	ctx := log.IntoContext(t.Context(), logger)
	f, clock := newStallFilter(t, parameters{})
	candidates := []fwksched.Endpoint{endpointAt("a", podA.Address), endpointAt("b", podB.Address)}
	prefillA := &fwkdl.EndpointMetadata{ID: id("prefill-a"), Address: "10.0.0.3", Port: "8000"}
	prefillB := &fwkdl.EndpointMetadata{ID: id("prefill-b"), Address: "10.0.0.4", Port: "8000"}

	for _, pair := range []struct {
		reqID   string
		prefill *fwkdl.EndpointMetadata
	}{
		{"r1", prefillB},
		{"r2", prefillA},
	} {
		req := pdRequest(podA, pair.prefill)
		req.RequestID = pair.reqID
		f.ResponseHeader(ctx, req, &fwkrh.Response{
			RequestID: pair.reqID,
			Headers:   pdStreamHeaders("200", routing.StageNonePrefilled),
		}, podA)
	}

	clock.advance(stallDuration)
	f.Filter(ctx, nil, candidates)
	require.Len(t, lines, 1)
	assert.Contains(t, lines[0], "made no progress while requests waited on it, ejecting it")
	assert.Contains(t, lines[0], `"prefillPeers"=["default/prefill-a" "default/prefill-b"]`)

	// Silent-timeout PD ejection also logs paired prefill peers.
	clock.advance(defaultEjectionDuration)
	f.Filter(ctx, nil, candidates)
	req1 := pdRequest(podA, prefillA)
	req1.RequestID = "r3"
	req2 := pdRequest(podA, prefillA)
	req2.RequestID = "r4"
	f.ResponseHeader(ctx, req1, &fwkrh.Response{RequestID: "r3", Headers: pdStreamHeaders("200", routing.StageNonePrefilled)}, podA)
	f.ResponseHeader(ctx, req2, &fwkrh.Response{RequestID: "r4", Headers: pdStreamHeaders("200", routing.StageNonePrefilled)}, podA)
	clock.advance(stallDuration)
	end(t, f, "r3", podA, pdStreamHeaders("200", routing.StageNonePrefilled), fwkrh.TerminationCauseClientDisconnect)
	end(t, f, "r4", podA, pdStreamHeaders("200", routing.StageNonePrefilled), fwkrh.TerminationCauseClientDisconnect)

	f.Filter(ctx, nil, candidates)
	require.Len(t, lines, 3)
	assert.Contains(t, lines[2], `"silentStalls"=2`)
	assert.Contains(t, lines[2], `"prefillPeers"=["default/prefill-a"]`)
}

// TestProgressOfUntrackedRequestsCounts covers output of a request the filter
// does not track, such as a disaggregated one: it still shows that the
// endpoint works.
func TestProgressOfUntrackedRequestsCounts(t *testing.T) {
	f, clock := newStallFilter(t, parameters{})
	dispatch(t, f, "r1", podA)
	dispatch(t, f, "r2", podA)

	clock.advance(4 * time.Second)
	chunk(t, f, "untracked", podA, httpHeaders("200"))

	clock.advance(time.Second)
	assert.Equal(t, []string{"a", "b"}, kept(t, f))
}

// TestStallReadmission covers an endpoint that stays stalled: the requests that
// waited before its readmission cannot eject it again, the requests sent to it
// after can, and the second ejection lasts longer.
func TestStallReadmission(t *testing.T) {
	f, clock := newStallFilter(t, parameters{})
	stall(t, f, clock, podA, "r")
	require.Equal(t, []string{"b"}, kept(t, f))

	// A request the fail-open sends while the endpoint is ejected.
	dispatch(t, f, "r3", podA)
	clock.advance(defaultEjectionDuration)
	require.Equal(t, []string{"a", "b"}, kept(t, f), "r1, r2 and r3 waited before the readmission")
	assert.InDelta(t, 1, counterValue(t, readmissions, "health", reasonStall), 0)
	assert.InDelta(t, 0, counterValue(t, readmissions, "health", reasonResponse), 0)

	dispatch(t, f, "r4", podA)
	dispatch(t, f, "r5", podA)
	header(t, f, "r4", podA, httpHeaders("200"))
	clock.advance(stallDuration)
	require.Equal(t, []string{"b"}, kept(t, f), "r4 and r5 stalled after the readmission")

	clock.advance(2*defaultEjectionDuration - time.Millisecond)
	require.Equal(t, []string{"b"}, kept(t, f),
		"the second ejection lasts twice as long, since a header shows nothing about a stalled endpoint")
	clock.advance(time.Millisecond)
	assert.Equal(t, []string{"a", "b"}, kept(t, f))
}

func TestProgressResetsStallBackoff(t *testing.T) {
	f, clock := newStallFilter(t, parameters{})
	stall(t, f, clock, podA, "r")
	require.Equal(t, []string{"b"}, kept(t, f))
	clock.advance(defaultEjectionDuration)
	require.Equal(t, []string{"a", "b"}, kept(t, f))

	dispatch(t, f, "r3", podA)
	chunk(t, f, "r3", podA, httpHeaders("200"))
	stall(t, f, clock, podA, "s")
	require.Equal(t, []string{"b"}, kept(t, f))

	clock.advance(defaultEjectionDuration)
	assert.Equal(t, []string{"a", "b"}, kept(t, f), "the output of r3 reset the backoff")
}

func TestProgressDuringStallEjectionKeepsIt(t *testing.T) {
	f, clock := newStallFilter(t, parameters{})
	stall(t, f, clock, podA, "r")
	require.Equal(t, []string{"b"}, kept(t, f))

	clock.advance(time.Second)
	end(t, f, "r1", podA, httpHeaders("200"), fwkrh.TerminationCauseNatural)
	end(t, f, "r2", podA, httpHeaders("200"), fwkrh.TerminationCauseNatural)
	clock.advance(defaultEjectionDuration - time.Second - time.Millisecond)
	require.Equal(t, []string{"b"}, kept(t, f), "progress during the ejection does not end it")

	clock.advance(time.Millisecond)
	require.Equal(t, []string{"a", "b"}, kept(t, f))
	stall(t, f, clock, podA, "s")
	require.Equal(t, []string{"b"}, kept(t, f))
	clock.advance(defaultEjectionDuration)
	assert.Equal(t, []string{"b"}, kept(t, f), "progress during the ejection did not reset the backoff")
}

func TestStallEjectionCappedAtMaxEjectionDuration(t *testing.T) {
	f, clock := newStallFilter(t, parameters{MaxEjectionDuration: durationPtr(45 * time.Second)})
	stall(t, f, clock, podA, "r")
	require.Equal(t, []string{"b"}, kept(t, f))
	clock.advance(defaultEjectionDuration)
	require.Equal(t, []string{"a", "b"}, kept(t, f))

	stall(t, f, clock, podA, "s")
	require.Equal(t, []string{"b"}, kept(t, f))
	clock.advance(45*time.Second - time.Millisecond)
	require.Equal(t, []string{"b"}, kept(t, f))
	clock.advance(time.Millisecond)
	assert.Equal(t, []string{"a", "b"}, kept(t, f))
}

// TestStallThenResponseEjectionSharesBackoff covers an endpoint that stalls,
// then fails its responses after its readmission: the response ejection
// continues the backoff, and a successful status after it resets the backoff.
func TestStallThenResponseEjectionSharesBackoff(t *testing.T) {
	f, clock := newStallFilter(t, parameters{})
	stall(t, f, clock, podA, "r")
	require.Equal(t, []string{"b"}, kept(t, f))
	clock.advance(defaultEjectionDuration)
	require.Equal(t, []string{"a", "b"}, kept(t, f))

	failResponses(t, f, podA)
	clock.advance(2*defaultEjectionDuration - time.Millisecond)
	require.Equal(t, []string{"b"}, kept(t, f), "the response ejection is the second ejection")
	clock.advance(time.Millisecond)
	require.Equal(t, []string{"a", "b"}, kept(t, f))
	assert.InDelta(t, 1, counterValue(t, readmissions, "health", reasonResponse), 0)

	header(t, f, "", podA, httpHeaders("200"))
	failResponses(t, f, podA)
	clock.advance(defaultEjectionDuration)
	assert.Equal(t, []string{"a", "b"}, kept(t, f), "the 200 after a response ejection reset the backoff")
}

// TestResponseThenStallEjectionSharesBackoff covers an endpoint that fails its
// responses, then stalls after its readmission: the requests the fail-open
// sent during the response ejection do not count, and the stall ejection
// continues the backoff.
func TestResponseThenStallEjectionSharesBackoff(t *testing.T) {
	f, clock := newStallFilter(t, parameters{})
	failResponses(t, f, podA)
	require.Equal(t, []string{"b"}, kept(t, f))
	dispatch(t, f, "r1", podA)
	dispatch(t, f, "r2", podA)
	clock.advance(defaultEjectionDuration)
	require.Equal(t, []string{"a", "b"}, kept(t, f), "r1 and r2 waited before the readmission")

	stall(t, f, clock, podA, "s")
	require.Equal(t, []string{"b"}, kept(t, f))
	clock.advance(2*defaultEjectionDuration - time.Millisecond)
	require.Equal(t, []string{"b"}, kept(t, f), "the stall ejection is the second ejection")
	clock.advance(time.Millisecond)
	assert.Equal(t, []string{"a", "b"}, kept(t, f))
	assert.InDelta(t, 1, counterValue(t, readmissions, "health", reasonResponse), 0)
	assert.InDelta(t, 1, counterValue(t, readmissions, "health", reasonStall), 0)
}

func TestStallSharesMaxEjectionPercent(t *testing.T) {
	f, clock := newStallFilter(t, parameters{MaxEjectionPercent: intPtr(50)})
	dispatch(t, f, "a1", podA)
	dispatch(t, f, "a2", podA)
	dispatch(t, f, "b1", podB)
	dispatch(t, f, "b2", podB)
	clock.advance(stallDuration)
	assert.Len(t, kept(t, f), 1, "one of two endpoints is half the pool")
	assert.InDelta(t, 1, counterValue(t, ejections, "health", reasonStall), 0)
}

// TestCappedStallEjectsOnceAnotherEjectionEnds covers a stalled endpoint that
// a response ejection keeps in the pool through maxEjectionPercent: it is
// ejected on the first evaluation after the response ejection ends.
func TestCappedStallEjectsOnceAnotherEjectionEnds(t *testing.T) {
	f, clock := newStallFilter(t, parameters{MaxEjectionPercent: intPtr(50)})
	dispatch(t, f, "a0", podA)
	failResponses(t, f, podB)
	require.Equal(t, []string{"a"}, kept(t, f))

	stall(t, f, clock, podA, "a")
	require.Equal(t, []string{"a"}, kept(t, f), "the response ejection of b fills the cap")

	clock.advance(defaultEjectionDuration - stallDuration)
	assert.Equal(t, []string{"b"}, kept(t, f), "a is ejected once the ejection of b ends")
}

func TestStallFailOpen(t *testing.T) {
	f, clock := newStallFilter(t, parameters{})
	stall(t, f, clock, podA, "r")

	assert.Equal(t, []string{"a"}, kept(t, f, endpointAt("a", podA.Address)), "the only candidate is kept")
	assert.InDelta(t, 1, counterValue(t, failOpens, "health"), 0)
}

func TestRecreatedEndpointDropsWaitingRequests(t *testing.T) {
	f, clock := newStallFilter(t, parameters{})
	dispatch(t, f, "r1", podA)
	dispatch(t, f, "r2", podA)
	clock.advance(time.Hour)

	recreated := endpointAt("a", "10.0.0.9")
	b := endpointAt("b", podB.Address)
	require.Equal(t, []string{"a", "b"}, kept(t, f, recreated, b),
		"the requests waited on the endpoint's previous address")

	podARecreated := &fwkdl.EndpointMetadata{ID: podA.ID, Address: "10.0.0.9", Port: podA.Port}
	dispatch(t, f, "s1", podARecreated)
	dispatch(t, f, "s2", podARecreated)
	clock.advance(stallDuration - time.Millisecond)
	end(t, f, "r1", podA, httpHeaders("200"), fwkrh.TerminationCauseNatural)
	clock.advance(time.Millisecond)
	assert.Equal(t, []string{"b"}, kept(t, f, recreated, b), "output from the previous address is not progress")
}

// TestPollRecoveryClearsWaitingRequests covers an endpoint whose polls failed
// while requests waited on it: once its polls recover, those requests cannot
// stall-eject it on their own.
func TestPollRecoveryClearsWaitingRequests(t *testing.T) {
	f, clock := newStallFilter(t, parameters{})
	polled := func(status *fwkdl.PollStatus) fwksched.Endpoint {
		attrs := fwkdl.NewAttributes()
		if status != nil {
			attrs.Put(fwkdl.PollStatusDataKey(sourcemetrics.MetricsDataSourceType), status)
		}
		return fwksched.NewEndpoint(podA, fwkdl.NewMetrics(), attrs)
	}
	b := endpointAt("b", podB.Address)
	dispatch(t, f, "r1", podA)
	dispatch(t, f, "r2", podA)
	clock.advance(time.Second)
	require.Equal(t, []string{"b"}, kept(t, f, polled(failing(3, clock.now().Add(-time.Minute))), b))

	clock.advance(time.Hour)
	assert.Equal(t, []string{"a", "b"}, kept(t, f, polled(nil), b), "r1 and r2 waited before the poll recovery")
	assert.InDelta(t, 0, counterValue(t, ejections, "health", reasonStall), 0)
}

func TestPrunePendingDropsRequestsNeverEnded(t *testing.T) {
	f, clock := newStallFilter(t, parameters{})
	dispatch(t, f, "r1", podA)
	dispatch(t, f, "r2", podA)
	clock.advance(time.Second)
	dispatch(t, f, "r3", podA)

	clock.advance(time.Hour)
	f.tracker.prunePending(clock.now(), time.Hour)
	assert.Len(t, f.tracker.endpoints[podA.ID].pending, 1, "only r3 is younger than the TTL")
	assert.Equal(t, []string{"a", "b"}, kept(t, f), "one waiting request is below stallMinRequests")
}

func TestStallHealthDisabledRecordsNothing(t *testing.T) {
	f, clock := newTestFilter(t, parameters{})
	dispatch(t, f, "r1", podA)
	dispatch(t, f, "r2", podA)
	chunk(t, f, "r1", podA, httpHeaders("200"))
	require.Empty(t, f.tracker.endpoints)

	clock.advance(time.Hour)
	assert.Equal(t, []string{"a", "b"}, kept(t, f))
}

func TestPreRequestSkipsUnroutedRequests(t *testing.T) {
	f, _ := newStallFilter(t, parameters{})
	require.NoError(t, f.PreRequest(t.Context(), nil, result(podA)))
	require.NoError(t, f.PreRequest(t.Context(), &fwksched.InferenceRequest{}, result(podA)))
	require.NoError(t, f.PreRequest(t.Context(), &fwksched.InferenceRequest{RequestID: "r1"}, nil))
	require.NoError(t, f.PreRequest(t.Context(), &fwksched.InferenceRequest{RequestID: "r2"}, &fwksched.SchedulingResult{}))
	f.ResponseBody(t.Context(), nil, &fwkrh.Response{RequestID: "r3", EndOfStream: true}, nil)
	assert.Empty(t, f.tracker.endpoints)
}

// TestResponseWithoutRequestIDUsesRequest covers a response record that
// carries no request ID: the request's ID identifies what ended.
func TestResponseWithoutRequestIDUsesRequest(t *testing.T) {
	f, clock := newStallFilter(t, parameters{})
	dispatch(t, f, "r1", podA)
	dispatch(t, f, "r2", podA)
	for _, requestID := range []string{"r1", "r2"} {
		f.ResponseBody(t.Context(), &fwksched.InferenceRequest{RequestID: requestID},
			&fwkrh.Response{EndOfStream: true, TerminationCause: fwkrh.TerminationCauseClientDisconnect}, podA)
	}

	clock.advance(time.Hour)
	assert.Equal(t, []string{"a", "b"}, kept(t, f))
}

func TestStallTransitionsLogOnceAtInfo(t *testing.T) {
	var lines []string
	logger := funcr.New(func(_, args string) { lines = append(lines, args) }, funcr.Options{})
	ctx := log.IntoContext(t.Context(), logger)
	f, clock := newStallFilter(t, parameters{})
	candidates := []fwksched.Endpoint{endpointAt("a", podA.Address), endpointAt("b", podB.Address)}
	filter := func() {
		for range 3 {
			f.Filter(ctx, nil, candidates)
		}
	}

	dispatch(t, f, "r0", podA)
	stall(t, f, clock, podA, "r")
	filter()
	require.Len(t, lines, 1)
	assert.Contains(t, lines[0], "made no progress while requests waited on it, ejecting it")
	assert.Contains(t, lines[0], `"pendingRequests"=3`, "the log counts every waiting request")

	clock.advance(defaultEjectionDuration)
	filter()
	require.Len(t, lines, 2)
	assert.Contains(t, lines[1], "ejection expired")
	assert.Contains(t, lines[1], `"reason"="stall"`)
}

// TestStallConcurrentAccess runs every hook from several goroutines at once
// under the race detector.
func TestStallConcurrentAccess(t *testing.T) {
	f, err := NewEndpointHealthFilter("health", parameters{StallDuration: durationPtr(time.Millisecond)})
	require.NoError(t, err)
	resetMetrics()
	t.Cleanup(resetMetrics)
	candidates := []fwksched.Endpoint{endpointAt("a", podA.Address), endpointAt("b", podB.Address)}
	targets := []*fwkdl.EndpointMetadata{podA, podB}
	ctx := t.Context()

	var wg sync.WaitGroup
	for worker := range 8 {
		wg.Go(func() {
			for i := range 200 {
				requestID := fmt.Sprintf("w%d-r%d", worker, i)
				target := targets[i%len(targets)]
				_ = f.PreRequest(ctx, &fwksched.InferenceRequest{RequestID: requestID}, result(target))
				f.Filter(ctx, nil, candidates)
				f.ResponseHeader(ctx, nil, &fwkrh.Response{RequestID: requestID, Headers: httpHeaders("200")}, target)
				f.ResponseBody(ctx, nil, &fwkrh.Response{RequestID: requestID, Headers: httpHeaders("200")}, target)
				if i%3 == 0 {
					f.ResponseBody(ctx, nil, &fwkrh.Response{RequestID: requestID, Headers: httpHeaders("200"),
						EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural}, target)
				}
			}
		})
	}
	wg.Go(func() {
		for range 200 {
			f.tracker.prune([]fwkdl.ID{podA.ID, podB.ID})
			f.tracker.prunePending(time.Now(), time.Millisecond)
		}
	})
	wg.Wait()

	excluded := 0
	for _, st := range f.tracker.endpoints {
		if st.excluded() {
			excluded++
		}
	}
	assert.Equal(t, excluded, f.tracker.excluded, "the excluded count matches the endpoint states")
}

func TestBodyProgress(t *testing.T) {
	tests := []struct {
		name     string
		response fwkrh.Response
		want     bool
	}{
		{"chunk_of_successful_response", fwkrh.Response{Headers: httpHeaders("200")}, true},
		{"chunk_of_failed_response", fwkrh.Response{Headers: httpHeaders("503")}, false},
		{"chunk_without_status", fwkrh.Response{}, false},
		{"completed_successful_response",
			fwkrh.Response{Headers: httpHeaders("201"), EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural}, true},
		{"completed_failed_response",
			fwkrh.Response{Headers: httpHeaders("500"), EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural}, false},
		{"disconnected_stream",
			fwkrh.Response{Headers: httpHeaders("200"), EndOfStream: true, TerminationCause: fwkrh.TerminationCauseClientDisconnect}, false},
		{"grpc_message_before_status", fwkrh.Response{Headers: grpcStreamHeaders("")}, true},
		{"grpc_message_after_failed_status", fwkrh.Response{Headers: grpcStreamHeaders("14")}, false},
		{"grpc_message_of_failed_http_response", fwkrh.Response{Headers: map[string]string{
			reqcommon.HeaderContentType: grpcframe.MediaType, reqcommon.PseudoHeaderStatus: "503"}}, false},
		{"grpc_stream_completed_ok",
			fwkrh.Response{Headers: grpcStreamHeaders(grpcframe.StatusOK), EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural}, true},
		{"grpc_stream_completed_with_failed_status",
			fwkrh.Response{Headers: grpcStreamHeaders("14"), EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural}, false},
		{"grpc_stream_completed_without_status",
			fwkrh.Response{Headers: grpcStreamHeaders(""), EndOfStream: true, TerminationCause: fwkrh.TerminationCauseNatural}, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, bodyProgress(&tt.response))
		})
	}
}

// healthyPool returns a filter, and the candidates and targets of a pool of
// size endpoints with one request in flight on each. Every endpoint has the
// poll status that a failed poll leaves behind once polls succeed again.
func healthyPool(tb testing.TB, size int, params parameters) (*EndpointHealthFilter, []fwksched.Endpoint, []*fwkdl.EndpointMetadata) {
	tb.Helper()
	resetMetrics()
	tb.Cleanup(resetMetrics)
	f, err := NewEndpointHealthFilter("health", params)
	require.NoError(tb, err)
	candidates := make([]fwksched.Endpoint, size)
	targets := make([]*fwkdl.EndpointMetadata, size)
	for i := range size {
		targets[i] = &fwkdl.EndpointMetadata{
			ID: id(fmt.Sprintf("pod%d", i)), Address: fmt.Sprintf("10.0.0.%d", i+1), Port: "8000",
		}
		candidates[i] = fwksched.NewEndpoint(targets[i], fwkdl.NewMetrics(), fwkdl.NewAttributes())
		candidates[i].Put(f.pollStatusKey, &fwkdl.PollStatus{})
		request := &fwksched.InferenceRequest{RequestID: fmt.Sprintf("r%d", i)}
		require.NoError(tb, f.PreRequest(tb.Context(), request, result(targets[i])))
	}
	return f, candidates, targets
}

// chunkResponse returns an intermediate body chunk of a successful response
// that the proxy reports target served.
func chunkResponse(requestID string, target *fwkdl.EndpointMetadata) *fwkrh.Response {
	return &fwkrh.Response{RequestID: requestID, Headers: httpHeaders("200"), ReqMetadata: servedBy(target)}
}

// BenchmarkResponseBodyChunk measures stall health's cost per response body
// chunk of one stream.
func BenchmarkResponseBodyChunk(b *testing.B) {
	f, _, targets := healthyPool(b, 30, parameters{StallDuration: durationPtr(stallDuration)})
	ctx := log.IntoContext(b.Context(), logr.Discard())
	response := chunkResponse("r0", targets[0])
	b.ReportAllocs()
	for b.Loop() {
		f.ResponseBody(ctx, nil, response, targets[0])
	}
}

// BenchmarkResponseBodyChunkParallel measures stall health's cost per response
// body chunk with GOMAXPROCS streams delivering chunks at once, each on its
// own endpoint.
func BenchmarkResponseBodyChunkParallel(b *testing.B) {
	f, _, targets := healthyPool(b, 30, parameters{StallDuration: durationPtr(stallDuration)})
	ctx := log.IntoContext(b.Context(), logr.Discard())
	var next atomic.Int64
	b.ReportAllocs()
	b.RunParallel(func(pb *testing.PB) {
		i := int(next.Add(1)) % len(targets)
		response := chunkResponse(fmt.Sprintf("r%d", i), targets[i])
		for pb.Next() {
			f.ResponseBody(ctx, nil, response, targets[i])
		}
	})
}

// streamChunks delivers response body chunks from the given number of streams
// without pause until the benchmark ends.
func streamChunks(b *testing.B, f *EndpointHealthFilter, targets []*fwkdl.EndpointMetadata, streams int) {
	b.Helper()
	ctx := log.IntoContext(b.Context(), logr.Discard())
	stop := make(chan struct{})
	var wg sync.WaitGroup
	for i := range streams {
		target := targets[i%len(targets)]
		response := chunkResponse(fmt.Sprintf("r%d", i%len(targets)), target)
		wg.Go(func() {
			for {
				select {
				case <-stop:
					return
				default:
					f.ResponseBody(ctx, nil, response, target)
				}
			}
		})
	}
	b.Cleanup(func() {
		close(stop)
		wg.Wait()
	})
}

// BenchmarkFilter measures Filter over a pool of 30 endpoints, alone and while
// 64 streams deliver response body chunks without pause.
func BenchmarkFilter(b *testing.B) {
	for _, streams := range []int{0, 64} {
		b.Run(fmt.Sprintf("streams_%d", streams), func(b *testing.B) {
			f, candidates, targets := healthyPool(b, 30, parameters{StallDuration: durationPtr(stallDuration)})
			ctx := log.IntoContext(b.Context(), logr.Discard())
			streamChunks(b, f, targets, streams)
			for b.Loop() {
				f.Filter(ctx, nil, candidates)
			}
		})
	}
}

// BenchmarkResponseStatus measures a read of the ResponseStatus of a pool of 30
// endpoints, three of them failing, alone and while 64 streams deliver response
// body chunks without pause.
func BenchmarkResponseStatus(b *testing.B) {
	for _, streams := range []int{0, 64} {
		b.Run(fmt.Sprintf("streams_%d", streams), func(b *testing.B) {
			f, _, targets := healthyPool(b, 30, parameters{StallDuration: durationPtr(stallDuration)})
			pool := joinPool(b, f, targets...)
			for _, target := range targets[:3] {
				failResponses(b, f, target)
			}
			streamChunks(b, f, targets, streams)
			b.ReportAllocs()
			for b.Loop() {
				for _, ep := range pool {
					ep.GetAttributes().(attributePeeker).Peek(f.responseStatusKey)
				}
			}
		})
	}
}

// BenchmarkHealthyRequestsParallel measures what the default parameters cost a
// request on a healthy pool, one scheduling cycle and one response, with
// GOMAXPROCS requests at once.
func BenchmarkHealthyRequestsParallel(b *testing.B) {
	for _, size := range []int{30, 100} {
		b.Run(fmt.Sprintf("endpoints_%d", size), func(b *testing.B) {
			f, candidates, targets := healthyPool(b, size, parameters{})
			ctx := log.IntoContext(b.Context(), logr.Discard())
			response := &fwkrh.Response{Headers: httpHeaders("200")}
			var next atomic.Int64
			b.ReportAllocs()
			b.RunParallel(func(pb *testing.PB) {
				target := targets[int(next.Add(1))%len(targets)]
				for pb.Next() {
					f.Filter(ctx, nil, candidates)
					f.ResponseHeader(ctx, nil, response, target)
				}
			})
		})
	}
}

func TestResponseStatusEndsWithAWorkingResponseAfterAStallEjection(t *testing.T) {
	f, clock := newStallFilter(t, parameters{})
	ep := joinPool(t, f, podA)[0]
	failResponses(t, f, podA)
	clock.advance(defaultEjectionDuration)
	require.Equal(t, []string{"a", "b"}, kept(t, f), "the response ejection ended")
	stall(t, f, clock, podA, "r")
	require.Equal(t, []string{"b"}, kept(t, f))
	clock.advance(2 * defaultEjectionDuration)
	require.Equal(t, []string{"a", "b"}, kept(t, f), "the stall ejection ended")
	failures, _ := publishedRun(f, ep)
	require.Equal(t, defaultResponseFailureThreshold, failures, "neither ejection ends the run")

	header(t, f, "", podA, httpHeaders("200"))

	failures, _ = publishedRun(f, ep)
	assert.Zero(t, failures)
}
