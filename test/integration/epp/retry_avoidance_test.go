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

package epp

import (
	"context"
	"fmt"
	"strings"
	"testing"
	"time"

	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	envoyTypePb "github.com/envoyproxy/go-control-plane/envoy/type/v3"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	fwkepp "github.com/llm-d/llm-d-router/test/framework/epp"
	eppharness "github.com/llm-d/llm-d-router/test/framework/epp/harness"
)

const retryAvoidanceConfigBase = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
  - type: openai-parser
  - type: mock-metrics-source
  - type: random-picker
  - type: utilization-detector
    parameters:
      metricsStalenessThreshold: 1h
  - type: retry-avoidance-filter
    name: retry
    parameters:
      sources:
      - %s
      recordDisconnects: %t
requestHandler:
  parsers:
  - pluginRef: openai-parser
dataLayer:
  injectDefaults: false
  sources:
  - pluginRef: mock-metrics-source
flowControl:
  saturationDetector:
    pluginRef: utilization-detector
schedulingProfiles:
  - name: default
    plugins:
    - pluginRef: retry
    - pluginRef: random-picker
`

func retryFailures(t *testing.T, reason string) float64 {
	t.Helper()
	return gatheredValue(t, "llm_d_epp_retry_avoidance_failures_total", map[string]string{"plugin_name": "retry", "reason": reason})
}

// sendAttempt sends one attempt of the request whose x-request-id is key, and
// returns its stream and the endpoint the EPP picked.
func sendAttempt(ctx context.Context, t *testing.T, h *eppharness.TestHarness, key string) (extProcPb.ExternalProcessor_ProcessClient, string) {
	t.Helper()
	return sendAttemptWithHeaders(ctx, t, h, map[string]string{reqcommon.RequestIDHeaderKey: key})
}

// sendAttemptWithHeaders sends one attempt carrying the given extra request
// headers, and returns its stream and the endpoint the EPP picked.
func sendAttemptWithHeaders(ctx context.Context, t *testing.T, h *eppharness.TestHarness,
	headers map[string]string) (extProcPb.ExternalProcessor_ProcessClient, string) {
	t.Helper()
	client, err := extProcPb.NewExternalProcessorClient(h.GRPCConn()).Process(ctx)
	require.NoError(t, err)
	for _, req := range newRoutedRequest(headers) {
		require.NoError(t, client.Send(req))
	}
	headersResp, err := client.Recv()
	require.NoError(t, err)
	endpoint := headerValue(headersResp.GetRequestHeaders().GetResponse().GetHeaderMutation().GetSetHeaders(), metadata.DestinationEndpointKey)
	require.NotEmpty(t, endpoint, "request headers response must set the destination endpoint")
	_, err = client.Recv()
	require.NoError(t, err)
	return client, endpoint
}

// TestRetryAvoidance_RetryOfAbandonedAttemptGoesElsewhere abandons the first
// attempt of each request before any response, as a client whose deadline
// passed does, and checks that the retry, carrying the same x-request-id, is
// sent to another endpoint. With four endpoints and a random picker, about one
// retry in four would return to the same endpoint without the filter.
func TestRetryAvoidance_RetryOfAbandonedAttemptGoesElsewhere(t *testing.T) {
	h, _, _ := setupHealthHarness(t, fmt.Sprintf(retryAvoidanceConfigBase, "header: x-request-id", true))

	const requests = 30
	before := retryFailures(t, "disconnect")
	for i := range requests {
		key := fmt.Sprintf("retry-abandoned-%d", i)
		ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
		_, first := sendAttempt(ctx, t, h, key)
		cancel()
		require.Eventually(t, func() bool {
			return retryFailures(t, "disconnect") == before+float64(i+1)
		}, 10*time.Second, time.Millisecond, "the abandoned attempt was not recorded")

		ctx, cancel = context.WithTimeout(t.Context(), 10*time.Second)
		client, retry := sendAttempt(ctx, t, h, key)
		answer(t, client, "200")
		cancel()
		assert.NotEqual(t, first, retry, "request %d was retried on the endpoint its first attempt was abandoned on", i)
	}
}

// TestRetryAvoidance_RetryOfFailedAttemptGoesElsewhere answers the first
// attempt of each request with 503 and checks that the retry is sent to
// another endpoint.
func TestRetryAvoidance_RetryOfFailedAttemptGoesElsewhere(t *testing.T) {
	h, _, _ := setupHealthHarness(t, fmt.Sprintf(retryAvoidanceConfigBase, "header: x-request-id", false))

	const requests = 30
	before := retryFailures(t, "status")
	for i := range requests {
		key := fmt.Sprintf("retry-failed-%d", i)
		ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
		client, first := sendAttempt(ctx, t, h, key)
		answer(t, client, "503")
		cancel()
		require.Eventually(t, func() bool {
			return retryFailures(t, "status") == before+float64(i+1)
		}, 10*time.Second, time.Millisecond, "the failed attempt was not recorded")

		ctx, cancel = context.WithTimeout(t.Context(), 10*time.Second)
		client, retry := sendAttempt(ctx, t, h, key)
		answer(t, client, "200")
		cancel()
		assert.NotEqual(t, first, retry, "request %d was retried on the endpoint that failed its first attempt", i)
	}
}

// TestRetryAvoidance_RejectsRequestAfterInternalErrors answers two attempts of
// a request with 500 on two endpoints and checks that the EPP rejects the
// third attempt, while it still routes another request.
func TestRetryAvoidance_RejectsRequestAfterInternalErrors(t *testing.T) {
	config := strings.Replace(fmt.Sprintf(retryAvoidanceConfigBase, "header: x-request-id", false),
		"recordDisconnects: false", "rejectAfterInternalErrors: 2", 1)
	h, _, _ := setupHealthHarness(t, config)
	ctx, cancel := context.WithTimeout(t.Context(), 30*time.Second)
	defer cancel()

	const key = "retry-rejected"
	before := retryFailures(t, "status")
	client, first := sendAttempt(ctx, t, h, key)
	answer(t, client, "500")
	require.Eventually(t, func() bool {
		return retryFailures(t, "status") == before+1
	}, 10*time.Second, time.Millisecond, "the first failed attempt was not recorded")
	client, second := sendAttempt(ctx, t, h, key)
	answer(t, client, "500")
	require.Eventually(t, func() bool {
		return retryFailures(t, "status") == before+2
	}, 10*time.Second, time.Millisecond, "the second failed attempt was not recorded")
	require.NotEqual(t, first, second)

	client, err := extProcPb.NewExternalProcessorClient(h.GRPCConn()).Process(ctx)
	require.NoError(t, err)
	responses, err := fwkepp.StreamedRequest(t, client, newRoutedRequest(map[string]string{reqcommon.RequestIDHeaderKey: key}), 1)
	require.NoError(t, err)
	require.Len(t, responses, 1)
	rejection := responses[0].GetImmediateResponse()
	require.NotNil(t, rejection, "want an immediate response")
	assert.Equal(t, envoyTypePb.StatusCode_BadRequest, rejection.GetStatus().GetCode())
	reason, _ := immediateHeader(responses[0], errcommon.RequestDroppedReasonHeaderKey)
	assert.Equal(t, string(errcommon.RequestDroppedReasonFailedAttempts), reason)

	client, _ = sendAttempt(ctx, t, h, "retry-other")
	answer(t, client, "200")
}

func TestRetryAvoidance_FinalStatus(t *testing.T) {
	h, _, _ := setupHealthHarness(t, fmt.Sprintf(retryAvoidanceConfigBase, "header: x-request-id", false))
	headerOnly := ReqResponseOnly(map[string]string{reqcommon.PseudoHeaderStatus: "503"})
	headerOnly[0].GetResponseHeaders().EndOfStream = true
	tests := []struct {
		name     string
		response []*extProcPb.ProcessingRequest
	}{
		{name: "header_only", response: headerOnly},
		{name: "stream_error", response: ReqResponseOnly(map[string]string{
			reqcommon.PseudoHeaderStatus: "200",
			reqcommon.HeaderContentType:  reqcommon.MediaTypeEventStream,
		}, "data: {\"error\":{\"message\":\"unavailable\",\"code\":503}}\n\n")},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
			defer cancel()
			before := retryFailures(t, "status")
			client, first := sendAttempt(ctx, t, h, tt.name)
			for _, msg := range tt.response {
				require.NoError(t, client.Send(msg))
				_, err := client.Recv()
				require.NoError(t, err)
			}
			require.NoError(t, client.CloseSend())
			require.Eventually(t, func() bool {
				return retryFailures(t, "status") == before+1
			}, 10*time.Second, time.Millisecond)
			client, retry := sendAttempt(ctx, t, h, tt.name)
			answer(t, client, "200")
			assert.NotEqual(t, first, retry)
		})
	}
}

// TestRetryAvoidance_TraceIDKey keys retries on the W3C trace ID. Each attempt
// carries a new span ID and a new x-request-id, as a client whose HTTP
// instrumentation starts a span per attempt sends, and the retry still avoids
// the endpoint its first attempt was abandoned on.
func TestRetryAvoidance_TraceIDKey(t *testing.T) {
	h, _, _ := setupHealthHarness(t, fmt.Sprintf(retryAvoidanceConfigBase, "traceId: true", true))

	const requests = 20
	before := retryFailures(t, "disconnect")
	for i := range requests {
		traceID := fmt.Sprintf("%032x", i+1)
		ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
		_, first := sendAttemptWithHeaders(ctx, t, h, map[string]string{
			"traceparent":                fmt.Sprintf("00-%s-%016x-01", traceID, 1),
			reqcommon.RequestIDHeaderKey: fmt.Sprintf("trace-attempt-%d-1", i),
		})
		cancel()
		require.Eventually(t, func() bool {
			return retryFailures(t, "disconnect") == before+float64(i+1)
		}, 10*time.Second, time.Millisecond, "the abandoned attempt was not recorded")

		ctx, cancel = context.WithTimeout(t.Context(), 10*time.Second)
		client, retry := sendAttemptWithHeaders(ctx, t, h, map[string]string{
			"traceparent":                fmt.Sprintf("00-%s-%016x-01", traceID, 2),
			reqcommon.RequestIDHeaderKey: fmt.Sprintf("trace-attempt-%d-2", i),
		})
		answer(t, client, "200")
		cancel()
		assert.NotEqual(t, first, retry, "trace %d was retried on the endpoint its first attempt was abandoned on", i)
	}
}
