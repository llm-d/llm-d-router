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

package requestcontrol

import (
	"strings"
	"testing"
	"time"

	promtestutil "github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/require"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts/mocks"
	fctypes "github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/types"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

const decodeContinuationsBypassedMetric = "llm_d_epp_flow_control_decode_continuations_bypassed_total"

func TestDirector_MarkDecodeContinuation(t *testing.T) {
	metrics.Register()

	auth, err := reqcommon.NewTrustedCallerAuth([][]byte{[]byte(testTrustedCallerKey1)}, 60*time.Second)
	require.NoError(t, err)
	body := []byte(`{"model":"m"}`)
	signed := auth.Sign("decode", body)

	tests := []struct {
		name          string
		value         string
		trusted       bool
		policy        reqcommon.BodyFieldsSanitizationPolicy
		withAuth      bool
		authHeader    string
		unsanitized   bool
		want          bool
		wantAuthCheck string
	}{
		{name: "trusted transport", value: "true", trusted: true, want: true},
		{name: "case and space insensitive", value: " TRUE ", trusted: true, want: true},
		{name: "trust caller policy", value: "true", policy: reqcommon.BodyFieldsSanitizationPolicyTrustCaller, want: true},
		{name: "signed caller", value: "true", withAuth: true, authHeader: signed, want: true},
		{name: "unsigned caller", value: "true", withAuth: true, wantAuthCheck: metrics.TrustedCallerAuthFailureMissing},
		{name: "untrusted without auth", value: "true"},
		{name: "not true", value: "false", trusted: true},
		{name: "passthrough", value: "true", trusted: true, unsanitized: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			metrics.Reset()
			cfg := NewConfig()
			if tc.policy != "" {
				cfg = cfg.WithBodyFieldsSanitizationPolicy(tc.policy)
			}
			if tc.withAuth {
				cfg = cfg.WithTrustedCallerAuth(auth)
			}
			d := &Director{requestControlPlugins: *cfg}
			headers := map[string]string{
				routing.DecodeContinuationHeader: tc.value,
				reqcommon.EPPProfileHeaderKey:    "decode",
			}
			if tc.authHeader != "" {
				headers[reqcommon.TrustedCallerAuthHeaderKey] = tc.authHeader
			}
			if tc.unsanitized {
				headers[reqcommon.UnsanitizedBodyHeaderKey] = "true"
			}
			reqCtx := &RequestContext{
				TrustedCaller: tc.trusted,
				Request:       &Request{Headers: headers, RawBody: body},
			}

			d.markDecodeContinuation(reqCtx)

			require.Equal(t, tc.want, reqCtx.DecodeContinuation)
			require.NotContains(t, headers, routing.DecodeContinuationHeader, "the marker is consumed")
			requireTrustedCallerAuthFailureMetric(t, tc.wantAuthCheck)
		})
	}
}

func TestDirector_MarkDecodeContinuationVerifiesOnce(t *testing.T) {
	metrics.Register()
	metrics.Reset()

	auth, err := reqcommon.NewTrustedCallerAuth([][]byte{[]byte(testTrustedCallerKey1)}, 60*time.Second)
	require.NoError(t, err)
	body := []byte(`{"model":"m"}`)
	d := &Director{requestControlPlugins: *NewConfig().WithTrustedCallerAuth(auth)}
	headers := map[string]string{
		routing.DecodeContinuationHeader:     "true",
		reqcommon.EPPProfileHeaderKey:        "decode",
		reqcommon.TrustedCallerAuthHeaderKey: auth.Sign("decode", body),
	}
	reqCtx := &RequestContext{Request: &Request{Headers: headers, RawBody: body}}

	d.markDecodeContinuation(reqCtx)
	require.True(t, reqCtx.DecodeContinuation)

	// A later check on the same request reuses the result rather than
	// verifying the body again, so it holds even once the token is gone.
	delete(headers, reqcommon.TrustedCallerAuthHeaderKey)
	trusted, err := d.verifyTrustedCaller(reqCtx)
	require.NoError(t, err)
	require.True(t, trusted)
	requireTrustedCallerAuthFailureMetric(t, "")
}

func TestFlowControlAdmissionController_DecodeContinuationBypass(t *testing.T) {
	metrics.Register()
	ctx := logutil.NewTestLoggerIntoContext(t.Context())

	tests := []struct {
		name         string
		bypass       bool
		continuation bool
		wantQueued   bool
	}{
		{name: "bypass on, continuation", bypass: true, continuation: true},
		{name: "bypass on, new request", bypass: true, wantQueued: true},
		{name: "bypass off, continuation", continuation: true, wantQueued: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			metrics.Reset()
			fc := &mockFlowController{outcome: fctypes.QueueOutcomeDispatched}
			ac := NewFlowControlAdmissionController(fc, "pool", &mocks.MockEndpointCandidates{}).
				WithDecodeContinuationBypass(tc.bypass)
			reqCtx := &RequestContext{
				DecodeContinuation: tc.continuation,
				IncomingModelName:  "m",
				SchedulingRequest:  &fwksched.InferenceRequest{RequestID: "req"},
				Request:            &Request{Metadata: map[string]any{}},
			}

			require.NoError(t, ac.Admit(ctx, reqCtx, 0))
			require.Equal(t, tc.wantQueued, fc.called)
			require.Equal(t, tc.wantQueued, reqCtx.FlowControlAdmitted)
			want := ""
			if !tc.wantQueued {
				want = `
# HELP llm_d_epp_flow_control_decode_continuations_bypassed_total [ALPHA] Total number of decode continuations admitted without queuing.
# TYPE llm_d_epp_flow_control_decode_continuations_bypassed_total counter
llm_d_epp_flow_control_decode_continuations_bypassed_total{inference_pool="pool",model_name="m"} 1
`
			}
			require.NoError(t, promtestutil.GatherAndCompare(ctrlmetrics.Registry, strings.NewReader(want), decodeContinuationsBypassedMetric))
		})
	}
}

// TestDirector_DecodeContinuationSkipsQueue runs HandleRequest with flow-control
// admission: a trusted caller's continuation is scheduled without entering the
// queue, and a client's copy of the marker is dropped and queues as usual.
func TestDirector_DecodeContinuationSkipsQueue(t *testing.T) {
	metrics.Register()
	parser := openai.NewOpenAIParser()
	raw := []byte(`{"model":"llama-3-8b","messages":[{"role":"user","content":"hi"}]}`)

	for _, tc := range []struct {
		name       string
		trusted    bool
		wantQueued bool
	}{
		{name: "trusted caller", trusted: true},
		{name: "untrusted caller", wantQueued: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			metrics.Reset()
			dir, ctx := newSinglePodDirector(t, newSanitizeScheduleResult())
			fc := &mockFlowController{outcome: fctypes.QueueOutcomeDispatched}
			dir.admissionController = NewFlowControlAdmissionController(fc, "test-pool", dir.endpointCandidates).
				WithDecodeContinuationBypass(true)

			headers := map[string]string{
				":path":                          reqcommon.PathChatCompletions,
				routing.DecodeContinuationHeader: "true",
			}
			parsed, err := parser.ParseRequest(ctx, raw, headers)
			require.NoError(t, err)
			reqCtx := &RequestContext{
				TrustedCaller: tc.trusted,
				Request:       &Request{ID: "req-continuation", Headers: headers, RawBody: raw},
				Parser:        parser,
			}

			_, err = dir.HandleRequest(ctx, reqCtx, parsed.Body)
			require.NoError(t, err)
			require.Equal(t, tc.wantQueued, fc.called)
			require.Equal(t, tc.trusted, reqCtx.DecodeContinuation)
			require.NotContains(t, reqCtx.Request.Headers, routing.DecodeContinuationHeader)
			require.NotEmpty(t, reqCtx.TargetEndpoint, "the request is scheduled either way")
		})
	}
}
