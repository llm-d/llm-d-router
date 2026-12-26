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
	"context"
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
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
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

			ctx := d.markDecodeContinuation(t.Context(), reqCtx, &callerAuthCheck{digest: reqcommon.NewBodyDigest(body)})

			require.Equal(t, tc.want, isDecodeContinuation(ctx))
			require.NotContains(t, headers, routing.DecodeContinuationHeader, "the marker is consumed")
			requireTrustedCallerAuthFailureMetric(t, tc.wantAuthCheck)
		})
	}
}

func TestIsDecodeContinuation(t *testing.T) {
	require.False(t, isDecodeContinuation(t.Context()))
	// Only the unexported key marks a request; an equal value under another key does not.
	type otherKey struct{}
	require.False(t, isDecodeContinuation(context.WithValue(t.Context(), otherKey{}, true)))
	require.False(t, isDecodeContinuation(context.WithValue(t.Context(), decodeContinuationKey{}, false)))
	require.True(t, isDecodeContinuation(context.WithValue(t.Context(), decodeContinuationKey{}, true)))
}

func TestFlowControlAdmissionController_DecodeContinuationBypass(t *testing.T) {
	metrics.Register()
	ctx := logutil.NewTestLoggerIntoContext(t.Context())

	withRole := func(role string) fwkdl.Endpoint {
		return fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{Labels: map[string]string{bylabel.RoleLabel: role}}, &fwkdl.Metrics{})
	}
	unlabeled := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{}, &fwkdl.Metrics{})
	prefill, decode := withRole(bylabel.RolePrefill), withRole(bylabel.RoleDecode)

	tests := []struct {
		name         string
		bypass       bool
		continuation bool
		pool         []fwkdl.Endpoint
		wantQueued   bool
	}{
		{name: "bypass on, continuation", bypass: true, continuation: true, pool: []fwkdl.Endpoint{prefill, decode}},
		{name: "bypass on, continuation, prefill-decode endpoint", bypass: true, continuation: true,
			pool: []fwkdl.Endpoint{withRole(bylabel.RolePrefillDecode)}},
		{name: "bypass on, continuation, unlabeled endpoint", bypass: true, continuation: true,
			pool: []fwkdl.Endpoint{unlabeled}},
		{name: "bypass on, continuation, no decode endpoint", bypass: true, continuation: true,
			pool: []fwkdl.Endpoint{prefill, withRole(bylabel.RoleEncode)}, wantQueued: true},
		{name: "bypass on, continuation, empty pool", bypass: true, continuation: true, wantQueued: true},
		{name: "bypass on, new request", bypass: true, pool: []fwkdl.Endpoint{prefill, decode}, wantQueued: true},
		{name: "bypass off, continuation", continuation: true, pool: []fwkdl.Endpoint{prefill, decode}, wantQueued: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			metrics.Reset()
			fc := &mockFlowController{outcome: fctypes.QueueOutcomeDispatched}
			reqMetadata := map[string]any{"subset": "x"}
			candidates := &mocks.MockEndpointCandidates{
				LocateFunc: func(_ context.Context, md map[string]any) []fwkdl.Endpoint {
					require.Equal(t, reqMetadata, md, "the request's metadata scopes the candidates")
					return tc.pool
				},
			}
			ac := NewFlowControlAdmissionController(fc, "pool", candidates).
				WithDecodeContinuationBypass(tc.bypass)
			reqCtx := &RequestContext{
				IncomingModelName: "m",
				SchedulingRequest: &fwksched.InferenceRequest{RequestID: "req"},
				Request:           &Request{Metadata: reqMetadata},
			}
			admitCtx := ctx
			if tc.continuation {
				admitCtx = context.WithValue(ctx, decodeContinuationKey{}, true)
			}

			require.NoError(t, ac.Admit(admitCtx, reqCtx, 0))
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
			want := ""
			if tc.trusted {
				want = `
# HELP llm_d_epp_flow_control_decode_continuations_bypassed_total [ALPHA] Total number of decode continuations admitted without queuing.
# TYPE llm_d_epp_flow_control_decode_continuations_bypassed_total counter
llm_d_epp_flow_control_decode_continuations_bypassed_total{inference_pool="test-pool",model_name="llama-3-8b"} 1
`
			}
			require.NoError(t, promtestutil.GatherAndCompare(ctrlmetrics.Registry, strings.NewReader(want), decodeContinuationsBypassedMetric))
			require.NotContains(t, reqCtx.Request.Headers, routing.DecodeContinuationHeader)
			require.NotEmpty(t, reqCtx.TargetEndpoint, "the request is scheduled either way")
		})
	}
}

// TestDirector_CallerAuthVerifiedOncePerRequest runs HandleRequest on a call
// that carries both kv_transfer_params and the continuation mark, so the body
// field check and the continuation check both need the caller-auth proof. The
// proof is verified once: a failure is counted once, and both checks share
// the outcome.
func TestDirector_CallerAuthVerifiedOncePerRequest(t *testing.T) {
	metrics.Register()
	const profile = "decode"
	verifier, err := reqcommon.NewTrustedCallerAuth([][]byte{[]byte(testTrustedCallerKey1)}, 60*time.Second)
	require.NoError(t, err)
	wrongSigner, err := reqcommon.NewTrustedCallerAuth([][]byte{[]byte(testTrustedCallerKey2)}, 60*time.Second)
	require.NoError(t, err)
	parser := openai.NewOpenAIParser()
	raw := []byte(`{"model":"llama-3-8b","messages":[{"role":"user","content":"hi"}],"kv_transfer_params":{"do_remote_prefill":true}}`)

	for _, tc := range []struct {
		name          string
		proof         string
		wantTrusted   bool
		wantAuthCheck string
	}{
		{name: "valid proof", proof: verifier.Sign(profile, raw), wantTrusted: true},
		{name: "proof from another key", proof: wrongSigner.Sign(profile, raw), wantAuthCheck: metrics.TrustedCallerAuthFailureInvalid},
		{name: "missing proof", wantAuthCheck: metrics.TrustedCallerAuthFailureMissing},
	} {
		t.Run(tc.name, func(t *testing.T) {
			metrics.Reset()
			dir, ctx := newSinglePodDirector(t, newSanitizeScheduleResult())
			dir.requestControlPlugins = *dir.requestControlPlugins.WithTrustedCallerAuth(verifier)
			fc := &mockFlowController{outcome: fctypes.QueueOutcomeDispatched}
			dir.admissionController = NewFlowControlAdmissionController(fc, "test-pool", dir.endpointCandidates).
				WithDecodeContinuationBypass(true)

			headers := map[string]string{
				":path":                          reqcommon.PathChatCompletions,
				reqcommon.EPPProfileHeaderKey:    profile,
				routing.DecodeContinuationHeader: "true",
			}
			if tc.proof != "" {
				headers[reqcommon.TrustedCallerAuthHeaderKey] = tc.proof
			}
			parsed, err := parser.ParseRequest(ctx, raw, headers)
			require.NoError(t, err)
			reqCtx := &RequestContext{
				Request: &Request{ID: "req-auth-once", Headers: headers, RawBody: raw},
				Parser:  parser,
			}

			_, err = dir.HandleRequest(ctx, reqCtx, parsed.Body)
			require.NoError(t, err)
			payload, ok := parsed.Body.Payload.(fwkrequest.PayloadMap)
			require.True(t, ok)
			_, kept := payload[reqcommon.FieldKVTransferParams]
			require.Equal(t, tc.wantTrusted, kept, "the body field check uses the proof")
			require.Equal(t, !tc.wantTrusted, fc.called, "the continuation check uses the same outcome")
			requireTrustedCallerAuthFailureMetric(t, tc.wantAuthCheck)
		})
	}
}

// TestDirector_VerifyTrustedCallerReusesOutcome checks that the second check
// of a request returns the first outcome without verifying again: a success
// holds once the proof is gone, and a failure is neither recounted nor
// replaced by a valid proof that arrives later.
func TestDirector_VerifyTrustedCallerReusesOutcome(t *testing.T) {
	metrics.Register()
	const profile = "decode"
	body := []byte(`{"model":"m"}`)
	verifier, err := reqcommon.NewTrustedCallerAuth([][]byte{[]byte(testTrustedCallerKey1)}, 60*time.Second)
	require.NoError(t, err)
	d := &Director{requestControlPlugins: *NewConfig().WithTrustedCallerAuth(verifier)}

	t.Run("success", func(t *testing.T) {
		metrics.Reset()
		headers := map[string]string{
			reqcommon.EPPProfileHeaderKey:        profile,
			reqcommon.TrustedCallerAuthHeaderKey: verifier.Sign(profile, body),
		}
		reqCtx := &RequestContext{Request: &Request{Headers: headers, RawBody: body}}
		check := &callerAuthCheck{digest: reqcommon.NewBodyDigest(body)}

		trusted, err := d.verifyTrustedCaller(reqCtx, check)
		require.NoError(t, err)
		require.True(t, trusted)
		delete(headers, reqcommon.TrustedCallerAuthHeaderKey)
		trusted, err = d.verifyTrustedCaller(reqCtx, check)
		require.NoError(t, err)
		require.True(t, trusted, "a second verification would fail without the proof")
		requireTrustedCallerAuthFailureMetric(t, "")
	})

	t.Run("failure", func(t *testing.T) {
		metrics.Reset()
		headers := map[string]string{reqcommon.EPPProfileHeaderKey: profile}
		reqCtx := &RequestContext{Request: &Request{Headers: headers, RawBody: body}}
		check := &callerAuthCheck{digest: reqcommon.NewBodyDigest(body)}

		trusted, err := d.verifyTrustedCaller(reqCtx, check)
		require.ErrorIs(t, err, reqcommon.ErrTrustedCallerAuthMissing)
		require.False(t, trusted)
		headers[reqcommon.TrustedCallerAuthHeaderKey] = verifier.Sign(profile, body)
		trusted, err = d.verifyTrustedCaller(reqCtx, check)
		require.ErrorIs(t, err, reqcommon.ErrTrustedCallerAuthMissing)
		require.False(t, trusted, "a second verification would pass with the proof")
		requireTrustedCallerAuthFailureMetric(t, metrics.TrustedCallerAuthFailureMissing)
	})
}
