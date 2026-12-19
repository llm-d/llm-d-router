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
	"context"
	"encoding/json"
	"maps"
	"net/http"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	clientgoscheme "k8s.io/client-go/kubernetes/scheme"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	v1 "sigs.k8s.io/gateway-api-inference-extension/api/v1"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
	poolutil "github.com/llm-d/llm-d-router/pkg/epp/util/pool"
)

type fixedScheduler struct {
	endpoint fwksched.Endpoint
}

func (s *fixedScheduler) Schedule(_ context.Context, _ *fwksched.InferenceRequest, _ []fwksched.Endpoint) (*fwksched.SchedulingResult, error) {
	return &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"default": {TargetEndpoints: []fwksched.Endpoint{s.endpoint}},
		},
	}, nil
}

type recordingRevisionScreener struct {
	header      string
	seenHeaders map[string]string
}

var (
	_ fwkrh.Screener                     = (*recordingRevisionScreener)(nil)
	_ fwkrh.TrustedRoutingHeaderScreener = (*recordingRevisionScreener)(nil)
)

func (*recordingRevisionScreener) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "test-revision-screener", Name: "revision"}
}

func (s *recordingRevisionScreener) TrustedRoutingHeaderName() string { return s.header }

func (s *recordingRevisionScreener) Screen(_ context.Context, req *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) []fwksched.Endpoint {
	s.seenHeaders = maps.Clone(req.Headers)
	return endpoints
}

func newTrustedCallerTestDirector(
	t *testing.T,
	policy reqcommon.BodyFieldsSanitizationPolicy,
	screener *recordingRevisionScreener,
) *requestcontrol.Director {
	t.Helper()
	ctx := t.Context()

	ds := datastore.NewDatastore(ctx, datalayer.NewTestRuntime(t, time.Second))
	scheme := runtime.NewScheme()
	require.NoError(t, clientgoscheme.AddToScheme(scheme))
	fakeClient := fake.NewClientBuilder().WithScheme(scheme).Build()
	pool := &v1.InferencePool{
		ObjectMeta: metav1.ObjectMeta{Name: "test-pool", Namespace: "default"},
		Spec: v1.InferencePoolSpec{
			TargetPorts: []v1.Port{{Number: v1.PortNumber(8000)}},
			Selector: v1.LabelSelector{
				MatchLabels: map[v1.LabelKey]v1.LabelValue{"app": "inference"},
			},
		},
	}
	require.NoError(t, ds.PoolSet(ctx, fakeClient, poolutil.InferencePoolToEndpointPool(pool)))
	_ = ds.PodUpdateOrAddIfNotExist(ctx, &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: "pod1", Namespace: "default", Labels: map[string]string{"app": "inference"}},
		Status: corev1.PodStatus{
			PodIP:      "10.0.0.10",
			Phase:      corev1.PodRunning,
			Conditions: []corev1.PodCondition{{Type: corev1.PodReady, Status: corev1.ConditionTrue}},
		},
	})

	cfg := requestcontrol.NewConfig().WithBodyFieldsSanitizationPolicy(policy)
	if screener != nil {
		datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{screener})
		cfg.WithScreeners(screener)
	}
	endpoint := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
		Address: "10.0.0.10",
		Port:    "8000",
		ID:      types.NamespacedName{Name: "pod1", Namespace: "default"},
	}, nil, fwkdl.NewAttributes())
	candidates := requestcontrol.NewDatastoreEndpointCandidates(ds)
	admission := requestcontrol.NewLegacyAdmissionController(nil, candidates)
	return requestcontrol.NewDirectorWithConfig(ds, &fixedScheduler{endpoint: endpoint}, admission, candidates, cfg, "test-pool")
}

func TestSessionTrustedCaller_EndToEndBodyAndRoutingHeaders(t *testing.T) {
	metrics.Register()

	const revision = "rev-1"
	rawBody := []byte(`{"model":"llama-3-8b","messages":[{"role":"user","content":"hi"}],"prompt_token_ids":[1,2,3],"kv_transfer_params":{"do_remote_prefill":true}}`)

	tests := []struct {
		name               string
		trustedCaller      bool
		unsanitized        bool
		wantBodyPreserved  bool
		wantRevisionAtHook string
	}{
		{
			name:               "trusted_caller_preserves_body_and_routing_headers",
			trustedCaller:      true,
			wantBodyPreserved:  true,
			wantRevisionAtHook: revision,
		},
		{
			name:              "untrusted_caller_strips_body_and_routing_headers",
			trustedCaller:     false,
			wantBodyPreserved: false,
		},
		{
			name:              "unsanitized_body_header_overrides_trusted_caller",
			trustedCaller:     true,
			unsanitized:       true,
			wantBodyPreserved: false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			screener := &recordingRevisionScreener{header: reqcommon.DisaggregatedRevisionHeaderKey}
			dir := newTrustedCallerTestDirector(t, reqcommon.BodyFieldsSanitizationPolicyStrip, screener)
			sess := NewSession(ctx, SessionDeps{
				Director:       dir,
				ParserRegistry: newTestParserRegistry(),
			})
			defer sess.Close(ctx)

			headers := map[string]string{
				":method":                                http.MethodPost,
				":path":                                  reqcommon.PathChatCompletions,
				reqcommon.DisaggregatedRevisionHeaderKey: revision,
				routing.PrefillEndpointHeader:            "10.9.9.9:8000",
			}
			if tc.unsanitized {
				headers[reqcommon.UnsanitizedBodyHeaderKey] = "true"
			}

			action, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
				Method:        http.MethodPost,
				Path:          reqcommon.PathChatCompletions,
				Headers:       headers,
				HasBody:       true,
				TrustedCaller: tc.trustedCaller,
			})
			require.NoError(t, err)
			require.True(t, action.NeedBody)

			decision, err := sess.OnRequestBody(sess.CallContext(), rawBody, nil)
			require.NoError(t, err)
			require.Equal(t, DecisionRoute, decision.Kind)

			// InternalRoutingHeaders are always stripped on ingress regardless of TrustedCaller.
			require.NotNil(t, screener.seenHeaders)
			assert.NotContains(t, screener.seenHeaders, routing.PrefillEndpointHeader)
			assert.Contains(t, decision.HeaderMutations.Remove, routing.PrefillEndpointHeader)

			if tc.wantBodyPreserved {
				assert.Nil(t, decision.MutatedBody)
				assert.Equal(t, tc.wantRevisionAtHook, screener.seenHeaders[reqcommon.DisaggregatedRevisionHeaderKey])
				assert.NotContains(t, decision.HeaderMutations.Remove, reqcommon.DisaggregatedRevisionHeaderKey)
				return
			}

			require.NotNil(t, decision.MutatedBody)
			var out map[string]any
			require.NoError(t, json.Unmarshal(decision.MutatedBody, &out))
			assert.NotContains(t, out, reqcommon.FieldPromptTokenIDs)
			assert.NotContains(t, out, reqcommon.FieldKVTransferParams)
			assert.NotContains(t, screener.seenHeaders, reqcommon.DisaggregatedRevisionHeaderKey)
			assert.Contains(t, decision.HeaderMutations.Remove, reqcommon.DisaggregatedRevisionHeaderKey)
		})
	}
}

func TestSessionTrustedCaller_RejectPolicyAndUnsanitizedOverride(t *testing.T) {
	metrics.Register()

	rawBody := []byte(`{"model":"llama-3-8b","messages":[{"role":"user","content":"hi"}],"kv_transfer_params":{"do_remote_prefill":true}}`)

	t.Run("trusted_caller_keeps_fields_under_reject_policy", func(t *testing.T) {
		ctx := t.Context()
		dir := newTrustedCallerTestDirector(t, reqcommon.BodyFieldsSanitizationPolicyReject, nil)
		sess := NewSession(ctx, SessionDeps{
			Director:       dir,
			ParserRegistry: newTestParserRegistry(),
		})
		defer sess.Close(ctx)

		action, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
			Method:        http.MethodPost,
			Path:          reqcommon.PathChatCompletions,
			Headers:       map[string]string{":method": http.MethodPost, ":path": reqcommon.PathChatCompletions},
			HasBody:       true,
			TrustedCaller: true,
		})
		require.NoError(t, err)
		require.True(t, action.NeedBody)

		decision, err := sess.OnRequestBody(sess.CallContext(), rawBody, nil)
		require.NoError(t, err)
		assert.Equal(t, DecisionRoute, decision.Kind)
		assert.Nil(t, decision.MutatedBody)
	})

	rejectCases := []struct {
		name          string
		trustedCaller bool
		unsanitized   bool
	}{
		{name: "untrusted_caller_rejected", trustedCaller: false},
		{name: "trusted_caller_unsanitized_rejected", trustedCaller: true, unsanitized: true},
	}

	for _, tc := range rejectCases {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			dir := newTrustedCallerTestDirector(t, reqcommon.BodyFieldsSanitizationPolicyReject, nil)
			sess := NewSession(ctx, SessionDeps{
				Director:       dir,
				ParserRegistry: newTestParserRegistry(),
			})
			defer sess.Close(ctx)

			headers := map[string]string{":method": http.MethodPost, ":path": reqcommon.PathChatCompletions}
			if tc.unsanitized {
				headers[reqcommon.UnsanitizedBodyHeaderKey] = "true"
			}
			action, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
				Method:        http.MethodPost,
				Path:          reqcommon.PathChatCompletions,
				Headers:       headers,
				HasBody:       true,
				TrustedCaller: tc.trustedCaller,
			})
			require.NoError(t, err)
			require.True(t, action.NeedBody)

			_, err = sess.OnRequestBody(sess.CallContext(), rawBody, nil)
			var reqErr errcommon.Error
			require.ErrorAs(t, err, &reqErr)
			assert.Equal(t, errcommon.BadRequest, reqErr.Code)
		})
	}
}

func TestSessionTrustedCaller_PropagatesOnWebSocketAndWithoutSpan(t *testing.T) {
	t.Parallel()

	t.Run("websocket_upgrade", func(t *testing.T) {
		t.Parallel()
		for _, trusted := range []bool{false, true} {
			var gotTrusted bool
			director := &hookDirector{
				onRequest: func(_ context.Context, reqCtx *requestcontrol.RequestContext) {
					gotTrusted = reqCtx.TrustedCaller
				},
			}
			ctx := t.Context()
			sess := NewSession(ctx, SessionDeps{
				Director:       director,
				ParserRegistry: newTestParserRegistry(),
			})
			defer sess.Close(ctx)

			action, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
				Method:        http.MethodGet,
				Path:          "/v1/realtime?model=m",
				Headers:       map[string]string{":method": http.MethodGet, ":path": "/v1/realtime?model=m"},
				IsWebSocket:   true,
				TrustedCaller: trusted,
			})
			require.NoError(t, err)
			require.False(t, action.NeedBody)
			assert.Equal(t, trusted, gotTrusted)
		}
	})

	t.Run("without_span", func(t *testing.T) {
		t.Parallel()
		ctx := t.Context()
		sess := NewSession(ctx, SessionDeps{
			Director:       &noopDirector{},
			ParserRegistry: newTestParserRegistry(),
		})
		defer sess.Close(ctx)

		_, err := sess.HandleRequestHeadersWithoutSpan(ctx, RequestHeadersInput{
			Method:        http.MethodPost,
			Path:          reqcommon.PathChatCompletions,
			Headers:       map[string]string{":method": http.MethodPost, ":path": reqcommon.PathChatCompletions},
			HasBody:       true,
			TrustedCaller: true,
		})
		require.NoError(t, err)
		assert.True(t, sess.TrustedCaller)

		_, err = sess.HandleRequestHeadersWithoutSpan(ctx, RequestHeadersInput{
			Method:        http.MethodPost,
			Path:          reqcommon.PathChatCompletions,
			Headers:       map[string]string{":method": http.MethodPost, ":path": reqcommon.PathChatCompletions},
			HasBody:       true,
			TrustedCaller: false,
		})
		require.NoError(t, err)
		assert.False(t, sess.TrustedCaller)
	})
}
