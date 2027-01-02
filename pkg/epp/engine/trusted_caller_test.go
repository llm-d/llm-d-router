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
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/sets"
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
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/profilehandler/disagg"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/profilehandler/headerprofile"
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

type fixedResultScheduler struct{ result *fwksched.SchedulingResult }

func (s *fixedResultScheduler) Schedule(_ context.Context, _ *fwksched.InferenceRequest, _ []fwksched.Endpoint) (*fwksched.SchedulingResult, error) {
	return s.result, nil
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
	endpoint := rankEndpoint("pod1", "10.0.0.10", 0, false, "")
	return newTrustedCallerTestDirectorWithPlugins(t, policy, screener, &fixedScheduler{endpoint: endpoint}, nil, nil)
}

func newTrustedCallerTestDirectorWithPlugins(t *testing.T, policy reqcommon.BodyFieldsSanitizationPolicy, screener *recordingRevisionScreener,
	scheduler requestcontrol.Scheduler, preRequest []fwkrh.PreRequest, respHeaders []fwkrh.ResponseHeaderProcessor,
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
	cfg.WithPreRequestPlugins(preRequest...).WithResponseReceivedPlugins(respHeaders...)
	candidates := requestcontrol.NewDatastoreEndpointCandidates(ds)
	admission := requestcontrol.NewLegacyAdmissionController(nil, candidates)
	return requestcontrol.NewDirectorWithConfig(ds, scheduler, admission, candidates, cfg, "test-pool")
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

				routing.DataParallelRankSpaceHeader:        string(routing.DataParallelRankSpaceGlobal),
				routing.PrefillDataParallelRankSpaceHeader: string(routing.DataParallelRankSpaceLocal),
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
			assert.NotContains(t, screener.seenHeaders, routing.DataParallelRankSpaceHeader)
			assert.Contains(t, decision.HeaderMutations.Remove, routing.DataParallelRankSpaceHeader)
			assert.NotContains(t, screener.seenHeaders, routing.PrefillDataParallelRankSpaceHeader)
			assert.Contains(t, decision.HeaderMutations.Remove, routing.PrefillDataParallelRankSpaceHeader)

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

func TestSessionTrustedCaller_PropagatesOnWebSocketUpgrade(t *testing.T) {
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
}

type headerWriter map[string]string

func (*headerWriter) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "test-header-writer", Name: "test-header-writer"}
}

func (w *headerWriter) PreRequest(_ context.Context, req *fwksched.InferenceRequest, _ *fwksched.SchedulingResult) error {
	maps.Copy(req.Headers, *w)
	return nil
}

func (w *headerWriter) ResponseHeader(_ context.Context, _ *fwksched.InferenceRequest, resp *fwkrh.Response, _ *fwkdl.EndpointMetadata) {
	maps.Copy(resp.Headers, *w)
}

func rankSpaceHeaders(key, value string) map[string]string {
	if value == "" {
		return map[string]string{}
	}
	return map[string]string{key: value}
}

func assertFoldHeader(t *testing.T, mut HeaderMutations, key, want string, removed bool) {
	t.Helper()
	got, ok := mut.Set[key]
	assert.Equal(t, want != "", ok, key)
	assert.Equal(t, want, got, key)
	assert.Equal(t, removed, slices.Contains(mut.Remove, key), key)
	for _, k := range slices.Concat(slices.Collect(maps.Keys(mut.Set)), mut.Remove) {
		assert.False(t, k != key && strings.EqualFold(k, key), "unexpected header %q", k)
	}
}

func runPOST(t *testing.T, dir *requestcontrol.Director, extra map[string]string, trusted bool) (*Session, HeaderMutations) {
	t.Helper()
	ctx := t.Context()
	sess := NewSession(ctx, SessionDeps{Director: dir, ParserRegistry: newTestParserRegistry()})
	t.Cleanup(func() { sess.Close(context.WithoutCancel(ctx)) })
	headers := map[string]string{":method": http.MethodPost, ":path": reqcommon.PathChatCompletions}
	maps.Copy(headers, extra)
	action, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
		Method: http.MethodPost, Path: reqcommon.PathChatCompletions, HasBody: true, Headers: headers, TrustedCaller: trusted,
	})
	require.NoError(t, err)
	require.True(t, action.NeedBody)
	decision, err := sess.OnRequestBody(sess.CallContext(), []byte(`{"model":"llama-3-8b","messages":[{"role":"user","content":"hi"}]}`), nil)
	require.NoError(t, err)
	require.Equal(t, DecisionRoute, decision.Kind)
	return sess, decision.HeaderMutations
}

func rankEndpoint(name, ip string, rank int, byHeader bool, space routing.DataParallelRankSpace) fwksched.Endpoint {
	return fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
		ID: types.NamespacedName{Name: name, Namespace: "default"}, Address: ip, Port: "8000", RankIndex: rank, RankByHeader: byHeader, RankSpace: space,
	}, nil, fwkdl.NewAttributes())
}

func TestSessionTrustedCaller_RankSpaceHeaderRegeneratedOnPOST(t *testing.T) {
	metrics.Register()
	key := routing.DataParallelRankSpaceHeader
	sched := &fixedScheduler{endpoint: rankEndpoint("pod1", "10.0.0.10", 3, true, routing.DataParallelRankSpaceGlobal)}
	for name, policy := range map[string]reqcommon.BodyFieldsSanitizationPolicy{
		"strip":        reqcommon.BodyFieldsSanitizationPolicyStrip,
		"reject":       reqcommon.BodyFieldsSanitizationPolicyReject,
		"trust_caller": reqcommon.BodyFieldsSanitizationPolicyTrustCaller,
	} {
		for mode, trusted := range map[string]bool{"trusted": true, "untrusted": false, "unsanitized_override": true} {
			for inbound, value := range map[string]string{"absent": "", "matching_global": "global", "different_local": "local"} {
				t.Run(name+"_"+mode+"_"+inbound, func(t *testing.T) {
					screener := &recordingRevisionScreener{header: reqcommon.DisaggregatedRevisionHeaderKey}
					dir := newTrustedCallerTestDirectorWithPlugins(t, policy, screener, sched, nil, nil)
					headers := rankSpaceHeaders(key, value)
					if mode == "unsanitized_override" {
						headers[reqcommon.UnsanitizedBodyHeaderKey] = "true"
					}
					_, mut := runPOST(t, dir, headers, trusted)
					require.NotNil(t, screener.seenHeaders)
					assert.NotContains(t, screener.seenHeaders, key)
					assert.Equal(t, "3", mut.Set[routing.DataParallelRankHeader])
					assertFoldHeader(t, mut, key, "global", false)
				})
			}
		}
	}
}

func TestSession_RankSpaceHeaderPluginCanonicalKeyCleanup(t *testing.T) {
	metrics.Register()
	key := routing.DataParallelRankSpaceHeader
	writers := []fwkrh.PreRequest{&headerWriter{http.CanonicalHeaderKey(key): "local"}}
	for name, tc := range canonicalRankCases() {
		t.Run(name, func(t *testing.T) {
			ep := rankEndpoint("pod1", "10.0.0.10", tc.RankIndex, tc.RankByHeader, tc.RankSpace)
			dir := newTrustedCallerTestDirectorWithPlugins(t, reqcommon.BodyFieldsSanitizationPolicyStrip, nil, &fixedScheduler{endpoint: ep}, writers, nil)
			_, mut := runPOST(t, dir, nil, false)
			assertFoldHeader(t, mut, key, string(tc.RankSpace), tc.RankSpace == "")
		})
	}
}

func primaryScheduler(primary string, ep fwksched.Endpoint) *fixedResultScheduler {
	return &fixedResultScheduler{result: &fwksched.SchedulingResult{
		PrimaryProfileName: primary, PrefillProfileName: "prefill",
		ProfileResults: map[string]*fwksched.ProfileRunResult{primary: {TargetEndpoints: []fwksched.Endpoint{ep}}},
	}}
}

func TestSession_PrefillRankSpaceHeaderRegenerated(t *testing.T) {
	metrics.Register()
	key := routing.PrefillDataParallelRankSpaceHeader
	ep := rankEndpoint("prefill-pod", "10.0.0.11", 2, true, routing.DataParallelRankSpaceGlobal)
	decode := primaryScheduler("decode", rankEndpoint("decode-pod", "10.0.0.10", 0, false, ""))
	decode.result.ProfileResults["prefill"] = &fwksched.ProfileRunResult{TargetEndpoints: []fwksched.Endpoint{ep}}
	pre := []fwkrh.PreRequest{disagg.NewDisaggProfileHandler("decode", "prefill", "", nil, nil)}
	post := []fwkrh.ResponseHeaderProcessor{headerprofile.NewHeaderProfileHandler("", "default").WithReportPrefillEndpoint(true)}
	for _, tc := range []struct{ name, inbound, want string }{
		{"absent", "", "global"}, {"matching_global", "global", ""}, {"different_local", "local", "global"},
	} {
		t.Run("disagg_prerequest_"+tc.name, func(t *testing.T) {
			screener := &recordingRevisionScreener{header: reqcommon.DisaggregatedRevisionHeaderKey}
			dir := newTrustedCallerTestDirectorWithPlugins(t, reqcommon.BodyFieldsSanitizationPolicyStrip, screener, decode, pre, nil)
			_, mut := runPOST(t, dir, rankSpaceHeaders(key, tc.inbound), false)
			require.NotNil(t, screener.seenHeaders)
			assert.NotContains(t, screener.seenHeaders, key)
			assert.Equal(t, "2", mut.Set[routing.PrefillDataParallelRankHeader])
			assertFoldHeader(t, mut, key, "global", false)
		})
		t.Run("headerprofile_response_header_"+tc.name, func(t *testing.T) {
			screener := &recordingRevisionScreener{header: reqcommon.DisaggregatedRevisionHeaderKey}
			dir := newTrustedCallerTestDirectorWithPlugins(t, reqcommon.BodyFieldsSanitizationPolicyStrip, screener, primaryScheduler("prefill", ep), nil, post)
			sess, mut := runPOST(t, dir, map[string]string{key: "global"}, false)
			require.NotNil(t, screener.seenHeaders)
			assert.NotContains(t, screener.seenHeaders, key)
			assertFoldHeader(t, mut, key, "", true)
			headers := map[string]string{":status": "200", "content-type": "application/json"}
			maps.Copy(headers, rankSpaceHeaders(key, tc.inbound))
			action := sess.OnResponseHeaders(t.Context(), ResponseHeadersInput{StatusCode: http.StatusOK, Headers: headers})
			assertFoldHeader(t, action.Mutations, key, tc.want, false)
		})
	}
}

func TestSession_PrefillRankSpaceResponseMutations(t *testing.T) {
	metrics.Register()
	key := routing.PrefillDataParallelRankSpaceHeader
	handler := headerprofile.NewHeaderProfileHandler("", "default").WithReportPrefillEndpoint(true)
	report := []fwkrh.ResponseHeaderProcessor{handler}
	disabled := []fwkrh.ResponseHeaderProcessor{headerprofile.NewHeaderProfileHandler("", "default").WithPrefillProfileName("prefill")}
	mixed := []fwkrh.ResponseHeaderProcessor{&headerWriter{
		key: "local", http.CanonicalHeaderKey(key): "local", strings.ToUpper(key): "global",
	}, handler}
	global := rankEndpoint("p1", "10.0.0.11", 3, true, routing.DataParallelRankSpaceGlobal)
	empty := rankEndpoint("p1", "10.0.0.11", 3, true, "")
	unranked := rankEndpoint("p1", "10.0.0.11", 0, false, "")
	served, mismatch := "10.0.0.11:8000", "10.0.0.99:8000"
	repeated := sets.New(key)
	localIn, globalIn := map[string]string{key: "local"}, map[string]string{key: "global"}
	for _, tc := range []struct {
		name, primary string
		ep            fwksched.Endpoint
		served        string
		plugins       []fwkrh.ResponseHeaderProcessor
		inbound       map[string]string
		duplicates    sets.Set[string]
		want          string
		removed       bool
	}{
		{"plugin_mixed_case_omitted_empty_space", "prefill", empty, served, mixed, nil, nil, "", false},
		{"plugin_mixed_case_omitted_unranked", "prefill", unranked, served, mixed, nil, nil, "", false},
		{"plugin_mixed_case_omitted_served_mismatch", "prefill", global, mismatch, mixed, nil, nil, "", false},
		{"upstream_value_removed_empty_space", "prefill", empty, served, report, localIn, nil, "", true},
		{"upstream_value_removed_unranked", "prefill", unranked, served, report, localIn, nil, "", true},
		{"upstream_value_removed_served_mismatch", "prefill", global, mismatch, report, localIn, nil, "", true},
		{"unrelated_profile_preserves_upstream", "decode", empty, served, report, localIn, nil, "", false},
		{"repeated_upstream_local_then_global_emits_global", "prefill", global, served, report, globalIn, repeated, "global", false},
		{"repeated_upstream_global_then_local_emits_global", "prefill", global, served, report, localIn, repeated, "global", false},
		{"single_unchanged_global_and_unrelated_multivalue_untouched", "prefill", global, served, report, map[string]string{key: "global", "set-cookie": "b=2"}, sets.New("set-cookie"), "", false},
		{"unrelated_profile_repeated_local_then_global", "decode", global, served, report, globalIn, repeated, "", false},
		{"unrelated_profile_repeated_global_then_local", "decode", global, served, report, localIn, repeated, "", false},
		{"reporting_disabled_repeated_local_then_global", "prefill", global, served, disabled, globalIn, repeated, "", false},
		{"no_response_plugin_repeated_local_then_global", "prefill", global, served, nil, globalIn, repeated, "", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			sched := primaryScheduler(tc.primary, tc.ep)
			dir := newTrustedCallerTestDirectorWithPlugins(t, reqcommon.BodyFieldsSanitizationPolicyStrip, nil, sched, nil, tc.plugins)
			sess, _ := runPOST(t, dir, nil, false)
			headers := map[string]string{":status": "200", "content-type": "application/json"}
			maps.Copy(headers, tc.inbound)
			action := sess.OnResponseHeaders(t.Context(), ResponseHeadersInput{
				StatusCode: http.StatusOK, Headers: headers, Duplicates: tc.duplicates, ServedEndpoint: tc.served,
			})
			assertFoldHeader(t, action.Mutations, key, tc.want, tc.removed)
			assertFoldHeader(t, action.Mutations, "set-cookie", "", false)
		})
	}
}
