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
	"maps"
	"net/url"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

type mockScreener struct {
	name   string
	screen func([]fwksched.Endpoint) []fwksched.Endpoint
	// consumes declares the endpoint attributes screen reads, so the scope the
	// director applies at Screener lets them through.
	consumes map[fwkplugin.DataKey]any
}

func (f *mockScreener) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "mock-screener", Name: f.name}
}

func (f *mockScreener) Consumes() fwkplugin.DataDependencies {
	return fwkplugin.DataDependencies{Required: f.consumes}
}

func (f *mockScreener) Screen(
	_ context.Context,
	_ *fwksched.InferenceRequest,
	endpoints []fwksched.Endpoint,
) []fwksched.Endpoint {
	return f.screen(endpoints)
}

type revisionScreener struct {
	mockScreener
	header      string
	seenHeaders map[string]string
}

func (s *revisionScreener) TrustedRoutingHeaderName() string { return s.header }

func (s *revisionScreener) Screen(_ context.Context, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) []fwksched.Endpoint {
	s.seenHeaders = maps.Clone(request.Headers)
	return endpoints
}

func TestDirectorHandleRequestRoutingTrustAtScreener(t *testing.T) {
	const customHeader = "x-rollout-revision"
	const revision = "ready-revision"
	const profile = "decode"
	auth, err := reqcommon.NewTrustedCallerAuth([][]byte{make([]byte, 32)}, 0)
	require.NoError(t, err)
	tests := []struct {
		name           string
		policy         reqcommon.BodyFieldsSanitizationPolicy
		noVerifier     bool
		trustedCaller  bool
		signedRevision string
		bodyAuth       bool
		unsanitized    bool
		want           string
	}{
		{name: "external", noVerifier: true},
		{name: "body_auth_only", bodyAuth: true},
		{name: "different_revision", signedRevision: "other-revision"},
		{name: "signed_coordinator", signedRevision: revision, want: revision},
		{name: "isolated_coordinator", noVerifier: true, policy: reqcommon.BodyFieldsSanitizationPolicyTrustCaller, want: revision},
		{name: "passthrough", policy: reqcommon.BodyFieldsSanitizationPolicyTrustCaller, signedRevision: revision, unsanitized: true},
		{name: "adapter_trusted_caller", noVerifier: true, trustedCaller: true, want: revision},
		{name: "adapter_trusted_caller_with_verifier", trustedCaller: true, want: revision},
		{name: "adapter_trusted_caller_unsanitized", trustedCaller: true, unsanitized: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			defaultScreener := &revisionScreener{
				mockScreener: mockScreener{name: "default-revision"},
				header:       reqcommon.DisaggregatedRevisionHeaderKey,
			}
			customScreener := &revisionScreener{
				mockScreener: mockScreener{name: "custom-revision"},
				header:       customHeader,
			}
			admitter := newMockAdmissionPlugin("routing-trust-admit", nil)
			datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{admitter, defaultScreener, customScreener})
			director, ctx := newSinglePodDirector(t, singlePodSchedulingResult())
			config := NewConfig().
				WithAdmissionPlugins(admitter).
				WithBodyFieldsSanitizationPolicy(tt.policy).
				WithScreeners(defaultScreener, customScreener)
			if !tt.noVerifier {
				config.WithTrustedCallerAuth(auth)
			}
			director.requestControlPlugins = *config
			reqCtx, request := requestHandlingTestRequest(t, "routing-trust")
			reqCtx.TrustedCaller = tt.trustedCaller
			headers := request.Headers
			headers[reqcommon.EPPProfileHeaderKey] = profile
			headers[reqcommon.DisaggregatedRevisionHeaderKey] = revision
			headers[customHeader] = revision
			headers["x-unrelated"] = "keep"
			if tt.bodyAuth {
				headers[reqcommon.TrustedCallerAuthHeaderKey] = auth.Sign(profile, request.RawBody)
			}
			if tt.signedRevision != "" {
				routing := url.Values{
					reqcommon.DisaggregatedRevisionHeaderKey: {tt.signedRevision},
					customHeader:                             {tt.signedRevision},
				}
				headers[reqcommon.TrustedRoutingAuthHeaderKey] = auth.SignRoutingHeaders(profile, routing.Encode(), request.RawBody)
			}
			if tt.unsanitized {
				headers[reqcommon.UnsanitizedBodyHeaderKey] = "true"
			}

			parsed, err := reqCtx.Parser.ParseRequest(ctx, request.RawBody, headers)
			require.NoError(t, err)
			_, err = director.HandleRequest(ctx, reqCtx, parsed.Body)
			require.NoError(t, err)
			for _, screener := range []*revisionScreener{defaultScreener, customScreener} {
				require.NotNil(t, screener.seenHeaders, "%s screener did not run", screener.header)
				if tt.want == "" {
					assert.NotContains(t, screener.seenHeaders, screener.header, "header at screener boundary")
				} else {
					assert.Equal(t, tt.want, screener.seenHeaders[screener.header], "%s at screener boundary", screener.header)
				}
				assert.Equal(t, "keep", screener.seenHeaders["x-unrelated"])
			}
		})
	}
}

func TestConfigAddPluginsCollectsScreeners(t *testing.T) {
	screener := &mockScreener{name: "candidate-screener", screen: func(endpoints []fwksched.Endpoint) []fwksched.Endpoint {
		return endpoints
	}}
	config := NewConfig()

	config.AddPlugins(screener)

	require.Len(t, config.screeners, 1)
	assert.Same(t, screener, config.screeners[0])
	var _ fwkrh.Screener = screener
}

func TestRunScreenersIntersectsIndependentSubsets(t *testing.T) {
	endpoints := []fwksched.Endpoint{
		candidateEndpoint("a"),
		candidateEndpoint("b"),
		candidateEndpoint("c"),
	}
	secondInput := []fwksched.Endpoint(nil)
	config := NewConfig().WithScreeners(
		&mockScreener{name: "drop-a", screen: func(endpoints []fwksched.Endpoint) []fwksched.Endpoint {
			return endpoints[1:]
		}},
		&mockScreener{name: "keep-c", screen: func(endpoints []fwksched.Endpoint) []fwksched.Endpoint {
			secondInput = append(secondInput, endpoints...)
			return endpoints[2:]
		}},
	)
	director := &Director{requestControlPlugins: *config}

	result, err := director.runScreeners(context.Background(), &fwksched.InferenceRequest{}, endpoints)
	require.NoError(t, err)

	require.Len(t, secondInput, 3)
	assert.Equal(t, "a", secondInput[0].GetMetadata().Name)
	require.Len(t, result, 1)
	assert.Equal(t, "c", result[0].GetMetadata().Name)
}

func TestRunScreenersAllObserveOriginalSetAfterEmptyResult(t *testing.T) {
	endpoints := []fwksched.Endpoint{candidateEndpoint("a"), candidateEndpoint("b")}
	secondCalled := false
	config := NewConfig().WithScreeners(
		&mockScreener{name: "empty", screen: func([]fwksched.Endpoint) []fwksched.Endpoint {
			return nil
		}},
		&mockScreener{name: "observe", screen: func(got []fwksched.Endpoint) []fwksched.Endpoint {
			secondCalled = true
			require.Len(t, got, len(endpoints))
			return got
		}},
	)
	director := &Director{requestControlPlugins: *config}

	result, err := director.runScreeners(context.Background(), &fwksched.InferenceRequest{}, endpoints)
	require.NoError(t, err)

	assert.True(t, secondCalled)
	assert.Empty(t, result)
}

func TestRunScreenersIsolatesPluginInputs(t *testing.T) {
	endpoints := []fwksched.Endpoint{candidateEndpoint("a"), candidateEndpoint("b")}
	var secondInput []fwksched.Endpoint
	config := NewConfig().WithScreeners(
		&mockScreener{name: "mutate-input", screen: func(got []fwksched.Endpoint) []fwksched.Endpoint {
			got[0] = candidateEndpoint("replacement")
			return got
		}},
		&mockScreener{name: "observe", screen: func(got []fwksched.Endpoint) []fwksched.Endpoint {
			secondInput = append(secondInput, got...)
			return got
		}},
	)
	director := &Director{requestControlPlugins: *config}

	_, err := director.runScreeners(context.Background(), &fwksched.InferenceRequest{}, endpoints)
	require.NoError(t, err)

	require.Len(t, secondInput, 2)
	assert.Equal(t, "a", secondInput[0].GetMetadata().Name)
	assert.Equal(t, "a", endpoints[0].GetMetadata().Name)
}

func candidateEndpoint(name string) fwksched.Endpoint {
	return fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
		ID:   types.NamespacedName{Namespace: "default", Name: name},
		Name: name,
	}, nil, nil)
}
