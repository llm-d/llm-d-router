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

package sessionaffinity_test

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	k8stypes "k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/sets"

	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/sessionid"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/sessionaffinity"
	"github.com/llm-d/llm-d-router/test/utils"
)

func TestSessionAffinity_Score(t *testing.T) {
	endpointA := scheduling.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod-a"}},
		&fwkdl.Metrics{},
		nil,
	)
	endpointB := scheduling.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod-b"}},
		&fwkdl.Metrics{},
		nil,
	)

	inputEndpoints := []scheduling.Endpoint{endpointA, endpointB}

	// valid session token for endpointB
	validSessionTokenForEndpointB := base64.StdEncoding.EncodeToString([]byte(endpointB.GetMetadata().ID.String()))

	sessionAffinityScorer := sessionaffinity.NewSessionAffinity("test-scorer", "", "")
	customHeaderScorer := sessionaffinity.NewSessionAffinity("test-scorer", "x-custom-session", "")

	tests := []struct {
		name       string
		scorer     *sessionaffinity.SessionAffinity
		req        *scheduling.InferenceRequest
		input      []scheduling.Endpoint
		wantScores map[scheduling.Endpoint]float64
	}{
		{
			name:   "selects correct endpoint : endpointB",
			scorer: sessionAffinityScorer,
			req: &scheduling.InferenceRequest{
				Headers: map[string]string{"x-session-token": validSessionTokenForEndpointB},
			},
			input: inputEndpoints,
			wantScores: map[scheduling.Endpoint]float64{
				endpointA: 0.0,
				endpointB: 1.0,
			},
		},
		{
			name:   "custom header selects endpointB",
			scorer: customHeaderScorer,
			req: &scheduling.InferenceRequest{
				Headers: map[string]string{"x-custom-session": validSessionTokenForEndpointB},
			},
			input: inputEndpoints,
			wantScores: map[scheduling.Endpoint]float64{
				endpointA: 0.0,
				endpointB: 1.0,
			},
		},
		{
			name:   "custom header ignores default header",
			scorer: customHeaderScorer,
			req: &scheduling.InferenceRequest{
				Headers: map[string]string{"x-session-token": validSessionTokenForEndpointB},
			},
			input: inputEndpoints,
			wantScores: map[scheduling.Endpoint]float64{
				endpointA: 0.0,
				endpointB: 0.0,
			},
		},
		{
			name:   "no session token",
			scorer: sessionAffinityScorer,
			req: &scheduling.InferenceRequest{
				Headers: map[string]string{},
			},
			// both endpoints get score 0.0
			input: inputEndpoints,
			wantScores: map[scheduling.Endpoint]float64{
				endpointA: 0.0,
				endpointB: 0.0,
			},
		},
		{
			name:   "invalid session token",
			scorer: sessionAffinityScorer,
			req: &scheduling.InferenceRequest{
				Headers: map[string]string{"x-session-token": "garbage-token"},
			},
			// expect same behavior as no session token
			input: inputEndpoints,
			wantScores: map[scheduling.Endpoint]float64{
				endpointA: 0.0,
				endpointB: 0.0,
			},
		},
		{
			name:   "no endpoints available",
			scorer: sessionAffinityScorer,
			req:    &scheduling.InferenceRequest{},
			input:  []scheduling.Endpoint{},
			// returns empty score map
			wantScores: map[scheduling.Endpoint]float64{},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			gotScores := test.scorer.Score(context.Background(), test.req, test.input)

			if diff := cmp.Diff(test.wantScores, gotScores); diff != "" {
				t.Errorf("Unexpected output (-want +got): %v", diff)
			}
		})
	}
}

func TestSessionAffinity_ResponseHeader(t *testing.T) {
	targetEndpoint := &fwkdl.EndpointMetadata{
		ID:      k8stypes.NamespacedName{Namespace: "default", Name: "pod1"},
		Address: "1.2.3.4",
	}

	// expected token to be set in response header
	wantToken := base64.StdEncoding.EncodeToString([]byte(targetEndpoint.ID.String()))

	tests := []struct {
		name            string
		sessionHeader   string
		profileName     string
		initialResponse *fwkrh.Response
		targetPod       *fwkdl.EndpointMetadata
		request         *scheduling.InferenceRequest
		wantHeaders     map[string]string
	}{
		{
			name:            "standard case with existing headers map",
			initialResponse: &fwkrh.Response{RequestID: "req-1", Headers: make(map[string]string)},
			targetPod:       targetEndpoint,
			wantHeaders:     map[string]string{"x-session-token": wantToken},
		},
		{
			name:            "response with nil headers map",
			initialResponse: &fwkrh.Response{RequestID: "req-2", Headers: nil},
			targetPod:       targetEndpoint,
			wantHeaders:     map[string]string{"x-session-token": wantToken},
		},
		{
			name:            "custom header carries the token",
			sessionHeader:   "x-custom-session",
			initialResponse: &fwkrh.Response{RequestID: "req-custom", Headers: make(map[string]string)},
			targetPod:       targetEndpoint,
			wantHeaders:     map[string]string{"x-custom-session": wantToken},
		},
		{
			name:            "nil targetPod should do nothing",
			initialResponse: &fwkrh.Response{RequestID: "req-3", Headers: make(map[string]string)},
			targetPod:       nil,
			wantHeaders:     map[string]string{},
		},
		{
			name:            "nil response should do nothing",
			initialResponse: nil,
			targetPod:       targetEndpoint,
		},
		{
			name:            "prefill profile lookup",
			sessionHeader:   "x-session-token-prefill",
			profileName:     "prefill",
			initialResponse: &fwkrh.Response{RequestID: "req-prefill", Headers: make(map[string]string)},
			targetPod:       targetEndpoint, // passed targetPod is decode pod, should be ignored
			request: &scheduling.InferenceRequest{
				RequestID: "req-prefill",
				SchedulingResult: &scheduling.SchedulingResult{
					ProfileResults: map[string]*scheduling.ProfileRunResult{
						"prefill": {
							TargetEndpoints: []scheduling.Endpoint{
								scheduling.NewEndpoint(
									&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Namespace: "default", Name: "prefill-pod"}},
									&fwkdl.Metrics{},
									nil,
								),
							},
						},
					},
				},
			},
			wantHeaders: map[string]string{"x-session-token-prefill": base64.StdEncoding.EncodeToString([]byte("default/prefill-pod"))},
		},
		{
			name:            "profile set but absent from results (decode-only) writes no header",
			sessionHeader:   "x-session-token-prefill",
			profileName:     "prefill",
			initialResponse: &fwkrh.Response{RequestID: "req-decode-only", Headers: make(map[string]string)},
			targetPod:       targetEndpoint,
			request: &scheduling.InferenceRequest{
				RequestID: "req-decode-only",
				SchedulingResult: &scheduling.SchedulingResult{
					ProfileResults: map[string]*scheduling.ProfileRunResult{},
				},
			},
			wantHeaders: map[string]string{},
		},
		{
			name:            "profile set but TargetEndpoints empty writes no header",
			sessionHeader:   "x-session-token-prefill",
			profileName:     "prefill",
			initialResponse: &fwkrh.Response{RequestID: "req-empty-ep", Headers: make(map[string]string)},
			targetPod:       targetEndpoint,
			request: &scheduling.InferenceRequest{
				RequestID: "req-empty-ep",
				SchedulingResult: &scheduling.SchedulingResult{
					ProfileResults: map[string]*scheduling.ProfileRunResult{
						"prefill": {TargetEndpoints: []scheduling.Endpoint{}},
					},
				},
			},
			wantHeaders: map[string]string{},
		},
		{
			name:            "profile set but nil SchedulingResult writes no header",
			sessionHeader:   "x-session-token-prefill",
			profileName:     "prefill",
			initialResponse: &fwkrh.Response{RequestID: "req-nil-sr", Headers: make(map[string]string)},
			targetPod:       targetEndpoint,
			request:         &scheduling.InferenceRequest{RequestID: "req-nil-sr"},
			wantHeaders:     map[string]string{},
		},
		{
			name:            "profile set but nil request writes no header",
			sessionHeader:   "x-session-token-prefill",
			profileName:     "prefill",
			initialResponse: &fwkrh.Response{RequestID: "req-nil-req", Headers: make(map[string]string)},
			targetPod:       targetEndpoint,
			request:         nil,
			wantHeaders:     map[string]string{},
		},
	}

	ctx := utils.NewTestContext(t)

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			s := sessionaffinity.NewSessionAffinity("test-scorer", test.sessionHeader, test.profileName)
			s.ResponseHeader(ctx, test.request, test.initialResponse, test.targetPod)

			if test.initialResponse == nil {
				return
			}

			if diff := cmp.Diff(test.wantHeaders, test.initialResponse.Headers); diff != "" {
				t.Errorf("Unexpected output (-want +got): %v", diff)
			}
		})
	}
}

func TestSessionAffinity_FactoryProfileName(t *testing.T) {
	tests := []struct {
		name      string
		profiles  sets.Set[string]
		params    string
		expectErr bool
	}{
		{name: "defined profile", profiles: sets.New("prefill", "decode"), params: `{"profileName":"prefill"}`},
		{name: "defined profile with session_id", profiles: sets.New("prefill", "decode"), params: `{"strategy":"session_id","profileName":"prefill"}`},
		{name: "undefined profile rejected", profiles: sets.New("prefill", "decode"), params: `{"profileName":"prefil"}`, expectErr: true},
		{name: "undefined profile with session_id rejected", profiles: sets.New("prefill", "decode"), params: `{"strategy":"session_id","profileName":"prefil"}`, expectErr: true},
		{name: "profileName omitted", profiles: sets.New("prefill", "decode"), params: `{}`},
		{name: "profiles unknown to the handle", params: `{"profileName":"prefil"}`},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			handle := utils.NewTestHandleWithSchedulingProfiles(utils.NewTestContext(t), test.profiles)
			_, err := sessionaffinity.Factory("test", plugin.StrictDecoder(json.RawMessage(test.params)), handle)
			if test.expectErr {
				if err == nil || !strings.Contains(err.Error(), "scheduling profile 'prefil' is not defined") {
					t.Fatalf("expected undefined profile error, got %v", err)
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
		})
	}
}

func TestSessionAffinity_FactoryValidation(t *testing.T) {
	tests := []struct {
		name      string
		params    string
		expectErr bool
	}{
		{name: "empty params default to encoded_endpoint_header", params: "", expectErr: false},
		{name: "explicit encoded_endpoint_header", params: `{"strategy":"encoded_endpoint_header"}`, expectErr: false},
		{name: "session_id with defaults", params: `{"strategy":"session_id"}`, expectErr: false},
		{name: "session_id with attribute source", params: `{"strategy":"session_id","sessionIdConfig":{"sources":[{"attribute":"agent-identity"}]}}`, expectErr: false},
		{name: "session_id header then attribute fallback sources", params: `{"strategy":"session_id","sessionIdConfig":{"sources":[{"header":"x-session-id"},{"attribute":"agent-identity"}]}}`, expectErr: false},
		{name: "session_id empty sources defaults, valid", params: `{"strategy":"session_id","sessionIdConfig":{"sources":[]}}`, expectErr: false},
		{name: "session_id zero ttl defaults, valid", params: `{"strategy":"session_id","sessionIdConfig":{"evictionTtlSeconds":0}}`, expectErr: false},
		{name: "unknown strategy rejected", params: `{"strategy":"bogus"}`, expectErr: true},
		{name: "session_id source with both header and attribute rejected", params: `{"strategy":"session_id","sessionIdConfig":{"sources":[{"header":"h","attribute":"a"}]}}`, expectErr: true},
		{name: "session_id negative ttl rejected", params: `{"strategy":"session_id","sessionIdConfig":{"evictionTtlSeconds":-1}}`, expectErr: true},
		{name: "session_id negative sweep rejected", params: `{"strategy":"session_id","sessionIdConfig":{"evictionSweepSeconds":-1}}`, expectErr: true},
	}

	handle := utils.NewTestHandle(utils.NewTestContext(t))
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			var raw json.RawMessage
			if test.params != "" {
				raw = json.RawMessage(test.params)
			}
			p, err := sessionaffinity.Factory("test", plugin.StrictDecoder(raw), handle)
			if test.expectErr {
				if err == nil {
					t.Fatalf("expected error, got plugin %v", p)
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if p == nil {
				t.Fatal("expected a plugin instance")
			}
		})
	}
}

// A session-id source naming a session-id-producer resolves to that producer's
// typed SessionID key. The scorer accepts any string kind and declares the key
// untyped, which the data graph must accept.
func TestSessionIDSourceOnSessionIDProducerValidates(t *testing.T) {
	handle := utils.NewTestHandle(utils.NewTestContext(t))
	producer, err := sessionid.Factory("sid", json.NewDecoder(strings.NewReader(`{"headerName":"x-session-id"}`)), handle)
	if err != nil {
		t.Fatalf("session-id producer: %v", err)
	}
	scorer, err := sessionaffinity.Factory("affinity", json.NewDecoder(strings.NewReader(
		`{"strategy":"session_id","sessionIdConfig":{"sources":[{"attribute":"SessionIDDataKey","producer":"sid"}]}}`)), handle)
	if err != nil {
		t.Fatalf("session-affinity scorer: %v", err)
	}

	ordered, err := datalayer.ValidateAndOrderDataDependencies([]plugin.Plugin{producer, scorer})
	if err != nil {
		t.Fatalf("ValidateAndOrderDataDependencies() error = %v", err)
	}
	if diff := cmp.Diff([]string{producer.TypedName().String(), scorer.TypedName().String()}, ordered); diff != "" {
		t.Errorf("order mismatch (-want +got):\n%s", diff)
	}
}

// recordingRegistrar records the registrations a plugin makes.
type recordingRegistrar struct {
	registrations []fwkdl.PendingRegistration
}

func (r *recordingRegistrar) Register(registration fwkdl.PendingRegistration) error {
	r.registrations = append(r.registrations, registration)
	return nil
}

// Only the session_id strategy keeps bindings, so only it registers them for
// sharing across EPP replicas.
func TestSessionAffinity_RegisterDependencies(t *testing.T) {
	tests := []struct {
		name              string
		params            string
		wantRegistrations int
	}{
		{name: "session_id_shares_bindings", params: `{"strategy":"session_id"}`, wantRegistrations: 1},
		{name: "encoded_endpoint_header_registers_nothing", params: `{"strategy":"encoded_endpoint_header"}`, wantRegistrations: 0},
	}

	handle := utils.NewTestHandle(utils.NewTestContext(t))
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			p, err := sessionaffinity.Factory("test", plugin.StrictDecoder(json.RawMessage(test.params)), handle)
			if err != nil {
				t.Fatalf("Factory: %v", err)
			}
			registrar := &recordingRegistrar{}
			if err := p.(fwkdl.Registrant).RegisterDependencies(registrar); err != nil {
				t.Fatalf("RegisterDependencies: %v", err)
			}

			if got := len(registrar.registrations); got != test.wantRegistrations {
				t.Fatalf("registrations = %d, want %d", got, test.wantRegistrations)
			}
			for _, registration := range registrar.registrations {
				_, contributes := registration.Extractor.(fwkdl.CrossReplicaContributor)
				_, imports := registration.Extractor.(fwkdl.CrossReplicaImporter)
				if !contributes || !imports {
					t.Errorf("extractor %s: contributes = %v, imports = %v, want both", registration.Extractor.TypedName(), contributes, imports)
				}
			}
		})
	}
}
