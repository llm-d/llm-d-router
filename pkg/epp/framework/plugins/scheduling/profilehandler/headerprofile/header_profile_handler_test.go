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

package headerprofile

import (
	"context"
	"encoding/json"
	"maps"
	"net/http"
	"strings"
	"testing"

	"github.com/go-logr/logr"
	"github.com/google/go-cmp/cmp"
	"sigs.k8s.io/controller-runtime/pkg/log"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
)

type fakeSchedulerProfile struct{}

func (f *fakeSchedulerProfile) Run(_ context.Context, _ *fwksched.InferenceRequest, _ []fwksched.Endpoint) (*fwksched.ProfileRunResult, error) {
	return &fwksched.ProfileRunResult{}, nil
}

// infoCaptureSink is a logr.LogSink that records every Info call. Used to verify the
// diagnostic fields Pick logs when no profile can be resolved.
type infoCaptureSink struct {
	calls []capturedInfo
}

type capturedInfo struct {
	msg string
	kv  []any
}

func (s *infoCaptureSink) Init(_ logr.RuntimeInfo) {}
func (s *infoCaptureSink) Enabled(_ int) bool      { return true }
func (s *infoCaptureSink) Info(_ int, msg string, kv ...any) {
	s.calls = append(s.calls, capturedInfo{msg: msg, kv: kv})
}
func (s *infoCaptureSink) Error(_ error, _ string, _ ...any) {}
func (s *infoCaptureSink) WithValues(_ ...any) logr.LogSink  { return s }
func (s *infoCaptureSink) WithName(_ string) logr.LogSink    { return s }

// value returns the value logged under key in the first captured call, or nil if no
// call was captured or none of its keys match.
func (s *infoCaptureSink) value(key string) any {
	if len(s.calls) == 0 {
		return nil
	}
	kv := s.calls[0].kv
	for i := 0; i+1 < len(kv); i += 2 {
		if kv[i] == key {
			return kv[i+1]
		}
	}
	return nil
}

func TestNewHeaderProfileHandler(t *testing.T) {
	handler := NewHeaderProfileHandler(reqcommon.EPPProfileHeaderKey, defaultProfileName)

	wantTypedName := fwkplugin.TypedName{
		Type: HeaderProfileHandlerType,
		Name: HeaderProfileHandlerType,
	}
	if diff := cmp.Diff(wantTypedName, handler.TypedName()); diff != "" {
		t.Errorf("Unexpected TypedName (-want +got): %s", diff)
	}
}

func TestNewHeaderProfileHandlerEmptyFallsBackToDefault(t *testing.T) {
	// The constructor itself must uphold the "never empty" invariant, independent of the
	// Factory: an empty headerName/defaultProfile must not produce a handler that can
	// never match any request (request.Headers[""] is always empty, and an empty
	// defaultProfile could never name a real schedulingProfiles entry).
	handler := NewHeaderProfileHandler("", "")
	if handler.headerName != reqcommon.EPPProfileHeaderKey {
		t.Errorf("Expected headerName %q, got %q", reqcommon.EPPProfileHeaderKey, handler.headerName)
	}
	if handler.defaultProfile != defaultProfileName {
		t.Errorf("Expected defaultProfile %q, got %q", defaultProfileName, handler.defaultProfile)
	}
}

func TestHeaderProfileHandlerFactory(t *testing.T) {
	tests := []struct {
		name                      string
		rawParameters             string
		wantHeaderName            string
		wantDefaultProfile        string
		wantPrefillProfile        string
		wantReportPrefillEndpoint bool
		wantErr                   bool
	}{
		{
			name:               "no_parameters_uses_default_header_and_default_profile",
			rawParameters:      "",
			wantHeaderName:     reqcommon.EPPProfileHeaderKey,
			wantDefaultProfile: defaultProfileName,
		},
		{
			name:               "prefill_profile_name_is_trimmed",
			rawParameters:      `{"prefillProfileName": " ph200 "}`,
			wantHeaderName:     reqcommon.EPPProfileHeaderKey,
			wantDefaultProfile: defaultProfileName,
			wantPrefillProfile: "ph200",
		},
		{
			name:                      "prefill_endpoint_report_defaults_the_profile_name",
			rawParameters:             `{"reportPrefillEndpoint": true}`,
			wantHeaderName:            reqcommon.EPPProfileHeaderKey,
			wantDefaultProfile:        defaultProfileName,
			wantPrefillProfile:        "prefill",
			wantReportPrefillEndpoint: true,
		},
		{
			name:                      "prefill_endpoint_report_of_a_named_profile",
			rawParameters:             `{"reportPrefillEndpoint": true, "prefillProfileName": "ph200"}`,
			wantHeaderName:            reqcommon.EPPProfileHeaderKey,
			wantDefaultProfile:        defaultProfileName,
			wantPrefillProfile:        "ph200",
			wantReportPrefillEndpoint: true,
		},
		{
			name:          "the_parameter_that_report_prefill_endpoint_replaced_is_an_error",
			rawParameters: `{"prefillProfile": "prefill"}`,
			wantErr:       true,
		},
		{
			name:               "custom_header_name",
			rawParameters:      `{"headerName": "x-profile"}`,
			wantHeaderName:     "x-profile",
			wantDefaultProfile: defaultProfileName,
		},
		{
			name:               "custom_header_name_with_mixed_case_and_padding_is_normalized",
			rawParameters:      `{"headerName": "  X-Custom-Profile  "}`,
			wantHeaderName:     "x-custom-profile",
			wantDefaultProfile: defaultProfileName,
		},
		{
			name:               "whitespace_only_header_name_falls_back_to_the_default",
			rawParameters:      `{"headerName": "   "}`,
			wantHeaderName:     reqcommon.EPPProfileHeaderKey,
			wantDefaultProfile: defaultProfileName,
		},
		{
			name:               "custom_default_profile",
			rawParameters:      `{"defaultProfile": "prefill"}`,
			wantHeaderName:     reqcommon.EPPProfileHeaderKey,
			wantDefaultProfile: "prefill",
		},
		{
			name:               "whitespace_only_default_profile_falls_back_to_the_default",
			rawParameters:      `{"defaultProfile": "   "}`,
			wantHeaderName:     reqcommon.EPPProfileHeaderKey,
			wantDefaultProfile: defaultProfileName,
		},
		{
			name:          "malformed_json_returns_an_error",
			rawParameters: `{invalid}`,
			wantErr:       true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// StrictDecoder is what the framework actually passes to factories
			// (DisallowUnknownFields), so use it here too rather than a plain decoder.
			decoder := fwkplugin.StrictDecoder(json.RawMessage(tt.rawParameters))

			plugin, err := HeaderProfileHandlerFactory("custom-name", decoder, fwkplugin.NewEppHandle(t.Context(), nil))
			if tt.wantErr {
				if err == nil {
					t.Fatalf("Factory() expected error, got nil")
				}
				return
			}
			if err != nil {
				t.Fatalf("Factory() returned unexpected error: %v", err)
			}

			handler, ok := plugin.(*HeaderProfileHandler)
			if !ok {
				t.Fatalf("Expected *HeaderProfileHandler, got %T", plugin)
			}

			wantTypedName := fwkplugin.TypedName{
				Type: HeaderProfileHandlerType,
				Name: "custom-name",
			}
			if diff := cmp.Diff(wantTypedName, handler.TypedName()); diff != "" {
				t.Errorf("Unexpected TypedName (-want +got): %s", diff)
			}
			if handler.headerName != tt.wantHeaderName {
				t.Errorf("Expected headerName %q, got %q", tt.wantHeaderName, handler.headerName)
			}
			if handler.defaultProfile != tt.wantDefaultProfile {
				t.Errorf("Expected defaultProfile %q, got %q", tt.wantDefaultProfile, handler.defaultProfile)
			}
			if got := handler.prefillProfile(); got != tt.wantPrefillProfile {
				t.Errorf("Expected prefill profile %q, got %q", tt.wantPrefillProfile, got)
			}
			if handler.reportPrefillEndpoint != tt.wantReportPrefillEndpoint {
				t.Errorf("Expected reportPrefillEndpoint %t, got %t", tt.wantReportPrefillEndpoint, handler.reportPrefillEndpoint)
			}
		})
	}
}

func TestHeaderProfileNoMatchError(t *testing.T) {
	handler := NewHeaderProfileHandler(reqcommon.EPPProfileHeaderKey, defaultProfileName)

	tests := []struct {
		name           string
		profileName    string
		wantErrContain string
	}{
		{
			name:           "empty profile name reports missing header",
			profileName:    "",
			wantErrContain: `missing "x-llm-d-epp-profile" header`,
		},
		{
			name:           "non-empty profile name reports the unconfigured value",
			profileName:    "prefill",
			wantErrContain: `no scheduling profile configured for "x-llm-d-epp-profile" header value "prefill"`,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := handler.noMatchError(tt.profileName)
			if err == nil {
				t.Fatalf("noMatchError() returned nil, want an error")
			}
			if !strings.Contains(err.Error(), tt.wantErrContain) {
				t.Errorf("noMatchError() = %q, want it to contain %q", err.Error(), tt.wantErrContain)
			}
		})
	}
}

func TestHeaderProfileDefaultProfileNotConfiguredError(t *testing.T) {
	handler := NewHeaderProfileHandler(reqcommon.EPPProfileHeaderKey, "prefill")

	err := handler.defaultProfileNotConfiguredError()
	if err == nil {
		t.Fatalf("defaultProfileNotConfiguredError() returned nil, want an error")
	}
	wantErrContain := `defaultProfile "prefill" is not a configured scheduling profile`
	if !strings.Contains(err.Error(), wantErrContain) {
		t.Errorf("defaultProfileNotConfiguredError() = %q, want it to contain %q", err.Error(), wantErrContain)
	}
}

func TestHeaderProfileWithName(t *testing.T) {
	handler := NewHeaderProfileHandler(reqcommon.EPPProfileHeaderKey, defaultProfileName).WithName("renamed")

	if handler.TypedName().Name != "renamed" {
		t.Errorf("Expected Name to be %q, got %q", "renamed", handler.TypedName().Name)
	}
	if handler.TypedName().Type != HeaderProfileHandlerType {
		t.Errorf("Expected Type to remain %q, got %q", HeaderProfileHandlerType, handler.TypedName().Type)
	}
}

func TestHeaderProfilePick(t *testing.T) {
	encodeProfile := &fakeSchedulerProfile{}
	decodeProfile := &fakeSchedulerProfile{}
	profiles := map[string]fwksched.SchedulerProfile{
		"encode": encodeProfile,
		"decode": decodeProfile,
	}

	tests := []struct {
		name           string
		request        *fwksched.InferenceRequest
		profiles       map[string]fwksched.SchedulerProfile
		profileResults map[string]*fwksched.ProfileRunResult
		wantProfiles   map[string]fwksched.SchedulerProfile
	}{
		{
			name:           "header names a configured profile, not yet run",
			request:        &fwksched.InferenceRequest{Headers: map[string]string{reqcommon.EPPProfileHeaderKey: "encode"}},
			profiles:       profiles,
			profileResults: map[string]*fwksched.ProfileRunResult{},
			wantProfiles:   map[string]fwksched.SchedulerProfile{"encode": encodeProfile},
		},
		{
			name:     "selected profile already ran",
			request:  &fwksched.InferenceRequest{Headers: map[string]string{reqcommon.EPPProfileHeaderKey: "encode"}},
			profiles: profiles,
			profileResults: map[string]*fwksched.ProfileRunResult{
				"encode": {TargetEndpoints: nil},
			},
			wantProfiles: map[string]fwksched.SchedulerProfile{},
		},
		{
			// With more than one profile configured, a missing header falls back to
			// defaultProfile ("decode" here, the package default) rather than failing.
			name:           "missing header falls back to the default profile",
			request:        &fwksched.InferenceRequest{Headers: map[string]string{}},
			profiles:       profiles,
			profileResults: map[string]*fwksched.ProfileRunResult{},
			wantProfiles:   map[string]fwksched.SchedulerProfile{"decode": decodeProfile},
		},
		{
			name:           "header names an unconfigured profile",
			request:        &fwksched.InferenceRequest{Headers: map[string]string{reqcommon.EPPProfileHeaderKey: "prefill"}},
			profiles:       profiles,
			profileResults: map[string]*fwksched.ProfileRunResult{},
			wantProfiles:   map[string]fwksched.SchedulerProfile{},
		},
		{
			name:           "header value has surrounding whitespace, still matches",
			request:        &fwksched.InferenceRequest{Headers: map[string]string{reqcommon.EPPProfileHeaderKey: "  encode  "}},
			profiles:       profiles,
			profileResults: map[string]*fwksched.ProfileRunResult{},
			wantProfiles:   map[string]fwksched.SchedulerProfile{"encode": encodeProfile},
		},
		{
			// A whitespace-only value is treated as missing, so it also falls back to
			// the default profile, same as a header that is absent entirely.
			name:           "whitespace-only header value falls back to the default profile",
			request:        &fwksched.InferenceRequest{Headers: map[string]string{reqcommon.EPPProfileHeaderKey: "   "}},
			profiles:       profiles,
			profileResults: map[string]*fwksched.ProfileRunResult{},
			wantProfiles:   map[string]fwksched.SchedulerProfile{"decode": decodeProfile},
		},
		{
			// Unlike the header name, the header value is matched case-sensitively
			// against the configured profile names: only the name gets normalized to
			// match how the EPP's request handler stores it, since that's a fixed key
			// this plugin controls, but the value is caller-supplied and compared
			// verbatim against schedulingProfiles names.
			name:           "header value case does not match the configured profile name",
			request:        &fwksched.InferenceRequest{Headers: map[string]string{reqcommon.EPPProfileHeaderKey: "Encode"}},
			profiles:       profiles,
			profileResults: map[string]*fwksched.ProfileRunResult{},
			wantProfiles:   map[string]fwksched.SchedulerProfile{},
		},
		{
			// With exactly one configured profile, it always runs -- even with no
			// header at all -- since there is nothing else to choose. This is
			// what makes a deployment scaled down to a single stage work without
			// swapping to a different profile handler.
			name:           "single configured profile runs with no header",
			request:        &fwksched.InferenceRequest{Headers: map[string]string{}},
			profiles:       map[string]fwksched.SchedulerProfile{"decode": decodeProfile},
			profileResults: map[string]*fwksched.ProfileRunResult{},
			wantProfiles:   map[string]fwksched.SchedulerProfile{"decode": decodeProfile},
		},
		{
			// The single-profile shortcut is unconditional: even a header naming a
			// profile that isn't configured doesn't stop the one configured profile
			// from running.
			name:           "single configured profile runs even with an unrecognized header value",
			request:        &fwksched.InferenceRequest{Headers: map[string]string{reqcommon.EPPProfileHeaderKey: "prefill"}},
			profiles:       map[string]fwksched.SchedulerProfile{"decode": decodeProfile},
			profileResults: map[string]*fwksched.ProfileRunResult{},
			wantProfiles:   map[string]fwksched.SchedulerProfile{"decode": decodeProfile},
		},
	}

	handler := NewHeaderProfileHandler(reqcommon.EPPProfileHeaderKey, defaultProfileName)
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := handler.Pick(context.Background(), tt.request, tt.profiles, tt.profileResults)
			if diff := cmp.Diff(tt.wantProfiles, got); diff != "" {
				t.Errorf("Pick() returned unexpected profiles (-want +got): %s", diff)
			}
		})
	}
}

func TestHeaderProfilePickLogsMismatchDiagnostics(t *testing.T) {
	profiles := map[string]fwksched.SchedulerProfile{
		"encode": &fakeSchedulerProfile{},
		"decode": &fakeSchedulerProfile{},
	}
	handler := NewHeaderProfileHandler(reqcommon.EPPProfileHeaderKey, defaultProfileName)
	request := &fwksched.InferenceRequest{Headers: map[string]string{reqcommon.EPPProfileHeaderKey: "prefill"}}

	sink := &infoCaptureSink{}
	ctx := log.IntoContext(context.Background(), logr.New(sink))

	got := handler.Pick(ctx, request, profiles, map[string]*fwksched.ProfileRunResult{})
	if len(got) != 0 {
		t.Fatalf("Pick() returned %d profiles, want 0", len(got))
	}

	if len(sink.calls) != 1 {
		t.Fatalf("expected exactly one log call, got %d", len(sink.calls))
	}
	if diff := cmp.Diff([]string{"decode", "encode"}, sink.value("registeredProfiles")); diff != "" {
		t.Errorf("logged registeredProfiles (-want +got): %s", diff)
	}
	if got := sink.value("resolvedProfileName"); got != "prefill" {
		t.Errorf("logged resolvedProfileName = %v, want %q", got, "prefill")
	}
	if sink.value("error") == nil {
		t.Errorf("expected an error field to be logged")
	}
}

func TestHeaderProfilePickCustomDefaultProfile(t *testing.T) {
	encodeProfile := &fakeSchedulerProfile{}
	prefillProfile := &fakeSchedulerProfile{}
	profiles := map[string]fwksched.SchedulerProfile{
		"encode":  encodeProfile,
		"prefill": prefillProfile,
	}

	tests := []struct {
		name         string
		request      *fwksched.InferenceRequest
		wantProfiles map[string]fwksched.SchedulerProfile
	}{
		{
			name:         "missing header falls back to the configured custom default",
			request:      &fwksched.InferenceRequest{Headers: map[string]string{}},
			wantProfiles: map[string]fwksched.SchedulerProfile{"prefill": prefillProfile},
		},
		{
			// The default is only a fallback for a missing header; an explicit header
			// still wins even when it names a different profile than the default.
			name:         "explicit header overrides the custom default",
			request:      &fwksched.InferenceRequest{Headers: map[string]string{reqcommon.EPPProfileHeaderKey: "encode"}},
			wantProfiles: map[string]fwksched.SchedulerProfile{"encode": encodeProfile},
		},
	}

	// defaultProfile "prefill" is configured but is not itself named "decode", proving
	// the fallback uses the configured value rather than the package default.
	handler := NewHeaderProfileHandler(reqcommon.EPPProfileHeaderKey, "prefill")
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := handler.Pick(context.Background(), tt.request, profiles, map[string]*fwksched.ProfileRunResult{})
			if diff := cmp.Diff(tt.wantProfiles, got); diff != "" {
				t.Errorf("Pick() returned unexpected profiles (-want +got): %s", diff)
			}
		})
	}
}

func TestHeaderProfilePickDefaultProfileNotConfiguredStillErrors(t *testing.T) {
	// defaultProfile ("decode") names a profile that isn't in schedulingProfiles here;
	// the fallback itself failing must not be mistaken for success, and the reported
	// reason must still describe the real cause (the missing header), not the
	// unconfigured default it tried.
	profiles := map[string]fwksched.SchedulerProfile{
		"encode":  &fakeSchedulerProfile{},
		"prefill": &fakeSchedulerProfile{},
	}
	handler := NewHeaderProfileHandler(reqcommon.EPPProfileHeaderKey, defaultProfileName)
	request := &fwksched.InferenceRequest{Headers: map[string]string{}}

	got := handler.Pick(context.Background(), request, profiles, map[string]*fwksched.ProfileRunResult{})
	if len(got) != 0 {
		t.Fatalf("Pick() returned %d profiles, want 0", len(got))
	}

	_, err := handler.ProcessResults(context.Background(), request, map[string]*fwksched.ProfileRunResult{})
	if err == nil {
		t.Fatalf("ProcessResults() expected error, got nil")
	}
	if !strings.Contains(err.Error(), `missing "x-llm-d-epp-profile" header`) {
		t.Errorf("ProcessResults() error = %q, want it to report the missing header, not the failed default", err.Error())
	}
}

func TestHeaderProfileProcessResults(t *testing.T) {
	successResult := &fwksched.ProfileRunResult{
		TargetEndpoints: nil,
	}

	tests := []struct {
		name            string
		request         *fwksched.InferenceRequest
		profileResults  map[string]*fwksched.ProfileRunResult
		wantResult      *fwksched.SchedulingResult
		wantErr         bool
		wantErrContains string
	}{
		{
			name: "single successful profile",
			profileResults: map[string]*fwksched.ProfileRunResult{
				"encode": successResult,
			},
			wantResult: &fwksched.SchedulingResult{
				ProfileResults: map[string]*fwksched.ProfileRunResult{
					"encode": successResult,
				},
				PrimaryProfileName: "encode",
			},
		},
		{
			name:            "no profiles selected, nil request, reports missing header",
			request:         nil,
			profileResults:  map[string]*fwksched.ProfileRunResult{},
			wantErr:         true,
			wantErrContains: `missing "x-llm-d-epp-profile" header`,
		},
		{
			name:            "no profiles selected, empty header, reports missing header",
			request:         &fwksched.InferenceRequest{Headers: map[string]string{}},
			profileResults:  map[string]*fwksched.ProfileRunResult{},
			wantErr:         true,
			wantErrContains: `missing "x-llm-d-epp-profile" header`,
		},
		{
			name:            "no profiles selected, unconfigured header value, reports the value",
			request:         &fwksched.InferenceRequest{Headers: map[string]string{reqcommon.EPPProfileHeaderKey: "prefill"}},
			profileResults:  map[string]*fwksched.ProfileRunResult{},
			wantErr:         true,
			wantErrContains: `no scheduling profile configured for "x-llm-d-epp-profile" header value "prefill"`,
		},
		{
			name: "multiple profiles returns error",
			profileResults: map[string]*fwksched.ProfileRunResult{
				"encode": successResult,
				"decode": successResult,
			},
			wantErr:         true,
			wantErrContains: "is intended to run a single profile per request, got 2",
		},
		{
			name: "nil result (profile execution failure) returns error",
			profileResults: map[string]*fwksched.ProfileRunResult{
				"encode": nil,
			},
			wantErr:         true,
			wantErrContains: "failed to run scheduler profile 'encode'",
		},
	}

	handler := NewHeaderProfileHandler(reqcommon.EPPProfileHeaderKey, defaultProfileName)
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := handler.ProcessResults(context.Background(), tt.request, tt.profileResults)

			if tt.wantErr {
				if err == nil {
					t.Fatalf("ProcessResults() expected error, got nil")
				}
				if tt.wantErrContains != "" && !strings.Contains(err.Error(), tt.wantErrContains) {
					t.Errorf("ProcessResults() error = %q, want it to contain %q", err.Error(), tt.wantErrContains)
				}
				return
			}

			if err != nil {
				t.Fatalf("ProcessResults() unexpected error: %v", err)
			}

			if diff := cmp.Diff(tt.wantResult, got); diff != "" {
				t.Errorf("Unexpected SchedulingResult (-want +got): %s", diff)
			}
		})
	}
}

// TestHeaderProfileProcessResultsPrefillProfileName covers how the handler names the
// prefill stage: by prefillProfileName, by the default name when it only reports the
// prefill endpoint, and otherwise not at all, which leaves the field for the scheduler to
// default.
func TestHeaderProfileProcessResultsPrefillProfileName(t *testing.T) {
	tests := []struct {
		name                  string
		prefillProfileName    string
		reportPrefillEndpoint bool
		want                  string
	}{
		{name: "prefill_profile_name", prefillProfileName: "prefill-h200", want: "prefill-h200"},
		{name: "prefill_endpoint_report", reportPrefillEndpoint: true, want: "prefill"},
		{name: "both", prefillProfileName: "prefill-h200", reportPrefillEndpoint: true, want: "prefill-h200"},
		{name: "neither_leaves_it_to_the_scheduler"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			h := NewHeaderProfileHandler("", "").
				WithPrefillProfileName(tt.prefillProfileName).
				WithReportPrefillEndpoint(tt.reportPrefillEndpoint)
			got, err := h.ProcessResults(context.Background(), nil, map[string]*fwksched.ProfileRunResult{"decode": {}})
			if err != nil {
				t.Fatalf("ProcessResults() unexpected error: %v", err)
			}
			if got.PrefillProfileName != tt.want {
				t.Errorf("PrefillProfileName = %q, want %q", got.PrefillProfileName, tt.want)
			}
		})
	}
}

func prefillTarget(rank int, byHeader bool, space routing.DataParallelRankSpace) *fwkdl.EndpointMetadata {
	return &fwkdl.EndpointMetadata{Address: "10.0.0.7", Port: "8000", RankIndex: rank, RankByHeader: byHeader, RankSpace: space}
}

func prefillHeaders(rank, space string) map[string]string {
	return map[string]string{
		routing.PrefillEndpointHeader:         "10.0.0.7:8000",
		routing.PrefillDataParallelRankHeader: rank, routing.PrefillDataParallelRankSpaceHeader: space,
	}
}

func TestHeaderProfileResponseHeader(t *testing.T) {
	endpoint := func(address, port string) *fwkdl.EndpointMetadata {
		return &fwkdl.EndpointMetadata{Address: address, Port: port}
	}
	result := func(profile string) *fwksched.SchedulingResult {
		return &fwksched.SchedulingResult{PrimaryProfileName: profile}
	}
	reporting := func(prefillProfileName string) *HeaderProfileHandler {
		return NewHeaderProfileHandler("", "").WithPrefillProfileName(prefillProfileName).WithReportPrefillEndpoint(true)
	}
	served := func(hostPort string) map[string]any {
		return map[string]any{metadata.DestinationEndpointNamespace: map[string]any{metadata.DestinationEndpointServedKey: hostPort}}
	}
	tests := []struct {
		name        string
		handler     *HeaderProfileHandler
		result      *fwksched.SchedulingResult
		reqMetadata map[string]any
		target      *fwkdl.EndpointMetadata
		wantHeaders map[string]string
	}{
		{
			name:        "prefill_profile_reports_the_served_endpoint",
			handler:     reporting(""),
			result:      result("prefill"),
			reqMetadata: served("10.0.0.7:8000"),
			target:      endpoint("10.0.0.7", "8000"),
			wantHeaders: map[string]string{routing.PrefillEndpointHeader: "10.0.0.7:8000"},
		},
		{
			name:        "served_endpoint_wins_over_the_picked_endpoint",
			handler:     reporting(""),
			result:      result("prefill"),
			reqMetadata: served("10.0.0.8:8000"),
			target:      endpoint("10.0.0.7", "8000"),
			wantHeaders: map[string]string{routing.PrefillEndpointHeader: "10.0.0.8:8000"},
		},
		{
			name:        "picked_endpoint_when_the_proxy_reports_none",
			handler:     reporting(""),
			result:      result("prefill"),
			target:      endpoint("fd00::7", "8000"),
			wantHeaders: map[string]string{routing.PrefillEndpointHeader: "[fd00::7]:8000"},
		},
		{
			name:        "picked_endpoint_when_the_metadata_has_no_served_key",
			handler:     reporting(""),
			result:      result("prefill"),
			reqMetadata: map[string]any{metadata.DestinationEndpointNamespace: map[string]any{metadata.DestinationEndpointKey: "10.0.0.7:8000,10.0.0.8:8000"}},
			target:      endpoint("10.0.0.7", "8000"),
			wantHeaders: map[string]string{routing.PrefillEndpointHeader: "10.0.0.7:8000"},
		},
		{
			name:        "nothing_to_report_without_served_or_picked_endpoint",
			handler:     reporting(""),
			result:      result("prefill"),
			wantHeaders: map[string]string{},
		},
		{
			name:        "other_profile_reports_nothing",
			handler:     reporting(""),
			result:      result("decode"),
			reqMetadata: served("10.0.0.9:8000"),
			target:      endpoint("10.0.0.9", "8000"),
			wantHeaders: map[string]string{},
		},
		{
			name:        "configured_prefill_profile_name",
			handler:     reporting("pf"),
			result:      result("pf"),
			target:      endpoint("10.0.0.7", "8000"),
			wantHeaders: map[string]string{routing.PrefillEndpointHeader: "10.0.0.7:8000"},
		},
		{
			name:        "default_prefill_name_is_not_reported_when_another_is_configured",
			handler:     reporting("pf"),
			result:      result("prefill"),
			target:      endpoint("10.0.0.7", "8000"),
			wantHeaders: map[string]string{},
		},
		{
			name:        "disabled_by_default",
			handler:     NewHeaderProfileHandler("", ""),
			result:      result("prefill"),
			reqMetadata: served("10.0.0.7:8000"),
			target:      endpoint("10.0.0.7", "8000"),
			wantHeaders: map[string]string{},
		},
		{
			name:        "no_scheduling_result_reports_nothing",
			handler:     reporting(""),
			target:      endpoint("10.0.0.7", "8000"),
			wantHeaders: map[string]string{},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			request := &fwksched.InferenceRequest{SchedulingResult: tt.result}
			response := &fwkrh.Response{Headers: map[string]string{}, ReqMetadata: tt.reqMetadata}
			tt.handler.ResponseHeader(context.Background(), request, response, tt.target)
			if diff := cmp.Diff(tt.wantHeaders, response.Headers); diff != "" {
				t.Errorf("response headers mismatch (-want +got):\n%s", diff)
			}
		})
	}

	t.Run("prefill_profile_name_alone_reports_no_header", func(t *testing.T) {
		h := NewHeaderProfileHandler("", "").WithPrefillProfileName("prefill-h200")
		request := &fwksched.InferenceRequest{SchedulingResult: result("prefill-h200")}
		response := &fwkrh.Response{Headers: map[string]string{}, ReqMetadata: served("10.0.0.7:8000")}
		h.ResponseHeader(context.Background(), request, response, endpoint("10.0.0.7", "8000"))
		if diff := cmp.Diff(map[string]string{}, response.Headers); diff != "" {
			t.Errorf("response headers mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("nil_request_response_and_headers_map_are_no_ops", func(t *testing.T) {
		h := NewHeaderProfileHandler("", "").WithReportPrefillEndpoint(true)
		request := &fwksched.InferenceRequest{SchedulingResult: result("prefill")}
		h.ResponseHeader(context.Background(), nil, &fwkrh.Response{Headers: map[string]string{}}, endpoint("10.0.0.7", "8000"))
		h.ResponseHeader(context.Background(), request, nil, endpoint("10.0.0.7", "8000"))
		h.ResponseHeader(context.Background(), request, &fwkrh.Response{}, endpoint("10.0.0.7", "8000"))
	})

	t.Run("prefill_dp_rank_reporting", func(t *testing.T) {
		plugin, err := HeaderProfileHandlerFactory(
			"hp",
			json.NewDecoder(strings.NewReader(`{"reportPrefillEndpoint":true,"reportPrefillRank":true}`)),
			fwkplugin.NewEppHandle(t.Context(), nil),
		)
		if err != nil {
			t.Fatalf("HeaderProfileHandlerFactory(reportPrefillRank=true): %v", err)
		}
		reportingHandler, ok := plugin.(*HeaderProfileHandler)
		if !ok {
			t.Fatalf("factory returned %T, want *HeaderProfileHandler", plugin)
		}
		defaultHandler := NewHeaderProfileHandler("", "").WithReportPrefillEndpoint(true)

		rankCases := []struct {
			name        string
			handler     *HeaderProfileHandler
			reqMetadata map[string]any
			target      *fwkdl.EndpointMetadata
			wantHeaders map[string]string
		}{
			{
				name:        "rank_by_header_endpoint_reports_rank_0_by_default",
				handler:     defaultHandler,
				reqMetadata: served("10.0.0.7:8000"),
				target:      &fwkdl.EndpointMetadata{Address: "10.0.0.7", Port: "8000", RankIndex: 0, RankByHeader: true},
				wantHeaders: map[string]string{
					routing.PrefillEndpointHeader:         "10.0.0.7:8000",
					routing.PrefillDataParallelRankHeader: "0",
				},
			},
			{"rank_by_header_global_reports_rank_space", defaultHandler, served("10.0.0.7:8000"),
				prefillTarget(3, true, routing.DataParallelRankSpaceGlobal), prefillHeaders("3", "global")},
			{"rank_by_header_local_reports_rank_space", defaultHandler, served("10.0.0.7:8000"),
				prefillTarget(1, true, routing.DataParallelRankSpaceLocal), prefillHeaders("1", "local")},
			{
				name:        "report_prefill_rank_reports_rank_0_on_multi_port_endpoint",
				handler:     reportingHandler,
				reqMetadata: served("10.0.0.7:30010"),
				target:      &fwkdl.EndpointMetadata{Address: "10.0.0.7", Port: "30010", RankIndex: 0, RankByHeader: false},
				wantHeaders: map[string]string{
					routing.PrefillEndpointHeader:         "10.0.0.7:30010",
					routing.PrefillDataParallelRankHeader: "0",
				},
			},
			{
				name:        "report_prefill_rank_reports_rank_1_on_multi_port_endpoint",
				handler:     reportingHandler,
				reqMetadata: served("10.0.0.7:30011"),
				target:      &fwkdl.EndpointMetadata{Address: "10.0.0.7", Port: "30011", RankIndex: 1, RankByHeader: false},
				wantHeaders: map[string]string{
					routing.PrefillEndpointHeader:         "10.0.0.7:30011",
					routing.PrefillDataParallelRankHeader: "1",
				},
			},
			{
				name:        "default_omits_rank_on_multi_port_endpoint",
				handler:     defaultHandler,
				reqMetadata: served("10.0.0.7:30011"),
				target:      &fwkdl.EndpointMetadata{Address: "10.0.0.7", Port: "30011", RankIndex: 1, RankByHeader: false},
				wantHeaders: map[string]string{
					routing.PrefillEndpointHeader: "10.0.0.7:30011",
				},
			},
			{
				name:        "fallback_to_different_served_endpoint_omits_picked_endpoint_rank",
				handler:     reportingHandler,
				reqMetadata: served("10.0.0.8:30010"),
				target:      &fwkdl.EndpointMetadata{Address: "10.0.0.7", Port: "30011", RankIndex: 1, RankByHeader: false},
				wantHeaders: map[string]string{
					routing.PrefillEndpointHeader: "10.0.0.8:30010",
				},
			},
		}
		for _, tc := range rankCases {
			t.Run(tc.name, func(t *testing.T) {
				request := &fwksched.InferenceRequest{SchedulingResult: result("prefill")}
				response := &fwkrh.Response{Headers: map[string]string{}, ReqMetadata: tc.reqMetadata}
				tc.handler.ResponseHeader(context.Background(), request, response, tc.target)
				if diff := cmp.Diff(tc.wantHeaders, response.Headers); diff != "" {
					t.Errorf("response headers mismatch (-want +got):\n%s", diff)
				}
			})
		}
	})
}

func TestHeaderProfileResponseHeader_RankSpaceCaseCleanupAndOmission(t *testing.T) {
	t.Parallel()
	key := routing.PrefillDataParallelRankSpaceHeader
	initial := map[string]string{key: "local", http.CanonicalHeaderKey(key): "local", strings.ToUpper(key): "global"}
	enabled := NewHeaderProfileHandler("", "default").WithReportPrefillEndpoint(true)
	disabled := NewHeaderProfileHandler("", "default").WithPrefillProfileName("prefill")
	global := prefillTarget(3, true, routing.DataParallelRankSpaceGlobal)
	local := prefillTarget(1, true, routing.DataParallelRankSpaceLocal)
	target, other := "10.0.0.7:8000", "10.0.0.8:8000"
	rankOnly := map[string]string{routing.PrefillEndpointHeader: target, routing.PrefillDataParallelRankHeader: "3"}
	for _, tc := range []struct {
		name            string
		handler         *HeaderProfileHandler
		primary, served string
		target          *fwkdl.EndpointMetadata
		wantHeaders     map[string]string
		wantReplaced    bool
	}{
		{"global_replacement", enabled, "prefill", target, global, prefillHeaders("3", "global"), true},
		{"local_replacement", enabled, "prefill", target, local, prefillHeaders("1", "local"), true},
		{"empty_space_omission", enabled, "prefill", target, prefillTarget(3, true, ""), rankOnly, false},
		{"unranked_omission", enabled, "prefill", target, prefillTarget(0, false, ""), map[string]string{routing.PrefillEndpointHeader: target}, false},
		{"served_mismatch_omission", enabled, "prefill", other, global, map[string]string{routing.PrefillEndpointHeader: other}, false},
		{"unrelated_profile_noop", enabled, "decode", target, global, initial, false},
		{"reporting_disabled_noop", disabled, "prefill", target, global, initial, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			tracker := &fwkrh.ResponseHeaderTracker{}
			ctx := fwkrh.WithResponseHeaderTracker(t.Context(), tracker)
			request := &fwksched.InferenceRequest{SchedulingResult: &fwksched.SchedulingResult{
				PrimaryProfileName: tc.primary, PrefillProfileName: "prefill",
			}}
			response := &fwkrh.Response{Headers: maps.Clone(initial), ReqMetadata: map[string]any{
				metadata.DestinationEndpointNamespace: map[string]any{metadata.DestinationEndpointServedKey: tc.served},
			}}
			tc.handler.ResponseHeader(ctx, request, response, tc.target)
			if diff := cmp.Diff(tc.wantHeaders, response.Headers); diff != "" {
				t.Errorf("response headers mismatch (-want +got):\n%s", diff)
			}
			if got := tracker.Has(key); got != tc.wantReplaced {
				t.Errorf("tracker.Has(%q) = %v, want %v", key, got, tc.wantReplaced)
			}
		})
	}
}

// BenchmarkHeaderProfileHandler measures every call the EPP makes to the handler
// for one prefill request of the coordinator: the two Pick rounds of the
// scheduler, ProcessResults, and the ResponseHeader that reports the prefill pod.
func BenchmarkHeaderProfileHandler(b *testing.B) {
	ctx := b.Context()
	handler := NewHeaderProfileHandler("", "").WithReportPrefillEndpoint(true)
	profiles := map[string]fwksched.SchedulerProfile{
		"encode":  &fakeSchedulerProfile{},
		"prefill": &fakeSchedulerProfile{},
		"decode":  &fakeSchedulerProfile{},
	}
	results := map[string]*fwksched.ProfileRunResult{"prefill": {}}
	request := &fwksched.InferenceRequest{Headers: map[string]string{reqcommon.EPPProfileHeaderKey: "prefill"}}
	response := &fwkrh.Response{Headers: map[string]string{}}
	target := &fwkdl.EndpointMetadata{Address: "10.0.0.7", Port: "8000"}
	b.ReportAllocs()
	for b.Loop() {
		handler.Pick(ctx, request, profiles, nil)
		handler.Pick(ctx, request, profiles, results)
		result, err := handler.ProcessResults(ctx, request, results)
		if err != nil {
			b.Fatal(err)
		}
		request.SchedulingResult = result
		handler.ResponseHeader(ctx, request, response, target)
	}
	if got := response.Headers[routing.PrefillEndpointHeader]; got != "10.0.0.7:8000" {
		b.Fatalf("Expected the prefill pod in the response, got %q", got)
	}
}
