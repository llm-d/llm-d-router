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
	"fmt"
	"maps"
	"net"
	"slices"
	"strconv"
	"strings"

	"sigs.k8s.io/controller-runtime/pkg/log"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
)

const (
	// HeaderProfileHandlerType is the type of the HeaderProfileHandler.
	HeaderProfileHandlerType = "header-profile-handler"

	// defaultProfileName is the scheduling profile run when parameters.DefaultProfile is
	// empty.
	defaultProfileName = "decode"
)

// compile-time type assertions
var (
	_ fwksched.ProfileHandler       = &HeaderProfileHandler{}
	_ fwkrh.ResponseHeaderProcessor = &HeaderProfileHandler{}
)

// parameters configures the HeaderProfileHandler.
type parameters struct {
	// HeaderName is the request header whose value names the scheduling profile to run.
	// Defaults to reqcommon.EPPProfileHeaderKey when empty.
	HeaderName string `json:"headerName"`
	// DefaultProfile is the scheduling profile to run when the header is missing or
	// blank. Defaults to defaultProfileName when empty. Useful for requests that never
	// carry the header at all - pass-through calls (e.g. /models) or a deployment that
	// doesn't disaggregate.
	DefaultProfile string `json:"defaultProfile"`
	// PrefillProfileName names the scheduling profile that runs the prefill stage. The
	// handler reports it in the SchedulingResult so prefill-aware plugins honor a
	// prefill profile that is not named "prefill". Empty is "prefill" when
	// ReportPrefillEndpoint is set, and otherwise leaves the SchedulingResult field unset
	// for the scheduler to default.
	PrefillProfileName string `json:"prefillProfileName"`
	// ReportPrefillEndpoint adds the endpoint of a request that ran the prefill profile to
	// the response as x-llm-d-prefiller-host-port. The header names a pod address and
	// reaches whoever receives the response, so only an EPP behind a coordinator sets it.
	ReportPrefillEndpoint bool `json:"reportPrefillEndpoint,omitempty"`
	// ReportPrefillRank reports the selected prefill endpoint's RankIndex in
	// x-llm-d-prefiller-data-parallel-rank even when RankByHeader is false.
	// Enable this for multi-port prefill pools (such as SGLang Rust server) when
	// the coordinator forwards disagg_prefill_dp_rank to decode.
	ReportPrefillRank bool `json:"reportPrefillRank,omitempty"`
}

// HeaderProfileHandlerFactory defines the factory function for HeaderProfileHandler.
func HeaderProfileHandlerFactory(name string, rawParameters *json.Decoder, handle fwkplugin.Handle) (fwkplugin.Plugin, error) {
	params := parameters{}
	if rawParameters != nil {
		if err := rawParameters.Decode(&params); err != nil {
			return nil, fmt.Errorf("failed to parse the parameters of the '%s' profile handler - %w", HeaderProfileHandlerType, err)
		}
	}
	handler := NewHeaderProfileHandler(params.HeaderName, params.DefaultProfile).
		WithPrefillProfileName(params.PrefillProfileName).
		WithReportPrefillEndpoint(params.ReportPrefillEndpoint).
		WithReportPrefillRank(params.ReportPrefillRank).
		WithName(name)
	for _, p := range []struct{ param, profile string }{
		{"defaultProfile", strings.TrimSpace(params.DefaultProfile)},
		{"prefillProfileName", handler.prefillProfile()},
	} {
		if err := fwkplugin.ValidateProfileName(handle, p.profile); err != nil {
			return nil, fmt.Errorf("invalid %s of the '%s' profile handler - %w", p.param, HeaderProfileHandlerType, err)
		}
	}
	return handler, nil
}

// NewHeaderProfileHandler trims and defaults both arguments, additionally
// lowercasing headerName to match how the EPP stores ingested header keys
// (pkg/epp/handlers/request.go); defaultProfile stays case-sensitive since it names a
// schedulingProfiles entry.
func NewHeaderProfileHandler(headerName, defaultProfile string) *HeaderProfileHandler {
	headerName = strings.ToLower(strings.TrimSpace(headerName))
	if headerName == "" {
		// Already lowercase, so it needs none of the normalization a configured
		// headerName goes through.
		headerName = reqcommon.EPPProfileHeaderKey
	}

	defaultProfile = strings.TrimSpace(defaultProfile)
	if defaultProfile == "" {
		defaultProfile = defaultProfileName
	}

	return &HeaderProfileHandler{
		typedName:      fwkplugin.TypedName{Type: HeaderProfileHandlerType, Name: HeaderProfileHandlerType},
		headerName:     headerName,
		defaultProfile: defaultProfile,
	}
}

// HeaderProfileHandler runs exactly one scheduling profile per request, named by a
// request header, falling back to the sole configured profile or to defaultProfile when
// there's nothing to choose or the header is missing/blank; an unrecognized header value
// is still an error.
type HeaderProfileHandler struct {
	typedName             fwkplugin.TypedName
	headerName            string
	defaultProfile        string
	prefillProfileName    string
	reportPrefillEndpoint bool
	reportPrefillRank     bool
}

// TypedName returns the type and name tuple of this plugin instance.
func (h *HeaderProfileHandler) TypedName() fwkplugin.TypedName {
	return h.typedName
}

// WithName sets the name of the profile handler.
func (h *HeaderProfileHandler) WithName(name string) *HeaderProfileHandler {
	h.typedName.Name = name
	return h
}

// WithPrefillProfileName sets the profile this handler reports in the SchedulingResult
// as the request's prefill stage.
func (h *HeaderProfileHandler) WithPrefillProfileName(name string) *HeaderProfileHandler {
	h.prefillProfileName = strings.TrimSpace(name)
	return h
}

// WithReportPrefillEndpoint controls whether ResponseHeader reports the prefill pod in
// x-llm-d-prefiller-host-port.
func (h *HeaderProfileHandler) WithReportPrefillEndpoint(enabled bool) *HeaderProfileHandler {
	h.reportPrefillEndpoint = enabled
	return h
}

// prefillProfile returns the name of the profile that runs the prefill stage. Empty
// leaves the SchedulingResult field unset and the scheduler fills in the default.
func (h *HeaderProfileHandler) prefillProfile() string {
	if h.prefillProfileName == "" && h.reportPrefillEndpoint {
		return fwksched.DefaultPrefillProfile
	}
	return h.prefillProfileName
}

// WithReportPrefillRank controls whether ResponseHeader reports RankIndex in
// x-llm-d-prefiller-data-parallel-rank for multi-port prefill endpoints.
func (h *HeaderProfileHandler) WithReportPrefillRank(enabled bool) *HeaderProfileHandler {
	h.reportPrefillRank = enabled
	return h
}

// profileHeader returns the trimmed value of the profile-selecting header, or "" when
// request is nil or the header is absent or blank. Trimming avoids surprising lookup
// failures when the header carries incidental leading/trailing whitespace.
func (h *HeaderProfileHandler) profileHeader(request *fwksched.InferenceRequest) string {
	if request == nil {
		return ""
	}
	return strings.TrimSpace(request.Headers[h.headerName])
}

// noMatchError explains why no configured scheduling profile matches profileName, the
// already-trimmed value of the profile-selecting header.
func (h *HeaderProfileHandler) noMatchError(profileName string) error {
	if profileName == "" {
		return fmt.Errorf("header profile handler: missing %q header", h.headerName)
	}
	return fmt.Errorf("header profile handler: no scheduling profile configured for %q header value %q", h.headerName, profileName)
}

// defaultProfileNotConfiguredError reports defaultProfile itself missing from
// schedulingProfiles - a config bug, distinct from noMatchError's per-request issue.
func (h *HeaderProfileHandler) defaultProfileNotConfiguredError() error {
	return fmt.Errorf("header profile handler: defaultProfile %q is not a configured scheduling profile", h.defaultProfile)
}

// Pick implements fwksched.ProfileHandler.Pick; see README.md for behavior.
func (h *HeaderProfileHandler) Pick(ctx context.Context, request *fwksched.InferenceRequest, profiles map[string]fwksched.SchedulerProfile,
	profileResults map[string]*fwksched.ProfileRunResult) map[string]fwksched.SchedulerProfile {
	if len(profileResults) > 0 { // the selected profile has already run
		return map[string]fwksched.SchedulerProfile{}
	}

	// With exactly one configured profile there is nothing to choose: always run
	// it, so a deployment scaled down to a single stage works without swapping profile
	// handlers or requiring every caller to send the header.
	if len(profiles) == 1 {
		for name, profile := range profiles {
			return map[string]fwksched.SchedulerProfile{name: profile}
		}
	}

	profileName := h.profileHeader(request)
	resolvedProfileName := profileName
	if resolvedProfileName == "" {
		resolvedProfileName = h.defaultProfile
	}

	profile, ok := profiles[resolvedProfileName]
	if !ok {
		err := h.noMatchError(profileName)
		if profileName == "" {
			err = h.defaultProfileNotConfiguredError()
		}
		registeredProfiles := slices.Sorted(maps.Keys(profiles))
		// Logged here, not returned from ProcessResults (skipped when Pick returns empty),
		// at Info, not Error, since a bad or missing header is a client issue an operator
		// still needs to see by default. registeredProfiles is included to help spot typos
		// or config/header misalignment.
		// See README.md for why the client only gets a generic 429 instead of this reason.
		log.FromContext(ctx).Info("no scheduling profile selected for request",
			"error", err, "resolvedProfileName", resolvedProfileName, "registeredProfiles", registeredProfiles)
		return map[string]fwksched.SchedulerProfile{}
	}

	return map[string]fwksched.SchedulerProfile{resolvedProfileName: profile}
}

// ProcessResults handles the outcome of the single profile run selected by Pick.
// It specifies in the SchedulingResult the key of the primary profile that should be
// used to get the request's selected destination.
func (h *HeaderProfileHandler) ProcessResults(_ context.Context, request *fwksched.InferenceRequest,
	profileResults map[string]*fwksched.ProfileRunResult) (*fwksched.SchedulingResult, error) {
	switch len(profileResults) {
	case 0:
		return nil, h.noMatchError(h.profileHeader(request))
	case 1:
		// exactly one profile ran, handled below
	default:
		return nil, fmt.Errorf("header profile handler is intended to run a single profile per request, got %d", len(profileResults))
	}

	var profileName string
	for name := range profileResults {
		profileName = name
	}

	if profileResults[profileName] == nil { // there was an error while running the profile
		return nil, fmt.Errorf("failed to run scheduler profile '%s'", profileName)
	}

	return &fwksched.SchedulingResult{
		ProfileResults:     profileResults,
		PrimaryProfileName: profileName,
		PrefillProfileName: h.prefillProfile(),
	}, nil
}

// ResponseHeader reports the prefill pod on the response as
// x-llm-d-prefiller-host-port when reportPrefillEndpoint is set and the prefill
// profile ran. The value is the endpoint the proxy reports it served, or
// the endpoint the EPP picked when the proxy reports none. Nothing is added to
// the request, so the pod never sees the header. See README.md for why the
// coordinator reads it.
func (h *HeaderProfileHandler) ResponseHeader(ctx context.Context, request *fwksched.InferenceRequest, response *fwkrh.Response, targetEndpoint *fwkdl.EndpointMetadata) {
	if !h.reportPrefillEndpoint || request == nil || request.SchedulingResult == nil || response == nil || response.Headers == nil {
		return
	}
	if request.SchedulingResult.PrimaryProfileName != h.prefillProfile() {
		return
	}
	for k := range response.Headers {
		if strings.EqualFold(k, routing.PrefillDataParallelRankSpaceHeader) {
			delete(response.Headers, k)
		}
	}
	served, _ := metadata.ServedEndpoint(response.ReqMetadata)
	hostPort := served
	var targetHostPort string
	if targetEndpoint != nil {
		targetHostPort = net.JoinHostPort(targetEndpoint.GetIPAddress(), targetEndpoint.GetPort())
		if hostPort == "" {
			hostPort = targetHostPort
		}
	}
	if hostPort == "" {
		return
	}
	response.Headers[routing.PrefillEndpointHeader] = hostPort
	if targetEndpoint != nil && (served == "" || served == targetHostPort) &&
		(targetEndpoint.RankByHeader || h.reportPrefillRank) && targetEndpoint.RankIndex >= 0 {
		response.Headers[routing.PrefillDataParallelRankHeader] = strconv.Itoa(targetEndpoint.RankIndex)
		if targetEndpoint.RankByHeader && targetEndpoint.RankSpace != "" {
			response.Headers[routing.PrefillDataParallelRankSpaceHeader] = string(targetEndpoint.RankSpace)
			fwkrh.MarkResponseHeaderReplaced(ctx, routing.PrefillDataParallelRankSpaceHeader)
		}
	}
}
