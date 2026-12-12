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

// Package e2eprediction implements prediction-based per-request route selection.
package e2eprediction

import (
	"context"
	"encoding/json"
	"errors"
	"net"
	"net/http"
	"net/url"
	"strings"
	"time"

	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	tokenproducer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
	"github.com/llm-d/llm-d-router/pkg/pdroutepredictor/api"
)

const (
	Type             = "e2e-prediction-pd-profile-handler"
	candidateProfile = "pd-route-candidates"
	baselineProfile  = "default"
	prefillProfile   = scheduling.DefaultPrefillProfile
	vendorLabel      = "llm-d.ai/accelerator-vendor"
	kvGroupLabel     = "llm-d.ai/kv-compatibility-group"
	serialNIXLLabel  = "llm-d.ai/serial-nixl-decode"
)

var (
	_ scheduling.ProfileHandler             = (*Handler)(nil)
	_ requesthandling.PreRequest            = (*Handler)(nil)
	_ requesthandling.ResponseBodyProcessor = (*Handler)(nil)
)

type config struct {
	PredictorURL            string   `json:"predictorURL"`
	Model                   string   `json:"model"`
	Runtime                 string   `json:"runtime"`
	VerifiedPD              []string `json:"verifiedPD"`
	MetricsMaxAgeSeconds    int      `json:"metricsMaxAgeSeconds"`
	PredictionTimeoutMillis int      `json:"predictionTimeoutMillis"`
}

type Handler struct {
	name     string
	config   config
	client   *http.Client
	verified map[string]bool
	feedback chan api.Observation
	stateKey plugin.DataKey
}

func Factory(name string, params *json.Decoder, handle plugin.Handle) (plugin.Plugin, error) {
	cfg := config{MetricsMaxAgeSeconds: 10, PredictionTimeoutMillis: 35}
	if params == nil || handle == nil {
		return nil, errors.New("E2E prediction requires a predictor URL, model and runtime ID")
	}
	params.DisallowUnknownFields()
	if err := params.Decode(&cfg); err != nil {
		return nil, err
	}
	u, err := url.Parse(cfg.PredictorURL)
	if err != nil || u.Host == "" || (u.Scheme != "http" && u.Scheme != "https") || u.User != nil ||
		u.RawQuery != "" || u.Fragment != "" || (u.Path != "" && u.Path != "/") ||
		strings.TrimSpace(cfg.Model) == "" || strings.TrimSpace(cfg.Runtime) == "" || cfg.MetricsMaxAgeSeconds <= 0 ||
		cfg.PredictionTimeoutMillis <= 0 || cfg.PredictionTimeoutMillis > 1000 {
		return nil, errors.New("invalid E2E prediction configuration")
	}
	cfg.PredictorURL = u.Scheme + "://" + u.Host
	h := &Handler{
		name: name, config: cfg, feedback: make(chan api.Observation, 1024),
		verified: make(map[string]bool), stateKey: plugin.NewDataKey("completed-route-observation", name),
		client: &http.Client{CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }},
	}
	for _, route := range cfg.VerifiedPD {
		if !api.IsPD(route) {
			return nil, errors.New("verifiedPD accepts only ap-nd and np-ad")
		}
		h.verified[route] = true
	}
	go h.submitFeedback(handle.Context())
	return h, nil
}

func (h *Handler) TypedName() plugin.TypedName { return plugin.TypedName{Type: Type, Name: h.name} }

func (h *Handler) Produces() map[plugin.DataKey]any {
	return map[plugin.DataKey]any{h.stateKey: api.Observation{}, requesthandling.ObserveGeneratedStreamKey: false}
}

func (h *Handler) Consumes() plugin.DataDependencies {
	return plugin.DataDependencies{
		Optional: map[plugin.DataKey]any{
			attrprefix.PrefixCacheMatchInfoDataKey: attrprefix.PrefixCacheMatchInfo{},
			tokenproducer.TokenizedPromptDataKey:   fwkrequest.TokenizedRequest{},
			attrconcurrency.InFlightLoadDataKey:    attrconcurrency.InFlightLoad{},
		},
	}
}

func roles(ep scheduling.Endpoint) (prefill, decode bool) {
	switch ep.GetMetadata().Labels[bylabel.RoleLabel] {
	case "", bylabel.RolePrefillDecode, bylabel.RoleEncodePrefillDecode:
		return true, true
	case bylabel.RolePrefill, bylabel.RoleEncodePrefill:
		return true, false
	case bylabel.RoleDecode:
		return false, true
	}
	return false, false
}

func (h *Handler) Pick(_ context.Context, req *scheduling.InferenceRequest, profiles map[string]scheduling.SchedulerProfile, results map[string]*scheduling.ProfileRunResult) map[string]scheduling.SchedulerProfile {
	if _, ran := results[baselineProfile]; !ran && profiles[baselineProfile] != nil {
		return map[string]scheduling.SchedulerProfile{baselineProfile: profiles[baselineProfile]}
	}
	if _, ran := results[candidateProfile]; !ran && profiles[candidateProfile] != nil &&
		results[baselineProfile].FirstEndpoint() != nil && h.supports(req) {
		return map[string]scheduling.SchedulerProfile{candidateProfile: profiles[candidateProfile]}
	}
	return nil
}

func (h *Handler) supports(req *scheduling.InferenceRequest) bool {
	if req == nil || req.TargetModel != h.config.Model || req.Body == nil ||
		routing.IsConditionalDecode(req.Headers) || req.Body.RenderRequest {
		return false
	}
	apiType, ok := reqcommon.MatchAPIType(fwkrequest.GetRequestPath(req.Headers))
	return ok && (apiType.Path() == reqcommon.PathChatCompletions || apiType.Path() == reqcommon.PathCompletions)
}

type path struct {
	api.Candidate
	prefill, decode scheduling.Endpoint
}

func endpointID(ep scheduling.Endpoint) string {
	meta := ep.GetMetadata()
	return meta.ID.String()
}

func address(ep scheduling.Endpoint) string {
	meta := ep.GetMetadata()
	return net.JoinHostPort(meta.Address, meta.Port)
}

type endpointLoad struct {
	load     api.Load
	requests int64
}

func makePath(req *scheduling.InferenceRequest, runtime, route string, prefill, decode scheduling.Endpoint, p, d endpointLoad, input int, budget int64) path {
	return path{
		Candidate: api.Candidate{
			ID: route + ":" + endpointID(prefill) + ":" + endpointID(decode),
			Features: api.Features{Model: req.TargetModel, Runtime: runtime, Route: route, Input: input, Budget: budget,
				Prefill: p.load, Decode: d.load, InFlight: max(p.requests, d.requests)},
		},
		prefill: prefill, decode: decode,
	}
}

func requestFeatures(req *scheduling.InferenceRequest) (int, int64, string) {
	body := req.Body
	if body == nil || body.TokenizedRequest == nil || body.MaxOutputTokens == nil || *body.MaxOutputTokens <= 0 {
		return 0, 0, "missing-request-features"
	}
	input, budget := body.TokenizedRequest.TokenCount(), *body.MaxOutputTokens
	if input <= 0 {
		return 0, 0, "missing-input-tokens"
	}
	return input, budget, ""
}

func (h *Handler) paths(req *scheduling.InferenceRequest, base scheduling.Endpoint, candidates *scheduling.ProfileRunResult) (path, map[string]path, string) {
	input, budget, reason := requestFeatures(req)
	if reason != "" {
		return path{}, nil, reason
	}
	now := time.Now()
	paths := make(map[string]path)
	var baseline path
	var baseLoad endpointLoad
	if base != nil {
		var ok bool
		baseLoad, ok = h.load(base, input, now)
		vendor := base.GetMetadata().Labels[vendorLabel]
		if p, d := roles(base); !ok || !p || !d || (vendor != api.AMD && vendor != api.NVIDIA) {
			return path{}, nil, "missing-baseline-features"
		}
		baseline = makePath(req, h.config.Runtime, vendor, base, base, baseLoad, baseLoad, input, budget)
		paths[baseline.ID] = baseline
	}
	if candidates == nil {
		return baseline, paths, ""
	}
	type worker struct {
		ep              scheduling.Endpoint
		load            endpointLoad
		prefill, decode bool
	}
	workers := map[string][]worker{}
	seen := make(map[string]bool)
	for _, c := range candidates.ScoredCandidates {
		ep := c.Endpoint
		if ep == nil || ep.GetMetadata().RankByHeader || seen[endpointID(ep)] {
			continue
		}
		seen[endpointID(ep)] = true
		vendor := ep.GetMetadata().Labels[vendorLabel]
		if vendor != api.AMD && vendor != api.NVIDIA {
			continue
		}
		load := baseLoad
		if base == nil || endpointID(ep) != endpointID(base) {
			var ok bool
			load, ok = h.load(ep, input, now)
			if !ok {
				continue
			}
		}
		p, d := roles(ep)
		workers[vendor] = append(workers[vendor], worker{ep, load, p, d})
		if p && d {
			whole := makePath(req, h.config.Runtime, vendor, ep, ep, load, load, input, budget)
			if whole.ID != baseline.ID {
				paths[whole.ID] = whole
				if len(paths) > api.MaxCandidates {
					return baseline, nil, "candidate-limit-exceeded"
				}
			}
		}
	}
	for _, pair := range []struct{ route, prefillVendor, decodeVendor string }{
		{api.APND, api.AMD, api.NVIDIA}, {api.NPAD, api.NVIDIA, api.AMD},
	} {
		if !h.verified[pair.route] {
			continue
		}
		for _, p := range workers[pair.prefillVendor] {
			if !p.prefill {
				continue
			}
			for _, d := range workers[pair.decodeVendor] {
				if !d.decode || !compatible(p.ep, d.ep) {
					continue
				}
				pd := makePath(req, h.config.Runtime, pair.route, p.ep, d.ep, p.load, d.load, input, budget)
				paths[pd.ID] = pd
				if len(paths) > api.MaxCandidates {
					return baseline, nil, "candidate-limit-exceeded"
				}
			}
		}
	}
	return baseline, paths, ""
}

func (h *Handler) ProcessResults(ctx context.Context, req *scheduling.InferenceRequest, results map[string]*scheduling.ProfileRunResult) (*scheduling.SchedulingResult, error) {
	base := results[baselineProfile].FirstEndpoint()
	if req == nil || base == nil {
		return nil, errors.New("E2E prediction has no eligible original endpoint")
	}
	logger := log.FromContext(ctx).V(logging.DEFAULT)
	fallback := func(reason string) (*scheduling.SchedulingResult, error) {
		logger.Info("E2E prediction fallback", "requestID", req.RequestID, "reason", reason)
		return &scheduling.SchedulingResult{PrimaryProfileName: baselineProfile, ProfileResults: map[string]*scheduling.ProfileRunResult{baselineProfile: results[baselineProfile]}}, nil
	}
	// This pool serves one api. Unknown models follow the configured default profile.
	if !h.supports(req) || base.GetMetadata().RankByHeader || len(results[baselineProfile].TargetEndpoints) != 1 {
		return fallback("unsupported-request-or-baseline")
	}
	baseline, candidates, reason := h.paths(req, base, results[candidateProfile])
	if reason != "" {
		return fallback(reason)
	}
	chosen := baseline
	var estimates api.Predictions
	if len(candidates) > 1 {
		var elapsed time.Duration
		estimates, elapsed, reason = h.predict(ctx, candidates)
		switch {
		case reason != "":
		case !estimates.ByID[baseline.ID].Valid(baseline.Features.Budget):
			reason = "baseline-prediction-unavailable"
		default:
			chosen = candidates[api.Choose(baseline.ID, estimates.ByID, baseline.Features.Budget)]
		}
		logger.Info("E2E route decision", "requestID", req.RequestID, "rpcMs", milliseconds(elapsed), "fallback", reason,
			"version", estimates.Version, "baseline", baseline.ID, "chosen", chosen.ID,
			"baselineEstimate", estimates.ByID[baseline.ID], "chosenEstimate", estimates.ByID[chosen.ID])
	}
	req.PutAttribute(requesthandling.ObserveGeneratedStreamKey, true)
	req.PutAttribute(h.stateKey, api.Observation{
		RequestID: req.RequestID, Features: chosen.Features, Version: estimates.Version,
	})
	if api.IsPD(chosen.Features.Route) {
		return selected(chosen.decode, chosen.prefill), nil
	}
	if chosen.ID == baseline.ID {
		return &scheduling.SchedulingResult{PrimaryProfileName: baselineProfile, ProfileResults: map[string]*scheduling.ProfileRunResult{baselineProfile: results[baselineProfile]}}, nil
	}
	return selected(chosen.decode, nil), nil
}

func (h *Handler) load(ep scheduling.Endpoint, input int, now time.Time) (endpointLoad, bool) {
	m := ep.GetMetrics()
	maxAge := time.Duration(h.config.MetricsMaxAgeSeconds) * time.Second
	stale := func(at time.Time) bool { return at.After(now) || now.Sub(at) > maxAge }
	running, haveRunning := m.ScalarSample(datalayer.ScalarFieldRunningRequestsSize)
	waiting, haveWaiting := m.ScalarSample(datalayer.ScalarFieldWaitingQueueSize)
	if !haveRunning || !haveWaiting || stale(running.ScrapeTime) || stale(waiting.ScrapeTime) ||
		running.Value < 0 || waiting.Value < 0 {
		return endpointLoad{}, false
	}
	var kvUsage *float64
	if kv, haveKV := m.ScalarSample(datalayer.ScalarFieldKVCacheUsagePercent); haveKV {
		if stale(kv.ScrapeTime) {
			return endpointLoad{}, false
		}
		if api.ValidKVCacheUsage(kv.Value) {
			usage := kv.Value
			kvUsage = &usage
		}
	}
	raw, _ := ep.Get(attrprefix.PrefixCacheMatchInfoDataKey)
	info, ok := raw.(*attrprefix.PrefixCacheMatchInfo)
	if !ok || info == nil || info.CachedBlockCount() < 0 || info.BlockSizeTokens() <= 0 {
		return endpointLoad{}, false
	}
	snapshot := endpointLoad{load: api.Load{
		Cached:       min(input, info.CachedBlockCount()*info.BlockSizeTokens()),
		Running:      int(running.Value),
		Waiting:      int(waiting.Value),
		KVCacheUsage: kvUsage,
	}}
	value, _ := ep.Get(attrconcurrency.InFlightLoadDataKey)
	if load, ok := value.(*attrconcurrency.InFlightLoad); ok && load != nil {
		snapshot.requests = max(0, load.Requests)
		if tokens := load.Tokens; tokens >= 0 {
			snapshot.load.TokensInFlight = &tokens
		}
	}
	return snapshot, true
}

func selected(decode, prefill scheduling.Endpoint) *scheduling.SchedulingResult {
	profiles := map[string]*scheduling.ProfileRunResult{
		baselineProfile: {TargetEndpoints: []scheduling.Endpoint{decode}},
	}
	if prefill != nil {
		profiles[prefillProfile] = &scheduling.ProfileRunResult{TargetEndpoints: []scheduling.Endpoint{prefill}}
	}
	return &scheduling.SchedulingResult{PrimaryProfileName: baselineProfile, PrefillProfileName: prefillProfile, ProfileResults: profiles}
}

func compatible(prefill, decode scheduling.Endpoint) bool {
	p, d := prefill.GetMetadata(), decode.GetMetadata()
	group := p.Labels[kvGroupLabel]
	return group != "" && group == d.Labels[kvGroupLabel] && d.Labels[serialNIXLLabel] == "true" &&
		p.Address != "" && d.Address != "" && address(prefill) != address(decode)
}

func (h *Handler) PreRequest(_ context.Context, req *scheduling.InferenceRequest, result *scheduling.SchedulingResult) error {
	routing.DeleteRoutingHeader(req.Headers, routing.PrefillEndpointHeader)
	routing.DeleteRoutingHeader(req.Headers, routing.EncoderEndpointsHeader)
	delete(req.Headers, routing.PDExecutionHeader)
	if prefill := result.PrefillProfile().FirstEndpoint(); prefill != nil {
		routing.SetRoutingHeader(req.Headers, routing.PrefillEndpointHeader, address(prefill))
		req.Headers[routing.PDExecutionHeader] = routing.PDExecutionRequested
	}
	return nil
}
