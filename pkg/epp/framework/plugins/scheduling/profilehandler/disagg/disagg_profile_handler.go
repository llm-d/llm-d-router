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

// Package disagg provides profile handler plugins for the epp.
package disagg

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"strconv"
	"strings"

	"go.opentelemetry.io/otel/trace"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/common/observability/semconv"
	"github.com/llm-d/llm-d-router/pkg/common/observability/tracing"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	mmobs "github.com/llm-d/llm-d-router/pkg/epp/framework/common/observability/multimodal"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	tokenproducer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
	schedplugins "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling"
)

// ── Constants ───────────────────────────────────────────────────────────────

const (
	// DisaggProfileHandlerType is the canonical type for the unified disaggregation profile handler.
	DisaggProfileHandlerType = "disagg-profile-handler"

	defaultDecodeProfile = "decode"
	defaultEncodeProfile = "encode"
)

// StageOrder defines the execution order of stages in the disaggregation profile handler.
type StageOrder string

const (
	// StageOrderDecodeFirst runs Decode -> Prefill -> Encode (default).
	// Decode runs first; PD decider inspects the picked decode endpoint to determine if prefill is needed.
	StageOrderDecodeFirst StageOrder = "decode-first"

	// StageOrderPrefillFirst runs Prefill -> Decode -> Encode.
	// Prefill runs first; decode endpoint can use topology affinity against the picked prefill endpoint.
	StageOrderPrefillFirst StageOrder = "prefill-first"
)

// ParseStageOrder parses a stage order string into a StageOrder.
func ParseStageOrder(s string) (StageOrder, error) {
	switch strings.ToLower(strings.ReplaceAll(strings.ReplaceAll(s, "-", ""), "_", "")) {
	case "", "decodefirst", "decode":
		return StageOrderDecodeFirst, nil
	case "prefillfirst", "prefill":
		return StageOrderPrefillFirst, nil
	default:
		return "", fmt.Errorf("invalid stage order %q, must be %q or %q", s, StageOrderDecodeFirst, StageOrderPrefillFirst)
	}
}

// PeerEndpointAttributeKey is the request-attribute key under which this
// handler publishes the endpoint selected in an earlier scheduling phase
// (the decode pick in decode-first mode, or the prefill pick in prefill-first mode),
// for plugins in a later profile to compare against (e.g. topology affinity).
// For the encode profile it is the endpoint that reads the encoder output: the
// prefill pick, or the decode pick when no prefill stage runs.
// The value is an Endpoint.
var PeerEndpointAttributeKey = plugin.NewDataKey("peer-endpoint", DisaggProfileHandlerType)

// prefillDeclinedAttributeKey marks, for decode-first mode, that the PD
// decider itself chose not to run the prefill profile, or not to use the
// endpoint it picked (or no PD decider is configured). ProcessResults reads
// this to tell that intentional skip apart from a prefill profile that was
// picked to run and then failed to find any endpoint: both leave
// profileResults[prefillProfile] as a nil entry, but only the former is safe to
// complete decode-only. The value is a bool.
var prefillDeclinedAttributeKey = plugin.NewDataKey("prefill-declined", DisaggProfileHandlerType)

// ── Factory & constructor ────────────────────────────────────────────────────

type disaggProfilesParameters struct {
	Decode   string  `json:"decode,omitempty"`
	Prefill  string  `json:"prefill,omitempty"`
	Encode   string  `json:"encode,omitempty"`
	Fallback *string `json:"fallback,omitempty"`
}

type disaggDecidersParameters struct {
	Prefill string `json:"prefill,omitempty" pluginRef:""`
	Encode  string `json:"encode,omitempty" pluginRef:""`
}

// DisaggProfileHandlerParameters is the current parameter format using nested maps.
type DisaggProfileHandlerParameters struct {
	StageOrder        StageOrder               `json:"stageOrder,omitempty"`
	Profiles          disaggProfilesParameters `json:"profiles"`
	Deciders          disaggDecidersParameters `json:"deciders"`
	ReportPrefillRank bool                     `json:"reportPrefillRank,omitempty"`
}

// HandlerFactory is the unified factory for all disaggregation profile handlers.
//
//	if parameters.deciders.prefill is set - P disaggregation will be supported
//	if parameters.deciders.encode is set - E disaggregation will be supported
func HandlerFactory(name string, rawParameters *json.Decoder, handle plugin.Handle) (plugin.Plugin, error) {
	if handle == nil {
		return nil, errors.New("plugin handle is required")
	}
	if err := registerMetrics(handle.Metrics()); err != nil {
		return nil, err
	}
	logger := log.FromContext(handle.Context())

	tmpParameters, err := DisaggProfileHandlerConfigParser(rawParameters, handle)
	if err != nil {
		return nil, err
	}
	parameters := tmpParameters.(DisaggProfileHandlerParameters)

	// Resolve PD decider (optional).
	var pdDecider deciderPlugin
	if parameters.Deciders.Prefill != "" {
		p := handle.Plugin(parameters.Deciders.Prefill)
		if p == nil {
			return nil, fmt.Errorf("deciders.prefill plugin not found: %s", parameters.Deciders.Prefill)
		}
		var ok bool
		pdDecider, ok = p.(deciderPlugin)
		if !ok {
			return nil, fmt.Errorf("plugin %s does not implement prefillDeciderPlugin", parameters.Deciders.Prefill)
		}
	} else {
		logger.Info("No deciders.prefill configured, P/D disaggregation disabled")
	}
	// Resolve encode decider (optional).
	var encodeDecider deciderPlugin
	if parameters.Deciders.Encode != "" {
		ep := handle.Plugin(parameters.Deciders.Encode)
		if ep == nil {
			return nil, fmt.Errorf("deciders.encode plugin not found: %s", parameters.Deciders.Encode)
		}
		var ok bool
		encodeDecider, ok = ep.(deciderPlugin)
		if !ok {
			return nil, fmt.Errorf("plugin %s does not implement encodeDeciderPlugin", parameters.Deciders.Encode)
		}
	} else {
		logger.Info("No deciders.encode configured, E disaggregation disabled")
	}
	// Create handler
	handler := NewDisaggProfileHandler(
		parameters.Profiles.Decode, parameters.Profiles.Prefill, parameters.Profiles.Encode,
		pdDecider, encodeDecider,
	).WithStageOrder(parameters.StageOrder).WithReportPrefillRank(parameters.ReportPrefillRank)
	if parameters.Profiles.Fallback != nil {
		handler.WithFallbackProfile(*parameters.Profiles.Fallback)
	}
	return handler.WithName(name), nil
}

func DisaggProfileHandlerConfigParser(rawParameters *json.Decoder, handle plugin.Handle) (any, error) {
	parameters := DisaggProfileHandlerParameters{}
	if rawParameters != nil {
		if err := rawParameters.Decode(&parameters); err != nil {
			return nil, fmt.Errorf("failed to parse parameters of the disagg-profile-handler - %w", err)
		}
	}

	// Apply stage order defaults and validation.
	parsedOrder, err := ParseStageOrder(string(parameters.StageOrder))
	if err != nil {
		return nil, err
	}
	parameters.StageOrder = parsedOrder

	if parameters.StageOrder == StageOrderPrefillFirst && parameters.Deciders.Prefill != "" {
		return nil, fmt.Errorf("prefill decider is not supported in %s stage order", StageOrderPrefillFirst)
	}

	// Only explicit names are checked: the defaults also apply to configs that
	// leave out the profiles of unused stages.
	for _, p := range []struct{ param, profile string }{
		{"profiles.decode", parameters.Profiles.Decode},
		{"profiles.prefill", parameters.Profiles.Prefill},
		{"profiles.encode", parameters.Profiles.Encode},
	} {
		if err := plugin.ValidateProfileName(handle, p.profile); err != nil {
			return nil, fmt.Errorf("invalid %s of the '%s' profile handler - %w", p.param, DisaggProfileHandlerType, err)
		}
	}

	// Apply profile name defaults for any fields still unset.
	if parameters.Profiles.Decode == "" {
		parameters.Profiles.Decode = defaultDecodeProfile
	}
	if parameters.Profiles.Prefill == "" {
		parameters.Profiles.Prefill = scheduling.DefaultPrefillProfile
	}
	if parameters.Profiles.Encode == "" {
		parameters.Profiles.Encode = defaultEncodeProfile
	}

	if profiles := parameters.Profiles; profiles.Fallback != nil {
		fallback := *profiles.Fallback
		if strings.TrimSpace(fallback) == "" {
			return nil, errors.New("profiles.fallback must name a non-empty scheduling profile")
		}
		if parameters.StageOrder != StageOrderDecodeFirst {
			return nil, fmt.Errorf("profiles.fallback requires %s stage order", StageOrderDecodeFirst)
		}
		// Consumers treat the default prefill name as a remote stage even with custom profiles.
		switch fallback {
		case scheduling.DefaultPrefillProfile, profiles.Decode, profiles.Prefill, profiles.Encode:
			return nil, fmt.Errorf("profiles.fallback cannot use the stage name %q", fallback)
		}
		if err := plugin.ValidateProfileName(handle, fallback); err != nil {
			return nil, fmt.Errorf("invalid profiles.fallback of the '%s' profile handler - %w", DisaggProfileHandlerType, err)
		}
	}

	return parameters, nil
}

// NewDisaggProfileHandler creates a Handler directly.
// Active stages are determined by non-empty deciders.
func NewDisaggProfileHandler(decodeProfile, prefillProfile, encodeProfile string, pdDecider, encodeDecider deciderPlugin) *Handler {
	return newDisaggProfileHandler(
		DisaggProfileHandlerType,
		decodeProfile, prefillProfile, encodeProfile,
		pdDecider, encodeDecider,
	)
}

// ── Shared implementation ───────────────────────────────────────────────────

// compile-time assertions
var (
	_ scheduling.ProfileHandler = &Handler{}
	_ fwkrh.PreRequest          = &Handler{}
	_ plugin.ProducerPlugin     = &Handler{}
	_ plugin.ConsumerPlugin     = &Handler{}
)

// Handler is the unified disaggregation profile handler.
// It drives one or more of the following stages, each optional except decode:
//
//   - Encode  (E): schedules encoder pods for multimodal content
//   - Prefill (P): schedules a prefill pod for KV-cache disaggregation
//   - Decode  (D): schedules the decode pod
//
// In decode-first mode (default), stages run: decode → prefill → encode.
// In prefill-first mode, stages run: prefill → decode → encode.
//
// All four handler types (D, P/D, E/PD, E/P/D) share this single implementation;
// active stages are selected by setting encodeProfile / prefillProfile.
type Handler struct {
	typedName         plugin.TypedName
	stageOrder        StageOrder
	decodeProfile     string
	prefillProfile    string
	encodeProfile     string
	fallbackProfile   string
	pdDecider         deciderPlugin
	encodeDecider     deciderPlugin
	reportPrefillRank bool
}

// TypedName returns the typed name of the plugin.
func (h *Handler) TypedName() plugin.TypedName { return h.typedName }

// WithName sets the instance name of the plugin.
func (h *Handler) WithName(name string) *Handler {
	h.typedName.Name = name
	return h
}

// WithStageOrder sets the stage execution order for the handler.
func (h *Handler) WithStageOrder(stageOrder StageOrder) *Handler {
	h.stageOrder = stageOrder
	return h
}

// WithReportPrefillRank controls whether PreRequest sends RankIndex in
// x-llm-d-prefiller-data-parallel-rank for multi-port prefill endpoints.
func (h *Handler) WithReportPrefillRank(enabled bool) *Handler {
	h.reportPrefillRank = enabled
	return h
}

// WithFallbackProfile sets the aggregated fallback profile for the handler.
func (h *Handler) WithFallbackProfile(name string) *Handler {
	h.fallbackProfile = name
	return h
}

// Produces declares the request attributes the handler publishes for later
// scheduling phases and for its own ProcessResults, plus everything its
// deciders write. Both live in the per-request store rather than on an
// endpoint.
//
// The deciders run inside this handler's extension points, through the request
// the handler was handed, so their keys are confined against this declaration
// rather than their own.
func (h *Handler) Produces() map[plugin.DataKey]any {
	produced := map[plugin.DataKey]any{
		// Endpoint is an interface; its zero value is the type witness the
		// data graph compares against a consumer's declaration.
		PeerEndpointAttributeKey:    scheduling.Endpoint(nil),
		prefillDeclinedAttributeKey: false,
	}
	for _, decider := range []deciderPlugin{h.pdDecider, h.encodeDecider} {
		producer, ok := decider.(plugin.ProducerPlugin)
		if !ok {
			continue
		}
		for key, witness := range producer.Produces() {
			produced[key] = witness
		}
	}
	return produced
}

// Consumes declares the prefix match info and tokenized prompt the handler
// requires for P/D, plus everything its deciders declare. The deciders' reads
// are confined against this declaration for the reason given on Produces.
func (h *Handler) Consumes() plugin.DataDependencies {
	prefixMatchInfoDK := attrprefix.PrefixCacheMatchInfoDataKey
	if h.pdDecider != nil {
		if consumer, ok := h.pdDecider.(prefixMatchInfoConsumer); ok {
			prefixMatchInfoDK = consumer.prefixMatchInfoDataKey()
		}
	}
	consumed := plugin.DataDependencies{
		Required: map[plugin.DataKey]any{
			prefixMatchInfoDK:                    attrprefix.PrefixCacheMatchInfo{},
			tokenproducer.TokenizedPromptDataKey: fwkrequest.TokenizedRequest{},
		},
		Optional: map[plugin.DataKey]any{},
	}
	deciders := []deciderPlugin{h.pdDecider, h.encodeDecider}
	for _, decider := range deciders {
		if consumer, ok := decider.(plugin.ConsumerPlugin); ok {
			for key, witness := range consumer.Consumes().Required {
				consumed.Required[key] = witness
			}
		}
	}
	// A key one decider requires stays required when the other lists it as
	// optional.
	for _, decider := range deciders {
		if consumer, ok := decider.(plugin.ConsumerPlugin); ok {
			for key, witness := range consumer.Consumes().Optional {
				if _, required := consumed.Required[key]; !required {
					consumed.Optional[key] = witness
				}
			}
		}
	}
	return consumed
}

func newDisaggProfileHandler(handlerType, decodeProfile, prefillProfile, encodeProfile string, pdDecider, encodeDecider deciderPlugin) *Handler {
	return &Handler{
		typedName:      plugin.TypedName{Type: handlerType},
		stageOrder:     StageOrderDecodeFirst,
		decodeProfile:  decodeProfile,
		prefillProfile: prefillProfile,
		encodeProfile:  encodeProfile,
		pdDecider:      pdDecider,
		encodeDecider:  encodeDecider,
	}
}

// Pick implements scheduling.ProfileHandler.
// In decode-first mode (default), stages run: decode → prefill (optional) → encode (optional).
// In prefill-first mode, stages run: prefill (optional) → decode → encode (optional).
// Returns the next profile to execute, or an empty map when all stages are done.
func (h *Handler) Pick(ctx context.Context, request *scheduling.InferenceRequest, profiles map[string]scheduling.SchedulerProfile,
	profileResults map[string]*scheduling.ProfileRunResult) map[string]scheduling.SchedulerProfile {
	tracer := tracing.Tracer(schedplugins.TracerScope)
	ctx, span := tracer.Start(ctx, "pick_disagg_profile",
		trace.WithSpanKind(trace.SpanKindInternal),
	)
	defer span.End()

	if request == nil {
		span.SetAttributes(semconv.LLMDEPPProfileHandlerDecision("complete_nil_request"))
		return map[string]scheduling.SchedulerProfile{}
	}

	if request.TargetModel != "" {
		span.SetAttributes(semconv.GenAIRequestModel(request.TargetModel))
	}
	if clientRequestID := request.Headers[reqcommon.RequestIDHeaderKey]; clientRequestID != "" {
		span.SetAttributes(semconv.GenAIRequestID(clientRequestID))
	}
	span.SetAttributes(mmobs.SpanAttributes(request)...)

	if h.stageOrder == StageOrderPrefillFirst {
		return h.pickPrefillFirst(ctx, span, request, profiles, profileResults)
	}
	return h.pickDecodeFirst(ctx, span, request, profiles, profileResults)
}

func (h *Handler) pickDecodeFirst(ctx context.Context, span trace.Span, request *scheduling.InferenceRequest,
	profiles map[string]scheduling.SchedulerProfile, profileResults map[string]*scheduling.ProfileRunResult,
) map[string]scheduling.SchedulerProfile {
	// ── Stage 1: Decode ────────────────────────────────────────────────────
	decodeRes, executed := profileResults[h.decodeProfile]
	if !executed {
		decodeProfile, ok := profiles[h.decodeProfile]
		if !ok {
			span.SetAttributes(semconv.LLMDEPPProfileHandlerDecision("error_missing_decode_profile"))
			return map[string]scheduling.SchedulerProfile{}
		}
		span.SetAttributes(semconv.LLMDEPPProfileHandlerDecision("run_decode"))
		return map[string]scheduling.SchedulerProfile{h.decodeProfile: decodeProfile}
	}

	if h.fallbackProfile != "" {
		// Fallback runs at most once.
		if res, ran := profileResults[h.fallbackProfile]; ran {
			if res.FirstEndpoint() != nil {
				span.SetAttributes(semconv.LLMDEPPProfileHandlerDecision("complete_" + DisaggPathFallback))
			} else {
				span.SetAttributes(semconv.LLMDEPPProfileHandlerDecision("complete"))
			}
			return map[string]scheduling.SchedulerProfile{}
		}
		stageFailed := decodeRes.FirstEndpoint() == nil || h.prefillRequiredButFailed(request, profileResults)
		if stageFailed && ctx.Err() == nil {
			if fallback, ok := profiles[h.fallbackProfile]; ok {
				// The aggregated target must not inherit affinity to an abandoned stage.
				request.PutAttribute(PeerEndpointAttributeKey, nil)
				span.SetAttributes(semconv.LLMDEPPProfileHandlerDecision("run_aggregated_fallback"))
				return map[string]scheduling.SchedulerProfile{h.fallbackProfile: fallback}
			}
		}
	}

	if decodeRes == nil || len(decodeRes.TargetEndpoints) == 0 {
		span.SetAttributes(
			semconv.LLMDEPPProfileHandlerDecision("complete"),
			semconv.LLMDEPPProfileHandlerDecodeFailed(true),
		)
		return map[string]scheduling.SchedulerProfile{}
	}

	// ── Stage 2: Prefill (optional) ────────────────────────────────────────
	// The encode stage comes after this one. Once it ran, the prefill pick is
	// final and the PD decider is not asked again.
	_, encodeExecuted := profileResults[h.encodeProfile]
	if _, hasPrefillProfile := profiles[h.prefillProfile]; hasPrefillProfile && !encodeExecuted {
		prefillRes, executed := profileResults[h.prefillProfile]
		if !executed {
			if h.pdDecider != nil && hasPDRoute(request) && h.pdDecider.disaggregate(ctx, request, decodeRes.TargetEndpoints[0]) {
				// Publish the decode pick so plugins in the prefill profile (e.g.
				// topology affinity) can compare candidates against it.
				request.PutAttribute(PeerEndpointAttributeKey, decodeRes.TargetEndpoints[0])
				span.SetAttributes(semconv.LLMDEPPProfileHandlerDecision("run_prefill"))
				return map[string]scheduling.SchedulerProfile{h.prefillProfile: profiles[h.prefillProfile]}
			}
			h.declinePrefill(span, request, profileResults)
		} else if prefillRes != nil && len(prefillRes.TargetEndpoints) > 0 &&
			!acceptPrefillPick(ctx, h.pdDecider, decodeRes.TargetEndpoints[0], prefillRes.TargetEndpoints[0]) {
			h.declinePrefill(span, request, profileResults)
		}
	}

	return h.pickEncode(ctx, span, request, profiles, profileResults)
}

// declinePrefill records that the PD decider chose decode-only: the nil result
// marks the prefill profile as evaluated, so the decider is not asked again, and
// the attribute tells this intentional skip apart from a failed run.
func (h *Handler) declinePrefill(span trace.Span, request *scheduling.InferenceRequest, profileResults map[string]*scheduling.ProfileRunResult) {
	profileResults[h.prefillProfile] = nil
	request.PutAttribute(prefillDeclinedAttributeKey, true)
	span.SetAttributes(semconv.LLMDEPPProfileHandlerDecision("skip_prefill"))
}

func (h *Handler) pickPrefillFirst(ctx context.Context, span trace.Span, request *scheduling.InferenceRequest,
	profiles map[string]scheduling.SchedulerProfile, profileResults map[string]*scheduling.ProfileRunResult,
) map[string]scheduling.SchedulerProfile {
	// If decode has already run, only the encode stage is left.
	if _, decodeExecuted := profileResults[h.decodeProfile]; decodeExecuted {
		decodeRes := profileResults[h.decodeProfile]
		if decodeRes == nil || len(decodeRes.TargetEndpoints) == 0 {
			span.SetAttributes(
				semconv.LLMDEPPProfileHandlerDecision("complete"),
				semconv.LLMDEPPProfileHandlerDecodeFailed(true),
			)
			return map[string]scheduling.SchedulerProfile{}
		}

		return h.pickEncode(ctx, span, request, profiles, profileResults)
	}

	// ── Stage 1: Prefill (optional) ────────────────────────────────────────
	// In prefill-first mode, prefill runs whenever the prefill profile is
	// configured and the request has a P/D route.
	if _, hasPrefillProfile := profiles[h.prefillProfile]; hasPrefillProfile && hasPDRoute(request) {
		if _, executed := profileResults[h.prefillProfile]; !executed {
			span.SetAttributes(semconv.LLMDEPPProfileHandlerDecision("run_prefill"))
			return map[string]scheduling.SchedulerProfile{h.prefillProfile: profiles[h.prefillProfile]}
		}
	}

	// ── Stage 2: Decode (mandatory) ────────────────────────────────────────
	decodeProfile, ok := profiles[h.decodeProfile]
	if !ok {
		span.SetAttributes(semconv.LLMDEPPProfileHandlerDecision("error_missing_decode_profile"))
		return map[string]scheduling.SchedulerProfile{}
	}

	// Publish the prefill pick (if prefill ran and succeeded) so plugins in the
	// decode profile (e.g. topology affinity) can compare candidates against it.
	if prefillRes := profileResults[h.prefillProfile]; prefillRes != nil && len(prefillRes.TargetEndpoints) > 0 {
		request.PutAttribute(PeerEndpointAttributeKey, prefillRes.TargetEndpoints[0])
	}

	span.SetAttributes(semconv.LLMDEPPProfileHandlerDecision("run_decode"))
	return map[string]scheduling.SchedulerProfile{h.decodeProfile: decodeProfile}
}

// pickEncode returns the encode profile if that stage still has to run, and
// otherwise records the routing decision. Encode (optional) is the last stage in
// both orders, because only then the endpoint that reads the encoder output is
// known: the prefill pick, or the decode pick when no prefill stage runs.
func (h *Handler) pickEncode(ctx context.Context, span trace.Span, request *scheduling.InferenceRequest,
	profiles map[string]scheduling.SchedulerProfile, profileResults map[string]*scheduling.ProfileRunResult,
) map[string]scheduling.SchedulerProfile {
	if encodeProfile, hasEncodeProfile := profiles[h.encodeProfile]; hasEncodeProfile {
		if _, executed := profileResults[h.encodeProfile]; !executed {
			readerRes := profileResults[h.prefillProfile]
			if readerRes == nil || len(readerRes.TargetEndpoints) == 0 {
				readerRes = profileResults[h.decodeProfile]
			}
			reader := readerRes.TargetEndpoints[0]
			if h.encodeDecider != nil && h.encodeDecider.disaggregate(ctx, request, reader) {
				// Publish the reader so plugins in the encode profile (e.g.
				// topology affinity) can compare candidates against it.
				request.PutAttribute(PeerEndpointAttributeKey, reader)
				span.SetAttributes(semconv.LLMDEPPProfileHandlerDecision("run_encode"))
				return map[string]scheduling.SchedulerProfile{h.encodeProfile: encodeProfile}
			}
			// Decider rejected encode - mark as evaluated so we don't re-run the decider.
			profileResults[h.encodeProfile] = nil
			span.SetAttributes(semconv.LLMDEPPProfileHandlerDecision("skip_encode"))
		}
	}

	// ── All stages done: record routing decision ───────────────────────────
	h.recordDecision(span, request, profileResults)
	return map[string]scheduling.SchedulerProfile{}
}

// hasPDRoute reports whether the request targets a route served with
// disaggregated prefill.
func hasPDRoute(request *scheduling.InferenceRequest) bool {
	return routing.HasPDRoute(inferencePath(request))
}

// inferencePath returns the inference route of the request. When a parser
// unwrapped an envelope protocol (such as Vertex AI gRPC PredictionService
// methods, which a downstream proxy unwraps before reaching the P/D sidecar)
// onto a standard inference route, Body.ParsedPath wins because the wire :path
// header keeps the envelope method name for Envoy routing (and an empty :path
// otherwise defaults to /v1/completions).
func inferencePath(request *scheduling.InferenceRequest) string {
	if request.Body != nil && request.Body.ParsedPath != "" {
		return request.Body.ParsedPath
	}
	return fwkrequest.GetRequestPath(request.Headers)
}

// prefillRequiredButFailed reports whether the prefill profile was picked to
// run and found no endpoint, as opposed to the PD decider declining it.
func (h *Handler) prefillRequiredButFailed(request *scheduling.InferenceRequest, profileResults map[string]*scheduling.ProfileRunResult) bool {
	prefillRes, ok := profileResults[h.prefillProfile]
	if !ok {
		return false
	}
	if prefillRes != nil {
		return h.fallbackProfile != "" && prefillRes.FirstEndpoint() == nil
	}
	declined, _ := scheduling.ReadRequestAttribute[bool](request, prefillDeclinedAttributeKey)
	return !declined
}

// recordDecision records the routing decision once all stages are done.
// Requests that ProcessResults rejects are not routed and are not counted.
func (h *Handler) recordDecision(span trace.Span, request *scheduling.InferenceRequest, profileResults map[string]*scheduling.ProfileRunResult) {
	if h.prefillRequiredButFailed(request, profileResults) {
		span.SetAttributes(
			semconv.LLMDEPPProfileHandlerDecision("complete"),
			semconv.LLMDEPPProfileHandlerPrefillFailed(true),
		)
		return
	}
	encodeUsed := profileResults[h.encodeProfile] != nil
	prefillUsed := profileResults[h.prefillProfile] != nil

	decision := DisaggDecisionType(encodeUsed, prefillUsed)
	RecordDisaggDecision(h.typedName.Name, h.typedName.Type, request.TargetModel, decision)
	span.SetAttributes(semconv.LLMDEPPProfileHandlerDecision("complete_" + decision))
}

// ProcessResults implements scheduling.ProfileHandler.
// Builds the final SchedulingResult from whichever stages ran successfully.
func (h *Handler) ProcessResults(
	ctx context.Context,
	request *scheduling.InferenceRequest,
	profileResults map[string]*scheduling.ProfileRunResult,
) (*scheduling.SchedulingResult, error) {
	if request == nil {
		return nil, errors.New("request is nil")
	}

	if fallback, ran := profileResults[h.fallbackProfile]; h.fallbackProfile != "" && ran {
		if fallback.FirstEndpoint() == nil {
			return nil, fmt.Errorf("fallback profile %q produced no target", h.fallbackProfile)
		}
		RecordDisaggDecision(h.typedName.Name, h.typedName.Type, request.TargetModel, DisaggPathFallback)
		log.FromContext(ctx).V(logging.VERBOSE).Info("Routing request to fallback profile", "profile", h.fallbackProfile)
		// Without stage results, PreRequest sets no Prefill or Encode headers.
		return &scheduling.SchedulingResult{
			PrimaryProfileName: h.fallbackProfile,
			ProfileResults:     map[string]*scheduling.ProfileRunResult{h.fallbackProfile: fallback},
		}, nil
	}

	decodeRunResults := profileResults[h.decodeProfile]
	if decodeRunResults == nil || len(decodeRunResults.TargetEndpoints) == 0 {
		return nil, errors.New("failed to find available decode workers")
	}

	updatedResults := map[string]*scheduling.ProfileRunResult{}

	updatedResults[h.decodeProfile] = decodeRunResults

	if h.prefillRequiredButFailed(request, profileResults) {
		// Completing decode-only here would silently run prefill work on a
		// decode pod instead of failing the request.
		return nil, fmt.Errorf("prefill profile %q was required but produced no result", h.prefillProfile)
	}
	prefillRes, prefillEvaluated := profileResults[h.prefillProfile]
	if prefillRes != nil {
		updatedResults[h.prefillProfile] = prefillRes
	}

	if encodeRes, ok := profileResults[h.encodeProfile]; ok && encodeRes != nil {
		updatedResults[h.encodeProfile] = encodeRes
	}

	return &scheduling.SchedulingResult{
		PrimaryProfileName: h.decodeProfile,
		PrefillProfileName: h.prefillProfile,
		PrefillDeclined:    prefillEvaluated && prefillRes == nil,
		ProfileResults:     updatedResults,
	}, nil
}

// ── PreRequest ──────────────────────────────────────────────────────────────

// PreRequest wires prefill and encode SchedulerProfile results into headers
// so the sidecar knows which pods to contact for disaggregated work.
func (h *Handler) PreRequest(ctx context.Context, request *scheduling.InferenceRequest, schedulingResult *scheduling.SchedulingResult) error {
	tracer := tracing.Tracer(schedplugins.TracerScope)
	_, span := tracer.Start(ctx, "prepare_disaggregation",
		trace.WithSpanKind(trace.SpanKindInternal),
	)
	defer span.End()

	if request == nil {
		span.SetAttributes(
			semconv.LLMDEPPPDDisaggregationUsed(false),
			semconv.LLMDEPPEncodeDisaggregationUsed(false),
			semconv.LLMDEPPDisaggReason("request_is_nil"),
		)
		return nil
	}
	if schedulingResult == nil {
		span.SetAttributes(
			semconv.LLMDEPPPDDisaggregationUsed(false),
			semconv.LLMDEPPEncodeDisaggregationUsed(false),
			semconv.LLMDEPPDisaggReason("scheduling_result_is_nil"),
		)
		return nil
	}

	if request.TargetModel != "" {
		span.SetAttributes(semconv.GenAIRequestModel(request.TargetModel))
	}
	if clientRequestID := request.Headers[reqcommon.RequestIDHeaderKey]; clientRequestID != "" {
		span.SetAttributes(semconv.GenAIRequestID(clientRequestID))
	}
	span.SetAttributes(mmobs.SpanAttributes(request)...)

	// Prefill header
	routing.DeleteRoutingHeader(request.Headers, routing.PrefillEndpointHeader)
	routing.DeleteRoutingHeader(request.Headers, routing.PrefillDataParallelRankHeader)
	prefillProfileRunResult := schedulingResult.ProfileResults[h.prefillProfile]
	switch {
	case prefillProfileRunResult == nil:
		span.SetAttributes(
			semconv.LLMDEPPPDDisaggregationUsed(false),
			semconv.LLMDEPPPDReason("no_prefill_profile_result"),
		)
	case len(prefillProfileRunResult.TargetEndpoints) == 0:
		span.SetAttributes(
			semconv.LLMDEPPPDDisaggregationUsed(false),
			semconv.LLMDEPPPDReason("no_prefill_profile_target_endpoints"),
		)
	default:
		targetPod := prefillProfileRunResult.TargetEndpoints[0].GetMetadata()
		prefillHostPort := net.JoinHostPort(targetPod.Address, targetPod.Port)
		routing.SetRoutingHeader(request.Headers, routing.PrefillEndpointHeader, prefillHostPort)
		switch {
		case targetPod.RankByHeader || (h.reportPrefillRank && targetPod.RankIndex >= 0):
			routing.SetRoutingHeader(request.Headers, routing.PrefillDataParallelRankHeader, strconv.Itoa(targetPod.RankIndex))
		case hasRankEndpoint(schedulingResult.ProfileResults[schedulingResult.PrimaryProfileName]):
			routing.SetRoutingHeader(request.Headers, routing.PrefillDataParallelRankHeader, routing.NoDataParallelRank)
		}
		span.SetAttributes(
			semconv.LLMDEPPPDDisaggregationUsed(true),
			semconv.LLMDEPPPDPrefillPodAddress(targetPod.Address),
			semconv.LLMDEPPPDPrefillPodPort(targetPod.Port),
		)
	}

	// Encode header
	routing.DeleteRoutingHeader(request.Headers, routing.EncoderEndpointsHeader)
	encodeProfileRunResult := schedulingResult.ProfileResults[h.encodeProfile]
	if encodeProfileRunResult == nil {
		span.SetAttributes(
			semconv.LLMDEPPEncodeDisaggregationUsed(false),
			semconv.LLMDEPPEncodeReason("no_encode_profile_result"),
		)
		return nil
	}

	encodeHostPorts := make([]string, 0, len(encodeProfileRunResult.TargetEndpoints))
	for _, endpoint := range encodeProfileRunResult.TargetEndpoints {
		targetEndpoint := endpoint.GetMetadata()
		encodeHostPort := net.JoinHostPort(targetEndpoint.Address, targetEndpoint.Port)
		encodeHostPorts = append(encodeHostPorts, encodeHostPort)
	}
	if len(encodeHostPorts) == 0 {
		span.SetAttributes(
			semconv.LLMDEPPEncodeDisaggregationUsed(false),
			semconv.LLMDEPPEncodeReason("no_encode_profile_target_endpoints"),
		)
		return nil
	}

	routing.SetRoutingHeader(request.Headers, routing.EncoderEndpointsHeader, strings.Join(encodeHostPorts, ","))
	span.SetAttributes(
		semconv.LLMDEPPEncodeDisaggregationUsed(true),
		semconv.LLMDEPPEncodeEndpoints(strings.Join(encodeHostPorts, ",")),
	)
	return nil
}

func hasRankEndpoint(res *scheduling.ProfileRunResult) bool {
	return res != nil && len(res.TargetEndpoints) > 0 && res.TargetEndpoints[0].GetMetadata().RankByHeader
}
