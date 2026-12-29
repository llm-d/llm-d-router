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

package contextlengthaware

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"

	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	tokenproducer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
)

const (
	// ContextLengthAwareType is the type of the ContextLengthAware plugin
	ContextLengthAwareType = "context-length-aware"

	// DefaultContextLengthLabel is the default label name used to identify context length ranges on pods
	DefaultContextLengthLabel = "llm-d.ai/context-length-range"
)

var routingLengthDataKey = plugin.NewDataKey("RoutingLengthDataKey", ContextLengthAwareType)

type contextLengthAwareParameters struct {
	// Label is the pod label name to check for context length range.
	// Format expected: "min-max" (e.g., "0-2048" or "2048-8192"), where min and max are positive integers.
	Label string `json:"label"`

	// EnableFiltering determines whether the plugin also filters pods that don't match a
	// request's context length.
	// If false, the plugin only scores pods.
	// Default is false.
	EnableFiltering bool `json:"enableFiltering"`

	// NeutralOnMissingPrompt stops a request with an unknown prompt token
	// count from being routed as length zero.
	NeutralOnMissingPrompt bool `json:"neutralOnMissingPrompt,omitempty"`

	// ReusableTokensProducerName is the name of the p2p-source-producer whose
	// reusable prefix token count is subtracted from the total token count
	// across all prompts. Empty disables cache subtraction.
	ReusableTokensProducerName string `json:"reusableTokensProducerName,omitempty"`

	// IncludeMaxOutputTokens adds the request's output token cap to the
	// routing length, so a range bounds prompt plus requested output. A
	// request without a cap adds nothing.
	IncludeMaxOutputTokens bool `json:"includeMaxOutputTokens,omitempty"`
}

// contextRange represents a single context length range.
type contextRange struct {
	min int
	max int
}

var _ scheduling.Filter = &ContextLengthAware{} // validate interface conformance
var _ scheduling.Scorer = &ContextLengthAware{} // validate interface conformance
var _ plugin.ProducerPlugin = &ContextLengthAware{}

// Factory defines the factory function for the ContextLengthAware plugin.
func Factory(name string, rawParameters *json.Decoder, _ plugin.Handle) (plugin.Plugin, error) {
	parameters := &contextLengthAwareParameters{
		Label:           DefaultContextLengthLabel,
		EnableFiltering: false,
	}

	if rawParameters != nil {
		if err := rawParameters.Decode(parameters); err != nil {
			return nil, fmt.Errorf("failed to parse the parameters of the '%s' plugin - %w", ContextLengthAwareType, err)
		}
	}

	if parameters.Label == "" {
		return nil, fmt.Errorf("invalid configuration for '%s' plugin: 'label' must be specified", ContextLengthAwareType)
	}
	if parameters.NeutralOnMissingPrompt {
		switch {
		case parameters.ReusableTokensProducerName != "":
			return nil, fmt.Errorf("invalid configuration for '%s' plugin: neutralOnMissingPrompt cannot be combined with reusableTokensProducerName", ContextLengthAwareType)
		case parameters.Label != DefaultContextLengthLabel:
			return nil, fmt.Errorf("invalid configuration for '%s' plugin: neutralOnMissingPrompt requires label %q", ContextLengthAwareType, DefaultContextLengthLabel)
		case parameters.IncludeMaxOutputTokens:
			return nil, fmt.Errorf("invalid configuration for '%s' plugin: neutralOnMissingPrompt cannot be combined with includeMaxOutputTokens", ContextLengthAwareType)
		}
	}
	if parameters.ReusableTokensProducerName != "" && parameters.Label == DefaultContextLengthLabel {
		return nil, fmt.Errorf("invalid configuration for '%s' plugin: reusableTokensProducerName requires a work-range label other than %q", ContextLengthAwareType, DefaultContextLengthLabel)
	}
	// A prefill work range excludes reusable tokens and prefill generates one
	// token, so the output cap does not belong in it.
	if parameters.ReusableTokensProducerName != "" && parameters.IncludeMaxOutputTokens {
		return nil, fmt.Errorf("invalid configuration for '%s' plugin: includeMaxOutputTokens cannot be combined with reusableTokensProducerName", ContextLengthAwareType)
	}

	return NewContextLengthAware(name, parameters), nil
}

// NewContextLengthAware creates and returns an instance of the ContextLengthAware plugin.
func NewContextLengthAware(name string, params *contextLengthAwareParameters) *ContextLengthAware {
	return &ContextLengthAware{
		typedName:                  plugin.TypedName{Type: ContextLengthAwareType, Name: name},
		labelName:                  params.Label,
		enableFiltering:            params.EnableFiltering,
		neutralOnMissingPrompt:     params.NeutralOnMissingPrompt,
		includeMaxOutputTokens:     params.IncludeMaxOutputTokens,
		reusableTokensProducerName: params.ReusableTokensProducerName,
		reusableTokensDataKey: attrprefix.ReusablePrefixTokensDataKey.
			WithNonEmptyProducerName(params.ReusableTokensProducerName),
		routingLengthDataKey: routingLengthDataKey.WithNonEmptyProducerName(name),
	}
}

// ContextLengthAware is a plugin that filters or scores endpoints based on their association
// with input context length groups.
// It checks for a specific label on endpoints that defines the context length ranges they support.
// If filtering is enabled, endpoints that don't support the request's context length are filtered out.
// Additionally, it scores endpoints based on how well their context length ranges match the request.
//
// The context length is the total token count across all prompts in
// InferenceRequestBody.TokenizedRequest. With DefaultContextLengthLabel it is
// the token count of the longest prompt, because a model server checks each
// prompt against its maximum model length separately. When
// includeMaxOutputTokens is configured, InferenceRequestBody.MaxOutputTokens
// is added to the count. When reusableTokensProducerName is configured, the
// request-wide reusable prefix token floor is subtracted from the total.
// Missing prompt tokens are treated as zero by default. A count is missing
// without a TokenizedRequest, or with no tokens but multimodal features. With
// neutralOnMissingPrompt, a missing count does not affect range eligibility
// or favor one valid range over another.
type ContextLengthAware struct {
	// typedName defines the plugin typed name
	typedName plugin.TypedName
	// labelName defines the name of the label to be checked
	labelName string
	// enableFiltering indicates whether filtering is enabled
	enableFiltering        bool
	neutralOnMissingPrompt bool
	// includeMaxOutputTokens adds the request's output token cap to the context length.
	includeMaxOutputTokens bool
	// reusableTokensProducerName enables cache subtraction when non-empty.
	reusableTokensProducerName string
	// reusableTokensDataKey identifies the configured producer's request data.
	reusableTokensDataKey plugin.DataKey
	// routingLengthDataKey identifies this plugin instance's request snapshot.
	routingLengthDataKey plugin.DataKey
}

// TypedName returns the typed name of the plugin.
func (p *ContextLengthAware) TypedName() plugin.TypedName {
	return p.typedName
}

// WithName sets the name of the plugin.
func (p *ContextLengthAware) WithName(name string) *ContextLengthAware {
	p.typedName.Name = name
	p.routingLengthDataKey = routingLengthDataKey.WithNonEmptyProducerName(name)
	return p
}

// Produces declares the per-instance routing-length snapshot that Filter and
// Score share on the request.
func (p *ContextLengthAware) Produces() map[plugin.DataKey]any {
	return map[plugin.DataKey]any{p.routingLengthDataKey: int(0)}
}

// Consumes declares the TokenizedRequest dependency and, when configured, the
// reusable prefix token dependency. The data-layer DAG orders those producers
// before this plugin runs.
func (p *ContextLengthAware) Consumes() plugin.DataDependencies {
	required := map[plugin.DataKey]any{
		tokenproducer.TokenizedPromptDataKey: fwkrequest.TokenizedRequest{},
	}
	if p.reusableTokensProducerName != "" {
		required[p.reusableTokensDataKey] = attrprefix.ReusablePrefixTokens(0)
	}
	return plugin.DataDependencies{
		Required: required,
	}
}

// Filter filters out endpoints that don't have a context length range matching the request.
// This is only active when enableFiltering is true.
func (p *ContextLengthAware) Filter(ctx context.Context, request *scheduling.InferenceRequest, endpoints []scheduling.Endpoint) []scheduling.Endpoint {
	if !p.enableFiltering {
		return endpoints // pass through if not in filter mode
	}

	logger := log.FromContext(ctx).WithName("ContextLengthAware.Filter")
	contextLength := p.getContextLength(request)
	neutral := p.useNeutralMissingPromptPolicy(request)
	logger.V(logging.TRACE).Info("Filtering endpoints by context length", "contextLength", contextLength, "neutral", neutral)

	filteredEndpoints := []scheduling.Endpoint{}

	for _, endpoint := range endpoints {
		metadata := endpoint.GetMetadata()
		if metadata == nil {
			// Endpoints without metadata are included (treated as no-label).
			filteredEndpoints = append(filteredEndpoints, endpoint)
			continue
		}

		rangeStr, hasLabel := metadata.Labels[p.labelName]
		if !hasLabel {
			// Endpoints without the label are included (they accept any context length).
			filteredEndpoints = append(filteredEndpoints, endpoint)
			continue
		}

		r, err := parseContextRange(rangeStr)
		if err != nil {
			logger.Error(err, "Failed to parse context range label", "endpoint", metadata.ID, "rangeStr", rangeStr)
			continue
		}

		if neutral || (contextLength >= r.min && contextLength <= r.max) {
			filteredEndpoints = append(filteredEndpoints, endpoint)
		}
	}

	logger.V(logging.TRACE).Info("Filtered endpoints", "originalCount", len(endpoints),
		"filteredCount", len(filteredEndpoints))
	return filteredEndpoints
}

// Score scores endpoints based on how well their context length ranges match the request.
// Endpoints with tighter/more specific ranges matching the request get higher scores.
func (p *ContextLengthAware) Score(ctx context.Context, request *scheduling.InferenceRequest, endpoints []scheduling.Endpoint) map[scheduling.Endpoint]float64 {
	logger := log.FromContext(ctx).WithName("ContextLengthAware.Score")
	contextLength := p.getContextLength(request)
	neutral := p.useNeutralMissingPromptPolicy(request)
	logger.V(logging.TRACE).Info("Scoring endpoints by context length", "contextLength", contextLength, "neutral", neutral)

	scoredEndpoints := make(map[scheduling.Endpoint]float64)

	for _, endpoint := range endpoints {
		metadata := endpoint.GetMetadata()
		if metadata == nil {
			scoredEndpoints[endpoint] = 0.5
			continue
		}

		rangeStr, hasLabel := metadata.Labels[p.labelName]
		if !hasLabel {
			// Endpoints without the label get a neutral score
			scoredEndpoints[endpoint] = 0.5
			continue
		}

		r, err := parseContextRange(rangeStr)
		if err != nil {
			logger.Error(err, "Failed to parse context range label", "endpoint", metadata.ID, "rangeStr", rangeStr)
			scoredEndpoints[endpoint] = 0.0
			continue
		}

		if neutral {
			scoredEndpoints[endpoint] = 0.5
		} else {
			scoredEndpoints[endpoint] = calculateRangeScore(contextLength, r)
		}
	}

	logger.V(logging.TRACE).Info("Scored endpoints", "scores", scoredEndpoints)
	return scoredEndpoints
}

// Category returns the preference the scorer applies when scoring candidate endpoints.
func (p *ContextLengthAware) Category() scheduling.ScorerCategory {
	return scheduling.Affinity
}

func (p *ContextLengthAware) useNeutralMissingPromptPolicy(request *scheduling.InferenceRequest) bool {
	return p.neutralOnMissingPrompt && (request == nil || request.Body == nil || isPromptCountMissing(request.Body.TokenizedRequest))
}

func isPromptCountMissing(tokenized *fwkrequest.TokenizedRequest) bool {
	if tokenized == nil {
		return true
	}
	// truncate_prompt_tokens makes the estimator drop token IDs and keep media features.
	return tokenized.TokenCount() == 0 && slices.ContainsFunc(tokenized.Prompts, func(prompt fwkrequest.PromptTokens) bool {
		return len(prompt.MultiModalFeatures) > 0
	})
}

// getContextLength returns the context length described on ContextLengthAware.
// With cache subtraction enabled, positive token counts have at least one
// token of prefill work, and missing reusable-token data leaves the total
// token count unchanged. When tokens are unavailable it returns 0. With
// includeMaxOutputTokens, the output token cap is added to the token count.
// With cache subtraction enabled, the result is stored per request and plugin
// instance so Filter and Score use the same value.
func (p *ContextLengthAware) getContextLength(request *scheduling.InferenceRequest) int {
	if request == nil {
		return 0
	}
	if p.reusableTokensProducerName == "" {
		if request.Body == nil {
			return 0
		}
		length := request.Body.TokenizedRequest.TokenCount()
		if p.labelName == DefaultContextLengthLabel {
			length = request.Body.TokenizedRequest.MaxPromptTokenCount()
		}
		if p.includeMaxOutputTokens && request.Body.MaxOutputTokens != nil {
			length += int(*request.Body.MaxOutputTokens)
		}
		return length
	}
	if routingLength, ok := scheduling.ReadRequestAttribute[int](request, p.routingLengthDataKey); ok {
		return routingLength
	}

	routingLength := 0
	if request.Body != nil && request.Body.TokenizedRequest != nil {
		total := request.Body.TokenizedRequest.TokenCount()
		routingLength = total
		if total > 0 {
			if reusable, ok := scheduling.ReadRequestAttribute[attrprefix.ReusablePrefixTokens](request, p.reusableTokensDataKey); ok {
				routingLength = max(1, total-int(reusable))
			}
		}
	}
	request.PutAttribute(p.routingLengthDataKey, routingLength)
	return routingLength
}

// parseContextRange parses a label value into a single context range.
// Expected format: "min-max", where min and max are positive integers.
// Examples: "0-2048", "2048-8192".
func parseContextRange(rangeStr string) (contextRange, error) {
	if rangeStr == "" {
		return contextRange{}, errors.New("empty range string")
	}

	bounds := strings.Split(rangeStr, "-")
	if len(bounds) != 2 {
		return contextRange{}, fmt.Errorf("invalid range format: %s (expected 'min-max')", rangeStr)
	}

	minVal, err := strconv.Atoi(strings.TrimSpace(bounds[0]))
	if err != nil {
		return contextRange{}, fmt.Errorf("invalid min value: %s", bounds[0])
	}

	maxVal, err := strconv.Atoi(strings.TrimSpace(bounds[1]))
	if err != nil {
		return contextRange{}, fmt.Errorf("invalid max value: %s", bounds[1])
	}

	if minVal > maxVal {
		return contextRange{}, fmt.Errorf("min (%d) cannot be greater than max (%d)", minVal, maxVal)
	}

	return contextRange{min: minVal, max: maxVal}, nil
}

// calculateRangeScore calculates a score for how well a pod's context range matches the request.
//
// Scoring tiers (higher tier always wins over lower):
//   - In-range match (0.3–1.0]: tighter ranges and more headroom score higher.
//     The minimum in-range score is strictly above maxFallbackScore, so an in-range
//     match always beats any out-of-range fallback.
//   - Out-of-range fallback [0.0–0.3): scored by proximity to the nearest boundary,
//     so the pod closest to the request is preferred for out-of-range requests.
//
// This ensures that out-of-range requests still get routed to the most reasonable pod
// rather than being scored equally (0.0) and selected arbitrarily.
func calculateRangeScore(contextLength int, r contextRange) float64 {
	const maxFallbackScore = 0.3

	// In-range match: score in (maxFallbackScore, 1.0].
	if contextLength >= r.min && contextLength <= r.max {
		rangeWidth := r.max - r.min
		if rangeWidth == 0 {
			return 1.0
		}

		// rawScore is in [0.0, 1.0]: tighter ranges and more headroom score higher.
		widthScore := 1.0 / (1.0 + float64(rangeWidth)/10000.0)
		headroom := float64(r.max - contextLength)
		positionScore := headroom / float64(rangeWidth)
		rawScore := 0.7*widthScore + 0.3*positionScore

		// Map rawScore from [0.0, 1.0] into (maxFallbackScore, 1.0].
		return maxFallbackScore + rawScore*(1.0-maxFallbackScore)
	}

	// Out-of-range fallback: score by proximity to the nearest range boundary.
	// Strictly below maxFallbackScore so a fallback never outscores an in-range match.
	var distance int
	if contextLength > r.max {
		distance = contextLength - r.max
	} else {
		distance = r.min - contextLength
	}

	return maxFallbackScore / (1.0 + float64(distance)/1000.0)
}
