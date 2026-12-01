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

package tokenload

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"time"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	fwkplugins "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrlatency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/latency"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"sigs.k8s.io/controller-runtime/pkg/log"
)

const (
	kvCapacityMetricsMaxAge      = 200 * time.Millisecond
	kvCapacityBelowThreshold     = "estimate_below_threshold"
	kvCapacityAtOrAboveThreshold = "estimate_at_or_above_threshold"
)

// KVCapacityShadowConfig controls input-block capacity observation and filtering.
type KVCapacityShadowConfig struct {
	ReservedBlocks                    int              `json:"reservedBlocks"`
	SafetyTokens                      int              `json:"safetyTokens"`
	ApplyToRouting                    bool             `json:"applyToRouting,omitempty"`
	LogPredictedTTFT                  bool             `json:"logPredictedTTFT,omitempty"`
	ColdRerouteUsePredictedTTFT       bool             `json:"coldRerouteUsePredictedTTFT,omitempty"`
	MetricsStalenessThreshold         *metav1.Duration `json:"metricsStalenessThreshold,omitempty"`
	LatencyPredictionInfoProducerName string           `json:"latencyPredictionInfoProducerName,omitempty"`
}

func (c *KVCapacityShadowConfig) UnmarshalJSON(data []byte) error {
	type config KVCapacityShadowConfig
	var decoded config
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&decoded); err != nil {
		return fmt.Errorf("invalid kvCapacityShadow config: %w", err)
	}
	*c = KVCapacityShadowConfig(decoded)
	return nil
}

func (c KVCapacityShadowConfig) validate() error {
	if c.ReservedBlocks < 0 || c.SafetyTokens < 0 {
		return errors.New("kvCapacityShadow requires non-negative reservedBlocks/safetyTokens")
	}
	if c.ColdRerouteUsePredictedTTFT && !c.ApplyToRouting {
		return errors.New("coldRerouteUsePredictedTTFT requires applyToRouting")
	}
	if c.MetricsStalenessThreshold != nil && c.MetricsStalenessThreshold.Duration <= 0 {
		return errors.New("metricsStalenessThreshold must be strictly positive")
	}
	return nil
}

func (c KVCapacityShadowConfig) metricsStalenessThreshold() time.Duration {
	if c.MetricsStalenessThreshold != nil {
		return c.MetricsStalenessThreshold.Duration
	}
	return kvCapacityMetricsMaxAge
}

var _ fwksched.Filter = (*TokenLoadScorer)(nil)

func (s *TokenLoadScorer) Filter(ctx context.Context, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) []fwksched.Endpoint {
	if s.kvCapacityShadow == nil || !s.kvCapacityShadow.ApplyToRouting {
		return endpoints
	}
	filtered := make([]fwksched.Endpoint, 0, len(endpoints))
	type evaluation struct {
		Endpoint string         `json:"endpoint"`
		Excluded bool           `json:"excluded"`
		Capacity *kvCapacityLog `json:"kvCapacity"`
	}
	evaluations := make([]evaluation, 0, len(endpoints))
	capacities := make([]*kvCapacityLog, len(endpoints))
	for i, endpoint := range endpoints {
		capacities[i] = s.observeKVCapacity(endpoint, request)
	}
	for i, endpoint := range endpoints {
		capacity := capacities[i]
		excluded := capacity.ActiveBlockShadow.Classification == kvCapacityAtOrAboveThreshold
		if excluded {
			if s.protectColdReroute(capacity, capacities) {
				excluded = false
			}
			if s.kvCapacityShadow.LogPredictedTTFT && !s.kvCapacityShadow.ColdRerouteUsePredictedTTFT {
				capacity.PredictorColdReroute = s.predictorColdRerouteDecision(capacity, capacities)
			}
		}
		evaluations = append(evaluations, evaluation{kvEndpointID(endpoint), excluded, capacity})
		if !excluded {
			filtered = append(filtered, endpoint)
		}
	}
	failOpen := len(endpoints) > 0 && len(filtered) == 0
	requestID := ""
	if request != nil {
		requestID = request.RequestID
	}
	log.FromContext(ctx).V(logutil.DEFAULT).Info("Projected KV capacity filter",
		"requestID", requestID, "candidates", evaluations, "failOpen", failOpen)
	if failOpen {
		return endpoints
	}
	return filtered
}

func tokenizedInputTokens(request *fwksched.InferenceRequest) (int, string) {
	if request == nil || request.Body == nil || request.Body.TokenizedRequest == nil {
		return 0, "missing_tokenized_prompt"
	}
	tokenized := request.Body.TokenizedRequest
	if tokenized.LegacyTranslated || len(tokenized.Prompts) != 1 || len(tokenized.Prompts[0].MultiModalFeatures) != 0 {
		return 0, "unsupported_prompt"
	}
	return len(tokenized.Prompts[0].TokenIDs), ""
}

type kvCapacityLog struct {
	ColdRerouteProtected  bool                          `json:"coldRerouteProtected,omitempty"`
	ReservationAgeSeconds float64                       `json:"reservationAgeSeconds,omitempty"`
	PredictorTTFTMs       *float64                      `json:"predictorTTFTMs,omitempty"`
	PredictorTTFTStatus   string                        `json:"predictorTTFTStatus,omitempty"`
	PredictorColdReroute  *predictorColdRerouteDecision `json:"predictorColdReroute,omitempty"`
	ActiveBlockShadow     *activeBlockCapacityLog       `json:"activeBlockShadow"`
	MetricsAgeMs          float64                       `json:"metricsAgeMs"`
	MetricsUpdatedAt      string                        `json:"metricsUpdatedAt,omitempty"`
	UsageThreshold        float64                       `json:"usageThreshold"`
	CurrentUsage          float64                       `json:"currentUsage"`
	BlockSizeTokens       int                           `json:"blockSizeTokens"`
	TotalBlocks           int                           `json:"totalBlocks"`
	UsableBlocks          int                           `json:"usableBlocks"`
	EstimatedUsedBlocks   float64                       `json:"estimatedUsedBlocks"`
	RunningRequests       int                           `json:"runningRequests"`
	WaitingRequests       int                           `json:"waitingRequests"`
}

type predictorColdRerouteDecision struct {
	Status                              string   `json:"status"`
	Applied                             bool     `json:"applied"`
	ReservationAgeSeconds               *float64 `json:"reservationAgeSeconds,omitempty"`
	EstimatedRemainingCompletionSeconds *float64 `json:"estimatedRemainingCompletionSeconds,omitempty"`
	ObservedStreamEvents                int64    `json:"observedStreamEvents,omitempty"`
	RemainingStreamEvents               int64    `json:"remainingStreamEvents,omitempty"`
	ObservedStreamEventTPOTMs           *float64 `json:"observedStreamEventTPOTMs,omitempty"`
	AlternativeTTFTMs                   *float64 `json:"alternativeTTFTMs,omitempty"`
	TTFTDifferenceSeconds               *float64 `json:"ttftDifferenceSeconds,omitempty"`
	RemainingTimeComparisonPassed       *bool    `json:"remainingTimeComparisonPassed,omitempty"`
	WouldProtect                        *bool    `json:"wouldProtect,omitempty"`
}

func coldRerouteEligibleAlternative(hot, cold *kvCapacityLog) bool {
	other := cold.ActiveBlockShadow
	return other.Classification == kvCapacityBelowThreshold && cold.BlockSizeTokens == hot.BlockSizeTokens &&
		other.CachedBlocks >= 0 && other.CachedBlocks <= other.RequestInputBlocks
}

func (s *TokenLoadScorer) predictorColdRerouteDecision(hot *kvCapacityLog, candidates []*kvCapacityLog) *predictorColdRerouteDecision {
	cfg := s.kvCapacityShadow
	result := &predictorColdRerouteDecision{Applied: cfg.ColdRerouteUsePredictedTTFT}
	shadow := hot.ActiveBlockShadow
	if shadow.TrackedRequests == 0 || shadow.OldestReservationAt.IsZero() {
		result.Status = "missing_reservation"
		return result
	}
	if shadow.TrackedRequests != 1 {
		result.Status = "multiple_inflight_requests"
		return result
	}
	if shadow.UnknownRequests != 0 {
		result.Status = "unknown_inflight_request"
		return result
	}
	if shadow.CachedBlocks < 0 || shadow.CachedBlocks > shadow.RequestInputBlocks {
		result.Status = "invalid_hot_cache"
		return result
	}
	if shadow.SoleRequestMaxOutputTokens == nil || *shadow.SoleRequestMaxOutputTokens <= 0 {
		result.Status = "missing_output_cap"
		return result
	}
	age := hot.ReservationAgeSeconds
	if age == 0 {
		age = time.Since(shadow.OldestReservationAt).Seconds()
	}
	if age < 0 {
		result.Status = "future_reservation"
		return result
	}
	result.ReservationAgeSeconds = &age
	if hot.PredictorTTFTStatus != "available" || hot.PredictorTTFTMs == nil {
		result.Status = "hot_prediction_" + hot.PredictorTTFTStatus
		return result
	}
	alternativeTTFT := math.Inf(1)
	for _, cold := range candidates {
		if !coldRerouteEligibleAlternative(hot, cold) {
			continue
		}
		if cold.PredictorTTFTStatus != "available" || cold.PredictorTTFTMs == nil {
			result.Status = "alternative_prediction_" + cold.PredictorTTFTStatus
			return result
		}
		alternativeTTFT = math.Min(alternativeTTFT, *cold.PredictorTTFTMs)
	}
	if math.IsInf(alternativeTTFT, 1) {
		result.Status = "no_eligible_alternative"
		return result
	}
	difference := (alternativeTTFT - *hot.PredictorTTFTMs) / 1000
	remainingSeconds, reason := estimateRemainingStreamSeconds(shadow.ActiveBlockShadow, result, time.Now())
	if reason != "" {
		result.Status = reason
		return result
	}
	remainingTimeComparisonPassed := remainingSeconds <= difference
	result.Status = "available"
	result.AlternativeTTFTMs = &alternativeTTFT
	result.TTFTDifferenceSeconds = &difference
	result.EstimatedRemainingCompletionSeconds = &remainingSeconds
	result.RemainingTimeComparisonPassed = &remainingTimeComparisonPassed
	result.WouldProtect = &remainingTimeComparisonPassed
	return result
}

func estimateRemainingStreamSeconds(shadow *attrconcurrency.ActiveBlockShadow, result *predictorColdRerouteDecision, now time.Time) (float64, string) {
	result.ObservedStreamEvents = shadow.SoleRequestStreamedEvents
	maxOutputTokens := *shadow.SoleRequestMaxOutputTokens
	remainingStreamEvents := maxOutputTokens - shadow.SoleRequestStreamedEvents
	if remainingStreamEvents < 0 {
		remainingStreamEvents = 0
	}
	result.RemainingStreamEvents = remainingStreamEvents
	estimatedRemainingCompletionMs := float64(0)
	if remainingStreamEvents > 0 {
		if shadow.SoleRequestFirstStreamedAt.IsZero() || shadow.SoleRequestLastStreamedAt.IsZero() ||
			shadow.SoleRequestStreamedEvents <= shadow.SoleRequestFirstStreamedEvents {
			return 0, "insufficient_observed_stream_progress"
		}
		elapsedBetweenEvents := shadow.SoleRequestLastStreamedAt.Sub(shadow.SoleRequestFirstStreamedAt)
		if elapsedBetweenEvents <= 0 {
			return 0, "invalid_observed_stream_rate"
		}
		observedStreamEventTPOTMs := float64(elapsedBetweenEvents) /
			float64(shadow.SoleRequestStreamedEvents-shadow.SoleRequestFirstStreamedEvents) /
			float64(time.Millisecond)
		if math.IsNaN(observedStreamEventTPOTMs) || math.IsInf(observedStreamEventTPOTMs, 0) ||
			observedStreamEventTPOTMs <= 0 {
			return 0, "invalid_observed_stream_rate"
		}
		result.ObservedStreamEventTPOTMs = &observedStreamEventTPOTMs
		timeSinceLastEvent := now.Sub(shadow.SoleRequestLastStreamedAt)
		if timeSinceLastEvent < 0 {
			return 0, "future_stream_event"
		}
		timeToNextEventMs := math.Max(0, observedStreamEventTPOTMs-float64(timeSinceLastEvent)/float64(time.Millisecond))
		estimatedRemainingCompletionMs = timeToNextEventMs +
			math.Max(0, float64(remainingStreamEvents-1))*observedStreamEventTPOTMs
	}
	return estimatedRemainingCompletionMs / 1000, ""
}

func (s *TokenLoadScorer) protectColdReroute(hot *kvCapacityLog, candidates []*kvCapacityLog) bool {
	if !s.kvCapacityShadow.ColdRerouteUsePredictedTTFT {
		return false
	}
	decision := s.predictorColdRerouteDecision(hot, candidates)
	hot.PredictorColdReroute = decision
	hot.ColdRerouteProtected = decision.WouldProtect != nil && *decision.WouldProtect
	if decision.ReservationAgeSeconds != nil {
		hot.ReservationAgeSeconds = *decision.ReservationAgeSeconds
	}
	return hot.ColdRerouteProtected
}

type activeBlockCapacityLog struct {
	*attrconcurrency.ActiveBlockShadow
	Classification         string  `json:"classification"`
	ProjectedUsageEstimate float64 `json:"projectedUsageEstimate"`
}

func (s *TokenLoadScorer) logActiveBlockShadow(ctx context.Context, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) {
	if s.kvCapacityShadow == nil || s.kvCapacityShadow.ApplyToRouting {
		return
	}
	logger := log.FromContext(ctx).V(logutil.DEFAULT)
	if !logger.Enabled() {
		return
	}
	candidates := make(map[string]*kvCapacityLog, len(endpoints))
	for _, endpoint := range endpoints {
		candidates[kvEndpointID(endpoint)] = s.observeKVCapacity(endpoint, request)
	}
	if len(candidates) != 0 {
		requestID := ""
		if request != nil {
			requestID = request.RequestID
		}
		logger.Info("Projected KV active block shadow", "requestID", requestID, "candidates", candidates)
	}
}

func (s *TokenLoadScorer) observeKVCapacity(endpoint fwksched.Endpoint, request *fwksched.InferenceRequest) *kvCapacityLog {
	input := &attrconcurrency.ActiveBlockShadow{}
	shadow := &activeBlockCapacityLog{ActiveBlockShadow: input, Classification: "unknown"}
	result := &kvCapacityLog{ActiveBlockShadow: shadow, UsageThreshold: 1}
	if s.kvCapacityShadow.LogPredictedTTFT || s.kvCapacityShadow.ColdRerouteUsePredictedTTFT {
		result.PredictorTTFTStatus = "missing"
		if raw, ok := endpoint.Get(s.latencyPredictionInfoDataKey()); ok {
			prediction, ok := raw.(*attrlatency.LatencyPredictionInfo)
			if ok && prediction != nil {
				ttft := prediction.TTFT()
				if !math.IsNaN(ttft) && !math.IsInf(ttft, 0) && ttft >= 0 {
					result.PredictorTTFTMs = &ttft
					result.PredictorTTFTStatus = "available"
				} else {
					result.PredictorTTFTStatus = "invalid"
				}
			} else {
				result.PredictorTTFTStatus = "invalid"
			}
		}
	}
	tokens, reason := tokenizedInputTokens(request)
	if reason != "" {
		input.Reason = reason
		return result
	}
	raw, _ := endpoint.Get(s.uncachedRequestTokensDataKey)
	impact, ok := raw.(*attrconcurrency.UncachedRequestTokens)
	if !ok || impact == nil || impact.ActiveBlockShadow == nil {
		input.Reason = "missing_active_block_shadow"
		return result
	}
	*input = *impact.ActiveBlockShadow
	if input.Reason != "" {
		return result
	}
	if input.BlockSizeTokens <= 0 || tokens <= 0 || input.ActiveInputBlocks < 0 ||
		input.AdditionalInputBlocks < 0 || input.TrackedRequests < 0 ||
		input.SharedInputBlocks < 0 || input.SharedInputBlocks > input.RequestInputBlocks ||
		input.RequestInputBlocks != int64(math.Ceil(float64(tokens)/float64(input.BlockSizeTokens))) ||
		input.AdditionalInputBlocks != input.RequestInputBlocks-input.SharedInputBlocks {
		input.Reason = "invalid_active_block_shadow"
		return result
	}
	if input.UnknownRequests != 0 {
		input.Reason = "unknown_inflight_requests"
		return result
	}
	metadata := endpoint.GetMetadata()
	if metadata == nil || metadata.Labels[fwkplugins.EngineTypeLabelKey] != "vllm" {
		input.Reason = "unsupported_usage_metric_backend"
		return result
	}
	m := endpoint.GetMetrics()
	if m == nil || !m.Updated() {
		input.Reason = "missing_metrics"
		return result
	}
	result.MetricsUpdatedAt = m.UpdateTime.UTC().Format(time.RFC3339Nano)
	age := time.Since(m.UpdateTime)
	result.MetricsAgeMs = float64(age) / float64(time.Millisecond)
	result.CurrentUsage = m.KVCacheUsagePercent
	result.BlockSizeTokens, result.TotalBlocks = m.CacheBlockSize, m.CacheNumBlocks
	result.RunningRequests, result.WaitingRequests = m.RunningRequestsSize, m.WaitingQueueSize
	if math.IsNaN(result.CurrentUsage) || math.IsInf(result.CurrentUsage, 0) ||
		result.CurrentUsage < 0 || result.CurrentUsage > 1 {
		result.CurrentUsage = 0
		input.Reason = "invalid_usage"
		return result
	}
	if age < 0 || age > s.kvCapacityShadow.metricsStalenessThreshold() {
		input.Reason = "stale_or_future_metrics"
		return result
	}
	now := time.Now()
	for _, field := range []fwkdl.ScalarField{
		fwkdl.ScalarFieldKVCacheUsagePercent,
		fwkdl.ScalarFieldRunningRequestsSize,
		fwkdl.ScalarFieldWaitingQueueSize,
	} {
		sample, ok := m.ScalarSample(field)
		if !ok {
			input.Reason = "missing_metric_sample:" + field.String()
			return result
		}
		sampleAge := now.Sub(sample.ScrapeTime)
		if sampleAge < 0 || sampleAge > s.kvCapacityShadow.metricsStalenessThreshold() {
			input.Reason = "stale_or_future_metric_sample:" + field.String()
			return result
		}
	}
	cfg := s.kvCapacityShadow
	if m.CacheBlockSize <= 0 || m.CacheNumBlocks <= 1 || m.CacheNumBlocks <= cfg.ReservedBlocks {
		input.Reason = "missing_or_invalid_capacity"
		return result
	}
	if m.CacheBlockSize != input.BlockSizeTokens {
		input.Reason = "metrics_block_size_mismatch"
		return result
	}
	if m.RunningRequestsSize < 0 || m.WaitingQueueSize < 0 ||
		int64(m.RunningRequestsSize)+int64(m.WaitingQueueSize) > input.TrackedRequests {
		input.Reason = "untracked_backend_requests"
		return result
	}
	result.UsableBlocks = m.CacheNumBlocks - cfg.ReservedBlocks
	result.EstimatedUsedBlocks = result.CurrentUsage * float64(m.CacheNumBlocks-1)
	safety := math.Ceil(float64(cfg.SafetyTokens) / float64(input.BlockSizeTokens))
	// Scraped usage and the ledger overlap; adding them would double-count
	// input commitments already admitted by the backend.
	blocks := math.Max(result.EstimatedUsedBlocks, float64(input.ActiveInputBlocks)) +
		float64(input.AdditionalInputBlocks) + safety
	shadow.ProjectedUsageEstimate = blocks / float64(result.UsableBlocks)
	shadow.Classification = kvCapacityBelowThreshold
	if shadow.ProjectedUsageEstimate >= result.UsageThreshold {
		shadow.Classification = kvCapacityAtOrAboveThreshold
	}
	return result
}

func kvEndpointID(endpoint fwksched.Endpoint) string {
	if metadata := endpoint.GetMetadata(); metadata != nil {
		return metadata.ID.String()
	}
	return ""
}
