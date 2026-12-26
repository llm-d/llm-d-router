/*
Copyright 2025 The llm-d Authors.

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

package nohitlru

import (
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"slices"

	lru "github.com/hashicorp/golang-lru/v2"
	"k8s.io/apimachinery/pkg/util/sets"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
)

const (
	// NoHitLRUType is the type of the NoHitLRU scorer
	NoHitLRUType = "no-hit-lru-scorer"

	// defaultLRUSize is the maximum number of endpoints we'll consider in the cache
	defaultLRUSize = 1024
)

// compile-time type assertions
var _ scheduling.Scorer = &NoHitLRU{}
var _ fwkrh.PreRequest = &NoHitLRU{}
var _ plugin.ConsumerPlugin = &NoHitLRU{}
var _ plugin.StateDumper = &NoHitLRU{}

// Parameters defines the parameters for the NoHitLRU scorer.
type Parameters struct {
	// Deprecated: This field was never used.
	PrefixPluginType string `json:"prefixPluginType"`
	// Deprecated: This field was never used.
	PrefixPluginName string `json:"prefixPluginName"`

	// LRUSize defines the maximum number of endpoints to track in the LRU cache.
	LRUSize int `json:"lruSize"`

	// The name of the data producer that produces PrefixCacheMatchInfo.
	PrefixMatchInfoProducerName string `json:"prefixMatchInfoProducerName,omitempty"`
}

// coldRequestState holds the candidates of every Score call that found no KV
// cache hit for the request. The decode and prefill profiles score the same
// request with their own candidates, so PreRequest checks each target against
// this set. An endpoint in both candidate sets stays in it when only one call
// was cold, since that call shows the endpoint had no hit.
type coldRequestState struct {
	coldEndpoints sets.Set[fwkdl.ID]
}

// Clone implements the plugin.StateData interface
func (c *coldRequestState) Clone() plugin.StateData {
	return &coldRequestState{coldEndpoints: c.coldEndpoints.Clone()}
}

// Factory defines the factory function for the NoHitLRU
func Factory(name string, rawParameters *json.Decoder, handle plugin.Handle) (plugin.Plugin, error) {
	parameters := Parameters{}
	if rawParameters != nil {
		if err := rawParameters.Decode(&parameters); err != nil {
			return nil, fmt.Errorf("failed to parse the parameters of the '%s' scorer - %w", NoHitLRUType, err)
		}
	}

	// Note: We don't enforce that the prefix plugin exists here
	// The scorer will gracefully handle missing prefix cache state as an optimization

	return NewNoHitLRU(handle.Context(), name, &parameters), nil
}

// NewNoHitLRU creates a new NoHitLRU scorer
func NewNoHitLRU(ctx context.Context, name string, params *Parameters) *NoHitLRU {
	lruSize := defaultLRUSize

	producerName := ""
	if params != nil {
		if params.PrefixMatchInfoProducerName != "" {
			producerName = params.PrefixMatchInfoProducerName
		}
		if params.LRUSize > 0 {
			lruSize = params.LRUSize
		}
	}

	lruCache, err := lru.New[string, struct{}](lruSize)
	if err != nil {
		log.FromContext(ctx).Error(err, fmt.Sprintf("failed to initialize NoHitLRU scorer: could not create LRU cache with size %d", lruSize))
		return nil
	}

	return &NoHitLRU{
		typedName:   plugin.TypedName{Type: NoHitLRUType, Name: name},
		lruCache:    lruCache,
		pluginState: plugin.NewPluginState(ctx),
		dk:          attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(producerName),
	}
}

// NoHitLRU scorer that favors endpoints that were least recently used for cold requests.
// This can help evenly distribute cache growth, since cold requests result in more
// new KV blocks.
type NoHitLRU struct {
	typedName   plugin.TypedName
	lruCache    *lru.Cache[string, struct{}] // endpoint name -> dummy value (we only care about order)
	pluginState *plugin.PluginState
	dk          plugin.DataKey
}

// TypedName returns the typed name of the plugin.
func (s *NoHitLRU) TypedName() plugin.TypedName {
	return s.typedName
}

// Category returns the preference the scorer applies when scoring candidate endpoints.
func (s *NoHitLRU) Category() scheduling.ScorerCategory {
	return scheduling.Distribution
}

// noHitLRUState is the sanitized snapshot returned by DumpState: the endpoint
// identities tracked in the cold-request LRU, nothing else. The dump is partial
// when TotalEndpoints exceeds MaxEndpoints.
type noHitLRUState struct {
	Endpoints      []string `json:"endpoints"`
	TotalEndpoints int      `json:"totalEndpoints"`
	MaxEndpoints   int      `json:"maxEndpoints"`
}

// DumpState reports the endpoints currently tracked in the cold-request LRU,
// ordered least-recently-used first (the order the scorer favors for the next
// cold request) and capped to plugin.MaxDebugDumpEndpoints so the payload stays bounded.
// No extra lock is needed: lru.Cache is internally synchronized, so Keys() is
// safe to call concurrently with PreRequest's Add().
func (s *NoHitLRU) DumpState() (json.RawMessage, error) {
	state := noHitLRUState{MaxEndpoints: plugin.MaxDebugDumpEndpoints}
	// A constructed scorer always has a cache; this guards zero-value use.
	if s.lruCache == nil {
		return json.Marshal(state)
	}

	// Keys returns a fresh slice, least-recently-used first, safe to truncate.
	// https://pkg.go.dev/github.com/hashicorp/golang-lru/v2#Cache.Keys
	keys := s.lruCache.Keys()
	state.TotalEndpoints = len(keys)
	if len(keys) > plugin.MaxDebugDumpEndpoints {
		keys = keys[:plugin.MaxDebugDumpEndpoints]
	}
	state.Endpoints = keys
	return json.Marshal(state)
}

func (s *NoHitLRU) Consumes() plugin.DataDependencies {
	return plugin.DataDependencies{
		Required: map[plugin.DataKey]any{s.dk: attrprefix.PrefixCacheMatchInfo{}},
	}
}

// isColdRequest determines if a request is cold by checking endpoint prefix-cache attributes.
// Returns true when no endpoint reports any cache-hit blocks, or when no attribute is present.
func (s *NoHitLRU) isColdRequest(ctx context.Context, endpoints []scheduling.Endpoint) bool {
	logger := log.FromContext(ctx).V(logging.DEBUG)

	for _, ep := range endpoints {
		attr, ok := ep.Get(s.dk)
		if !ok {
			continue
		}
		info, ok := attr.(*attrprefix.PrefixCacheMatchInfo)
		// MatchBlocks is tier-weighted and floors a small lower-tier hit to 0.
		if ok && info.CachedBlockCount() > 0 {
			logger.Info("Cache hit detected on endpoint", "endpoint", ep.GetMetadata().ID)
			return false
		}
	}
	return true
}

// scoreNeutral returns neutral scores (0.5) for all endpoints.
// Used when a request has cache hits and LRU optimization should not apply.
func (s *NoHitLRU) scoreNeutral(endpoints []scheduling.Endpoint) map[scheduling.Endpoint]float64 {
	scoredEndpoints := make(map[scheduling.Endpoint]float64, len(endpoints))
	for _, endpoint := range endpoints {
		scoredEndpoints[endpoint] = 0.5
	}
	return scoredEndpoints
}

// getLRUPositions returns a map of endpoint names to their LRU position.
// Position 0 represents the oldest (least recently used) entry.
func (s *NoHitLRU) getLRUPositions() map[string]int {
	// Get all keys from LRU cache in order (oldest first)
	// https://pkg.go.dev/github.com/hashicorp/golang-lru/v2#Cache.Keys
	lruKeys := s.lruCache.Keys()

	lruPosition := make(map[string]int, len(lruKeys))
	for i, key := range lruKeys {
		lruPosition[key] = i
	}
	return lruPosition
}

// partitionPodsByUsage separates endpoints into those that have received cold requests
// (usedPods) and those that have never received cold requests (neverUsedPods).
func (s *NoHitLRU) partitionPodsByUsage(endpoints []scheduling.Endpoint, lruPosition map[string]int) (usedEndpoints, neverUsedEndpoints []scheduling.Endpoint) {
	for _, endpoint := range endpoints {
		endpointName := endpoint.GetMetadata().ID.String()
		if _, exists := lruPosition[endpointName]; exists {
			usedEndpoints = append(usedEndpoints, endpoint)
		} else {
			neverUsedEndpoints = append(neverUsedEndpoints, endpoint)
		}
	}
	return usedEndpoints, neverUsedEndpoints
}

// scoreNeverUsedEndpoints assigns scores to endpoints that have never received a cold request.
// The first never-used endpoint gets the highest score (1.0), with subsequent endpoints
// receiving progressively lower scores.
func (s *NoHitLRU) scoreNeverUsedPods(scoredPods map[scheduling.Endpoint]float64, neverUsedPods []scheduling.Endpoint, totalEndpoints int) {
	// Avoid possibility of dividing by zero.
	if totalEndpoints <= 1 {
		return
	}
	for i, endpoint := range neverUsedPods {
		score := 1.0 - float64(i)/float64(totalEndpoints-1)
		scoredPods[endpoint] = score
	}
}

// scoreUsedPods assigns scores to endpoints based on their relative LRU order among usedPods.
// Pods that were least recently used for cold requests receive higher scores.
func (s *NoHitLRU) scoreUsedPods(scoredEndpoints map[scheduling.Endpoint]float64, usedPods []scheduling.Endpoint, lruPosition map[string]int, neverUsedCount, totalEndpoints int) {
	// Avoid possibility of dividing by zero.
	if totalEndpoints <= 1 {
		return
	}
	// The LRU also holds endpoints that are not candidates here (other
	// profiles, filtered or removed pods), so rank by order among usedPods.
	slices.SortFunc(usedPods, func(a, b scheduling.Endpoint) int {
		return cmp.Compare(lruPosition[a.GetMetadata().ID.String()], lruPosition[b.GetMetadata().ID.String()])
	})
	for i, endpoint := range usedPods {
		// LRU keys are oldest to newest so rank 0 = oldest
		// The never used endpoint count is added to the rank so that
		// a never-used endpoint will always have the highest score.
		rank := neverUsedCount + i
		scoredEndpoints[endpoint] = 1.0 - float64(rank)/float64(totalEndpoints-1)
	}
}

// scoreColdRequestByLRU scores endpoints based on their LRU position for cold requests.
// Pods that have never received a cold request get the highest scores.
// Among previously used endpoints, least recently used ones get higher scores.
func (s *NoHitLRU) scoreColdRequestByLRU(endpoints []scheduling.Endpoint) map[scheduling.Endpoint]float64 {
	scoredEndpoints := make(map[scheduling.Endpoint]float64, len(endpoints))
	totalEndpoints := len(endpoints)

	// Avoid possibility of dividing by zero.
	if totalEndpoints == 1 {
		scoredEndpoints[endpoints[0]] = 1.0
		return scoredEndpoints
	}

	lruPosition := s.getLRUPositions()
	usedEndpoints, neverUsedEndpoints := s.partitionPodsByUsage(endpoints, lruPosition)

	s.scoreNeverUsedPods(scoredEndpoints, neverUsedEndpoints, totalEndpoints)
	s.scoreUsedPods(scoredEndpoints, usedEndpoints, lruPosition, len(neverUsedEndpoints), totalEndpoints)

	return scoredEndpoints
}

// Score scores the given endpoints based on LRU for cold requests.
// For cache hits, returns neutral scores (0.5) for all endpoints.
// For cache misses, ranks endpoints by their LRU order.
// - LRU ordering is with respect to when a endpoint last received a cold request.
// - Least recently used (or never used) endpoints get highest score (1.0)
// - Most recently used endpoints get lowest score (approaching 0.0)
func (s *NoHitLRU) Score(ctx context.Context, request *scheduling.InferenceRequest, endpoints []scheduling.Endpoint) map[scheduling.Endpoint]float64 {
	logger := log.FromContext(ctx).V(logging.DEBUG)

	isCold := s.isColdRequest(ctx, endpoints)

	if !isCold {
		logger.Info("Cache hit detected, returning neutral scores")
		return s.scoreNeutral(endpoints)
	}

	s.recordColdCandidates(request.RequestID, endpoints)
	logger.Info("Cold request detected, scoring endpoints by LRU")
	return s.scoreColdRequestByLRU(endpoints)
}

// recordColdCandidates adds the candidates of a cold Score call to the
// request's state for PreRequest.
func (s *NoHitLRU) recordColdCandidates(requestID string, endpoints []scheduling.Endpoint) {
	key := plugin.StateKey(s.typedName.String())
	coldState, err := plugin.ReadPluginStateKey[*coldRequestState](s.pluginState, requestID, key)
	if err != nil {
		coldState = &coldRequestState{coldEndpoints: make(sets.Set[fwkdl.ID], len(endpoints))}
		s.pluginState.Write(requestID, key, coldState)
	}
	for _, endpoint := range endpoints {
		coldState.coldEndpoints.Insert(endpoint.GetMetadata().ID)
	}
}

// PreRequest is called before a request is sent to the target endpoint.
// For cold requests, it updates the LRU cache to track which endpoints have been used recently.
func (s *NoHitLRU) PreRequest(ctx context.Context, request *scheduling.InferenceRequest, schedulingResult *scheduling.SchedulingResult) error {
	logger := log.FromContext(ctx).V(logging.DEBUG)

	if schedulingResult == nil || len(schedulingResult.ProfileResults) == 0 {
		logger.Info("No scheduling result available")
		return nil
	}

	// Read the cold request state we stored in Score
	coldState, err := plugin.ReadPluginStateKey[*coldRequestState](s.pluginState, request.RequestID, plugin.StateKey(s.typedName.String()))
	// After fetching the cold state, drop it from the plugin state immediately (otherwise it will hang around until it becomes stale).
	s.pluginState.Delete(request.RequestID)

	if err != nil {
		logger.Info("No cold request state found, treating as non-cold request", "error", err)
		return nil
	}

	if targetProfile, ok := schedulingResult.ProfileResults[schedulingResult.PrimaryProfileName]; ok && targetProfile != nil && len(targetProfile.TargetEndpoints) != 0 {
		s.moveTargetPodToFront(ctx, request, coldState, targetProfile, schedulingResult.PrimaryProfileName)
	}
	if targetProfile := schedulingResult.PrefillProfile(); targetProfile != nil && len(targetProfile.TargetEndpoints) != 0 {
		s.moveTargetPodToFront(ctx, request, coldState, targetProfile, schedulingResult.PrefillProfileName)
	}
	return nil
}

func (s *NoHitLRU) moveTargetPodToFront(ctx context.Context, request *scheduling.InferenceRequest, coldState *coldRequestState, targetProfile *scheduling.ProfileRunResult, profileName string) {
	logger := log.FromContext(ctx).V(logging.DEBUG)

	targetPod := targetProfile.TargetEndpoints[0]
	if !coldState.coldEndpoints.Has(targetPod.GetMetadata().ID) {
		logger.Info("Target was not scored as cold, skipping LRU update", "profile", profileName, "requestId", request.RequestID)
		return
	}
	endpointName := targetPod.GetMetadata().ID.String()

	// Move the endpoint to the front of the LRU.
	var present struct{} // dummy value
	s.lruCache.Add(endpointName, present)

	logger.Info("Updated LRU cache for cold request", "profile", profileName, "endpoint", endpointName, "requestId", request.RequestID)
}
