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

package multimodal

import (
	"context"
	"sync/atomic"

	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrmm "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/multimodal"
)

type podPlacement struct {
	// cache identifies one pod instance, because a replacement pod can reuse the
	// name.
	cache    *podCache
	acquired []string
	pending  []attrmm.MatchItem
}

// placementOutcome is what the producer learned about a routed request.
type placementOutcome int

const (
	// outcomeUnknown is a request whose response was never seen. Its entries
	// stay, as reclaimable ones.
	outcomeUnknown placementOutcome = iota
	outcomeSucceeded
	outcomeFailed
)

// placementState owns the references acquired for one routed request. The
// shared completion flag makes cleanup idempotent when response processing and
// PluginState eviction race.
type placementState struct {
	producer   *Producer
	placements []podPlacement
	completed  *atomic.Bool
}

var _ plugin.EvictableStateData = (*placementState)(nil)

func (s *placementState) Clone() plugin.StateData {
	if s == nil {
		return nil
	}
	placements := make([]podPlacement, len(s.placements))
	for i := range s.placements {
		placements[i] = podPlacement{
			cache:    s.placements[i].cache,
			acquired: append([]string(nil), s.placements[i].acquired...),
			pending:  attrmm.CloneMatchItems(s.placements[i].pending),
		}
	}
	return &placementState{
		producer:   s.producer,
		placements: placements,
		completed:  s.completed,
	}
}

func (s *placementState) OnEvicted(requestID string, _ plugin.StateKey) {
	if !s.claimCompletion() {
		return
	}
	go s.producer.completePlacements(requestID, s.placements, outcomeUnknown)
}

func (s *placementState) complete(requestID string, outcome placementOutcome) {
	if !s.claimCompletion() {
		return
	}
	s.producer.completePlacements(requestID, s.placements, outcome)
}

func (s *placementState) claimCompletion() bool {
	return s != nil && s.producer != nil && s.completed != nil && s.completed.CompareAndSwap(false, true)
}

// PreRequest records the selected endpoint(s) for each hash in the current request.
func (p *Producer) PreRequest(ctx context.Context, request *scheduling.InferenceRequest, schedulingResult *scheduling.SchedulingResult) error {
	logger := log.FromContext(ctx).V(logging.DEBUG)
	if request == nil || request.RequestID == "" {
		return nil
	}

	state, err := plugin.ReadPluginStateKey[*requestState](p.pluginState, request.RequestID, plugin.StateKey(ProducerType))
	if err != nil || len(state.items) == 0 {
		logger.Info("No multimodal request state found, skipping encoder-cache update")
		p.pluginState.Delete(request.RequestID)
		return nil
	}

	targets := p.targetEncodeEndpoints(ctx, schedulingResult)
	if len(targets) == 0 {
		logger.Info("No target endpoints found, skipping encoder-cache update")
		p.pluginState.Delete(request.RequestID)
		return nil
	}

	placements := p.acquirePlacements(request.RequestID, targets, state.items)
	if len(placements) == 0 {
		p.pluginState.Delete(request.RequestID)
		return nil
	}
	p.pluginState.Write(request.RequestID, plugin.StateKey(ProducerType), &placementState{
		producer:   p,
		placements: placements,
		completed:  &atomic.Bool{},
	})
	p.pluginState.BindLiveness(ctx, request.RequestID)
	return nil
}

func (p *Producer) acquirePlacements(requestID string, targets []scheduling.Endpoint, items []attrmm.MatchItem) []podPlacement {
	p.mutex.Lock()
	defer p.mutex.Unlock()

	placements := make([]podPlacement, 0, len(targets))
	for _, endpoint := range targets {
		metadata := endpoint.GetMetadata()
		if metadata == nil {
			continue
		}
		cache := p.getOrCreatePodCache(metadata.ID.String())
		placement := podPlacement{cache: cache}
		for _, item := range items {
			item = p.cacheItem(item)
			if cache.acquire(requestID, item) {
				placement.acquired = append(placement.acquired, item.Hash)
			} else {
				placement.pending = append(placement.pending, item)
			}
		}
		placements = append(placements, placement)
	}
	return placements
}

func (p *Producer) completePlacements(requestID string, placements []podPlacement, outcome placementOutcome) {
	p.mutex.Lock()
	defer p.mutex.Unlock()

	for _, placement := range placements {
		cache := placement.cache
		for _, hash := range placement.acquired {
			cache.release(requestID, hash, outcome == outcomeFailed)
		}
		if outcome == outcomeSucceeded {
			for _, item := range placement.pending {
				cache.commit(item)
			}
		}
	}
}

func (p *Producer) cacheItem(item attrmm.MatchItem) attrmm.MatchItem {
	if p.useItemSize {
		item.Size = normalizedItemSize(item.Size)
	} else {
		item.Size = 1
	}
	return item
}

// ResponseBody releases active encoder-cache references when prefill has
// completed. The director marks an abort before the first response chunk as
// both StartOfStream and EndOfStream, so on that combined callback only a
// natural end counts as success. A buffered response arrives only that way. An
// error status counts as failure.
func (p *Producer) ResponseBody(
	_ context.Context,
	request *scheduling.InferenceRequest,
	response *fwkrh.Response,
	_ *fwkdl.EndpointMetadata,
) {
	if request == nil || response == nil || request.RequestID == "" {
		return
	}
	state, err := plugin.ReadPluginStateKey[*placementState](p.pluginState, request.RequestID, plugin.StateKey(ProducerType))
	if err == nil {
		switch {
		case response.IsErrorResponse():
			state.complete(request.RequestID, outcomeFailed)
		case response.StartOfStream && !response.EndOfStream,
			response.TerminationCause == fwkrh.TerminationCauseNatural:
			state.complete(request.RequestID, outcomeSucceeded)
		case response.TerminationCause == fwkrh.TerminationCauseNotObserved:
			state.complete(request.RequestID, outcomeUnknown)
		case response.EndOfStream:
			state.complete(request.RequestID, outcomeFailed)
		}
	}
	if response.EndOfStream {
		p.pluginState.Delete(request.RequestID)
	} else {
		p.pluginState.Touch(request.RequestID)
	}
}

// targetEncodeEndpoints returns the endpoints that computed and hold the
// encoder cache for the request. In disaggregated serving the encode profile
// selects those pods; its target is recorded rather than the primary (decode)
// profile's, whose pod does not hold the encoder cache. In aggregated serving
// no encode profile runs and the primary profile's pod both encodes and serves.
func (p *Producer) targetEncodeEndpoints(ctx context.Context, schedulingResult *scheduling.SchedulingResult) []scheduling.Endpoint {
	if schedulingResult == nil || schedulingResult.ProfileResults == nil {
		return nil
	}
	profileName := experimentalDefaultEncodeProfile
	if result := schedulingResult.ProfileResults[profileName]; result == nil {
		log.FromContext(ctx).V(logging.DEBUG).Info("Encode profile result missing, falling back to primary profile",
			"encodeProfile", profileName, "primaryProfile", schedulingResult.PrimaryProfileName)
		profileName = schedulingResult.PrimaryProfileName
	}
	if profileName == "" {
		return nil
	}
	if result := schedulingResult.ProfileResults[profileName]; result != nil {
		return result.TargetEndpoints
	}
	return nil
}

// RequestAbandoned releases the per-request state when the request is abandoned
// before dispatch. After PreRequest that state holds cache references, and the
// request counts as failed.
func (p *Producer) RequestAbandoned(_ context.Context, request *scheduling.InferenceRequest) {
	state, err := plugin.ReadPluginStateKey[*placementState](p.pluginState, request.RequestID, plugin.StateKey(ProducerType))
	if err == nil {
		state.complete(request.RequestID, outcomeFailed)
	}
	p.pluginState.Delete(request.RequestID)
}
