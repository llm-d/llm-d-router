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

package latencyobserver

import (
	"context"
	"maps"
	"time"

	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrlatency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/latency"
)

var (
	_ fwkrh.DataProducer          = &Observer{}
	_ fwkrh.PreRequest            = &Observer{}
	_ fwkrh.RequestAbandoned      = &Observer{}
	_ fwkrh.ResponseBodyProcessor = &Observer{}
)

// loadAtDispatch is what an endpoint was carrying when this request was placed:
// the two coordinates the observer buckets on.
type loadAtDispatch struct {
	tokens   int64
	requests int64
}

// dispatchInfo links a dispatch to the response that answers it.
type dispatchInfo struct {
	endpointID   string
	load         loadAtDispatch
	dispatchedAt time.Time
}

// Clone implements [fwkplugin.StateData].
func (d *dispatchInfo) Clone() fwkplugin.StateData {
	if d == nil {
		return nil
	}
	cp := *d
	return &cp
}

// inflightAtDispatch is what each candidate was carrying when Produce ran, keyed
// by endpoint ID. It lives in PluginState, not on the endpoint: the data-parallel
// and disaggregated profile handlers rebuild endpoints with empty attribute maps.
type inflightAtDispatch map[string]loadAtDispatch

// Clone implements [fwkplugin.StateData].
func (m inflightAtDispatch) Clone() fwkplugin.StateData {
	cp := make(inflightAtDispatch, len(m))
	maps.Copy(cp, m)
	return cp
}

// Produces declares the percentile snapshot this producer publishes.
func (p *Observer) Produces() map[fwkplugin.DataKey]any {
	return map[fwkplugin.DataKey]any{
		p.percentilesByRequestsDataKey:     attrlatency.LoadBuckets{},
		p.percentilesByTokensDataKey:       attrlatency.LoadBuckets{},
		p.tpotPercentilesByRequestsDataKey: attrlatency.LoadBuckets{},
		p.tpotPercentilesByTokensDataKey:   attrlatency.LoadBuckets{},
	}
}

// Consumes declares the in-flight load as Required, so the DAG runs
// inflight-load-producer first and auto-creates it when the config omits it.
func (p *Observer) Consumes() fwkplugin.DataDependencies {
	return fwkplugin.DataDependencies{
		Required: map[fwkplugin.DataKey]any{p.inFlightLoadDataKey: attrconcurrency.InFlightLoad{}},
	}
}

// Produce pins every candidate's in-flight load, so PreRequest sees the load
// carried before this request landed. Reading it there instead would race:
// inflight-load-producer increments its counters in its own PreRequest, and hook
// order between plugins is undefined. Produce is DAG-ordered.
func (p *Observer) Produce(_ context.Context, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) error {
	if request == nil || request.RequestID == "" || p.PluginState == nil {
		return nil
	}
	pinned := make(inflightAtDispatch, len(endpoints))
	for _, endpoint := range endpoints {
		if endpoint == nil || endpoint.GetMetadata() == nil {
			continue
		}
		pinned[endpoint.GetMetadata().ID.String()] = readInFlightLoad(endpoint, p.inFlightLoadDataKey)
	}
	p.PluginState.Write(request.RequestID, inflightStateKey, pinned)
	return nil
}

// RequestAbandoned releases the pin Produce wrote for a request that leaves
// before PreRequest, for example when an Admitter denies it or scheduling fails.
func (p *Observer) RequestAbandoned(_ context.Context, request *fwksched.InferenceRequest) {
	if request == nil || request.RequestID == "" || p.PluginState == nil {
		return
	}
	p.PluginState.Delete(request.RequestID)
}

// readInFlightLoad returns what the endpoint was carrying under key, or zeroes
// when the attribute is absent or malformed.
func readInFlightLoad(endpoint fwksched.Endpoint, key fwkplugin.DataKey) loadAtDispatch {
	if raw, ok := endpoint.Get(key); ok {
		if load, ok := raw.(*attrconcurrency.InFlightLoad); ok && load != nil {
			return loadAtDispatch{tokens: load.Tokens, requests: load.Requests}
		}
	}
	return loadAtDispatch{}
}

// PreRequest records which endpoint won, what it was carrying, and when the
// request left, for ResponseBody to turn into a TTFT.
//
// Always returns nil: a returned error fails the request, and failing to record
// an observation is never a reason to reject one.
func (p *Observer) PreRequest(ctx context.Context, request *fwksched.InferenceRequest, result *fwksched.SchedulingResult) error {
	// TTFT belongs to whichever endpoint produced the first token: the primary target.
	var md *fwkdl.EndpointMetadata
	if endpoint := result.PrimaryEndpoint(); endpoint != nil {
		md = endpoint.GetMetadata()
	}
	if request == nil || request.RequestID == "" || md == nil {
		log.FromContext(ctx).V(logutil.DEBUG).Info("Skipping TTFT tracking: no request ID, no primary target, or no target metadata")
		return nil
	}
	endpointID := md.ID.String()
	p.PluginState.Write(request.RequestID, dispatchStateKey, &dispatchInfo{
		endpointID:   endpointID,
		load:         p.pinnedLoad(request.RequestID, endpointID),
		dispatchedAt: time.Now(),
	})
	return nil
}

// pinnedLoad returns what Produce recorded, or zeroes if it never ran.
func (p *Observer) pinnedLoad(requestID, endpointID string) loadAtDispatch {
	pinned, err := fwkplugin.ReadPluginStateKey[inflightAtDispatch](p.PluginState, requestID, inflightStateKey)
	if err != nil {
		return loadAtDispatch{}
	}
	return pinned[endpointID]
}

// ResponseBody turns the first response chunk into a TTFT observation, the last
// chunk into a TPOT observation, and releases the dispatch record when the stream
// ends. The first chunk of a stream is not the final chunk, so this runs on the
// director's async response-body queue rather than in front of Envoy.
func (p *Observer) ResponseBody(ctx context.Context, request *fwksched.InferenceRequest,
	response *fwkrh.Response, _ *fwkdl.EndpointMetadata) {
	if request == nil || response == nil || request.RequestID == "" || p.PluginState == nil {
		return
	}
	if response.StartOfStream {
		p.observeFirstChunk(ctx, request.RequestID, response.EndOfStream)
	}
	if response.EndOfStream {
		p.observeCompletedRequest(ctx, request.RequestID, response)
		p.PluginState.Delete(request.RequestID)
	}
}

// observeCompletedRequest records one time-per-output-token observation for a
// completed streaming request. The value is the decode span over the token count:
// (completion - first token) / (tokens - 1), so it excludes time to first token
// and excludes the queueing before the request was dispatched.
//
// The denominator is the completion-token count the response reported when there
// is one, else the number of stream events it delivered. Usage is present when
// the client asks for it, when requestHandler.requestStreamUsage is enabled (the
// EPP requests usage and strips that frame before it reaches the client), or with
// vLLM's --enable-force-include-usage; otherwise the event count stands in,
// which approximates the token count.
func (p *Observer) observeCompletedRequest(ctx context.Context, requestID string, response *fwkrh.Response) {
	if !response.Streaming {
		return
	}
	// The engine stamps completion timestamps on every end-of-stream chunk, so a
	// stream that ended on an error status or was cut short would otherwise be
	// measured as a decode span. Only a naturally terminated, non-error stream
	// yields an observation, matching the latency reporter's completed outcome.
	if response.TerminationCause != fwkrh.TerminationCauseNatural || response.IsErrorResponse() {
		return
	}
	// The usage block's count is a reported count whenever there is one, even 1
	// token: a single-token response has no decode interval and is skipped. The
	// stream-event count stands in only when the response reported no usage.
	tokens := response.Usage.CompletionTokens
	if tokens <= 0 {
		tokens = response.StreamedEvents
	}
	if tokens <= 1 {
		return
	}
	first, complete := response.FirstTokenTimestamp, response.CompleteTimestamp
	if first.IsZero() || !complete.After(first) {
		return
	}
	dispatch, err := fwkplugin.ReadPluginStateKey[*dispatchInfo](p.PluginState, requestID, dispatchStateKey)
	if err != nil {
		// PreRequest was skipped, or the janitor already reaped the request.
		return
	}
	tpot := complete.Sub(first).Seconds() / float64(tokens-1)
	recorded := p.recordTpot(ctx, dispatch.endpointID, tpot, dispatch.load)
	if debugLogger := log.FromContext(ctx).V(logutil.DEBUG); debugLogger.Enabled() {
		if !recorded {
			debugLogger.Info("Dropped TPOT observation for a deleted endpoint", "requestID", requestID,
				"endpoint", dispatch.endpointID)
			return
		}
		debugLogger.Info("tpot-observation", "requestID", requestID, "endpoint", dispatch.endpointID,
			"tpotSeconds", tpot, "outputTokens", tokens,
			"inflightRequests", dispatch.load.requests, "inflightTokens", dispatch.load.tokens)
	}
}

// observeFirstChunk records the TTFT for the request's dispatch record.
//
// A response whose first chunk is also its last is discarded: its latency is
// end-to-end, which includes decode and sits far above the real TTFT, so
// recording it would corrupt the floor and every bucket it landed in.
func (p *Observer) observeFirstChunk(ctx context.Context, requestID string, endOfStream bool) {
	if endOfStream {
		return
	}
	dispatch, err := fwkplugin.ReadPluginStateKey[*dispatchInfo](p.PluginState, requestID, dispatchStateKey)
	if err != nil {
		// PreRequest was skipped, or the janitor already reaped the request.
		return
	}

	now := time.Now()
	ttft := now.Sub(dispatch.dispatchedAt).Seconds()
	recorded := p.record(ctx, dispatch.endpointID, ttft, dispatch.load)

	if debugLogger := log.FromContext(ctx).V(logutil.DEBUG); debugLogger.Enabled() {
		if !recorded {
			debugLogger.Info("Dropped TTFT observation for a deleted endpoint", "requestID", requestID,
				"endpoint", dispatch.endpointID)
			return
		}
		debugLogger.Info("ttft-observation", "requestID", requestID, "endpoint", dispatch.endpointID,
			"ttftSeconds", ttft, "inflightRequests", dispatch.load.requests, "inflightTokens", dispatch.load.tokens)
	}
}
