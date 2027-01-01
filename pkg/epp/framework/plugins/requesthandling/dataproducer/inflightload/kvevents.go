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

package inflightload

import (
	"cmp"
	"context"
	"slices"
	"strings"
	"sync"

	"github.com/prometheus/client_golang/prometheus"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/vllmwire"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	srckvevents "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/kvevents"
	parserutil "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/util"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvevents"
)

const (
	// sessionIDHeader is the request header vLLM reads for the session id when
	// the body carries none. The engine echoes the id on the KV events for the
	// blocks the request stores.
	sessionIDHeader = "x-session-id"
	// sessionIDField and extraArgsField are the body locations vLLM reads for
	// the session id ahead of the header. SGLang reads sessionIDField only and
	// rejects requests that set both sessionIDField and sessionParamsField.
	sessionIDField     = "session_id"
	sessionParamsField = "session_params"
	extraArgsField     = "vllm_xargs"

	signalKVEvent   = "kv_event"
	signalFirstByte = "first_byte"
)

var _ kvevents.EventConsumer = (*InFlightLoadProducer)(nil)

// pendingPrefill is a dispatched request whose prefill completion the producer
// awaits from the KV events of the engines that decode it. It references the
// request's prompt token slice and scheduling result and nothing else of the
// request.
type pendingPrefill struct {
	requestID string
	// order is the position at which the watch registered the request.
	order  uint64
	result *fwksched.SchedulingResult
	// endpoints are the KV-events source endpoint identifiers whose store events
	// complete the request: the decode engines' in disaggregated serving, the
	// prefill engine's own when the request has no other target.
	endpoints []string
	stamp     string
	// ownStamp is set when the producer chose the stamp (the request id), so
	// no other request's blocks carry it.
	ownStamp bool
	// disaggregated is set when a separate prefill endpoint handed off to the
	// watched decode endpoint(s). In disaggregated serving the decode engine
	// emits its store events after KV transfer completes; a single engine
	// running chunked prefill stores per chunk without token offsets, where
	// blockSize == 1 cannot disambiguate repeated tokens or bigrams.
	disaggregated bool

	prompt []uint32
	// media holds the media spans of prompt, indexed like prompt.
	media []reqcommon.MultiModalFeature
}

// markStored matches the event's tokens against the prompt tokens ending at its
// last full block. A shared stamp compares the whole run, as far back as both
// reach. A private stamp compares only the last full block, or a block
// containing generated tokens. Bigram events include one lookahead token.
func (p *pendingPrefill) markStored(tokens []uint32, blockSize int, lookahead *uint32) bool {
	if blockSize <= 0 || len(tokens) < blockSize || (blockSize == 1 && !p.disaggregated) {
		return false
	}
	end := len(p.prompt)
	if lookahead != nil {
		end--
	}
	if end < blockSize {
		return false
	}
	end = end / blockSize * blockSize
	n := min(len(tokens), end)
	if p.ownStamp {
		// The private stamp identifies the request. Earlier blocks may carry
		// unlabeled SGLang media sentinels that differ from the prompt's
		// placeholders, so only the last full block is compared.
		n = blockSize
	}
	// Under a shared stamp, an event reaching back past the prompt's start
	// stores a longer prompt that ends in the same tokens. The final block
	// must itself contain an unmasked token: an intermediate all-image block
	// can follow matching text without ending the other request's prompt.
	if !p.ownStamp {
		compared := tokens[len(tokens)-n:]
		for i, tok := range compared {
			if tok == kvblock.CanonicalMMToken && !p.maskedPositionMatches(end-n+i) {
				return false
			}
		}
		if lookahead != nil && *lookahead == kvblock.CanonicalMMToken && !p.maskedPositionMatches(end) {
			return false
		}
	}
	if (p.ownStamp || (len(tokens) <= end && eventTokensMatch(p.prompt[end-blockSize:end], tokens[len(tokens)-blockSize:]))) &&
		eventTokensMatch(p.prompt[end-n:end], tokens[len(tokens)-n:]) &&
		(lookahead == nil || *lookahead == p.prompt[end] || *lookahead == kvblock.CanonicalMMToken) {
		return true
	}
	if !p.ownStamp {
		return false
	}
	// A client-supplied stamp may refer to other requests. Only a private
	// stamp can identify generation from a block outside this prompt.
	tail := tokens[len(tokens)-blockSize:]
	for start := 0; start < end; start += blockSize {
		if slices.Equal(p.prompt[start:start+blockSize], tail) && (lookahead == nil || p.prompt[start+blockSize] == *lookahead) {
			return false
		}
	}
	return true
}

// eventTokensMatch reports whether a store event's tokens match the prompt's,
// position by position. Engines report multimodal positions as
// kvblock.CanonicalMMToken (SGLang masks labeled spans to it and pad sentinels
// clamp to it), while the prompt holds the model's placeholder ids there, so
// such a position matches a prompt token within its media spans under a shared
// stamp. An event whose tokens are all
// canonical carries no position that ties it to one prompt, so under a shared
// stamp it would match every watched request; it matches none.
func eventTokensMatch(prompt, event []uint32) bool {
	if len(prompt) != len(event) {
		return false
	}
	matched := false
	for i, tok := range event {
		if tok == kvblock.CanonicalMMToken {
			continue
		}
		if tok != prompt[i] {
			return false
		}
		matched = true
	}
	return matched
}

// maskedPositionMatches reports whether a masked event token can match the
// prompt at index. Under a shared stamp, a masked token only identifies a
// position within one of the watched prompt's media spans.
func (p *pendingPrefill) maskedPositionMatches(index int) bool {
	if p.prompt[index] == kvblock.CanonicalMMToken {
		return true
	}
	for _, span := range p.media {
		if span.Offset >= 0 && span.Length > 0 && index >= span.Offset && index-span.Offset < span.Length {
			return true
		}
	}
	return false
}

// prefillWatch indexes pending requests by event endpoint and stamp, and by
// request id for release. pending reports the number of watched requests.
type prefillWatch struct {
	mu sync.Mutex
	// byEndpoint maps endpoint, stamp and request id; a client-chosen stamp
	// may be shared by concurrent requests.
	byEndpoint map[string]map[string]map[string]*pendingPrefill
	byRequest  map[string]*pendingPrefill
	pending    prometheus.Gauge
	// added counts the requests registered so far and orders them.
	added uint64
}

func newPrefillWatch(pending prometheus.Gauge) *prefillWatch {
	return &prefillWatch{
		byEndpoint: map[string]map[string]map[string]*pendingPrefill{},
		byRequest:  map[string]*pendingPrefill{},
		pending:    pending,
	}
}

func (w *prefillWatch) add(pending *pendingPrefill) {
	w.mu.Lock()
	defer w.mu.Unlock()
	w.added++
	pending.order = w.added
	w.byRequest[pending.requestID] = pending
	for _, endpoint := range pending.endpoints {
		stamps := w.byEndpoint[endpoint]
		if stamps == nil {
			stamps = map[string]map[string]*pendingPrefill{}
			w.byEndpoint[endpoint] = stamps
		}
		requests := stamps[pending.stamp]
		if requests == nil {
			requests = map[string]*pendingPrefill{}
			stamps[pending.stamp] = requests
		}
		requests[pending.requestID] = pending
	}
	w.pending.Set(float64(len(w.byRequest)))
}

// lookup returns the requests awaiting events carrying stamp from endpoint,
// in the order the watch registered them.
func (w *prefillWatch) lookup(endpoint, stamp string) []*pendingPrefill {
	w.mu.Lock()
	defer w.mu.Unlock()
	requests := w.byEndpoint[endpoint][stamp]
	if len(requests) == 0 {
		return nil
	}
	out := make([]*pendingPrefill, 0, len(requests))
	for _, pending := range requests {
		out = append(out, pending)
	}
	slices.SortFunc(out, func(a, b *pendingPrefill) int { return cmp.Compare(a.order, b.order) })
	return out
}

// remove drops the request's watch and reports whether one was pending.
func (w *prefillWatch) remove(requestID string) bool {
	w.mu.Lock()
	defer w.mu.Unlock()
	pending, ok := w.byRequest[requestID]
	if !ok {
		return false
	}
	delete(w.byRequest, requestID)
	for _, endpoint := range pending.endpoints {
		stamps := w.byEndpoint[endpoint]
		requests := stamps[pending.stamp]
		delete(requests, requestID)
		if len(requests) == 0 {
			delete(stamps, pending.stamp)
		}
		if len(stamps) == 0 {
			delete(w.byEndpoint, endpoint)
		}
	}
	w.pending.Set(float64(len(w.byRequest)))
	return true
}

// reset stops matching events from an endpoint whose stream lost continuity.
// The requests stay watched, so a store event from another of their endpoints
// or the first response byte still completes them.
func (w *prefillWatch) reset(endpoint string) int {
	w.mu.Lock()
	defer w.mu.Unlock()
	dropped := len(w.byEndpoint[endpoint])
	delete(w.byEndpoint, endpoint)
	return dropped
}

// sessionStamp returns the session id the engine will echo for the request.
//
// For SGLang, the engine reads only the top-level body session_id field and
// rejects requests that also set session_params. When the body carries a
// client session_id without session_params, sessionStamp returns it without
// mutating. When allowStamp is true and the body is a JSON object carrying
// neither a non-null session_id nor a non-null session_params, sessionStamp
// writes the request id into body session_id, marks the body mutated, and
// reports own.
//
// For vLLM, sessionStamp follows vLLM's precedence: body session_id, then the
// session header, then vllm_xargs.session_id. With none present and allowStamp
// true, it sets the header to the request id and reports own. vLLM's HTTP
// generate API reads only the header. vllm.Inference Generate and
// GenerateStream read only GenerateRequest.session_id, so without one there
// is no stamp and ok is false.
func sessionStamp(request *fwksched.InferenceRequest, engineType string, allowStamp bool) (stamp string, own, ok bool) {
	if engineType == kvevents.EngineTypeSGLang {
		return sglangSessionStamp(request, allowStamp)
	}
	path := fwkrequest.GetRequestPath(request.Headers)
	if fwkrequest.MatchPathSuffix(path, vllmpb.Inference_Generate_FullMethodName) ||
		fwkrequest.MatchPathSuffix(path, vllmpb.Inference_GenerateStream_FullMethodName) {
		id := generateSessionID(request.Body)
		return id, false, id != ""
	}
	var payload fwkrequest.PayloadMap
	if request.Body != nil && !fwkrequest.MatchPathSuffix(path, reqcommon.PathVLLMGenerate) {
		payload, _ = request.Body.Payload.(fwkrequest.PayloadMap)
	}
	if s, found := payload[sessionIDField].(string); found && s != "" {
		return s, false, true
	}
	for key, value := range request.Headers {
		if value != "" && strings.EqualFold(key, sessionIDHeader) {
			return value, false, true
		}
	}
	if xargs, found := parserutil.ObjectField(payload, extraArgsField); found {
		if s, found := xargs[sessionIDField].(string); found && s != "" {
			return s, false, true
		}
	}
	if !allowStamp || request.Headers == nil || request.RequestID == "" {
		return "", false, false
	}
	request.Headers[sessionIDHeader] = request.RequestID
	return request.RequestID, true, true
}

func sglangSessionStamp(request *fwksched.InferenceRequest, allowStamp bool) (stamp string, own, ok bool) {
	if request.Body == nil {
		return "", false, false
	}
	payload, isMap := request.Body.Payload.(fwkrequest.PayloadMap)
	if !isMap || payload == nil {
		return "", false, false
	}
	// SGLang raises ValueError when both session_id and session_params are
	// non-null, and session_params requests do not echo a session_id on
	// BlockStored, so leave the body untouched and fall back to first byte.
	if _, set := reqcommon.FieldValue(payload, sessionParamsField); set {
		return "", false, false
	}
	if v, set := reqcommon.FieldValue(payload, sessionIDField); set {
		if s, isStr := v.(string); isStr && s != "" {
			return s, false, true
		}
		return "", false, false
	}
	if !allowStamp || request.RequestID == "" {
		return "", false, false
	}
	request.Body.MutatePayloadMap(func(m fwkrequest.PayloadMap) {
		m[sessionIDField] = request.RequestID
	})
	return request.RequestID, true, true
}

// generateSessionID reads session_id from a framed vllm.Inference
// GenerateRequest body.
func generateSessionID(body *fwkrequest.InferenceRequestBody) string {
	if body == nil {
		return ""
	}
	raw, ok := body.Payload.(fwkrequest.PayloadBytes)
	if !ok {
		return ""
	}
	msg, err := grpcframe.ParsePayload(raw)
	if err != nil {
		return ""
	}
	req, err := vllmwire.ScanGenerateRequest(msg)
	if err != nil {
		return ""
	}
	return req.SessionID()
}

// eventEndpoint is the endpoint identity under which the KV events source
// delivers an engine's events.
func eventEndpoint(endpoint fwksched.Endpoint) string {
	meta := endpoint.GetMetadata()
	if meta == nil || meta.Address == "" {
		return ""
	}
	return srckvevents.PodIdentifier(meta)
}

// watchPrefill registers the dispatched request for completion from KV
// events. targets maps each profile name to the request's endpoint for that
// profile. The engines that decode the request complete it: every profile's
// endpoint other than the prefill profile's, or the prefill endpoint when the
// request has no other. The prefill engine holds the request's blocks until
// the decode engine has pulled them, so the decode engine's store event marks
// the end of the request's prefill footprint; a single engine serving both
// phases stores the blocks as it computes them.
func (p *InFlightLoadProducer) watchPrefill(ctx context.Context, request *fwksched.InferenceRequest,
	result *fwksched.SchedulingResult, stamp string, ownStamp bool, targets map[string]fwksched.Endpoint,
) {
	pending := &pendingPrefill{
		requestID: request.RequestID,
		result:    result,
		stamp:     stamp,
		ownStamp:  ownStamp,
		prompt:    request.Body.TokenizedRequest.Prompts[0].TokenIDs,
	}
	if !ownStamp {
		pending.media = slices.Clone(request.Body.TokenizedRequest.Prompts[0].MultiModalFeatures)
	}
	prefillProfile := result.PrefillProfileName
	var prefillAddr string
	if prefillProfile != "" {
		if endpoint, ok := targets[prefillProfile]; ok {
			prefillAddr = eventEndpoint(endpoint)
		}
	}
	for profileName, endpoint := range targets {
		if profileName == prefillProfile {
			continue
		}
		if addr := eventEndpoint(endpoint); addr != "" {
			pending.endpoints = append(pending.endpoints, addr)
			if prefillAddr != "" && addr != prefillAddr {
				pending.disaggregated = true
			}
		}
	}
	if len(pending.endpoints) == 0 && prefillAddr != "" {
		pending.endpoints = append(pending.endpoints, prefillAddr)
	}
	if len(pending.endpoints) == 0 {
		return
	}
	p.watch.add(pending)
	log.FromContext(ctx).V(logutil.TRACE).Info("Watching KV events for prefill completion",
		"requestID", request.RequestID, "stamp", stamp, "endpoints", pending.endpoints)
}

// ProcessEvents implements kvevents.EventConsumer. A store event stamped with
// a watched request's session id on one of its endpoints completes the
// request's prefill when it carries the prompt's last full block or, under
// the producer's own stamp for a single prompt, a block beyond the prompt. The
// engine stores a block once per request that computes it, so under a shared
// client stamp the event completes the earliest watched request it matches and
// no other.
func (p *InFlightLoadProducer) ProcessEvents(ctx context.Context, source kvevents.EventSource, batch kvevents.EventBatch) error {
	for _, event := range batch.Events {
		stored, ok := event.(*kvevents.BlockStoredEvent)
		if !ok || stored.SessionID == nil || *stored.SessionID == "" {
			continue
		}
		for _, pending := range p.watch.lookup(source.Endpoint, *stored.SessionID) {
			if !pending.markStored(stored.Tokens, stored.BlockSize, stored.LookaheadToken) {
				continue
			}
			p.onPrefillComplete(ctx, pending.requestID, pending.result, signalKVEvent)
			if !pending.ownStamp {
				break
			}
		}
	}
	return nil
}

// Reset implements kvevents.EventConsumer.
func (p *InFlightLoadProducer) Reset(ctx context.Context, source kvevents.EventSource) error {
	if dropped := p.watch.reset(source.Endpoint); dropped > 0 {
		log.FromContext(ctx).V(logutil.DEBUG).Info("KV event stream reset; pending prefills on the endpoint complete at first byte",
			"endpoint", source.Endpoint, "requests", dropped)
	}
	return nil
}

// onPrefillComplete frees what prefill completion frees: the prefill
// profile's entry in full, and with output tokens excluded the other
// profiles' tokens as well. It runs once per request; a later signal for the
// same request finds nothing pending and changes nothing.
func (p *InFlightLoadProducer) onPrefillComplete(ctx context.Context, requestID string,
	result *fwksched.SchedulingResult, signal string,
) {
	if p.prefillFromKVEvents && p.watch.remove(requestID) {
		prefillCompletions.WithLabelValues(p.typedName.Name, signal).Inc()
		log.FromContext(ctx).V(logutil.DEBUG).Info("Prefill complete", "requestID", requestID, "signal", signal)
	}
	for profileName, profileResult := range result.ProfileResults {
		if profileResult == nil || len(profileResult.TargetEndpoints) == 0 {
			continue
		}
		endpoint := profileResult.TargetEndpoints[0]
		if endpoint == nil || endpoint.GetMetadata() == nil {
			continue
		}
		switch {
		case profileName == result.PrefillProfileName:
			p.release(endpoint, requestID, profileName)
		case !p.addEstimatedOutputTokens:
			p.releaseTokensEarly(endpoint, requestID, profileName)
		}
	}
}
