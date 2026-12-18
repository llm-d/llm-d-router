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

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	srckvevents "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/kvevents"
	parserutil "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/util"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvevents"
	"github.com/llm-d/llm-d-router/pkg/kvevents/engineadapter"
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
// request's prompt token slices and scheduling result and nothing else of the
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

	mu      sync.Mutex
	prompts [][]uint32
	done    []bool
}

// markStored records a store event for the request. matched reports whether
// the event stored the last full block of a prompt not stored before, and
// complete whether the request's prefill is complete: every prompt with at
// least one full block has had its last full block stored, or, under the
// producer's own stamp, the engine stored a block that belongs to no prompt.
// Such a block holds the prompt's tail and generated tokens, which the engine
// produces only once it has read the prompt; it is the signal for a prompt the
// engine already held in full and stored nothing new for. A client-chosen
// stamp may be shared with other requests, whose blocks must not complete
// this one, so the event's tokens must match the prompt's tokens that end at
// its last full block, as far back as both reach, and must not reach back
// past the prompt's first token: such an event stores a longer prompt that
// ends in the same tokens. Prompts shorter than the
// engine block store no prompt block; a request made only of such prompts
// never completes from events. With a lookahead token (SGLang bigram
// events), a block of blockSize cached positions spans blockSize+1 tokens
// ending at *lookahead. Single-engine requests ignore events at blockSize 1 and
// complete at StartOfStream, since per-chunk stores carry no token offset to
// disambiguate repeated single-token or bigram pages.
func (p *pendingPrefill) markStored(tokens []uint32, blockSize int, lookahead *uint32) (matched, complete bool) {
	if blockSize <= 0 || len(tokens) < blockSize {
		return false, false
	}
	if blockSize == 1 && !p.disaggregated {
		return false, false
	}
	tail := tokens[len(tokens)-blockSize:]
	minTokens := blockSize
	if lookahead != nil {
		minTokens = blockSize + 1
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	complete, hasFullBlock := true, false
	for i, prompt := range p.prompts {
		if len(prompt) < minTokens {
			continue
		}
		hasFullBlock = true
		if !p.done[i] {
			end := len(prompt) / blockSize * blockSize
			if lookahead != nil {
				end = (len(prompt) - 1) / blockSize * blockSize
			}
			n := min(len(tokens), end)
			p.done[i] = (p.ownStamp || len(tokens) <= end) && eventTokensMatch(prompt[end-n:end], tokens[len(tokens)-n:]) &&
				(lookahead == nil || eventTokensMatch(prompt[end:end+1], []uint32{*lookahead}))
			matched = matched || p.done[i]
		}
		if !p.done[i] {
			complete = false
		}
	}
	if !hasFullBlock {
		return false, false
	}
	if complete || !p.ownStamp {
		return matched, complete
	}
	return matched, !p.promptBlock(tail, blockSize, lookahead)
}

// eventTokensMatch reports whether a store event's tokens match the prompt's,
// position by position. Engines report multimodal positions as
// kvblock.CanonicalMMToken (SGLang masks labeled spans to it and pad sentinels
// clamp to it), while the prompt holds the model's placeholder ids there, so
// such a position matches any prompt token.
func eventTokensMatch(prompt, event []uint32) bool {
	if len(prompt) != len(event) {
		return false
	}
	for i, tok := range event {
		if tok != prompt[i] && tok != kvblock.CanonicalMMToken {
			return false
		}
	}
	return true
}

// promptBlock reports whether tail (and lookahead, when set) is one of the
// prompts' full blocks.
func (p *pendingPrefill) promptBlock(tail []uint32, blockSize int, lookahead *uint32) bool {
	for _, prompt := range p.prompts {
		if lookahead != nil {
			for start := 0; start+blockSize < len(prompt); start += blockSize {
				if slices.Equal(prompt[start:start+blockSize], tail) && prompt[start+blockSize] == *lookahead {
					return true
				}
			}
			continue
		}
		for start := 0; start+blockSize <= len(prompt); start += blockSize {
			if slices.Equal(prompt[start:start+blockSize], tail) {
				return true
			}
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
// true, it sets the header to the request id and reports own.
func sessionStamp(request *fwksched.InferenceRequest, engineType string, allowStamp bool) (stamp string, own, ok bool) {
	if engineType == engineadapter.EngineTypeSGLang {
		return sglangSessionStamp(request, allowStamp)
	}
	var payload fwkrequest.PayloadMap
	if request.Body != nil {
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
	tokenized := request.Body.TokenizedRequest
	if tokenized == nil {
		return
	}
	pending := &pendingPrefill{
		requestID: request.RequestID,
		result:    result,
		stamp:     stamp,
		ownStamp:  ownStamp,
		done:      make([]bool, len(tokenized.Prompts)),
	}
	for _, prompt := range tokenized.Prompts {
		pending.prompts = append(pending.prompts, prompt.TokenIDs)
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
// the producer's own stamp, a block beyond the prompt. The engine stores a
// block once per request that computes it, so under a shared client stamp the
// event marks the prompt of the earliest watched request it matches and no
// other.
func (p *InFlightLoadProducer) ProcessEvents(ctx context.Context, source kvevents.EventSource, batch kvevents.EventBatch) error {
	for _, event := range batch.Events {
		stored, ok := event.(*kvevents.BlockStoredEvent)
		if !ok || stored.SessionID == nil || *stored.SessionID == "" {
			continue
		}
		for _, pending := range p.watch.lookup(source.Endpoint, *stored.SessionID) {
			matched, complete := pending.markStored(stored.Tokens, stored.BlockSize, stored.LookaheadToken)
			if complete {
				p.onPrefillComplete(ctx, pending.requestID, pending.result, signalKVEvent)
			}
			if matched && !pending.ownStamp {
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
