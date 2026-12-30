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
	"math"
	"slices"
	"sync"
	"sync/atomic"
	"time"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

// kvGrowthRefreshInterval is how long an endpoint's projection is reused while no request starts
// or ends on it.
const kvGrowthRefreshInterval = 100 * time.Millisecond

func kvGrowthKey(endpointID string) fwkplugin.StateKey {
	return fwkplugin.StateKey(endpointID + "|kv-growth")
}

// kvGrowthRequest is a request running on an endpoint.
type kvGrowthRequest struct {
	// held is the part of the prompt the endpoint had not cached: the request frees that part and
	// the tokens it generated when it ends.
	held float64
	// sequences is how many sequences the request generates, outputCap the output limit of one.
	sequences, outputCap float64
	// output is the tokens generated so far over all sequences.
	output atomic.Int64
}

type kvGrowthSnapshot struct {
	at     time.Time
	tokens int64
}

// endpointKVGrowth holds the requests running on one endpoint.
type endpointKVGrowth struct {
	mu       sync.Mutex
	requests map[*kvGrowthRequest]struct{}
	steps    []kvGrowthStep // reused under mu
	// snap caches the projection; add and remove clear it.
	snap atomic.Pointer[kvGrowthSnapshot]
}

// kvGrowthStep is a request that can still generate left tokens over its sequences, remaining for
// each of them.
type kvGrowthStep struct{ remaining, left, sequences, held float64 }

func (g *endpointKVGrowth) add(r *kvGrowthRequest) {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.requests[r] = struct{}{}
	g.snap.Store(nil)
}

func (g *endpointKVGrowth) remove(r *kvGrowthRequest) {
	g.mu.Lock()
	defer g.mu.Unlock()
	delete(g.requests, r)
	g.snap.Store(nil)
}

// projected returns the most KV cache tokens the running requests will need beyond what they hold
// now, if every sequence decodes to its output cap and every request frees its tokens when it
// ends. The need grows by one token per running sequence for each token decoded, and is largest
// just before a request ends: after t more tokens per sequence it is
//
//	t * (sequences of the requests with at least t tokens left) - (tokens held by those that ended)
//
// A request already at its cap is taken to keep its tokens.
func (g *endpointKVGrowth) projected(now time.Time) int64 {
	if s := g.snap.Load(); s != nil && now.Sub(s.at) < kvGrowthRefreshInterval {
		return s.tokens
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	// A caller that waited for the lock reuses the snapshot stored while it waited.
	if s := g.snap.Load(); s != nil && now.Sub(s.at) < kvGrowthRefreshInterval {
		return s.tokens
	}
	g.steps = g.steps[:0]
	var growing float64
	for r := range g.requests {
		output := float64(r.output.Load())
		if left := r.outputCap*r.sequences - output; left > 0 {
			g.steps = append(g.steps, kvGrowthStep{remaining: left / r.sequences, left: left, sequences: r.sequences, held: r.held + output})
			growing += r.sequences
		}
	}
	slices.SortFunc(g.steps, func(a, b kvGrowthStep) int { return cmp.Compare(a.remaining, b.remaining) })
	var freed, peak float64
	for _, s := range g.steps {
		// Requests with as many tokens left end at the same time and count in the first of them.
		// remaining*growing, dividing last so that a whole number of tokens stays whole.
		peak = max(peak, s.left*growing/s.sequences-freed)
		growing -= s.sequences
		freed += s.held
	}
	tokens := int64(min(math.Ceil(peak), math.MaxInt64/2))
	g.snap.Store(&kvGrowthSnapshot{at: now, tokens: tokens})
	return tokens
}

// kvGrowthEntry is a request's PluginState entry: evicting it, at the end of the stream or by
// the janitor, removes the request from its endpoint.
type kvGrowthEntry struct {
	endpoint *endpointKVGrowth
	request  *kvGrowthRequest
}

var _ fwkplugin.EvictableStateData = (*kvGrowthEntry)(nil)

func (e *kvGrowthEntry) Clone() fwkplugin.StateData {
	return &kvGrowthEntry{endpoint: e.endpoint, request: e.request}
}

func (e *kvGrowthEntry) OnEvicted(_ string, _ fwkplugin.StateKey) { e.endpoint.remove(e.request) }

// kvGrowthTracker holds an endpointKVGrowth per endpoint.
type kvGrowthTracker struct {
	maxOutputTokens float64
	mu              sync.RWMutex
	endpoints       map[string]*endpointKVGrowth
}

func newKVGrowthTracker(maxOutputTokens int64) *kvGrowthTracker {
	return &kvGrowthTracker{maxOutputTokens: float64(maxOutputTokens), endpoints: map[string]*endpointKVGrowth{}}
}

func (t *kvGrowthTracker) getOrCreate(endpointID string) *endpointKVGrowth {
	t.mu.RLock()
	g, ok := t.endpoints[endpointID]
	t.mu.RUnlock()
	if ok {
		return g
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if g, ok = t.endpoints[endpointID]; !ok {
		g = &endpointKVGrowth{requests: map[*kvGrowthRequest]struct{}{}}
		t.endpoints[endpointID] = g
	}
	return g
}

func (t *kvGrowthTracker) projected(endpointID string, now time.Time) int64 {
	t.mu.RLock()
	g, ok := t.endpoints[endpointID]
	t.mu.RUnlock()
	if !ok {
		return 0
	}
	return g.projected(now)
}

func (t *kvGrowthTracker) delete(endpointID string) {
	t.mu.Lock()
	defer t.mu.Unlock()
	delete(t.endpoints, endpointID)
}

// add starts projecting a request on an endpoint. held is the part of its prompt the endpoint had
// not cached; outputCap is its own output limit per sequence, zero or less when it sets none.
func (t *kvGrowthTracker) add(endpointID string, held, outputCap, sequences int64) *kvGrowthEntry {
	r := &kvGrowthRequest{held: float64(held), sequences: float64(max(1, sequences)), outputCap: t.maxOutputTokens}
	if outputCap > 0 {
		r.outputCap = min(r.outputCap, float64(outputCap))
	}
	g := t.getOrCreate(endpointID)
	g.add(r)
	return &kvGrowthEntry{endpoint: g, request: r}
}

// requestedSequences is how many sequences the model server generates for a request: one for each
// choice (n) of each prompt.
func requestedSequences(request *fwksched.InferenceRequest) int64 {
	body := request.Body
	if body == nil {
		return 1
	}
	prompts := 1
	if c := body.Completions; c != nil {
		prompts = max(1, len(c.Prompt.Strings), len(c.Prompt.TokenIDs))
	}
	choices := 1
	if payload, ok := body.Payload.(fwkrequest.PayloadMap); ok {
		choices = reqcommon.OutputChoiceCount(payload, reqcommon.DetectAPIType(fwkrequest.GetRequestPath(request.Headers)))
	}
	return int64(prompts * choices)
}
