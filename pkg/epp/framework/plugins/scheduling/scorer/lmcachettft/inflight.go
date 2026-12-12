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

package lmcachettft

import (
	"sync"
	"time"
)

// inflightTable records every request this EPP sent that has no last token
// yet: its endpoint and node, the prefill compute it queues on the endpoint
// (uncached tokens, in seconds at the prefill rate) and the fetch it puts
// on the node's LMCache server (seconds at the tier bandwidth).
//
// An entry has two phases. Before its first response body chunk it is in
// prefill: its tokens, compute and fetch count. After the first chunk it
// decodes: it counts as one request on the endpoint and nothing else, until
// the last chunk removes it. A request that decodes takes a share of every
// engine step, so it delays the first token of the requests behind it. A
// non-streaming request, whose first chunk is the whole response, leaves
// the prefill phase once its estimated service time has passed. The TTL
// bounds the time an entry counts and removes entries that never see a
// response.
type inflightTable struct {
	mu      sync.Mutex
	ttl     time.Duration
	byReq   map[string]inflightEntry
	lastExp time.Time
}

type inflightEntry struct {
	endpoint string
	node     string // the LMCache server (node) the endpoint fetches through
	tokens   int
	compute  float64 // seconds of prefill compute queued on the endpoint
	fetch    float64 // seconds of fetch on the node's LMCache server
	ttft     float64 // the estimate the request was dispatched on, for the accuracy metrics
	wait     float64 // the queue wait that estimate charged
	ahead    int     // requests of this table not yet finished on the endpoint at dispatch
	stream   bool    // a streaming response: its first body chunk is the first token
	first    bool    // the first body chunk came: the request decodes
	at       time.Time
	until    time.Time // the prefill phase ends at this time without a response
}

// decoding reports if the entry is past its prefill phase at now.
func (e inflightEntry) decoding(now time.Time) bool {
	return e.first || !now.Before(e.until)
}

// inflightLoad is what one endpoint, one node or the whole pool still owes.
type inflightLoad struct {
	// Count is every request not yet finished; Decoding the part of it past
	// the prefill phase. Tokens, Compute and Fetch belong to the rest.
	Count    int     `json:"count"`
	Decoding int     `json:"decoding"`
	Tokens   int64   `json:"tokens"`
	Compute  float64 `json:"computeSeconds"`
	Fetch    float64 `json:"fetchSeconds"`
}

func newInflightTable(ttl time.Duration) *inflightTable {
	return &inflightTable{ttl: ttl, byReq: map[string]inflightEntry{}}
}

func (t *inflightTable) put(req string, e inflightEntry) {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.byReq[req] = e
}

// firstChunk moves the request's entry to the decode phase and returns it.
// isFirst is false when an earlier chunk already did.
func (t *inflightTable) firstChunk(req string) (e inflightEntry, isFirst, ok bool) {
	t.mu.Lock()
	defer t.mu.Unlock()
	e, ok = t.byReq[req]
	if !ok {
		return e, false, false
	}
	if e.first {
		return e, false, true
	}
	e.first = true
	t.byReq[req] = e
	return e, true, true
}

// remove deletes the request's entry.
func (t *inflightTable) remove(req string) {
	t.mu.Lock()
	defer t.mu.Unlock()
	delete(t.byReq, req)
}

// load returns what endpoint ep still owes at now.
func (t *inflightTable) load(ep string, now time.Time) inflightLoad {
	return t.sum(func(e inflightEntry) bool { return e.endpoint == ep }, now)
}

// fetchOnNode returns the fetch seconds of the requests in prefill on the
// node's LMCache server at now, from every endpoint of that node.
func (t *inflightTable) fetchOnNode(node string, now time.Time) float64 {
	if node == "" {
		return 0
	}
	return t.sum(func(e inflightEntry) bool { return e.node == node }, now).Fetch
}

// total returns what all endpoints still owe at now.
func (t *inflightTable) total(now time.Time) inflightLoad {
	return t.sum(func(inflightEntry) bool { return true }, now)
}

func (t *inflightTable) sum(match func(inflightEntry) bool, now time.Time) inflightLoad {
	t.mu.Lock()
	defer t.mu.Unlock()
	var l inflightLoad
	for _, e := range t.byReq {
		if match(e) {
			t.count(&l, e, now)
		}
	}
	return l
}

// count adds one entry to l. The caller holds the lock.
func (t *inflightTable) count(l *inflightLoad, e inflightEntry, now time.Time) {
	if now.Sub(e.at) > t.ttl {
		return // no response in the TTL: expire removes it
	}
	l.Count++
	if e.decoding(now) {
		l.Decoding++
		return
	}
	l.Tokens += int64(e.tokens)
	l.Compute += e.compute
	l.Fetch += e.fetch
}

// expire drops entries older than ttl (a response that never came back).
// At most once per ttl/4.
func (t *inflightTable) expire(now time.Time) {
	t.mu.Lock()
	defer t.mu.Unlock()
	if now.Sub(t.lastExp) < t.ttl/4 {
		return
	}
	t.lastExp = now
	for req, e := range t.byReq {
		if now.Sub(e.at) > t.ttl {
			delete(t.byReq, req)
		}
	}
}

func (t *inflightTable) snapshot(now time.Time) map[string]inflightLoad {
	t.mu.Lock()
	defer t.mu.Unlock()
	out := map[string]inflightLoad{}
	for _, e := range t.byReq {
		l := out[e.endpoint]
		n := l.Count
		t.count(&l, e, now)
		if l.Count > n {
			out[e.endpoint] = l
		}
	}
	return out
}
