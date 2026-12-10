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

package prefixcacheaware

import (
	"context"
	"encoding/binary"
	"hash/fnv"
	"sync"
	"time"

	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

var (
	_ fwkrh.Holder                = &Plugin{}
	_ fwkrh.ResponseBodyProcessor = &Plugin{}
)

type waiter struct {
	requestID string
	ch        chan struct{}
	deadline  time.Time
	ctxDone   <-chan struct{}
}

func (w *waiter) release() { close(w.ch) }

// leader is the first cold request seen for a prefix. Followers with the same
// prefix wait until its response ends, then compute against the cached prefix.
type leader struct {
	requestID  string
	started    time.Time
	finishedAt time.Time
	followers  []*waiter
}

// holdState is the cold-request queue. The queue is FIFO. Each tick releases its
// head as a probe: the director runs the producers again and calls Hold, which
// re-queues the probe at the head while the pool is still at or above the threshold.
type holdState struct {
	mu       sync.Mutex
	queue    []*waiter
	probing  string
	probeAt  time.Time
	expired  map[string]time.Time
	since    map[string]time.Time
	leaders  map[uint64]*leader
	leaderOf map[string]uint64
	started  bool
	kick     chan struct{}
}

const probeTimeout = 2 * time.Second

func newHoldState() *holdState {
	return &holdState{
		expired:  map[string]time.Time{},
		since:    map[string]time.Time{},
		leaders:  map[uint64]*leader{},
		leaderOf: map[string]uint64{},
		kick:     make(chan struct{}, 1),
	}
}

func (p *Plugin) holdEnabled() bool { return p.config.HoldMaxMs > 0 }

// Hold defers a cold request while the pool is at or above shedThreshold, and a cold
// request whose leading tokens match another cold request still in prefill.
func (p *Plugin) Hold(ctx context.Context, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) <-chan struct{} {
	if !p.holdEnabled() || request == nil || len(endpoints) == 0 || !p.sheddable(request) {
		return nil
	}
	s := p.hold
	id := request.RequestID
	s.mu.Lock()
	wasProbe := s.probing == id
	if wasProbe {
		s.probing = ""
	}
	_, expired := s.expired[id]
	delete(s.expired, id)
	if expired {
		delete(s.since, id)
	}
	s.mu.Unlock()
	if expired {
		recordDecision(p.typedName.Name, outcomeReleasedTimeout)
		return nil
	}

	kept := p.decisionEndpoints(ctx, request, endpoints)
	if !p.cold(kept) {
		p.forget(id)
		if wasProbe {
			p.kickNext()
		}
		return nil
	}
	logger := log.FromContext(ctx).V(logutil.DEBUG)

	if key, ok := p.prefixKey(request); ok {
		if ch := p.followLeader(ctx, key, id); ch != nil {
			logger.Info("PrefixCacheAwareAdmitter: holding cold request behind a leader on the same prefix")
			recordDecision(p.typedName.Name, outcomeHeldCoalesced)
			return ch
		}
	}

	saturation := p.poolSaturation(ctx, endpoints)
	p.recordSaturation(saturation)
	s.mu.Lock()
	queued := len(s.queue)
	s.mu.Unlock()
	// A new cold request below the threshold still waits behind earlier held ones.
	if saturation < p.config.ShedThreshold && (wasProbe || queued == 0) {
		p.forget(id)
		if wasProbe {
			recordDecision(p.typedName.Name, outcomeReleasedSaturation)
			p.kickNext()
		}
		return nil
	}
	s.mu.Lock()
	since, ok := s.since[id]
	if !ok {
		since = time.Now()
		s.since[id] = since
	}
	w := &waiter{
		requestID: id,
		ch:        make(chan struct{}),
		deadline:  since.Add(time.Duration(p.config.HoldMaxMs) * time.Millisecond),
		ctxDone:   ctx.Done(),
	}
	if wasProbe {
		s.queue = append([]*waiter{w}, s.queue...)
	} else {
		s.queue = append(s.queue, w)
		recordDecision(p.typedName.Name, outcomeHeldSaturated)
	}
	s.mu.Unlock()
	p.ensureTicker()
	logger.Info("PrefixCacheAwareAdmitter: holding cold request", "saturation", saturation, "threshold", p.config.ShedThreshold)
	return w.ch
}

func (p *Plugin) forget(id string) {
	p.hold.mu.Lock()
	delete(p.hold.since, id)
	p.hold.mu.Unlock()
}

func (p *Plugin) cold(endpoints []fwksched.Endpoint) bool {
	hot, _, subBlock := p.classify(endpoints)
	if hot > 0 || subBlock {
		return false
	}
	if p.config.MinUncachedTokens > 0 {
		if smallest, known := p.smallestUncached(endpoints); known && smallest < p.config.MinUncachedTokens {
			return false
		}
	}
	return true
}

// followLeader returns a channel when another cold request with the same prefix is
// in prefill or finished less than coalesceGraceMs ago, else makes this request the leader.
func (p *Plugin) followLeader(ctx context.Context, key uint64, id string) <-chan struct{} {
	s := p.hold
	now := time.Now()
	grace := time.Duration(p.config.CoalesceGraceMs) * time.Millisecond
	s.mu.Lock()
	defer s.mu.Unlock()
	if l, ok := s.leaders[key]; ok && l.requestID != id {
		if l.finishedAt.IsZero() || now.Before(l.finishedAt.Add(grace)) {
			w := &waiter{
				requestID: id,
				ch:        make(chan struct{}),
				deadline:  now.Add(time.Duration(p.config.HoldMaxMs) * time.Millisecond),
				ctxDone:   ctx.Done(),
			}
			l.followers = append(l.followers, w)
			p.ensureTickerLocked()
			return w.ch
		}
		p.dropLeaderLocked(key, l)
	}
	if _, ok := s.leaders[key]; !ok {
		s.leaders[key] = &leader{requestID: id, started: now}
		s.leaderOf[id] = key
		p.ensureTickerLocked()
	}
	return nil
}

func (p *Plugin) dropLeaderLocked(key uint64, l *leader) {
	for _, w := range l.followers {
		w.release()
	}
	if len(l.followers) > 0 {
		recordDecisions(p.typedName.Name, outcomeReleasedCoalesced, len(l.followers))
	}
	delete(p.hold.leaders, key)
	delete(p.hold.leaderOf, l.requestID)
}

// prefixKey hashes the model, cache salt and the first coalesceTokens prompt tokens.
func (p *Plugin) prefixKey(request *fwksched.InferenceRequest) (uint64, bool) {
	n := p.config.CoalesceTokens
	if n <= 0 || request.Body == nil || request.Body.TokenizedRequest == nil || len(request.Body.TokenizedRequest.Prompts) == 0 {
		return 0, false
	}
	tp := request.Body.TokenizedRequest
	ids := tp.Prompts[0].TokenIDs
	if len(ids) < n {
		return 0, false
	}
	h := fnv.New64a()
	_, _ = h.Write([]byte(request.TargetModel))
	_, _ = h.Write([]byte{0})
	_, _ = h.Write([]byte(tp.CacheSalt))
	_, _ = h.Write([]byte{0})
	var buf [4]byte
	for _, t := range ids[:n] {
		binary.LittleEndian.PutUint32(buf[:], uint32(t))
		_, _ = h.Write(buf[:])
	}
	return h.Sum64(), true
}

// ResponseBody marks a leader's prefill as done when its response ends.
func (p *Plugin) ResponseBody(_ context.Context, request *fwksched.InferenceRequest, response *fwkrh.Response, _ *datalayer.EndpointMetadata) {
	if !p.holdEnabled() || response == nil || !response.EndOfStream || request == nil {
		return
	}
	s := p.hold
	s.mu.Lock()
	if key, ok := s.leaderOf[request.RequestID]; ok {
		if l := s.leaders[key]; l != nil {
			if len(l.followers) == 0 {
				delete(s.leaders, key)
			} else {
				l.finishedAt = time.Now()
			}
		}
		delete(s.leaderOf, request.RequestID)
	}
	s.mu.Unlock()
}

func (p *Plugin) kickNext() {
	select {
	case p.hold.kick <- struct{}{}:
	default:
	}
}

func (p *Plugin) ensureTicker() {
	p.hold.mu.Lock()
	p.ensureTickerLocked()
	p.hold.mu.Unlock()
}

func (p *Plugin) ensureTickerLocked() {
	if p.hold.started {
		return
	}
	p.hold.started = true
	go p.runTicker()
}

func (p *Plugin) runTicker() {
	t := time.NewTicker(time.Duration(p.config.HoldProbeIntervalMs) * time.Millisecond)
	defer t.Stop()
	for {
		select {
		case <-t.C:
		case <-p.hold.kick:
		}
		if !p.tick(time.Now()) {
			return
		}
	}
}

// tick drops waiters whose request ended, releases expired waiters, releases followers
// of finished or stale leaders, and releases the queue head as a probe when no probe
// is out.
func (p *Plugin) tick(now time.Time) (keepRunning bool) {
	s := p.hold
	maxHold := time.Duration(p.config.HoldMaxMs) * time.Millisecond
	grace := time.Duration(p.config.CoalesceGraceMs) * time.Millisecond
	s.mu.Lock()
	defer s.mu.Unlock()

	kept := s.queue[:0]
	for _, w := range s.queue {
		switch {
		case isDone(w.ctxDone):
		case !now.Before(w.deadline):
			s.expired[w.requestID] = now
			w.release()
		default:
			kept = append(kept, w)
		}
	}
	clear(s.queue[len(kept):])
	s.queue = kept

	for key, l := range s.leaders {
		if (!l.finishedAt.IsZero() && !now.Before(l.finishedAt.Add(grace))) || now.Sub(l.started) > maxHold {
			p.dropLeaderLocked(key, l)
			continue
		}
		followers := l.followers[:0]
		for _, w := range l.followers {
			switch {
			case isDone(w.ctxDone):
			case !now.Before(w.deadline):
				w.release()
				recordDecision(p.typedName.Name, outcomeReleasedTimeout)
			default:
				followers = append(followers, w)
			}
		}
		l.followers = followers
	}

	for id, at := range s.expired {
		if now.Sub(at) > maxHold {
			delete(s.expired, id)
		}
	}
	for id, at := range s.since {
		if now.Sub(at) > 2*maxHold {
			delete(s.since, id)
		}
	}

	// A probe whose request ended before it called Hold again never returns.
	if s.probing != "" && now.Sub(s.probeAt) > probeTimeout {
		s.probing = ""
	}
	heldGauge.WithLabelValues(p.typedName.Name).Set(float64(len(s.queue)))
	if s.probing == "" && len(s.queue) > 0 {
		head := s.queue[0]
		s.queue = s.queue[1:]
		s.probing = head.requestID
		s.probeAt = now
		head.release()
	}
	if len(s.queue) == 0 && len(s.leaders) == 0 && s.probing == "" {
		s.started = false
		return false
	}
	return true
}

func isDone(ch <-chan struct{}) bool {
	select {
	case <-ch:
		return true
	default:
		return false
	}
}
