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
	"strconv"
	"sync"
	"time"

	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkfc "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

var (
	_ fwkrh.Requeuer              = &Plugin{}
	_ fwkfc.DispatchGate          = &Plugin{}
	_ fwkrh.ResponseBodyProcessor = &Plugin{}
)

// heldFlowSuffix names the sibling flow a request held at saturation waits in, so it does not
// block the requests behind it in its tenant's flow. A follower waits in a flow of its own prefix,
// so a follower whose leader is done does not queue behind requests held at saturation.
const (
	heldFlowSuffix      = "/cold-held"
	coalescedFlowSuffix = "/cold-coalesced/"
)

// held is a request waiting in flow control. A follower waits for its leader's prefill; the
// others wait for the pool to drop below shedThreshold.
type held struct {
	deadline  time.Time
	follower  bool
	leaderKey uint64
}

// leader is the first cold request seen for a prefix. Followers with the same prefix wait until
// its first response chunk, then compute against the cached prefix.
type leader struct {
	requestID  string
	started    time.Time
	finishedAt time.Time
}

type holdState struct {
	mu       sync.Mutex
	held     map[string]*held
	leaders  map[uint64]*leader
	leaderOf map[string]uint64
	// saturation is the detector reading of the latest cold request.
	saturation float64
}

func newHoldState() *holdState {
	return &holdState{
		held:     map[string]*held{},
		leaders:  map[uint64]*leader{},
		leaderOf: map[string]uint64{},
	}
}

func (p *Plugin) holdEnabled() bool { return p.config.HoldMaxMs > 0 }

func (p *Plugin) holdMax() time.Duration { return time.Duration(p.config.HoldMaxMs) * time.Millisecond }

func (p *Plugin) grace() time.Duration {
	return time.Duration(p.config.CoalesceGraceMs) * time.Millisecond
}

// Requeue sends a cold sheddable request back to flow control while the pool is at or above
// shedThreshold, and a cold request whose leading tokens match a cold request still in prefill.
// A request held for holdMaxMs continues.
func (p *Plugin) Requeue(ctx context.Context, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) bool {
	if !p.holdEnabled() || request == nil {
		return false
	}
	id := request.RequestID
	if len(endpoints) == 0 || !p.sheddable(request) {
		p.release(id, "")
		return false
	}
	now := time.Now()
	s := p.hold
	s.mu.Lock()
	h := s.held[id]
	s.mu.Unlock()
	if h != nil && !now.Before(h.deadline) {
		p.release(id, outcomeReleasedTimeout)
		return false
	}
	if !p.cold(p.decisionEndpoints(ctx, request, endpoints)) {
		p.release(id, "")
		return false
	}
	deadline := now.Add(p.holdMax())
	if h != nil {
		deadline = h.deadline
	}
	logger := log.FromContext(ctx).V(logutil.DEBUG)

	if key, ok := p.prefixKey(request); ok {
		s.mu.Lock()
		p.sweepLeadersLocked(now)
		l := s.leaders[key]
		if l != nil && l.requestID != id && (l.finishedAt.IsZero() || now.Before(l.finishedAt.Add(p.grace()))) {
			s.held[id] = &held{deadline: deadline, follower: true, leaderKey: key}
			p.setHeldGaugeLocked()
			s.mu.Unlock()
			if h == nil || !h.follower {
				recordDecision(p.typedName.Name, outcomeHeldCoalesced)
			}
			logger.Info("PrefixCacheAwareAdmitter: requeueing cold request behind a leader on the same prefix")
			return true
		}
		if l == nil {
			s.leaders[key] = &leader{requestID: id, started: now}
			s.leaderOf[id] = key
		}
		s.mu.Unlock()
	}

	saturation := p.poolSaturation(ctx, endpoints)
	p.recordSaturation(saturation)
	s.mu.Lock()
	s.saturation = saturation
	s.mu.Unlock()
	if saturation < p.config.ShedThreshold {
		p.release(id, "")
		return false
	}
	s.mu.Lock()
	s.held[id] = &held{deadline: deadline}
	p.setHeldGaugeLocked()
	s.mu.Unlock()
	if h == nil || h.follower {
		recordDecision(p.typedName.Name, outcomeHeldSaturated)
	}
	logger.Info("PrefixCacheAwareAdmitter: requeueing cold request at saturation", "saturation", saturation)
	return true
}

// Done forgets a request the director is finished with.
func (p *Plugin) Done(requestID string) {
	s := p.hold
	s.mu.Lock()
	delete(s.held, requestID)
	p.setHeldGaugeLocked()
	s.mu.Unlock()
}

// release forgets a held request that continues. outcome overrides the recorded release reason.
func (p *Plugin) release(id, outcome string) {
	s := p.hold
	s.mu.Lock()
	h := s.held[id]
	delete(s.held, id)
	p.setHeldGaugeLocked()
	s.mu.Unlock()
	if h == nil {
		return
	}
	if outcome == "" {
		outcome = outcomeReleasedSaturation
		if h.follower {
			outcome = outcomeReleasedCoalesced
		}
	}
	recordDecision(p.typedName.Name, outcome)
}

// Allow keeps a held request in the queue until its leader's prefill is done, or, for a request
// held at saturation, until saturation drops below shedThreshold. Saturation is the lower of flow
// control's and this admitter's latest detector reading: the hold uses the admitter's detector,
// and flow control's reading keeps a stale one from holding requests after the load is gone.
// Every held request may leave at holdMaxMs. Other requests are not gated.
func (p *Plugin) Allow(_ context.Context, item fwkfc.QueueItemAccessor, saturation float64) bool {
	if item == nil || item.OriginalRequest() == nil {
		return true
	}
	request := item.OriginalRequest().InferenceRequest()
	if request == nil {
		return true
	}
	now := time.Now()
	s := p.hold
	s.mu.Lock()
	defer s.mu.Unlock()
	h := s.held[request.RequestID]
	if h == nil || !now.Before(h.deadline) {
		return true
	}
	if !h.follower {
		return min(saturation, s.saturation) < p.config.ShedThreshold
	}
	l := s.leaders[h.leaderKey]
	return l == nil || (!l.finishedAt.IsZero() && !now.Before(l.finishedAt.Add(p.grace()))) ||
		now.Sub(l.started) > p.holdMax()
}

// RewriteFlowID queues a held request in a sibling of its tenant's flow.
func (p *Plugin) RewriteFlowID(base string, request *fwksched.InferenceRequest) string {
	if request == nil {
		return base
	}
	s := p.hold
	s.mu.Lock()
	h := s.held[request.RequestID]
	s.mu.Unlock()
	switch {
	case h == nil:
		return base
	case h.follower:
		return base + coalescedFlowSuffix + strconv.FormatUint(h.leaderKey, 16)
	default:
		return base + heldFlowSuffix
	}
}

// cold reports whether no endpoint holds enough of the prompt and the request adds at least
// minUncachedTokens everywhere.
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

// sweepLeadersLocked drops leaders whose grace has passed and leaders that never answered within
// holdMaxMs.
func (p *Plugin) sweepLeadersLocked(now time.Time) {
	s := p.hold
	for key, l := range s.leaders {
		if (!l.finishedAt.IsZero() && !now.Before(l.finishedAt.Add(p.grace()))) || now.Sub(l.started) > p.holdMax() {
			delete(s.leaders, key)
			delete(s.leaderOf, l.requestID)
		}
	}
}

func (p *Plugin) setHeldGaugeLocked() {
	heldGauge.WithLabelValues(p.typedName.Name).Set(float64(len(p.hold.held)))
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
		binary.LittleEndian.PutUint32(buf[:], t)
		_, _ = h.Write(buf[:])
	}
	return h.Sum64(), true
}

// ResponseBody marks a leader's prefill as done on its first response chunk.
func (p *Plugin) ResponseBody(_ context.Context, request *fwksched.InferenceRequest, response *fwkrh.Response, _ *datalayer.EndpointMetadata) {
	if !p.holdEnabled() || response == nil || request == nil {
		return
	}
	s := p.hold
	s.mu.Lock()
	if key, ok := s.leaderOf[request.RequestID]; ok {
		if l := s.leaders[key]; l != nil && l.requestID == request.RequestID {
			l.finishedAt = time.Now()
		}
		delete(s.leaderOf, request.RequestID)
	}
	s.mu.Unlock()
}
