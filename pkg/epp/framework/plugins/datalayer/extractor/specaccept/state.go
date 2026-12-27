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

package specaccept

import (
	"math"
	"sync"
	"sync/atomic"
	"time"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
)

type windowPhase uint8

const (
	phaseCold windowPhase = iota
	phaseFreshWindow
	phaseExpired
)

var phaseNames = [...]string{phaseCold: "cold", phaseFreshWindow: "fresh_window", phaseExpired: "expired"}

func (p windowPhase) String() string { return phaseNames[p] }

type stateTransition uint8

const (
	transitionNoop stateTransition = iota
	transitionBaseline
	transitionPooled
	transitionWindowUpdated
	transitionReset
	transitionOutOfOrder
)

var transitionNames = [...]string{
	transitionNoop: "noop", transitionBaseline: "baseline", transitionPooled: "pooled",
	transitionWindowUpdated: "window_updated", transitionReset: "reset", transitionOutOfOrder: "out_of_order",
}

func (t stateTransition) String() string { return transitionNames[t] }

type ownerID struct {
	ptr       *fwkdl.Attributes
	customGen uint64
}

func (o ownerID) valid() bool { return o.ptr != nil || o.customGen != 0 }

type genToken struct{ gen uint64 }

func (t genToken) Clone() fwkdl.Cloneable { return t }

type metaIdentity struct {
	address, port, metricsHost string
	rankFilterActive           bool
	rankIndex                  int
}

type publishedRate struct {
	value   float64
	refTime time.Time
}

type endpointState struct {
	// Identity fields are immutable once created and checked under Extractor.mu.
	owner ownerID
	meta  metaIdentity

	// mu guards retired and write-side counter tracking. Never acquire Extractor.mu while holding mu.
	mu                                  sync.Mutex
	retired, initialized                bool
	prevAccepted, prevDraft             float64
	pendingAccepted, pendingDraft, ewma float64
	phase                               windowPhase
	lastWindowUpdate, lastDraftProgress time.Time
	lastSeen                            time.Time
	attrBound                           atomic.Bool
	lastSeenUnixNano                    atomic.Int64
	lastScrapeUnixNano                  atomic.Int64
	published                           atomic.Pointer[publishedRate]
}

// read returns the live acceptance rate or nil when unset, expired, or clocked backwards.
func (s *endpointState) read(now func() time.Time, staleAfter time.Duration) fwkdl.Cloneable {
	pub := s.published.Load()
	if pub == nil {
		return nil
	}
	if elapsed := now().Sub(pub.refTime); elapsed < 0 || elapsed > staleAfter {
		return nil
	}
	return attrmetrics.ScalarMetricValue(pub.value)
}

func (s *endpointState) observe(now time.Time, accepted, draft float64, cfg config) stateTransition {
	if !s.initialized {
		s.initialized, s.prevAccepted, s.prevDraft = true, accepted, draft
		s.lastDraftProgress, s.lastSeen, s.phase = now, now, phaseCold
		s.publishCold(now, accepted, draft, cfg)
		return transitionBaseline
	}
	if !s.lastSeen.IsZero() && now.Before(s.lastSeen) {
		return transitionOutOfOrder
	}
	s.lastSeen = now
	dDraft, dAcc := draft-s.prevDraft, accepted-s.prevAccepted
	s.prevAccepted, s.prevDraft = accepted, draft
	if dDraft < 0 || dAcc < 0 { // Reset clears pending deltas and pre-restart EWMA.
		s.pendingAccepted, s.pendingDraft, s.ewma = 0, 0, 0
		s.lastWindowUpdate, s.lastDraftProgress, s.phase = time.Time{}, now, phaseCold
		s.publishCold(now, accepted, draft, cfg)
		return transitionReset
	}
	progressStale := now.Sub(s.lastDraftProgress) > cfg.staleAfter
	if (s.phase == phaseFreshWindow && now.Sub(s.lastWindowUpdate) > cfg.staleAfter) || (s.phase == phaseCold && progressStale) {
		s.phase, s.ewma, s.pendingAccepted, s.pendingDraft = phaseExpired, 0, 0, 0
		s.published.Store(nil)
	} else if (s.pendingDraft > 0 || s.pendingAccepted > 0) && progressStale {
		s.pendingAccepted, s.pendingDraft = 0, 0
	}
	if dDraft == 0 {
		if dAcc > 0 && !progressStale { // Non-atomic scrape skew; never advance lastDraftProgress.
			s.pendingAccepted += dAcc
		}
		return transitionNoop
	}
	s.pendingDraft, s.pendingAccepted, s.lastDraftProgress = s.pendingDraft+dDraft, s.pendingAccepted+dAcc, now
	if s.pendingDraft >= cfg.minDraftTokensPerUpdate {
		sample := clamp01(s.pendingAccepted / s.pendingDraft)
		if s.phase != phaseFreshWindow {
			s.ewma = sample
		} else {
			s.ewma = cfg.ewmaAlpha*sample + (1.0-cfg.ewmaAlpha)*s.ewma
		}
		s.pendingAccepted, s.pendingDraft, s.lastWindowUpdate, s.phase = 0, 0, now, phaseFreshWindow
		s.published.Store(&publishedRate{value: s.ewma, refTime: now})
		return transitionWindowUpdated
	}
	if s.phase == phaseCold {
		s.publishCold(now, accepted, draft, cfg)
	}
	return transitionPooled
}

func (s *endpointState) publishCold(now time.Time, accepted, draft float64, cfg config) {
	if draft >= cfg.minSinceBootDrafts && draft > 0 {
		s.published.Store(&publishedRate{value: clamp01(accepted / draft), refTime: now})
		return
	}
	s.published.Store(nil)
}

func clamp01(v float64) float64 {
	if math.IsNaN(v) || v < 0 {
		return 0
	}
	return min(v, 1)
}
