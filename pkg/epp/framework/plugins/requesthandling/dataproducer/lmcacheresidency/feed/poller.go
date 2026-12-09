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

// Package feed drives the residency index: a Kafka consumer of the
// cache-event topic and a poller of the coordinator directory. Both run
// until their context ends.
package feed

import (
	"context"
	"sync/atomic"
	"time"

	"github.com/go-logr/logr"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/lmcacheresidency/coord"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/lmcacheresidency/index"
)

// Source is the coordinator read API the poller needs.
type Source interface {
	Keys(ctx context.Context) (*coord.KeysSnapshot, error)
	KeyCount(ctx context.Context) (int, error)
	Instances(ctx context.Context) ([]coord.Instance, error)
}

// The reasons for a full read of the directory in on-demand mode.
const (
	ReasonNoSnapshot = "no_snapshot" // no read was successful yet
	ReasonTimer      = "timer"       // the last read is older than the maximum age
	ReasonGap        = "gap"         // a server has the incomplete mark
	ReasonKeyCount   = "key_count"   // the key counts of the directory and the index are different
)

var reasons = []string{ReasonNoSnapshot, ReasonTimer, ReasonGap, ReasonKeyCount}

// Poller loads GET /directory/keys and GET /instances into the index at a
// fixed interval. The first successful load is the snapshot a new EPP
// replica takes before it reads the stream. With no stream, the loads at
// each interval are the whole feed.
//
// In on-demand mode (SetOnDemand, for an EPP that reads the stream) each
// interval is a check, and the full read is done only for a reason: no
// snapshot yet, a sequence gap, a key count of the directory that is
// different from the key count of the index, or a last read that is older
// than the maximum age. The key count is different after a coordinator
// restart, and after events that were lost without a gap.
type Poller struct {
	src      Source
	ix       *index.Index
	interval time.Duration
	log      logr.Logger
	now      func() time.Time

	onDemand  bool
	maxAge    time.Duration
	tolerance float64

	resyncs       [4]atomic.Int64 // full reads in on-demand mode, by reason
	skipped       atomic.Int64    // checks that found no reason
	checkFailures atomic.Int64    // checks whose key count read failed

	loads    atomic.Int64
	failures atomic.Int64
	lastOK   atomic.Int64 // unix nanos of the last successful load

	// OnLoad, when set, runs after every successful load (in the poller's
	// goroutine).
	OnLoad func()
}

// NewPoller returns a poller; interval <= 0 means load once.
func NewPoller(src Source, ix *index.Index, interval time.Duration, log logr.Logger) *Poller {
	return &Poller{src: src, ix: ix, interval: interval, log: log, now: time.Now}
}

// SetOnDemand puts the poller in on-demand mode. maxAge is the age of the
// last read at which a full read is done without another reason (0: no
// limit). tolerance is the part of the key count (0 to 1) by which the
// directory and the index can be different without a full read: the stream
// and the directory are not updated at the same instant, so a small
// difference is normal while keys are stored and deleted. Call it before
// Run or Tick.
func (p *Poller) SetOnDemand(maxAge time.Duration, tolerance float64) {
	p.onDemand, p.maxAge, p.tolerance = true, maxAge, tolerance
}

// Check returns the reason for a full read now, or "" when there is none.
// It reads the key count of the directory only when no other reason holds.
func (p *Poller) Check(ctx context.Context) (string, error) {
	if p.loads.Load() == 0 {
		return ReasonNoSnapshot, nil
	}
	if p.maxAge > 0 && p.now().Sub(p.LastOK()) >= p.maxAge {
		return ReasonTimer, nil
	}
	if p.ix.AnyIncomplete() {
		return ReasonGap, nil
	}
	want, err := p.src.KeyCount(ctx)
	if err != nil {
		return "", err
	}
	have := p.ix.Stats().Keys
	diff, most := want-have, want
	if diff < 0 {
		diff = -diff
	}
	if have > most {
		most = have
	}
	if float64(diff) > p.tolerance*float64(most) {
		return ReasonKeyCount, nil
	}
	return "", nil
}

// CheckAndLoad does one on-demand step: a check, then a full read if the
// check gives a reason. It returns the reason ("" when the read was not
// necessary).
func (p *Poller) CheckAndLoad(ctx context.Context) (string, error) {
	reason, err := p.Check(ctx)
	if err != nil {
		p.checkFailures.Add(1)
		return "", err
	}
	if reason == "" {
		p.skipped.Add(1)
		return "", nil
	}
	for i, r := range reasons {
		if r == reason {
			p.resyncs[i].Add(1)
		}
	}
	return reason, p.LoadOnce(ctx)
}

// LoadOnce fetches the registry and the directory once.
func (p *Poller) LoadOnce(ctx context.Context) error {
	// From the read time the index keeps the batches of the stream, and it
	// applies them again on top of the snapshot. The read time also lets the
	// index keep the incomplete mark of a server whose sequence gap came
	// after this read started.
	readAt := p.ix.BeginSnapshot()
	in, err := p.src.Instances(ctx)
	if err != nil {
		p.ix.AbortSnapshot()
		p.failures.Add(1)
		return err
	}
	snap, err := p.src.Keys(ctx)
	if err != nil {
		p.ix.AbortSnapshot()
		p.failures.Add(1)
		return err
	}
	p.ix.SetInstances(in)
	p.ix.ApplySnapshotAt(snap.Keys, readAt)
	p.loads.Add(1)
	p.lastOK.Store(p.now().UnixNano())
	if p.OnLoad != nil {
		p.OnLoad()
	}
	return nil
}

// Run loads once, then every interval, until ctx ends. Failures are logged
// and counted; the index keeps the last good snapshot.
func (p *Poller) Run(ctx context.Context) {
	if err := p.LoadOnce(ctx); err != nil {
		p.log.Error(err, "initial coordinator snapshot failed")
	}
	p.Tick(ctx)
}

// Tick loads every interval until ctx ends, without an initial load (for a
// caller that already took the first snapshot). In on-demand mode each
// interval is a CheckAndLoad. interval <= 0: returns.
func (p *Poller) Tick(ctx context.Context) {
	if p.interval <= 0 {
		return
	}
	t := time.NewTicker(p.interval)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
			if p.onDemand {
				reason, err := p.CheckAndLoad(ctx)
				if err != nil {
					p.log.V(logging.DEBUG).Info("coordinator check or snapshot failed", "reason", reason, "err", err.Error())
				} else if reason != "" {
					p.log.V(logging.DEBUG).Info("coordinator snapshot read", "reason", reason)
				}
				continue
			}
			if err := p.LoadOnce(ctx); err != nil {
				p.log.V(logging.DEBUG).Info("coordinator snapshot failed", "err", err.Error())
			}
		}
	}
}

// Loads returns the number of successful loads.
func (p *Poller) Loads() int64 { return p.loads.Load() }

// OnDemand is true in on-demand mode.
func (p *Poller) OnDemand() bool { return p.onDemand }

// Resyncs returns the full reads of the on-demand mode, by reason.
func (p *Poller) Resyncs() map[string]int64 {
	out := make(map[string]int64, len(reasons))
	for i, r := range reasons {
		out[r] = p.resyncs[i].Load()
	}
	return out
}

// Skipped returns the checks of the on-demand mode that found no reason.
func (p *Poller) Skipped() int64 { return p.skipped.Load() }

// CheckFailures returns the checks whose read of the key count failed.
func (p *Poller) CheckFailures() int64 { return p.checkFailures.Load() }

// Failures returns the number of failed loads.
func (p *Poller) Failures() int64 { return p.failures.Load() }

// LastOK returns the time of the last successful load (zero if none).
func (p *Poller) LastOK() time.Time {
	n := p.lastOK.Load()
	if n == 0 {
		return time.Time{}
	}
	return time.Unix(0, n)
}
