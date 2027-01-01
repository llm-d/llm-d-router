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

// Package feed drives the residency index: a poller of the coordinator
// directory. It runs until its context ends.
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
	Instances(ctx context.Context) ([]coord.Instance, error)
}

// UsageSource is the optional part of the coordinator read API that tells
// which backends each server has.
type UsageSource interface {
	Usage(ctx context.Context) ([]coord.InstanceUsage, error)
}

// Poller loads GET /directory/keys and GET /instances into the index at a
// fixed interval. Each load replaces the placements of the index.
type Poller struct {
	src      Source
	ix       *index.Index
	interval time.Duration
	log      logr.Logger
	now      func() time.Time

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

// LoadOnce fetches the registry and the directory once.
func (p *Poller) LoadOnce(ctx context.Context) error {
	in, err := p.src.Instances(ctx)
	if err != nil {
		p.failures.Add(1)
		return err
	}
	snap, err := p.src.Keys(ctx)
	if err != nil {
		p.failures.Add(1)
		return err
	}
	p.ix.SetInstances(in)
	p.ix.ApplySnapshot(snap.Keys)
	// The usage data tells which servers read each shared backend. Without
	// it the index keeps the data of the last answer.
	if us, ok := p.src.(UsageSource); ok {
		if usage, err := us.Usage(ctx); err == nil {
			p.ix.SetUsage(usage)
		}
	}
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
// caller that already took the first snapshot). interval <= 0: returns.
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
			if err := p.LoadOnce(ctx); err != nil {
				p.log.V(logging.DEBUG).Info("coordinator snapshot failed", "err", err.Error())
			}
		}
	}
}

// Loads returns the number of successful loads.
func (p *Poller) Loads() int64 { return p.loads.Load() }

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
