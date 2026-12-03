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

package crossreplica

import (
	"context"
	"errors"
	"time"

	"github.com/go-logr/logr"
	"golang.org/x/time/rate"
	utilruntime "k8s.io/apimachinery/pkg/util/runtime"
	"k8s.io/utils/clock"
	"sigs.k8s.io/controller-runtime/pkg/log"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

const (
	defaultCrossReplicaSyncInterval   = 200 * time.Millisecond
	defaultCrossReplicaPublishTimeout = time.Second
	publishFailureLogInterval         = 30 * time.Second
)

// crossReplicaSource is one kind of local state the publisher shares.
type crossReplicaSource struct {
	spec fwkdl.CrossReplicaSpec
	// ids lists the IDs to publish in the current cycle.
	// For a priority band demand source, this is the list of priority values.
	ids func() []string
	// afterPublish, when set, runs after each cycle that published the whole source, bounded by the publish timeout.
	afterPublish func(ctx context.Context) error
}

// Publisher writes this replica's flow control state to the cross-replica syncer on a
// fixed interval.
type Publisher struct {
	syncer         fwkdl.CrossReplicaSyncer
	sources        []*crossReplicaSource
	interval       time.Duration
	publishTimeout time.Duration
	clock          clock.WithTicker
	failureLog     rate.Sometimes

	view        *peerDemandView
	dispatching *Dispatching
}

// NewPublisher returns a publisher of the queued work per priority band. Values are
// shared only with replicas using the same scope. Non-positive durations fall back to their defaults.
func NewPublisher(
	syncer fwkdl.CrossReplicaSyncer,
	registry bandOccupancy,
	scope string,
	interval, publishTimeout time.Duration,
	clk clock.WithTicker,
) *Publisher {
	dispatching := NewDispatching()
	source := newPriorityBandDemandSource(registry, scope, dispatching)
	p := newPublisher(syncer, []*crossReplicaSource{source}, interval, publishTimeout, clk)
	p.dispatching = dispatching
	p.view = newPeerDemandView(syncer, source, registry, scope, p.interval, clk)
	source.afterPublish = p.view.refresh
	return p
}

// Dispatching returns the counter of dispatched requests not yet on an endpoint, published with each band.
func (p *Publisher) Dispatching() *Dispatching {
	return p.dispatching
}

// PeerDemand returns a view of the requests queued per priority band on peer replicas, refreshed after each
// publish.
func (p *Publisher) PeerDemand() flowcontrol.PeerDemand {
	return p.view
}

func newPublisher(
	syncer fwkdl.CrossReplicaSyncer,
	sources []*crossReplicaSource,
	interval, publishTimeout time.Duration,
	clk clock.WithTicker,
) *Publisher {
	if interval <= 0 {
		interval = defaultCrossReplicaSyncInterval
	}
	if publishTimeout <= 0 {
		publishTimeout = defaultCrossReplicaPublishTimeout
	}
	for _, src := range sources {
		metrics.InitCrossReplicaPublishMetrics(string(src.spec.StateKey))
	}
	return &Publisher{
		syncer:         syncer,
		sources:        sources,
		interval:       interval,
		publishTimeout: publishTimeout,
		clock:          clk,
		failureLog:     rate.Sometimes{Interval: publishFailureLogInterval},
	}
}

// Run publishes every interval until ctx ends. Published values are never deleted: they expire after
// the syncer's state TTL once this replica stops writing them, and the registry removes a band only
// when it is idle, so its last published value is zero.
func (p *Publisher) Run(ctx context.Context) {
	logger := log.FromContext(ctx).WithName("cross-replica-publisher")
	defer utilruntime.HandleCrashWithLogger(logger)
	ctx = log.IntoContext(ctx, logger)

	ticker := p.clock.NewTicker(p.interval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C():
			p.publishAll(ctx)
		}
	}
}

func (p *Publisher) publishAll(ctx context.Context) {
	logger := log.FromContext(ctx)
	for _, src := range p.sources {
		if !p.publish(ctx, logger, src) || src.afterPublish == nil {
			continue
		}
		readCtx, cancel := context.WithTimeout(ctx, p.publishTimeout)
		err := src.afterPublish(readCtx)
		cancel()
		if err != nil {
			p.failureLog.Do(func() {
				logger.Error(err, "cross-replica read after publish failed", "key", src.spec.StateKey)
			})
		}
	}
}

// publish writes every ID of the source and reports whether all of them were written. A syncer can answer reads
// from a local cache while its writes fail, so a failed cycle is no evidence that what it reads is current.
func (p *Publisher) publish(ctx context.Context, logger logr.Logger, src *crossReplicaSource) bool {
	ids := src.ids()
	if len(ids) == 0 {
		return true
	}
	var errored, timedOut int
	fail := func(err error, deadlineExpired bool, id string) {
		if deadlineExpired || metrics.IsCrossReplicaPublishTimeout(err) {
			timedOut++
		} else {
			errored++
		}
		p.logFailure(logger, err, src.spec.StateKey, id)
	}
	if batch, ok := p.syncer.(fwkdl.CrossReplicaBatchSyncer); ok {
		for id, err := range batch.SetBatch(ctx, src.spec, ids, p.publishTimeout) {
			fail(err, false, id)
		}
	} else {
		for _, id := range ids {
			setCtx, cancel := context.WithTimeout(ctx, p.publishTimeout)
			err := p.syncer.Set(setCtx, src.spec, id)
			deadlineExpired := errors.Is(setCtx.Err(), context.DeadlineExceeded)
			cancel()
			if err != nil {
				fail(err, deadlineExpired, id)
			}
		}
	}
	// A cycle cut short by shutdown says nothing about the syncer.
	if ctx.Err() != nil {
		return false
	}
	metrics.RecordCrossReplicaCycleOutcome(string(src.spec.StateKey),
		len(ids)-errored-timedOut, errored, timedOut, p.clock.Now())
	return errored+timedOut == 0
}

func (p *Publisher) logFailure(logger logr.Logger, err error, key fwkdl.StateKey, id string) {
	p.failureLog.Do(func() {
		logger.Error(err, "cross-replica publish failed", "key", key, "id", id)
	})
}
