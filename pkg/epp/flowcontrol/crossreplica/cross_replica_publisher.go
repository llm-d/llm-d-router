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
	"strconv"
	"time"

	"github.com/go-logr/logr"
	"golang.org/x/time/rate"
	utilruntime "k8s.io/apimachinery/pkg/util/runtime"
	"k8s.io/utils/clock"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/types"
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

	registry    bandOccupancy
	view        *peerDemandView
	dispatching *Dispatching
	// exporter exports the state summed over the replicas; nil in tests of the sources alone.
	exporter *replicasExporter
}

// NewPublisher returns a publisher of the queued work per priority band, and of a snapshot of every
// band with its queued requests and recent wait, which it also exports summed over the replicas as
// the llm_d_epp_flow_control_replicas_* gauges labeled with poolName. Values are shared only with
// replicas using the same scope. Non-positive durations fall back to their defaults.
func NewPublisher(
	syncer fwkdl.CrossReplicaSyncer,
	registry bandOccupancy,
	scope, poolName string,
	interval, publishTimeout time.Duration,
	clk clock.WithTicker,
) *Publisher {
	dispatching := NewDispatching()
	demand := newPriorityBandDemandSource(registry, scope, dispatching)
	snapshot := newPriorityBandSnapshotSource(registry, scope, recentWaitTotals, clk.Now)
	p := newPublisher(syncer, []*crossReplicaSource{demand, snapshot}, interval, publishTimeout, clk)
	p.registry = registry
	p.dispatching = dispatching
	p.view = newPeerDemandView(syncer, demand, registry, scope, p.interval, clk)
	demand.afterPublish = p.view.refresh
	p.exporter = &replicasExporter{syncer: syncer, snapshot: snapshot.spec, poolName: poolName,
		record: metrics.RecordFlowControlReplicas, remove: metrics.DeleteFlowControlReplicas}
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

// DeploymentDemand returns a view of the requests waiting in the EPP deployment that publishes band demand under
// scope, refreshed on each publish cycle. It covers the priority bands of this replica's registry. It must be called
// before Run, and scope must not be the publisher's own.
func (p *Publisher) DeploymentDemand(scope string) flowcontrol.DeploymentDemand {
	source := newPriorityBandDemandSource(p.registry, scope, nil)
	// This replica only reads the key. With this ownership and no value of its own, a syncer keeps the values of the
	// deployment's replicas, publishes nothing, and does not count this replica as one of them.
	source.spec.Ownership = fwkdl.OwnershipSingleOwner
	source.spec.Read = func(string) fwkdl.Cloneable { return nil }
	view := newPeerDemandView(p.syncer, source, p.registry, scope, p.interval, p.clock)
	source.afterPublish = view.refresh
	p.sources = append(p.sources, source)
	metrics.InitCrossReplicaPublishMetrics(string(source.spec.StateKey))
	return view
}

// recentWaitTotals reads this process's waits of the requests dispatched and of the requests that
// left the queue without a dispatch after waiting: their TTL expired, or the client gave up first (a
// long TTL). They are accumulated as they are recorded. A band that dispatches a few requests fast
// while most leave that way still shows a long wait. last is the last dispatch only: an expiry or a
// cancellation is not progress.
func recentWaitTotals() map[int]waitTotals {
	totals := map[int]waitTotals{}
	for priority, t := range metrics.FlowControlWaitTotalsByPriority(types.QueueOutcomeDispatched.String()) {
		totals[priority] = waitTotals{sum: t.Sum, count: t.Count, last: t.Last}
	}
	for _, outcome := range []types.QueueOutcome{types.QueueOutcomeEvictedTTL, types.QueueOutcomeEvictedContextCancelled} {
		for priority, t := range metrics.FlowControlWaitTotalsByPriority(outcome.String()) {
			w := totals[priority]
			w.sum += t.Sum
			w.count += t.Count
			totals[priority] = w
		}
	}
	return totals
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
	if p.exporter != nil {
		p.exporter.export(ctx, logger, p)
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

// replicasExporter sets the replicas gauges from the syncer's aggregate of every replica's snapshot.
type replicasExporter struct {
	syncer   fwkdl.CrossReplicaSyncer
	snapshot fwkdl.CrossReplicaSpec
	poolName string
	record   func(priority, inferencePool string, held, recentWait, lastDispatch float64)
	remove   func(priority, inferencePool string)
	// exported are the priorities of the gauges set last cycle.
	exported map[string]bool
}

func (e *replicasExporter) export(ctx context.Context, logger logr.Logger, p *Publisher) {
	snapshot, err := get[*bandSnapshot](ctx, e.syncer, e.snapshot, snapshotID, p.publishTimeout)
	if err != nil {
		// A failed read says nothing about the bands: keep their gauges.
		p.logFailure(logger, err, e.snapshot.StateKey, snapshotID)
		return
	}
	current := map[string]bool{}
	for _, band := range snapshot.Bands {
		recentWait := 0.0
		if band.WaitCount > 0 {
			recentWait = band.WaitSum / float64(band.WaitCount)
		}
		id := strconv.Itoa(band.Priority)
		e.record(id, e.poolName, float64(band.Requests), recentWait, band.LastDispatch)
		current[id] = true
	}
	for id := range e.exported {
		if !current[id] {
			e.remove(id, e.poolName)
		}
	}
	e.exported = current
}

// get reads the aggregate of every replica's value for id, or this replica's value alone when the
// syncer has none.
func get[T fwkdl.Cloneable](ctx context.Context, syncer fwkdl.CrossReplicaSyncer, spec fwkdl.CrossReplicaSpec,
	id string, timeout time.Duration) (T, error) {
	getCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	value, ok, err := syncer.Get(getCtx, spec, id)
	if err != nil {
		var zero T
		return zero, err
	}
	if typed, isT := value.(T); ok && isT {
		return typed, nil
	}
	return spec.Read(id).(T), nil
}
