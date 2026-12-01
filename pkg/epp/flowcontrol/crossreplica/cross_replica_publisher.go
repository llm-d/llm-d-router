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
	// exporter exports the state summed over the replicas; nil in tests of the sources alone.
	exporter *replicasExporter
}

// NewPublisher returns a publisher of the queued work and recent wait per priority band, which
// also exports both summed over the replicas as the llm_d_epp_flow_control_replicas_* gauges.
// Values are shared only with replicas using the same scope. Non-positive durations fall back to
// their defaults.
func NewPublisher(
	syncer fwkdl.CrossReplicaSyncer,
	registry bandOccupancy,
	scope string,
	interval, publishTimeout time.Duration,
	clk clock.WithTicker,
) *Publisher {
	demand := newPriorityBandDemandSource(registry, scope)
	wait := newPriorityBandWaitSource(registry, scope, dispatchedWaitTotals, clk.Now)
	bands := newPriorityBandListSource(registry, scope)
	p := newPublisher(syncer, []*crossReplicaSource{demand, wait, bands}, interval, publishTimeout, clk)
	p.exporter = &replicasExporter{syncer: syncer, registry: registry, demand: demand.spec, wait: wait.spec, bands: bands.spec,
		scope: scope, record: metrics.RecordFlowControlReplicas, remove: metrics.DeleteFlowControlReplicas}
	return p
}

// dispatchedWaitTotals reads this process's dispatched waits, accumulated as they are recorded.
func dispatchedWaitTotals() map[int]waitTotals {
	totals := map[int]waitTotals{}
	for priority, t := range metrics.FlowControlWaitTotalsByPriority(types.QueueOutcomeDispatched.String()) {
		totals[priority] = waitTotals{sum: t.Sum, count: t.Count, last: t.Last}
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
		p.publish(ctx, logger, src)
	}
	if p.exporter != nil {
		p.exporter.export(ctx, logger, p)
	}
}

func (p *Publisher) publish(ctx context.Context, logger logr.Logger, src *crossReplicaSource) {
	ids := src.ids()
	if len(ids) == 0 {
		return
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
		return
	}
	metrics.RecordCrossReplicaCycleOutcome(string(src.spec.StateKey),
		len(ids)-errored-timedOut, errored, timedOut, p.clock.Now())
}

func (p *Publisher) logFailure(logger logr.Logger, err error, key fwkdl.StateKey, id string) {
	p.failureLog.Do(func() {
		logger.Error(err, "cross-replica publish failed", "key", key, "id", id)
	})
}

// replicasExporter sets the replicas gauges from the syncer's aggregate of every replica's values.
type replicasExporter struct {
	syncer       fwkdl.CrossReplicaSyncer
	registry     bandOccupancy
	demand, wait fwkdl.CrossReplicaSpec
	// bands is the band list of every replica; nil Aggregate when not shared.
	bands  fwkdl.CrossReplicaSpec
	scope  string
	record func(priority, scope string, held, recentWait, lastDispatch float64)
	remove func(priority, scope string)
	// exported are the priorities of the gauges set last cycle.
	exported map[string]bool
}

func (e *replicasExporter) export(ctx context.Context, logger logr.Logger, p *Publisher) {
	current := map[string]bool{}
	for id := range e.priorities(ctx, logger, p) {
		demand, err := get[*bandDemand](ctx, e.syncer, e.demand, id, p.publishTimeout)
		if err != nil {
			p.logFailure(logger, err, e.demand.StateKey, id)
			// A failed read says nothing about the band: keep its gauges.
			if e.exported[id] {
				current[id] = true
			}
			continue
		}
		wait, err := get[*bandWait](ctx, e.syncer, e.wait, id, p.publishTimeout)
		if err != nil {
			p.logFailure(logger, err, e.wait.StateKey, id)
			if e.exported[id] {
				current[id] = true
			}
			continue
		}
		recentWait := 0.0
		if wait.Count > 0 {
			recentWait = wait.Sum / float64(wait.Count)
		}
		e.record(id, e.scope, float64(demand.Requests), recentWait, wait.LastDispatch)
		current[id] = true
	}
	for id := range e.exported {
		if !current[id] {
			e.remove(id, e.scope)
		}
	}
	e.exported = current
}

// priorities are the bands of this replica and of its peers. When the peers' list cannot be read,
// the bands exported last cycle stand in for it.
func (e *replicasExporter) priorities(ctx context.Context, logger logr.Logger, p *Publisher) map[string]bool {
	ids := map[string]bool{}
	for _, priority := range e.registry.AllOrderedPriorityLevels() {
		ids[strconv.Itoa(priority)] = true
	}
	if e.bands.Aggregate == nil {
		return ids
	}
	list, err := get[*bandList](ctx, e.syncer, e.bands, bandListID, p.publishTimeout)
	if err != nil {
		p.logFailure(logger, err, e.bands.StateKey, bandListID)
		for id := range e.exported {
			ids[id] = true
		}
		return ids
	}
	for _, priority := range list.Priorities {
		ids[strconv.Itoa(priority)] = true
	}
	return ids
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
