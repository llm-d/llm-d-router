/*
Copyright 2025 The Kubernetes Authors.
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

package internal

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strconv"
	"sync"
	"sync/atomic"
	"time"

	"github.com/go-logr/logr"
	utilruntime "k8s.io/apimachinery/pkg/util/runtime"
	"k8s.io/utils/clock"

	"github.com/llm-d/llm-d-router/pkg/common/clamp"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/types"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

// maxCleanupWorkers caps the number of concurrent workers for background cleanup tasks. This prevents the processor
// from overwhelming the Go scheduler with too many goroutines.
const maxCleanupWorkers = 4

// maxDispatchesPerTick bounds how many dispatch steps a single burst-drain tick can execute,
// capping burst throughput at 8,000 dispatches/s at the 1ms tick interval. Requests dispatched in
// one tick are scheduled against the same per-endpoint in-flight counts, so the cap also bounds
// how many of them can land on one endpoint before PreRequest publishes their load.
const maxDispatchesPerTick = 8

// burstDrainTimeBudget ends a burst once the steps run so far have taken this long, so a burst
// leaves part of each 1ms tick for ctx.Done(), enqueueChan, priority-band updates, and registry
// GC. Step cost grows with the number of endpoints the saturation detector scans, so on large
// pools this budget, not maxDispatchesPerTick, sets the burst size. The step that crosses the
// budget completes, so a burst can overrun it by one step, and every burst runs at least one step.
const burstDrainTimeBudget = 500 * time.Microsecond

type dispatchStepOutcome uint8

const (
	// dispatchStepBlocked indicates the pool is saturated or no band yielded an item.
	dispatchStepBlocked dispatchStepOutcome = iota
	// dispatchStepProgressed indicates an already-finalized (zombie) or concurrently swept head
	// item was cleared without dispatching, so the band may still hold live items behind it.
	dispatchStepProgressed
	// dispatchStepDispatched indicates an item was dispatched to downstream scheduling.
	dispatchStepDispatched
)

// idleDispatchInterval is the dispatch timer interval used while the queues hold
// nothing to dispatch. A queue that holds work keeps the 1 ms interval.
const idleDispatchInterval = 100 * time.Millisecond

// ErrProcessorBusy is a sentinel error returned by the processor's Submit method indicating that the processor's
// internal buffer is momentarily full and cannot accept new work.
var ErrProcessorBusy = errors.New("processor is busy")

// Processor is the core worker of the FlowController.
//
// A single Processor owns the entire request data plane and is responsible for all request lifecycle operations from
// the point an item is successfully submitted to it.
//
// # Request Lifecycle Management & Ownership
//
// The Processor takes ownership of a FlowItem only after it has been successfully sent to its internal enqueueChan
// via Submit or SubmitOrBlock (i.e., when these methods return nil).
// Once the Processor takes ownership, it is solely responsible for ensuring that item.Finalize() or
// item.FinalizeWithError() is called exactly once for that item, under all circumstances (dispatch, rejection, sweep,
// or shutdown).
//
// If Submit or SubmitOrBlock return an error, ownership remains with the caller (the Controller), which must then
// handle the finalization.
//
// # Concurrency Model
//
// To ensure correctness and high performance, the processor uses a single-goroutine, actor-based model. The main run
// loop is the sole writer for all state-mutating operations. This makes complex transactions (like capacity checks)
// inherently atomic without coarse-grained locks.
type Processor struct {
	poolName             string
	registry             contracts.FlowRegistry
	registryBackground   contracts.FlowRegistryBackground
	saturationDetector   flowcontrol.SaturationDetector
	burstDrain           bool
	requiredStages       []string
	endpointCandidates   contracts.EndpointCandidates
	usageLimitPolicy     flowcontrol.UsageLimitPolicy
	bandSelectionPolicy  flowcontrol.BandSelectionPolicy
	clock                clock.WithTicker
	noEndpointRequestTTL time.Duration
	cleanupSweepInterval time.Duration
	logger               logr.Logger

	// reclamation, when non-nil, enables demand-driven in-flight eviction on HoL blocking.
	reclamation *ReclamationController

	// lifecycleCtx controls the processor's lifetime. Monitored by Submit* methods for safe shutdown.
	lifecycleCtx context.Context

	// enqueueChan is the entry point for new requests.
	enqueueChan chan *FlowItem

	// regime caches the unavailability regime observed by the most recent dispatchCycle. enqueue reads it to distinguish
	// a queue-capacity rejection caused by genuine unavailability (no backends, e.g. scale-from-zero) from one caused by
	// backpressure against a contended but non-empty pool, and the cleanup sweep reads it to pick the queue-wait budget
	// in force and the point to charge it from. Written only by the Run goroutine; a single pointer lets a reader load
	// the emptiness and its timestamp as one consistent sample. Never nil.
	regime atomic.Pointer[regimeSample]

	// ceilings is the reusable output buffer handed to the UsageLimitPolicy each dispatch cycle,
	// avoiding a per-cycle allocation. Only accessed from the Run goroutine, so it needs no
	// synchronization.
	ceilings []float64

	// order is the reusable output buffer handed to the BandSelectionPolicy each dispatch cycle, holding
	// the sequence in which bands are offered a dispatch opportunity as indices into the priority slice.
	// Only accessed from the Run goroutine, so it needs no synchronization.
	order []int

	// prefillEndpoints, decodeEndpoints and interleavedEndpoints are the reusable buffers
	// partitionEndpoints fills each dispatch cycle, avoiding a per-cycle allocation. Only accessed
	// from the Run goroutine, so they need no synchronization.
	prefillEndpoints, decodeEndpoints, interleavedEndpoints []fwkdl.Endpoint

	// drain estimates per-band and global contended drain intervals to project Retry-After hints on
	// queue-capacity rejections. Only accessed from the Run goroutine.
	drain *drainEstimator

	// lanes indexes the queued items that need decode but not prefill, so a band that prefill alone gates can
	// still dispatch them. Only accessed from the Run goroutine.
	lanes laneIndex

	// eligible is the reusable buffer of per-band dispatch eligibility handed to the BandSelectionPolicy.
	// Only accessed from the Run goroutine.
	eligible []bool

	// prefillGated holds the priorities that the most recent dispatch cycle found gated with their decode stage
	// open: the bands in which a request's stage demand changes when it dispatches. Written by the Run goroutine
	// only when the set changes; gatedScratch is its reusable working buffer.
	prefillGated atomic.Pointer[[]int]
	gatedScratch []int

	// queued reports whether the most recent dispatch cycle left work in a queue. The Run
	// loop reads it to pick the next dispatch timer interval; see idleDispatchInterval.
	// Only accessed from the Run goroutine.
	queued bool

	// Run deletes a global utilization series only when its limit disappears.
	globalRequestsRecorded bool
	globalBytesRecorded    bool

	// wg is used to wait for background tasks (cleanup sweep) to complete on shutdown.
	wg             sync.WaitGroup
	isShuttingDown atomic.Bool
	shutdownOnce   sync.Once

	// dropCounts accumulates non-dispatched request outcomes between periodic summary flushes.
	// Written by both the main Run goroutine (enqueue, shutdown) and the runCleanupSweep goroutine (sweep),
	// so each slot is an atomic to avoid a data race.
	dropCounts [types.NumQueueOutcomes]atomic.Uint64

	// ageGaugePriorities are the priority bands whose oldest queued request age gauge the last cleanup sweep set.
	// Only accessed from the runCleanupSweep goroutine.
	ageGaugePriorities []int
}

// regimeSample is one observation of the unavailability regime: whether the candidate pool was empty or had no
// endpoints for a required stage (flowcontrol.RequiredStagesDetector), and when that answer last changed. The two
// travel together because a reader that mixed an emptiness from one observation with a timestamp from another would
// charge queue wait against the wrong regime.
type regimeSample struct {
	empty bool
	// since is the wall-clock time at which empty last changed value, or the zero time if it has never changed.
	since time.Time
	// decodeEmpty and decodeSince are the same observation for a request that needs only the decode stage: the pool
	// is empty or has no endpoint that serves decode. A pool that lost only its prefill endpoints is unavailable to
	// every other request, but not to these.
	decodeEmpty bool
	decodeSince time.Time
}

// unavailable returns the regime in force for item: whether it can reach no endpoint, and since when.
func (r *regimeSample) unavailable(item *FlowItem) (bool, time.Time) {
	if item.lane != laneNone {
		return r.decodeEmpty, r.decodeSince
	}
	return r.empty, r.since
}

// NewProcessor creates a new Processor instance.
func NewProcessor(
	ctx context.Context,
	poolName string,
	registry contracts.FlowRegistry,
	registryBackground contracts.FlowRegistryBackground,
	saturationDetector flowcontrol.SaturationDetector,
	endpointCandidates contracts.EndpointCandidates,
	usageLimitPolicy flowcontrol.UsageLimitPolicy,
	bandSelectionPolicy flowcontrol.BandSelectionPolicy,
	clock clock.WithTicker,
	noEndpointRequestTTL time.Duration,
	cleanupSweepInterval time.Duration,
	enqueueChannelBufferSize int,
	logger logr.Logger,
	reclamation *ReclamationController,
) *Processor {
	p := &Processor{
		registry:             registry,
		registryBackground:   registryBackground,
		poolName:             poolName,
		saturationDetector:   saturationDetector,
		burstDrain:           reservationsBoundSaturation(saturationDetector),
		requiredStages:       requiredStages(saturationDetector),
		endpointCandidates:   endpointCandidates,
		usageLimitPolicy:     usageLimitPolicy,
		bandSelectionPolicy:  bandSelectionPolicy,
		clock:                clock,
		noEndpointRequestTTL: noEndpointRequestTTL,
		cleanupSweepInterval: cleanupSweepInterval,
		logger:               logger,
		lifecycleCtx:         ctx,
		enqueueChan:          make(chan *FlowItem, enqueueChannelBufferSize),
		reclamation:          reclamation,
		drain:                newDrainEstimator(),
		lanes:                newLaneIndex(),
	}
	// Seeded so readers never handle a nil sample. The pool reads as non-empty until the first dispatch cycle observes
	// otherwise, which keeps a request that arrives before that cycle on the saturation budget.
	p.regime.Store(&regimeSample{})
	return p
}

// Submit attempts a non-blocking handoff of an item to the processor's internal enqueue channel.
//
// Ownership Contract:
//   - Returns nil: The item was successfully handed off.
//     The Processor takes responsibility for calling Finalize on the item.
//   - Returns error: The item was not handed off.
//     Ownership of the FlowItem remains with the caller, who is responsible for calling Finalize.
//
// Possible errors:
//   - ErrProcessorBusy: The processor's input channel is full.
//   - types.ErrFlowControllerNotRunning: The processor is shutting down.
func (p *Processor) Submit(item *FlowItem) error {
	if p.isShuttingDown.Load() {
		return types.ErrFlowControllerNotRunning
	}
	select { // The default case makes this select non-blocking.
	case p.enqueueChan <- item:
		return nil // Ownership transferred.
	case <-p.lifecycleCtx.Done():
		return types.ErrFlowControllerNotRunning
	default:
		return ErrProcessorBusy
	}
}

// SubmitOrBlock performs a blocking handoff of an item to the processor's internal enqueue channel.
// It waits until the item is handed off, the caller's context is cancelled, or the processor shuts down.
//
// Ownership Contract:
//   - Returns nil: The item was successfully handed off.
//     The Processor takes responsibility for calling Finalize on the item.
//   - Returns error: The item was not handed off.
//     Ownership of the FlowItem remains with the caller, who is responsible for calling Finalize.
//
// Possible errors:
//   - ctx.Err(): The provided context was cancelled or its deadline exceeded.
//   - types.ErrFlowControllerNotRunning: The processor is shutting down.
func (p *Processor) SubmitOrBlock(ctx context.Context, item *FlowItem) error {
	if p.isShuttingDown.Load() {
		return types.ErrFlowControllerNotRunning
	}

	select { // The absence of a default case makes this call blocking.
	case p.enqueueChan <- item:
		return nil // Ownership transferred.
	case <-ctx.Done():
		return ctx.Err()
	case <-p.lifecycleCtx.Done():
		return types.ErrFlowControllerNotRunning
	}
}

// Run is the main operational loop for the processor. It must be run as a goroutine.
// It uses a `select` statement to interleave accepting new requests with dispatching existing ones, balancing
// responsiveness with throughput.
func (p *Processor) Run(ctx context.Context) {
	// Log any panic with processor context before the default handlers repanic; the process
	// fail-stops rather than continuing on state a panicked goroutine may have left inconsistent.
	defer utilruntime.HandleCrashWithLogger(p.logger)
	p.logger.V(logutil.DEFAULT).Info("Processor run loop starting.")
	defer p.logger.V(logutil.DEFAULT).Info("Processor run loop stopped.")

	p.wg.Add(1)
	go p.runCleanupSweep(ctx)

	// Seed the registry's queue limits before admitting the first request.
	if _, ok := p.saturationDetector.(flowcontrol.EndpointCapacityReporter); ok {
		p.recordPoolCapacity(p.endpointCandidates.Locate(ctx, nil))
	}

	// A reset timer avoids waking the Run goroutine 1,000 times a second for an idle pool. While the
	// queues are idle, a cycle only samples the endpoint pool and rewrites the saturation gauges: at
	// 100 endpoints that is 2.4 KB and 19 allocs per cycle (BenchmarkDispatchCycleIdle). A new item
	// still dispatches immediately through the enqueue case below, and a queue that holds work keeps
	// the 1 ms interval.
	dispatchInterval := time.Millisecond
	dispatchTimer := p.clock.NewTimer(dispatchInterval)
	defer dispatchTimer.Stop()

	nextDispatchInterval := func() time.Duration {
		if p.queued {
			return time.Millisecond
		}
		return idleDispatchInterval
	}
	resetDispatchTimer := func(interval, elapsed time.Duration) {
		if !dispatchTimer.Stop() {
			select {
			case <-dispatchTimer.C():
			default:
			}
		}
		dispatchInterval = interval
		dispatchTimer.Reset(max(0, interval-elapsed))
	}

	var gcCh <-chan time.Time
	var priorityBandUpdateCh <-chan map[int]struct{}
	if p.registryBackground != nil {
		gcTicker := p.clock.NewTicker(p.registryBackground.FlowGCTimeout())
		defer gcTicker.Stop()
		gcCh = gcTicker.C()
		priorityBandUpdateCh = p.registryBackground.PriorityBandUpdateChannel()
	}

	// This is the main worker loop. It continuously processes incoming requests and dispatches queued requests until the
	// context is cancelled. The `select` statement has these cases:
	//
	//  1. Context Cancellation: The highest priority is shutting down. If the context's `Done` channel is closed, the
	//     loop will drain all queues and exit. This is the primary exit condition.
	//  2. New Item Arrival: If an item is available on `enqueueChan`, it will be processed. This ensures that the
	//     processor is responsive to new work.
	//  3. Dispatch Timer: Periodically triggers a dispatch cycle to attempt to dispatch items from existing queues,
	//     resetting to the idle interval when a cycle leaves no work queued.
	//  4. Priority Band Updates: Applies control-plane priority band topology changes.
	//  5. Registry GC: Periodically garbage-collects idle flows and priority bands.
	for {
		select {
		case <-ctx.Done():
			p.shutdown()
			p.wg.Wait()
			p.lanes = newLaneIndex()
			return
		case item, ok := <-p.enqueueChan:
			if !ok { // Should not happen in practice, but is a clean shutdown signal.
				p.shutdown()
				p.wg.Wait()
				return
			}
			// This is a safeguard against logic errors in the distributor.
			if item == nil {
				p.logger.Error(nil, "Logic error: nil item received on processor enqueue channel, ignoring.")
				continue
			}
			p.enqueue(item)
			p.dispatchCycle(ctx) // Process immediately when an item arrives
			// Re-arm only when the target interval changes. Stopping and re-arming on every
			// arrival would keep the timer from ever firing while arrivals come faster than
			// its interval, starving bursts and the periodic retry of held work.
			if want := nextDispatchInterval(); want != dispatchInterval {
				resetDispatchTimer(want, 0)
			}
		case tick := <-dispatchTimer.C():
			p.dispatchTick(ctx)
			// Anchor busy ticks to the scheduled time so neither wakeup delay nor
			// dispatch work accumulates across a backlog.
			var elapsed time.Duration
			if p.queued {
				elapsed = p.clock.Since(tick)
			}
			resetDispatchTimer(nextDispatchInterval(), elapsed)
		case desired := <-priorityBandUpdateCh:
			p.registryBackground.ApplyDesiredPriorities(desired)
		case <-gcCh:
			p.registryBackground.ExecuteGCCycle()
		}
	}
}

// enqueue processes an item received from the enqueueChan.
// It handles capacity checks, checks for external finalization, and either admits the item to a queue or rejects it.
func (p *Processor) enqueue(item *FlowItem) {
	queued := false
	defer func() {
		if !queued {
			item.ReleaseRequestBody()
		}
	}()

	req := item.OriginalRequest()
	key := req.FlowKey()
	priorityStr := strconv.Itoa(key.Priority)
	outcome := item.FinalState()
	item.lane = laneOf(req)

	startTime := p.clock.Now()

	defer func() {
		outcomeStr := "NotYetFinalized"
		if fs := item.FinalState(); fs != nil {
			outcomeStr = fs.Outcome.String()
		}
		metrics.RecordFlowControlRequestEnqueueDuration(key.ID, priorityStr, outcomeStr, p.clock.Since(startTime))
	}()

	// --- Optimistic External Finalization Check ---
	// Check if the item was finalized by the Controller (due to TTL/cancellation) while it was buffered in enqueueChan.
	// This is an optimistic check to avoid unnecessary processing on items already considered dead.
	// The ultimate guarantee of cleanup for any races is the runCleanupSweep mechanism.
	if finalState := outcome; finalState != nil {
		p.logger.V(logutil.TRACE).Info("Item finalized externally before processing, discarding.",
			"outcome", finalState.Outcome, "err", finalState.Err, "flowKey", key, "requestID", req.ID())
		p.recordDrop(finalState.Outcome)
		return
	}

	// The active queue-wait budget includes time spent in the processor's enqueue buffer.
	regime := p.regime.Load()
	if isExpired(item, p.clock.Now(), regime, p.noEndpointRequestTTL) {
		empty, _ := regime.unavailable(item)
		p.finalizeAndRecordDrop(item, expiryError(empty))
		return
	}

	// --- Configuration Validation ---
	// Registry errors on both lookups are flattened with %v; see tryDistribution for why a finalized error must
	// not preserve registry sentinels.
	managedQ, err := p.registry.ManagedQueue(key)
	if err != nil {
		finalErr := fmt.Errorf("configuration error: failed to get queue for flow key %s: %v", key, err)
		p.logger.Error(finalErr, "Rejecting request, queue lookup failed", "flowKey", key, "requestID", req.ID())
		p.finalizeAndRecordDrop(item, fmt.Errorf("%w: %w", types.ErrRejected, finalErr))
		return
	}

	// --- Capacity Check ---
	// This check is safe because it is performed by the single-writer Run goroutine.
	flowQueue := managedQ.FlowQueueAccessor()
	ok, flowLimit, stats, err := p.hasCapacity(flowQueue, req.ByteSize())
	if err != nil {
		finalErr := fmt.Errorf("configuration error: failed to read capacity for priority %d: %v", key.Priority, err)
		p.logger.Error(finalErr, "Rejecting request, capacity lookup failed", "flowKey", key, "requestID", req.ID())
		p.finalizeAndRecordDrop(item, fmt.Errorf("%w: %w", types.ErrRejected, finalErr))
		return
	}
	if !ok {
		// When the pool has no endpoints, the queue is acting as a scale-from-zero waiting room. A capacity rejection in
		// that state reflects genuine unavailability (surfaced as 503), not backpressure against a contended pool (429).
		if empty, _ := p.regime.Load().unavailable(item); empty {
			p.logger.V(logutil.DEBUG).Info("Rejecting request, queue at capacity with no endpoints",
				"flowKey", key, "requestID", req.ID(), "reqByteSize", req.ByteSize(),
				"bandLen", stats.Band.Len, "bandCapacityRequests", stats.Band.CapacityRequests,
				"bandByteSize", stats.Band.ByteSize, "bandCapacityBytes", stats.Band.CapacityBytes,
				"totalLen", stats.Global.Len, "totalCapacityRequests", stats.Global.CapacityRequests,
				"totalByteSize", stats.Global.ByteSize, "totalCapacityBytes", stats.Global.CapacityBytes)
			p.finalizeAndRecordDrop(item, fmt.Errorf("%w: %w", types.ErrRejected, types.ErrNoEndpoints))
			return
		}
		var (
			rejectErr error
			hint      time.Duration
		)
		if flowLimit {
			rejectErr = fmt.Errorf("%w: %w", types.ErrQueueAtCapacity, types.ErrFlowAtCapacity)
		} else {
			hint = p.drain.retryAfterHint(stats, key.Priority, req.ByteSize(), p.clock.Now())
			rejectErr = &types.QueueCapacityError{RetryAfterHint: hint}
		}
		p.logger.V(logutil.DEBUG).Info("Rejecting request, queue at capacity",
			"flowKey", key, "requestID", req.ID(), "reqByteSize", req.ByteSize(), "flowAtLimit", flowLimit,
			"retryAfterHint", hint,
			"maxRequestsPerFlow", stats.MaxRequestsPerFlow, "maxBytesPerFlow", stats.MaxBytesPerFlow,
			"bandLen", stats.Band.Len, "bandCapacityRequests", stats.Band.CapacityRequests,
			"bandByteSize", stats.Band.ByteSize, "bandCapacityBytes", stats.Band.CapacityBytes,
			"totalLen", stats.Global.Len, "totalCapacityRequests", stats.Global.CapacityRequests,
			"totalByteSize", stats.Global.ByteSize, "totalCapacityBytes", stats.Global.CapacityBytes)
		p.finalizeAndRecordDrop(item, fmt.Errorf("%w: %w", types.ErrRejected, rejectErr))
		return
	}

	// --- Commitment Point ---
	// The item is admitted. The ManagedQueue.Add implementation is responsible for calling item.SetHandle() atomically.
	if err := managedQ.Add(item); err != nil {
		finalErr := fmt.Errorf("failed to add item to queue for flow key %s: %w", key, err)
		p.logger.Error(finalErr, "Rejecting request, queue add failed",
			"flowKey", key, "requestID", req.ID())
		p.finalizeAndRecordDrop(item, fmt.Errorf("%w: %w", types.ErrRejected, finalErr))
		return
	}
	queued = true
	if item.lane != laneNone {
		p.lanes.add(item, flowQueue)
	}
	p.logger.V(logutil.TRACE).Info("Item enqueued.",
		"flowKey", key, "requestID", req.ID())
}

// hasCapacity checks the global, priority-band, and per-flow queue limits.
// This check reflects actual resource utilization, including "zombie" items (finalized but unswept), to prevent
// physical resource overcommitment.
// flowLimit reports that the flow's own per-flow limit is the only limit refusing the item.
// A non-nil error means the capacity could not be read (the priority band is not configured), not that capacity is
// exhausted.
func (p *Processor) hasCapacity(flowQueue flowcontrol.FlowQueueAccessor, itemByteSize uint64) (ok, flowLimit bool, snapshot contracts.CapacitySnapshot, err error) {
	snapshot, err = p.registry.CapacitySnapshot(flowQueue.FlowKey().Priority)
	if err != nil {
		return false, false, snapshot, err
	}
	global, band := snapshot.Global, snapshot.Band
	if global.CapacityBytes > 0 && global.ByteSize+itemByteSize > global.CapacityBytes {
		return false, false, snapshot, nil
	}
	if global.CapacityRequests > 0 && global.Len+1 > global.CapacityRequests {
		return false, false, snapshot, nil
	}
	if band.CapacityBytes > 0 && band.ByteSize+itemByteSize > band.CapacityBytes {
		return false, false, snapshot, nil
	}
	if band.CapacityRequests > 0 && band.Len+1 > band.CapacityRequests {
		return false, false, snapshot, nil
	}
	// Read the flow's occupancy once: only Run adds items, but the cleanup sweep can remove finalized ones concurrently,
	// and the reported reason must match this decision.
	flowLimit = flowAtLimit(snapshot, flowQueue, itemByteSize)
	return !flowLimit, flowLimit, snapshot, nil
}

// flowAtLimit reports whether admitting an item of itemByteSize would exceed the flow's own per-flow request or byte
// limit.
func flowAtLimit(snapshot contracts.CapacitySnapshot, flowQueue flowcontrol.FlowQueueAccessor, itemByteSize uint64) bool {
	if snapshot.MaxRequestsPerFlow > 0 && clamp.Uint64(flowQueue.Len()) >= snapshot.MaxRequestsPerFlow {
		return true
	}
	if limit := snapshot.MaxBytesPerFlow; limit > 0 {
		used := flowQueue.ByteSize()
		// Subtract from the limit to avoid overflowing on an oversized request.
		return used > limit || itemByteSize > limit-used
	}
	return false
}

// recordPoolCapacity exports the pool's live intake capacity as the flow_control_pool_capacity_requests and
// flow_control_pool_capacity_tokens gauges, from the saturation detector's per-endpoint capacity breakdown, and
// publishes the request capacity to the registry for the queue capacity limits left unset. Only a detector that
// implements flowcontrol.EndpointCapacityReporter produces series and publishes; an empty pool reports zero for
// every capacity source.
func (p *Processor) recordPoolCapacity(pool []fwkdl.Endpoint) {
	reporter, reportsCapacity := p.saturationDetector.(flowcontrol.EndpointCapacityReporter)
	if !reportsCapacity {
		return
	}
	requests, tokens := reporter.EndpointCapacity(pool)
	for _, source := range []flowcontrol.CapacitySource{
		flowcontrol.CapacitySourceOverride,
		flowcontrol.CapacitySourceEngine,
		flowcontrol.CapacitySourceConfig,
		flowcontrol.CapacitySourceDefault,
	} {
		metrics.RecordFlowControlPoolCapacityRequests(p.poolName, string(source), requests[source])
		metrics.RecordFlowControlPoolCapacityTokens(p.poolName, string(source), tokens[source])
	}
	if receiver, receivesCapacity := p.registry.(contracts.DynamicCapacityReceiver); receivesCapacity {
		var total uint64
		for _, sum := range requests {
			total += uint64(sum) //#nosec G115 -- per-endpoint capacities are non-negative sums
		}
		receiver.SetLiveRequestCapacity(total)
	}
}

// recordCapacityUtilization emits occupancy/effective-capacity ratio gauges per priority band (aggregated over every
// flow in the band, never per flow queue), plus the all-bands rollup in its own metric family when a global capacity
// is configured. It reads one CapacitySnapshot per configured band; the metric contract (names, labels, semantics)
// is defined by #2102.
//
// Band capacities always resolve to a value (applyDefaults supplies a fallback), so every configured band reports.
// Global capacity is optional, so its series is omitted when unset rather than reported as a misleading 0.
func (p *Processor) recordCapacityUtilization() {
	var global contracts.CapacityDimension
	for _, priority := range p.registry.AllOrderedPriorityLevels() {
		snapshot, err := p.registry.CapacitySnapshot(priority)
		if err != nil {
			// The band was deleted between listing the priority levels and the read.
			continue
		}
		global = snapshot.Global

		band := snapshot.Band
		priorityStr := strconv.Itoa(priority)
		if band.CapacityRequests > 0 {
			metrics.RecordFlowControlCapacityUtilizationRequests(priorityStr, p.poolName,
				float64(band.Len)/float64(band.CapacityRequests))
		}
		if band.CapacityBytes > 0 {
			metrics.RecordFlowControlCapacityUtilizationBytes(priorityStr, p.poolName,
				float64(band.ByteSize)/float64(band.CapacityBytes))
		}
	}

	// All-bands rollup, only when a global capacity applies. A limit that goes away (for
	// example the live intake capacity when the pool scales to zero) must drop its series,
	// or Prometheus keeps the previous sample indefinitely.
	if global.CapacityRequests > 0 {
		metrics.RecordFlowControlGlobalCapacityUtilizationRequests(p.poolName,
			float64(global.Len)/float64(global.CapacityRequests))
		p.globalRequestsRecorded = true
	} else if p.globalRequestsRecorded {
		metrics.DeleteFlowControlGlobalCapacityUtilizationRequests(p.poolName)
		p.globalRequestsRecorded = false
	}
	if global.CapacityBytes > 0 {
		metrics.RecordFlowControlGlobalCapacityUtilizationBytes(p.poolName,
			float64(global.ByteSize)/float64(global.CapacityBytes))
		p.globalBytesRecorded = true
	} else if p.globalBytesRecorded {
		metrics.DeleteFlowControlGlobalCapacityUtilizationBytes(p.poolName)
		p.globalBytesRecorded = false
	}
}

// dispatchTick samples pool capacity once and runs one step or a bounded burst.
// Each step looks up the current endpoints so it can observe changes during a burst.
func (p *Processor) dispatchTick(ctx context.Context) {
	start := p.clock.Now()
	for step := range maxDispatchesPerTick {
		if ctx.Err() != nil {
			return
		}
		stepStart := p.clock.Now()
		pool := p.endpointCandidates.Locate(ctx, nil)
		if step == 0 {
			p.recordPoolCapacity(pool)
		}
		if p.dispatchStep(ctx, pool, stepStart) == dispatchStepBlocked || !p.burstDrain {
			return
		}
		if len(p.enqueueChan) > 0 {
			return
		}
		if p.clock.Since(start) >= burstDrainTimeBudget {
			return
		}
	}
}

func reservationsBoundSaturation(sd flowcontrol.SaturationDetector) bool {
	bounded, ok := sd.(flowcontrol.ReservationBoundedDetector)
	return ok && bounded.ReservationsBoundSaturation()
}

// requiredStages returns the stages sd declares through flowcontrol.RequiredStagesDetector, or nil.
func requiredStages(sd flowcontrol.SaturationDetector) []string {
	if required, ok := sd.(flowcontrol.RequiredStagesDetector); ok {
		return required.RequiredStages()
	}
	return nil
}

// dispatchCycle attempts to dispatch a single item by offering priority bands a dispatch opportunity in the
// order chosen by the BandSelectionPolicy. It applies the configured policies for each band to select an item
// and then attempts to dispatch it. It returns true if an item was successfully dispatched, and false
// otherwise. It enforces Head-of-Line (HoL) blocking for bands the UsageLimitPolicy gates.
//
// # Work Conservation and Head-of-Line (HoL) Blocking
//
// The cycle attempts to be work-conserving by skipping bands where selection fails.
// A band gated by its usage ceiling is skipped for the same reason: dispatching it would exacerbate the
// saturation holding back higher-priority work. Ceilings are monotonically non-increasing across descending
// priority, so gated bands form a contiguous tail and a skip under strict order only ever reaches further
// gated bands.
func (p *Processor) dispatchCycle(ctx context.Context) bool {
	start := p.clock.Now()
	pool := p.endpointCandidates.Locate(ctx, nil)
	return p.dispatchStep(ctx, pool, start) == dispatchStepDispatched
}

func (p *Processor) dispatchStep(ctx context.Context, pool []fwkdl.Endpoint, dispatchCycleStart time.Time) dispatchStepOutcome {
	defer func() {
		metrics.RecordFlowControlDispatchCycleDuration(p.clock.Since(dispatchCycleStart))
	}()
	// Entries of items finalized off the Run goroutine leave the lane index within one sweep interval, whether or
	// not a band view reaches them first.
	p.lanes.maybePrune(dispatchCycleStart, p.cleanupSweepInterval)

	prefill, decode := p.partitionEndpoints(pool)

	saturation := -1.0
	stages := stageSaturations{decode: -1, decodeServable: len(decode) > 0}
	unavailable := len(pool) == 0
	for _, part := range []struct {
		name      string
		endpoints []fwkdl.Endpoint
	}{
		{flowcontrol.SaturationStagePrefill, prefill},
		{flowcontrol.SaturationStageDecode, decode},
	} {
		if len(part.endpoints) == 0 {
			metrics.DeleteFlowControlPoolSaturation(p.poolName, part.name)
			metrics.DeleteFlowControlDetectorSaturationStage(part.name)
			metrics.DeleteFlowControlDetectorCapacityStage(part.name)
			metrics.DeleteFlowControlLocalInflightRequestsStage(part.name)
			metrics.DeleteFlowControlStaleEndpointsStage(part.name)
			if len(pool) > 0 && slices.Contains(p.requiredStages, part.name) {
				// The other stage cannot serve requests alone, so gate dispatch as an empty pool does.
				unavailable = true
				saturation = max(saturation, 1.0)
			}
			continue
		}
		stageSat := p.saturationDetector.Saturation(flowcontrol.WithSaturationStage(ctx, part.name), part.endpoints)
		metrics.RecordFlowControlPoolSaturation(p.poolName, part.name, stageSat)
		if part.name == flowcontrol.SaturationStageDecode {
			stages.decode = stageSat
		}
		if stageSat > saturation {
			saturation = stageSat
		}
	}
	// The buffers outlive the cycle, so they are cleared to avoid keeping an endpoint that has left
	// the pool reachable.
	clear(p.prefillEndpoints)
	clear(p.decodeEndpoints)
	clear(p.interleavedEndpoints)
	if saturation < 0 {
		saturation = p.saturationDetector.Saturation(ctx, pool)
	} else {
		// Drop series recorded by an earlier unpartitioned evaluation (e.g. an empty pool at startup).
		metrics.DeleteFlowControlDetectorSaturationStage("")
		metrics.DeleteFlowControlDetectorCapacityStage("")
		metrics.DeleteFlowControlLocalInflightRequestsStage("")
		metrics.DeleteFlowControlStaleEndpointsStage("")
	}

	// Run is the sole writer, so the load and the store cannot interleave with another write.
	if regime := p.regime.Load(); unavailable != regime.empty || !stages.decodeServable != regime.decodeEmpty {
		next := *regime
		if unavailable != regime.empty {
			next.empty, next.since = unavailable, p.clock.Now()
		}
		if !stages.decodeServable != regime.decodeEmpty {
			next.decodeEmpty, next.decodeSince = !stages.decodeServable, p.clock.Now()
		}
		p.regime.Store(&next)
	}

	metrics.RecordFlowControlPoolSaturation(p.poolName, "effective", saturation)

	p.recordCapacityUtilization()

	priorities := p.registry.AllOrderedPriorityLevels()
	defer func() {
		p.queued = p.drain.syncBusy(priorities, p.registry, p.regime.Load().empty, p.clock.Now())
	}()
	ceilings := p.ceilingsBuffer(len(priorities))
	p.usageLimitPolicy.ComputeLimit(ctx, saturation, priorities, ceilings)

	// --- Viability Check (Saturation/HoL Blocking) ---
	// Ceilings are monotonically non-increasing per the UsageLimitPolicy contract, so the gated bands form a
	// contiguous tail of priorities and the first of them marks the head-of-line break.
	breakIdx := len(priorities)
	for i := range priorities {
		if saturation >= ceilings[i] {
			breakIdx = i
			break
		}
	}
	// A band is eligible when it is ungated, or when its gate leaves the decode stage open and it holds requests
	// that need only decode. Band selection ranks on the same eligibility the loop below dispatches on.
	eligible := p.eligibleBuffer(len(priorities))
	gated := p.gatedScratch[:0]
	for i, priority := range priorities {
		switch {
		case saturation < ceilings[i]:
			eligible[i] = true
		case stages.decodeOpen(ceilings[i]):
			gated = append(gated, priority)
			eligible[i] = p.lanes.has(priority)
		}
	}
	p.gatedScratch = gated
	if prev := p.prefillGated.Load(); prev == nil || !slices.Equal(*prev, gated) {
		next := slices.Clone(gated)
		p.prefillGated.Store(&next)
	}

	order := p.orderBuffer(len(priorities))
	p.bandSelectionPolicy.Rank(ctx, flowcontrol.BandSelectionParameters{
		Saturation: saturation,
		Priorities: priorities,
		Ceilings:   ceilings,
		Eligible:   eligible,
	}, order)

	for _, i := range order {
		priority := priorities[i]
		// Gating is per band, so a gated band is skipped wherever it is ranked rather than ending the cycle.
		// A gated band whose decode stage is below its ceiling stays open to the requests that need only decode
		// (eligible): prefill, or a missing prefill stage, is then the whole of the gate.
		if !eligible[i] {
			// A gated band may still hold queued work behind the gate; syncBusy
			// reads queue occupancy after the cycle.
			continue
		}
		gated := saturation >= ceilings[i]

		originalBand, err := p.registry.PriorityBandAccessor(priority)
		if err != nil {
			p.logger.Error(err, "Failed to get PriorityBandAccessor, skipping band", "priority", priority)
			continue
		}
		// The fairness policy picks only among what can dispatch: past a gate, the flows holding requests that
		// need only decode; with no decode endpoint, the flows whose head is not such a request.
		band := originalBand
		switch {
		case gated:
			band = p.lanes.view(originalBand)
		case !stages.decodeServable && p.lanes.has(priority):
			band = servableView(originalBand)
		}
		if band == nil {
			continue
		}

		item, err := p.selectItem(ctx, band)
		if err != nil {
			p.logger.Error(err, "Failed to select item, skipping priority band for this cycle",
				"priority", priority)
			continue // Continue to the next band to maximize work conservation.
		}
		if item == nil {
			continue
		}
		// Defensive: a view never offers these, but a policy could return an item outside it.
		if lane := laneOfItem(item); (gated && lane == laneNone) || (!stages.decodeServable && lane != laneNone) {
			continue
		}

		// --- Dispatch ---
		req := item.OriginalRequest()
		dispatched, err := p.dispatchItemPaced(item, !gated)
		if err != nil {
			p.logger.Error(err, "Failed to dispatch item, skipping priority band for this cycle",
				"flowKey", req.FlowKey(), "requestID", req.ID())
			continue // Continue to the next band to maximize work conservation.
		}
		if !dispatched {
			// The band may still hold live items. End the cycle so the next one re-selects from it
			// before any lower-ranked band is offered the slot.
			return dispatchStepProgressed
		}
		// A request that passed a gated band is charged to its band as any other: the band was eligible, so band
		// selection offered it the opportunity in ranked order, after every band ranked ahead of it found nothing
		// to dispatch.
		p.bandSelectionPolicy.RecordDispatch(ctx, priority)
		if gated {
			// The gate still holds the band's other requests back, so the dispatch does not relieve the blocking.
			p.reclaimForBlocked(ctx, saturation, priorities, ceilings, breakIdx, unavailable, stages)
		}
		return dispatchStepDispatched
	}

	p.reclaimForBlocked(ctx, saturation, priorities, ceilings, breakIdx, unavailable, stages)
	return dispatchStepBlocked
}

// reclaimForBlocked evaluates reclamation when a band is gated: the break (breakIdx) is where head-of-line blocking
// bit, and reclamation recovers capacity there for the work the gate holds back. The cycle either dispatched nothing
// or dispatched only past a gate, which leaves the blocked work where it was.
func (p *Processor) reclaimForBlocked(ctx context.Context, saturation float64, priorities []int, ceilings []float64,
	breakIdx int, unavailable bool, stages stageSaturations) {
	if breakIdx >= len(priorities) {
		return
	}
	p.logger.V(logutil.DEBUG).Info("Priority band is saturated; enforcing HoL blocking.",
		"priority", priorities[breakIdx], "saturation", saturation, "usageLimit", ceilings[breakIdx])
	// A pool that is empty or has no endpoints for a required stage cannot dispatch the blocked work
	// until an endpoint appears, so revoking in-flight requests would free nothing it can use.
	if p.reclamation != nil && !unavailable {
		p.maybeReclaim(ctx, saturation, priorities, ceilings, breakIdx, stages)
	}
}

// ceilingsBuffer returns the reusable ceilings buffer sized to n, every element reset to 1.0 (no
// gating). Pre-filling guarantees that an entry the policy does not write fails open rather than
// carrying a stale value from the previous cycle.
func (p *Processor) ceilingsBuffer(n int) []float64 {
	if cap(p.ceilings) < n {
		p.ceilings = make([]float64, n)
	}
	buf := p.ceilings[:n]
	for i := range buf {
		buf[i] = 1.0
	}
	return buf
}

// eligibleBuffer returns the reusable band eligibility buffer sized to n, every element reset to false.
func (p *Processor) eligibleBuffer(n int) []bool {
	if cap(p.eligible) < n {
		p.eligible = make([]bool, n)
	}
	p.eligible = p.eligible[:n]
	clear(p.eligible)
	return p.eligible
}

// orderBuffer returns the reusable band order buffer sized to n, reset to the identity permutation.
// Pre-filling with strict highest-to-lowest order guarantees that a policy which writes nothing falls
// back to strict dispatch rather than replaying the previous cycle's order.
func (p *Processor) orderBuffer(n int) []int {
	if cap(p.order) < n {
		p.order = make([]int, n)
	}
	buf := p.order[:n]
	for i := range buf {
		buf[i] = i
	}
	return buf
}

// partitionEndpoints classifies endpoints into prefill, decode, and interleaved buckets
// based on the llm-d.ai/role pod label. Endpoints without a role label or without metadata
// default to the decode bucket, matching the decode-filter's allowsNoLabel convention for
// monolithic deployment safety. Encode-only pods and unrecognized role values are excluded
// from all buckets because they are rejected by every role filter and receive no traffic.
// It returns the prefill and decode buckets with the interleaved endpoints appended to each.
// The buckets are the Processor's reusable buffers, which the next call overwrites.
func (p *Processor) partitionEndpoints(endpoints []fwkdl.Endpoint) (prefill, decode []fwkdl.Endpoint) {
	prefill, decode = p.prefillEndpoints[:0], p.decodeEndpoints[:0]
	interleaved := p.interleavedEndpoints[:0]
	for _, ep := range endpoints {
		if ep == nil {
			continue
		}
		role, ok := "", false
		if meta := ep.GetMetadata(); meta != nil {
			role, ok = meta.Labels[bylabel.RoleLabel]
		}
		if !ok {
			role = bylabel.RoleDecode
		}
		switch role {
		case bylabel.RolePrefill, bylabel.RoleEncodePrefill:
			prefill = append(prefill, ep)
		case bylabel.RoleDecode:
			decode = append(decode, ep)
		case bylabel.RolePrefillDecode, bylabel.RoleEncodePrefillDecode:
			interleaved = append(interleaved, ep)
		case bylabel.RoleEncode:
			// Encode-only pods receive no prefill or decode traffic; excluding them
			// keeps both stage signals clean.
		default:
			// Unrecognized role values are rejected by every role filter and receive
			// no traffic; counting them anywhere dilutes the stage signal.
		}
	}
	// Interleaved pods serve both stages, so they contribute capacity to both pools,
	// mirroring how the scheduling filters route requests.
	prefill = append(prefill, interleaved...)
	decode = append(decode, interleaved...)
	p.prefillEndpoints, p.decodeEndpoints, p.interleavedEndpoints = prefill, decode, interleaved
	return prefill, decode
}

// selectItem applies the configured fairness and ordering policies to select a single item.
func (p *Processor) selectItem(
	ctx context.Context,
	flowGroup flowcontrol.PriorityBandAccessor,
) (flowcontrol.QueueItemAccessor, error) {
	fairnessP, err := p.registry.FairnessPolicy(flowGroup.Priority())
	if err != nil {
		return nil, fmt.Errorf("could not get FairnessPolicy: %w", err)
	}
	queue, err := fairnessP.Pick(ctx, flowGroup)
	if err != nil {
		return nil, fmt.Errorf("FairnessPolicy %q failed to select queue: %w", fairnessP.TypedName(), err)
	}
	if queue == nil {
		// nothing to select
		return nil, nil //nolint:nilnil
	}
	// The queue itself is responsible for explicit ordering via its configured OrderingPolicy.
	// We simply peek at the head.
	return queue.Peek(), nil
}

// dispatchItem handles the final steps of dispatching an item: removing it from the queue and finalizing its outcome.
// It reports whether the item was actually dispatched.
func (p *Processor) dispatchItem(itemAcc flowcontrol.QueueItemAccessor) (bool, error) {
	return p.dispatchItemPaced(itemAcc, true)
}

// dispatchItemPaced is dispatchItem. paced reports whether the dispatch counts toward the drain estimate behind the
// Retry-After hint: a dispatch past a gate that holds the rest of its band back does not drain that work, and counting
// it would project a shorter wait than the held requests face.
func (p *Processor) dispatchItemPaced(itemAcc flowcontrol.QueueItemAccessor, paced bool) (bool, error) {
	req := itemAcc.OriginalRequest()
	key := req.FlowKey()
	if item, ok := itemAcc.(*FlowItem); ok {
		// The item leaves its queue here or has already left it, so its lane entry goes now.
		p.lanes.remove(item)
	}
	managedQ, err := p.registry.ManagedQueue(key)
	if err != nil {
		return false, fmt.Errorf("failed to get ManagedQueue for flow %s: %w", key, err)
	}

	removedItemAcc, err := managedQ.Remove(itemAcc.Handle())
	if err != nil {
		// This happens benignly if the item was already removed by the cleanup sweep loop.
		// We log it at a low level for visibility and report non-dispatch so the cycle ends without recording a dispatch.
		p.logger.V(logutil.DEBUG).Info("Failed to remove item during dispatch (likely already finalized and swept).",
			"flowKey", key, "requestID", req.ID(), "err", err)
		return false, nil
	}

	removedItem, ok := removedItemAcc.(*FlowItem)
	if !ok {
		// Nothing to finalize on an unknown type; surface the error so the cycle moves to the next band.
		return false, fmt.Errorf("internal error: item %q for flow %s has unexpected type %T", req.ID(), key, removedItemAcc)
	}
	defer removedItem.ReleaseRequestBody()
	// The request can be finalized asynchronously while it is being removed. Do not create a
	// reservation for work that will not proceed past flow control.
	if finalState := removedItem.FinalState(); finalState != nil {
		p.recordDrop(finalState.Outcome)
		return false, nil
	}

	reservationTracker, tracksReservations := p.saturationDetector.(flowcontrol.DispatchReservationTracker)
	reserved := tracksReservations && p.reserveDispatch(reservationTracker, removedItem)
	p.logger.V(logutil.TRACE).Info("Item dispatched.", "flowKey", req.FlowKey(), "requestID", req.ID())
	removedItem.FinalizeWithError(nil)
	if outcome := removedItem.FinalState().Outcome; outcome != types.QueueOutcomeDispatched {
		if reserved {
			reservationTracker.ReleaseDispatch(req.ID())
		}
		p.recordDrop(outcome)
		return false, nil
	}
	if paced {
		p.drain.recordDispatch(key.Priority, p.clock.Now())
	}
	return true, nil
}

// reserveDispatch takes the dispatch reservation of item. A tracker that can scope a reservation to stages charges an
// item that needs only decode to decode alone, so it does not count against a prefill stage it never uses.
func (p *Processor) reserveDispatch(tracker flowcontrol.DispatchReservationTracker, item *FlowItem) bool {
	req := item.OriginalRequest()
	if item.lane != laneNone {
		if scoped, ok := tracker.(flowcontrol.StageScopedReservationTracker); ok {
			return scoped.ReserveDispatchForStages(req.ID(), decodeStage)
		}
	}
	return tracker.ReserveDispatch(req.ID())
}

var decodeStage = []string{flowcontrol.SaturationStageDecode}

// PrefillGated reports whether the most recent dispatch cycle found the band of priority gated with its decode stage
// open: the state in which a request of the band that needs only decode dispatches ahead of the band's requests that
// need prefill. A priority that is not a band reports whether any band was. Before the first cycle it reports true.
func (p *Processor) PrefillGated(priority int) bool {
	gated := p.prefillGated.Load()
	if gated == nil {
		return true
	}
	if slices.Contains(*gated, priority) {
		return true
	}
	if _, err := p.registry.PriorityBandAccessor(priority); err != nil {
		return len(*gated) > 0
	}
	return false
}

// runCleanupSweep starts a background goroutine that periodically scans all queues for externally finalized items
// ("zombie" items) and removes them in batches.
func (p *Processor) runCleanupSweep(ctx context.Context) {
	defer p.wg.Done()
	logger := p.logger.WithName("runCleanupSweep")
	defer utilruntime.HandleCrashWithLogger(logger)
	logger.V(logutil.DEFAULT).Info("Cleanup sweep goroutine starting.")
	defer logger.V(logutil.DEFAULT).Info("Cleanup sweep goroutine stopped.")

	ticker := p.clock.NewTicker(p.cleanupSweepInterval)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C():
			p.sweepFinalizedItems()
			p.flushDropSummary()
		}
	}
}

// sweepFinalizedItems performs a single scan of all queues, evicting items that have exhausted the queue-wait budget in
// force and removing finalized items in batch, releasing their memory. The scan also finds the oldest item left queued
// in each priority band, which an ordering policy need not keep at the head of its queue.
//
// Expiry is evaluated here rather than at admission because the budget depends on the unavailability regime, which the
// request outlives: a pool that scales from zero moves its queued requests from the no-endpoint budget onto the
// saturation budget. The regime is sampled once per sweep so that every queue decides against the same view.
func (p *Processor) sweepFinalizedItems() {
	now := p.clock.Now()
	regime := p.regime.Load()

	// oldest is the earliest enqueue time the sweep leaves queued in each priority band, merged across its workers.
	var oldestMu sync.Mutex
	oldest := make(map[int]time.Time)

	processFn := func(managedQ contracts.ManagedQueue, logger logr.Logger) {
		var queueOldest time.Time
		predicate := func(itemAcc flowcontrol.QueueItemAccessor) bool {
			item, ok := itemAcc.(*FlowItem)
			if !ok {
				// Nothing to finalize on an unknown type; leave it for the queue that owns it.
				return false
			}
			if item.FinalState() != nil {
				return true
			}
			if !isExpired(item, now, regime, p.noEndpointRequestTTL) {
				if t := item.EnqueueTime(); queueOldest.IsZero() || t.Before(queueOldest) {
					queueOldest = t
				}
				return false
			}
			// Finalizing here rather than in a separate pass keeps expiry to a single scan. Finalization is
			// idempotent, and an item finalized but not removed is the same zombie state the sweep already
			// tolerates, so a queue that declines the removal costs nothing beyond a later sweep.
			empty, _ := regime.unavailable(item)
			item.FinalizeWithError(expiryError(empty))
			logger.V(logutil.TRACE).Info("Evicted item, queue-wait budget exhausted.",
				"requestID", item.OriginalRequest().ID(), "outcome", item.FinalState().Outcome,
				"poolEmpty", empty)
			return true
		}
		removedItems := managedQ.Cleanup(predicate)
		if len(removedItems) > 0 {
			for _, itemAcc := range removedItems {
				if fi, ok := itemAcc.(*FlowItem); ok && fi != nil {
					fi.ReleaseRequestBody()
					if fi.FinalState() == nil {
						// The predicate finalizes every item it chooses. The queue removed this one because its
						// ordering policy panicked on it.
						fi.FinalizeWithError(fmt.Errorf("%w: OrderingPolicy plugin %s panicked", types.ErrEvicted,
							managedQ.FlowQueueAccessor().OrderingPolicy().TypedName()))
					}
					p.recordDrop(fi.FinalState().Outcome)
				}
			}
			logger.V(logutil.TRACE).Info("Swept finalized items and released capacity.",
				"count", len(removedItems))
		}
		if !queueOldest.IsZero() {
			priority := managedQ.FlowQueueAccessor().FlowKey().Priority
			oldestMu.Lock()
			if t, ok := oldest[priority]; !ok || queueOldest.Before(t) {
				oldest[priority] = queueOldest
			}
			oldestMu.Unlock()
		}
	}
	p.processAllQueuesConcurrently("sweepFinalizedItems", processFn)
	p.recordOldestQueuedAge(oldest)
}

// recordOldestQueuedAge exports how long the oldest item left queued in each priority band has waited, 0 for a band
// that holds none, and deletes the series of a band the registry removed since the last sweep. The registry does not
// delete it on removal because a sweep that had already listed the band would write the series back.
func (p *Processor) recordOldestQueuedAge(oldest map[int]time.Time) {
	priorities := p.registry.AllOrderedPriorityLevels()
	for _, priority := range priorities {
		var age time.Duration
		if enqueued, ok := oldest[priority]; ok {
			age = p.clock.Since(enqueued)
		}
		metrics.RecordFlowControlOldestQueuedRequestAge(strconv.Itoa(priority), p.poolName, age)
	}
	for _, priority := range p.ageGaugePriorities {
		if !slices.Contains(priorities, priority) {
			metrics.DeleteFlowControlOldestQueuedRequestAge(strconv.Itoa(priority), p.poolName)
		}
	}
	p.ageGaugePriorities = priorities
}

// isExpired reports whether item has exhausted the queue-wait budget in force. A zero budget disables eviction in
// that regime.
//
// Elapsed time is charged from the later of enqueue and the most recent regime change. Charging from enqueue alone
// would shed a request the moment it becomes dispatchable: an endpoint appearing after the saturation budget has
// nominally elapsed would find that budget already spent, even though the request has only now become servable. Each
// regime change therefore starts its budget fresh.
func isExpired(
	item *FlowItem,
	now time.Time,
	regime *regimeSample,
	noEndpointRequestTTL time.Duration,
) bool {
	budget := item.EffectiveTTL()
	empty, since := regime.unavailable(item)
	if empty {
		budget = noEndpointRequestTTL
	}
	if budget <= 0 {
		return false
	}

	chargeFrom := item.EnqueueTime()
	if since.After(chargeFrom) {
		chargeFrom = since
	}
	return !now.Before(chargeFrom.Add(budget))
}

// expiryError builds the error accompanying an expiry eviction, wrapping the sentinels that callers match on. The
// no-endpoint regime adds `types.ErrNoEndpoints` so the eviction classifies as genuine unavailability.
func expiryError(poolEmpty bool) error {
	if poolEmpty {
		return fmt.Errorf("%w: %w: %w", types.ErrEvicted, types.ErrTTLExpired, types.ErrNoEndpoints)
	}
	return fmt.Errorf("%w: %w", types.ErrEvicted, types.ErrTTLExpired)
}

// shutdown handles the graceful termination of the processor, ensuring all pending items (in channel and queues) are
// Finalized.
func (p *Processor) shutdown() {
	p.shutdownOnce.Do(func() {
		p.isShuttingDown.Store(true)
		p.logger.V(logutil.DEFAULT).Info("Processor shutting down.")

	DrainLoop: // Drain the enqueueChan to finalize buffered items.
		for {
			select {
			case item := <-p.enqueueChan:
				if item == nil {
					continue
				}
				// Finalize buffered items.
				p.finalizeAndRecordDrop(item, fmt.Errorf("%w: %w", types.ErrRejected, types.ErrFlowControllerNotRunning))
				item.ReleaseRequestBody()
			default:
				break DrainLoop
			}
		}
		// We do not close enqueueChan because external goroutines (Controller) send on it.
		// The channel will be garbage collected when the processor terminates.
		p.evictAll()
		p.flushDropSummary()
	})
}

// evictAll drains all queues, finalizes every item, and releases their memory.
func (p *Processor) evictAll() {
	processFn := func(managedQ contracts.ManagedQueue, logger logr.Logger) {
		key := managedQ.FlowQueueAccessor().FlowKey()
		removedItems := managedQ.Drain()

		errShutdown := fmt.Errorf("%w: %w", types.ErrEvicted, types.ErrFlowControllerNotRunning)
		for _, i := range removedItems {
			item, ok := i.(*FlowItem)
			if !ok {
				logger.Error(fmt.Errorf("internal error: unexpected type %T", i),
					"Panic condition detected during shutdown", "flowKey", key)
				continue
			}

			// The per-request log is emitted by EnqueueAndWait when it unblocks.
			p.finalizeAndRecordDrop(item, errShutdown)
			item.ReleaseRequestBody()
		}
	}
	p.processAllQueuesConcurrently("evictAll", processFn)
}

// finalizeAndRecordDrop finalizes item with err and counts the outcome actually stored. Finalization is idempotent
// (sync.Once), so when the controller goroutine finalizes the same item concurrently (e.g. a TTL expiry racing the
// processor's capacity rejection), the winner's outcome is the one counted.
func (p *Processor) finalizeAndRecordDrop(item *FlowItem, err error) {
	item.FinalizeWithError(err)
	p.recordDrop(item.FinalState().Outcome)
}

func (p *Processor) recordDrop(outcome types.QueueOutcome) {
	if outcome == types.QueueOutcomeDispatched {
		return
	}
	p.dropCounts[outcome].Add(1)
}

func (p *Processor) flushDropSummary() {
	var total uint64
	counts := make(map[string]uint64)
	for i := range p.dropCounts {
		if c := p.dropCounts[i].Swap(0); c > 0 {
			total += c
			counts[types.QueueOutcome(i).String()] = c
		}
	}
	if total > 0 {
		p.logger.V(logutil.DEFAULT).Info("Flow control request drop summary",
			"poolName", p.poolName,
			"totalDropped", total,
			"counts", counts)
	}
}

// processAllQueuesConcurrently iterates over all queues in all priority bands and executes the given
// `processFn` for each queue using a dynamically sized worker pool.
func (p *Processor) processAllQueuesConcurrently(
	ctxName string,
	processFn func(mq contracts.ManagedQueue, logger logr.Logger),
) {
	logger := p.logger.WithName(ctxName)

	type resolvedQueue struct {
		mq     contracts.ManagedQueue
		logger logr.Logger
	}

	// Phase 1: Collect all queues and resolve ManagedQueue handles in one pass.
	// This avoids holding registry locks while processing, and allows us to determine the optimal number of workers.
	var resolvedQueues []resolvedQueue
	for _, priority := range p.registry.AllOrderedPriorityLevels() {
		band, err := p.registry.PriorityBandAccessor(priority)
		if err != nil {
			logger.Error(err, "Failed to get PriorityBandAccessor", "priority", priority)
			continue
		}
		band.IterateQueues(func(queue flowcontrol.FlowQueueAccessor) bool {
			key := queue.FlowKey()
			mq, err := p.registry.ManagedQueue(key)
			if err != nil {
				logger.V(logutil.DEBUG).Info("Skipping queue; ManagedQueue no longer resolvable",
					"flowKey", key, "err", err)
				return true
			}
			resolvedQueues = append(resolvedQueues, resolvedQueue{
				mq: mq,
				logger: logger.WithValues(
					"flowKey", key,
					"flowID", key.ID,
					"flowPriority", key.Priority),
			})
			return true
		})
	}

	if len(resolvedQueues) == 0 {
		return
	}

	// Phase 2: Determine the optimal number of workers.
	numWorkers := min(maxCleanupWorkers, len(resolvedQueues))

	// Phase 3: Create a worker pool to process the resolved queues.
	tasks := make(chan resolvedQueue)

	var wg sync.WaitGroup
	for range numWorkers {
		wg.Go(func() {
			defer utilruntime.HandleCrashWithLogger(logger)
			for task := range tasks {
				processFn(task.mq, task.logger)
			}
		})
	}

	// Feed the channel with all the queues to be processed.
	for _, task := range resolvedQueues {
		tasks <- task
	}
	close(tasks) // Close the channel to signal workers to exit.
	wg.Wait()    // Wait for all workers to finish.
}
