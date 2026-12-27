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

package registry

import (
	"context"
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
	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/internal/policyguard"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/queue"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

// occupancyStats holds lock-free aggregated occupancy counters for one aggregation scope: a single priority band, or
// the registry-wide totals. Each managedQueue applies its measured mutation deltas to its band's counters and the
// registry totals directly, via pointers captured at construction.
// The counters never go negative: deltas are measured from queue-reported stats (see managedQueue), and per-queue
// stats are non-negative by construction. Readers rely on this to cast to uint64.
type occupancyStats struct {
	byteSize atomic.Int64
	len      atomic.Int64
}

// add applies a measured mutation delta to both counters.
func (s *occupancyStats) add(lenDelta, byteSizeDelta int64) {
	s.len.Add(lenDelta)
	s.byteSize.Add(byteSizeDelta)
}

// flowState tracks the lifecycle and usage of a specific flow instance.
type flowState struct {
	leasedState
	key flowcontrol.FlowKey

	// initialized ensures that the heavy-weight infrastructure provisioning (creating queues) happens exactly
	// once per flowState instance.
	// This prevents race conditions where multiple concurrent requests might attempt to provision the same flow
	// simultaneously.
	initialized sync.Once
	// initErr stores the result of the strictly-once initialization.
	// This allows concurrent waiters to see if the initialization failed.
	initErr error
}

// bandInitRetryInterval limits request-path retries of a panicking dynamic FairnessPolicy.NewState.
const bandInitRetryInterval = time.Second

type bandInitFailure struct {
	err     error
	retryAt time.Time
	logged  bool
}

// priorityBandState tracks the lifecycle state for a dynamically provisioned priority band.
type priorityBandState struct {
	leasedState
	priority int
}

// FlowRegistry is the concrete implementation of the contracts.FlowRegistry interface.
//
// The FlowRegistry manages the mapping between abstract FlowKeys and their concrete managed queues. It serves as the
// single source of truth for flow control configuration and lifecycle management.
//
// # Concurrency Model
//
// The registry employs a split concurrency model to maximize throughput:
//  1. Request Hot Path (Flows): Uses lock-free atomic tracking and sync.Map for high-frequency operations
//     (Connect/Release). This allows request processing to proceed without contention from the garbage collector or
//     other flows.
//  2. Administrative Path (Topology): Uses mutex-based synchronization (fr.mu) for infrequent operations such as
//     scaling, configuration updates, or dynamic priority band provisioning.
type FlowRegistry struct {
	// --- Immutable dependencies (set at construction) ---
	config *Config
	logger logr.Logger
	clock  clock.WithTicker

	// --- Lock-free / Concurrent state (hot path) ---

	// flowStates tracks all active flow instances, keyed by FlowKey.
	// Access to this map is lock-free; lifecycle management is handled via fine-grained per-flow mutexes.
	flowStates sync.Map // FlowKey -> *flowState

	// priorityBandStates tracks dynamically provisioned bands, keyed by priority (int)
	// sync.Map: one entry per priority, loaded by every new flow's band pin. GC or
	// ApplyDesiredPriorities can delete an entry, and a later pin stores it again. The pin itself never
	// takes fr.mu.
	priorityBandStates sync.Map // stores `int` -> *priorityBandState

	// totals aggregates occupancy across all priority bands, updated lock-free by every managedQueue.
	totals occupancyStats

	// priorityBands is the primary container for all managed queues.
	// We use sync.Map to allow lock-free lookups on the hot path (CapacitySnapshot) while enabling safe dynamic
	// addition of new priority bands.
	// Key: int (priority), Value: *priorityBand
	priorityBands sync.Map

	// liveRequestCapacity holds the latest sample published through contracts.DynamicCapacityReceiver.
	liveRequestCapacity atomic.Uint64

	// orderedPriorityLevels is a sorted list of active priority levels, published copy-on-write.
	// Writers (band provisioning and removal, serialized by fr.mu) build a fresh slice and swap the
	// pointer; a published slice is never mutated. Readers load the pointer and iterate the shared
	// slice directly, with no lock and no per-call copy on the dispatch hot path.
	orderedPriorityLevels atomic.Pointer[[]int]

	// --- Administrative state (protected by `mu`) ---

	mu sync.RWMutex

	// initialPriorities tracks priority bands provisioned at startup.
	// These are never removed by control-plane sync or garbage collection.
	initialPriorities map[int]struct{}

	// desiredPriorities tracks the most recent set of priority bands the control plane wants provisioned
	// (the last value applied via ApplyDesiredPriorities). Bands in this set are protected from garbage
	// collection: a desired band that is merely idle (no live flows) must not be reaped.
	desiredPriorities map[int]struct{}

	// bandInitFailures tracks dynamic bands whose latest FairnessPolicy.NewState panicked, so the
	// request path returns the cached panic error during backoff and logs once per episode.
	// Allocated lazily on panic. Protected by mu.
	bandInitFailures map[int]bandInitFailure

	// priorityBandUpdateCh carries desired priority topology updates from the control plane to the processor loop.
	priorityBandUpdateCh chan map[int]struct{}
}

var (
	_ contracts.FlowRegistry             = &FlowRegistry{}
	_ contracts.PriorityBandControlPlane = &FlowRegistry{}
	_ contracts.FlowRegistryBackground   = &FlowRegistry{}
	_ contracts.DynamicCapacityReceiver  = &FlowRegistry{}
)

// SetLiveRequestCapacity implements contracts.DynamicCapacityReceiver: it publishes the pool's
// live intake request capacity for the capacity limits left unset in the configuration.
func (fr *FlowRegistry) SetLiveRequestCapacity(capacity uint64) {
	fr.liveRequestCapacity.Store(capacity)
}

// resolveCapacityRequests resolves the global request-count capacity limit: the configured value
// when set, else the published live intake capacity, else the configured value (zero, unlimited).
func (fr *FlowRegistry) resolveCapacityRequests(configured uint64) uint64 {
	if configured > 0 {
		return configured
	}
	if live := fr.liveRequestCapacity.Load(); live > 0 {
		return live
	}
	return configured
}

// RegistryOption allows configuring the `FlowRegistry` during initialization.
type RegistryOption func(*FlowRegistry)

// withClock sets the clock abstraction for deterministic testing.
// test-only
func withClock(clk clock.WithTickerAndDelayedExecution) RegistryOption {
	return func(fr *FlowRegistry) {
		if clk != nil {
			fr.clock = clk
		}
	}
}

// NewFlowRegistry creates and initializes a new `FlowRegistry` instance.
func NewFlowRegistry(config *Config, logger logr.Logger, opts ...RegistryOption) *FlowRegistry {
	cfg := config.Clone()
	fr := &FlowRegistry{
		config:               cfg,
		logger:               logger.WithName("flow-registry"),
		initialPriorities:    make(map[int]struct{}),
		desiredPriorities:    make(map[int]struct{}),
		priorityBandUpdateCh: make(chan map[int]struct{}, 1),
	}
	fr.orderedPriorityLevels.Store(&[]int{})

	for _, opt := range opts {
		opt(fr)
	}
	if fr.clock == nil {
		fr.clock = &clock.RealClock{}
	}

	for prio, bandConfig := range cfg.PriorityBands {
		fr.initialPriorities[prio] = struct{}{}
		fr.initPriorityBand(bandConfig, bandConfig.FairnessPolicy.NewState(context.Background()))
	}

	fr.logger.V(logging.DEFAULT).Info("FlowRegistry initialized successfully",
		"orderedPriorities", fr.AllOrderedPriorityLevels())
	return fr
}

// RunMaintenanceLoop applies priority band updates and runs registry GC until ctx is cancelled.
// Production uses the Processor loop; this helper supports tests that run without a FlowController.
func (fr *FlowRegistry) RunMaintenanceLoop(ctx context.Context) {
	gcTicker := fr.clock.NewTicker(fr.config.FlowGCTimeout)
	defer gcTicker.Stop()
	updateCh := fr.PriorityBandUpdateChannel()
	for {
		select {
		case <-ctx.Done():
			return
		case desired := <-updateCh:
			fr.ApplyDesiredPriorities(desired)
		case <-gcTicker.C():
			fr.ExecuteGCCycle()
		}
	}
}

// SubmitDesiredPriorities queues a priority band topology update for the processor loop.
// Stale pending updates are dropped so only the latest desired state is retained.
func (fr *FlowRegistry) SubmitDesiredPriorities(desired map[int]struct{}) {
	if desired == nil {
		desired = map[int]struct{}{}
	}
	desiredCopy := make(map[int]struct{}, len(desired))
	for priority := range desired {
		desiredCopy[priority] = struct{}{}
	}

	// Drain any stale pending update so only the latest state is queued.
	select {
	case <-fr.priorityBandUpdateCh:
	default:
	}

	// After draining, the channel always has capacity; this send never blocks.
	fr.priorityBandUpdateCh <- desiredCopy
}

// PriorityBandUpdateChannel returns the channel carrying desired priority topology updates.
func (fr *FlowRegistry) PriorityBandUpdateChannel() <-chan map[int]struct{} {
	return fr.priorityBandUpdateCh
}

// FlowGCTimeout returns the interval between registry garbage collection cycles.
func (fr *FlowRegistry) FlowGCTimeout() time.Duration {
	return fr.config.FlowGCTimeout
}

// ApplyDesiredPriorities provisions missing priority bands and removes idle bands no longer desired.
// It is invoked by the Processor maintenance loop.
func (fr *FlowRegistry) ApplyDesiredPriorities(desired map[int]struct{}) {
	var panicLogs []bandPanicLog
	defer func() {
		for _, l := range panicLogs {
			policyguard.Log(fr.logger, l.r, contracts.FairnessPolicyExtensionPoint, l.name, l.stack)
		}
	}()
	fr.mu.Lock()
	defer fr.mu.Unlock()

	// Record the desired set so GC (and any other deletion path) does not reap a band the control plane
	// still wants. Store a defensive copy: SubmitDesiredPriorities crosses goroutine boundaries and direct
	// callers may retain or mutate their map after the call.
	desiredCopy := make(map[int]struct{}, len(desired))
	for priority := range desired {
		desiredCopy[priority] = struct{}{}
	}
	fr.desiredPriorities = desiredCopy
	for priority := range fr.bandInitFailures {
		if _, ok := desiredCopy[priority]; !ok {
			delete(fr.bandInitFailures, priority)
		}
	}

	for priority := range desiredCopy {
		if _, ok := fr.config.PriorityBands[priority]; !ok {
			if l, _ := fr.provisionPriorityBandLocked(priority); l.r != nil {
				panicLogs = append(panicLogs, l)
			}
		}
	}

	// Remove bands that are no longer protected (neither static nor desired) once they are idle.
	for priority := range fr.config.PriorityBands {
		if fr.isBandProtectedLocked(priority) {
			continue
		}
		if !fr.isPriorityBandIdle(priority) {
			continue
		}
		// Cheap best-effort guard against tearing down a band that just became active. Holding fr.mu does
		// not actually exclude a concurrent pin: pinLeasedResource is lock-free and never takes fr.mu. The
		// removal is safe regardless, since pinLeasedResource's stale-object protection backs off a racing
		// pin and the priority-0 fallback plus the next reconcile/GC cycle self-heal.
		if val, ok := fr.priorityBandStates.Load(priority); ok {
			if val.(*priorityBandState).isActive() {
				continue
			}
		}
		fr.priorityBandStates.Delete(priority)
		fr.cleanupPriorityBandResourcesLocked(priority)
	}
}

// ExecuteGCCycle runs a single registry garbage collection cycle.
func (fr *FlowRegistry) ExecuteGCCycle() {
	fr.logger.V(logging.DEBUG).Info("Starting periodic GC scan")
	fr.gcFlows()
	fr.gcPriorityBands()
}

// --- `contracts.FlowRegistryDataPlane` Implementation ---

// WithConnection establishes a managed session for the specified flow.
//
// It guarantees that the flow's associated resources are pinned and valid for the duration of the provided callback fn.
// This method relies on an atomic leasing mechanism, ensuring that active flows are never garbage collected while
// requests are in flight.
//
// If the flow does not exist, it is provisioned on first use. The priority band must already be
// provisioned or desired by the control plane: a desired band whose FairnessPolicy.NewState panicked
// is retried after a short backoff and returns the panic error while panics continue.
//
// When a NEW flow is created, this method also increments the corresponding priority band's lease count,
// establishing the invariant: bandState.leaseCount = number of active flows at this priority.
func (fr *FlowRegistry) WithConnection(key flowcontrol.FlowKey, fn func(conn contracts.ActiveFlowConnection) error) error {
	if key.ID == "" {
		return contracts.ErrFlowIDEmpty
	}
	// 1. Acquire lease: Pin the flow state in memory.
	state, isNewFlow := pinLeasedResource(
		&fr.flowStates,
		key,
		func() *flowState { return &flowState{key: key} },
		fr.clock,
	)
	if isNewFlow {
		// If this is a newly created flow, increment the band's lease count.
		// Band leases track the number of active *flows* (not requests).
		// Every flow in the map holds exactly one band lease.
		pinLeasedResource(
			&fr.priorityBandStates,
			key.Priority,
			func() *priorityBandState { return &priorityBandState{priority: key.Priority} },
			fr.clock,
		)
	}
	// Read the clock when the lease is released, not when the defer is set up.
	defer func() { state.unpin(fr.clock.Now()) }()

	// 2. Flow provisioning: Ensure physical resources exist.
	// We use sync.Once to ensure we only pay the initialization cost exactly once per flowState object.
	state.initialized.Do(func() {
		state.initErr = fr.ensureFlowInfrastructure(key)
	})

	if state.initErr != nil {
		// If provisioning failed, this state object is invalid.
		// We remove it from the map so that subsequent requests will attempt to create a fresh state object.
		// Another holder of this state may already have removed it and a newer state may have taken its
		// place, so remove only this one.
		fr.flowStates.CompareAndDelete(key, state)

		// Release the band lease if we created the flow.
		if isNewFlow {
			if bandVal, ok := fr.priorityBandStates.Load(key.Priority); ok {
				bandVal.(*priorityBandState).unpin(fr.clock.Now())
			}
		}

		return state.initErr
	}

	// 3. Execute callback.
	// The flow lease is held throughout the execution of fn, preventing GC.
	return fn(&connection{registry: fr, key: key})
}

// ensureFlowInfrastructure guarantees that the Priority Band exists and that the flow's queue is synchronized.
//
// NOTE: The caller (WithConnection) must already hold a lease on the priority band to prevent GC during this operation.
func (fr *FlowRegistry) ensureFlowInfrastructure(key flowcontrol.FlowKey) error {
	// buildFlowComponents validates that the priority band exists (returning ErrPriorityBandNotFound if not)
	// under the same read lock it uses to read the topology, so a single acquisition covers both.
	fr.mu.RLock()
	policy, q, err := fr.buildFlowComponents(key)
	var (
		cachedErr   error
		shouldRetry bool
	)
	if err != nil {
		if _, desired := fr.desiredPriorities[key.Priority]; desired {
			if fail, failed := fr.bandInitFailures[key.Priority]; failed && fail.err != nil && fr.clock.Now().Before(fail.retryAt) {
				cachedErr = fail.err
			} else {
				shouldRetry = true
			}
		}
	}
	fr.mu.RUnlock()

	if cachedErr != nil {
		return cachedErr
	}
	if shouldRetry {
		policy, q, err = fr.retryDesiredBandProvisioning(key)
	}

	if err != nil {
		return err
	}

	fr.synchronizeFlow(key, policy, q)

	fr.logger.V(logging.DEBUG).Info("Provisioned flow infrastructure", "flowKey", key)
	return nil
}

// retryDesiredBandProvisioning retries FairnessPolicy.NewState outside fr.mu after a backoff
// window, reserving the window under fr.mu so concurrent requests do not stampede NewState.
func (fr *FlowRegistry) retryDesiredBandProvisioning(
	key flowcontrol.FlowKey,
) (flowcontrol.OrderingPolicy, contracts.SafeQueue, error) {
	fr.mu.Lock()
	policy, q, err := fr.buildFlowComponents(key)
	if err == nil {
		fr.mu.Unlock()
		return policy, q, nil
	}
	if _, stillDesired := fr.desiredPriorities[key.Priority]; !stillDesired {
		fr.mu.Unlock()
		return nil, nil, err
	}
	now := fr.clock.Now()
	fail := fr.bandInitFailures[key.Priority]
	if fail.err != nil && now.Before(fail.retryAt) {
		fr.mu.Unlock()
		return nil, nil, fail.err
	}
	if fr.bandInitFailures == nil {
		fr.bandInitFailures = make(map[int]bandInitFailure)
	}
	captureStack := !fail.logged
	fail.retryAt = now.Add(bandInitRetryInterval)
	fr.bandInitFailures[key.Priority] = fail
	newBand := *fr.config.bandTemplate(key.Priority)
	newBand.Priority = key.Priority
	fr.mu.Unlock()

	policyState, panicLog, provErr := callFairnessNewState(newBand.FairnessPolicy, captureStack)
	if provErr != nil {
		shouldLog := false
		fr.mu.Lock()
		if _, stillDesired := fr.desiredPriorities[key.Priority]; stillDesired {
			if _, exists := fr.config.PriorityBands[key.Priority]; !exists {
				shouldLog = fr.recordBandInitFailureLocked(key.Priority, provErr, fr.clock.Now())
			}
		}
		fr.mu.Unlock()
		if shouldLog && panicLog.r != nil {
			policyguard.Log(fr.logger, panicLog.r, contracts.FairnessPolicyExtensionPoint, panicLog.name, panicLog.stack)
		}
		return nil, nil, provErr
	}

	fr.mu.Lock()
	if _, stillDesired := fr.desiredPriorities[key.Priority]; stillDesired {
		if _, exists := fr.config.PriorityBands[key.Priority]; !exists {
			fr.config.PriorityBands[key.Priority] = &newBand
			fr.priorityBandStates.LoadOrStore(key.Priority, &priorityBandState{
				priority: key.Priority,
			})
			fr.initPriorityBand(&newBand, policyState)
			fr.logger.V(logging.DEFAULT).Info("Dynamically added priority band", "priority", key.Priority)
		}
		delete(fr.bandInitFailures, key.Priority)
	}
	policy, q, err = fr.buildFlowComponents(key)
	fr.mu.Unlock()
	return policy, q, err
}

func (fr *FlowRegistry) recordBandInitFailureLocked(priority int, err error, now time.Time) bool {
	if fr.bandInitFailures == nil {
		fr.bandInitFailures = make(map[int]bandInitFailure)
	}
	first := !fr.bandInitFailures[priority].logged
	fr.bandInitFailures[priority] = bandInitFailure{
		err:     err,
		retryAt: now.Add(bandInitRetryInterval),
		logged:  true,
	}
	return first
}

// provisionPriorityBandLocked provisions a new priority band. The caller must hold fr.mu and emit
// any returned bandPanicLog (when r is non-nil) after releasing it. When FairnessPolicy.NewState
// panics, it leaves the band unprovisioned so a later reconcile or request retries without
// exposing a nil policy state.
func (fr *FlowRegistry) provisionPriorityBandLocked(priority int) (bandPanicLog, error) {
	if _, ok := fr.config.PriorityBands[priority]; ok {
		return bandPanicLog{}, nil
	}

	alreadyLogged := fr.bandInitFailures[priority].logged
	if !alreadyLogged {
		fr.logger.V(logging.DEFAULT).Info("Provisioning priority band from control plane", "priority", priority)
	}

	newBand := *fr.config.bandTemplate(priority)
	newBand.Priority = priority
	fr.config.PriorityBands[priority] = &newBand
	panicLog, err := fr.addPriorityBandLocked(priority, !alreadyLogged)
	if err != nil {
		delete(fr.config.PriorityBands, priority)
		if !fr.recordBandInitFailureLocked(priority, err, fr.clock.Now()) {
			panicLog = bandPanicLog{}
		}
		return panicLog, err
	}

	fr.priorityBandStates.LoadOrStore(priority, &priorityBandState{
		priority: priority,
	})
	delete(fr.bandInitFailures, priority)
	return bandPanicLog{}, nil
}

// ensurePriorityBand provisions a new priority band for tests and legacy callers.
func (fr *FlowRegistry) ensurePriorityBand(priority int) error {
	var panicLog bandPanicLog
	defer func() {
		if panicLog.r != nil {
			policyguard.Log(fr.logger, panicLog.r, contracts.FairnessPolicyExtensionPoint, panicLog.name, panicLog.stack)
		}
	}()
	fr.mu.Lock()
	defer fr.mu.Unlock()

	var err error
	panicLog, err = fr.provisionPriorityBandLocked(priority)
	return err
}

func (fr *FlowRegistry) isPriorityBandIdle(priority int) bool {
	val, ok := fr.priorityBandStates.Load(priority)
	if !ok {
		return true
	}
	return !val.(*priorityBandState).isActive()
}

// isBandProtectedLocked reports whether a priority band must never be garbage collected.
// A band is protected if it was provisioned at startup (initialPriorities) or is currently
// desired by the control plane (desiredPriorities). Protected bands persist even while idle.
// The caller must hold fr.mu.
func (fr *FlowRegistry) isBandProtectedLocked(priority int) bool {
	if _, static := fr.initialPriorities[priority]; static {
		return true
	}
	_, desired := fr.desiredPriorities[priority]
	return desired
}

// --- Statistics ---

// CapacitySnapshot implements the contract's admission-path capacity read. Capacities are read without a lock
// because band configuration and the global limits are immutable once published.
func (fr *FlowRegistry) CapacitySnapshot(priority int) (contracts.CapacitySnapshot, error) {
	val, ok := fr.priorityBands.Load(priority)
	if !ok {
		return contracts.CapacitySnapshot{}, fmt.Errorf("failed to get capacity snapshot for priority %d: %w",
			priority, contracts.ErrPriorityBandNotFound)
	}
	band := val.(*priorityBand)
	return contracts.CapacitySnapshot{
		Band:               band.capacityDimension(fr.liveRequestCapacity.Load()),
		Global:             fr.globalCapacityDimension(),
		MaxBytesPerFlow:    band.config.MaxBytesPerFlow,
		MaxRequestsPerFlow: band.config.MaxRequestsPerFlow,
	}, nil
}

// globalCapacityDimension returns the registry-wide occupancy against the configured global limits.
func (fr *FlowRegistry) globalCapacityDimension() contracts.CapacityDimension {
	return contracts.CapacityDimension{
		Len:              clamp.Uint64(fr.totals.len.Load()),
		ByteSize:         clamp.Uint64(fr.totals.byteSize.Load()),
		CapacityRequests: fr.resolveCapacityRequests(fr.config.MaxRequests),
		CapacityBytes:    fr.config.MaxBytes,
	}
}

// AggregateStats is a near-consistent snapshot of occupancy and configured capacities, globally and per priority
// band.
type AggregateStats struct {
	Global          contracts.CapacityDimension
	PerPriorityBand map[int]contracts.CapacityDimension
}

// Stats returns an AggregateStats snapshot. It ranges over all bands and allocates the result, so it serves tests
// and debugging; per-request paths read CapacitySnapshot instead.
func (fr *FlowRegistry) Stats() AggregateStats {
	stats := AggregateStats{
		Global:          fr.globalCapacityDimension(),
		PerPriorityBand: make(map[int]contracts.CapacityDimension),
	}
	fr.priorityBands.Range(func(key, value any) bool {
		stats.PerPriorityBand[key.(int)] = value.(*priorityBand).capacityDimension(fr.liveRequestCapacity.Load())
		return true
	})
	return stats
}

// --- Garbage Collection ---

// gcFlows removes idle flows.
func (fr *FlowRegistry) gcFlows() {
	deletedFlows := collectLeasedResources[flowcontrol.FlowKey, *flowState](
		&fr.flowStates,
		fr.config.FlowGCTimeout,
		fr.clock,
	)

	if len(deletedFlows) > 0 {
		keysToClean := make([]flowcontrol.FlowKey, 0, len(deletedFlows))
		for _, v := range deletedFlows {
			fr.logger.V(logging.VERBOSE).Info("Garbage collecting flow", "flowKey", v.key, "becameIdleAt", v.becameIdleAt)
			// Release the band lease.
			// Every flow in the map holds exactly one band lease.
			if bandVal, ok := fr.priorityBandStates.Load(v.key.Priority); ok {
				bandVal.(*priorityBandState).unpin(fr.clock.Now())
			}
			keysToClean = append(keysToClean, v.key)
		}

		fr.cleanupFlowResources(keysToClean)

		// Prune the flows' metric series. Fairness IDs come from client input, so without pruning the
		// per-flow metric vectors grow monotonically with every fairness ID ever observed. Done after
		// cleanupFlowResources, on a separate goroutine: DeletePartialMatch scans whole metric vectors,
		// which must not run under the registry write lock or on the Processor loop that runs GC.
		go func() {
			defer utilruntime.HandleCrashWithLogger(fr.logger)
			for _, key := range keysToClean {
				metrics.DeleteFlowControlFlowSeries(key.ID, strconv.Itoa(key.Priority))
			}
		}()
	}
}

// cleanupFlowResources removes queue resources for the specified flows.
func (fr *FlowRegistry) cleanupFlowResources(keys []flowcontrol.FlowKey) {
	fr.mu.Lock() // Exclusive lock to prevent race with ensureFlowInfrastructure.
	defer fr.mu.Unlock()

	for _, key := range keys {
		if _, exists := fr.flowStates.Load(key); exists {
			continue // 'Zombie' flow
		}
		fr.deleteFlow(key)
	}
}

// gcPriorityBands removes idle priority bands.
func (fr *FlowRegistry) gcPriorityBands() {
	deletedBands := collectLeasedResources[int, *priorityBandState](
		&fr.priorityBandStates,
		fr.config.PriorityBandGCTimeout,
		fr.clock,
	)

	if len(deletedBands) > 0 {
		keysToClean := make([]int, 0, len(deletedBands))
		for _, v := range deletedBands {
			fr.logger.V(logging.VERBOSE).Info("Garbage collecting priority band",
				"priority", v.priority, "becameIdleAt", v.becameIdleAt)
			keysToClean = append(keysToClean, v.priority)
		}
		fr.cleanupPriorityBandResources(keysToClean)
	}
}

// cleanupPriorityBandResources removes priority band configuration and resources from the registry.
func (fr *FlowRegistry) cleanupPriorityBandResources(priorities []int) {
	fr.mu.Lock()
	defer fr.mu.Unlock()
	for _, priority := range priorities {
		fr.cleanupPriorityBandResourcesLocked(priority)
	}
}

// cleanupPriorityBandResourcesLocked performs the physical cleanup of a priority band.
// The caller must hold fr.mu exclusively.
func (fr *FlowRegistry) cleanupPriorityBandResourcesLocked(priority int) {
	// Zombie protection: verify band was actually deleted from the state map.
	if _, exists := fr.priorityBandStates.Load(priority); exists {
		return
	}

	// Protected bands (provisioned at startup or still desired by the control plane) are never collected.
	// The transient band state is already gone, leaving the band in its provisioned state; a later request
	// re-pins it. This is the single chokepoint that shields protected bands from every deletion path.
	if fr.isBandProtectedLocked(priority) {
		return
	}

	delete(fr.config.PriorityBands, priority)
	fr.priorityBands.Delete(priority)

	// Copy-on-write: the published slice is shared with lock-free readers and must not be mutated.
	updated := slices.DeleteFunc(slices.Clone(*fr.orderedPriorityLevels.Load()), func(p int) bool { return p == priority })
	fr.orderedPriorityLevels.Store(&updated)

	fr.logger.V(logging.DEFAULT).Info("Successfully deleted priority band", "priority", priority)
}

// --- Internal Helpers ---

// buildFlowComponents instantiates the plugin components (ordering policy and queue) for a new flow instance.
// It creates a distinct queue instance to ensure state isolation.
func (fr *FlowRegistry) buildFlowComponents(
	key flowcontrol.FlowKey,
) (flowcontrol.OrderingPolicy, contracts.SafeQueue, error) {
	bandConfig, ok := fr.config.PriorityBands[key.Priority]
	if !ok {
		return nil, nil, fmt.Errorf("priority band %d not found: %w", key.Priority, contracts.ErrPriorityBandNotFound)
	}
	policy := queue.NewOrderingPolicy(bandConfig.OrderingPolicy)
	return policy, queue.New(policy), nil
}
