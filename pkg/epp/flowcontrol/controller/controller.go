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

package controller

import (
	"context"
	"errors"
	"fmt"
	"strconv"
	"sync"
	"time"

	"github.com/go-logr/logr"
	"k8s.io/utils/clock"
	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/controller/internal"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/crossreplica"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/types"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

// processor is the minimal internal interface that the FlowController requires from its worker.
type processor interface {
	Run(ctx context.Context)
	Submit(item *internal.FlowItem) error
	SubmitOrBlock(ctx context.Context, item *internal.FlowItem) error
}

// processorFactory defines the signature for creating a Processor.
type processorFactory func(
	ctx context.Context,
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
	reclamation *internal.ReclamationController,
) processor

var _ processor = &internal.Processor{}

// FlowController is the central, high-throughput engine of the Flow Control layer.
// It is the request-facing front end that hands each request to a single stateful worker (the Processor) and blocks
// until the request reaches a terminal outcome.
//
// Request Lifecycle Management:
//
//  1. Asynchronous Finalization (Controller-Owned): The Controller actively monitors the request Context
//     (TTL/Cancellation) in EnqueueAndWait. If the Context expires, the Controller immediately Finalizes the item and
//     unblocks the caller.
//  2. Synchronous Finalization (Processor-Owned): The Processor handles Dispatch, Capacity Rejection, and Shutdown.
//  3. Cleanup (Processor-Owned): The Processor periodically sweeps externally finalized items to reclaim capacity.
type FlowController struct {
	// --- Immutable dependencies (set at construction) ---

	config              *Config
	registry            contracts.FlowRegistryDataPlane
	flowRegistry        contracts.FlowRegistry
	registryBackground  contracts.FlowRegistryBackground
	saturationDetector  flowcontrol.SaturationDetector
	endpointCandidates  contracts.EndpointCandidates
	usageLimitPolicy    flowcontrol.UsageLimitPolicy
	bandSelectionPolicy flowcontrol.BandSelectionPolicy
	clock               clock.WithTicker
	logger              logr.Logger
	processorFactory    processorFactory
	processor           processor
	// dispatching is set when the band demand publisher runs, so peers count a dispatched request as band demand
	// until ReleaseDispatchReservation.
	dispatching *crossreplica.Dispatching

	publisherOnce  sync.Once
	startPublisher func()

	// --- Lifecycle state ---

	// parentCtx is the root context for the controller's lifecycle, established when NewFlowController is called.
	// It is the parent for all long-lived worker goroutines.
	parentCtx context.Context
}

// Deps groups the external FlowController build dependencies to construct a FlowController.
type Deps struct {
	Registry            contracts.FlowRegistry
	SaturationDetector  flowcontrol.SaturationDetector
	EndpointCandidates  contracts.EndpointCandidates
	UsageLimitPolicy    flowcontrol.UsageLimitPolicy
	BandSelectionPolicy flowcontrol.BandSelectionPolicy
	Clock               clock.WithTicker
	ProcessorFactory    processorFactory

	// InFlightEvictor enables demand-driven in-flight eviction when Config.EnableEviction is set.
	// Satisfied by *eviction.RequestEvictor. The FlowController registers the reclamation
	// controller's Confirm as the evictor's eviction-terminated listener.
	InFlightEvictor internal.InFlightEvictor

	// CrossReplica enables publishing this replica's queued work per priority band when its Syncer is set.
	CrossReplica CrossReplicaConfig

	// DeferCrossReplicaStart keeps the band demand publisher from running until StartCrossReplicaPublisher is
	// called, so a caller can start a shared CrossReplicaStarter after NewFlowController returns.
	DeferCrossReplicaStart bool
}

// NewFlowController creates and starts a new FlowController instance.
// The provided context governs the lifecycle of the controller and all its workers.
func NewFlowController(
	ctx context.Context,
	poolName string,
	config *Config,
	deps Deps,
) *FlowController {
	if deps.Clock == nil {
		deps.Clock = clock.RealClock{}
	}
	var registryBackground contracts.FlowRegistryBackground
	if bg, ok := deps.Registry.(contracts.FlowRegistryBackground); ok {
		registryBackground = bg
	}
	fc := &FlowController{
		config:              config,
		registry:            deps.Registry,
		flowRegistry:        deps.Registry,
		registryBackground:  registryBackground,
		saturationDetector:  deps.SaturationDetector,
		endpointCandidates:  deps.EndpointCandidates,
		usageLimitPolicy:    deps.UsageLimitPolicy,
		bandSelectionPolicy: deps.BandSelectionPolicy,
		clock:               deps.Clock,
		logger:              log.FromContext(ctx).WithName("flow-controller"),
		parentCtx:           ctx,
	}

	if deps.ProcessorFactory == nil {
		fc.processorFactory = func(
			ctx context.Context,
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
			reclamation *internal.ReclamationController,
		) processor {
			return internal.NewProcessor(
				ctx,
				poolName,
				registry,
				registryBackground,
				saturationDetector,
				endpointCandidates,
				usageLimitPolicy,
				bandSelectionPolicy,
				clock,
				noEndpointRequestTTL,
				cleanupSweepInterval,
				enqueueChannelBufferSize,
				logger,
				reclamation,
			)
		}
	} else {
		fc.processorFactory = deps.ProcessorFactory
	}

	// Demand-driven in-flight eviction is active only when both the config enables it and the
	// eviction plumbing was wired in. The reclamation controller's Confirm becomes the evictor's
	// eviction-terminated listener, closing the confirmation loop.
	var reclamation *internal.ReclamationController
	if config.EnableEviction && deps.InFlightEvictor != nil {
		reclamation = internal.NewReclamationController(
			internal.ReclamationConfig{
				MaxRevocationsPerDecision: config.MaxRevocationsPerDecision,
				ConfirmationGrace:         config.EvictionConfirmationGrace,
				ConfirmationTimeout:       config.EvictionConfirmationTimeout,
			},
			deps.InFlightEvictor,
			deps.Clock,
			fc.logger,
			poolName,
		)
		deps.InFlightEvictor.SetEvictionTerminatedListener(reclamation.Confirm)
		fc.logger.V(logutil.DEFAULT).Info("Demand-driven in-flight eviction enabled.",
			"maxRevocationsPerDecision", config.MaxRevocationsPerDecision,
			"confirmationGrace", config.EvictionConfirmationGrace,
			"confirmationTimeout", config.EvictionConfirmationTimeout)
	}

	// Construct a new worker, but do not start its goroutine yet.
	fc.processor = fc.processorFactory(
		fc.parentCtx,
		fc.flowRegistry,
		fc.registryBackground,
		fc.saturationDetector,
		fc.endpointCandidates,
		fc.usageLimitPolicy,
		fc.bandSelectionPolicy,
		fc.clock,
		fc.config.NoEndpointRequestTTL,
		fc.config.ExpiryCleanupInterval,
		fc.config.EnqueueChannelBufferSize,
		fc.logger,
		reclamation,
	)

	if cr := deps.CrossReplica; cr.Syncer != nil {
		publisher := crossreplica.NewPublisher(cr.Syncer, fc.flowRegistry, cr.Scope, poolName,
			cr.SyncInterval, cr.PublishTimeout, fc.clock)
		fc.dispatching = publisher.Dispatching()
		consumer, readsPeers := fc.usageLimitPolicy.(flowcontrol.PeerDemandConsumer)
		if readsPeers {
			consumer.SetPeerDemand(publisher.PeerDemand())
		}
		detector, detectorReadsPeers := fc.saturationDetector.(flowcontrol.PeerDemandConsumer)
		if detectorReadsPeers {
			detector.SetPeerDemand(publisher.PeerDemand())
		}
		if consumer, ok := fc.saturationDetector.(flowcontrol.DeploymentDemandConsumer); ok {
			for _, deployment := range consumer.DemandDeployments() {
				if deployment == cr.Scope {
					// Replicas that count each other's queues as load would all stop dispatching.
					fc.logger.Error(errors.New("the deployment is this EPP's own"),
						"The saturation detector does not count the requests waiting in the deployment.",
						"detector", fc.saturationDetector.TypedName(), "deployment", deployment)
					continue
				}
				consumer.SetDeploymentDemand(deployment, publisher.DeploymentDemand(deployment))
			}
		}
		fc.startPublisher = func() {
			if fc.parentCtx.Err() != nil {
				return
			}
			fc.logger.V(logutil.DEFAULT).Info("Starting the cross-replica band demand publisher.",
				"syncer", cr.Syncer.TypedName(), "scope", cr.Scope, "peerDemandConsumer", readsPeers,
				"saturationDetectorPeerDemandConsumer", detectorReadsPeers)
			go publisher.Run(fc.parentCtx)
		}
		if !deps.DeferCrossReplicaStart {
			fc.StartCrossReplicaPublisher()
		}
	} else {
		if _, ok := fc.usageLimitPolicy.(flowcontrol.PeerDemandConsumer); ok {
			fc.logger.Info("The usage limit policy reads peer demand, but flowControl.crossReplica is not set; "+
				"it acts on local state alone.", "policy", fc.usageLimitPolicy.TypedName())
		}
		if _, ok := fc.saturationDetector.(flowcontrol.PeerDemandConsumer); ok {
			fc.logger.Info("The saturation detector reads peer demand, but flowControl.crossReplica is not set; "+
				"it acts on local state alone.", "detector", fc.saturationDetector.TypedName())
		}
		if consumer, ok := fc.saturationDetector.(flowcontrol.DeploymentDemandConsumer); ok && len(consumer.DemandDeployments()) > 0 {
			fc.logger.Info("The saturation detector counts requests waiting in other EPP deployments, but "+
				"flowControl.crossReplica is not set; it counts none.",
				"detector", fc.saturationDetector.TypedName(), "deployments", consumer.DemandDeployments())
		}
	}

	fc.logger.V(logutil.DEFAULT).Info("Starting the Processor.")

	go fc.processor.Run(fc.parentCtx)

	return fc
}

// StartCrossReplicaPublisher starts the cross-replica band demand publisher on the controller's lifecycle context
// when cross-replica syncing is configured. Calling it more than once or when cross-replica syncing is disabled
// is a no-op.
func (fc *FlowController) StartCrossReplicaPublisher() {
	if fc.startPublisher == nil {
		return
	}
	fc.publisherOnce.Do(fc.startPublisher)
}

// EnqueueAndWait is the primary, synchronous entry point to the Flow Control system. It submits a request and blocks
// until the request reaches a terminal outcome (dispatched, rejected, or evicted).
//
// When the configured saturation detector implements DispatchReservationTracker, a dispatched request holds a
// reservation on it. The caller must call ReleaseDispatchReservation once the request's in-flight load is published,
// or the detector keeps counting the request.
//
// # Design Rationale: The Synchronous Model
//
// This blocking model is deliberately chosen for its simplicity and robustness, especially in the context of Envoy
// External Processing (ext_proc), which operates on a stream-based protocol.
//
//   - ext_proc Alignment: A single goroutine typically manages the stream for a given HTTP request.
//     EnqueueAndWait fits this perfectly: the request-handling goroutine calls it, blocks, and upon return, has a
//     definitive outcome to act upon.
//   - Simplified State Management: The state of a "waiting" request is implicitly managed by the blocked goroutine's
//     stack and its Context. The system only needs to signal this specific goroutine to unblock it.
//   - Direct Backpressure: If queues are full, EnqueueAndWait returns an error immediately, providing direct
//     backpressure to the caller.
func (fc *FlowController) EnqueueAndWait(
	ctx context.Context,
	req flowcontrol.FlowControlRequest,
) (types.QueueOutcome, error) {
	reqBytes := req.ByteSize()
	isResumed := req.Resumed()

	// Capture the logical enqueue time before acquiring the flow. The band's TTL is only available
	// from the acquired connection, but time spent acquiring it still counts against the queue budget.
	enqueueTime := fc.clock.Now()

	// 2. Acquire a lease for the Flow.
	// We hold this lease for the entire duration of the request (Distribution + Queueing).
	flowKey, err := fc.withConnectionWithFallback(req, func(conn contracts.ActiveFlowConnection, effectiveReq flowcontrol.FlowControlRequest) error {
		effectiveFlowKey := effectiveReq.FlowKey()
		priority := strconv.Itoa(effectiveFlowKey.Priority)
		queue := metrics.TrackFlowControlQueue(
			effectiveFlowKey.ID, priority,
			effectiveReq.InferencePoolName(),
			effectiveReq.ModelName(), effectiveReq.TargetModelName(), reqBytes)
		defer queue.Stop()
		if isResumed {
			metrics.IncFlowControlResumedQueueSize(priority, effectiveReq.InferencePoolName())
			defer metrics.DecFlowControlResumedQueueSize(priority, effectiveReq.InferencePoolName())
		}

		bandDefaultRequestTTL, bandDefaultRequestTTLSet := conn.DefaultRequestTTL()
		reqCtx, cancel, saturationTTL := fc.createRequestContext(
			ctx, effectiveReq, bandDefaultRequestTTL, bandDefaultRequestTTLSet, enqueueTime,
		)
		defer cancel()

		select { // Non-blocking check on controller lifecycle.
		case <-fc.parentCtx.Done():
			return fmt.Errorf("%w: %w", types.ErrRejected, types.ErrFlowControllerNotRunning)
		default:
		}

		// Attempt to distribute the request once, passing the active connection.
		// effectiveReq carries the fallback flow key when the requested band was not provisioned, so the
		// item is enqueued under the band that was actually leased.
		item, err := fc.tryDistribution(reqCtx, effectiveReq, enqueueTime, saturationTTL, conn)
		if err != nil {
			// Distribution failed terminally (e.g., context cancelled during blocking submit).
			// The item has already been finalized by tryDistribution, and err is its finalized error.
			return err
		}

		// Distribution was successful; ownership of the item has been transferred to a processor.
		// Now, we block here in awaitFinalization until the request is finalized by either the processor (e.g., dispatched,
		// rejected) or the controller itself (e.g., caller's context cancelled/TTL expired).
		return fc.awaitFinalization(reqCtx, item)
	})

	// Every finalization path wraps a family sentinel. An error without one comes from the lease machinery
	// (e.g. connection failure before the closure ran), which is pre-queue by definition; OutcomeFromError already
	// classified it RejectedOther, so only the error needs the family wrap.
	finalOutcome, ok := types.OutcomeFromError(err)
	if !ok {
		err = fmt.Errorf("%w: %w", types.ErrRejected, err)
	}

	if finalOutcome == types.QueueOutcomeDispatched && fc.dispatching != nil {
		fc.dispatching.Add(req.ID(), flowKey.Priority)
	}
	if finalOutcome != types.QueueOutcomeDispatched {
		fc.logger.V(logutil.VERBOSE).Info("Request dropped",
			"requestID", req.ID(), "flowKey", flowKey, "outcome", finalOutcome, "err", err)
	}

	priorityStr := strconv.Itoa(flowKey.Priority)
	metrics.IncFlowControlRequestsTotal(finalOutcome.String(), priorityStr, req.InferencePoolName())
	if isResumed {
		metrics.IncFlowControlResumedRequestsTotal(finalOutcome.String(), priorityStr, req.InferencePoolName())
	}

	return finalOutcome, err
}

// ReleaseDispatchReservation marks the end of the gap between flow-control dispatch and
// publication by request lifecycle hooks.
func (fc *FlowController) ReleaseDispatchReservation(requestID string) {
	if fc.dispatching != nil {
		fc.dispatching.Remove(requestID)
	}
	if tracker, ok := fc.saturationDetector.(flowcontrol.DispatchReservationTracker); ok {
		tracker.ReleaseDispatch(requestID)
	}
}

// fallbackRequest wraps a FlowControlRequest to override its flow key, so a request that falls back to a different
// priority is enqueued under the band that was actually leased rather than its original (unprovisioned) band.
//
// Trade-off: downstream consumers see this wrapper, so item.OriginalRequest().FlowKey() reports the fallback
// priority rather than the requested one — despite the method name. This is intentional, since the item must be
// leased, distributed, and enqueued consistently at the fallback priority. The originally requested priority
// therefore survives only in the withConnectionWithFallback log; surfacing it in metrics is left as a follow-up
// (a dedicated fallback counter labeled with the original priority).
type fallbackRequest struct {
	flowcontrol.FlowControlRequest
	key flowcontrol.FlowKey
}

func (r fallbackRequest) FlowKey() flowcontrol.FlowKey { return r.key }

// withConnectionWithFallback acquires a flow connection, demoting positive priorities to priority 0 when the requested
// band is not provisioned. On fallback, the callback receives a request whose FlowKey reports priority 0, ensuring the
// item is leased, distributed, and enqueued consistently under priority 0; otherwise it receives the original request.
// It returns the flow key of the last connection attempt, which is the priority 0 key once fallback starts, even when
// the fallback connection fails before the callback runs.
//
// Non-positive priorities (priority <= 0) never fall back to priority 0 and return contracts.ErrPriorityBandNotFound
// directly, keeping unprovisioned sheddable (negative-priority) traffic out of the non-sheddable band 0.
func (fc *FlowController) withConnectionWithFallback(
	req flowcontrol.FlowControlRequest,
	fn func(conn contracts.ActiveFlowConnection, effectiveReq flowcontrol.FlowControlRequest) error,
) (flowcontrol.FlowKey, error) {
	key := req.FlowKey()
	err := fc.registry.WithConnection(key, func(conn contracts.ActiveFlowConnection) error {
		return fn(conn, req)
	})
	if err == nil || !errors.Is(err, contracts.ErrPriorityBandNotFound) || key.Priority <= 0 {
		return key, err
	}

	fc.logger.V(logutil.DEFAULT).Info(
		"Priority band not provisioned, falling back to priority 0",
		"originalPriority", key.Priority,
		"flowID", key.ID,
	)
	fallbackKey := key
	fallbackKey.Priority = 0
	fallback := fallbackRequest{FlowControlRequest: req, key: fallbackKey}
	return fallbackKey, fc.registry.WithConnection(fallbackKey, func(conn contracts.ActiveFlowConnection) error {
		return fn(conn, fallback)
	})
}

// tryDistribution handles a single attempt to submit a request to the processor.
// It uses the provided `conn` to access the registry data plane.
// If this function returns an error, it guarantees that the provided `item` has been finalized and that the
// returned error is the item's finalized error.
func (fc *FlowController) tryDistribution(
	reqCtx context.Context,
	req flowcontrol.FlowControlRequest,
	enqueueTime time.Time,
	saturationTTL time.Duration,
	conn contracts.ActiveFlowConnection,
) (*internal.FlowItem, error) {
	// We must create a fresh FlowItem on each attempt as finalization is per-lifecycle.
	item := internal.NewItem(reqCtx, req, saturationTTL, enqueueTime, fc.clock, fc.logger)
	handedOff := false
	defer func() {
		if !handedOff {
			item.ReleaseRequestBody()
		}
	}()

	dp := conn.GetDataPlane()
	_, err := dp.ManagedQueue(conn.FlowKey())
	if err != nil {
		fc.logger.Error(err,
			"Invariant violation. Failed to get ManagedQueue for a leased flow.",
			"flowKey", conn.FlowKey())
		// An internal invariant violation, not a capacity condition: finalize as RejectedOther so it
		// surfaces as an internal error rather than as saturation backpressure. The registry error is
		// flattened with %v because this finalized error is returned through the connection closure in
		// EnqueueAndWait: a %w-preserved ErrPriorityBandNotFound would be misread by
		// withConnectionWithFallback as a lease-acquisition failure and silently retried at priority 0.
		item.FinalizeWithError(
			fmt.Errorf("%w: failed to get ManagedQueue for leased flow: %v", types.ErrRejected, err))
		return item, item.FinalState().Err
	}

	// Distribution is bounded by the saturation budget, not by the request context's backstop. A request still waiting
	// for handoff has not reached a queue, so it is not waiting on an endpoint to appear and the no-endpoint budget does
	// not describe it; the regime-aware budget takes over once the processor owns the item.
	distributeCtx := reqCtx
	if saturationTTL > 0 {
		var cancel context.CancelFunc
		distributeCtx, cancel = context.WithDeadlineCause(reqCtx, enqueueTime.Add(saturationTTL), types.ErrTTLExpired)
		defer cancel()
	}

	err = fc.distributeRequest(distributeCtx, item)
	if err == nil {
		// Success: Ownership of the item has been transferred to the processor.
		handedOff = true
		return item, nil
	}

	// For any distribution error, the controller retains ownership and must finalize the item.
	if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		item.Finalize(context.Cause(distributeCtx))
	} else {
		item.FinalizeWithError(err)
	}
	return item, item.FinalState().Err
}

func finalizeOnControllerShutdown(item *internal.FlowItem) error {
	item.Finalize(types.ErrFlowControllerNotRunning)
	item.ReleaseRequestBody()
	return item.FinalState().Err
}

// awaitFinalization blocks until an item is finalized, either by the processor (synchronously) or by the controller
// itself due to context expiry or shutdown (asynchronously).
func (fc *FlowController) awaitFinalization(
	reqCtx context.Context,
	item *internal.FlowItem,
) error {
	select {
	case <-reqCtx.Done():
		// Asynchronous Finalization (Controller-initiated):
		// The request Context expired (Cancellation/TTL) while the item was being processed.
		if fc.parentCtx.Err() != nil {
			return finalizeOnControllerShutdown(item)
		}

		cause := context.Cause(reqCtx)
		item.Finalize(cause)

		// The processor will eventually discard this "zombie" item during its cleanup sweep.
		return item.FinalState().Err

	case <-fc.parentCtx.Done():
		return finalizeOnControllerShutdown(item)

	case finalState := <-item.Done():
		// Synchronous Finalization (Processor-initiated):
		// The processor finalized the item (Dispatch, Reject, Shutdown).
		return finalState.Err
	}
}

// createRequestContext derives the context that governs a request's lifecycle. It returns the saturation-regime
// queue-wait budget alongside the context, since the two are resolved from the same inputs.
//
// The context deadline is the outer backstop across both unavailability regimes, not the budget itself. Which budget is
// in force depends on whether the pool is empty, which only the processor observes and which can change while the
// request waits, so the processor enforces the regime-appropriate budget and finalizes the item. Deriving the deadline
// from the longer of the two budgets keeps the context from pre-empting that decision; it still bounds a request that
// never reaches a queue, and a caller deadline that fires sooner still wins.
//
// The backstop is padded past the sweep interval because the two mechanisms differ in resolution: the deadline is an
// exact timer while the sweep polls. Left unpadded, the deadline and an empty-pool eviction come due at the same
// instant whenever the no-endpoint budget is the longer one, which is the configuration the split exists to serve, and
// the exact timer always wins. The regime would then never reach an outcome, since the context cannot tell the regimes
// apart. Padding cedes the decision to the sweep and leaves the deadline covering only the case where the sweep never
// runs at all.
func (fc *FlowController) createRequestContext(
	ctx context.Context,
	req flowcontrol.FlowControlRequest,
	bandDefaultRequestTTL time.Duration,
	bandDefaultRequestTTLSet bool,
	enqueueTime time.Time,
) (context.Context, context.CancelFunc, time.Duration) {
	saturationTTL := fc.config.DefaultRequestTTL
	if bandDefaultRequestTTLSet {
		saturationTTL = bandDefaultRequestTTL
	}
	// A request may make the selected operator bound stricter, but not extend it.
	if requestTTL := req.InitialEffectiveTTL(); requestTTL > 0 && (saturationTTL <= 0 || requestTTL < saturationTTL) {
		saturationTTL = requestTTL
	}

	// A zero budget in either regime disables eviction there, so no backstop can be derived.
	var reqCtx context.Context
	var cancel context.CancelFunc
	if saturationTTL > 0 && fc.config.NoEndpointRequestTTL > 0 {
		backstop := max(saturationTTL, fc.config.NoEndpointRequestTTL) + 2*fc.config.ExpiryCleanupInterval
		reqCtx, cancel = context.WithDeadlineCause(ctx, enqueueTime.Add(backstop), types.ErrTTLExpired)
	} else {
		reqCtx, cancel = context.WithCancel(ctx)
	}

	// Ordering policies use the saturation budget, clamped to a caller deadline that fires sooner.
	if deadline, ok := reqCtx.Deadline(); ok {
		if lifecycleTTL := deadline.Sub(enqueueTime); lifecycleTTL > 0 &&
			(saturationTTL <= 0 || lifecycleTTL < saturationTTL) {
			saturationTTL = lifecycleTTL
		}
	}
	return reqCtx, cancel, saturationTTL
}

// distributeRequest submits an item to the processor with graceful backpressure.
//
// It operates in two phases:
//  1. Non-blocking submit: a fast Submit that succeeds immediately if the processor's enqueue channel has capacity.
//  2. Blocking fallback: if the processor is busy, a single blocking SubmitOrBlock that applies backpressure until the
//     item is accepted, the context expires, or the processor shuts down.
//
// The provided context (ctx) is used for the blocking submission phase (SubmitOrBlock).
//
// Ownership Contract:
//   - Returns nil: Success. Ownership transferred to the Processor.
//   - Returns error: Failure (context expiry, shutdown, etc.).
//     Ownership retained by the Controller, which MUST finalize the item.
func (fc *FlowController) distributeRequest(
	ctx context.Context,
	item *internal.FlowItem,
) error {
	reqID := item.OriginalRequest().ID()
	// Reject items that expire during lease acquisition because Submit does not check the context.
	select {
	case <-ctx.Done():
		return fmt.Errorf("%w: request not accepted: %w", types.ErrRejected, ctx.Err())
	default:
	}
	if err := fc.processor.Submit(item); err == nil {
		return nil
	}

	// processor is busy. Attempt a single blocking submission to the candidate.
	fc.logger.V(logutil.DEBUG).Info("Processor is busy, attempting blocking submit", "requestID", reqID)
	err := fc.processor.SubmitOrBlock(ctx, item)
	if err != nil {
		return fmt.Errorf("%w: request not accepted: %w", types.ErrRejected, err)
	}
	return nil // Success, ownership transferred.
}
