/*
Copyright 2025 The Kubernetes Authors.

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
	"strconv"
	"sync"
	"sync/atomic"
	"time"

	"github.com/go-logr/logr"
	"go.opentelemetry.io/otel/trace"
	"k8s.io/utils/clock"

	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/types"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

// FinalState encapsulates the terminal outcome of a FlowItem's lifecycle.
type FinalState struct {
	Outcome types.QueueOutcome
	Err     error
}

// FlowItem is the internal representation of a request managed by the Flow Controller.
//
// # Lifecycle Management
//
// Finalization (determining outcome) can be initiated by the Controller (e.g., Context expiry) or the Processor (e.g.,
// Dispatch/Reject). It sets the outcome and signals the waiting goroutine.
//
// # Synchronization
//
// Atomic operations synchronize state across the Controller and Processor goroutines:
//   - finalState (atomic.Pointer): Safely publishes the outcome.
//   - handle (atomic.Pointer): Safely publishes the queue admission status.
type FlowItem struct {
	// --- Immutable fields during a single lifecycle ---

	check              contracts.DispatchCheck
	enqueueTime        time.Time
	effectiveTTL       time.Duration
	resumed            bool
	originalRequest    flowcontrol.FlowControlRequest
	releaseRequestBody func()
	logger             logr.Logger
	// clock measures the queue duration at finalization.
	clock clock.PassiveClock
	// span is the request's trace span, kept for the queue duration exemplar because finalization can run on a
	// goroutine that has no request context.
	span trace.Span

	// --- Synchronized State ---

	// A checked admission stays counted until finalization, which can race Add.
	pendingChecks atomic.Pointer[atomic.Int64]

	// Parallel lookups during Pick share one decision per band evaluation.
	// checkMu also protects initialization of the immutable queue view.
	checkMu     sync.Mutex
	checkedStep uint64
	allowed     bool
	holdUntil   time.Time
	pinnedView  pinnedQueueAccessor

	// handle stores the types.QueueItemHandle atomically.
	// Written by the Processor (SetHandle) when admitted.
	// Read by Finalize to select the error family (Rejected vs. Evicted).
	// Distinguishing between pre-admission (Rejection) and post-admission (Eviction) during asynchronous finalization
	// relies on whether this handle is nil or non-nil.
	handle atomic.Pointer[flowcontrol.QueueItemHandle]

	// finalState holds the result of the finalization. Stored atomically once.
	// Use FinalState() for safe access.
	finalState atomic.Pointer[FinalState]

	// --- Finalization Signaling ---

	// done is the channel used to signal the completion of the item's lifecycle.
	// Buffered to size 1 to prevent Finalize from blocking.
	done chan *FinalState

	// onceFinalize ensures the finalization logic runs exactly once per lifecycle.
	onceFinalize sync.Once
}

var _ flowcontrol.QueueItemAccessor = &FlowItem{}

// NewItem allocates and initializes a new FlowItem for a request lifecycle. It extracts the trace span and retains any
// request body budget reservation from ctx. A nil clk defaults to the real clock.
func NewItem(
	ctx context.Context,
	req flowcontrol.FlowControlRequest,
	effectiveTTL time.Duration,
	enqueueTime time.Time,
	clk clock.PassiveClock,
	logger logr.Logger,
) *FlowItem {
	if clk == nil {
		clk = clock.RealClock{}
	}
	return &FlowItem{
		check:              contracts.DispatchCheckFrom(ctx),
		enqueueTime:        enqueueTime,
		effectiveTTL:       effectiveTTL,
		resumed:            req != nil && req.Resumed(),
		originalRequest:    req,
		releaseRequestBody: fwkrequest.RetainRequestBody(ctx),
		logger:             logger,
		clock:              clk,
		span:               trace.SpanFromContext(ctx),
		done:               make(chan *FinalState, 1),
	}
}

// ClearDispatchHold permits a fresh check when a displaced item leads its queue again.
func (fi *FlowItem) ClearDispatchHold() {
	fi.checkMu.Lock()
	fi.holdUntil = time.Time{}
	fi.checkMu.Unlock()
}

func (fi *FlowItem) trackCheck(pending *atomic.Int64) {
	pending.Add(1)
	fi.pendingChecks.Store(pending)
	// A cancellation or sweep may have finalized the item before publication.
	if fi.FinalState() != nil {
		fi.untrackCheck()
	}
}

func (fi *FlowItem) untrackCheck() {
	if pending := fi.pendingChecks.Swap(nil); pending != nil {
		pending.Add(-1)
	}
}

// ReleaseRequestBody releases the flow-control layer's reference to the request
// body budget reservation once the item is no longer queued or buffered.
func (fi *FlowItem) ReleaseRequestBody() {
	if fi.releaseRequestBody != nil {
		fi.releaseRequestBody()
	}
}

// EnqueueTime returns the time the item was logically accepted by the FlowController.
func (fi *FlowItem) EnqueueTime() time.Time { return fi.enqueueTime }

// EffectiveTTL returns the actual time-to-live assigned to this item.
func (fi *FlowItem) EffectiveTTL() time.Duration { return fi.effectiveTTL }

// OriginalRequest returns the original FlowControlRequest object.
func (fi *FlowItem) OriginalRequest() flowcontrol.FlowControlRequest { return fi.originalRequest }

// Done returns a read-only channel that will receive the FinalState pointer exactly once.
func (fi *FlowItem) Done() <-chan *FinalState { return fi.done }

// FinalState returns the FinalState if the item has been finalized, or nil otherwise.
// Safe for concurrent access.
func (fi *FlowItem) FinalState() *FinalState { return fi.finalState.Load() }

// Handle returns the QueueItemHandle for this item within a queue.
// Returns nil if the item is not in a queue. Safe for concurrent access.
func (fi *FlowItem) Handle() flowcontrol.QueueItemHandle {
	ptr := fi.handle.Load()
	if ptr == nil {
		return nil
	}
	return *ptr
}

// SetHandle associates a QueueItemHandle with this item. Called by the queue implementation (via Processor).
// Safe for concurrent access.
func (fi *FlowItem) SetHandle(handle flowcontrol.QueueItemHandle) { fi.handle.Store(&handle) }

// Finalize determines the item's terminal state based on the provided cause (e.g., Context error) and the item's
// current admission status (queued or not).
//
// This method is intended for asynchronous finalization initiated by the Controller (e.g., TTL expiry).
// It is idempotent.
func (fi *FlowItem) Finalize(cause error) {
	fi.onceFinalize.Do(func() {
		// Atomically load the handle to determine if the item was admitted to a queue.
		// This synchronization is critical for correctly classifying the outcome across goroutines.
		isQueued := fi.Handle() != nil
		fi.finalizeInternal(wrapCause(cause, isQueued))
	})
}

// FinalizeWithError sets the item's terminal state from a pre-wrapped finalization error: nil for dispatch, otherwise
// an error wrapping `types.ErrRejected` or `types.ErrEvicted`. The outcome is derived from the error.
//
// This method is intended for synchronous finalization by the Processor (Dispatch, Reject) or the Controller
// (Distribution failure).
// It is idempotent.
func (fi *FlowItem) FinalizeWithError(err error) {
	fi.onceFinalize.Do(func() {
		// Only the dispatch that wins against cancellation may commit the check.
		if err == nil && fi.check != nil {
			fi.check.Reserved(fi.originalRequest.ID())
		}
		fi.finalizeInternal(err)
	})
}

// finalizeInternal is the core finalization logic. It must be called within the sync.Once.Do block.
// It derives the outcome from the error, captures the state, stores it atomically, and signals the Done channel.
func (fi *FlowItem) finalizeInternal(err error) {
	outcome, ok := types.OutcomeFromError(err)
	if !ok {
		fi.logger.Error(err, "Invariant violation: finalization error wraps neither ErrRejected nor ErrEvicted",
			"requestID", fi.originalRequest.ID(), "flowKey", fi.originalRequest.FlowKey())
	}

	finalState := &FinalState{
		Outcome: outcome,
		Err:     err,
	}

	// Atomically store the pointer. This is the critical memory barrier that publishes the state safely.
	fi.finalState.Store(finalState)
	if fi.check != nil {
		fi.untrackCheck()
	}

	duration := fi.clock.Since(fi.enqueueTime)
	flowKey := fi.originalRequest.FlowKey()
	priorityStr := strconv.Itoa(flowKey.Priority)
	outcomeStr := outcome.String()
	poolName := fi.originalRequest.InferencePoolName()
	metricCtx := trace.ContextWithSpan(context.Background(), fi.span)
	metrics.RecordFlowControlRequestQueueDuration(
		metricCtx,
		flowKey.ID, priorityStr, outcomeStr,
		poolName,
		fi.OriginalRequest().ModelName(), fi.OriginalRequest().TargetModelName(),
		duration)
	if fi.resumed {
		metrics.RecordFlowControlResumedRequestQueueDuration(
			metricCtx, priorityStr, outcomeStr, poolName, duration)
	}

	fi.done <- finalState
	close(fi.done)
}

// wrapCause normalizes a finalization cause (e.g., a Context error) into the canonical sentinel chain and wraps it
// with the family sentinel that matches the item's admission status.
func wrapCause(cause error, isQueued bool) error {
	var specificErr error
	switch {
	case errors.Is(cause, types.ErrTTLExpired):
		specificErr = cause
	case errors.Is(cause, context.DeadlineExceeded):
		specificErr = fmt.Errorf("%w: %w", types.ErrTTLExpired, cause)
	case errors.Is(cause, context.Canceled):
		specificErr = fmt.Errorf("%w: %w", types.ErrContextCancelled, cause)
	default:
		// Handle other potential causes (e.g., custom context errors).
		specificErr = cause
	}

	if isQueued {
		// The item was in the queue when it expired/cancelled.
		return fmt.Errorf("%w: %w", types.ErrEvicted, specificErr)
	}

	// The item was not yet in the queue (e.g., buffered in enqueueChan).
	// We treat this as a rejection, as it never formally consumed queue capacity.
	return fmt.Errorf("%w: %w", types.ErrRejected, specificErr)
}
