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

package contracts

import (
	"context"
	"time"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
)

// DispatchCheck gates selection of a queued request by the fairness policy.
// Attach it with WithDispatchCheck before calling FlowController.EnqueueAndWait.
type DispatchCheck interface {
	// CanDispatch reports whether the request can run under the band's ceiling.
	// The pool and its optional load snapshot are shared read-only for this step.
	// A nil snapshot means no snapshot is available. Returning false leaves the
	// request in place with its original enqueue time and TTL. A positive
	// retryAfter defers further checks while the same request leads the queue.
	// A non-positive interval retries on the next step. The processor ignores
	// retryAfter when allowed is true.
	//
	// When a non-empty pool has no in-flight work, cost-based checks admit a
	// request even if its own cost exceeds the band ceiling so it does not wait
	// until TTL expiry for capacity that cannot free up.
	//
	// The processor may check several flows before Pick selects a winner.
	// CanDispatch must be safe for concurrent calls when a fairness policy
	// inspects flows in parallel during Pick.
	// CanDispatch must not block or narrow a non-winning request's candidates.
	// Stage any tentative selection separately and commit it in Reserved.
	CanDispatch(pool []datalayer.Endpoint, snapshot any, ceiling float64) (allowed bool, retryAfter time.Duration)

	// Reserved runs synchronously once per successful dispatch, after any
	// detector ReserveDispatch call regardless of its result and before the
	// processor signals the waiting request. It must not block.
	// A cancellation that wins finalization prevents this call.
	//
	// The check's owner must release any state it reserves when PreRequest
	// publishes the load or the request exits earlier, including cancellation.
	// FlowController.ReleaseDispatchReservation calls ReleaseDispatch only
	// on the detector. Checks sharing that tracker can use its release path.
	Reserved(requestID string)
}

// DispatchPreparer is an optional DispatchCheck capability. Prepare may start
// asynchronous work on admission and must return without blocking the processor.
type DispatchPreparer interface {
	Prepare()
}

// PoolLoadSnapshotter lets a saturation detector share one pool scan across
// all dispatch checks in a step, including checks in different priority bands.
type PoolLoadSnapshotter interface {
	BuildPoolLoadSnapshot(pool []datalayer.Endpoint) any
}

type dispatchCheckKey struct{}

// WithDispatchCheck returns a context carrying check for the queued request.
func WithDispatchCheck(ctx context.Context, check DispatchCheck) context.Context {
	return context.WithValue(ctx, dispatchCheckKey{}, check)
}

// DispatchCheckFrom returns the dispatch check on ctx, or nil if absent.
func DispatchCheckFrom(ctx context.Context) DispatchCheck {
	check, _ := ctx.Value(dispatchCheckKey{}).(DispatchCheck)
	return check
}
