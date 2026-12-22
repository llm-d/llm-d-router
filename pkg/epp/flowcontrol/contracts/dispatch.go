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

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
)

// DispatchCheck gates selection of a queued request by the fairness policy.
// Attach it with WithDispatchCheck before calling FlowController.EnqueueAndWait.
type DispatchCheck interface {
	// CanDispatch reports whether the request can run under the band's ceiling.
	// The pool and its optional load snapshot are shared read-only for this step.
	// A nil snapshot means no snapshot is available. Returning false leaves the
	// request in place with its original enqueue time and TTL.
	//
	// The processor may check several flows before Pick selects a winner.
	// CanDispatch must be safe for concurrent calls when a fairness policy
	// inspects flows in parallel during Pick.
	// CanDispatch must not block or narrow a non-winning request's candidates.
	// Stage any tentative selection separately and commit it in Reserved.
	CanDispatch(pool []datalayer.Endpoint, snapshot any, ceiling float64) bool

	// Reserved runs synchronously after ReserveDispatch succeeds and before
	// the processor signals successful dispatch to the waiting request.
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
