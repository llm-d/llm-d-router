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

package handlers

import (
	"errors"
	"sync"
	"sync/atomic"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

var errRequestBodyBudgetExhausted = errors.New("EPP request body memory budget exhausted")

type requestBodyBudget struct {
	used  atomic.Int64
	limit int64
}

func newRequestBodyBudget(limit int64) *requestBodyBudget {
	if limit <= 0 {
		return nil
	}
	return &requestBodyBudget{limit: limit}
}

func (b *requestBodyBudget) tryReserve(n int64) bool {
	if n <= 0 {
		return true
	}
	for {
		used := b.used.Load()
		if n > b.limit-used {
			return false
		}
		if b.used.CompareAndSwap(used, used+n) {
			return true
		}
	}
}

func (b *requestBodyBudget) release(n int64) {
	if n > 0 {
		b.used.Add(-n)
	}
}

func (b *requestBodyBudget) usedBytes() int64 {
	return b.used.Load()
}

func (b *requestBodyBudget) isFull() bool {
	return b.used.Load() >= b.limit
}

func (b *requestBodyBudget) canFit(n int64) bool {
	return n <= b.limit-b.used.Load()
}

// requestBodyReservation reference-counts a completed request body's budget
// reservation so bytes stay charged until the handler and every asynchronous
// holder (such as an unswept flow-control FlowItem or a timed-out DataProducer
// goroutine) drop the body.
type requestBodyReservation struct {
	budget *requestBodyBudget
	refs   atomic.Int32
	bytes  int64
}

func (b *requestBodyBudget) newReservation(bytes int64) *requestBodyReservation {
	r := &requestBodyReservation{budget: b, bytes: bytes}
	r.refs.Store(1)
	return r
}

func (r *requestBodyReservation) retain() func() {
	for {
		refs := r.refs.Load()
		if refs <= 0 {
			return func() {}
		}
		if r.refs.CompareAndSwap(refs, refs+1) {
			return sync.OnceFunc(r.release)
		}
	}
}

func (r *requestBodyReservation) release() {
	if r.refs.Add(-1) == 0 {
		r.budget.release(r.bytes)
	}
}

func rejectRequestBodyBudget() error {
	metrics.RecordRequestBodyBudgetRejection()
	return errcommon.Error{Code: errcommon.ResourceExhausted, Msg: errRequestBodyBudgetExhausted.Error()}
}
