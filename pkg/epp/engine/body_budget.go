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

package engine

import (
	"errors"
	"fmt"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

var errRequestBodyBudgetExhausted = errors.New("EPP request body memory budget exhausted")

// RequestBodyBudget tracks total buffered request-body bytes across concurrent streams.
type RequestBodyBudget struct {
	used  atomic.Int64
	limit int64
}

// NewRequestBodyBudget returns a budget capped at limit bytes, or nil when limit <= 0.
func NewRequestBodyBudget(limit int64) *RequestBodyBudget {
	if limit <= 0 {
		return nil
	}
	return &RequestBodyBudget{limit: limit}
}

// TryReserve reserves n bytes if they fit within the remaining budget.
func (b *RequestBodyBudget) TryReserve(n int64) bool {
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

// Release returns n previously reserved bytes to the budget.
func (b *RequestBodyBudget) Release(n int64) {
	if n > 0 {
		b.used.Add(-n)
	}
}

// UsedBytes returns the number of bytes currently reserved.
func (b *RequestBodyBudget) UsedBytes() int64 {
	return b.used.Load()
}

// IsFull reports whether reserved bytes have reached the budget limit.
func (b *RequestBodyBudget) IsFull() bool {
	return b.used.Load() >= b.limit
}

// CanFit reports whether n additional bytes fit within the remaining budget.
func (b *RequestBodyBudget) CanFit(n int64) bool {
	return n <= b.limit-b.used.Load()
}

// RequestBodyReservation reference-counts a completed request body's budget
// reservation so bytes stay charged until the adapter and every asynchronous
// holder (such as an unswept flow-control FlowItem or a timed-out DataProducer
// goroutine) drop the body.
type RequestBodyReservation struct {
	budget *RequestBodyBudget
	refs   atomic.Int32
	bytes  int64
}

// NewReservation wraps bytes already reserved from b in a reference-counted handle.
func (b *RequestBodyBudget) NewReservation(bytes int64) *RequestBodyReservation {
	r := &RequestBodyReservation{budget: b, bytes: bytes}
	r.refs.Store(1)
	return r
}

// Retain increments the reservation count and returns an idempotent release function.
// Calling Retain after the reservation has reached zero returns a no-op function.
func (r *RequestBodyReservation) Retain() func() {
	for {
		refs := r.refs.Load()
		if refs <= 0 {
			return func() {}
		}
		if r.refs.CompareAndSwap(refs, refs+1) {
			return sync.OnceFunc(r.Release)
		}
	}
}

// Release decrements the reservation count and returns the bytes once it hits zero.
func (r *RequestBodyReservation) Release() {
	if r.refs.Add(-1) == 0 {
		r.budget.Release(r.bytes)
	}
}

// RejectRequestBodyBudget records a budget rejection metric and returns a ResourceExhausted error.
func RejectRequestBodyBudget() error {
	metrics.RecordRequestBodyBudgetRejection()
	return errcommon.Error{Code: errcommon.ResourceExhausted, Msg: errRequestBodyBudgetExhausted.Error()}
}

// CheckRequestBodyHeaderLimits validates declared Content-Length against the per-request
// body limit and shared request-body budget, and rejects requests when the budget is full.
func (e *Engine) CheckRequestBodyHeaderLimits(headers map[string]string) error {
	if e == nil || (e.maxRequestBodySize <= 0 && e.requestBodyBudget == nil) {
		return nil
	}
	if cl, ok := headers["content-length"]; ok {
		if n, parseErr := strconv.ParseInt(strings.TrimSpace(cl), 10, 64); parseErr == nil {
			if n == 0 {
				return nil
			}
			if e.maxRequestBodySize > 0 && n > int64(e.maxRequestBodySize) {
				return e.payloadTooLargeError()
			}
			if e.requestBodyBudget != nil && n > 0 && !e.requestBodyBudget.CanFit(n) {
				return RejectRequestBodyBudget()
			}
		}
	}
	if e.requestBodyBudget != nil && e.requestBodyBudget.IsFull() {
		return RejectRequestBodyBudget()
	}
	return nil
}

// CheckRequestBodySize returns a PayloadTooLarge error when adding chunkLen bytes
// to buffered bytes would exceed the configured per-request body limit.
func (e *Engine) CheckRequestBodySize(buffered, chunkLen int) error {
	if e != nil && e.maxRequestBodySize > 0 && chunkLen > e.maxRequestBodySize-buffered {
		return e.payloadTooLargeError()
	}
	return nil
}

// ReserveRequestBodyChunk checks chunkLen against the per-request body limit and
// reserves chunkLen bytes from the shared request-body budget when enabled.
// It returns the number of budget bytes reserved.
func (e *Engine) ReserveRequestBodyChunk(buffered, chunkLen int) (int64, error) {
	if err := e.CheckRequestBodySize(buffered, chunkLen); err != nil {
		return 0, err
	}
	if e == nil || e.requestBodyBudget == nil || chunkLen <= 0 {
		return 0, nil
	}
	n := int64(chunkLen)
	if !e.requestBodyBudget.TryReserve(n) {
		return 0, RejectRequestBodyBudget()
	}
	return n, nil
}

func (e *Engine) payloadTooLargeError() error {
	return errcommon.Error{
		Code: errcommon.PayloadTooLarge,
		Msg:  fmt.Sprintf("request body exceeds the %d-byte limit", e.maxRequestBodySize),
	}
}
