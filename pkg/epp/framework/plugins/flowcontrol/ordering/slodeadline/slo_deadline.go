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

// Package slodeadline implements an ordering policy that selects requests based on an SLO-based deadline
// derived from request headers.
//
// For detailed documentation, see README.md.
package slodeadline

import (
	"encoding/json"
	"math"
	"strconv"
	"strings"
	"time"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
)

const (
	// SLODeadlineOrderingPolicyType is the registration type for the SLO deadline ordering policy.
	//
	// It selects the request with the earliest SLO-based deadline.
	// For detailed documentation, see README.md.
	SLODeadlineOrderingPolicyType = "slo-deadline-ordering-policy"

	// sloTtftHeader is the request header name for SLO time-to-first-token in milliseconds.
	sloTtftHeader = metadata.TTFTSLOHeaderKey
)

func SLODeadlineOrderingPolicyFactory(name string, _ *json.Decoder, _ plugin.Handle) (plugin.Plugin, error) {
	return newSLODeadlinePolicy().withName(name), nil
}

type sloDeadlinePolicy struct {
	name string
}

var _ flowcontrol.OrderingPolicy = &sloDeadlinePolicy{}

func newSLODeadlinePolicy() *sloDeadlinePolicy {
	return &sloDeadlinePolicy{
		name: SLODeadlineOrderingPolicyType,
	}
}

func (p *sloDeadlinePolicy) withName(name string) *sloDeadlinePolicy {
	if name != "" {
		p.name = name
	}
	return p
}

func (p *sloDeadlinePolicy) Name() string {
	return p.name
}

func (p *sloDeadlinePolicy) TypedName() plugin.TypedName {
	return plugin.TypedName{
		Type: SLODeadlineOrderingPolicyType,
		Name: p.name,
	}
}

var sloMaxDeadlineTime = time.Unix(0, 1<<63-1)

// calculateSLODeadline computes the SLO-based deadline for a request: ReceivedTimestamp + SLO TTFT header (ms).
// The header is read from the InferenceRequest()'s headers. If the header is missing, empty, or invalid,
// the request is assigned a far-future deadline so it sorts after SLO-bound requests.
func calculateSLODeadline(item flowcontrol.QueueItemAccessor) time.Time {
	req := item.OriginalRequest()
	if req == nil {
		return sloMaxDeadlineTime
	}
	infReq := req.InferenceRequest()
	if infReq == nil || infReq.Headers == nil {
		return sloMaxDeadlineTime
	}
	sloTtft, _ := metadata.GetLowerCaseHeaderValue(infReq.Headers, sloTtftHeader)
	if sloTtft == "" {
		return sloMaxDeadlineTime
	}
	ms, err := strconv.ParseFloat(strings.TrimSpace(sloTtft), 64)
	// The bound on ms must be applied before scaling to a time.Duration: a
	// float64 above the int64 range converts to an implementation-defined
	// value, so the overflow cannot be detected afterwards. A negative,
	// unparsable, non-finite, or out-of-range value is treated as invalid and
	// assigned the far-future deadline.
	if err != nil || !metadata.IsFiniteFloat(ms) || ms < 0 || ms > float64(math.MaxInt64/int64(time.Millisecond)) {
		return sloMaxDeadlineTime
	}
	return req.ReceivedTimestamp().Add(time.Duration(math.Round(ms * float64(time.Millisecond))))
}

// Less returns true if item 'a' should be dispatched before item 'b'.
// It orders by SLO deadline (earliest first), using FCFS as a tie-breaker.
func (p *sloDeadlinePolicy) Less(a, b flowcontrol.QueueItemAccessor) bool {
	if a == nil && b == nil {
		return false
	}
	if a == nil {
		return false
	}
	if b == nil {
		return true
	}
	deadlineA := calculateSLODeadline(a)
	deadlineB := calculateSLODeadline(b)
	if !deadlineA.Equal(deadlineB) {
		return deadlineA.Before(deadlineB)
	}
	reqA := a.OriginalRequest()
	reqB := b.OriginalRequest()
	if reqA == nil && reqB == nil {
		return false
	}
	if reqA == nil {
		return false
	}
	if reqB == nil {
		return true
	}
	return reqA.ReceivedTimestamp().Before(reqB.ReceivedTimestamp())
}
