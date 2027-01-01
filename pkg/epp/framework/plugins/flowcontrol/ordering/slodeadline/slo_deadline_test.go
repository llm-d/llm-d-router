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

package slodeadline

import (
	"math"
	"strconv"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol/mocks"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
)

var testFlowKey = flowcontrol.FlowKey{ID: "test-flow", Priority: 0}

func TestSLODeadlinePolicy_Name(t *testing.T) {
	t.Parallel()
	policy := newSLODeadlinePolicy()
	assert.Equal(t, SLODeadlineOrderingPolicyType, policy.Name())
}

func TestSLODeadlinePolicy_WithName(t *testing.T) {
	t.Parallel()
	policy := newSLODeadlinePolicy().withName("test-name")
	assert.Equal(t, "test-name", policy.Name())
}

// makeSLOItem builds a QueueItemAccessor with the given SLO header and received time.
func makeSLOItem(id string, received time.Time, sloTTFTMs string) flowcontrol.QueueItemAccessor {
	req := mocks.NewMockFlowControlRequest(10, id, testFlowKey)
	req.ReceivedTimestampV = received
	req.InferenceRequestV = &scheduling.InferenceRequest{Headers: map[string]string{sloTtftHeader: sloTTFTMs}}
	return &mocks.MockQueueItemAccessor{
		EffectiveTTLV:    0,
		OriginalRequestV: req,
	}
}

func TestSLODeadline_Less(t *testing.T) {
	t.Parallel()
	policy := newSLODeadlinePolicy()

	now := time.Now()

	// A: received now, 100ms SLO → deadline now+100ms
	itemA := makeSLOItem("a", now, "100")
	// B: received now, 50ms SLO → deadline now+50ms (earlier)
	itemB := makeSLOItem("b", now, "50")
	// C: received now+20ms, 50ms SLO → deadline now+20ms+50ms = now+70ms (after B but earlier than A)
	itemC := makeSLOItem("c", now.Add(20*time.Millisecond), "50")
	// D: no header → far-future deadline
	reqD := mocks.NewMockFlowControlRequest(10, "d", testFlowKey)
	reqD.ReceivedTimestampV = now
	reqD.InferenceRequestV = &scheduling.InferenceRequest{Headers: map[string]string{}}
	itemD := &mocks.MockQueueItemAccessor{EffectiveTTLV: 0, OriginalRequestV: reqD}
	// E: same deadline as B (received 1s earlier + 1050ms SLO = now+50ms), earlier ReceivedTimestamp → wins tie-breaker
	itemE := makeSLOItem("e", now.Add(-time.Second), "1050")
	// F: TTFT large enough to overflow time.Duration → far-future deadline, sorts after SLO-bound requests
	itemF := makeSLOItem("f", now, strconv.FormatInt(math.MaxInt64, 10))

	testCases := []struct {
		name     string
		a        flowcontrol.QueueItemAccessor
		b        flowcontrol.QueueItemAccessor
		expected bool
	}{
		{"earlier SLO deadline first (B before A)", itemB, itemA, true},
		{"later SLO deadline after (A after B)", itemA, itemB, false},
		{"received later but earlier deadline (C before A)", itemC, itemA, true},
		{"SLO-bound before no-header (A before D)", itemA, itemD, true},
		{"no-header after SLO-bound (D after A)", itemD, itemA, false},
		{"same deadline: earlier ReceivedTimestamp first (E before B)", itemE, itemB, true},
		{"same deadline: later ReceivedTimestamp after (B after E)", itemB, itemE, false},
		{"SLO-bound before overflowing TTFT (A before F)", itemA, itemF, true},
		{"overflowing TTFT after SLO-bound (F after A)", itemF, itemA, false},
		{"a is nil → b wins", nil, itemA, false},
		{"b is nil → a wins", itemA, nil, true},
		{"both nil → false", nil, nil, false},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			assert.Equal(t, tc.expected, policy.Less(tc.a, tc.b))
		})
	}
}

func TestCalculateSLODeadline(t *testing.T) {
	t.Parallel()

	now := time.Now()

	// Valid header
	reqValid := mocks.NewMockFlowControlRequest(1, "valid", testFlowKey)
	reqValid.ReceivedTimestampV = now
	reqValid.InferenceRequestV = &scheduling.InferenceRequest{Headers: map[string]string{sloTtftHeader: "200"}}
	accValid := &mocks.MockQueueItemAccessor{OriginalRequestV: reqValid}
	deadline := calculateSLODeadline(accValid)
	assert.Equal(t, now.Add(200*time.Millisecond), deadline)

	// Old alias
	reqOldAlias := mocks.NewMockFlowControlRequest(1, "old-alias", testFlowKey)
	reqOldAlias.ReceivedTimestampV = now
	reqOldAlias.InferenceRequestV = &scheduling.InferenceRequest{Headers: map[string]string{metadata.OldTTFTSLOHeaderKey: "150"}}
	accOldAlias := &mocks.MockQueueItemAccessor{OriginalRequestV: reqOldAlias}
	assert.Equal(t, now.Add(150*time.Millisecond), calculateSLODeadline(accOldAlias))

	// New header takes precedence over old alias
	reqBoth := mocks.NewMockFlowControlRequest(1, "both", testFlowKey)
	reqBoth.ReceivedTimestampV = now
	reqBoth.InferenceRequestV = &scheduling.InferenceRequest{Headers: map[string]string{
		sloTtftHeader:                "200",
		metadata.OldTTFTSLOHeaderKey: "50",
	}}
	accBoth := &mocks.MockQueueItemAccessor{OriginalRequestV: reqBoth}
	assert.Equal(t, now.Add(200*time.Millisecond), calculateSLODeadline(accBoth))

	// Missing header
	reqNoHeader := mocks.NewMockFlowControlRequest(2, "no", testFlowKey)
	reqNoHeader.InferenceRequestV = &scheduling.InferenceRequest{Headers: map[string]string{}}
	accNoHeader := &mocks.MockQueueItemAccessor{OriginalRequestV: reqNoHeader}
	assert.Equal(t, sloMaxDeadlineTime, calculateSLODeadline(accNoHeader))

	reqNoHeader.InferenceRequestV = &scheduling.InferenceRequest{Headers: map[string]string{"x-some-header": "200"}}
	accNoHeader = &mocks.MockQueueItemAccessor{OriginalRequestV: reqNoHeader}
	assert.Equal(t, sloMaxDeadlineTime, calculateSLODeadline(accNoHeader))

	// Invalid value
	reqInvalid := mocks.NewMockFlowControlRequest(3, "inv", testFlowKey)
	reqInvalid.InferenceRequestV = &scheduling.InferenceRequest{Headers: map[string]string{sloTtftHeader: "x"}}
	accInvalid := &mocks.MockQueueItemAccessor{OriginalRequestV: reqInvalid}
	assert.Equal(t, sloMaxDeadlineTime, calculateSLODeadline(accInvalid))

	// Out-of-range value: a TTFT large enough to overflow time.Duration must be
	// treated as invalid (far-future deadline), not wrapped into a past deadline.
	reqOverflow := mocks.NewMockFlowControlRequest(5, "overflow", testFlowKey)
	reqOverflow.ReceivedTimestampV = now
	reqOverflow.InferenceRequestV = &scheduling.InferenceRequest{Headers: map[string]string{
		sloTtftHeader: strconv.FormatInt(math.MaxInt64, 10),
	}}
	accOverflow := &mocks.MockQueueItemAccessor{OriginalRequestV: reqOverflow}
	assert.Equal(t, sloMaxDeadlineTime, calculateSLODeadline(accOverflow))

	// Fractional value, as accepted by the latency SLO plugins reading the same header.
	reqFractional := mocks.NewMockFlowControlRequest(6, "fractional", testFlowKey)
	reqFractional.ReceivedTimestampV = now
	reqFractional.InferenceRequestV = &scheduling.InferenceRequest{Headers: map[string]string{sloTtftHeader: "250.5"}}
	accFractional := &mocks.MockQueueItemAccessor{OriginalRequestV: reqFractional}
	assert.Equal(t, now.Add(250500*time.Microsecond), calculateSLODeadline(accFractional))

	// 4.1ms scales to 4099999.9999999995ns in float64.
	reqInexact := mocks.NewMockFlowControlRequest(8, "inexact", testFlowKey)
	reqInexact.ReceivedTimestampV = now
	reqInexact.InferenceRequestV = &scheduling.InferenceRequest{Headers: map[string]string{sloTtftHeader: "4.1"}}
	accInexact := &mocks.MockQueueItemAccessor{OriginalRequestV: reqInexact}
	assert.Equal(t, now.Add(4100*time.Microsecond), calculateSLODeadline(accInexact))

	// Non-finite and negative values.
	for _, v := range []string{"NaN", "Inf", "-Inf", "-1.5"} {
		reqNonFinite := mocks.NewMockFlowControlRequest(7, "non-finite", testFlowKey)
		reqNonFinite.ReceivedTimestampV = now
		reqNonFinite.InferenceRequestV = &scheduling.InferenceRequest{Headers: map[string]string{sloTtftHeader: v}}
		accNonFinite := &mocks.MockQueueItemAccessor{OriginalRequestV: reqNonFinite}
		assert.Equal(t, sloMaxDeadlineTime, calculateSLODeadline(accNonFinite), "value %q", v)
	}

	// Nil OriginalRequest
	accNilReq := &mocks.MockQueueItemAccessor{OriginalRequestV: nil}
	assert.Equal(t, sloMaxDeadlineTime, calculateSLODeadline(accNilReq))

	// Nil InferenceRequest
	reqNilInfReq := mocks.NewMockFlowControlRequest(4, "no-inf-req", testFlowKey)
	accNoInfReq := &mocks.MockQueueItemAccessor{OriginalRequestV: reqNilInfReq}
	assert.Equal(t, sloMaxDeadlineTime, calculateSLODeadline(accNoInfReq))
}

func BenchmarkSLODeadline_Less(b *testing.B) {
	policy := newSLODeadlinePolicy()
	now := time.Now()
	early, late := makeSLOItem("early", now, "50"), makeSLOItem("late", now, "100")
	b.ReportAllocs()
	for b.Loop() {
		if !policy.Less(early, late) {
			b.Fatal("the earlier deadline goes first")
		}
	}
}
