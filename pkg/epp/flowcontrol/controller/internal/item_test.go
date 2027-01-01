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
	"sync/atomic"
	"testing"
	"time"

	"github.com/go-logr/logr"
	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	testclock "k8s.io/utils/clock/testing"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/types"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol/mocks"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

var nameSeq atomic.Int64

// uniqueName returns a name no earlier test run has used, so tests that read
// process-wide metrics start from empty series under -count.
func uniqueName(base string) string {
	return fmt.Sprintf("%s-%d", base, nameSeq.Add(1))
}

func TestFlowItem_New(t *testing.T) {
	t.Parallel()
	req := mocks.NewMockFlowControlRequest(100, "req-1", flowcontrol.FlowKey{})

	enqueueTime := time.Now()
	item := NewItem(context.Background(), req, time.Minute, enqueueTime, nil, logr.Discard())

	require.NotNil(t, item, "NewItem should not return a nil item")
	assert.Equal(t, enqueueTime, item.EnqueueTime(), "EnqueueTime should be populated")
	assert.Equal(t, time.Minute, item.EffectiveTTL(), "EffectiveTTL should be populated")
	assert.Same(t, req, item.OriginalRequest(), "OriginalRequest should be populated")
	assert.Nil(t, item.FinalState(), "a new item must not have a final state")
	select {
	case <-item.Done():
		t.Fatal("Done() channel for a new item must block, but it was closed")
	default:
		// This is the expected path, as the channel would have blocked.
	}
}

func TestFlowItem_Handle(t *testing.T) {
	t.Parallel()
	item := &FlowItem{}
	handle := &mocks.MockQueueItemHandle{}
	item.SetHandle(handle)
	assert.Same(t, handle, item.Handle(), "Handle() must retrieve the identical handle instance set by SetHandle()")
}

func TestFlowItem_Finalize_Idempotency(t *testing.T) {
	t.Parallel()
	now := time.Now()
	req := mocks.NewMockFlowControlRequest(100, "req-1", flowcontrol.FlowKey{})

	testCases := []struct {
		name            string
		firstCall       func(item *FlowItem)
		secondCall      func(item *FlowItem)
		expectedOutcome types.QueueOutcome
		expectedErrIs   error
	}{
		{
			name: "Finalize then Finalize",
			firstCall: func(item *FlowItem) {
				item.Finalize(types.ErrTTLExpired)
			},
			secondCall: func(item *FlowItem) {
				item.Finalize(context.Canceled)
			},
			expectedOutcome: types.QueueOutcomeRejectedOther,
			expectedErrIs:   types.ErrTTLExpired,
		},
		{
			name: "Finalize then FinalizeWithError",
			firstCall: func(item *FlowItem) {
				item.Finalize(types.ErrTTLExpired)
			},
			secondCall: func(item *FlowItem) {
				item.FinalizeWithError(nil)
			},
			expectedOutcome: types.QueueOutcomeRejectedOther,
			expectedErrIs:   types.ErrTTLExpired,
		},
		{
			name: "FinalizeWithError then FinalizeWithError",
			firstCall: func(item *FlowItem) {
				item.FinalizeWithError(nil)
			},
			secondCall: func(item *FlowItem) {
				item.FinalizeWithError(fmt.Errorf("%w: %w", types.ErrRejected, types.ErrQueueAtCapacity))
			},
			expectedOutcome: types.QueueOutcomeDispatched,
			expectedErrIs:   nil,
		},
		{
			name: "FinalizeWithError then Finalize",
			firstCall: func(item *FlowItem) {
				item.FinalizeWithError(nil)
			},
			secondCall: func(item *FlowItem) {
				item.Finalize(types.ErrTTLExpired)
			},
			expectedOutcome: types.QueueOutcomeDispatched,
			expectedErrIs:   nil,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			item := NewItem(context.Background(), req, time.Minute, now, nil, logr.Discard())

			// First call
			tc.firstCall(item)

			// Second call
			tc.secondCall(item)

			// Check FinalState()
			finalState := item.FinalState()
			require.NotNil(t, finalState, "FinalState should not be nil")
			assert.Equal(t, tc.expectedOutcome, finalState.Outcome, "Outcome should match the first call")
			if tc.expectedErrIs != nil {
				assert.ErrorIs(t, finalState.Err, tc.expectedErrIs, "Error should match the first call")
			} else {
				assert.NoError(t, finalState.Err, "Error should be nil")
			}

			// Check Done channel
			select {
			case state, ok := <-item.Done():
				require.True(t, ok, "Done channel should be readable")
				assert.Equal(t, tc.expectedOutcome, state.Outcome, "Done channel outcome should match the first call")
				if tc.expectedErrIs != nil {
					assert.ErrorIs(t, state.Err, tc.expectedErrIs, "Done channel error should match the first call")
				} else {
					assert.NoError(t, state.Err, "Done channel error should be nil")
				}
			case <-time.After(50 * time.Millisecond):
				t.Fatal("Done channel should have received the state")
			}
		})
	}
}

func TestFlowItem_Finalize_OutcomeClassification(t *testing.T) {
	t.Parallel()
	now := time.Now()

	testCases := []struct {
		name          string
		cause         error
		isQueued      bool
		expectOutcome types.QueueOutcome
		expectErrIs   error
	}{
		{
			name:          "queued TTL expired",
			cause:         types.ErrTTLExpired,
			isQueued:      true,
			expectOutcome: types.QueueOutcomeEvictedTTL,
			expectErrIs:   types.ErrTTLExpired,
		},
		{
			name:          "queued deadline exceeded",
			cause:         context.DeadlineExceeded,
			isQueued:      true,
			expectOutcome: types.QueueOutcomeEvictedTTL,
			expectErrIs:   types.ErrTTLExpired,
		},
		{
			name:          "queued context cancelled",
			cause:         context.Canceled,
			isQueued:      true,
			expectOutcome: types.QueueOutcomeEvictedContextCancelled,
			expectErrIs:   types.ErrContextCancelled,
		},
		{
			name:          "queued other error",
			cause:         errors.New("other cause"),
			isQueued:      true,
			expectOutcome: types.QueueOutcomeEvictedOther,
			expectErrIs:   types.ErrEvicted,
		},
		{
			name:          "not queued TTL expired",
			cause:         types.ErrTTLExpired,
			isQueued:      false,
			expectOutcome: types.QueueOutcomeRejectedOther,
			expectErrIs:   types.ErrTTLExpired,
		},
		{
			name:          "not queued context cancelled",
			cause:         context.Canceled,
			isQueued:      false,
			expectOutcome: types.QueueOutcomeRejectedOther,
			expectErrIs:   types.ErrContextCancelled,
		},
		{
			name:          "nil cause queued",
			cause:         nil,
			isQueued:      true,
			expectOutcome: types.QueueOutcomeEvictedOther,
			expectErrIs:   types.ErrEvicted,
		},
		{
			name:          "nil cause not queued",
			cause:         nil,
			isQueued:      false,
			expectOutcome: types.QueueOutcomeRejectedOther,
			expectErrIs:   types.ErrRejected,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			req := mocks.NewMockFlowControlRequest(100, "req-1", flowcontrol.FlowKey{})
			item := NewItem(context.Background(), req, time.Minute, now, nil, logr.Discard())
			if tc.isQueued {
				item.SetHandle(&mocks.MockQueueItemHandle{})
			}

			item.Finalize(tc.cause)

			finalState := item.FinalState()
			require.NotNil(t, finalState, "FinalState should not be nil")
			assert.Equal(t, tc.expectOutcome, finalState.Outcome, "Unexpected outcome")
			require.Error(t, finalState.Err, "An error should be set")
			assert.ErrorIs(t, finalState.Err, tc.expectErrIs, "Unexpected error type")
		})
	}
}

func TestFlowItem_Finalize_RecordsQueueDurationFromClock(t *testing.T) {
	t.Parallel()
	metrics.Register()

	const simulatedLag = 250 * time.Millisecond
	flowID := uniqueName("fake-clock-duration-flow")
	baseTime := time.Date(2026, time.January, 1, 0, 0, 0, 0, time.UTC)
	fakeClock := testclock.NewFakeClock(baseTime)

	req := mocks.NewMockFlowControlRequest(100, "req-clock", flowcontrol.FlowKey{ID: flowID, Priority: 0})
	item := NewItem(context.Background(), req, time.Minute, fakeClock.Now(), fakeClock, logr.Discard())

	fakeClock.Step(simulatedLag)
	item.FinalizeWithError(nil)

	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)

	var hist *dto.Histogram
	for _, mf := range families {
		if mf.GetName() != "llm_d_epp_flow_control_request_queue_duration_seconds" {
			continue
		}
		for _, m := range mf.GetMetric() {
			for _, lp := range m.GetLabel() {
				if lp.GetName() == "fairness_id" && lp.GetValue() == flowID {
					hist = m.GetHistogram()
					break
				}
			}
		}
	}
	require.NotNil(t, hist, "expected queue duration histogram series for flow %q", flowID)
	assert.Equal(t, uint64(1), hist.GetSampleCount())
	assert.InDelta(t, simulatedLag.Seconds(), hist.GetSampleSum(), 1e-6,
		"queue duration should be computed from the injected FakeClock rather than wall-clock time.Since")
}

// Sequential because this test reads the process-global Prometheus registry.
func TestFlowItem_Finalize_ResumedQueueDuration(t *testing.T) {
	metrics.Register()

	const simulatedLag = 125 * time.Millisecond
	resumedPool := uniqueName("resumed-item-duration-pool")
	freshPool := uniqueName("fresh-item-duration-pool")
	baseTime := time.Date(2026, time.January, 1, 0, 0, 0, 0, time.UTC)
	fakeClock := testclock.NewFakeClock(baseTime)

	resumedReq := mocks.NewMockFlowControlRequest(100, "req-resumed", flowcontrol.FlowKey{ID: "f-res", Priority: -10})
	resumedReq.InferencePoolNameV = resumedPool
	resumedReq.ResumedV = true
	resumedItem := NewItem(t.Context(), resumedReq, time.Minute, fakeClock.Now(), fakeClock, logr.Discard())
	// Flipping ResumedV after NewItem must not drop the booked resumed duration metric.
	resumedReq.ResumedV = false

	freshReq := mocks.NewMockFlowControlRequest(100, "req-fresh", flowcontrol.FlowKey{ID: "f-fresh", Priority: -10})
	freshReq.InferencePoolNameV = freshPool
	freshItem := NewItem(t.Context(), freshReq, time.Minute, fakeClock.Now(), fakeClock, logr.Discard())

	fakeClock.Step(simulatedLag)
	resumedItem.FinalizeWithError(nil)
	freshItem.FinalizeWithError(nil)

	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)

	findHist := func(pool string) *dto.Histogram {
		for _, mf := range families {
			if mf.GetName() != "llm_d_epp_flow_control_resumed_request_queue_duration_seconds" {
				continue
			}
			for _, m := range mf.GetMetric() {
				for _, lp := range m.GetLabel() {
					if lp.GetName() == "inference_pool" && lp.GetValue() == pool {
						return m.GetHistogram()
					}
				}
			}
		}
		return nil
	}

	resumedHist := findHist(resumedPool)
	require.NotNil(t, resumedHist, "expected resumed queue duration histogram series for pool %q", resumedPool)
	assert.Equal(t, uint64(1), resumedHist.GetSampleCount())
	assert.InDelta(t, simulatedLag.Seconds(), resumedHist.GetSampleSum(), 1e-6)

	assert.Nil(t, findHist(freshPool), "fresh request must not emit resumed queue duration series")
}
