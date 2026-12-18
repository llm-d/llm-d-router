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

package requestcontrol

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"sigs.k8s.io/controller-runtime/pkg/log"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts/mocks"
	fctypes "github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/types"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
	"github.com/llm-d/llm-d-router/pkg/epp/handlers"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
)

// --- Mocks ---

type mockSaturationDetector struct {
	flowcontrol.SaturationDetector
	SaturationFunc func(ctx context.Context, candidatePods []fwkdl.Endpoint) float64
}

func (m *mockSaturationDetector) Saturation(ctx context.Context, candidatePods []fwkdl.Endpoint) float64 {
	if m.SaturationFunc != nil {
		return m.SaturationFunc(ctx, candidatePods)
	}
	return 0.0
}

type mockFlowController struct {
	outcome           fctypes.QueueOutcome
	err               error
	called            bool
	delay             time.Duration
	request           flowcontrol.FlowControlRequest
	releasedRequestID string
}

func (m *mockFlowController) EnqueueAndWait(
	_ context.Context,
	request flowcontrol.FlowControlRequest,
) (fctypes.QueueOutcome, error) {
	m.called = true
	if m.delay > 0 {
		time.Sleep(m.delay)
	}
	m.request = request
	return m.outcome, m.err
}

func (m *mockFlowController) ReleaseDispatchReservation(requestID string) {
	m.releasedRequestID = requestID
}

func TestFlowControlAdmissionController_ReleaseDispatchReservation(t *testing.T) {
	t.Parallel()
	fc := &mockFlowController{}
	ac := NewFlowControlAdmissionController(fc, "pool", &mocks.MockEndpointCandidates{})

	ac.ReleaseDispatchReservation("request-1")

	require.Equal(t, "request-1", fc.releasedRequestID)
}

// --- Legacy Controller Tests ---

func TestLegacyAdmissionController_Admit(t *testing.T) {
	t.Parallel()
	ctx := logutil.NewTestLoggerIntoContext(context.Background())

	mockPods := []fwkdl.Endpoint{fwkdl.NewEndpoint(nil, nil)}

	testCases := []struct {
		name            string
		priority        int
		isSaturated     bool
		locatorPods     []fwkdl.Endpoint
		expectErr       bool
		expectErrCode   string
		expectErrSubstr string
	}{
		{
			name:        "non_sheddable_saturated_admit",
			priority:    0,
			isSaturated: true,
			locatorPods: mockPods,
			expectErr:   false,
		},
		{
			name:        "sheddable_not_saturated_admit",
			priority:    -1,
			isSaturated: false,
			locatorPods: mockPods,
			expectErr:   false,
		},
		{
			name:            "sheddable_saturated_reject",
			priority:        -1,
			isSaturated:     true,
			locatorPods:     mockPods,
			expectErr:       true,
			expectErrCode:   errcommon.ResourceExhausted,
			expectErrSubstr: "system saturated, sheddable request dropped",
		},
		{
			name:            "sheddable_no_pods_reject",
			priority:        -1,
			isSaturated:     true,
			locatorPods:     []fwkdl.Endpoint{},
			expectErr:       true,
			expectErrCode:   errcommon.ResourceExhausted,
			expectErrSubstr: "system saturated, sheddable request dropped",
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			reqCtx := &handlers.RequestContext{
				SchedulingRequest: &fwksched.InferenceRequest{RequestID: "test-req"},
				Request: &handlers.Request{
					Metadata: map[string]any{},
				},
			}
			mockDetector := &mockSaturationDetector{
				SaturationFunc: func(_ context.Context, _ []fwkdl.Endpoint) float64 {
					if tc.isSaturated {
						return 1.0
					}
					return 0.0
				},
			}
			endpointCandidates := &mocks.MockEndpointCandidates{Candidates: tc.locatorPods}
			ac := NewLegacyAdmissionController(mockDetector, endpointCandidates)

			err := ac.Admit(ctx, reqCtx, tc.priority)

			if !tc.expectErr {
				assert.NoError(t, err, "Admit() should not have returned an error for scenario: %s", tc.name)
			} else {
				require.Error(t, err, "Admit() should have returned an error for scenario: %s", tc.name)
				var e errcommon.Error
				if assert.ErrorAs(t, err, &e, "error should be of type errcommon.Error") {
					assert.Equal(t, tc.expectErrCode, e.Code, "incorrect error code for scenario: %s", tc.name)
					assert.Contains(t, e.Msg, tc.expectErrSubstr, "incorrect error message substring for scenario: %s", tc.name)
					assert.Equal(t, string(errcommon.RequestDroppedReasonSaturated), e.Headers[errcommon.RequestDroppedReasonHeaderKey],
						"a shed request must tell the client why it was dropped")
					assert.NotContains(t, e.Headers, errcommon.RetryAfterHeaderKey,
						"legacy admission rejections must not attach Retry-After")
				}
			}
		})
	}
}

func TestLegacyAdmissionController_AdmitByStage(t *testing.T) {
	t.Parallel()
	ctx := logutil.NewTestLoggerIntoContext(context.Background())

	// queueLoad scores a pool as the mean waiting queue of its endpoints over a threshold of 5. An empty pool scores
	// 1.0, so evaluating an empty stage rejects.
	queueLoad := func(_ context.Context, pool []fwkdl.Endpoint) float64 {
		if len(pool) == 0 {
			return 1.0
		}
		var total float64
		for _, ep := range pool {
			total += float64(ep.GetMetrics().WaitingQueueSize) / 5
		}
		return total / float64(len(pool))
	}
	// onStage scores like queueLoad when the pool is evaluated as the given stage ("" for no stage), and 0 otherwise.
	onStage := func(stage string) func(context.Context, []fwkdl.Endpoint) float64 {
		return func(ctx context.Context, pool []fwkdl.Endpoint) float64 {
			if flowcontrol.SaturationStageFromContext(ctx) != stage {
				return 0
			}
			return queueLoad(ctx, pool)
		}
	}
	endpoints := func(labels map[string]string, n, waiting int) []fwkdl.Endpoint {
		pool := make([]fwkdl.Endpoint, n)
		for i := range pool {
			pool[i] = fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{Labels: labels}, &fwkdl.Metrics{WaitingQueueSize: waiting})
		}
		return pool
	}
	// labeled sets the role label to role, an empty value included.
	labeled := func(role string, n, waiting int) []fwkdl.Endpoint {
		return endpoints(map[string]string{bylabel.RoleLabel: role}, n, waiting)
	}
	unlabeled := func(n, waiting int) []fwkdl.Endpoint {
		return endpoints(nil, n, waiting)
	}

	testCases := []struct {
		name      string
		detector  func(context.Context, []fwkdl.Endpoint) float64
		pods      []fwkdl.Endpoint
		expectErr bool
	}{
		// A pool split across the stages. The pool-wide mean of every rejected pool is below 1.0.
		{
			name:      "prefill_saturated_decode_idle_reject",
			pods:      slices.Concat(labeled(bylabel.RolePrefill, 2, 15), labeled(bylabel.RoleDecode, 6, 0)),
			expectErr: true,
		},
		{
			name:      "decode_saturated_prefill_idle_reject",
			pods:      slices.Concat(labeled(bylabel.RolePrefill, 4, 0), labeled(bylabel.RoleDecode, 4, 6)),
			expectErr: true,
		},
		{
			name: "both_stages_below_admit",
			pods: slices.Concat(labeled(bylabel.RolePrefill, 2, 4), labeled(bylabel.RoleDecode, 6, 2)),
		},
		{
			name:      "encode_prefill_counts_as_prefill_reject",
			pods:      slices.Concat(labeled(bylabel.RoleEncodePrefill, 2, 15), labeled(bylabel.RoleDecode, 6, 0)),
			expectErr: true,
		},
		// The interleaved endpoint is the only member of the saturated stage.
		{
			name:      "interleaved_endpoint_saturates_prefill_stage_reject",
			pods:      slices.Concat(labeled(bylabel.RolePrefillDecode, 1, 10), labeled(bylabel.RoleDecode, 3, 0)),
			expectErr: true,
		},
		{
			name:      "interleaved_endpoint_saturates_decode_stage_reject",
			pods:      slices.Concat(labeled(bylabel.RolePrefill, 3, 0), labeled(bylabel.RolePrefillDecode, 1, 10)),
			expectErr: true,
		},
		{
			name:      "encode_prefill_decode_counts_as_decode_reject",
			pods:      slices.Concat(labeled(bylabel.RolePrefill, 3, 0), labeled(bylabel.RoleEncodePrefillDecode, 1, 10)),
			expectErr: true,
		},
		{
			name:      "split_pool_prefill_stage_carries_its_stage_reject",
			detector:  onStage(flowcontrol.SaturationStagePrefill),
			pods:      slices.Concat(labeled(bylabel.RolePrefill, 2, 15), labeled(bylabel.RoleDecode, 6, 0)),
			expectErr: true,
		},
		{
			name:      "split_pool_decode_stage_carries_its_stage_reject",
			detector:  onStage(flowcontrol.SaturationStageDecode),
			pods:      slices.Concat(labeled(bylabel.RolePrefill, 4, 0), labeled(bylabel.RoleDecode, 4, 6)),
			expectErr: true,
		},
		// Endpoints that serve neither stage.
		{
			name: "idle_encode_endpoints_do_not_dilute_prefill_reject",
			pods: slices.Concat(
				labeled(bylabel.RoleEncode, 4, 0), labeled(bylabel.RolePrefill, 1, 6), labeled(bylabel.RoleDecode, 1, 0)),
			expectErr: true,
		},
		{
			name: "busy_endpoint_with_unrecognized_role_is_left_out_admit",
			pods: slices.Concat(
				labeled("unrecognized", 1, 30), labeled(bylabel.RolePrefill, 1, 0), labeled(bylabel.RoleDecode, 1, 0)),
		},
		{
			name:      "empty_role_label_does_not_dilute_decode_reject",
			detector:  onStage(flowcontrol.SaturationStageDecode),
			pods:      slices.Concat(labeled(bylabel.RoleDecode, 1, 6), labeled("", 3, 0)),
			expectErr: true,
		},
		{
			name:      "prefill_next_to_encode_only_evaluated_as_prefill_stage_reject",
			detector:  onStage(flowcontrol.SaturationStagePrefill),
			pods:      slices.Concat(labeled(bylabel.RoleEncode, 3, 0), labeled(bylabel.RolePrefill, 1, 6)),
			expectErr: true,
		},
		{
			name:      "pool_outside_both_stages_evaluated_whole_without_a_stage_reject",
			detector:  onStage(""),
			pods:      labeled(bylabel.RoleEncode, 2, 10),
			expectErr: true,
		},
		// A pool that is a single stage.
		{
			name: "unlabeled_pool_below_admit",
			pods: slices.Concat(unlabeled(1, 15), unlabeled(7, 0)),
		},
		{
			name:      "unlabeled_pool_saturated_reject",
			pods:      unlabeled(4, 5),
			expectErr: true,
		},
		{
			name:      "unlabeled_pool_evaluated_as_decode_stage_reject",
			detector:  onStage(flowcontrol.SaturationStageDecode),
			pods:      unlabeled(1, 6),
			expectErr: true,
		},
		{
			name:      "prefill_only_pool_evaluated_as_prefill_stage_reject",
			detector:  onStage(flowcontrol.SaturationStagePrefill),
			pods:      labeled(bylabel.RolePrefill, 2, 6),
			expectErr: true,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			reqCtx := &handlers.RequestContext{
				SchedulingRequest: &fwksched.InferenceRequest{RequestID: "test-req"},
				Request:           &handlers.Request{Metadata: map[string]any{}},
			}
			detector := queueLoad
			if tc.detector != nil {
				detector = tc.detector
			}
			ac := NewLegacyAdmissionController(
				&mockSaturationDetector{SaturationFunc: detector},
				&mocks.MockEndpointCandidates{Candidates: tc.pods},
			)

			err := ac.Admit(ctx, reqCtx, -1)

			if !tc.expectErr {
				require.NoError(t, err)
				return
			}
			var e errcommon.Error
			require.ErrorAs(t, err, &e)
			assert.Equal(t, errcommon.ResourceExhausted, e.Code)
		})
	}
}

func TestLegacyAdmissionController_Admit_SaturatedStageHeader(t *testing.T) {
	t.Parallel()
	ctx := logutil.NewTestLoggerIntoContext(context.Background())

	labeled := func(role string, queueSize int) fwkdl.Endpoint {
		return fwkdl.NewEndpoint(
			&fwkdl.EndpointMetadata{Labels: map[string]string{bylabel.RoleLabel: role}},
			&fwkdl.Metrics{WaitingQueueSize: queueSize},
		)
	}
	queueLoad := func(_ context.Context, eps []fwkdl.Endpoint) float64 {
		var total int
		for _, ep := range eps {
			total += ep.GetMetrics().WaitingQueueSize
		}
		return float64(total) / float64(len(eps)*5)
	}

	tests := []struct {
		name      string
		pods      []fwkdl.Endpoint
		wantStage string
	}{
		{
			name:      "disaggregated_prefill_saturated",
			pods:      []fwkdl.Endpoint{labeled(bylabel.RolePrefill, 10), labeled(bylabel.RoleDecode, 0)},
			wantStage: flowcontrol.SaturationStagePrefill,
		},
		{
			name:      "disaggregated_decode_saturated",
			pods:      []fwkdl.Endpoint{labeled(bylabel.RolePrefill, 0), labeled(bylabel.RoleDecode, 10)},
			wantStage: flowcontrol.SaturationStageDecode,
		},
		{
			name:      "disaggregated_both_saturated",
			pods:      []fwkdl.Endpoint{labeled(bylabel.RolePrefill, 10), labeled(bylabel.RoleDecode, 10)},
			wantStage: flowcontrol.SaturationStageBoth,
		},
		{
			name:      "colocated_only_omits_header",
			pods:      []fwkdl.Endpoint{labeled(bylabel.RolePrefillDecode, 10), labeled(bylabel.RolePrefillDecode, 10)},
			wantStage: "",
		},
		{
			name:      "monolithic_unlabeled_omits_header",
			pods:      []fwkdl.Endpoint{fwkdl.NewEndpoint(nil, &fwkdl.Metrics{WaitingQueueSize: 10})},
			wantStage: "",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			reqCtx := &handlers.RequestContext{
				SchedulingRequest: &fwksched.InferenceRequest{RequestID: "test-req"},
				Request:           &handlers.Request{Metadata: map[string]any{}},
			}
			ac := NewLegacyAdmissionController(
				&mockSaturationDetector{SaturationFunc: queueLoad},
				&mocks.MockEndpointCandidates{Candidates: tc.pods},
			)
			err := ac.Admit(ctx, reqCtx, -1)
			var e errcommon.Error
			require.ErrorAs(t, err, &e)
			assert.Equal(t, errcommon.ResourceExhausted, e.Code)
			if tc.wantStage == "" {
				assert.NotContains(t, e.Headers, errcommon.SaturatedStageHeaderKey)
			} else {
				assert.Equal(t, tc.wantStage, e.Headers[errcommon.SaturatedStageHeaderKey])
			}
		})
	}
}

// Admit evaluates the stages for every sheddable request, so a pool that is a single stage is passed to the detector
// as is and must not cost an allocation per endpoint.
func TestLegacyAdmissionController_Admit_SingleStagePoolAllocations(t *testing.T) {
	ctx := context.Background()
	reqCtx := &handlers.RequestContext{
		SchedulingRequest: &fwksched.InferenceRequest{RequestID: "test-req"},
		Request:           &handlers.Request{Metadata: map[string]any{}},
	}
	for name, labels := range map[string]map[string]string{
		"unlabeled":    nil,
		"prefill_only": {bylabel.RoleLabel: bylabel.RolePrefill},
	} {
		t.Run(name, func(t *testing.T) {
			var evaluated []fwkdl.Endpoint
			detector := &mockSaturationDetector{SaturationFunc: func(_ context.Context, pool []fwkdl.Endpoint) float64 {
				evaluated = pool
				return 0
			}}
			allocs := func(n int) float64 {
				pool := make([]fwkdl.Endpoint, n)
				for i := range pool {
					pool[i] = fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{Labels: labels}, &fwkdl.Metrics{})
				}
				ac := NewLegacyAdmissionController(detector, &mocks.MockEndpointCandidates{
					LocateFunc: func(context.Context, map[string]any) []fwkdl.Endpoint { return pool },
				})
				allocs := testing.AllocsPerRun(100, func() {
					if err := ac.Admit(ctx, reqCtx, -1); err != nil {
						t.Fatal(err)
					}
				})
				require.Same(t, &pool[0], &evaluated[0], "the pool must reach the detector as is")
				return allocs
			}
			assert.Equal(t, allocs(1), allocs(256), "allocations must not grow with the size of the pool")
		})
	}
}

// --- Flow Control Controller Tests ---

func TestFlowControlRequestAdapter(t *testing.T) {
	t.Parallel()

	testCases := []struct {
		name            string
		requestID       string
		fairnessID      string
		priority        int
		requestByteSize uint64
		requestTTL      time.Duration
		expectFlowKey   flowcontrol.FlowKey
	}{
		{
			name:            "simple",
			requestID:       "req-1",
			fairnessID:      "flow-1",
			priority:        10,
			requestByteSize: 1024,
			requestTTL:      2 * time.Second,
			expectFlowKey:   flowcontrol.FlowKey{ID: "flow-1", Priority: 10},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			fcReq := &flowControlRequest{
				fairnessID:          tc.fairnessID,
				priority:            tc.priority,
				requestByteSize:     tc.requestByteSize,
				initialEffectiveTTL: tc.requestTTL,
				inferenceRequest:    &fwksched.InferenceRequest{RequestID: tc.requestID},
			}

			assert.Equal(t, tc.requestID, fcReq.ID(), "ID() mismatch")
			assert.Equal(t, tc.requestByteSize, fcReq.ByteSize(), "ByteSize() mismatch")
			assert.Equal(t, tc.expectFlowKey, fcReq.FlowKey(), "FlowKey() mismatch")
			assert.Equal(t, tc.requestTTL, fcReq.InitialEffectiveTTL(), "InitialEffectiveTTL() mismatch")
		})
	}
}

func TestFlowControlAdmissionController_RequestTTL(t *testing.T) {
	t.Parallel()

	testCases := []struct {
		name           string
		headerName     string
		header         string
		headerPresent  bool
		wantTTL        time.Duration
		wantInvalidLog bool
	}{
		{name: "valid", headerName: metadata.InferenceTTLHeaderKey, header: " 2s ", headerPresent: true, wantTTL: 2 * time.Second},
		{name: "missing"},
		{name: "empty", headerName: metadata.InferenceTTLHeaderKey, header: " ", headerPresent: true, wantInvalidLog: true},
		{name: "malformed", headerName: metadata.InferenceTTLHeaderKey, header: "soon", headerPresent: true, wantInvalidLog: true},
		{name: "overflow", headerName: metadata.InferenceTTLHeaderKey, header: "999999999999999999999h", headerPresent: true, wantInvalidLog: true},
		{name: "zero", headerName: metadata.InferenceTTLHeaderKey, header: "0s", headerPresent: true, wantInvalidLog: true},
		{name: "negative", headerName: metadata.InferenceTTLHeaderKey, header: "-1s", headerPresent: true, wantInvalidLog: true},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			writer := &strings.Builder{}
			ctx := log.IntoContext(context.Background(), logutil.NewTestLoggerWithWriter(writer))
			headers := map[string]string{}
			if tc.headerPresent {
				headers[tc.headerName] = tc.header
			}
			reqCtx := &handlers.RequestContext{
				SchedulingRequest: &fwksched.InferenceRequest{RequestID: "test-req"},
				Request:           &handlers.Request{Headers: headers, Metadata: map[string]any{}},
			}
			fc := &mockFlowController{outcome: fctypes.QueueOutcomeDispatched}
			controller := NewFlowControlAdmissionController(fc, "pool", &mocks.MockEndpointCandidates{})

			err := controller.Admit(ctx, reqCtx, 0)

			require.NoError(t, err)
			require.NotNil(t, fc.request)
			assert.Equal(t, tc.wantTTL, fc.request.InitialEffectiveTTL())
			if tc.wantInvalidLog {
				assert.Contains(t, writer.String(), "Ignoring invalid request TTL header")
				assert.Contains(t, writer.String(), `"requestID": "test-req"`)
				assert.Contains(t, writer.String(), fmt.Sprintf(`"value": %q`, tc.header))
			} else {
				assert.NotContains(t, writer.String(), "Ignoring invalid request TTL header")
			}
		})
	}
}

func TestFlowControlAdmissionController_Admit(t *testing.T) {
	t.Parallel()
	ctx := logutil.NewTestLoggerIntoContext(context.Background())

	testCases := []struct {
		name            string
		priority        int
		fcOutcome       fctypes.QueueOutcome
		fcErr           error
		locatorPods     []fwkdl.Endpoint
		expectErr       bool
		expectErrCode   string
		expectErrSubstr string
		expectHeaders   map[string]string
	}{
		{
			name:      "sheddable_dispatched",
			priority:  -1,
			fcOutcome: fctypes.QueueOutcomeDispatched,
			expectErr: false,
		},
		{
			name:      "non_sheddable_dispatched",
			priority:  0,
			fcOutcome: fctypes.QueueOutcomeDispatched,
			expectErr: false,
		},
		{
			name:            "fc_reject_capacity",
			priority:        0,
			fcOutcome:       fctypes.QueueOutcomeRejectedCapacity,
			fcErr:           fmt.Errorf("%w: %w", fctypes.ErrRejected, fctypes.ErrQueueAtCapacity),
			expectErr:       true,
			expectErrCode:   errcommon.ResourceExhausted,
			expectErrSubstr: "queue at capacity",
			expectHeaders:   map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonSaturated)},
		},
		{
			name:            "fc_reject_capacity_with_retry_after",
			priority:        0,
			fcOutcome:       fctypes.QueueOutcomeRejectedCapacity,
			fcErr:           fmt.Errorf("%w: %w", fctypes.ErrRejected, &fctypes.QueueCapacityError{RetryAfterHint: 7 * time.Second}),
			expectErr:       true,
			expectErrCode:   errcommon.ResourceExhausted,
			expectErrSubstr: "queue at capacity",
			expectHeaders: map[string]string{
				errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonSaturated),
				errcommon.RetryAfterHeaderKey:           "7",
			},
		},
		{
			name:            "fc_reject_capacity_with_saturated_stage_and_retry_after",
			priority:        0,
			fcOutcome:       fctypes.QueueOutcomeRejectedCapacity,
			fcErr:           &fctypes.SaturatedStageError{Stage: flowcontrol.SaturationStagePrefill, Err: fmt.Errorf("%w: %w", fctypes.ErrRejected, &fctypes.QueueCapacityError{RetryAfterHint: 5 * time.Second})},
			expectErr:       true,
			expectErrCode:   errcommon.ResourceExhausted,
			expectErrSubstr: "queue at capacity",
			expectHeaders: map[string]string{
				errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonSaturated),
				errcommon.RetryAfterHeaderKey:           "5",
				errcommon.SaturatedStageHeaderKey:       flowcontrol.SaturationStagePrefill,
			},
		},
		{
			name:            "fc_evict_ttl_with_saturated_stage",
			priority:        0,
			fcOutcome:       fctypes.QueueOutcomeEvictedTTL,
			fcErr:           &fctypes.SaturatedStageError{Stage: flowcontrol.SaturationStageDecode, Err: fmt.Errorf("%w: %w", fctypes.ErrEvicted, fctypes.ErrTTLExpired)},
			locatorPods:     []fwkdl.Endpoint{fwkdl.NewEndpoint(nil, nil)},
			expectErr:       true,
			expectErrCode:   errcommon.ResourceExhausted,
			expectErrSubstr: "request timed out in queue",
			expectHeaders: map[string]string{
				errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonTTLExpired),
				errcommon.SaturatedStageHeaderKey:       flowcontrol.SaturationStageDecode,
			},
		},
		{
			name:            "fc_evict_ttl_empty_pool_omits_saturated_stage",
			priority:        0,
			fcOutcome:       fctypes.QueueOutcomeEvictedTTL,
			fcErr:           &fctypes.SaturatedStageError{Stage: flowcontrol.SaturationStageBoth, Err: fmt.Errorf("%w: %w", fctypes.ErrEvicted, fctypes.ErrTTLExpired)},
			locatorPods:     []fwkdl.Endpoint{},
			expectErr:       true,
			expectErrCode:   errcommon.ServiceUnavailable,
			expectErrSubstr: "request timed out in queue and no endpoints are available",
			expectHeaders:   map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonNoEndpoints)},
		},
		{
			name:            "fc_reject_flow_limit",
			priority:        0,
			fcOutcome:       fctypes.QueueOutcomeRejectedCapacity,
			fcErr:           fmt.Errorf("%w: %w: %w", fctypes.ErrRejected, fctypes.ErrQueueAtCapacity, fctypes.ErrFlowAtCapacity),
			expectErr:       true,
			expectErrCode:   errcommon.ResourceExhausted,
			expectErrSubstr: "per-flow limit reached",
			expectHeaders:   map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonFlowLimit)},
		},
		{
			name:            "fc_reject_no_endpoints",
			priority:        0,
			fcOutcome:       fctypes.QueueOutcomeRejectedNoEndpoints,
			fcErr:           fmt.Errorf("%w: %w", fctypes.ErrRejected, fctypes.ErrNoEndpoints),
			expectErr:       true,
			expectErrCode:   errcommon.ServiceUnavailable,
			expectErrSubstr: "no endpoints available",
			expectHeaders:   map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonNoEndpoints)},
		},
		{
			name:            "fc_evict_ttl",
			priority:        0,
			fcOutcome:       fctypes.QueueOutcomeEvictedTTL,
			fcErr:           fmt.Errorf("%w: %w", fctypes.ErrEvicted, fctypes.ErrTTLExpired),
			locatorPods:     []fwkdl.Endpoint{fwkdl.NewEndpoint(nil, nil)},
			expectErr:       true,
			expectErrCode:   errcommon.ResourceExhausted,
			expectErrSubstr: "request timed out in queue",
			expectHeaders:   map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonTTLExpired)},
		},
		{
			name:            "fc_evict_ttl_empty_pool",
			priority:        0,
			fcOutcome:       fctypes.QueueOutcomeEvictedTTL,
			fcErr:           fmt.Errorf("%w: %w", fctypes.ErrEvicted, fctypes.ErrTTLExpired),
			locatorPods:     []fwkdl.Endpoint{},
			expectErr:       true,
			expectErrCode:   errcommon.ServiceUnavailable,
			expectErrSubstr: "request timed out in queue and no endpoints are available",
			expectHeaders:   map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonNoEndpoints)},
		},
		{
			name:            "fc_evict_context_cancelled",
			priority:        0,
			fcOutcome:       fctypes.QueueOutcomeEvictedContextCancelled,
			fcErr:           fmt.Errorf("%w: %w", fctypes.ErrEvicted, fctypes.ErrContextCancelled),
			expectErr:       true,
			expectErrCode:   errcommon.ServiceUnavailable,
			expectErrSubstr: "client disconnected",
			expectHeaders:   map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonContextCancelled)},
		},
		{
			name:            "fc_reject_other",
			priority:        0,
			fcOutcome:       fctypes.QueueOutcomeRejectedOther,
			fcErr:           fmt.Errorf("%w: configuration error", fctypes.ErrRejected),
			expectErr:       true,
			expectErrCode:   errcommon.Internal,
			expectErrSubstr: "internal flow control error",
			expectHeaders:   map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonInternal)},
		},
		{
			name:            "fc_reject_other_preadmission_ttl",
			priority:        0,
			fcOutcome:       fctypes.QueueOutcomeRejectedOther,
			fcErr:           fmt.Errorf("%w: %w", fctypes.ErrRejected, fctypes.ErrTTLExpired),
			locatorPods:     []fwkdl.Endpoint{fwkdl.NewEndpoint(nil, nil)},
			expectErr:       true,
			expectErrCode:   errcommon.ResourceExhausted,
			expectErrSubstr: "request timed out in queue",
			expectHeaders:   map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonTTLExpired)},
		},
		{
			name:            "fc_reject_other_preadmission_ttl_empty_pool",
			priority:        0,
			fcOutcome:       fctypes.QueueOutcomeRejectedOther,
			fcErr:           fmt.Errorf("%w: %w", fctypes.ErrRejected, fctypes.ErrTTLExpired),
			locatorPods:     []fwkdl.Endpoint{},
			expectErr:       true,
			expectErrCode:   errcommon.ServiceUnavailable,
			expectErrSubstr: "request timed out in queue and no endpoints are available",
			expectHeaders:   map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonNoEndpoints)},
		},
		{
			name:            "fc_evict_other",
			priority:        0,
			fcOutcome:       fctypes.QueueOutcomeEvictedOther,
			fcErr:           fmt.Errorf("%w: internal error", fctypes.ErrEvicted),
			expectErr:       true,
			expectErrCode:   errcommon.Internal,
			expectErrSubstr: "internal flow control error",
			expectHeaders:   map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonInternal)},
		},
		{
			name:            "fc_missing_family_sentinel",
			priority:        0,
			fcOutcome:       fctypes.QueueOutcomeRejectedOther,
			fcErr:           errors.New("no family sentinel"),
			expectErr:       true,
			expectErrCode:   errcommon.Internal,
			expectErrSubstr: "internal flow control error",
			expectHeaders:   map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonInternal)},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			reqCtx := &handlers.RequestContext{
				SchedulingRequest: &fwksched.InferenceRequest{RequestID: "test-req"},
				Request: &handlers.Request{
					Metadata: map[string]any{},
				},
			}
			fc := &mockFlowController{outcome: tc.fcOutcome, err: tc.fcErr}
			ac := NewFlowControlAdmissionController(fc, "pool", &mocks.MockEndpointCandidates{Candidates: tc.locatorPods})

			err := ac.Admit(ctx, reqCtx, tc.priority)

			assert.True(t, fc.called, "FlowController should have been called for scenario: %s", tc.name)

			if !tc.expectErr {
				assert.NoError(t, err, "Admit() returned an unexpected error for scenario: %s", tc.name)
			} else {
				require.Error(t, err, "Admit() should have returned an error for scenario: %s", tc.name)
				var e errcommon.Error
				if assert.ErrorAs(t, err, &e, "error should be of type errcommon.Error") {
					assert.Equal(t, tc.expectErrCode, e.Code, "incorrect error code for scenario: %s", tc.name)
					assert.Contains(t, e.Msg, tc.expectErrSubstr, "incorrect error message substring for scenario: %s", tc.name)
					assert.Equal(t, tc.expectHeaders, e.Headers, "incorrect headers for scenario: %s", tc.name)
				}
			}
		})
	}
}

func TestFlowControlAdmissionController_StampsQueueDuration(t *testing.T) {
	t.Parallel()
	ctx := logutil.NewTestLoggerIntoContext(context.Background())

	newReqCtx := func() *handlers.RequestContext {
		return &handlers.RequestContext{
			SchedulingRequest: &fwksched.InferenceRequest{RequestID: "test-req"},
			Request:           &handlers.Request{Metadata: map[string]any{}},
		}
	}

	t.Run("flow control stamps duration on dispatch", func(t *testing.T) {
		t.Parallel()
		reqCtx := newReqCtx()
		fc := &mockFlowController{outcome: fctypes.QueueOutcomeDispatched, delay: 5 * time.Millisecond}
		ac := NewFlowControlAdmissionController(fc, "pool", &mocks.MockEndpointCandidates{})

		require.NoError(t, ac.Admit(ctx, reqCtx, 0))
		assert.True(t, reqCtx.FlowControlAdmitted)
		assert.GreaterOrEqual(t, reqCtx.FlowControlQueueDuration, 5*time.Millisecond)
	})

	t.Run("flow control leaves fields unset on rejection", func(t *testing.T) {
		t.Parallel()
		reqCtx := newReqCtx()
		fc := &mockFlowController{
			outcome: fctypes.QueueOutcomeRejectedCapacity,
			err:     fmt.Errorf("%w: %w", fctypes.ErrRejected, fctypes.ErrQueueAtCapacity),
			delay:   5 * time.Millisecond,
		}
		ac := NewFlowControlAdmissionController(fc, "pool", &mocks.MockEndpointCandidates{})

		require.Error(t, ac.Admit(ctx, reqCtx, 0))
		assert.False(t, reqCtx.FlowControlAdmitted)
		assert.Zero(t, reqCtx.FlowControlQueueDuration)
	})

	t.Run("legacy admission does not stamp", func(t *testing.T) {
		t.Parallel()
		reqCtx := newReqCtx()
		ac := NewLegacyAdmissionController(&mockSaturationDetector{}, &mocks.MockEndpointCandidates{})

		require.NoError(t, ac.Admit(ctx, reqCtx, 0))
		assert.False(t, reqCtx.FlowControlAdmitted)
	})
}

func TestTranslateFlowControlError(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name           string
		err            error
		ttlPoolEmpty   bool
		wantCode       string
		wantReason     string
		wantRetryAfter string
		wantNil        bool
	}{
		{
			name:    "nil means dispatched and returns nil",
			err:     nil,
			wantNil: true,
		},
		{
			name:       "capacity rejection returns 429",
			err:        fmt.Errorf("%w: %w", fctypes.ErrRejected, fctypes.ErrQueueAtCapacity),
			wantCode:   errcommon.ResourceExhausted,
			wantReason: string(errcommon.RequestDroppedReasonSaturated),
		},
		{
			name:           "capacity_rejection_with_retry_after_hint",
			err:            fmt.Errorf("%w: %w", fctypes.ErrRejected, &fctypes.QueueCapacityError{RetryAfterHint: 5 * time.Second}),
			wantCode:       errcommon.ResourceExhausted,
			wantReason:     string(errcommon.RequestDroppedReasonSaturated),
			wantRetryAfter: "5",
		},
		{
			name:       "capacity_rejection_with_zero_hint_omits_retry_after",
			err:        fmt.Errorf("%w: %w", fctypes.ErrRejected, &fctypes.QueueCapacityError{}),
			wantCode:   errcommon.ResourceExhausted,
			wantReason: string(errcommon.RequestDroppedReasonSaturated),
		},
		{
			name:       "capacity_rejection_with_sub_second_hint_omits_retry_after",
			err:        fmt.Errorf("%w: %w", fctypes.ErrRejected, &fctypes.QueueCapacityError{RetryAfterHint: 500 * time.Millisecond}),
			wantCode:   errcommon.ResourceExhausted,
			wantReason: string(errcommon.RequestDroppedReasonSaturated),
		},
		{
			name:       "per-flow limit rejection returns 429 with its own reason",
			err:        fmt.Errorf("%w: %w: %w", fctypes.ErrRejected, fctypes.ErrQueueAtCapacity, fctypes.ErrFlowAtCapacity),
			wantCode:   errcommon.ResourceExhausted,
			wantReason: string(errcommon.RequestDroppedReasonFlowLimit),
		},
		{
			name:       "no-endpoints rejection returns 503",
			err:        fmt.Errorf("%w: %w", fctypes.ErrRejected, fctypes.ErrNoEndpoints),
			wantCode:   errcommon.ServiceUnavailable,
			wantReason: string(errcommon.RequestDroppedReasonNoEndpoints),
		},
		{
			name:       "TTL expiry with endpoints returns 429",
			err:        fmt.Errorf("%w: %w", fctypes.ErrEvicted, fctypes.ErrTTLExpired),
			wantCode:   errcommon.ResourceExhausted,
			wantReason: string(errcommon.RequestDroppedReasonTTLExpired),
		},
		{
			name:         "TTL expiry with empty pool returns 503",
			err:          fmt.Errorf("%w: %w", fctypes.ErrEvicted, fctypes.ErrTTLExpired),
			ttlPoolEmpty: true,
			wantCode:     errcommon.ServiceUnavailable,
			wantReason:   string(errcommon.RequestDroppedReasonNoEndpoints),
		},
		{
			// The regime is carried by the error itself, so the mapping must not depend on a pool probe.
			name:       "no-endpoint budget expiry returns 503",
			err:        fmt.Errorf("%w: %w: %w", fctypes.ErrEvicted, fctypes.ErrTTLExpired, fctypes.ErrNoEndpoints),
			wantCode:   errcommon.ServiceUnavailable,
			wantReason: string(errcommon.RequestDroppedReasonNoEndpoints),
		},
		{
			name:       "context cancellation returns 503",
			err:        fmt.Errorf("%w: %w", fctypes.ErrEvicted, fctypes.ErrContextCancelled),
			wantCode:   errcommon.ServiceUnavailable,
			wantReason: string(errcommon.RequestDroppedReasonContextCancelled),
		},
		{
			name:       "shutdown eviction returns 503",
			err:        fmt.Errorf("%w: %w", fctypes.ErrEvicted, fctypes.ErrFlowControllerNotRunning),
			wantCode:   errcommon.ServiceUnavailable,
			wantReason: string(errcommon.RequestDroppedReasonShuttingDown),
		},
		{
			name:       "shutdown rejection returns 503",
			err:        fmt.Errorf("%w: %w", fctypes.ErrRejected, fctypes.ErrFlowControllerNotRunning),
			wantCode:   errcommon.ServiceUnavailable,
			wantReason: string(errcommon.RequestDroppedReasonShuttingDown),
		},
		{
			name:       "pre-admission TTL rejection maps like TTL eviction",
			err:        fmt.Errorf("%w: %w", fctypes.ErrRejected, fctypes.ErrTTLExpired),
			wantCode:   errcommon.ResourceExhausted,
			wantReason: string(errcommon.RequestDroppedReasonTTLExpired),
		},
		{
			name:         "pre-admission TTL rejection with empty pool maps like TTL eviction",
			err:          fmt.Errorf("%w: %w", fctypes.ErrRejected, fctypes.ErrTTLExpired),
			ttlPoolEmpty: true,
			wantCode:     errcommon.ServiceUnavailable,
			wantReason:   string(errcommon.RequestDroppedReasonNoEndpoints),
		},
		{
			name:       "pre-admission cancellation rejection maps like cancellation eviction",
			err:        fmt.Errorf("%w: %w", fctypes.ErrRejected, fctypes.ErrContextCancelled),
			wantCode:   errcommon.ServiceUnavailable,
			wantReason: string(errcommon.RequestDroppedReasonContextCancelled),
		},
		{
			name:       "shutdown takes precedence over TTL",
			err:        fmt.Errorf("%w: %w: %w", fctypes.ErrRejected, fctypes.ErrFlowControllerNotRunning, fctypes.ErrTTLExpired),
			wantCode:   errcommon.ServiceUnavailable,
			wantReason: string(errcommon.RequestDroppedReasonShuttingDown),
		},
		{
			name:       "family sentinel without a recognized cause returns 500",
			err:        fmt.Errorf("%w: unexpected failure", fctypes.ErrRejected),
			wantCode:   errcommon.Internal,
			wantReason: string(errcommon.RequestDroppedReasonInternal),
		},
		{
			name:       "missing family sentinel returns 500",
			err:        errors.New("unexpected failure"),
			wantCode:   errcommon.Internal,
			wantReason: string(errcommon.RequestDroppedReasonInternal),
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			result := translateFlowControlError(tt.err, func() bool { return tt.ttlPoolEmpty })
			if tt.wantNil {
				require.NoError(t, result)
				return
			}
			require.Error(t, result)
			var e errcommon.Error
			require.ErrorAs(t, result, &e)
			assert.Equal(t, tt.wantCode, e.Code)
			if tt.wantReason != "" {
				assert.Equal(t, tt.wantReason, e.Headers[errcommon.RequestDroppedReasonHeaderKey],
					"drop reason header should match")
			}
			if tt.wantRetryAfter != "" {
				assert.Equal(t, tt.wantRetryAfter, e.Headers[errcommon.RetryAfterHeaderKey],
					"retry-after header should match")
			} else {
				assert.NotContains(t, e.Headers, errcommon.RetryAfterHeaderKey,
					"retry-after header should be omitted")
			}
		})
	}
}
