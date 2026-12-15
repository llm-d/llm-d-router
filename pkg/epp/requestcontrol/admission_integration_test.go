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

package requestcontrol

import (
	"context"
	"sync/atomic"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/utils/clock"
	testclock "k8s.io/utils/clock/testing"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts/mocks"
	fccontroller "github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/controller"
	fcregistry "github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/registry"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/bandselection"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/fairness/globalstrict"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/ordering/fcfs"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/usagelimits"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
	"github.com/llm-d/llm-d-router/pkg/epp/handlers"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

// This file covers the admission-to-controller seam with a REAL FlowController and FlowRegistry
// behind FlowControlAdmissionController, complementing admission_test.go (which mocks the flow
// controller) and the flowcontrol integration suite (which enters at EnqueueAndWait). It asserts
// the externally visible contract of Admit for every terminal flow control outcome: the
// errcommon.Error code and the x-llm-d-request-dropped-reason header.

// realFlowControlHarness wires a FlowControlAdmissionController to a real FlowController and
// FlowRegistry, following the construction pattern of the flowcontrol integration suite
// (pkg/epp/flowcontrol/integration_helpers_test.go).
type realFlowControlHarness struct {
	cancel context.CancelFunc
	ac     *FlowControlAdmissionController
	reg    *fcregistry.FlowRegistry
}

// realFlowControlOpts selects the knobs each outcome needs: a fixed saturation level (1.0 keeps
// requests queued), the candidate pool (empty vs. non-empty steers capacity-rejection
// classification), the controller-default request TTL, and optional per-band and per-flow request caps.
type realFlowControlOpts struct {
	poolName        string
	saturation      float64
	saturationFn    func(ctx context.Context, endpoints []fwkdl.Endpoint) float64
	candidates      []fwkdl.Endpoint
	requestTTL      time.Duration // Defaults to one minute (effectively "never" for these tests).
	bandMaxRequests uint64        // Zero means unbounded.
	flowMaxRequests uint64        // Zero means unbounded.
	clock           clock.WithTicker
	onProbe         func()
}

func newRealFlowControlHarness(t *testing.T, opts realFlowControlOpts) *realFlowControlHarness {
	t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)

	handle := testutils.NewTestHandle(ctx)
	orderingPlugin, err := fcfs.FCFSOrderingPolicyFactory("fcfs", nil, handle)
	require.NoError(t, err)
	fairnessPlugin, err := globalstrict.GlobalStrictFairnessPolicyFactory("global-strict", nil, handle)
	require.NoError(t, err)
	defaults := fcregistry.PriorityBandPolicyDefaults{
		OrderingPolicy: orderingPlugin.(flowcontrol.OrderingPolicy),
		FairnessPolicy: fairnessPlugin.(flowcontrol.FairnessPolicy),
	}

	bandOpts := []fcregistry.PriorityBandConfigOption{fcregistry.WithBandMaxBytes(10_000_000)}
	if opts.bandMaxRequests > 0 {
		bandOpts = append(bandOpts, fcregistry.WithBandMaxRequests(opts.bandMaxRequests))
	}
	if opts.flowMaxRequests > 0 {
		bandOpts = append(bandOpts, fcregistry.WithBandMaxRequestsPerFlow(opts.flowMaxRequests))
	}
	band, err := fcregistry.NewPriorityBandConfig(0, defaults, bandOpts...)
	require.NoError(t, err)
	regCfg, err := fcregistry.NewConfig(defaults, fcregistry.WithPriorityBand(band))
	require.NoError(t, err)
	reg := fcregistry.NewFlowRegistry(regCfg, logr.Discard())
	go reg.RunMaintenanceLoop(ctx)

	requestTTL := opts.requestTTL
	if requestTTL == 0 {
		requestTTL = time.Minute
	}
	poolName := opts.poolName
	if poolName == "" {
		poolName = "test-pool"
	}
	detector := &mockSaturationDetector{
		SaturationFunc: func(ctx context.Context, eps []fwkdl.Endpoint) float64 {
			if opts.onProbe != nil {
				opts.onProbe()
			}
			if opts.saturationFn != nil {
				return opts.saturationFn(ctx, eps)
			}
			return opts.saturation
		},
	}
	candidates := &mocks.MockEndpointCandidates{Candidates: opts.candidates}
	fc := fccontroller.NewFlowController(ctx, poolName, &fccontroller.Config{
		DefaultRequestTTL: requestTTL,
		// Both unavailability regimes share one budget, as they do under the shipped defaults, so requestTTL
		// bounds queue wait whether or not the pool has endpoints.
		NoEndpointRequestTTL:     requestTTL,
		ExpiryCleanupInterval:    10 * time.Millisecond,
		EnqueueChannelBufferSize: 100,
	}, fccontroller.Deps{
		Registry:            reg,
		SaturationDetector:  detector,
		EndpointCandidates:  candidates,
		UsageLimitPolicy:    usagelimits.DefaultPolicy(),
		BandSelectionPolicy: bandselection.DefaultPolicy(),
		Clock:               opts.clock,
	})

	return &realFlowControlHarness{
		cancel: cancel,
		ac:     NewFlowControlAdmissionController(fc, poolName, candidates),
		reg:    reg,
	}
}

// newSeamRequestContext builds the minimal RequestContext the admission controller adapts into a
// FlowControlRequest. FairnessID must be non-empty: the registry rejects empty flow IDs.
func newSeamRequestContext(id string) *handlers.RequestContext {
	return &handlers.RequestContext{
		SchedulingRequest:        &fwksched.InferenceRequest{RequestID: id, FairnessID: "seam-flow"},
		Request:                  &handlers.Request{Metadata: map[string]any{}},
		RequestSize:              100,
		RequestReceivedTimestamp: time.Now(),
		IncomingModelName:        "test-model",
	}
}

// admitAsync runs Admit in a goroutine so the test can drive queue state (e.g. cancel a context
// or submit an overflow request) while the call blocks inside EnqueueAndWait.
func admitAsync(ctx context.Context, ac *FlowControlAdmissionController, id string) <-chan error {
	result := make(chan error, 1)
	go func() { result <- ac.Admit(ctx, newSeamRequestContext(id), 0) }()
	return result
}

// waitAdmit unblocks a pending admitAsync result. The generous timeout mirrors the flowcontrol
// integration suite; every path under test finalizes deterministically well before it.
func waitAdmit(t *testing.T, result <-chan error) error {
	t.Helper()
	select {
	case err := <-result:
		return err
	case <-time.After(10 * time.Second):
		t.Fatal("Admit did not return a terminal outcome within 10s")
		return nil
	}
}

// requireDropped asserts the errcommon.Error contract for a dropped request: the canonical error
// code (which drives the HTTP status) and the dropped-reason response header, returning its headers.
func requireDropped(t *testing.T, err error, wantCode string, wantReason errcommon.RequestDroppedReason) map[string]string {
	t.Helper()
	require.Error(t, err)
	var e errcommon.Error
	require.ErrorAs(t, err, &e, "error should be of type errcommon.Error")
	assert.Equal(t, wantCode, e.Code, "incorrect error code")
	assert.Equal(t, string(wantReason), e.Headers[errcommon.RequestDroppedReasonHeaderKey],
		"incorrect dropped-reason header")
	return e.Headers
}

func nonEmptyEndpoints() []fwkdl.Endpoint {
	return []fwkdl.Endpoint{fwkdl.NewEndpoint(nil, nil)}
}

// TestFlowControlAdmissionController_RealControllerSeam drives every terminal flow control
// outcome through the real controller stack and asserts the status code + header contract that
// admission_test.go only covers against a mock.
func TestFlowControlAdmissionController_RealControllerSeam(t *testing.T) {
	t.Parallel()
	ctx := logutil.NewTestLoggerIntoContext(context.Background())

	t.Run("dispatched_returns_nil", func(t *testing.T) {
		t.Parallel()
		// Unsaturated detector + non-empty pool: the dispatch cycle admits immediately.
		h := newRealFlowControlHarness(t, realFlowControlOpts{
			saturation: 0.0,
			candidates: nonEmptyEndpoints(),
		})

		err := waitAdmit(t, admitAsync(ctx, h.ac, "dispatch-req"))
		require.NoError(t, err, "an unsaturated system should admit the request")
	})

	t.Run("rejected_capacity_returns_429_saturated", func(t *testing.T) {
		t.Parallel()
		// A saturated detector parks a filler request in the only queue slot (bandMaxRequests=1);
		// the next request overflows band capacity against a non-empty pool -> RejectedCapacity.
		// Using a frozen fake clock keeps elapsed stall at 0 so Retry-After is deterministically omitted.
		h := newRealFlowControlHarness(t, realFlowControlOpts{
			saturation:      1.0,
			candidates:      nonEmptyEndpoints(),
			bandMaxRequests: 1,
			clock:           testclock.NewFakeClock(time.Now()),
		})

		filler := admitAsync(ctx, h.ac, "filler-req")
		require.Eventually(t, func() bool { return h.reg.Stats().Global.Len == 1 },
			time.Second, time.Millisecond, "filler request should be queued before the overflow request")

		err := waitAdmit(t, admitAsync(ctx, h.ac, "overflow-req"))
		headers := requireDropped(t, err, errcommon.ResourceExhausted, errcommon.RequestDroppedReasonSaturated)
		assert.NotContains(t, headers, errcommon.RetryAfterHeaderKey)

		// Shut the controller down and drain the filler so the goroutine ends inside the test.
		h.cancel()
		require.Error(t, waitAdmit(t, filler), "queued filler should be evicted on shutdown")
	})

	t.Run("rejected_capacity_emits_retry_after_after_stall", func(t *testing.T) {
		t.Parallel()
		// A deterministic clock lets the test park a filler request, observe a post-enqueue
		// dispatch cycle mark the band busy, advance to 2.5s without dispatches, and verify the
		// overflow rejection emits Retry-After: 3 alongside 429 and rejected-saturated.
		t0 := time.Now()
		fakeClock := testclock.NewFakeClock(t0)
		var probes atomic.Int64
		h := newRealFlowControlHarness(t, realFlowControlOpts{
			saturation:      1.0,
			candidates:      nonEmptyEndpoints(),
			bandMaxRequests: 1,
			clock:           fakeClock,
			onProbe:         func() { probes.Add(1) },
		})

		filler := admitAsync(ctx, h.ac, "filler-req")
		require.Eventually(t, func() bool { return h.reg.Stats().Global.Len == 1 },
			time.Second, time.Millisecond, "filler request should be queued")

		// Unlabeled endpoints evaluate only the decode stage (1 probe per cycle); waiting for 3
		// probes guarantees at least one post-enqueue dispatch cycle has completed its deferred
		// syncBusy even if role-labeled endpoints caused two probes per cycle.
		targetProbes := probes.Load() + 3
		require.Eventually(t, func() bool {
			fakeClock.Step(time.Millisecond)
			return probes.Load() >= targetProbes
		}, time.Second, 10*time.Millisecond, "processor should complete a post-enqueue dispatch cycle")

		fakeClock.SetTime(t0.Add(2500 * time.Millisecond))

		err := waitAdmit(t, admitAsync(ctx, h.ac, "overflow-req"))
		headers := requireDropped(t, err, errcommon.ResourceExhausted, errcommon.RequestDroppedReasonSaturated)
		assert.Equal(t, "3", headers[errcommon.RetryAfterHeaderKey])

		h.cancel()
		require.Error(t, waitAdmit(t, filler), "queued filler should be evicted on shutdown")
	})

	t.Run("rejected_flow_limit_returns_429_flow_limit", func(t *testing.T) {
		t.Parallel()
		// The band has room, but the flow's only slot (flowMaxRequests=1) holds the filler, so the
		// next request from the same fairness ID is refused by its own per-flow limit.
		h := newRealFlowControlHarness(t, realFlowControlOpts{
			saturation:      1.0,
			candidates:      nonEmptyEndpoints(),
			flowMaxRequests: 1,
		})

		filler := admitAsync(ctx, h.ac, "filler-req")
		require.Eventually(t, func() bool { return h.reg.Stats().Global.Len == 1 },
			time.Second, time.Millisecond, "filler request should be queued before the overflow request")

		err := waitAdmit(t, admitAsync(ctx, h.ac, "overflow-req"))
		headers := requireDropped(t, err, errcommon.ResourceExhausted, errcommon.RequestDroppedReasonFlowLimit)
		assert.NotContains(t, headers, errcommon.RetryAfterHeaderKey)

		h.cancel()
		require.Error(t, waitAdmit(t, filler), "queued filler should be evicted on shutdown")
	})

	t.Run("rejected_no_endpoints_returns_503_no_endpoints", func(t *testing.T) {
		t.Parallel()
		// Same capacity overflow, but against an EMPTY candidate pool the processor classifies
		// the rejection as RejectedNoEndpoints (genuine unavailability, e.g. scale-from-zero).
		h := newRealFlowControlHarness(t, realFlowControlOpts{
			saturation:      1.0,
			candidates:      nil,
			bandMaxRequests: 1,
		})

		filler := admitAsync(ctx, h.ac, "filler-req")
		require.Eventually(t, func() bool { return h.reg.Stats().Global.Len == 1 },
			time.Second, time.Millisecond, "filler request should be queued before the overflow request")

		err := waitAdmit(t, admitAsync(ctx, h.ac, "overflow-req"))
		headers := requireDropped(t, err, errcommon.ServiceUnavailable, errcommon.RequestDroppedReasonNoEndpoints)
		assert.NotContains(t, headers, errcommon.RetryAfterHeaderKey)

		h.cancel()
		require.Error(t, waitAdmit(t, filler), "queued filler should be evicted on shutdown")
	})

	t.Run("evicted_ttl_returns_429_ttl_expired", func(t *testing.T) {
		t.Parallel()
		// The admission adapter always defers to the controller-default TTL
		// (flowControlRequest.InitialEffectiveTTL() == 0), so a short DefaultRequestTTL plus a
		// saturated detector forces a TTL eviction of the queued request. With a non-empty pool
		// the eviction is backpressure, not unavailability.
		h := newRealFlowControlHarness(t, realFlowControlOpts{
			saturation: 1.0,
			candidates: nonEmptyEndpoints(),
			requestTTL: 100 * time.Millisecond,
		})

		err := waitAdmit(t, admitAsync(ctx, h.ac, "ttl-req"))
		headers := requireDropped(t, err, errcommon.ResourceExhausted, errcommon.RequestDroppedReasonTTLExpired)
		assert.NotContains(t, headers, errcommon.RetryAfterHeaderKey)
	})

	t.Run("evicted_ttl_empty_pool_returns_503_no_endpoints", func(t *testing.T) {
		t.Parallel()
		// Same TTL eviction, but against an EMPTY candidate pool the eviction signals genuine
		// unavailability: 503 with the no-endpoints drop reason.
		h := newRealFlowControlHarness(t, realFlowControlOpts{
			saturation: 1.0,
			candidates: nil,
			requestTTL: 100 * time.Millisecond,
		})

		err := waitAdmit(t, admitAsync(ctx, h.ac, "ttl-empty-req"))
		requireDropped(t, err, errcommon.ServiceUnavailable, errcommon.RequestDroppedReasonNoEndpoints)
	})

	t.Run("evicted_context_cancelled_returns_503_context_cancelled", func(t *testing.T) {
		t.Parallel()
		// Cancelling the caller's context while the request sits in the queue (saturated
		// detector, long TTL) simulates a client disconnect.
		h := newRealFlowControlHarness(t, realFlowControlOpts{
			saturation: 1.0,
			candidates: nonEmptyEndpoints(),
		})

		admitCtx, admitCancel := context.WithCancel(ctx)
		defer admitCancel()
		result := admitAsync(admitCtx, h.ac, "cancel-req")
		require.Eventually(t, func() bool { return h.reg.Stats().Global.Len == 1 },
			time.Second, time.Millisecond, "request should be queued before cancelling")
		admitCancel()

		err := waitAdmit(t, result)
		requireDropped(t, err, errcommon.ServiceUnavailable, errcommon.RequestDroppedReasonContextCancelled)
	})

	t.Run("shutdown_returns_503_shutting_down", func(t *testing.T) {
		t.Parallel()
		// A request admitted after the controller's context is cancelled is rejected with
		// ErrFlowControllerNotRunning, which maps to 503 + the shutting-down reason.
		h := newRealFlowControlHarness(t, realFlowControlOpts{
			saturation: 0.0,
			candidates: nonEmptyEndpoints(),
		})
		h.cancel()

		err := waitAdmit(t, admitAsync(ctx, h.ac, "shutdown-req"))
		requireDropped(t, err, errcommon.ServiceUnavailable, errcommon.RequestDroppedReasonShuttingDown)
	})
}

func stageRejectionCounterValue(t *testing.T, poolName, stage, outcome, priority string) (float64, bool) {
	t.Helper()
	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	for _, mf := range families {
		if mf.GetName() != "llm_d_epp_flow_control_stage_rejections_total" {
			continue
		}
		for _, m := range mf.GetMetric() {
			matched := 0
			for _, lp := range m.GetLabel() {
				switch {
				case lp.GetName() == "stage" && lp.GetValue() == stage:
					matched++
				case lp.GetName() == "outcome" && lp.GetValue() == outcome:
					matched++
				case lp.GetName() == "priority" && lp.GetValue() == priority:
					matched++
				case lp.GetName() == "inference_pool" && lp.GetValue() == poolName:
					matched++
				}
			}
			if matched == 4 {
				return m.GetCounter().GetValue(), true
			}
		}
	}
	return 0, false
}

func roleEndpoint(role string) fwkdl.Endpoint {
	return fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		Labels: map[string]string{bylabel.RoleLabel: role},
	}, nil)
}

func TestFlowControlAdmissionController_RealControllerSeam_DisaggregatedStageAttribution(t *testing.T) {
	ctx := logutil.NewTestLoggerIntoContext(context.Background())
	metrics.Register()

	capacityCases := []struct {
		name       string
		poolName   string
		candidates []fwkdl.Endpoint
		prefillSat float64
		decodeSat  float64
		wantStage  string
	}{
		{
			name:       "disaggregated_prefill_saturated",
			poolName:   "seam-pdd-prefill",
			candidates: []fwkdl.Endpoint{roleEndpoint(bylabel.RolePrefill), roleEndpoint(bylabel.RoleDecode)},
			prefillSat: 1.0,
			decodeSat:  0.3,
			wantStage:  flowcontrol.SaturationStagePrefill,
		},
		{
			name:       "disaggregated_decode_saturated",
			poolName:   "seam-pdd-decode",
			candidates: []fwkdl.Endpoint{roleEndpoint(bylabel.RolePrefill), roleEndpoint(bylabel.RoleDecode)},
			prefillSat: 0.2,
			decodeSat:  1.0,
			wantStage:  flowcontrol.SaturationStageDecode,
		},
		{
			name:       "disaggregated_both_saturated",
			poolName:   "seam-pdd-both",
			candidates: []fwkdl.Endpoint{roleEndpoint(bylabel.RolePrefill), roleEndpoint(bylabel.RoleDecode)},
			prefillSat: 1.0,
			decodeSat:  1.0,
			wantStage:  flowcontrol.SaturationStageBoth,
		},
		{
			name:       "monolithic_omits_stage",
			poolName:   "seam-monolithic",
			candidates: nonEmptyEndpoints(),
			prefillSat: 1.0,
			decodeSat:  1.0,
			wantStage:  "",
		},
		{
			name:       "colocated_only_omits_stage",
			poolName:   "seam-colocated",
			candidates: []fwkdl.Endpoint{roleEndpoint(bylabel.RolePrefillDecode), roleEndpoint(bylabel.RolePrefillDecode)},
			prefillSat: 1.0,
			decodeSat:  1.0,
			wantStage:  "",
		},
	}

	for _, tc := range capacityCases {
		t.Run(tc.name, func(t *testing.T) {
			metrics.Reset()
			var probes atomic.Int64
			h := newRealFlowControlHarness(t, realFlowControlOpts{
				poolName:        tc.poolName,
				candidates:      tc.candidates,
				bandMaxRequests: 1,
				onProbe:         func() { probes.Add(1) },
				saturationFn: func(ctx context.Context, _ []fwkdl.Endpoint) float64 {
					if flowcontrol.SaturationStageFromContext(ctx) == flowcontrol.SaturationStagePrefill {
						return tc.prefillSat
					}
					return tc.decodeSat
				},
			})

			filler := admitAsync(ctx, h.ac, "filler-req")
			require.Eventually(t, func() bool { return h.reg.Stats().Global.Len == 1 && probes.Load() >= 2 },
				time.Second, time.Millisecond, "filler should be queued after stage evaluation")

			err := waitAdmit(t, admitAsync(ctx, h.ac, "overflow-req"))
			headers := requireDropped(t, err, errcommon.ResourceExhausted, errcommon.RequestDroppedReasonSaturated)
			if tc.wantStage == "" {
				assert.NotContains(t, headers, errcommon.SaturatedStageHeaderKey)
				for _, s := range []string{flowcontrol.SaturationStagePrefill, flowcontrol.SaturationStageDecode, flowcontrol.SaturationStageBoth} {
					_, ok := stageRejectionCounterValue(t, tc.poolName, s, "RejectedCapacity", "0")
					assert.False(t, ok, "non-disaggregated pool must not emit stage rejection metric")
				}
			} else {
				assert.Equal(t, tc.wantStage, headers[errcommon.SaturatedStageHeaderKey])
				val, ok := stageRejectionCounterValue(t, tc.poolName, tc.wantStage, "RejectedCapacity", "0")
				require.True(t, ok, "expected stage rejection metric for %s", tc.wantStage)
				assert.Equal(t, float64(1), val)
			}

			h.cancel()
			require.Error(t, waitAdmit(t, filler))
		})
	}

	t.Run("disaggregated_flow_limit_omits_stage_and_metric", func(t *testing.T) {
		metrics.Reset()
		const poolName = "seam-pdd-flow-limit"
		var probes atomic.Int64
		h := newRealFlowControlHarness(t, realFlowControlOpts{
			poolName:        poolName,
			candidates:      []fwkdl.Endpoint{roleEndpoint(bylabel.RolePrefill), roleEndpoint(bylabel.RoleDecode)},
			flowMaxRequests: 1,
			onProbe:         func() { probes.Add(1) },
			saturationFn: func(ctx context.Context, _ []fwkdl.Endpoint) float64 {
				if flowcontrol.SaturationStageFromContext(ctx) == flowcontrol.SaturationStagePrefill {
					return 1.0
				}
				return 0.2
			},
		})

		filler := admitAsync(ctx, h.ac, "filler-req")
		require.Eventually(t, func() bool { return h.reg.Stats().Global.Len == 1 && probes.Load() >= 2 },
			time.Second, time.Millisecond)

		err := waitAdmit(t, admitAsync(ctx, h.ac, "overflow-req"))
		headers := requireDropped(t, err, errcommon.ResourceExhausted, errcommon.RequestDroppedReasonFlowLimit)
		assert.NotContains(t, headers, errcommon.SaturatedStageHeaderKey)
		_, ok := stageRejectionCounterValue(t, poolName, flowcontrol.SaturationStagePrefill, "RejectedCapacity", "0")
		assert.False(t, ok, "flow-limit rejection must not increment stage rejection metric")

		h.cancel()
		require.Error(t, waitAdmit(t, filler))
	})

	t.Run("disaggregated_evicted_ttl_emits_stage_and_metric", func(t *testing.T) {
		metrics.Reset()
		const poolName = "seam-pdd-ttl"
		h := newRealFlowControlHarness(t, realFlowControlOpts{
			poolName:   poolName,
			candidates: []fwkdl.Endpoint{roleEndpoint(bylabel.RolePrefill), roleEndpoint(bylabel.RoleDecode)},
			requestTTL: 100 * time.Millisecond,
			saturationFn: func(ctx context.Context, _ []fwkdl.Endpoint) float64 {
				if flowcontrol.SaturationStageFromContext(ctx) == flowcontrol.SaturationStagePrefill {
					return 1.0
				}
				return 0.2
			},
		})

		err := waitAdmit(t, admitAsync(ctx, h.ac, "ttl-req"))
		headers := requireDropped(t, err, errcommon.ResourceExhausted, errcommon.RequestDroppedReasonTTLExpired)
		assert.Equal(t, flowcontrol.SaturationStagePrefill, headers[errcommon.SaturatedStageHeaderKey])
		val, ok := stageRejectionCounterValue(t, poolName, flowcontrol.SaturationStagePrefill, "EvictedTTL", "0")
		require.True(t, ok)
		assert.Equal(t, float64(1), val)
	})
}
