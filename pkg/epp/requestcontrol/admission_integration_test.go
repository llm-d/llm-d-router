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
	"encoding/json"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/go-logr/logr"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/utils/clock"
	testclock "k8s.io/utils/clock/testing"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts/mocks"
	fccontroller "github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/controller"
	fcregistry "github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/registry"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	fwkplugins "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/bandselection"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/fairness/globalstrict"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/fairness/weightedfairshare"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/ordering/fcfs"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/usagelimits"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/requestheader/agentlineage"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

var _ priorityAwareFlowController = (*fccontroller.FlowController)(nil)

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
	saturation      float64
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
	detector := &mockSaturationDetector{
		SaturationFunc: func(context.Context, []fwkdl.Endpoint) float64 {
			if opts.onProbe != nil {
				opts.onProbe()
			}
			return opts.saturation
		},
	}
	candidates := &mocks.MockEndpointCandidates{Candidates: opts.candidates}
	fc := fccontroller.NewFlowController(ctx, "test-pool", &fccontroller.Config{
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
		ac:     NewFlowControlAdmissionController(fc, "test-pool", candidates),
		reg:    reg,
	}
}

// newSeamRequestContext builds the minimal RequestContext the admission controller adapts into a
// FlowControlRequest. FairnessID must be non-empty: the registry rejects empty flow IDs.
func newSeamRequestContext(id string) *RequestContext {
	return &RequestContext{
		SchedulingRequest:        &fwksched.InferenceRequest{RequestID: id, FairnessID: "seam-flow"},
		Request:                  &Request{Metadata: map[string]any{}},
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

const (
	wfsVirtualServiceMetric = "llm_d_epp_weighted_fair_share_virtual_service"
	wfsFlowWeightMetric     = "llm_d_epp_weighted_fair_share_flow_weight"
)

type wfsGaugeKey struct {
	metric   string
	flowID   string
	priority string
}

type perChunkObserver struct {
	mu       sync.Mutex
	nonEOS   int
	eosCount int
}

func (p *perChunkObserver) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "per-chunk-observer", Name: "observer"}
}

func (p *perChunkObserver) ResponseBody(_ context.Context, _ *fwksched.InferenceRequest, resp *fwkrh.Response, _ *fwkdl.EndpointMetadata) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if resp.EndOfStream {
		p.eosCount++
	} else {
		p.nonEOS++
	}
}

func (p *perChunkObserver) counts() (nonEOS, eos int) {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.nonEOS, p.eosCount
}

type wfsIntegrationOpts struct {
	provisionedBands   []int
	dispatchStart      time.Time
	bandMaxRequests    uint64
	withPerChunkPlugin bool
}

type wfsIntegrationHarness struct {
	cancel        context.CancelFunc
	ac            *FlowControlAdmissionController
	reg           *fcregistry.FlowRegistry
	director      *Director
	promReg       *prometheus.Registry
	wfsPlugin     fwkplugin.Plugin
	wfsBodyPlugin fwkrh.ResponseBodyProcessor
	observer      *perChunkObserver
}

func newWFSIntegrationHarness(ctx context.Context, t *testing.T, opts wfsIntegrationOpts) *wfsIntegrationHarness {
	t.Helper()
	fcCtx, cancel := context.WithCancel(ctx)
	t.Cleanup(cancel)

	promReg := prometheus.NewRegistry()
	handle := fwkplugin.NewEppHandle(fcCtx, func() []types.NamespacedName { return nil }, fwkplugin.WithMetricsRecorder(promReg))
	orderingPlugin, err := fcfs.FCFSOrderingPolicyFactory("fcfs", nil, handle)
	require.NoError(t, err)
	wfsPlugin, err := weightedfairshare.WeightedFairShareFairnessPolicyFactory("wfs", nil, handle)
	require.NoError(t, err)
	wfsBodyPlugin := wfsPlugin.(fwkrh.ResponseBodyProcessor)

	defaults := fcregistry.PriorityBandPolicyDefaults{
		OrderingPolicy: orderingPlugin.(flowcontrol.OrderingPolicy),
		FairnessPolicy: wfsPlugin.(flowcontrol.FairnessPolicy),
	}
	bands := opts.provisionedBands
	if len(bands) == 0 {
		bands = []int{0}
	}
	regOpts := make([]fcregistry.ConfigOption, 0, len(bands))
	for _, prio := range bands {
		bandOpts := []fcregistry.PriorityBandConfigOption{fcregistry.WithBandMaxBytes(10_000_000)}
		if opts.bandMaxRequests > 0 {
			bandOpts = append(bandOpts, fcregistry.WithBandMaxRequests(opts.bandMaxRequests))
		}
		bandCfg, err := fcregistry.NewPriorityBandConfig(prio, defaults, bandOpts...)
		require.NoError(t, err)
		regOpts = append(regOpts, fcregistry.WithPriorityBand(bandCfg))
	}
	regCfg, err := fcregistry.NewConfig(defaults, regOpts...)
	require.NoError(t, err)
	reg := fcregistry.NewFlowRegistry(regCfg, logr.Discard())

	dispatchStart := opts.dispatchStart
	detector := &mockSaturationDetector{
		SaturationFunc: func(context.Context, []fwkdl.Endpoint) float64 {
			if !dispatchStart.IsZero() && time.Now().Before(dispatchStart) {
				return 1.0
			}
			return 0.0
		},
	}
	candidates := &mocks.MockEndpointCandidates{Candidates: nonEmptyEndpoints()}
	fc := fccontroller.NewFlowController(fcCtx, "test-pool", &fccontroller.Config{
		DefaultRequestTTL:        time.Minute,
		NoEndpointRequestTTL:     time.Minute,
		ExpiryCleanupInterval:    10 * time.Millisecond,
		EnqueueChannelBufferSize: 100,
	}, fccontroller.Deps{
		Registry:            reg,
		SaturationDetector:  detector,
		EndpointCandidates:  candidates,
		UsageLimitPolicy:    usagelimits.DefaultPolicy(),
		BandSelectionPolicy: bandselection.DefaultPolicy(),
	})

	plugins := []fwkrh.ResponseBodyProcessor{wfsBodyPlugin}
	scopePlugins := []fwkplugin.Plugin{wfsPlugin}
	var observer *perChunkObserver
	if opts.withPerChunkPlugin {
		observer = &perChunkObserver{}
		plugins = append(plugins, observer)
		scopePlugins = append(scopePlugins, observer)
	}
	datalayer.RegisterScopeSpecs(scopePlugins)

	return &wfsIntegrationHarness{
		cancel:        cancel,
		ac:            NewFlowControlAdmissionController(fc, "test-pool", candidates),
		reg:           reg,
		director:      &Director{requestControlPlugins: *NewConfig().WithResponseStreamingPlugins(plugins...)},
		promReg:       promReg,
		wfsPlugin:     wfsPlugin,
		wfsBodyPlugin: wfsBodyPlugin,
		observer:      observer,
	}
}

func newWFSRequestContext(id, flowID string, priority int, promptTokens int) *RequestContext {
	return &RequestContext{
		Priority: priority,
		SchedulingRequest: &fwksched.InferenceRequest{
			RequestID:  id,
			FairnessID: flowID,
			Objectives: fwksched.RequestObjectives{Priority: priority},
		},
		Request: &Request{
			ID:       id,
			Metadata: map[string]any{},
			Headers:  map[string]string{reqcommon.RequestIDHeaderKey: id},
		},
		Response:                 &Response{Headers: map[string]string{}},
		TargetPod:                &fwkdl.EndpointMetadata{},
		RequestSize:              100,
		RequestReceivedTimestamp: time.Now(),
		IncomingModelName:        "test-model",
		Usage:                    fwkrequest.Usage{PromptTokens: promptTokens},
	}
}

func gatherWFSGauges(t *testing.T, reg *prometheus.Registry) map[wfsGaugeKey]float64 {
	t.Helper()
	families, err := reg.Gather()
	require.NoError(t, err)
	out := map[wfsGaugeKey]float64{}
	for _, mf := range families {
		name := mf.GetName()
		if name != wfsVirtualServiceMetric && name != wfsFlowWeightMetric {
			continue
		}
		for _, m := range mf.GetMetric() {
			var flowID, prio string
			for _, lp := range m.GetLabel() {
				switch lp.GetName() {
				case "flow_id":
					flowID = lp.GetValue()
				case "priority":
					prio = lp.GetValue()
				}
			}
			out[wfsGaugeKey{metric: name, flowID: flowID, priority: prio}] = m.GetGauge().GetValue()
		}
	}
	return out
}

func assertNoGaugeAtPriority(t *testing.T, gauges map[wfsGaugeKey]float64, priority string) {
	t.Helper()
	for k, v := range gauges {
		assert.NotEqual(t, priority, k.priority, "unexpected gauge series %+v = %v", k, v)
	}
}

func runContendedWFSScenario(t *testing.T, bPriority int, withPerChunk bool) {
	t.Helper()
	synctest.Test(t, func(t *testing.T) {
		ctx := logutil.NewTestLoggerIntoContext(t.Context())
		h := newWFSIntegrationHarness(ctx, t, wfsIntegrationOpts{
			dispatchStart:      time.Now().Add(10 * time.Millisecond),
			withPerChunkPlugin: withPerChunk,
		})

		type dispatchedEvent struct {
			flowID   string
			priority int
			reqCtx   *RequestContext
		}
		const perFlow = 10
		dispatchedCh := make(chan dispatchedEvent, perFlow*2)
		var wg sync.WaitGroup
		enqueueBatch := func(flowID string, priority int, stampAttrs bool) {
			for i := range perFlow {
				reqCtx := newWFSRequestContext(flowID+"-"+string(rune('0'+i)), flowID, priority, 0)
				if stampAttrs {
					reqCtx.SchedulingRequest.PutAttribute(fwkrh.PriorityKey, priority)
					reqCtx.SchedulingRequest.PutAttribute(agentlineage.ResolvedBandKey, priority)
				}
				wg.Add(1)
				go func() {
					defer wg.Done()
					if err := h.ac.Admit(ctx, reqCtx, priority); err == nil {
						dispatchedCh <- dispatchedEvent{flowID: flowID, priority: priority, reqCtx: reqCtx}
					}
				}()
			}
		}

		enqueueBatch("A", 0, false)
		synctest.Wait()
		require.Equal(t, uint64(perFlow), h.reg.Stats().Global.Len)

		time.Sleep(time.Millisecond)
		enqueueBatch("B", bPriority, bPriority != 0)
		synctest.Wait()
		require.Equal(t, uint64(perFlow*2), h.reg.Stats().Global.Len)

		var order strings.Builder
		counts := map[string]int{}
		for range perFlow {
			ev := <-dispatchedCh
			order.WriteString(ev.flowID)
			counts[ev.flowID]++

			assert.Equal(t, ev.priority, ev.reqCtx.SchedulingRequest.Objectives.Priority)
			assert.Equal(t, ev.priority, ev.reqCtx.Priority)
			served, ok := ev.reqCtx.SchedulingRequest.ServedPriority()
			if ev.priority != 0 {
				assert.True(t, ok)
				assert.Zero(t, served)
				prioKey, hasPrioKey := fwksched.ReadRequestAttribute[int](ev.reqCtx.SchedulingRequest, fwkrh.PriorityKey)
				assert.True(t, hasPrioKey)
				assert.Equal(t, ev.priority, prioKey)
				resolved, hasResolved := fwksched.ReadRequestAttribute[int](ev.reqCtx.SchedulingRequest, agentlineage.ResolvedBandKey)
				assert.True(t, hasResolved)
				assert.Equal(t, ev.priority, resolved)
			} else {
				assert.False(t, ok)
				assert.Zero(t, served)
			}

			ev.reqCtx.Usage.PromptTokens = 1
			if withPerChunk {
				before := gatherWFSGauges(t, h.promReg)[wfsGaugeKey{wfsVirtualServiceMetric, ev.flowID, "0"}]
				h.director.HandleResponseBody(ctx, ev.reqCtx, false)
				synctest.Wait()
				afterChunk := gatherWFSGauges(t, h.promReg)[wfsGaugeKey{wfsVirtualServiceMetric, ev.flowID, "0"}]
				assert.InDelta(t, before, afterChunk, 1e-9, "intermediate chunk must not charge virtual service")
			}
			h.director.HandleResponseBody(ctx, ev.reqCtx, true)
		}

		h.cancel()
		wg.Wait()
		synctest.Wait()

		assert.Equal(t, "ABABABABAB", order.String())
		assert.Equal(t, map[string]int{"A": 5, "B": 5}, counts)

		gauges := gatherWFSGauges(t, h.promReg)
		assert.InDelta(t, 5.0, gauges[wfsGaugeKey{wfsVirtualServiceMetric, "A", "0"}], 1e-9)
		assert.InDelta(t, 5.0, gauges[wfsGaugeKey{wfsVirtualServiceMetric, "B", "0"}], 1e-9)
		assert.InDelta(t, 1.0, gauges[wfsGaugeKey{wfsFlowWeightMetric, "A", "0"}], 1e-9)
		assert.InDelta(t, 1.0, gauges[wfsGaugeKey{wfsFlowWeightMetric, "B", "0"}], 1e-9)
		if bPriority != 0 {
			assertNoGaugeAtPriority(t, gauges, "10")
		}
		if withPerChunk {
			nonEOS, eos := h.observer.counts()
			assert.Equal(t, perFlow, nonEOS)
			assert.Equal(t, perFlow, eos)
		}
	})
}

func TestFlowControlAdmissionController_WeightedFairShareFallback(t *testing.T) {
	t.Run("contended_band_zero_fallback_direct_eos", func(t *testing.T) {
		runContendedWFSScenario(t, 10, false)
	})

	t.Run("contended_band_zero_fallback_queued_streaming", func(t *testing.T) {
		runContendedWFSScenario(t, 10, true)
	})

	t.Run("contended_band_zero_native_control", func(t *testing.T) {
		runContendedWFSScenario(t, 0, false)
	})

	t.Run("provisioned_positive_band_charged_at_own_priority", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			ctx := logutil.NewTestLoggerIntoContext(t.Context())
			h := newWFSIntegrationHarness(ctx, t, wfsIntegrationOpts{provisionedBands: []int{0, 10}})
			reqCtx := newWFSRequestContext("pos-1", "B", 10, 7)

			require.NoError(t, h.ac.Admit(ctx, reqCtx, 10))
			_, ok := reqCtx.SchedulingRequest.ServedPriority()
			assert.False(t, ok)
			h.director.HandleResponseBody(ctx, reqCtx, true)

			h.cancel()
			synctest.Wait()

			gauges := gatherWFSGauges(t, h.promReg)
			assert.InDelta(t, 7.0, gauges[wfsGaugeKey{wfsVirtualServiceMetric, "B", "10"}], 1e-9)
			_, hasZero := gauges[wfsGaugeKey{wfsVirtualServiceMetric, "B", "0"}]
			assert.False(t, hasZero)
		})
	})

	t.Run("unprovisioned_negative_priority_rejected", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			ctx := logutil.NewTestLoggerIntoContext(t.Context())
			h := newWFSIntegrationHarness(ctx, t, wfsIntegrationOpts{})
			reqCtx := newWFSRequestContext("neg-1", "shed", -5, 1)

			err := h.ac.Admit(ctx, reqCtx, -5)
			require.Error(t, err)
			assert.False(t, reqCtx.FlowControlAdmitted)
			_, ok := reqCtx.SchedulingRequest.ServedPriority()
			assert.False(t, ok)
			assert.Equal(t, -5, reqCtx.SchedulingRequest.Objectives.Priority)

			h.cancel()
			synctest.Wait()
		})
	})

	t.Run("fallback_cancellation_and_capacity_rejection_leave_override_unset", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			ctx := logutil.NewTestLoggerIntoContext(t.Context())
			h := newWFSIntegrationHarness(ctx, t, wfsIntegrationOpts{dispatchStart: time.Now().Add(time.Hour)})
			reqCtx := newWFSRequestContext("cancel-1", "B", 10, 1)

			admitCtx, admitCancel := context.WithCancel(ctx)
			defer admitCancel()
			errCh := make(chan error, 1)
			go func() { errCh <- h.ac.Admit(admitCtx, reqCtx, 10) }()
			synctest.Wait()
			require.Equal(t, uint64(1), h.reg.Stats().Global.Len)

			admitCancel()
			err := <-errCh
			requireDropped(t, err, errcommon.ServiceUnavailable, errcommon.RequestDroppedReasonContextCancelled)
			assert.False(t, reqCtx.FlowControlAdmitted)
			_, ok := reqCtx.SchedulingRequest.ServedPriority()
			assert.False(t, ok)
			assert.Equal(t, 10, reqCtx.SchedulingRequest.Objectives.Priority)

			h.cancel()
			synctest.Wait()
		})

		synctest.Test(t, func(t *testing.T) {
			ctx := logutil.NewTestLoggerIntoContext(t.Context())
			h := newWFSIntegrationHarness(ctx, t, wfsIntegrationOpts{
				dispatchStart:   time.Now().Add(time.Hour),
				bandMaxRequests: 1,
			})
			filler := newWFSRequestContext("filler-1", "A", 0, 1)
			fillerDone := make(chan error, 1)
			go func() { fillerDone <- h.ac.Admit(ctx, filler, 0) }()
			synctest.Wait()
			require.Equal(t, uint64(1), h.reg.Stats().Global.Len)

			reqCtx := newWFSRequestContext("cap-1", "B", 10, 1)
			err := h.ac.Admit(ctx, reqCtx, 10)
			requireDropped(t, err, errcommon.ResourceExhausted, errcommon.RequestDroppedReasonSaturated)
			assert.False(t, reqCtx.FlowControlAdmitted)
			_, ok := reqCtx.SchedulingRequest.ServedPriority()
			assert.False(t, ok)
			assert.Equal(t, 10, reqCtx.SchedulingRequest.Objectives.Priority)

			h.cancel()
			require.Error(t, <-fillerDone)
			synctest.Wait()
		})
	})

	t.Run("absent_override_uses_objectives_priority", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			ctx := logutil.NewTestLoggerIntoContext(t.Context())
			h := newWFSIntegrationHarness(ctx, t, wfsIntegrationOpts{})
			reqCtx := newWFSRequestContext("absent-1", "B", 10, 6)

			h.director.HandleResponseBody(ctx, reqCtx, true)

			h.cancel()
			synctest.Wait()

			gauges := gatherWFSGauges(t, h.promReg)
			assert.InDelta(t, 6.0, gauges[wfsGaugeKey{wfsVirtualServiceMetric, "B", "10"}], 1e-9)
			_, hasZero := gauges[wfsGaugeKey{wfsVirtualServiceMetric, "B", "0"}]
			assert.False(t, hasZero)
		})
	})

	t.Run("present_nonzero_override_through_scoped_eos", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			ctx := logutil.NewTestLoggerIntoContext(t.Context())
			h := newWFSIntegrationHarness(ctx, t, wfsIntegrationOpts{})
			reqCtx := newWFSRequestContext("nonzero-1", "B", 10, 6)
			reqCtx.SchedulingRequest.SetServedPriority(5)

			h.director.HandleResponseBody(ctx, reqCtx, true)

			h.cancel()
			synctest.Wait()

			gauges := gatherWFSGauges(t, h.promReg)
			assert.InDelta(t, 6.0, gauges[wfsGaugeKey{wfsVirtualServiceMetric, "B", "5"}], 1e-9)
			_, hasZero := gauges[wfsGaugeKey{wfsVirtualServiceMetric, "B", "0"}]
			assert.False(t, hasZero)
			_, hasTen := gauges[wfsGaugeKey{wfsVirtualServiceMetric, "B", "10"}]
			assert.False(t, hasTen)
			assert.Equal(t, 10, reqCtx.SchedulingRequest.Objectives.Priority)
		})
	})

	t.Run("same_tenant_across_two_provisioned_bands", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			ctx := logutil.NewTestLoggerIntoContext(t.Context())
			h := newWFSIntegrationHarness(ctx, t, wfsIntegrationOpts{provisionedBands: []int{0, 10}})
			reqZero := newWFSRequestContext("tenant-0", "tenant", 0, 3)
			reqTen := newWFSRequestContext("tenant-10", "tenant", 10, 9)

			require.NoError(t, h.ac.Admit(ctx, reqZero, 0))
			h.director.HandleResponseBody(ctx, reqZero, true)
			require.NoError(t, h.ac.Admit(ctx, reqTen, 10))
			h.director.HandleResponseBody(ctx, reqTen, true)

			h.cancel()
			synctest.Wait()

			gauges := gatherWFSGauges(t, h.promReg)
			assert.InDelta(t, 3.0, gauges[wfsGaugeKey{wfsVirtualServiceMetric, "tenant", "0"}], 1e-9)
			assert.InDelta(t, 9.0, gauges[wfsGaugeKey{wfsVirtualServiceMetric, "tenant", "10"}], 1e-9)
		})
	})
}

func TestDirector_FallbackPreservesPropagatedPriorityAndChargesServedBand(t *testing.T) {
	endpoint := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
		Address: "192.168.1.100",
		Port:    "8000",
		ID:      types.NamespacedName{Name: "pod1", Namespace: "default"},
		Labels:  map[string]string{fwkplugins.EngineTypeLabelKey: "vllm"},
	}, nil, fwkdl.NewAttributes())
	scheduled := &fwksched.SchedulingResult{
		PrimaryProfileName: "decode",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"decode": {TargetEndpoints: []fwksched.Endpoint{endpoint}},
		},
	}

	dir, ctx := newSinglePodDirector(t, scheduled)
	h := newWFSIntegrationHarness(ctx, t, wfsIntegrationOpts{})
	ten := 10
	headerPlugin := &mockRequestHeaderPlugin{
		name:           "set-prio-and-band",
		attributeKey:   fwkrh.PriorityKey,
		attributeValue: ten,
		extraProduces:  []fwkplugin.DataKey{agentlineage.ResolvedBandKey},
		modifyFn: func(r *fwksched.InferenceRequest) {
			r.PutAttribute(agentlineage.ResolvedBandKey, ten)
		},
	}
	datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{headerPlugin, h.wfsPlugin})
	dir.requestControlPlugins = *NewConfig().
		WithPropagatePriority(true).
		WithRequestHeaderPlugins(headerPlugin).
		WithAdmissionPlugins(newMockAdmissionPlugin("admit", nil)).
		WithResponseStreamingPlugins(h.wfsBodyPlugin)
	dir.admissionController = h.ac

	body := []byte(`{"model":"m","prompt":"p"}`)
	reqCtx := &RequestContext{
		Request: &Request{
			ID: "fallback-prop",
			Headers: map[string]string{
				reqcommon.RequestIDHeaderKey: "fallback-prop",
				":path":                      "/v1/completions",
				metadata.FlowFairnessIDKey:   "tenant",
			},
			RawBody: body,
		},
		Response: &Response{Headers: map[string]string{}},
		Parser:   openai.NewOpenAIParser(),
	}
	parsed, err := reqCtx.Parser.ParseRequest(ctx, body, reqCtx.Request.Headers)
	require.NoError(t, err)

	reqCtx, err = dir.HandleRequest(ctx, reqCtx, parsed.Body)
	require.NoError(t, err)

	assert.Equal(t, 10, reqCtx.Priority)
	assert.Equal(t, 10, reqCtx.SchedulingRequest.Objectives.Priority)
	gotPrioKey, ok := fwksched.ReadRequestAttribute[int](reqCtx.SchedulingRequest, fwkrh.PriorityKey)
	assert.True(t, ok)
	assert.Equal(t, 10, gotPrioKey)
	gotResolved, ok := fwksched.ReadRequestAttribute[int](reqCtx.SchedulingRequest, agentlineage.ResolvedBandKey)
	assert.True(t, ok)
	assert.Equal(t, 10, gotResolved)
	served, ok := reqCtx.SchedulingRequest.ServedPriority()
	assert.True(t, ok)
	assert.Zero(t, served)

	var rewritten map[string]any
	require.NoError(t, json.Unmarshal(reqCtx.Request.RawBody, &rewritten))
	assert.Equal(t, float64(-10), rewritten["priority"])

	reqCtx.Usage.PromptTokens = 5
	dir.HandleResponseBody(ctx, reqCtx, true)

	gauges := gatherWFSGauges(t, h.promReg)
	assert.InDelta(t, 5.0, gauges[wfsGaugeKey{wfsVirtualServiceMetric, "tenant", "0"}], 1e-9)
	assertNoGaugeAtPriority(t, gauges, "10")
}
