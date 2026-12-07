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

package flowcontrol_test

import (
	"context"
	"fmt"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/go-logr/logr"
	promtestutil "github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	"github.com/llm-d/llm-d-router/pkg/common/clamp"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	contractmocks "github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts/mocks"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/controller"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/eviction"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/registry"
	fcTypes "github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/types"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkfcmocks "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol/mocks"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/bandselection"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/bandselection/crossbandfairness"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/eviction/filtering"
	evictionordering "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/eviction/ordering"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/fairness/globalstrict"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/fairness/roundrobin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/fairness/weightedfairshare"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/ordering/edf"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/ordering/fcfs"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/ordering/slodeadline"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/saturationdetector/concurrency"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/saturationdetector/utilization"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/usagelimits"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/inflightload"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	eppmetrics "github.com/llm-d/llm-d-router/pkg/epp/metrics"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

// ============================================================================
// Saturation Data Path Tests (producer + detector contracts)
// ============================================================================

func TestUtilizationGatesDispatchUntilPlacement(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		m := datalayer.NewMetrics()
		m.UpdateTime = time.Now()
		ep := datalayer.NewEndpoint(&datalayer.EndpointMetadata{}, m)
		h := newHarness(t, harnessOpts{
			detector: utilization.NewDetector("util", utilization.Config{
				QueueDepthThreshold: 1, KVCacheUtilThreshold: 0.8, MetricsStalenessThreshold: time.Minute,
			}, logr.Discard()),
			endpointCandidates: &contractmocks.MockEndpointCandidates{Candidates: []datalayer.Endpoint{ep}},
		})
		defer h.cancel()

		key := flowcontrol.FlowKey{ID: "batch"}
		first, err := h.fc.EnqueueAndWait(h.ctx, &testRequest{id: "first", key: key, byteSize: 1})
		require.NoError(t, err)
		require.Equal(t, fcTypes.QueueOutcomeDispatched, first)

		second := make(chan dispatchResult, 1)
		go func() {
			outcome, err := h.fc.EnqueueAndWait(h.ctx, &testRequest{id: "second", key: key, byteSize: 1})
			second <- dispatchResult{outcome: outcome, err: err}
		}()
		select {
		case result := <-second:
			t.Fatalf("second request left the queue before the first reached placement: %+v", result)
		case <-time.After(20 * time.Millisecond):
		}

		h.fc.ReleaseDispatchReservation("first")
		select {
		case result := <-second:
			require.NoError(t, result.err)
			require.Equal(t, fcTypes.QueueOutcomeDispatched, result.outcome)
			h.fc.ReleaseDispatchReservation("second")
		case <-time.After(time.Second):
			t.Fatal("second request stayed queued after the first released its reservation")
		}
	})
}

// TestConcurrentSaturationReads verifies no data races when multiple goroutines
// read saturation while requests are being tracked and released concurrently.
func TestConcurrentSaturationReads(t *testing.T) {
	t.Parallel()
	ctx := t.Context()

	pd := newProducerAndDetector(ctx, t, 100)
	endpoints := []datalayer.Endpoint{pd.ep}

	// Use a start barrier to ensure both goroutines begin concurrently.
	start := make(chan struct{})
	var wg sync.WaitGroup

	// Track PreRequest errors via atomic counter — require/assert must not be
	// called from non-test goroutines.
	var preRequestErrs atomic.Int32

	// Writer: track and release 200 requests rapidly.
	wg.Add(1)
	go func() {
		defer wg.Done()
		<-start
		for i := 0; i < 200; i++ {
			schedEp := fwksched.NewEndpoint(pd.epMeta, datalayer.NewMetrics(), nil)
			req := &fwksched.InferenceRequest{
				RequestID: fmt.Sprintf("req-%d", i),
				Body: &fwkrequest.InferenceRequestBody{
					TokenizedRequest: &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{TokenIDs: make([]uint32, 10)}}},
				},
			}
			result := &fwksched.SchedulingResult{
				ProfileResults: map[string]*fwksched.ProfileRunResult{
					"decode": {TargetEndpoints: []fwksched.Endpoint{schedEp}},
				},
			}
			if err := pd.producer.PreRequest(ctx, req, result); err != nil {
				preRequestErrs.Add(1)
			}
			req.SchedulingResult = result
			pd.producer.ResponseBody(ctx, req,
				&fwkrh.Response{EndOfStream: true}, pd.epMeta)
		}
	}()

	// Reader: read saturation 200 times concurrently with the writer.
	// Track violations via atomic counter — require/assert must not be called
	// from non-test goroutines.
	var saturationViolations atomic.Int32
	wg.Add(1)
	go func() {
		defer wg.Done()
		<-start
		for i := 0; i < 200; i++ {
			sat := pd.detector.Saturation(ctx, endpoints)
			if sat < 0.0 || sat > 1.0 {
				saturationViolations.Add(1)
			}
		}
	}()

	close(start)
	wg.Wait()

	require.Equal(t, int32(0), preRequestErrs.Load(),
		"PreRequest returned errors during concurrent tracking")
	require.Equal(t, int32(0), saturationViolations.Load(),
		"saturation was outside [0.0, 1.0] during concurrent reads")
	require.InDelta(t, 0.0, pd.detector.Saturation(ctx, endpoints), 1e-9,
		"saturation must return to exactly 0 after all concurrent operations complete")
}

// ============================================================================
// Full-Loop Controller Tests (detector wired into dispatch cycle)
// ============================================================================

// TestSaturationFullLoop wires a real InFlightLoadProducer, real concurrency
// detector, and real persistent endpoints into the FlowController's dispatch
// cycle via EndpointCandidates.Locate(). Verifies that the dispatch cycle
// gates on real saturation read through DynamicAttributes.
func TestSaturationFullLoop(t *testing.T) {
	t.Parallel()
	ctx := context.Background()

	pd := newProducerAndDetector(ctx, t, 2)

	// EndpointCandidates returns the SAME persistent endpoint objects that
	// Extract() registered DynamicAttributes on. This is the critical contract.
	persistentEndpoints := []datalayer.Endpoint{pd.ep}

	h := newHarness(t, harnessOpts{
		detector: pd.detector,
		endpointCandidates: &contractmocks.MockEndpointCandidates{
			Candidates: persistentEndpoints,
		},
	})

	key := flowcontrol.FlowKey{ID: "flow-a", Priority: 0}

	// Simulate 2 in-flight requests (maxConcurrency=2 on 1 endpoint -> saturation=1.0).
	for i := 0; i < 2; i++ {
		schedEp := fwksched.NewEndpoint(pd.epMeta, datalayer.NewMetrics(), nil)
		req := &fwksched.InferenceRequest{
			RequestID: fmt.Sprintf("prefill-%d", i),
			Body: &fwkrequest.InferenceRequestBody{
				TokenizedRequest: &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{TokenIDs: make([]uint32, 50)}}},
			},
		}
		result := &fwksched.SchedulingResult{
			ProfileResults: map[string]*fwksched.ProfileRunResult{
				"decode": {TargetEndpoints: []fwksched.Endpoint{schedEp}},
			},
		}
		require.NoError(t, pd.producer.PreRequest(h.ctx, req, result))
	}

	// Verify the detector sees saturation via the real Locate->Saturation path.
	sat := pd.detector.Saturation(h.ctx, persistentEndpoints)
	require.InDelta(t, 1.0, sat, 1e-9,
		"2 in-flight requests with maxConcurrency=2 should report full saturation")

	// Now enqueue a request through the FlowController. Since saturation=1.0,
	// the dispatch cycle should NOT dispatch it -- it should queue.
	results := make(chan dispatchResult, 1)
	go func() {
		reqCtx, reqCancel := context.WithTimeout(h.ctx, 1*time.Second)
		defer reqCancel()
		req := &testRequest{id: "queued-req", key: key, byteSize: 100, ttl: 1 * time.Second}
		outcome, err := h.fc.EnqueueAndWait(reqCtx, req)
		results <- dispatchResult{id: "queued-req", outcome: outcome, err: err}
	}()

	// The request has a 1s context timeout. It must NOT dispatch and must
	// return with an eviction/rejection outcome within that timeout.
	select {
	case r := <-results:
		require.NotEqual(t, fcTypes.QueueOutcomeDispatched, r.outcome,
			"request dispatched despite full saturation -- "+
				"the Locate->Saturation data path is broken (regression of #1474)")
		require.Error(t, r.err, "saturated request should return an error (TTL or deadline)")
	case <-time.After(3 * time.Second):
		t.Fatal("request did not finalize within 3s -- possible dispatch cycle hang under full saturation")
	}
}

// ============================================================================
// Dispatch Ordering Tests (SLO deadline)
// ============================================================================

// TestDispatchOrderingSLODeadline verifies that the SLO deadline ordering policy
// reads the x-llm-d-slo-ttft-ms header from real InferenceRequests.
func TestDispatchOrderingSLODeadline(t *testing.T) {
	t.Parallel()

	handle := testutils.NewTestHandle(t.Context())
	sloPlugin, err := slodeadline.SLODeadlineOrderingPolicyFactory("slo", nil, handle)
	require.NoError(t, err)

	detector := newBlockedDetector()
	h := newHarness(t, harnessOpts{
		ordering: sloPlugin.(flowcontrol.OrderingPolicy),
		detector: detector,
	})

	key := flowcontrol.FlowKey{ID: "flow-a", Priority: 0}
	now := time.Now()

	type reqSpec struct {
		id    string
		sloMs string
	}
	specs := []reqSpec{
		{"loose-10s", "10000"},
		{"tight-500ms", "500"},
		{"mid-2s", "2000"},
	}

	results := make(chan dispatchResult, len(specs))
	for _, s := range specs {
		go func() {
			req := &testRequest{
				id: s.id, key: key, byteSize: 100, ttl: 5 * time.Minute,
				timestamp: now,
				infReq: &fwksched.InferenceRequest{
					RequestID: s.id,
					Headers:   map[string]string{metadata.TTFTSLOHeaderKey: s.sloMs},
				},
			}
			outcome, err := h.fc.EnqueueAndWait(h.ctx, req)
			results <- dispatchResult{id: s.id, outcome: outcome, err: err}
			detector.Release()
		}()
		time.Sleep(5 * time.Millisecond)
	}

	require.Eventually(t, func() bool {
		return h.reg.Stats().Global.Len == uint64(len(specs))
	}, time.Second, time.Millisecond, "all requests should be queued before unblocking")
	detector.Unblock(1)

	var dispatchOrder []string
	for i := 0; i < len(specs); i++ {
		select {
		case r := <-results:
			require.NoError(t, r.err)
			require.Equal(t, fcTypes.QueueOutcomeDispatched, r.outcome)
			dispatchOrder = append(dispatchOrder, r.id)
		case <-time.After(5 * time.Second):
			t.Fatalf("timed out waiting for dispatch %d", i)
		}
	}

	require.Equal(t, "tight-500ms", dispatchOrder[0], "tightest SLO should dispatch first")
	require.Equal(t, "mid-2s", dispatchOrder[1], "middle SLO should dispatch second")
	require.Equal(t, "loose-10s", dispatchOrder[2], "loosest SLO should dispatch last")
}

// ============================================================================
// Priority and Fairness Tests
// ============================================================================

// TestPriorityBackpressure verifies that high-priority requests dispatch before
// low-priority requests under saturation.
func TestPriorityBackpressure(t *testing.T) {
	t.Parallel()

	handle := testutils.NewTestHandle(t.Context())

	oPolicy, err := fcfs.FCFSOrderingPolicyFactory("fcfs", nil, handle)
	require.NoError(t, err)
	fPolicy, err := globalstrict.GlobalStrictFairnessPolicyFactory("gs", nil, handle)
	require.NoError(t, err)

	defaults := registry.PriorityBandPolicyDefaults{
		OrderingPolicy: oPolicy.(flowcontrol.OrderingPolicy),
		FairnessPolicy: fPolicy.(flowcontrol.FairnessPolicy),
	}

	highBand, err := registry.NewPriorityBandConfig(10, defaults,
		registry.WithBandMaxBytes(10_000_000_000),
	)
	require.NoError(t, err)
	lowBand, err := registry.NewPriorityBandConfig(0, defaults,
		registry.WithBandMaxBytes(10_000_000_000),
	)
	require.NoError(t, err)

	detector := newBlockedDetector()
	h := newHarness(t, harnessOpts{
		detector: detector,
		bands:    []*registry.PriorityBandConfig{highBand, lowBand},
	})

	highKey := flowcontrol.FlowKey{ID: "high-flow", Priority: 10}
	lowKey := flowcontrol.FlowKey{ID: "low-flow", Priority: 0}

	results := make(chan dispatchResult, 4)

	enqueue := func(id string, key flowcontrol.FlowKey) {
		go func() {
			req := &testRequest{id: id, key: key, byteSize: 100, ttl: 5 * time.Minute}
			outcome, err := h.fc.EnqueueAndWait(h.ctx, req)
			results <- dispatchResult{id: id, outcome: outcome, err: err}
			detector.Release()
		}()
	}

	enqueue("low-1", lowKey)
	require.Eventually(t, func() bool {
		return h.reg.Stats().Global.Len == 1
	}, time.Second, time.Millisecond, "low-priority request should be queued")
	enqueue("high-1", highKey)
	require.Eventually(t, func() bool {
		return h.reg.Stats().Global.Len == 2
	}, time.Second, time.Millisecond, "both requests should be queued")

	detector.Unblock(1)

	var dispatchOrder []string
	for i := 0; i < 2; i++ {
		select {
		case r := <-results:
			require.NoError(t, r.err)
			require.Equal(t, fcTypes.QueueOutcomeDispatched, r.outcome)
			dispatchOrder = append(dispatchOrder, r.id)
		case <-time.After(5 * time.Second):
			t.Fatalf("timed out waiting for dispatch %d", i)
		}
	}

	require.Equal(t, "high-1", dispatchOrder[0],
		"high-priority should dispatch before low-priority under backpressure")
	require.Equal(t, "low-1", dispatchOrder[1])
}

// TestSheddableBandDispatchesAfterObjective verifies the production flow-control path for a
// sheddable request. The registry starts with only the default band, the control plane then
// submits the objective priority plus the sheddable band, and a request admitted at -1 stays
// on that band instead of being rewritten onto band 0. The objective priority is dispatched first.
func TestSheddableBandDispatchesAfterObjective(t *testing.T) {
	t.Parallel()

	detector := newBlockedDetector()
	h := newHarness(t, harnessOpts{
		detector:           detector,
		endpointCandidates: nonEmptyCandidates(),
	})

	const objectivePriority = 10
	h.reg.SubmitDesiredPriorities(map[int]struct{}{
		objectivePriority:                   {},
		metadata.SheddableAdmissionPriority: {},
	})
	require.Eventually(t, func() bool {
		_, objectiveErr := h.reg.FairnessPolicy(objectivePriority)
		_, sheddableErr := h.reg.FairnessPolicy(metadata.SheddableAdmissionPriority)
		return objectiveErr == nil && sheddableErr == nil
	}, time.Second, time.Millisecond, "reconcile should provision the objective band and the sheddable band")

	sheddableKey := flowcontrol.FlowKey{ID: "tenant-a", Priority: metadata.SheddableAdmissionPriority}
	objectiveKey := flowcontrol.FlowKey{ID: "tenant-a", Priority: objectivePriority}

	results := make(chan dispatchResult, 2)
	enqueue := func(id string, key flowcontrol.FlowKey) {
		go func() {
			req := &testRequest{id: id, key: key, byteSize: 100, ttl: 5 * time.Minute}
			outcome, err := h.fc.EnqueueAndWait(h.ctx, req)
			results <- dispatchResult{id: id, outcome: outcome, err: err}
			detector.Release()
		}()
	}

	enqueue("sheddable", sheddableKey)
	require.Eventually(t, func() bool {
		return h.reg.Stats().Global.Len == 1
	}, time.Second, time.Millisecond, "sheddable request should be queued")

	queued, err := h.reg.ManagedQueue(sheddableKey)
	require.NoError(t, err, "sheddable request must be queued on band -1")
	require.Equal(t, 1, queued.FlowQueueAccessor().Len())
	require.Equal(t, metadata.SheddableAdmissionPriority, queued.FlowQueueAccessor().FlowKey().Priority)
	_, err = h.reg.ManagedQueue(flowcontrol.FlowKey{ID: sheddableKey.ID, Priority: 0})
	require.Error(t, err, "sheddable request must not be rewritten onto band 0")

	enqueue("critical", objectiveKey)
	require.Eventually(t, func() bool {
		return h.reg.Stats().Global.Len == 2
	}, time.Second, time.Millisecond, "both requests should be queued")

	detector.Unblock(1)

	var dispatchOrder []string
	for i := 0; i < 2; i++ {
		select {
		case result := <-results:
			require.NoError(t, result.err)
			require.Equal(t, fcTypes.QueueOutcomeDispatched, result.outcome)
			dispatchOrder = append(dispatchOrder, result.id)
		case <-time.After(5 * time.Second):
			t.Fatalf("timed out waiting for dispatch %d", i)
		}
	}

	require.Equal(t, []string{"critical", "sheddable"}, dispatchOrder,
		"the objective priority is dispatched before the sheddable band")
}

// TestFairnessRoundRobin verifies that round-robin fairness rotates dispatch
// across flows within a priority band.
func TestFairnessRoundRobin(t *testing.T) {
	t.Parallel()

	handle := testutils.NewTestHandle(t.Context())
	rrPlugin, err := roundrobin.RoundRobinFairnessPolicyFactory("rr", nil, handle)
	require.NoError(t, err)

	detector := newBlockedDetector()
	h := newHarness(t, harnessOpts{
		fairness: rrPlugin.(flowcontrol.FairnessPolicy),
		detector: detector,
	})

	flows := []string{"flow-a", "flow-b", "flow-c"}
	const reqsPerFlow = 3
	total := len(flows) * reqsPerFlow

	results := make(chan dispatchResult, total)

	for _, flow := range flows {
		for i := 0; i < reqsPerFlow; i++ {
			id := fmt.Sprintf("%s-req-%d", flow, i)
			key := flowcontrol.FlowKey{ID: flow, Priority: 0}
			go func() {
				req := &testRequest{id: id, key: key, byteSize: 100, ttl: 5 * time.Minute}
				outcome, err := h.fc.EnqueueAndWait(h.ctx, req)
				results <- dispatchResult{id: id, flowID: key.ID, outcome: outcome, err: err}
				detector.Release()
			}()
			time.Sleep(2 * time.Millisecond)
		}
	}

	require.Eventually(t, func() bool {
		return h.reg.Stats().Global.Len == clamp.Uint64(total)
	}, time.Second, time.Millisecond, "all requests should be queued before unblocking")
	detector.Unblock(1)

	var dispatchOrder []string
	for i := 0; i < total; i++ {
		select {
		case r := <-results:
			require.NoError(t, r.err)
			require.Equal(t, fcTypes.QueueOutcomeDispatched, r.outcome)
			dispatchOrder = append(dispatchOrder, r.flowID)
		case <-time.After(5 * time.Second):
			t.Fatalf("timed out waiting for dispatch %d of %d", i, total)
		}
	}

	require.Len(t, dispatchOrder, total)

	for round := 0; round < reqsPerFlow; round++ {
		start := round * len(flows)
		end := start + len(flows)
		if end > len(dispatchOrder) {
			break
		}
		chunk := dispatchOrder[start:end]
		seen := map[string]bool{}
		for _, f := range chunk {
			seen[f] = true
		}
		require.Len(t, seen, len(flows),
			"round %d: expected all %d flows in dispatch chunk %v", round, len(flows), chunk)
	}
}

// TestCrossBandFairnessSharesUnderSaturation drives the cross-band fairness policy through the real
// dispatch loop. The pool returns to full saturation between completions, so the processor ranks on
// many 1ms ticks that dispatch nothing; those ticks must not disturb the shares the weights describe.
func TestCrossBandFairnessSharesUnderSaturation(t *testing.T) {
	t.Parallel()

	handle := testutils.NewTestHandle(t.Context())
	oPolicy, err := fcfs.FCFSOrderingPolicyFactory("fcfs", nil, handle)
	require.NoError(t, err)
	fPolicy, err := globalstrict.GlobalStrictFairnessPolicyFactory("gs", nil, handle)
	require.NoError(t, err)
	bandPolicy, err := crossbandfairness.PolicyFactory("wfq",
		fwkplugin.StrictDecoder([]byte(`{"activationThreshold": 0.8}`)), handle)
	require.NoError(t, err)

	defaults := registry.PriorityBandPolicyDefaults{
		OrderingPolicy: oPolicy.(flowcontrol.OrderingPolicy),
		FairnessPolicy: fPolicy.(flowcontrol.FairnessPolicy),
	}
	// Linear weights by ordinal position are 3, 2 and 1.
	priorities := []int{20, 10, 0}
	bands := make([]*registry.PriorityBandConfig, len(priorities))
	for i, priority := range priorities {
		bands[i], err = registry.NewPriorityBandConfig(priority, defaults,
			registry.WithBandMaxBytes(10_000_000_000))
		require.NoError(t, err)
	}

	detector := newBlockedDetector()
	h := newHarness(t, harnessOpts{
		detector:            detector,
		bands:               bands,
		bandSelectionPolicy: bandPolicy.(flowcontrol.BandSelectionPolicy),
	})

	const perBand = 6
	total := perBand * len(priorities)
	results := make(chan dispatchResult, total)

	for _, priority := range priorities {
		key := flowcontrol.FlowKey{ID: fmt.Sprintf("flow-%d", priority), Priority: priority}
		for i := range perBand {
			id := fmt.Sprintf("p%d-req-%d", priority, i)
			go func() {
				req := &testRequest{id: id, key: key, byteSize: 100, ttl: 5 * time.Minute}
				outcome, err := h.fc.EnqueueAndWait(h.ctx, req)
				results <- dispatchResult{id: id, flowID: key.ID, outcome: outcome, err: err}
				detector.Release()
			}()
		}
	}

	require.Eventually(t, func() bool {
		return h.reg.Stats().Global.Len == clamp.Uint64(total)
	}, 5*time.Second, time.Millisecond, "all requests should be queued before unblocking")

	// Return the pool to full saturation between dispatches, the way it behaves between request
	// completions. Those cycles rank without dispatching and must not disturb the accounting.
	stop := make(chan struct{})
	var toggling sync.WaitGroup
	toggling.Go(func() {
		for {
			select {
			case <-stop:
				detector.Unblock(1)
				return
			default:
			}
			detector.Unblock(1)
			time.Sleep(2 * time.Millisecond)
			detector.Block()
			time.Sleep(2 * time.Millisecond)
		}
	})
	defer func() {
		close(stop)
		toggling.Wait()
	}()

	// Sample the first two full rounds. Each round of six opportunities splits 3:2:1.
	const sampled = 12
	counts := map[string]int{}
	for i := range sampled {
		select {
		case r := <-results:
			require.NoError(t, r.err)
			require.Equal(t, fcTypes.QueueOutcomeDispatched, r.outcome)
			counts[r.flowID]++
		case <-time.After(10 * time.Second):
			t.Fatalf("timed out waiting for dispatch %d of %d", i, sampled)
		}
	}

	require.Equal(t, 6, counts["flow-20"], "weight 3 of 6")
	require.Equal(t, 4, counts["flow-10"], "weight 2 of 6")
	require.Equal(t, 2, counts["flow-0"], "weight 1 of 6")
}

// TestUsageLimitThresholdGatesDispatch verifies that a UsageLimitPolicy with
// threshold < 1.0 triggers HoL blocking at partial saturation.
// With threshold=0.5, the dispatch cycle should block when saturation >= 0.5.
func TestUsageLimitThresholdGatesDispatch(t *testing.T) {
	t.Parallel()
	ctx := context.Background()

	// maxConcurrency=10 on 1 endpoint. 5 in-flight -> saturation=0.5.
	pd := newProducerAndDetector(ctx, t, 10)

	// Threshold=0.5: HoL blocking triggers at 50% saturation.
	halfThresholdPolicy := usagelimits.NewConstPolicy("half", 0.5)

	h := newHarness(t, harnessOpts{
		detector: pd.detector,
		endpointCandidates: &contractmocks.MockEndpointCandidates{
			Candidates: []datalayer.Endpoint{pd.ep},
		},
		usageLimitPolicy: halfThresholdPolicy,
	})

	key := flowcontrol.FlowKey{ID: "flow-a", Priority: 0}

	// Drive 5 in-flight requests -> saturation=5/10=0.5 -> meets threshold.
	for i := 0; i < 5; i++ {
		schedEp := fwksched.NewEndpoint(pd.epMeta, datalayer.NewMetrics(), nil)
		req := &fwksched.InferenceRequest{
			RequestID: fmt.Sprintf("inflight-%d", i),
			Body: &fwkrequest.InferenceRequestBody{
				TokenizedRequest: &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{TokenIDs: make([]uint32, 10)}}},
			},
		}
		result := &fwksched.SchedulingResult{
			ProfileResults: map[string]*fwksched.ProfileRunResult{
				"decode": {TargetEndpoints: []fwksched.Endpoint{schedEp}},
			},
		}
		require.NoError(t, pd.producer.PreRequest(h.ctx, req, result))
	}

	// saturation=0.5, threshold=0.5: 0.5 >= 0.5 -> HoL blocking should trigger.
	results := make(chan dispatchResult, 1)
	go func() {
		reqCtx, reqCancel := context.WithTimeout(h.ctx, 500*time.Millisecond)
		defer reqCancel()
		req := &testRequest{id: "gated-req", key: key, byteSize: 100, ttl: 500 * time.Millisecond}
		outcome, err := h.fc.EnqueueAndWait(reqCtx, req)
		results <- dispatchResult{id: "gated-req", outcome: outcome, err: err}
	}()

	select {
	case r := <-results:
		require.NotEqual(t, fcTypes.QueueOutcomeDispatched, r.outcome,
			"request should NOT dispatch at saturation=0.5 with threshold=0.5")
		require.Error(t, r.err,
			"gated request should return an error (TTL or deadline)")
	case <-time.After(3 * time.Second):
		t.Fatal("request did not finalize within 3s -- possible dispatch cycle hang under partial saturation")
	}
}

// ============================================================================
// Capacity Enforcement Tests (bytes, requests, global vs band)
// ============================================================================

// TestGlobalAndBandCapacityInteraction verifies that the global MaxRequests
// limit rejects requests even when the per-band limit has capacity.
func TestGlobalAndBandCapacityInteraction(t *testing.T) {
	t.Parallel()

	// Band allows 10 requests, but global allows only 3.
	detector := newBlockedDetector()

	h := newHarness(t, harnessOpts{
		detector:           detector,
		maxRequests:        3,
		bandMaxRequests:    10,
		endpointCandidates: nonEmptyCandidates(),
	})

	key := flowcontrol.FlowKey{ID: "flow-a", Priority: 0}

	const count = 3
	release := h.fillQueue(t, key, count, 100, func() bool {
		return h.reg.Stats().Global.Len == count
	})

	// The global limit (3) is exhausted while the band limit (10) still has room, so a further
	// request must be rejected for capacity.
	overflow := make(chan dispatchResult, 1)
	go func() {
		req := &testRequest{id: "overflow-req", key: key, byteSize: 100, ttl: 5 * time.Minute}
		outcome, err := h.fc.EnqueueAndWait(h.ctx, req)
		overflow <- dispatchResult{id: "overflow-req", outcome: outcome, err: err}
	}()
	select {
	case r := <-overflow:
		require.Equal(t, fcTypes.QueueOutcomeRejectedCapacity, r.outcome,
			"global MaxRequests=3 should reject the overflow even though the band allows 10")
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for overflow rejection")
	}

	release()
}

// TestByteCapacityEnforcement verifies that the per-band byte capacity limit
// rejects requests when their cumulative byte size exceeds the band budget.
func TestByteCapacityEnforcement(t *testing.T) {
	t.Parallel()

	detector := newBlockedDetector()

	h := newHarness(t, harnessOpts{
		detector:           detector,
		bandMaxBytes:       1000,
		endpointCandidates: nonEmptyCandidates(),
	})

	key := flowcontrol.FlowKey{ID: "flow-a", Priority: 0}

	// 3 requests of 300 bytes each (900 total) fit within the 1000-byte budget.
	release := h.fillQueue(t, key, 3, 300, func() bool {
		return h.reg.Stats().Global.ByteSize == 900
	})

	// A 4th 300-byte request would bring the band to 1200 bytes, so it must be rejected.
	overflow := make(chan dispatchResult, 1)
	go func() {
		req := &testRequest{id: "byte-req-overflow", key: key, byteSize: 300, ttl: 5 * time.Minute}
		outcome, err := h.fc.EnqueueAndWait(h.ctx, req)
		overflow <- dispatchResult{id: "byte-req-overflow", outcome: outcome, err: err}
	}()
	select {
	case r := <-overflow:
		require.Equal(t, fcTypes.QueueOutcomeRejectedCapacity, r.outcome,
			"request exceeding the band byte budget should be rejected")
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for byte-capacity rejection")
	}

	release()
}

// TestEmptyPoolRejectsAsNoEndpoints verifies the scale-from-zero path: when the candidate pool has no
// endpoints, requests buffer until capacity is exhausted, and the overflow rejection is surfaced as
// RejectedNoEndpoints (mapped to 503) rather than RejectedCapacity (429).
func TestEmptyPoolRejectsAsNoEndpoints(t *testing.T) {
	t.Parallel()

	// Blocked detector prevents dispatch; the pool is intentionally empty (no endpointCandidates set).
	detector := newBlockedDetector()

	h := newHarness(t, harnessOpts{
		detector:     detector,
		bandMaxBytes: 1000,
	})

	key := flowcontrol.FlowKey{ID: "flow-a", Priority: 0}

	// 3 requests of 300 bytes each (900 total) fit within the 1000-byte budget.
	release := h.fillQueue(t, key, 3, 300, func() bool {
		return h.reg.Stats().Global.ByteSize == 900
	})

	// The 4th request exceeds the byte budget, but because the pool is empty the rejection must
	// surface as RejectedNoEndpoints (503), not RejectedCapacity (429).
	overflow := make(chan dispatchResult, 1)
	go func() {
		req := &testRequest{id: "noep-req-overflow", key: key, byteSize: 300, ttl: 5 * time.Minute}
		outcome, err := h.fc.EnqueueAndWait(h.ctx, req)
		overflow <- dispatchResult{id: "noep-req-overflow", outcome: outcome, err: err}
	}()
	select {
	case r := <-overflow:
		require.Equal(t, fcTypes.QueueOutcomeRejectedNoEndpoints, r.outcome,
			"with an empty pool, a full-queue rejection should be RejectedNoEndpoints")
		require.ErrorIs(t, r.err, fcTypes.ErrNoEndpoints,
			"no-endpoints rejection should wrap ErrNoEndpoints")
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for no-endpoints rejection")
	}

	release()
}

// ============================================================================
// Eviction Pipeline Tests
// ============================================================================

// TestEvictionPipeline wires the real eviction components together:
// RequestEvictor + SheddableFilter + PriorityTimeOrdering + ImmediateResponseEvictor.
// Verifies: PreRequest->queue tracking->EvictN->channel closure->cleanup.
func TestEvictionPipeline(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	handle := testutils.NewTestHandle(ctx)

	orderPlugin, err := evictionordering.PriorityThenTimeOrderingFactory("evict-order", nil, handle)
	require.NoError(t, err)
	filterPlugin, err := filtering.SheddableFilterFactory("evict-filter", nil, handle)
	require.NoError(t, err)

	evictor := eviction.NewImmediateResponseEvictor()
	requestEvictor := eviction.NewRequestEvictor(
		orderPlugin.(flowcontrol.EvictionOrderingPolicy),
		filterPlugin.(flowcontrol.EvictionFilterPolicy),
		evictor,
	)

	epMeta := &datalayer.EndpointMetadata{
		ID:      types.NamespacedName{Name: "pod-1", Namespace: "default"},
		Address: "10.0.0.1",
		Port:    "8000",
	}
	schedEndpoint := fwksched.NewEndpoint(epMeta, datalayer.NewMetrics(), nil)
	makeResult := func() *fwksched.SchedulingResult {
		return &fwksched.SchedulingResult{
			PrimaryProfileName: "decode",
			ProfileResults: map[string]*fwksched.ProfileRunResult{
				"decode": {TargetEndpoints: []fwksched.Endpoint{schedEndpoint}},
			},
		}
	}

	// Sheddable requests have priority < 0.
	sheddableReq := &fwksched.InferenceRequest{
		RequestID:  "shed-1",
		Headers:    map[string]string{reqcommon.RequestIDHeaderKey: "shed-1"},
		Objectives: fwksched.RequestObjectives{Priority: -1},
	}
	// Non-sheddable requests have priority >= 0.
	protectedReq := &fwksched.InferenceRequest{
		RequestID:  "protect-1",
		Headers:    map[string]string{reqcommon.RequestIDHeaderKey: "protect-1"},
		Objectives: fwksched.RequestObjectives{Priority: 1},
	}

	reqCtx, reqCancel := context.WithCancel(ctx)
	defer reqCancel()

	require.NoError(t, requestEvictor.PreRequest(reqCtx, sheddableReq, makeResult()))
	require.NoError(t, requestEvictor.PreRequest(reqCtx, protectedReq, makeResult()))

	inFlight, evictable := requestEvictor.Stats()
	require.Equal(t, 2, inFlight, "both requests should be tracked in-flight")
	require.Equal(t, 1, evictable,
		"only the sheddable request (priority < 0) should be evictable")

	reg := requestEvictor.EvictionRegistry()
	sheddableCh := reg.Get("shed-1")
	require.NotNil(t, sheddableCh, "sheddable request should have an eviction channel")

	evictedIDs, err := requestEvictor.EvictN(ctx, 1, 0)
	require.NoError(t, err)
	require.Equal(t, []string{"shed-1"}, evictedIDs)

	select {
	case <-sheddableCh:
		// Channel was closed by ImmediateResponseEvictor -- eviction signaled.
	default:
		t.Fatal("eviction channel should be closed after EvictN")
	}

	// Protected request's channel should still be open.
	protectedCh := reg.Get("protect-1")
	require.NotNil(t, protectedCh)
	select {
	case <-protectedCh:
		t.Fatal("protected request's channel should not be closed")
	default:
	}

	// Complete the protected request normally.
	requestEvictor.ResponseBody(ctx, protectedReq,
		&fwkrh.Response{EndOfStream: true}, epMeta)

	inFlight, evictable = requestEvictor.Stats()
	require.Equal(t, 0, inFlight, "all requests should be cleaned up after eviction and completion")
	require.Equal(t, 0, evictable)
}

// ============================================================================
// Error/Non-Happy-Path Tests (TTL, context cancel)
// ============================================================================

// TestTTLExpiryEvictsQueuedRequest verifies that a request queued under
// saturation is evicted with QueueOutcomeEvictedTTL + ErrTTLExpired when its
// TTL expires.
func TestTTLExpiryEvictsQueuedRequest(t *testing.T) {
	t.Parallel()

	detector := newBlockedDetector()
	// The pool must be non-empty for this to be the saturation regime: with no endpoints the request would be waiting
	// for one to appear, which is the no-endpoint budget's case, not this one.
	h := newHarness(t, harnessOpts{detector: detector, endpointCandidates: nonEmptyCandidates()})

	key := flowcontrol.FlowKey{ID: "flow-a", Priority: 0}

	results := make(chan dispatchResult, 1)
	go func() {
		req := &testRequest{id: "ttl-req", key: key, byteSize: 100, ttl: 100 * time.Millisecond}
		outcome, err := h.fc.EnqueueAndWait(h.ctx, req)
		results <- dispatchResult{id: "ttl-req", outcome: outcome, err: err}
	}()

	select {
	case r := <-results:
		require.Error(t, r.err)
		require.ErrorIs(t, r.err, fcTypes.ErrEvicted,
			"TTL-expired request should be wrapped with ErrEvicted")
		require.ErrorIs(t, r.err, fcTypes.ErrTTLExpired,
			"TTL-expired request should contain ErrTTLExpired")
		require.Equal(t, fcTypes.QueueOutcomeEvictedTTL, r.outcome,
			"TTL-expired request should have outcome QueueOutcomeEvictedTTL")
	case <-time.After(5 * time.Second):
		t.Fatal("request did not return after TTL expiry")
	}
}

// TestCallerContextCancellationEvictsRequest verifies that cancelling the
// caller's context while a request is queued produces the correct eviction
// outcome and error chain.
func TestCallerContextCancellationEvictsRequest(t *testing.T) {
	t.Parallel()

	detector := newBlockedDetector()
	h := newHarness(t, harnessOpts{detector: detector})

	key := flowcontrol.FlowKey{ID: "flow-a", Priority: 0}

	reqCtx, reqCancel := context.WithCancel(h.ctx)
	results := make(chan dispatchResult, 1)
	go func() {
		req := &testRequest{id: "cancel-req", key: key, byteSize: 100, ttl: 5 * time.Minute}
		outcome, err := h.fc.EnqueueAndWait(reqCtx, req)
		results <- dispatchResult{id: "cancel-req", outcome: outcome, err: err}
	}()

	require.Eventually(t, func() bool {
		return h.reg.Stats().Global.Len == 1
	}, time.Second, time.Millisecond, "request should be queued before cancelling")
	reqCancel()

	select {
	case r := <-results:
		require.Error(t, r.err)
		require.ErrorIs(t, r.err, fcTypes.ErrEvicted,
			"cancelled request should be wrapped with ErrEvicted")
		require.Equal(t, fcTypes.QueueOutcomeEvictedContextCancelled, r.outcome,
			"cancelled request should have QueueOutcomeEvictedContextCancelled")
	case <-time.After(5 * time.Second):
		t.Fatal("request did not return after context cancellation")
	}
}

// ============================================================================
// Shutdown and Lifecycle Tests
// ============================================================================

// TestConcurrentEnqueueDuringShutdown verifies there are no races or panics
// when requests are being enqueued concurrently with controller shutdown.
func TestConcurrentEnqueueDuringShutdown(t *testing.T) {
	t.Parallel()

	detector := newBlockedDetector()

	h := newHarness(t, harnessOpts{
		detector: detector,
		controllerCfg: &controller.Config{
			DefaultRequestTTL:        0,
			ExpiryCleanupInterval:    10 * time.Millisecond,
			EnqueueChannelBufferSize: 100,
		},
	})

	key := flowcontrol.FlowKey{ID: "flow-a", Priority: 0}
	const numRequests = 50

	results := make(chan dispatchResult, numRequests)
	for i := 0; i < numRequests; i++ {
		id := fmt.Sprintf("req-%d", i)
		go func() {
			req := &testRequest{id: id, key: key, byteSize: 100}
			outcome, err := h.fc.EnqueueAndWait(context.Background(), req)
			results <- dispatchResult{id: id, outcome: outcome, err: err}
		}()
	}

	// Cancel mid-flight while goroutines are still enqueuing.
	time.Sleep(10 * time.Millisecond)
	h.cancel()

	for i := 0; i < numRequests; i++ {
		select {
		case r := <-results:
			// Every request must reach a terminal state -- no panics, no hangs.
			require.NotEqual(t, fcTypes.QueueOutcomeDispatched, r.outcome,
				"no request should dispatch (detector is blocked and controller is shutting down)")
			require.Error(t, r.err,
				"every request should receive an error during shutdown")
			require.ErrorIs(t, r.err, fcTypes.ErrFlowControllerNotRunning,
				"every request should report the shutdown cause")
		case <-time.After(5 * time.Second):
			t.Fatalf("request %d hung during concurrent shutdown", i)
		}
	}
}

// TestGracefulShutdownDrainsQueuedRequests verifies that when the controller's
// context is cancelled (simulating pod termination), all queued requests receive
// a clean eviction outcome rather than hanging or panicking.
func TestGracefulShutdownDrainsQueuedRequests(t *testing.T) {
	t.Parallel()

	detector := newBlockedDetector()

	h := newHarness(t, harnessOpts{
		detector: detector,
	})

	key := flowcontrol.FlowKey{ID: "flow-a", Priority: 0}
	const numRequests = 10

	results := make(chan dispatchResult, numRequests)
	for i := 0; i < numRequests; i++ {
		id := fmt.Sprintf("req-%d", i)
		go func() {
			req := &testRequest{id: id, key: key, byteSize: 100, ttl: 5 * time.Minute}
			outcome, err := h.fc.EnqueueAndWait(h.ctx, req)
			results <- dispatchResult{id: id, outcome: outcome, err: err}
		}()
		time.Sleep(2 * time.Millisecond)
	}

	// Wait for all requests to queue (detector is blocked).
	require.Eventually(t, func() bool {
		return h.reg.Stats().Global.Len == uint64(numRequests)
	}, time.Second, time.Millisecond, "all requests should be queued before shutdown")

	// Simulate pod termination: cancel the controller context.
	h.cancel()

	var evicted int
	for i := 0; i < numRequests; i++ {
		select {
		case r := <-results:
			require.Error(t, r.err, "queued request should receive an error on shutdown")
			switch r.outcome {
			case fcTypes.QueueOutcomeEvictedOther,
				fcTypes.QueueOutcomeEvictedContextCancelled,
				fcTypes.QueueOutcomeRejectedOther:
				evicted++
			}
		case <-time.After(5 * time.Second):
			t.Fatalf("request %d did not return within 5s of shutdown -- possible hang", i)
		}
	}

	require.Equal(t, numRequests, evicted,
		"all queued requests should be evicted or rejected, not silently dropped")
}

// ============================================================================
// Production Edge Cases
// ============================================================================

// TestZombieCapacityStarvation verifies that finalized items still in the queue (zombies) consume capacity until the
// cleanup sweep runs. If the sweep interval is long, new requests are falsely rejected because capacity is held by dead
// items.
func TestZombieCapacityStarvation(t *testing.T) {
	t.Parallel()

	detector := newBlockedDetector()

	h := newHarness(t, harnessOpts{
		detector:           detector,
		bandMaxRequests:    3,
		endpointCandidates: nonEmptyCandidates(),
		controllerCfg: &controller.Config{
			// The sweep finalizes and removes an expired item in the same pass, so queue-wait expiry cannot strand a
			// zombie. Caller cancellation can: it finalizes the item where it sits and leaves the sweep to reclaim it.
			// The budgets therefore sit beyond the test's horizon and the callers give up instead.
			DefaultRequestTTL:        1 * time.Minute,
			NoEndpointRequestTTL:     1 * time.Minute,
			ExpiryCleanupInterval:    10 * time.Second,
			EnqueueChannelBufferSize: 100,
		},
	})

	key := flowcontrol.FlowKey{ID: "flow-a", Priority: 0}

	// Fill capacity with 3 requests and have their callers give up only once all 3 are observably queued: only an item
	// that reached a queue holds the capacity this test goes on to observe.
	release := h.fillQueue(t, key, 3, 100, func() bool { return h.reg.Stats().Global.Len == 3 })
	release()

	// All 3 are finalized, but cleanup hasn't run (interval=10s).
	// The new request is rejected because zombies still consume capacity
	// in the registry's atomic counters.
	newResult := make(chan dispatchResult, 1)
	go func() {
		reqCtx, reqCancel := context.WithTimeout(h.ctx, 200*time.Millisecond)
		defer reqCancel()
		req := &testRequest{id: "post-zombie", key: key, byteSize: 100, ttl: 200 * time.Millisecond}
		outcome, err := h.fc.EnqueueAndWait(reqCtx, req)
		newResult <- dispatchResult{id: "post-zombie", outcome: outcome, err: err}
	}()

	select {
	case r := <-newResult:
		// Zombie capacity starvation: the 3 finalized items still occupy
		// capacity slots until the cleanup sweep reclaims them (interval=10s).
		require.Equal(t, fcTypes.QueueOutcomeRejectedCapacity, r.outcome,
			"post-zombie request should be rejected -- finalized items consume capacity until cleanup sweep runs")
	case <-time.After(5 * time.Second):
		t.Fatal("post-zombie request hung")
	}
}

// TestEndpointReregistrationSaturationAccuracy verifies that when an endpoint
// is deleted and re-added (pod cycling), the saturation detector accurately
// reflects the state -- in-flight requests from before the delete should not
// leak into the new tracker.
func TestEndpointReregistrationSaturationAccuracy(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	handle := testutils.NewTestHandle(ctx)

	producerName := "rereg-producer"
	producerPlugin, err := inflightload.InFlightLoadProducerFactory(
		producerName, fwkplugin.StrictDecoder([]byte(`{}`)), handle,
	)
	require.NoError(t, err)
	producer := producerPlugin.(*inflightload.InFlightLoadProducer)

	detectorCfgJSON := []byte(fmt.Sprintf(
		`{"maxConcurrency": 10, "inFlightLoadProducerName": %q}`, producerName,
	))
	detectorPlugin, err := concurrency.ConcurrencyDetectorFactory(
		"rereg-detector", fwkplugin.StrictDecoder(detectorCfgJSON), handle,
	)
	require.NoError(t, err)
	detector := detectorPlugin.(flowcontrol.SaturationDetector)

	epMeta := &datalayer.EndpointMetadata{
		ID: types.NamespacedName{Name: "pod-1", Namespace: "default"},
	}
	ep := datalayer.NewEndpoint(epMeta, datalayer.NewMetrics())
	require.NoError(t, producer.Extract(ctx, datalayer.EndpointEvent{
		Type: datalayer.EventAddOrUpdate, Endpoint: ep,
	}))

	// Track a request on the original endpoint.
	schedEp := fwksched.NewEndpoint(epMeta, datalayer.NewMetrics(), nil)
	oldReq := &fwksched.InferenceRequest{
		RequestID: "old-req",
		Body: &fwkrequest.InferenceRequestBody{
			TokenizedRequest: &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{TokenIDs: make([]uint32, 50)}}},
		},
	}
	oldResult := &fwksched.SchedulingResult{
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"decode": {TargetEndpoints: []fwksched.Endpoint{schedEp}},
		},
	}
	require.NoError(t, producer.PreRequest(ctx, oldReq, oldResult))

	sat := detector.Saturation(ctx, []datalayer.Endpoint{ep})
	require.Greater(t, sat, 0.0, "saturation should be nonzero with in-flight request")

	// Simulate pod cycling: delete + re-add.
	require.NoError(t, producer.Extract(ctx, datalayer.EndpointEvent{
		Type: datalayer.EventDelete, Endpoint: ep,
	}))

	// Re-create the endpoint (simulates new pod with same name).
	newEp := datalayer.NewEndpoint(epMeta, datalayer.NewMetrics())
	require.NoError(t, producer.Extract(ctx, datalayer.EndpointEvent{
		Type: datalayer.EventAddOrUpdate, Endpoint: newEp,
	}))

	// The new endpoint should have a fresh tracker -- saturation should be 0.
	newSat := detector.Saturation(ctx, []datalayer.Endpoint{newEp})
	require.InDelta(t, 0.0, newSat, 1e-9,
		"re-registered endpoint should have zero saturation (fresh tracker)")

	// Complete the old request -- should not panic or corrupt the new tracker.
	require.NotPanics(t, func() {
		oldReq.SchedulingResult = oldResult
		producer.ResponseBody(ctx, oldReq,
			&fwkrh.Response{EndOfStream: true}, epMeta)
	})

	// New tracker should still be at zero -- old request's cleanup must not
	// affect the new tracker.
	finalSat := detector.Saturation(ctx, []datalayer.Endpoint{newEp})
	require.InDelta(t, 0.0, finalSat, 1e-9,
		"old request completion should not affect re-registered endpoint's tracker")

	// Verify the deleted endpoint's tracker is clean.
	eid := epMeta.ID.String()
	require.Equal(t, int64(0), producer.GetRequests(eid),
		"deleted endpoint tracker should report 0 requests")

	// Track a NEW request on the re-registered endpoint, then complete it.
	// Verify the counter returns to exactly 0. In this sequential execution
	// the old OnEvicted already fired (no corruption). A negative counter
	// here would indicate the old cleanup path leaked a decrement into
	// the new tracker's lifecycle.
	newSchedEp := fwksched.NewEndpoint(epMeta, datalayer.NewMetrics(), nil)
	newReq := &fwksched.InferenceRequest{
		RequestID: "new-req",
		Body: &fwkrequest.InferenceRequestBody{
			TokenizedRequest: &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{TokenIDs: make([]uint32, 50)}}},
		},
	}
	newResult := &fwksched.SchedulingResult{
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"decode": {TargetEndpoints: []fwksched.Endpoint{newSchedEp}},
		},
	}
	require.NoError(t, producer.PreRequest(ctx, newReq, newResult))
	require.Equal(t, int64(1), producer.GetRequests(eid),
		"new request on re-registered endpoint should be tracked")

	newReq.SchedulingResult = newResult
	producer.ResponseBody(ctx, newReq,
		&fwkrh.Response{EndOfStream: true}, epMeta)
	require.Equal(t, int64(0), producer.GetRequests(eid),
		"counter must be exactly 0 after new request completes -- negative value indicates old OnEvicted corrupted the new tracker")
}

// TestEndpointIdentityCollisionDuringPodReplacement verifies that when a pod is
// replaced (delete old + add new with same NamespacedName), the stale delete
// event for the old pod does not clear the new pod's tracker.
func TestEndpointIdentityCollisionDuringPodReplacement(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	handle := testutils.NewTestHandle(ctx)

	producerName := "collision-producer"
	producerPlugin, err := inflightload.InFlightLoadProducerFactory(
		producerName, fwkplugin.StrictDecoder([]byte(`{}`)), handle,
	)
	require.NoError(t, err)
	producer := producerPlugin.(*inflightload.InFlightLoadProducer)

	detectorCfgJSON := []byte(fmt.Sprintf(
		`{"maxConcurrency": 10, "inFlightLoadProducerName": %q}`, producerName,
	))
	detectorPlugin, err := concurrency.ConcurrencyDetectorFactory(
		"collision-detector", fwkplugin.StrictDecoder(detectorCfgJSON), handle,
	)
	require.NoError(t, err)
	detector := detectorPlugin.(flowcontrol.SaturationDetector)

	epMeta := &datalayer.EndpointMetadata{
		ID: types.NamespacedName{Name: "pod-1", Namespace: "default"},
	}

	oldEp := datalayer.NewEndpoint(epMeta, datalayer.NewMetrics())
	require.NoError(t, producer.Extract(ctx, datalayer.EndpointEvent{
		Type: datalayer.EventAddOrUpdate, Endpoint: oldEp,
	}))

	newEp := datalayer.NewEndpoint(epMeta, datalayer.NewMetrics())
	require.NoError(t, producer.Extract(ctx, datalayer.EndpointEvent{
		Type: datalayer.EventAddOrUpdate, Endpoint: newEp,
	}))

	schedEp := fwksched.NewEndpoint(epMeta, datalayer.NewMetrics(), nil)
	req := &fwksched.InferenceRequest{
		RequestID: "new-pod-req",
		Body: &fwkrequest.InferenceRequestBody{
			TokenizedRequest: &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{TokenIDs: make([]uint32, 50)}}},
		},
	}
	result := &fwksched.SchedulingResult{
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"decode": {TargetEndpoints: []fwksched.Endpoint{schedEp}},
		},
	}
	require.NoError(t, producer.PreRequest(ctx, req, result))

	require.Greater(t, detector.Saturation(ctx, []datalayer.Endpoint{newEp}), 0.0,
		"new endpoint should show in-flight load before stale delete")

	// Stale delete for old pod must not clear the new pod's tracker.
	require.NoError(t, producer.Extract(ctx, datalayer.EndpointEvent{
		Type: datalayer.EventDelete, Endpoint: oldEp,
	}))

	sat := detector.Saturation(ctx, []datalayer.Endpoint{newEp})
	require.Greater(t, sat, 0.0,
		"stale delete for old pod must not clear new pod's tracker")
}

// ============================================================================
// Metrics Emission Tests
// ============================================================================

// queueSizeGaugeSum returns the sum of the llm_d_epp_flow_control_queue_size gauge across the
// series labeled with the given fairness ID, or 0 if no such series exists yet.
func queueSizeGaugeSum(t *testing.T, fairnessID string) float64 {
	t.Helper()
	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	var sum float64
	for _, f := range families {
		if f.GetName() != "llm_d_epp_flow_control_queue_size" {
			continue
		}
		for _, m := range f.GetMetric() {
			for _, lp := range m.GetLabel() {
				if lp.GetName() == "fairness_id" && lp.GetValue() == fairnessID {
					sum += m.GetGauge().GetValue()
				}
			}
		}
	}
	return sum
}

// TestFlowControlMetricsEmitted verifies that EnqueueAndWait maintains the queue_size gauge: a
// blocked request holds the gauge > 0 while queued, and the gauge returns to 0 once the request
// finalizes.
//
// This test intentionally does NOT run in parallel: running in the sequential phase guarantees
// its fairness ID is admitted under the fairness-ID cardinality cap (the parallel stress tests
// burn enough distinct flow IDs to exhaust it), which keeps the label-filtered gauge reads
// deterministic.
func TestFlowControlMetricsEmitted(t *testing.T) {
	eppmetrics.Register()
	// The capacity gauges are keyed only by (priority, inference_pool), which every harness in this
	// package shares, so the assertions below need a clean slate.
	eppmetrics.Reset()

	detector := newBlockedDetector()
	// bandMaxRequests bounds the band and maxRequests/maxBytes bound the registry as a whole, so both
	// the per-band ratios and both all-bands rollups are computable (occupancy/effective capacity).
	// Band capacity always resolves to a value; the global ones are optional, which the omission test
	// below covers.
	h := newHarness(t, harnessOpts{
		detector:        detector,
		bandMaxRequests: 10,
		maxRequests:     4,
		maxBytes:        10_000,
	})

	key := flowcontrol.FlowKey{ID: "metrics-flow", Priority: 0}

	results := make(chan dispatchResult, 1)
	go func() {
		req := &testRequest{id: "metrics-req", key: key, byteSize: 512, ttl: 5 * time.Minute}
		outcome, err := h.fc.EnqueueAndWait(h.ctx, req)
		results <- dispatchResult{outcome: outcome, err: err}
	}()

	// Wait for queue admission rather than polling the gauge: the gauge increments before the
	// item is committed to a queue, and unblocking the gated detector on that earlier signal
	// would let an empty dispatch cycle consume its single slot (Saturation() charges inFlight
	// even when nothing dispatches), leaving the request queued forever.
	require.Eventually(t, func() bool {
		return h.reg.Stats().Global.Len == 1
	}, time.Second, time.Millisecond, "request should be queued before the gauge is read")

	// The increment happens before queue admission, so the gauge is already > 0 here.
	require.Greater(t, queueSizeGaugeSum(t, key.ID), 0.0,
		"queue_size should be > 0 while a request is actively queued")

	// Both dimensions are bounded (bandMaxRequests=10, maxRequests=4 above), so with exactly one
	// request queued the ratios are occupancy/effective capacity: 1/10 for the band and 1/4 for the
	// all-bands rollup. Unlike queue_size, these gauges are refreshed by the dispatch cycle rather
	// than synchronously on enqueue, so they trail admission by up to one tick.
	priorityStr := strconv.Itoa(key.Priority)
	require.Eventually(t, func() bool {
		return capacityUtilizationGauge(t, capacityUtilizationRequestsFamily, priorityStr) > 0
	}, time.Second, time.Millisecond,
		"band utilization ratio should be > 0 while a request is actively queued")
	require.InDelta(t, 0.1, capacityUtilizationGauge(t, capacityUtilizationRequestsFamily, priorityStr), 1e-9,
		"band ratio should equal occupancy/capacity (1 queued / bandMaxRequests=10)")
	require.InDelta(t, 0.25, globalCapacityUtilizationGauge(t, globalCapacityUtilizationRequestsFamily), 1e-9,
		"rollup ratio should equal occupancy/global capacity (1 queued / maxRequests=4)")

	// The bytes dimension is driven by the same snapshot, so it must also be reporting a live ratio.
	require.Greater(t, capacityUtilizationGauge(t, capacityUtilizationBytesFamily, priorityStr), 0.0,
		"band byte-size utilization should be > 0 while a request is actively queued")
	require.Greater(t, globalCapacityUtilizationGauge(t, globalCapacityUtilizationBytesFamily), 0.0,
		"rollup byte-size utilization should be > 0 while a request is actively queued")

	// Unblock the detector so the request finalizes deterministically via dispatch.
	detector.Unblock(1)

	select {
	case r := <-results:
		require.NoError(t, r.err)
		require.Equal(t, fcTypes.QueueOutcomeDispatched, r.outcome)
	case <-time.After(5 * time.Second):
		t.Fatal("request did not dispatch after detector was unblocked")
	}

	// The gauge decrement runs before EnqueueAndWait returns, so once the result is observed the
	// gauge is already back at 0 -- no polling needed.
	require.Zero(t, queueSizeGaugeSum(t, key.ID),
		"queue_size should return to 0 after the request finalizes")

	// The utilization gauges are dispatch-cycle driven, so they trail the drain by up to one tick.
	require.Eventually(t, func() bool {
		return capacityUtilizationGauge(t, capacityUtilizationRequestsFamily, priorityStr) == 0 &&
			globalCapacityUtilizationGauge(t, globalCapacityUtilizationRequestsFamily) == 0
	}, time.Second, time.Millisecond,
		"band and rollup utilization ratios should return to 0 after the queue drains")
}

// TestFlowControlCapacityUtilizationOmitsUnsetGlobal verifies that the all-bands rollup is absent
// rather than reported as 0 when no global capacity is configured. Downstream alerts may key off
// series absence, so a refactor that starts emitting 0 here would silently change their meaning.
func TestFlowControlCapacityUtilizationOmitsUnsetGlobal(t *testing.T) {
	eppmetrics.Register()
	eppmetrics.Reset()

	detector := newBlockedDetector()
	// bandMaxRequests only: the band reports as usual, the global capacity stays unset.
	h := newHarness(t, harnessOpts{detector: detector, bandMaxRequests: 10})

	key := flowcontrol.FlowKey{ID: "metrics-flow-no-global", Priority: 0}
	priorityStr := strconv.Itoa(key.Priority)

	results := make(chan dispatchResult, 1)
	go func() {
		reqCtx, reqCancel := context.WithTimeout(h.ctx, 5*time.Second)
		defer reqCancel()
		req := &testRequest{id: key.ID, key: key, byteSize: 100, ttl: 5 * time.Second}
		outcome, err := h.fc.EnqueueAndWait(reqCtx, req)
		results <- dispatchResult{id: key.ID, outcome: outcome, err: err}
	}()

	// Wait until the band series exists, which means a dispatch cycle has published a sample.
	require.Eventually(t, func() bool {
		return capacityUtilizationGauge(t, capacityUtilizationRequestsFamily, priorityStr) > 0
	}, time.Second, time.Millisecond, "band utilization should be reported for a bounded band")

	require.Equal(t, -1.0, globalCapacityUtilizationGauge(t, globalCapacityUtilizationRequestsFamily),
		"no global request capacity is configured, so the rollup series must be absent, not 0")
	require.Equal(t, -1.0, globalCapacityUtilizationGauge(t, globalCapacityUtilizationBytesFamily),
		"no global byte capacity is configured, so the rollup series must be absent, not 0")

	detector.Unblock(1)
	select {
	case r := <-results:
		require.NoError(t, r.err)
		require.Equal(t, fcTypes.QueueOutcomeDispatched, r.outcome)
	case <-time.After(5 * time.Second):
		t.Fatal("request did not dispatch after detector was unblocked")
	}
}

// Metric family names asserted by the capacity utilization tests.
const (
	capacityUtilizationRequestsFamily       = "llm_d_epp_flow_control_capacity_utilization_requests"
	capacityUtilizationBytesFamily          = "llm_d_epp_flow_control_capacity_utilization_bytes"
	globalCapacityUtilizationRequestsFamily = "llm_d_epp_flow_control_global_capacity_utilization_requests"
	globalCapacityUtilizationBytesFamily    = "llm_d_epp_flow_control_global_capacity_utilization_bytes"
)

// capacityUtilizationGauge returns the per-band capacity utilization ratio recorded in the given
// metric family for the given priority band, or -1 if no series exists for that band.
func capacityUtilizationGauge(t *testing.T, family, priority string) float64 {
	t.Helper()
	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	for _, f := range families {
		if f.GetName() != family {
			continue
		}
		for _, m := range f.GetMetric() {
			for _, lp := range m.GetLabel() {
				if lp.GetName() == "priority" && lp.GetValue() == priority {
					return m.GetGauge().GetValue()
				}
			}
		}
	}
	return -1
}

// globalCapacityUtilizationGauge returns the all-bands capacity utilization ratio recorded in the
// given metric family, or -1 if the series is absent (no global capacity configured).
func globalCapacityUtilizationGauge(t *testing.T, family string) float64 {
	t.Helper()
	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	for _, f := range families {
		if f.GetName() != family {
			continue
		}
		for _, m := range f.GetMetric() {
			return m.GetGauge().GetValue()
		}
	}
	return -1
}

// TestFlowControlOldestQueuedRequestAge verifies the gauge for a request the ordering policy keeps passing over:
// under slo-deadline ordering a request without an SLO header stays queued while later requests that carry one
// dispatch.
//
// Not parallel: the gauge is keyed by (priority, inference_pool), which every harness in this package shares.
func TestFlowControlOldestQueuedRequestAge(t *testing.T) {
	eppmetrics.Register()
	eppmetrics.Reset()

	sloPlugin, err := slodeadline.SLODeadlineOrderingPolicyFactory("slo", nil, testutils.NewTestHandle(t.Context()))
	require.NoError(t, err)
	detector := newBlockedDetector()
	h := newHarness(t, harnessOpts{ordering: sloPlugin.(flowcontrol.OrderingPolicy), detector: detector})

	key := flowcontrol.FlowKey{ID: "age-flow", Priority: 0}
	enqueue := func(id string, headers map[string]string) <-chan dispatchResult {
		results := make(chan dispatchResult, 1)
		go func() {
			req := &testRequest{
				id: id, key: key, byteSize: 100, ttl: 5 * time.Minute,
				infReq: &fwksched.InferenceRequest{RequestID: id, Headers: headers},
			}
			outcome, err := h.fc.EnqueueAndWait(h.ctx, req)
			results <- dispatchResult{id: id, outcome: outcome, err: err}
		}()
		return results
	}

	start := time.Now()
	withoutSLO := enqueue("without-slo", nil)
	require.Eventually(t, func() bool { return h.reg.Stats().Global.Len == 1 }, time.Second, time.Millisecond,
		"the request without an SLO should be queued")

	for i := range 3 {
		withSLO := enqueue(fmt.Sprintf("with-slo-%d", i), map[string]string{metadata.TTFTSLOHeaderKey: "2000"})
		require.Eventually(t, func() bool { return h.reg.Stats().Global.Len == 2 }, time.Second, time.Millisecond,
			"the request with an SLO should be queued behind the one without")
		// No request is released, so raising the limit by one admits exactly one more dispatch.
		detector.Unblock(int64(i + 1))
		select {
		case r := <-withSLO:
			require.Equal(t, fcTypes.QueueOutcomeDispatched, r.outcome, "the request with an SLO should dispatch first")
		case <-time.After(5 * time.Second):
			t.Fatalf("request %d with an SLO was not dispatched", i)
		}
	}

	waited := time.Since(start).Seconds()
	require.Eventually(t, func() bool {
		age := capacityUtilizationGauge(t, "llm_d_epp_flow_control_oldest_queued_request_age_seconds", strconv.Itoa(key.Priority))
		return age >= waited
	}, time.Second, time.Millisecond, "the gauge should report the wait of the request that is still queued")
	require.Empty(t, withoutSLO, "the request without an SLO should not have been dispatched")
}

// ============================================================================
// Agentic Churn and Stress Tests
// ============================================================================

// TestHighConcurrencyFlowChurnNoDeadlock sends requests from many goroutines,
// each with a unique flow ID, while the registry GC runs concurrently.
// Verifies no deadlocks, panics, or data races under contention between
// WithConnection (write lock for new flows) and executeGCCycle (write lock
// for cleanup).
func TestHighConcurrencyFlowChurnNoDeadlock(t *testing.T) {
	t.Parallel()

	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(func() {
		cancel()
		time.Sleep(100 * time.Millisecond)
	})

	handle := testutils.NewTestHandle(ctx)
	oPolicy, err := fcfs.FCFSOrderingPolicyFactory("fcfs", nil, handle)
	require.NoError(t, err)
	fPolicy, err := globalstrict.GlobalStrictFairnessPolicyFactory("gs", nil, handle)
	require.NoError(t, err)

	defaults := registry.PriorityBandPolicyDefaults{
		OrderingPolicy: oPolicy.(flowcontrol.OrderingPolicy),
		FairnessPolicy: fPolicy.(flowcontrol.FairnessPolicy),
	}
	band, err := registry.NewPriorityBandConfig(0, defaults,
		registry.WithBandMaxBytes(10_000_000_000),
	)
	require.NoError(t, err)

	// Very aggressive GC to maximize contention with WithConnection.
	regCfg, err := registry.NewConfig(defaults,
		registry.WithPriorityBand(band),
		registry.WithFlowGCTimeout(50*time.Millisecond),
	)
	require.NoError(t, err)

	reg := registry.NewFlowRegistry(regCfg, logr.Discard())
	go reg.RunMaintenanceLoop(ctx)

	detector := newGatedDetector(0)

	fc := controller.NewFlowController(ctx, "contention-test", &controller.Config{
		DefaultRequestTTL:        5 * time.Minute,
		ExpiryCleanupInterval:    50 * time.Millisecond,
		EnqueueChannelBufferSize: 200,
	}, controller.Deps{
		Registry:            reg,
		SaturationDetector:  detector,
		EndpointCandidates:  &contractmocks.MockEndpointCandidates{},
		UsageLimitPolicy:    usagelimits.DefaultPolicy(),
		BandSelectionPolicy: bandselection.DefaultPolicy(),
	})

	time.Sleep(10 * time.Millisecond)

	const numGoroutines = 50
	const reqsPerGoroutine = 20

	results := make(chan dispatchResult, numGoroutines*reqsPerGoroutine)

	for g := 0; g < numGoroutines; g++ {
		go func() {
			for r := 0; r < reqsPerGoroutine; r++ {
				id := fmt.Sprintf("g%d-r%d", g, r)
				key := flowcontrol.FlowKey{ID: id, Priority: 0}
				req := &testRequest{id: id, key: key, byteSize: 100, ttl: 5 * time.Minute}
				outcome, err := fc.EnqueueAndWait(ctx, req)
				results <- dispatchResult{id: id, outcome: outcome, err: err}
			}
		}()
	}

	total := numGoroutines * reqsPerGoroutine
	dispatched := 0
	for i := 0; i < total; i++ {
		select {
		case r := <-results:
			require.NoError(t, r.err,
				"request %s should not error under contention", r.id)
			require.Equal(t, fcTypes.QueueOutcomeDispatched, r.outcome)
			dispatched++
		case <-time.After(30 * time.Second):
			t.Fatalf("deadlock detected: only %d/%d requests completed", dispatched, total)
		}
	}

	require.Equal(t, total, dispatched,
		"all requests should dispatch without deadlock under concurrent flow churn + GC")

	// Wait for flow GC to reclaim idle flows.
	time.Sleep(200 * time.Millisecond)

	// Verify aggregate stats are consistent after dispatch + GC.
	stats := reg.Stats()
	require.Equal(t, uint64(0), stats.Global.Len,
		"registry should have 0 queued items after all dispatched + GC")
	require.Equal(t, uint64(0), stats.Global.ByteSize,
		"registry should have 0 bytes after all dispatched + GC")
}

// TestEndpointChurnUnderLoad verifies that when endpoints disappear and reappear
// while requests are queued, the dispatch cycle reacts correctly:
//   - Endpoints gone -> Saturation()=1.0 (fail closed) -> requests stay queued
//   - Endpoints return -> Saturation() drops -> requests dispatch
func TestEndpointChurnUnderLoad(t *testing.T) {
	t.Parallel()
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(func() {
		cancel()
		time.Sleep(50 * time.Millisecond)
	})

	pd := newProducerAndDetector(ctx, t, 100)

	// Mutable endpoint list that the dispatch cycle reads via Locate().
	var endpointsMu atomic.Value
	endpointsMu.Store([]datalayer.Endpoint{pd.ep})

	endpointCandidates := &contractmocks.MockEndpointCandidates{
		LocateFunc: func(_ context.Context, _ map[string]any) []datalayer.Endpoint {
			return endpointsMu.Load().([]datalayer.Endpoint)
		},
	}

	h := newHarness(t, harnessOpts{
		detector:           pd.detector,
		endpointCandidates: endpointCandidates,
	})

	key := flowcontrol.FlowKey{ID: "flow-a", Priority: 0}

	// Phase 1: Endpoints present, no load -> requests should dispatch.
	results := make(chan dispatchResult, 1)
	go func() {
		req := &testRequest{id: "before-churn", key: key, byteSize: 100, ttl: 5 * time.Second}
		outcome, err := h.fc.EnqueueAndWait(h.ctx, req)
		results <- dispatchResult{id: "before-churn", outcome: outcome, err: err}
	}()

	select {
	case r := <-results:
		require.NoError(t, r.err)
		require.Equal(t, fcTypes.QueueOutcomeDispatched, r.outcome,
			"request should dispatch when endpoints are healthy")
	case <-time.After(3 * time.Second):
		t.Fatal("request did not dispatch with healthy endpoints")
	}

	// Phase 2: Remove all endpoints -> Locate() returns empty -> saturation=1.0.
	endpointsMu.Store([]datalayer.Endpoint{})

	go func() {
		reqCtx, reqCancel := context.WithTimeout(h.ctx, 500*time.Millisecond)
		defer reqCancel()
		req := &testRequest{id: "during-churn", key: key, byteSize: 100, ttl: 500 * time.Millisecond}
		outcome, err := h.fc.EnqueueAndWait(reqCtx, req)
		results <- dispatchResult{id: "during-churn", outcome: outcome, err: err}
	}()

	select {
	case r := <-results:
		// Pool is empty -> saturation=1.0 -> request queues -> 500ms timeout fires.
		require.NotEqual(t, fcTypes.QueueOutcomeDispatched, r.outcome,
			"request should not dispatch when all endpoints are gone")
		require.Error(t, r.err, "request should return an error when endpoints are gone")
		require.ErrorIs(t, r.err, fcTypes.ErrEvicted,
			"request should be evicted (TTL/deadline) when endpoints are gone, not silently dropped")
	case <-time.After(3 * time.Second):
		t.Fatal("request did not terminate after endpoint removal")
	}

	// Phase 3: Restore endpoints -> requests should dispatch again.
	endpointsMu.Store([]datalayer.Endpoint{pd.ep})

	go func() {
		req := &testRequest{id: "after-churn", key: key, byteSize: 100, ttl: 5 * time.Second}
		outcome, err := h.fc.EnqueueAndWait(h.ctx, req)
		results <- dispatchResult{id: "after-churn", outcome: outcome, err: err}
	}()

	select {
	case r := <-results:
		require.NoError(t, r.err)
		require.Equal(t, fcTypes.QueueOutcomeDispatched, r.outcome,
			"request should dispatch after endpoints are restored")
	case <-time.After(3 * time.Second):
		t.Fatal("request did not dispatch after endpoint restoration")
	}
}

// TestNoEndpointBudgetShedsAsUnavailability verifies that a request that exhausts its queue-wait budget against an
// empty pool is shed as genuine unavailability (EvictedNoEndpoints, mapped to 503) rather than as backpressure,
// independent of the saturation budget.
func TestNoEndpointBudgetShedsAsUnavailability(t *testing.T) {
	t.Parallel()

	// Pool intentionally empty (no endpointCandidates set): the queue is a scale-from-zero waiting room.
	detector := newBlockedDetector()
	h := newHarness(t, harnessOpts{
		detector: detector,
		controllerCfg: &controller.Config{
			// The saturation budget is long enough that only the no-endpoint budget can shed this request.
			DefaultRequestTTL:        5 * time.Minute,
			NoEndpointRequestTTL:     100 * time.Millisecond,
			ExpiryCleanupInterval:    10 * time.Millisecond,
			EnqueueChannelBufferSize: 100,
		},
	})

	key := flowcontrol.FlowKey{ID: "flow-a", Priority: 0}

	results := make(chan dispatchResult, 1)
	go func() {
		req := &testRequest{id: "noep-budget-req", key: key, byteSize: 100, ttl: 5 * time.Minute}
		outcome, err := h.fc.EnqueueAndWait(h.ctx, req)
		results <- dispatchResult{id: "noep-budget-req", outcome: outcome, err: err}
	}()

	select {
	case r := <-results:
		require.Equal(t, fcTypes.QueueOutcomeEvictedNoEndpoints, r.outcome,
			"an expiry against an empty pool should be attributed to unavailability")
		require.ErrorIs(t, r.err, fcTypes.ErrEvicted, "the request was queued, so it is evicted rather than rejected")
		require.ErrorIs(t, r.err, fcTypes.ErrNoEndpoints, "the error should wrap ErrNoEndpoints")
		require.ErrorIs(t, r.err, fcTypes.ErrTTLExpired, "the error should wrap ErrTTLExpired")
	case <-time.After(5 * time.Second):
		t.Fatal("request did not return after the no-endpoint budget expired")
	}
}

// TestNoEndpointBudgetOutlastingSaturationShedsAsUnavailability covers the configuration this feature targets, where
// the cold-start budget is the longer of the two. Only the sweep observes the regime, so only the sweep can attribute
// an empty-pool expiry to unavailability; nothing keyed to the request alone may pre-empt that decision and shed the
// request as backpressure instead.
func TestNoEndpointBudgetOutlastingSaturationShedsAsUnavailability(t *testing.T) {
	t.Parallel()

	const saturationTTL = 100 * time.Millisecond

	// Pool intentionally empty (no endpointCandidates set): the queue is a scale-from-zero waiting room.
	detector := newBlockedDetector()
	h := newHarness(t, harnessOpts{
		detector: detector,
		controllerCfg: &controller.Config{
			DefaultRequestTTL:    saturationTTL,
			NoEndpointRequestTTL: 6 * saturationTTL,
			// The sweep must win the attribution race against the request context's backstop, which sits one sweep
			// interval beyond the first tick that can observe the expiry. The interval is therefore the tolerance this
			// test has for scheduling lateness, not just its resolution.
			ExpiryCleanupInterval:    50 * time.Millisecond,
			EnqueueChannelBufferSize: 100,
		},
	})

	key := flowcontrol.FlowKey{ID: "flow-a", Priority: 0}

	results := make(chan dispatchResult, 1)
	go func() {
		// ttl 0 defers to the controller's saturation budget.
		req := &testRequest{id: "cold-start-budget-req", key: key, byteSize: 100}
		outcome, err := h.fc.EnqueueAndWait(h.ctx, req)
		results <- dispatchResult{id: "cold-start-budget-req", outcome: outcome, err: err}
	}()

	// The saturation budget does not govern an empty pool, so the request holds well past it.
	select {
	case r := <-results:
		t.Fatalf("request was shed on the saturation budget against an empty pool: outcome=%v err=%v", r.outcome, r.err)
	case <-time.After(3 * saturationTTL):
	}

	select {
	case r := <-results:
		require.Equal(t, fcTypes.QueueOutcomeEvictedNoEndpoints, r.outcome,
			"an expiry against an empty pool should be attributed to unavailability, not to backpressure")
		require.ErrorIs(t, r.err, fcTypes.ErrEvicted, "the request was queued, so it is evicted rather than rejected")
		require.ErrorIs(t, r.err, fcTypes.ErrNoEndpoints, "the error should wrap ErrNoEndpoints")
		require.ErrorIs(t, r.err, fcTypes.ErrTTLExpired, "the error should wrap ErrTTLExpired")
	case <-time.After(5 * time.Second):
		t.Fatal("request did not return after the no-endpoint budget expired")
	}
}

// TestScaleFromZeroOutlivesSaturationBudget verifies the regime is not fixed at admission: a request queued against an
// empty pool holds past the saturation budget, and once the pool scales up it dispatches on a fresh saturation budget
// rather than being shed the instant it becomes servable.
func TestScaleFromZeroOutlivesSaturationBudget(t *testing.T) {
	t.Parallel()

	const saturationTTL = 150 * time.Millisecond

	// The pool starts empty and scales up mid-flight; the dispatch cycle reads it via Locate().
	var endpoints atomic.Value
	endpoints.Store([]datalayer.Endpoint(nil))
	endpointCandidates := &contractmocks.MockEndpointCandidates{
		LocateFunc: func(_ context.Context, _ map[string]any) []datalayer.Endpoint {
			return endpoints.Load().([]datalayer.Endpoint)
		},
	}

	detector := newBlockedDetector()
	h := newHarness(t, harnessOpts{
		detector:           detector,
		endpointCandidates: endpointCandidates,
		controllerCfg: &controller.Config{
			DefaultRequestTTL:        saturationTTL,
			NoEndpointRequestTTL:     5 * time.Second,
			ExpiryCleanupInterval:    10 * time.Millisecond,
			EnqueueChannelBufferSize: 100,
		},
	})

	key := flowcontrol.FlowKey{ID: "flow-a", Priority: 0}

	results := make(chan dispatchResult, 1)
	go func() {
		// ttl 0 defers to the controller's saturation budget.
		req := &testRequest{id: "cold-start-req", key: key, byteSize: 100}
		outcome, err := h.fc.EnqueueAndWait(h.ctx, req)
		results <- dispatchResult{id: "cold-start-req", outcome: outcome, err: err}
	}()

	// Wait well past the saturation budget while the pool is still empty.
	select {
	case r := <-results:
		t.Fatalf("request was shed while waiting for the pool to scale up: outcome=%v err=%v", r.outcome, r.err)
	case <-time.After(4 * saturationTTL):
	}

	// Scale from zero. The request only now becomes dispatchable, on a budget that has nominally elapsed.
	endpoints.Store([]datalayer.Endpoint{datalayer.NewEndpoint(nil, nil)})
	detector.Unblock(1)

	select {
	case r := <-results:
		require.NoError(t, r.err, "a request that becomes dispatchable should not carry an error")
		require.Equal(t, fcTypes.QueueOutcomeDispatched, r.outcome,
			"the request should dispatch once the pool scales up, not be shed against a spent budget")
	case <-time.After(5 * time.Second):
		t.Fatal("request did not dispatch after the pool scaled up")
	}
}

// TestOrderingPolicyPanicFailsComparedRequests queues two requests that the ordering policy panics on. Both fail with an
// error that names the policy, and the requests after them are dispatched in order.
func TestOrderingPolicyPanicFailsComparedRequests(t *testing.T) {
	eppmetrics.Register()
	eppmetrics.Reset()
	t.Cleanup(eppmetrics.Reset)

	detector := newBlockedDetector()
	h := newHarness(t, harnessOpts{
		detector: detector,
		ordering: &fwkfcmocks.MockOrderingPolicy{
			TypedNameV: fwkplugin.TypedName{Type: "deadline", Name: "panicking"},
			LessFunc: func(a, b flowcontrol.QueueItemAccessor) bool {
				if a.OriginalRequest().ID() == "bad" || b.OriginalRequest().ID() == "bad" {
					panic("no deadline")
				}
				return a.EnqueueTime().Before(b.EnqueueTime())
			},
		},
	})
	results := make(chan dispatchResult, 4)
	enqueue := func(id string, wantLen uint64) {
		go func() {
			req := &testRequest{id: id, key: flowcontrol.FlowKey{ID: "flow-a"}, byteSize: 100, ttl: 5 * time.Minute}
			outcome, err := h.fc.EnqueueAndWait(h.ctx, req)
			results <- dispatchResult{id: id, outcome: outcome, err: err}
			if err == nil {
				detector.Release()
			}
		}()
		require.Eventually(t, func() bool { return h.reg.Stats().Global.Len == wantLen }, 5*time.Second, time.Millisecond)
	}

	enqueue("bad", 1)
	enqueue("compared", 0) // The sweep removes both.
	for range 2 {
		r := <-results
		require.Equal(t, fcTypes.QueueOutcomeEvictedOther, r.outcome, r.id)
		require.ErrorContains(t, r.err, "OrderingPolicy plugin panicking/deadline panicked", r.id)
	}
	require.NoError(t, promtestutil.GatherAndCompare(ctrlmetrics.Registry, strings.NewReader(`
# HELP llm_d_epp_plugin_panics_total [ALPHA] Total number of plugin panics recovered, by extension point, plugin type and plugin name.
# TYPE llm_d_epp_plugin_panics_total counter
llm_d_epp_plugin_panics_total{extension_point="OrderingPolicy",plugin_name="panicking",plugin_type="deadline"} 1
`), "llm_d_epp_plugin_panics_total"))

	enqueue("first", 1)
	enqueue("second", 2)
	detector.Unblock(1)
	require.Equal(t, []string{"first", "second"}, collectDispatchOrder(t, results, 2))
}

// ============================================================================
// Resumed Request Ordering Tests (#5125)
// ============================================================================

// enqueueSerially submits requests in order while dispatch is blocked, waiting for each request
// to become observably queued before starting the next so enqueue timestamps are strictly ordered.
func enqueueSerially(
	t *testing.T,
	h *integrationHarness,
	detector *switchableDetector,
	reqs []*testRequest,
) chan dispatchResult {
	t.Helper()
	results := make(chan dispatchResult, len(reqs))
	for i, req := range reqs {
		r := req
		go func() {
			outcome, err := h.fc.EnqueueAndWait(h.ctx, r)
			results <- dispatchResult{id: r.id, flowID: r.key.ID, outcome: outcome, err: err}
			detector.Release()
		}()
		wantLen := uint64(i + 1)
		require.Eventually(t, func() bool {
			return h.reg.Stats().Global.Len == wantLen
		}, 2*time.Second, time.Millisecond, "request %s should be queued", r.id)
	}
	return results
}

func collectDispatchOrder(t *testing.T, results <-chan dispatchResult, count int) []string {
	t.Helper()
	order := make([]string, 0, count)
	for i := range count {
		select {
		case r := <-results:
			require.NoError(t, r.err, "request %s should dispatch without error", r.id)
			require.Equal(t, fcTypes.QueueOutcomeDispatched, r.outcome)
			order = append(order, r.id)
		case <-time.After(5 * time.Second):
			t.Fatalf("timed out waiting for dispatch %d/%d", i+1, count)
		}
	}
	return order
}

// TestResumedOrdering_IntraFlow verifies that within a single flow queue, resumed requests
// dispatch ahead of fresh requests regardless of the configured OrderingPolicy, while each tier
// preserves the configured policy's ordering.
func TestResumedOrdering_IntraFlow(t *testing.T) {
	t.Parallel()

	key := flowcontrol.FlowKey{ID: "flow-a", Priority: 0}
	baseTime := time.Now()

	t.Run("fcfs", func(t *testing.T) {
		t.Parallel()
		detector := newBlockedDetector()
		h := newHarness(t, harnessOpts{detector: detector})

		reqs := []*testRequest{
			{id: "fresh-1", key: key, byteSize: 100, ttl: 5 * time.Minute},
			{id: "fresh-2", key: key, byteSize: 100, ttl: 5 * time.Minute},
			{id: "resumed-1", key: key, byteSize: 100, ttl: 5 * time.Minute, resumed: true},
			{id: "resumed-2", key: key, byteSize: 100, ttl: 5 * time.Minute, resumed: true},
		}
		results := enqueueSerially(t, h, detector, reqs)
		detector.Unblock(1)

		got := collectDispatchOrder(t, results, len(reqs))
		require.Equal(t, []string{"resumed-1", "resumed-2", "fresh-1", "fresh-2"}, got)
	})

	t.Run("edf", func(t *testing.T) {
		t.Parallel()
		handle := testutils.NewTestHandle(t.Context())
		edfPlugin, err := edf.EDFOrderingPolicyFactory("edf", nil, handle)
		require.NoError(t, err)

		detector := newBlockedDetector()
		h := newHarness(t, harnessOpts{
			ordering: edfPlugin.(flowcontrol.OrderingPolicy),
			detector: detector,
		})

		// Fresh requests have tighter TTLs than resumed requests; resumed must still dispatch first,
		// ordered by earliest deadline within each tier.
		reqs := []*testRequest{
			{id: "fresh-tight", key: key, byteSize: 100, ttl: 10 * time.Second},
			{id: "fresh-loose", key: key, byteSize: 100, ttl: 30 * time.Second},
			{id: "resumed-loose", key: key, byteSize: 100, ttl: 2 * time.Minute, resumed: true},
			{id: "resumed-tight", key: key, byteSize: 100, ttl: 1 * time.Minute, resumed: true},
		}
		results := enqueueSerially(t, h, detector, reqs)
		detector.Unblock(1)

		got := collectDispatchOrder(t, results, len(reqs))
		require.Equal(t, []string{"resumed-tight", "resumed-loose", "fresh-tight", "fresh-loose"}, got)
	})

	t.Run("slo_deadline", func(t *testing.T) {
		t.Parallel()
		handle := testutils.NewTestHandle(t.Context())
		sloPlugin, err := slodeadline.SLODeadlineOrderingPolicyFactory("slo", nil, handle)
		require.NoError(t, err)

		detector := newBlockedDetector()
		h := newHarness(t, harnessOpts{
			ordering: sloPlugin.(flowcontrol.OrderingPolicy),
			detector: detector,
		})

		makeReq := func(id, sloMs string, resumed bool) *testRequest {
			return &testRequest{
				id:        id,
				key:       key,
				byteSize:  100,
				ttl:       5 * time.Minute,
				resumed:   resumed,
				timestamp: baseTime,
				infReq: &fwksched.InferenceRequest{
					RequestID: id,
					Headers:   map[string]string{metadata.TTFTSLOHeaderKey: sloMs},
				},
			}
		}
		reqs := []*testRequest{
			makeReq("fresh-tight", "500", false),
			makeReq("fresh-loose", "5000", false),
			makeReq("resumed-loose", "20000", true),
			makeReq("resumed-tight", "10000", true),
		}
		results := enqueueSerially(t, h, detector, reqs)
		detector.Unblock(1)

		got := collectDispatchOrder(t, results, len(reqs))
		require.Equal(t, []string{"resumed-tight", "resumed-loose", "fresh-tight", "fresh-loose"}, got)
	})
}

// TestResumedOrdering_GlobalStrictCrossFlow verifies that under global-strict fairness, resumed
// requests dispatch ahead of earlier fresh requests across different flows in the same band.
func TestResumedOrdering_GlobalStrictCrossFlow(t *testing.T) {
	t.Parallel()

	detector := newBlockedDetector()
	h := newHarness(t, harnessOpts{detector: detector})

	flowA := flowcontrol.FlowKey{ID: "flow-a", Priority: 0}
	flowB := flowcontrol.FlowKey{ID: "flow-b", Priority: 0}
	flowC := flowcontrol.FlowKey{ID: "flow-c", Priority: 0}

	// Keep flow-a fresh-only so global-strict must compare a fresh head (earlier enqueue time)
	// against resumed heads on flow-b and flow-c via FlowQueueAccessor.OrderingPolicy().
	reqs := []*testRequest{
		{id: "a-fresh-1", key: flowA, byteSize: 100, ttl: 5 * time.Minute},
		{id: "a-fresh-2", key: flowA, byteSize: 100, ttl: 5 * time.Minute},
		{id: "b-resumed-1", key: flowB, byteSize: 100, ttl: 5 * time.Minute, resumed: true},
		{id: "c-resumed-2", key: flowC, byteSize: 100, ttl: 5 * time.Minute, resumed: true},
	}
	results := enqueueSerially(t, h, detector, reqs)
	detector.Unblock(1)

	got := collectDispatchOrder(t, results, len(reqs))
	require.Equal(t, []string{"b-resumed-1", "c-resumed-2", "a-fresh-1", "a-fresh-2"}, got)
}

// TestResumedOrdering_FairnessPreserved verifies that under multi-tenant fairness policies,
// resumed requests jump ahead of fresh requests inside their own flow without bypassing another
// flow's fairness turn.
func TestResumedOrdering_FairnessPreserved(t *testing.T) {
	t.Parallel()

	flowA := flowcontrol.FlowKey{ID: "flow-a", Priority: 0}
	flowB := flowcontrol.FlowKey{ID: "flow-b", Priority: 0}

	t.Run("round_robin", func(t *testing.T) {
		t.Parallel()
		handle := testutils.NewTestHandle(t.Context())
		rrPlugin, err := roundrobin.RoundRobinFairnessPolicyFactory("rr", nil, handle)
		require.NoError(t, err)

		detector := newBlockedDetector()
		h := newHarness(t, harnessOpts{
			fairness: rrPlugin.(flowcontrol.FairnessPolicy),
			detector: detector,
		})

		reqs := []*testRequest{
			{id: "a-fresh-1", key: flowA, byteSize: 100, ttl: 5 * time.Minute},
			{id: "a-resumed-1", key: flowA, byteSize: 100, ttl: 5 * time.Minute, resumed: true},
			{id: "a-resumed-2", key: flowA, byteSize: 100, ttl: 5 * time.Minute, resumed: true},
			{id: "b-fresh-1", key: flowB, byteSize: 100, ttl: 5 * time.Minute},
			{id: "b-fresh-2", key: flowB, byteSize: 100, ttl: 5 * time.Minute},
		}
		results := enqueueSerially(t, h, detector, reqs)
		detector.Unblock(1)

		got := collectDispatchOrder(t, results, len(reqs))
		// Flows must alternate turns (no two consecutive flow-a dispatches while flow-b is queued),
		// and within flow-a the resumed requests must strictly precede a-fresh-1.
		require.Equal(t, []string{"a-resumed-1", "b-fresh-1", "a-resumed-2", "b-fresh-2", "a-fresh-1"}, got)
	})

	t.Run("weighted_fair_share", func(t *testing.T) {
		t.Parallel()
		handle := testutils.NewTestHandle(t.Context())
		wfsPlugin, err := weightedfairshare.WeightedFairShareFairnessPolicyFactory(
			"wfs", fwkplugin.StrictDecoder([]byte(`{}`)), handle,
		)
		require.NoError(t, err)
		wfs := wfsPlugin.(flowcontrol.FairnessPolicy)
		// Charge flow-a so flow-b has strictly lower virtual service and must be picked first.
		wfs.(fwkrh.ResponseBodyProcessor).ResponseBody(
			t.Context(),
			&fwksched.InferenceRequest{
				FairnessID: flowA.ID,
				Objectives: fwksched.RequestObjectives{Priority: flowA.Priority},
			},
			&fwkrh.Response{
				EndOfStream: true,
				Usage:       fwkrequest.Usage{PromptTokens: 1000, CompletionTokens: 500},
			},
			nil,
		)

		detector := newBlockedDetector()
		h := newHarness(t, harnessOpts{
			fairness: wfs,
			detector: detector,
		})

		reqs := []*testRequest{
			{id: "a-fresh-1", key: flowA, byteSize: 100, ttl: 5 * time.Minute},
			{id: "a-resumed-1", key: flowA, byteSize: 100, ttl: 5 * time.Minute, resumed: true},
			{id: "b-fresh-1", key: flowB, byteSize: 100, ttl: 5 * time.Minute},
		}
		results := enqueueSerially(t, h, detector, reqs)
		detector.Unblock(1)

		got := collectDispatchOrder(t, results, len(reqs))
		// flow-b has lower virtual service so b-fresh-1 dispatches first; when flow-a runs,
		// a-resumed-1 still dispatches ahead of a-fresh-1.
		require.Equal(t, []string{"b-fresh-1", "a-resumed-1", "a-fresh-1"}, got)
	})
}

// TestResumedOrdering_PriorityBandDominance verifies that a resumed request in a lower priority
// band never dispatches ahead of a fresh request in a higher priority band.
func TestResumedOrdering_PriorityBandDominance(t *testing.T) {
	t.Parallel()

	handle := testutils.NewTestHandle(t.Context())
	oPolicy, err := fcfs.FCFSOrderingPolicyFactory("fcfs", nil, handle)
	require.NoError(t, err)
	fPolicy, err := globalstrict.GlobalStrictFairnessPolicyFactory("gs", nil, handle)
	require.NoError(t, err)
	defaults := registry.PriorityBandPolicyDefaults{
		OrderingPolicy: oPolicy.(flowcontrol.OrderingPolicy),
		FairnessPolicy: fPolicy.(flowcontrol.FairnessPolicy),
	}

	highBand, err := registry.NewPriorityBandConfig(10, defaults)
	require.NoError(t, err)
	defaultBand, err := registry.NewPriorityBandConfig(0, defaults)
	require.NoError(t, err)
	lowBand, err := registry.NewPriorityBandConfig(-10, defaults)
	require.NoError(t, err)

	detector := newBlockedDetector()
	h := newHarness(t, harnessOpts{
		bands:    []*registry.PriorityBandConfig{highBand, defaultBand, lowBand},
		detector: detector,
	})

	reqs := []*testRequest{
		{id: "low-resumed", key: flowcontrol.FlowKey{ID: "f-low", Priority: -10}, byteSize: 100, ttl: 5 * time.Minute, resumed: true},
		{id: "low-fresh", key: flowcontrol.FlowKey{ID: "f-low", Priority: -10}, byteSize: 100, ttl: 5 * time.Minute},
		{id: "default-fresh", key: flowcontrol.FlowKey{ID: "f-def", Priority: 0}, byteSize: 100, ttl: 5 * time.Minute},
		{id: "high-fresh", key: flowcontrol.FlowKey{ID: "f-high", Priority: 10}, byteSize: 100, ttl: 5 * time.Minute},
	}
	results := enqueueSerially(t, h, detector, reqs)
	detector.Unblock(1)

	got := collectDispatchOrder(t, results, len(reqs))
	require.Equal(t, []string{"high-fresh", "default-fresh", "low-resumed", "low-fresh"}, got)
}

// TestResumedOrdering_CapacityLimitsEnforced verifies that resumed requests remain subject to
// band capacity limits and are rejected with ErrQueueAtCapacity when the band is full.
func TestResumedOrdering_CapacityLimitsEnforced(t *testing.T) {
	t.Parallel()

	detector := newBlockedDetector()
	h := newHarness(t, harnessOpts{
		detector:           detector,
		bandMaxRequests:    2,
		endpointCandidates: nonEmptyCandidates(),
	})

	key := flowcontrol.FlowKey{ID: "flow-a", Priority: 0}
	release := h.fillQueue(t, key, 2, 100, func() bool {
		return h.reg.Stats().Global.Len == 2
	})
	defer release()

	resumed := &testRequest{id: "resumed-overflow", key: key, byteSize: 100, ttl: 5 * time.Minute, resumed: true}
	outcome, err := h.fc.EnqueueAndWait(h.ctx, resumed)
	require.ErrorIs(t, err, fcTypes.ErrQueueAtCapacity)
	require.Equal(t, fcTypes.QueueOutcomeRejectedCapacity, outcome)
}

// TestResumedOrdering_Metrics verifies that resumed requests emit resumed queue-size, outcome
// counter, and queue-duration metrics end to end for both dispatched and capacity-rejected outcomes.
//
// Sequential because this test reads the process-global Prometheus registry.
func TestResumedOrdering_Metrics(t *testing.T) {
	eppmetrics.Register()

	const pool = "integration-resumed-metrics-pool"
	detector := newBlockedDetector()
	h := newHarness(t, harnessOpts{
		detector:           detector,
		bandMaxRequests:    1,
		endpointCandidates: nonEmptyCandidates(),
	})

	readResumedQueueSize := func() (float64, bool) {
		families, err := ctrlmetrics.Registry.Gather()
		require.NoError(t, err)
		for _, mf := range families {
			if mf.GetName() != "llm_d_epp_flow_control_resumed_queue_size" {
				continue
			}
			for _, m := range mf.GetMetric() {
				labels := map[string]string{}
				for _, lp := range m.GetLabel() {
					labels[lp.GetName()] = lp.GetValue()
				}
				if labels["inference_pool"] == pool && labels["priority"] == "0" {
					return m.GetGauge().GetValue(), true
				}
			}
		}
		return 0, false
	}

	key := flowcontrol.FlowKey{ID: "flow-a", Priority: 0}
	resumedDispatched := &testRequest{
		id: "resumed-ok", key: key, byteSize: 100, ttl: 5 * time.Minute, resumed: true, poolName: pool,
	}
	results := enqueueSerially(t, h, detector, []*testRequest{resumedDispatched})

	inFlightGauge, ok := readResumedQueueSize()
	require.True(t, ok, "expected resumed queue size series while queued")
	require.Equal(t, float64(1), inFlightGauge, "resumed queue size should be 1 while queued")

	// While queued, a second resumed request hits the band capacity limit of 1.
	resumedRejected := &testRequest{
		id: "resumed-full", key: key, byteSize: 100, ttl: 5 * time.Minute, resumed: true, poolName: pool,
	}
	rejOutcome, rejErr := h.fc.EnqueueAndWait(h.ctx, resumedRejected)
	require.ErrorIs(t, rejErr, fcTypes.ErrQueueAtCapacity)
	require.Equal(t, fcTypes.QueueOutcomeRejectedCapacity, rejOutcome)

	inFlightAfterReject, ok := readResumedQueueSize()
	require.True(t, ok)
	require.Equal(t, float64(1), inFlightAfterReject, "capacity rejection must not leak resumed queue size")

	detector.Unblock(1)
	require.Equal(t, []string{"resumed-ok"}, collectDispatchOrder(t, results, 1))

	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)

	var (
		gaugeVal         float64
		gaugeSeen        bool
		dispatchedCnt    float64
		rejectedCnt      float64
		dispatchedDurCnt uint64
		rejectedDurCnt   uint64
	)
	for _, mf := range families {
		for _, m := range mf.GetMetric() {
			labels := map[string]string{}
			for _, lp := range m.GetLabel() {
				labels[lp.GetName()] = lp.GetValue()
			}
			if labels["inference_pool"] != pool || labels["priority"] != "0" {
				continue
			}
			switch mf.GetName() {
			case "llm_d_epp_flow_control_resumed_queue_size":
				gaugeVal = m.GetGauge().GetValue()
				gaugeSeen = true
			case "llm_d_epp_flow_control_resumed_requests_total":
				switch labels["outcome"] {
				case fcTypes.QueueOutcomeDispatched.String():
					dispatchedCnt = m.GetCounter().GetValue()
				case fcTypes.QueueOutcomeRejectedCapacity.String():
					rejectedCnt = m.GetCounter().GetValue()
				}
			case "llm_d_epp_flow_control_resumed_request_queue_duration_seconds":
				switch labels["outcome"] {
				case fcTypes.QueueOutcomeDispatched.String():
					dispatchedDurCnt = m.GetHistogram().GetSampleCount()
				case fcTypes.QueueOutcomeRejectedCapacity.String():
					rejectedDurCnt = m.GetHistogram().GetSampleCount()
				}
			}
		}
	}

	require.True(t, gaugeSeen, "expected resumed queue size series for pool %q", pool)
	require.Zero(t, gaugeVal, "resumed queue size should return to 0 after completion")
	require.Equal(t, float64(1), dispatchedCnt)
	require.Equal(t, float64(1), rejectedCnt)
	require.Equal(t, uint64(1), dispatchedDurCnt)
	require.Equal(t, uint64(1), rejectedDurCnt)
}
