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

package benchmark

import (
	"context"
	"fmt"
	"runtime"
	"testing"
	"time"

	k8stypes "k8s.io/apimachinery/pkg/types"

	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts/mocks"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/controller"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/types"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/bandselection"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/saturationdetector/concurrency"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/usagelimits"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/inflightload"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

// pacedDetector forwards saturation and reservations to a concurrency detector but hides its
// ReservationBoundedDetector implementation, so the processor drains one item per tick against an
// otherwise identical saturation signal.
type pacedDetector struct {
	flowcontrol.SaturationDetector
	flowcontrol.DispatchReservationTracker
}

// idRequest is a benchRequest with a unique ID, so each dispatch holds its own reservation.
type idRequest struct {
	benchRequest
	id string
}

func (r *idRequest) ID() string { return r.id }

// BenchmarkFlowController_BurstDrainRecovery measures backlog recovery: N requests queue behind a
// saturated pool of S endpoints, then the pool frees capacity for all N at once and the benchmark times how long
// the FlowController takes to dispatch them. The burst variant uses the real concurrency detector
// in requests mode (a ReservationBoundedDetector); the paced variant wraps the same detector so
// the processor dispatches one item per tick.
//
// The FlowController runs on the real clock, so the 1ms dispatch ticker is a wall-clock interval
// and ns/op is the wall time from capacity release to the last waiter returning.
//
// Custom metrics:
//   - drain-ms:     capacity release to the last EnqueueAndWait returning.
//   - nth-wait-ms:  capacity release to the N-th enqueued (last in FCFS order) request returning.
//   - mean-wait-ms: capacity release to return, averaged over the N requests.
//   - d/s:          N / drain time.
func BenchmarkFlowController_BurstDrainRecovery(b *testing.B) {
	servers := []int{8, 64, 256}
	backlogs := []int{64, 256, 1024}
	if testing.Short() {
		servers, backlogs = []int{8}, []int{64}
	}
	for _, mode := range []string{"burst", "paced"} {
		for _, s := range servers {
			for _, n := range backlogs {
				b.Run(fmt.Sprintf("mode=%s/S=%03d/N=%04d", mode, s, n), func(b *testing.B) {
					runBurstDrainRecovery(b, mode == "paced", s, n)
				})
			}
		}
	}
}

func runBurstDrainRecovery(b *testing.B, paced bool, servers, n int) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	// Per-endpoint capacity rounds up so the pool holds at least the whole backlog.
	perServer := (n + servers - 1) / servers
	fc, reg, tracker := setupRecoveryHarness(ctx, b, paced, servers, perServer)

	// Blockers hold every slot so the backlog queues instead of dispatching on arrival.
	blockerIDs := make([]string, servers*perServer)
	for i := range blockerIDs {
		blockerIDs[i] = fmt.Sprintf("blocker-%d", i)
	}

	var drainTotal, nthTotal, meanTotal time.Duration
	returned := make([]time.Time, n)
	done := make(chan int, n)

	iters := 0
	for b.Loop() {
		iter := iters
		iters++
		b.StopTimer()
		for _, id := range blockerIDs {
			tracker.ReserveDispatch(id)
		}
		reqIDs := make([]string, n)
		for i := range n {
			reqIDs[i] = fmt.Sprintf("iter-%d-req-%d", iter, i)
			req := &idRequest{
				benchRequest: benchRequest{key: flowcontrol.FlowKey{ID: "backlog", Priority: 0}, byteSize: 512},
				id:           reqIDs[i],
			}
			go func(i int) {
				outcome, _ := fc.EnqueueAndWait(ctx, req)
				returned[i] = time.Now()
				if outcome != types.QueueOutcomeDispatched {
					i = -1
				}
				done <- i
			}(i)
			// Enqueue one at a time so request i is i-th in FCFS order.
			waitForQueueLen(b, reg, uint64(i+1))
		}
		b.StartTimer()

		start := time.Now()
		for _, id := range blockerIDs {
			tracker.ReleaseDispatch(id)
		}
		var last time.Time
		var waitSum time.Duration
		for range n {
			i := <-done
			if i < 0 {
				b.Fatal("backlog request was not dispatched")
			}
			waitSum += returned[i].Sub(start)
			if returned[i].After(last) {
				last = returned[i]
			}
		}

		b.StopTimer()
		drainTotal += last.Sub(start)
		nthTotal += returned[n-1].Sub(start)
		meanTotal += waitSum / time.Duration(n)
		for _, id := range reqIDs {
			fc.ReleaseDispatchReservation(id)
		}
		b.StartTimer()
	}

	b.ReportMetric(drainTotal.Seconds()*1e3/float64(iters), "drain-ms")
	b.ReportMetric(nthTotal.Seconds()*1e3/float64(iters), "nth-wait-ms")
	b.ReportMetric(meanTotal.Seconds()*1e3/float64(iters), "mean-wait-ms")
	b.ReportMetric(float64(n*iters)/drainTotal.Seconds(), "d/s")
}

// setupRecoveryHarness wires a FlowController to a real InFlightLoadProducer and a real
// requests-mode concurrency detector over servers endpoints with perServer capacity each.
func setupRecoveryHarness(
	ctx context.Context,
	b *testing.B,
	paced bool,
	servers, perServer int,
) (*controller.FlowController, contracts.FlowRegistry, flowcontrol.DispatchReservationTracker) {
	b.Helper()
	handle := testutils.NewTestHandle(ctx)

	producerName := "recovery-producer"
	producerPlugin, err := inflightload.InFlightLoadProducerFactory(
		producerName, fwkplugin.StrictDecoder([]byte(`{}`)), handle,
	)
	if err != nil {
		b.Fatal(err)
	}
	producer := producerPlugin.(*inflightload.InFlightLoadProducer)

	detectorPlugin, err := concurrency.ConcurrencyDetectorFactory(
		"recovery-detector",
		fwkplugin.StrictDecoder([]byte(fmt.Sprintf(
			`{"concurrencyMode": "requests", "maxConcurrency": %d, "inFlightLoadProducerName": %q}`,
			perServer, producerName,
		))),
		handle,
	)
	if err != nil {
		b.Fatal(err)
	}
	detector := detectorPlugin.(flowcontrol.SaturationDetector)
	tracker := detectorPlugin.(flowcontrol.DispatchReservationTracker)
	if paced {
		detector = &pacedDetector{SaturationDetector: detector, DispatchReservationTracker: tracker}
	}

	endpoints := make([]fwkdl.Endpoint, servers)
	for i := range endpoints {
		ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
			ID: k8stypes.NamespacedName{Name: fmt.Sprintf("pod-%d", i), Namespace: "default"},
		}, fwkdl.NewMetrics())
		if err := producer.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}); err != nil {
			b.Fatal(err)
		}
		endpoints[i] = ep
	}

	reg := setupRegistryWithDefaultPolicies(b, handle, 1)
	fc := controller.NewFlowController(ctx, "recovery-bench", &controller.Config{
		DefaultRequestTTL:        5 * time.Minute,
		ExpiryCleanupInterval:    1 * time.Hour,
		EnqueueChannelBufferSize: 2000,
	}, controller.Deps{
		Registry:            reg,
		SaturationDetector:  detector,
		EndpointCandidates:  &mocks.MockEndpointCandidates{Candidates: endpoints},
		UsageLimitPolicy:    usagelimits.DefaultPolicy(),
		BandSelectionPolicy: bandselection.DefaultPolicy(),
	})
	return fc, reg, tracker
}

// waitForQueueLen spins until the registry holds want queued items.
func waitForQueueLen(b *testing.B, reg contracts.FlowRegistry, want uint64) {
	b.Helper()
	deadline := time.Now().Add(10 * time.Second)
	for {
		snap, err := reg.CapacitySnapshot(0)
		if err == nil && snap.Global.Len >= want {
			return
		}
		if time.Now().After(deadline) {
			b.Fatalf("timed out waiting for %d queued requests", want)
		}
		runtime.Gosched()
	}
}
