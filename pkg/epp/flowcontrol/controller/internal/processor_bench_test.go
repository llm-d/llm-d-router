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

package internal

import (
	"context"
	"fmt"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/prometheus/client_golang/prometheus"
	k8stypes "k8s.io/apimachinery/pkg/types"
	"k8s.io/utils/clock"

	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts/mocks"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/registry"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkfcmocks "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol/mocks"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/bandselection"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/fairness/globalstrict"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/ordering/fcfs"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/saturationdetector/concurrency"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/usagelimits"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/inflightload"
)

// BenchmarkProcessor_DrainBurstTick measures one burst tick against a real FlowRegistry and a
// real requests-mode concurrency detector whose Saturation scans every endpoint on each step. Each
// tick starts with maxDispatchesPerTick queued items and pool capacity for all of them, so a tick
// ends at the dispatch cap or at burstDrainTimeBudget. Queue refill and reservation release run
// with the timer stopped.
//
// ns/op is the wall time of one tick, dispatches/tick is how many items it dispatched, and
// ns/dispatch divides the total tick time by the total dispatches.
func BenchmarkProcessor_DrainBurstTick(b *testing.B) {
	servers := []int{8, 64, 256}
	if testing.Short() {
		servers = []int{8}
	}
	for _, s := range servers {
		b.Run(fmt.Sprintf("servers=%03d", s), func(b *testing.B) {
			runDrainBurstTick(b, s)
		})
	}
}

func runDrainBurstTick(b *testing.B, servers int) {
	ctx := b.Context()
	handle := plugin.NewEppHandle(ctx, nil, plugin.WithMetricsRecorder(prometheus.NewRegistry()))
	key := flowcontrol.FlowKey{ID: "bench-flow", Priority: 0}

	reg := newBenchRegistry(b, handle, 0)
	if err := reg.WithConnection(key, func(contracts.ActiveFlowConnection) error { return nil }); err != nil {
		b.Fatal(err)
	}

	sd, endpoints := newBenchConcurrencyPool(b, handle, servers)
	tracker := sd.(flowcontrol.DispatchReservationTracker)

	p := NewProcessor(ctx, "bench-pool", reg, nil, sd,
		&mocks.MockEndpointCandidates{Candidates: endpoints},
		usagelimits.DefaultPolicy(), bandselection.DefaultPolicy(),
		clock.RealClock{}, time.Minute, time.Hour, 0, 100, logr.Discard(), nil)
	if !p.burstDrain {
		b.Fatal("requests-mode concurrency detector must enable burst drain")
	}
	q, err := reg.ManagedQueue(key)
	if err != nil {
		b.Fatal(err)
	}

	// queued holds the IDs of queued items in FCFS order, so the first n are the ones a tick dispatched.
	var queued []string
	next, iters, dispatched := 0, 0, 0
	for b.Loop() {
		b.StopTimer()
		for len(queued) < maxDispatchesPerTick {
			id := fmt.Sprintf("req-%d", next)
			next++
			queued = append(queued, id)
			req := fwkfcmocks.NewMockFlowControlRequest(100, id, key)
			p.enqueue(NewItem(context.Background(), req, time.Minute, time.Now(), p.clock, logr.Discard()))
		}
		iters++
		b.StartTimer()

		p.dispatchTick(ctx)

		b.StopTimer()
		n := len(queued) - q.FlowQueueAccessor().Len()
		if n < 1 {
			b.Fatal("a burst tick dispatched nothing with capacity available")
		}
		dispatched += n
		for _, id := range queued[:n] {
			tracker.ReleaseDispatch(id)
		}
		queued = queued[n:]
		b.StartTimer()
	}
	b.ReportMetric(float64(dispatched)/float64(iters), "dispatches/tick")
	b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(dispatched), "ns/dispatch")
}

// BenchmarkDispatchCycle_StarvationProtection measures real-registry dispatchCycle cost with
// starvation protection disabled (threshold=0) against enabled with no starved items and with
// starvation rescue active.
func BenchmarkDispatchCycle_StarvationProtection(b *testing.B) {
	cases := []struct {
		name      string
		threshold time.Duration
		lowAge    time.Duration
	}{
		{name: "disabled", threshold: 0, lowAge: 0},
		{name: "enabled_no_starved", threshold: time.Hour, lowAge: 0},
		{name: "enabled_rescue", threshold: 100 * time.Millisecond, lowAge: 200 * time.Millisecond},
	}

	keyHigh := flowcontrol.FlowKey{ID: "flow-high", Priority: 100}
	keyLow := flowcontrol.FlowKey{ID: "flow-low", Priority: 10}
	endpoints := []fwkdl.Endpoint{fwkdl.NewEndpoint(nil, nil)}
	sd := &mockSaturationDetector{}

	for _, tc := range cases {
		b.Run(tc.name, func(b *testing.B) {
			ctx := b.Context()
			handle := plugin.NewEppHandle(ctx, nil, plugin.WithMetricsRecorder(prometheus.NewRegistry()))
			reg := newBenchRegistry(b, handle, keyHigh.Priority, keyLow.Priority)
			for _, key := range []flowcontrol.FlowKey{keyHigh, keyLow} {
				if err := reg.WithConnection(key, func(contracts.ActiveFlowConnection) error { return nil }); err != nil {
					b.Fatal(err)
				}
			}
			qHigh, err := reg.ManagedQueue(keyHigh)
			if err != nil {
				b.Fatal(err)
			}
			qLow, err := reg.ManagedQueue(keyLow)
			if err != nil {
				b.Fatal(err)
			}

			clk := clock.RealClock{}
			p := NewProcessor(ctx, "bench-pool", reg, nil, sd,
				&mocks.MockEndpointCandidates{Candidates: endpoints},
				usagelimits.DefaultPolicy(), bandselection.DefaultPolicy(),
				clk, time.Minute, time.Hour, tc.threshold, 100, logr.Discard(), nil)

			highReq := fwkfcmocks.NewMockFlowControlRequest(100, "high", keyHigh)
			lowReq := fwkfcmocks.NewMockFlowControlRequest(100, "low", keyLow)

			b.ReportAllocs()
			for b.Loop() {
				b.StopTimer()
				now := clk.Now()
				if qHigh.FlowQueueAccessor().Len() == 0 {
					if err := qHigh.Add(NewItem(ctx, highReq, time.Minute, now, clk, logr.Discard())); err != nil {
						b.Fatal(err)
					}
				}
				if qLow.FlowQueueAccessor().Len() == 0 {
					if err := qLow.Add(NewItem(ctx, lowReq, time.Minute, now.Add(-tc.lowAge), clk, logr.Discard())); err != nil {
						b.Fatal(err)
					}
				}
				b.StartTimer()

				if !p.dispatchCycle(ctx) {
					b.Fatal("expected dispatchCycle to dispatch an item")
				}
			}
		})
	}
}

func newBenchRegistry(b *testing.B, handle plugin.Handle, priorities ...int) contracts.FlowRegistry {
	b.Helper()
	fPolicy, err := globalstrict.GlobalStrictFairnessPolicyFactory(registry.DefaultFairnessPolicyRef, nil, handle)
	if err != nil {
		b.Fatal(err)
	}
	oPolicy, err := fcfs.FCFSOrderingPolicyFactory(registry.DefaultOrderingPolicyRef, nil, handle)
	if err != nil {
		b.Fatal(err)
	}
	defaults := registry.PriorityBandPolicyDefaults{
		OrderingPolicy: oPolicy.(flowcontrol.OrderingPolicy),
		FairnessPolicy: fPolicy.(flowcontrol.FairnessPolicy),
	}
	opts := make([]registry.ConfigOption, 0, len(priorities))
	for _, prio := range priorities {
		band, err := registry.NewPriorityBandConfig(prio, defaults)
		if err != nil {
			b.Fatal(err)
		}
		opts = append(opts, registry.WithPriorityBand(band))
	}
	cfg, err := registry.NewConfig(defaults, opts...)
	if err != nil {
		b.Fatal(err)
	}
	return registry.NewFlowRegistry(cfg, logr.Discard())
}

// newBenchConcurrencyPool returns a requests-mode concurrency detector and servers endpoints
// registered with its InFlightLoadProducer. Per-endpoint capacity alone covers a full tick.
func newBenchConcurrencyPool(b *testing.B, handle plugin.Handle, servers int) (flowcontrol.SaturationDetector, []fwkdl.Endpoint) {
	b.Helper()
	const producerName = "bench-producer"
	producerPlugin, err := inflightload.InFlightLoadProducerFactory(producerName, plugin.StrictDecoder([]byte(`{}`)), handle)
	if err != nil {
		b.Fatal(err)
	}
	producer := producerPlugin.(*inflightload.InFlightLoadProducer)

	sd, err := concurrency.ConcurrencyDetectorFactory("bench-detector", plugin.StrictDecoder([]byte(fmt.Sprintf(
		`{"concurrencyMode":"requests","maxConcurrency":%d,"inFlightLoadProducerName":%q}`,
		maxDispatchesPerTick, producerName))), handle)
	if err != nil {
		b.Fatal(err)
	}

	endpoints := make([]fwkdl.Endpoint, servers)
	for i := range endpoints {
		ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
			ID: k8stypes.NamespacedName{Name: fmt.Sprintf("pod-%d", i), Namespace: "default"},
		}, fwkdl.NewMetrics())
		if err := producer.Extract(handle.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}); err != nil {
			b.Fatal(err)
		}
		endpoints[i] = ep
	}
	return sd.(flowcontrol.SaturationDetector), endpoints
}
