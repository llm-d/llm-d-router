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

// BenchmarkProcessor_DrainBurstTick measures the CPU time of one full drainBurst tick
// (maxDispatchesPerTick dispatch steps) against a real FlowRegistry and a real requests-mode
// concurrency detector whose Saturation scans every endpoint on each step. The pool has capacity
// for more than maxDispatchesPerTick requests, so every measured tick runs all steps; queue
// refill and reservation release run with the timer stopped.
//
// ns/op is the wall time of one tick, which must stay well under the 1ms dispatch tick interval.
// ns/step divides it by the number of dispatches.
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

	reg := newBenchRegistry(b, handle)
	if err := reg.WithConnection(key, func(contracts.ActiveFlowConnection) error { return nil }); err != nil {
		b.Fatal(err)
	}

	sd, endpoints := newBenchConcurrencyPool(b, handle, servers)
	tracker := sd.(flowcontrol.DispatchReservationTracker)

	p := NewProcessor(ctx, "bench-pool", reg, nil, sd,
		&mocks.MockEndpointCandidates{Candidates: endpoints},
		usagelimits.DefaultPolicy(), bandselection.DefaultPolicy(),
		clock.RealClock{}, time.Minute, time.Hour, 100, logr.Discard(), nil)
	if !p.burstDrain {
		b.Fatal("requests-mode concurrency detector must enable burst drain")
	}
	q, err := reg.ManagedQueue(key)
	if err != nil {
		b.Fatal(err)
	}

	ids := make([]string, maxDispatchesPerTick)
	iters := 0
	for b.Loop() {
		b.StopTimer()
		for i := range ids {
			ids[i] = fmt.Sprintf("iter-%d-req-%d", iters, i)
			req := fwkfcmocks.NewMockFlowControlRequest(100, ids[i], key)
			p.enqueue(NewItem(context.Background(), req, time.Minute, time.Now(), p.clock, logr.Discard()))
		}
		iters++
		b.StartTimer()

		p.drainBurst(ctx)

		b.StopTimer()
		if n := q.FlowQueueAccessor().Len(); n != 0 {
			b.Fatalf("drainBurst left %d of %d items queued", n, maxDispatchesPerTick)
		}
		for _, id := range ids {
			tracker.ReleaseDispatch(id)
		}
		b.StartTimer()
	}
	b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(iters*maxDispatchesPerTick), "ns/step")
}

func newBenchRegistry(b *testing.B, handle plugin.Handle) contracts.FlowRegistry {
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
	band, err := registry.NewPriorityBandConfig(0, defaults)
	if err != nil {
		b.Fatal(err)
	}
	cfg, err := registry.NewConfig(defaults, registry.WithPriorityBand(band))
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
