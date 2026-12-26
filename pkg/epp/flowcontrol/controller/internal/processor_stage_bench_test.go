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
	"k8s.io/utils/clock"

	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts/mocks"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkfcmocks "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol/mocks"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/bandselection"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/usagelimits"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
)

// The benchmarks in this file use only APIs that exist without stage demand, so the same file measures a build that
// ignores StageDemand (every request then waits on every stage) and one that honours it. dispatches/op reports how
// many requests a cycle dispatched on average.

// benchStageDetector reports a fixed saturation per stage, and the pool's highest stage saturation when asked
// without a stage.
type benchStageDetector struct {
	flowcontrol.SaturationDetector
	prefill, decode float64
}

func (d *benchStageDetector) Saturation(ctx context.Context, _ []fwkdl.Endpoint) float64 {
	switch flowcontrol.SaturationStageFromContext(ctx) {
	case flowcontrol.SaturationStagePrefill:
		return d.prefill
	case flowcontrol.SaturationStageDecode:
		return d.decode
	}
	return max(d.prefill, d.decode)
}

// benchStageRequest is a request with a stage demand, which a build without stage demand ignores.
type benchStageRequest struct {
	*fwkfcmocks.MockFlowControlRequest
	demand []string
}

func (r benchStageRequest) StageDemand() []string { return r.demand }

var benchDecodeOnly = []string{flowcontrol.SaturationStageDecode}

// benchStageRig is a processor over a real registry and a pool of four prefill and four decode endpoints.
type benchStageRig struct {
	p   *Processor
	reg contracts.FlowRegistry
}

func newBenchStageRig(b *testing.B, prefill, decode float64) *benchStageRig {
	b.Helper()
	ctx := b.Context()
	handle := plugin.NewEppHandle(ctx, nil, plugin.WithMetricsRecorder(prometheus.NewRegistry()))
	reg := newBenchRegistry(b, handle)
	endpoints := make([]fwkdl.Endpoint, 0, 8)
	for i := range 8 {
		role := bylabel.RolePrefill
		if i%2 == 1 {
			role = bylabel.RoleDecode
		}
		endpoints = append(endpoints, fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{Labels: map[string]string{bylabel.RoleLabel: role}}, nil))
	}
	p := NewProcessor(ctx, "bench-pool", reg, nil, &benchStageDetector{prefill: prefill, decode: decode},
		&mocks.MockEndpointCandidates{Candidates: endpoints},
		usagelimits.DefaultPolicy(), bandselection.DefaultPolicy(),
		clock.RealClock{}, time.Minute, time.Hour, 100, logr.Discard(), nil)
	return &benchStageRig{p: p, reg: reg}
}

// add queues a request of flow id, with demand (nil needs every stage), and returns its item.
func (r *benchStageRig) add(b *testing.B, id, flow string, demand []string) *FlowItem {
	key := flowcontrol.FlowKey{ID: flow, Priority: 0}
	if err := r.reg.WithConnection(key, func(contracts.ActiveFlowConnection) error { return nil }); err != nil {
		b.Fatal(err)
	}
	var req flowcontrol.FlowControlRequest = fwkfcmocks.NewMockFlowControlRequest(100, id, key)
	if demand != nil {
		req = benchStageRequest{MockFlowControlRequest: req.(*fwkfcmocks.MockFlowControlRequest), demand: demand}
	}
	item := NewItem(context.Background(), req, time.Hour, time.Now(), r.p.clock, logr.Discard())
	r.p.enqueue(item)
	return item
}

// backlog queues four requests that need every stage in each of flows flows.
func (r *benchStageRig) backlog(b *testing.B, flows int) {
	for f := range flows {
		for i := range 4 {
			r.add(b, fmt.Sprintf("req-%d-%d", f, i), fmt.Sprintf("flow-%d", f), nil)
		}
	}
}

// BenchmarkDispatchCycleStageGated measures one dispatch cycle while prefill alone is saturated and every queued
// request needs prefill: the cycle a backlog behind prefill repeats up to maxDispatchesPerTick times a tick. Nothing
// dispatches, so the queues stay as set up.
func BenchmarkDispatchCycleStageGated(b *testing.B) {
	for _, flows := range []int{1, 16, 128} {
		b.Run(fmt.Sprintf("flows=%d", flows), func(b *testing.B) {
			r := newBenchStageRig(b, 1.0, 0.5)
			r.backlog(b, flows)
			ctx := b.Context()
			dispatched := 0
			b.ReportAllocs()
			for b.Loop() {
				if r.p.dispatchCycle(ctx) {
					dispatched++
				}
			}
			b.ReportMetric(float64(dispatched)/float64(b.N), "dispatches/op")
		})
	}
}

// BenchmarkDispatchCycleStageMixed measures a cycle while prefill alone is saturated and the backlog that needs
// prefill has one decode-only request queued behind it, which a build with stage demand dispatches. The request is
// queued again, with the timer stopped, once it leaves.
func BenchmarkDispatchCycleStageMixed(b *testing.B) {
	for _, flows := range []int{1, 16, 128} {
		b.Run(fmt.Sprintf("flows=%d", flows), func(b *testing.B) {
			r := newBenchStageRig(b, 1.0, 0.5)
			r.backlog(b, flows)
			ctx := b.Context()
			next := 0
			enqueue := func() {
				r.add(b, fmt.Sprintf("do-%d", next), fmt.Sprintf("flow-%d", next%flows), benchDecodeOnly)
				next++
			}
			enqueue()
			dispatched := 0
			b.ReportAllocs()
			for b.Loop() {
				if r.p.dispatchCycle(ctx) {
					dispatched++
					b.StopTimer()
					enqueue()
					b.StartTimer()
				}
			}
			b.ReportMetric(float64(dispatched)/float64(b.N), "dispatches/op")
		})
	}
}

// BenchmarkDispatchCycleIdentityChurn measures enqueuing and dispatching a decode-only request under a fairness ID
// never seen before, with nothing saturated: the ordinary path, which a build with stage demand indexes and unlinks
// the request on, over a registry that keeps gaining one-shot flows.
func BenchmarkDispatchCycleIdentityChurn(b *testing.B) {
	r := newBenchStageRig(b, 0.2, 0.2)
	ctx := b.Context()
	next := 0
	dispatched := 0
	b.ReportAllocs()
	for b.Loop() {
		r.add(b, fmt.Sprintf("do-%d", next), fmt.Sprintf("one-shot-%d", next), benchDecodeOnly)
		next++
		if r.p.dispatchCycle(ctx) {
			dispatched++
		}
	}
	b.ReportMetric(float64(dispatched)/float64(b.N), "dispatches/op")
}

// BenchmarkDispatchCycleCancelledBuildup measures a cycle while prefill alone is saturated and decode-only requests
// keep being cancelled while queued, each under its own fairness ID, behind a backlog that needs prefill: the build-up
// a build with stage demand must shed without help from new traffic.
func BenchmarkDispatchCycleCancelledBuildup(b *testing.B) {
	r := newBenchStageRig(b, 1.0, 0.5)
	r.backlog(b, 16)
	ctx := b.Context()
	next := 0
	dispatched := 0
	b.ReportAllocs()
	for b.Loop() {
		item := r.add(b, fmt.Sprintf("do-%d", next), fmt.Sprintf("one-shot-%d", next), benchDecodeOnly)
		next++
		item.Finalize(context.Canceled)
		if r.p.dispatchCycle(ctx) {
			dispatched++
		}
	}
	b.ReportMetric(float64(dispatched)/float64(b.N), "dispatches/op")
}
