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

package composite

import (
	"fmt"
	"slices"
	"sync"
	"testing"

	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/saturationdetector/concurrency"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/saturationdetector/utilization"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/inflightload"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

const (
	prefillStage = flowcontrol.SaturationStagePrefill
	decodeStage  = flowcontrol.SaturationStageDecode
)

func addConcurrencyDetector(t *testing.T, handle fwkplugin.Handle, name, params string) fwkplugin.Plugin {
	t.Helper()
	p, err := concurrency.ConcurrencyDetectorFactory(name, fwkplugin.StrictDecoder([]byte(params)), handle)
	require.NoError(t, err)
	handle.AddPlugin(name, p)
	return p
}

func newComposite(t *testing.T, handle fwkplugin.Handle, name, params string) *detector {
	t.Helper()
	p, err := MaxSaturationDetectorFactory(name, fwkplugin.StrictDecoder([]byte(params)), handle)
	require.NoError(t, err)
	handle.AddPlugin(name, p)
	return p.(*detector)
}

func newPod(name string) datalayer.Endpoint {
	return datalayer.NewEndpoint(&datalayer.EndpointMetadata{ID: types.NamespacedName{Name: name, Namespace: "ns"}}, nil)
}

func TestStageHoldsReachChildrenInScope(t *testing.T) {
	handle := newHandle(t)
	addConcurrencyDetector(t, handle, "prefill-load", `{"maxConcurrency":4}`)
	addConcurrencyDetector(t, handle, "decode-load", `{"maxConcurrency":4}`)
	d := newComposite(t, handle, "split",
		`{"detectors":["prefill-load","decode-load"],"stages":{"prefill-load":["prefill"],"decode-load":["decode"]}}`)
	// A child that two nested composites share gets each hold once.
	outer := newComposite(t, handle, "outer", `{"detectors":["split","decode-load"],"stages":{"decode-load":["decode"]}}`)

	pods := []datalayer.Endpoint{newPod("a")}
	requireSaturation := func(prefill, decode float64) {
		t.Helper()
		require.InDelta(t, prefill, outer.Saturation(flowcontrol.WithSaturationStage(t.Context(), prefillStage), pods), 1e-9)
		require.InDelta(t, decode, outer.Saturation(flowcontrol.WithSaturationStage(t.Context(), decodeStage), pods), 1e-9)
	}

	require.NoError(t, outer.SetRunAheadLimit(decodeStage, 4))
	require.True(t, d.ReserveDispatch("r1"))
	requireSaturation(1.0/4, 1.0/8)
	outer.WithLoadTransition(func() {
		require.True(t, outer.AcquireHold("r1", decodeStage))
		require.False(t, outer.AcquireHold("r1", decodeStage))
		require.True(t, outer.ReleaseDispatch("r1"))
	})
	requireSaturation(0, 1.0/8)
	require.True(t, outer.ReleaseHold("r1", decodeStage))
	require.False(t, outer.ReleaseHold("r1", decodeStage))
	requireSaturation(0, 0)
}

func TestSaturationWithoutStageHoldsLeavesTheGauge(t *testing.T) {
	metrics.Register()
	handle := newHandle(t)
	addConcurrencyDetector(t, handle, "held-decode", `{"maxConcurrency":4}`)
	d := newComposite(t, handle, "max", `{"detectors":["held-decode"]}`)
	gauge := func() float64 {
		t.Helper()
		families, err := ctrlmetrics.Registry.Gather()
		require.NoError(t, err)
		for _, family := range families {
			if family.GetName() != "llm_d_epp_flow_control_detector_saturation" {
				continue
			}
			for _, m := range family.GetMetric() {
				if slices.ContainsFunc(m.GetLabel(), func(l *dto.LabelPair) bool { return l.GetValue() == "held-decode" }) {
					return m.GetGauge().GetValue()
				}
			}
		}
		return -1
	}

	decode := flowcontrol.WithSaturationStage(t.Context(), decodeStage)
	pods := []datalayer.Endpoint{newPod("a")}
	require.True(t, d.AcquireHold("r1", decodeStage))
	require.InDelta(t, 1.0/4, d.Saturation(decode, pods), 1e-9)
	require.Zero(t, d.Saturation(flowcontrol.WithoutStageHolds(decode), pods))
	require.InDelta(t, 1.0/4, gauge(), 1e-9, "the gauge shows what gates new requests")
}

func TestSetRunAheadLimitNeedsADetectorThatCountsHolds(t *testing.T) {
	handle := newHandle(t)
	addConcurrencyDetector(t, handle, "requests", `{"maxConcurrency":4}`)
	addConcurrencyDetector(t, handle, "tokens", `{"concurrencyMode":"tokens"}`)
	queue, err := utilization.UtilizationDetectorFactory("queue", nil, handle)
	require.NoError(t, err)
	handle.AddPlugin("queue", queue)

	require.NoError(t, newComposite(t, handle, "one-of-three", `{"detectors":["queue","tokens","requests"]}`).
		SetRunAheadLimit(decodeStage, 2))
	for name, params := range map[string]string{
		"metrics_only":       `{"detectors":["queue"]}`,
		"tokens_mode":        `{"detectors":["queue","tokens"]}`,
		"other_stage_counts": `{"detectors":["queue","requests"],"stages":{"requests":["prefill"]}}`,
	} {
		t.Run(name, func(t *testing.T) {
			require.Error(t, newComposite(t, handle, name, params).SetRunAheadLimit(decodeStage, 0))
		})
	}
}

// TestEachRequestCountsOnce moves requests between a dispatch reservation, a hold and endpoint load,
// while another goroutine reads the decode saturation. One pod serves both stages, so a prefill there
// is decode load as well.
func TestEachRequestCountsOnce(t *testing.T) {
	const requests, moves, capacity = 8, 300, 100
	handle := newHandle(t)
	p, err := inflightload.InFlightLoadProducerFactory("inflight-load-producer", nil, handle)
	require.NoError(t, err)
	producer := p.(*inflightload.InFlightLoadProducer)
	prefillPod, decodePod, sharedPod := newPod("prefill"), newPod("decode"), newPod("prefill-decode")
	for _, pod := range []datalayer.Endpoint{prefillPod, decodePod, sharedPod} {
		require.NoError(t, producer.Extract(t.Context(), datalayer.EndpointEvent{Endpoint: pod, Type: datalayer.EventAddOrUpdate}))
	}

	plain := addConcurrencyDetector(t, handle, "plain", fmt.Sprintf(`{"maxConcurrency":%d}`, capacity)).(flowcontrol.StageHoldTracker)
	for name, tracker := range map[string]flowcontrol.StageHoldTracker{
		"concurrency_detector":    plain,
		"max_saturation_detector": newComposite(t, handle, "max", `{"detectors":["plain"]}`),
	} {
		t.Run(name, func(t *testing.T) {
			ctx := flowcontrol.WithSaturationStage(t.Context(), decodeStage)
			sd := tracker.(flowcontrol.SaturationDetector)
			decodePods := []datalayer.Endpoint{decodePod, sharedPod}
			start := func(id string, pod datalayer.Endpoint) *fwksched.InferenceRequest {
				call := &fwksched.InferenceRequest{RequestID: id, SchedulingResult: &fwksched.SchedulingResult{
					PrimaryProfileName: "call",
					ProfileResults: map[string]*fwksched.ProfileRunResult{"call": {TargetEndpoints: []fwksched.Endpoint{
						fwksched.NewEndpoint(pod.GetMetadata(), nil, pod.GetAttributes())}}},
				}}
				if err := producer.PreRequest(ctx, call, call.SchedulingResult); err != nil {
					t.Error(err)
				}
				return call
			}
			end := func(call *fwksched.InferenceRequest) {
				producer.ResponseBody(ctx, call, &fwkrh.Response{EndOfStream: true}, nil)
			}
			// run takes a held or dispatched request through a call and back to its hold.
			run := func(id string, pod datalayer.Endpoint) {
				var call *fwksched.InferenceRequest
				tracker.WithLoadTransition(func() {
					call = start(id, pod)
					if pod == prefillPod {
						tracker.AcquireHold(id, decodeStage)
					} else {
						tracker.ReleaseHold(id, decodeStage)
					}
					tracker.ReleaseDispatch(id)
				})
				tracker.WithLoadTransition(func() {
					end(call)
					tracker.AcquireHold(id, decodeStage)
				})
			}

			var movers, reader sync.WaitGroup
			for i := range requests {
				id := fmt.Sprintf("%s-%d", name, i)
				require.True(t, tracker.ReserveDispatch(id))
				movers.Go(func() {
					for n := range moves {
						run(id, []datalayer.Endpoint{prefillPod, decodePod, sharedPod}[n%3])
					}
				})
			}
			done := make(chan struct{})
			want := float64(requests) / float64(len(decodePods)*capacity)
			reader.Go(func() {
				for {
					if got := sd.Saturation(ctx, decodePods); got != want {
						t.Errorf("decode saturation is %v, want %v", got, want)
						return
					}
					select {
					case <-done:
						return
					default:
					}
				}
			})
			movers.Wait()
			close(done)
			reader.Wait()
			for i := range requests {
				require.True(t, tracker.ReleaseHold(fmt.Sprintf("%s-%d", name, i), decodeStage))
			}
			require.Zero(t, sd.Saturation(ctx, decodePods))
		})
	}
}
