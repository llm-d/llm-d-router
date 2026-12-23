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
	"context"
	"fmt"
	"math"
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
		require.InDelta(t, prefill, outer.Saturation(flowcontrol.WithSaturationStage(t.Context(), flowcontrol.SaturationStagePrefill), pods), 1e-9)
		require.InDelta(t, decode, outer.Saturation(flowcontrol.WithSaturationStage(t.Context(), flowcontrol.SaturationStageDecode), pods), 1e-9)
	}

	require.NoError(t, outer.SetRunAheadLimit(flowcontrol.SaturationStageDecode, 4))
	require.True(t, d.ReserveDispatch("r1"))
	requireSaturation(1.0/4, 1.0/8)
	outer.WithLoadTransition(func() {
		require.True(t, outer.AcquireHold("r1", flowcontrol.SaturationStageDecode))
		require.False(t, outer.AcquireHold("r1", flowcontrol.SaturationStageDecode))
		require.True(t, outer.ReleaseDispatch("r1"))
	})
	requireSaturation(0, 1.0/8)
	require.True(t, outer.ReleaseHold("r1", flowcontrol.SaturationStageDecode))
	require.False(t, outer.ReleaseHold("r1", flowcontrol.SaturationStageDecode))
	requireSaturation(0, 0)
}

func TestSaturationWithoutStageHoldsLeavesTheGauge(t *testing.T) {
	metrics.Register()
	handle := newHandle(t)
	addConcurrencyDetector(t, handle, "held-decode", `{"maxConcurrency":4}`)
	d := newComposite(t, handle, "max", `{"detectors":["held-decode"]}`)
	decode := flowcontrol.WithSaturationStage(t.Context(), flowcontrol.SaturationStageDecode)
	pods := []datalayer.Endpoint{newPod("a")}
	require.True(t, d.AcquireHold("r1", flowcontrol.SaturationStageDecode))
	require.InDelta(t, 1.0/4, d.Saturation(decode, pods), 1e-9)
	require.Zero(t, d.Saturation(flowcontrol.WithoutStageHolds(decode), pods))
	require.InDelta(t, 1.0/4, gatherDetectorGauge(t, "held-decode"), 1e-9, "the gauge shows what gates new requests")
}

func TestSetRunAheadLimitNeedsADetectorThatCountsHolds(t *testing.T) {
	handle := newHandle(t)
	addConcurrencyDetector(t, handle, "requests", `{"maxConcurrency":4}`)
	addConcurrencyDetector(t, handle, "tokens", `{"concurrencyMode":"tokens"}`)
	queue, err := utilization.UtilizationDetectorFactory("queue", nil, handle)
	require.NoError(t, err)
	handle.AddPlugin("queue", queue)

	require.NoError(t, newComposite(t, handle, "one-of-three", `{"detectors":["queue","tokens","requests"]}`).
		SetRunAheadLimit(flowcontrol.SaturationStageDecode, 2))
	for name, params := range map[string]string{
		"metrics_only":       `{"detectors":["queue"]}`,
		"tokens_mode":        `{"detectors":["queue","tokens"]}`,
		"other_stage_counts": `{"detectors":["queue","requests"],"stages":{"requests":["prefill"]}}`,
	} {
		t.Run(name, func(t *testing.T) {
			require.Error(t, newComposite(t, handle, name, params).SetRunAheadLimit(flowcontrol.SaturationStageDecode, 0))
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
			ctx := flowcontrol.WithSaturationStage(t.Context(), flowcontrol.SaturationStageDecode)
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
						tracker.AcquireHold(id, flowcontrol.SaturationStageDecode)
					} else {
						tracker.ReleaseHold(id, flowcontrol.SaturationStageDecode)
					}
					tracker.ReleaseDispatch(id)
				})
				tracker.WithLoadTransition(func() {
					end(call)
					tracker.AcquireHold(id, flowcontrol.SaturationStageDecode)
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
				require.True(t, tracker.ReleaseHold(fmt.Sprintf("%s-%d", name, i), flowcontrol.SaturationStageDecode))
			}
			require.Zero(t, sd.Saturation(ctx, decodePods))
		})
	}
}

func TestStageHolds_StageChildDetectors(t *testing.T) {
	h := newHandle(t)
	p := addConcurrencyDetector(t, h, "p", `{"maxConcurrency":1}`)
	d := addConcurrencyDetector(t, h, "d", `{"maxConcurrency":1}`)
	all := addConcurrencyDetector(t, h, "both", `{"maxConcurrency":1}`)
	c := newComposite(t, h, "outer", `{"detectors":["p","both","d"],"stages":{"p":["prefill"],"d":["decode"]}}`)
	for _, tc := range []struct {
		stage string
		want  []fwkplugin.Plugin
	}{{flowcontrol.SaturationStagePrefill, []fwkplugin.Plugin{p, all}}, {flowcontrol.SaturationStageDecode, []fwkplugin.Plugin{all, d}}, {"", []fwkplugin.Plugin{p, all, d}}} {
		got := c.StageChildDetectors(tc.stage)
		require.Len(t, got, len(tc.want))
		for i, child := range tc.want {
			require.Same(t, child, got[i])
		}
	}
}

func gatherDetectorGauge(t *testing.T, detectorName string) float64 {
	t.Helper()
	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	for _, family := range families {
		if family.GetName() != "llm_d_epp_flow_control_detector_saturation" {
			continue
		}
		for _, m := range family.GetMetric() {
			if slices.ContainsFunc(m.GetLabel(), func(l *dto.LabelPair) bool { return l.GetValue() == detectorName }) {
				return m.GetGauge().GetValue()
			}
		}
	}
	return -1
}

// TestWithoutStageHolds_ConcurrentLoadTransition verifies ahead -> decoding transitions under
// simultaneous normal and WithoutStageHolds readers for both concurrency and composite detectors.
func TestWithoutStageHolds_ConcurrentLoadTransition(t *testing.T) {
	metrics.Register()
	const capacity, limit, requests = 8, 2, 8
	handle := newHandle(t)
	p, err := inflightload.InFlightLoadProducerFactory("inflight-load-producer", nil, handle)
	require.NoError(t, err)
	producer := p.(*inflightload.InFlightLoadProducer)
	decodePod := newPod("decode")
	require.NoError(t, producer.Extract(t.Context(), datalayer.EndpointEvent{Endpoint: decodePod, Type: datalayer.EventAddOrUpdate}))
	decodePods := []datalayer.Endpoint{decodePod}
	startDecode := func(ctx context.Context, id string) *fwksched.InferenceRequest {
		call := &fwksched.InferenceRequest{RequestID: id, SchedulingResult: &fwksched.SchedulingResult{
			PrimaryProfileName: "decode",
			ProfileResults: map[string]*fwksched.ProfileRunResult{"decode": {TargetEndpoints: []fwksched.Endpoint{
				fwksched.NewEndpoint(decodePod.GetMetadata(), nil, decodePod.GetAttributes())}}},
		}}
		if err := producer.PreRequest(ctx, call, call.SchedulingResult); err != nil {
			t.Error(err)
		}
		return call
	}
	endDecode := func(ctx context.Context, call *fwksched.InferenceRequest) {
		producer.ResponseBody(ctx, call, &fwkrh.Response{EndOfStream: true}, nil)
	}

	const childName = "transition-held-decode"
	plain := addConcurrencyDetector(t, handle, childName, fmt.Sprintf(`{"maxConcurrency":%d}`, capacity)).(flowcontrol.StageHoldTracker)
	comp := newComposite(t, handle, "transition-max", fmt.Sprintf(`{"detectors":[%q]}`, childName))
	require.NoError(t, comp.SetRunAheadLimit(flowcontrol.SaturationStageDecode, limit))

	for _, tc := range []struct {
		name      string
		tracker   flowcontrol.StageHoldTracker
		composite bool
	}{
		{name: "concurrency_detector", tracker: plain},
		{name: "max_saturation_detector", tracker: comp, composite: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			decodeCtx := flowcontrol.WithSaturationStage(t.Context(), flowcontrol.SaturationStageDecode)
			plainCtx := flowcontrol.WithoutStageHolds(decodeCtx)
			sd := tc.tracker.(flowcontrol.SaturationDetector)

			// Phase A: single-request ahead -> decoding transition is monotonic (0 -> 1/8) for
			// WithoutStageHolds and constant (1/10) for the normal reader.
			for iter := range 100 {
				id := fmt.Sprintf("%s-a-%d", tc.name, iter)
				require.True(t, tc.tracker.AcquireHold(id, flowcontrol.SaturationStageDecode))
				require.InDelta(t, 1.0/10, sd.Saturation(decodeCtx, decodePods), 1e-9)
				require.Zero(t, sd.Saturation(plainCtx, decodePods))
				if tc.composite {
					require.InDelta(t, 1.0/10, gatherDetectorGauge(t, childName), 1e-9)
				}

				done := make(chan struct{})
				var readers sync.WaitGroup
				readers.Go(func() {
					for {
						if got := sd.Saturation(decodeCtx, decodePods); math.Abs(got-1.0/10) > 1e-9 {
							t.Errorf("iter %d normal saturation = %v, want %v", iter, got, 1.0/10)
							return
						}
						select {
						case <-done:
							return
						default:
						}
					}
				})
				readers.Go(func() {
					sawLoad := false
					for {
						got := sd.Saturation(plainCtx, decodePods)
						switch {
						case math.Abs(got-1.0/8) <= 1e-9:
							sawLoad = true
						case got == 0:
							if sawLoad {
								t.Errorf("iter %d without-holds saturation regressed to 0 after observing load", iter)
								return
							}
						default:
							t.Errorf("iter %d without-holds saturation = %v, want 0 or %v", iter, got, 1.0/8)
							return
						}
						select {
						case <-done:
							return
						default:
						}
					}
				})

				var call *fwksched.InferenceRequest
				tc.tracker.WithLoadTransition(func() {
					call = startDecode(decodeCtx, id)
					if !tc.tracker.ReleaseHold(id, flowcontrol.SaturationStageDecode) {
						t.Errorf("iter %d expected hold release", iter)
					}
				})
				close(done)
				readers.Wait()

				require.InDelta(t, 1.0/10, sd.Saturation(decodeCtx, decodePods), 1e-9)
				require.InDelta(t, 1.0/8, sd.Saturation(plainCtx, decodePods), 1e-9)
				if tc.composite {
					require.InDelta(t, 1.0/10, gatherDetectorGauge(t, childName), 1e-9)
				}
				tc.tracker.WithLoadTransition(func() { endDecode(decodeCtx, call) })
				require.Zero(t, sd.Saturation(decodeCtx, decodePods))
				require.Zero(t, sd.Saturation(plainCtx, decodePods))
			}

			// Phase B: 8 held requests transitioning concurrently keep normal saturation at 8/10
			// and WithoutStageHolds at exact k/8 while preserving the composite gauge.
			for i := range requests {
				require.True(t, tc.tracker.AcquireHold(fmt.Sprintf("%s-b-%d", tc.name, i), flowcontrol.SaturationStageDecode))
			}
			require.InDelta(t, 0.8, sd.Saturation(decodeCtx, decodePods), 1e-9)
			require.Zero(t, sd.Saturation(plainCtx, decodePods))
			if tc.composite {
				require.InDelta(t, 0.8, gatherDetectorGauge(t, childName), 1e-9)
			}

			done := make(chan struct{})
			var movers, readers sync.WaitGroup
			for i := range requests {
				id := fmt.Sprintf("%s-b-%d", tc.name, i)
				movers.Go(func() {
					for range 50 {
						var call *fwksched.InferenceRequest
						tc.tracker.WithLoadTransition(func() {
							call = startDecode(decodeCtx, id)
							tc.tracker.ReleaseHold(id, flowcontrol.SaturationStageDecode)
						})
						tc.tracker.WithLoadTransition(func() {
							endDecode(decodeCtx, call)
							tc.tracker.AcquireHold(id, flowcontrol.SaturationStageDecode)
						})
					}
				})
			}
			readers.Go(func() {
				for {
					if got := sd.Saturation(decodeCtx, decodePods); math.Abs(got-0.8) > 1e-9 {
						t.Errorf("concurrent normal saturation = %v, want 0.8", got)
						return
					}
					select {
					case <-done:
						return
					default:
					}
				}
			})
			readers.Go(func() {
				for {
					got := sd.Saturation(plainCtx, decodePods)
					scaled := got * capacity
					if got < 0 || got > 1 || math.Abs(scaled-math.Round(scaled)) > 1e-9 {
						t.Errorf("concurrent without-holds saturation = %v, want k/%d", got, capacity)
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
			readers.Wait()
			if tc.composite {
				require.InDelta(t, 0.8, gatherDetectorGauge(t, childName), 1e-9)
			}
			for i := range requests {
				require.True(t, tc.tracker.ReleaseHold(fmt.Sprintf("%s-b-%d", tc.name, i), flowcontrol.SaturationStageDecode))
			}
			require.Zero(t, sd.Saturation(decodeCtx, decodePods))
			require.Zero(t, sd.Saturation(plainCtx, decodePods))
		})
	}
}
