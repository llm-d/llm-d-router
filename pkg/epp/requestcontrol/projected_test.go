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
	"fmt"
	"strconv"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/go-logr/logr"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts/mocks"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/controller"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/registry"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	dl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkfc "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/bandselection"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/fairness/roundrobin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/ordering/fcfs"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/saturationdetector/composite"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/saturationdetector/concurrency"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/usagelimits/priorityholdback"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/inflightload"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/prefixcacheaffinity"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/picker/maxscore"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/profilehandler/single"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/tokenload"
	"github.com/llm-d/llm-d-router/pkg/epp/handlers"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling"
)

const coldTokens = 627000

type blockedPrefix struct {
	gate    chan struct{}
	started atomic.Int32
	stale   atomic.Bool
}

func (*blockedPrefix) TypedName() plugin.TypedName {
	return plugin.TypedName{Type: "precise-prefix-cache-producer", Name: "prefix"}
}

func (*blockedPrefix) Produces() map[plugin.DataKey]any {
	return map[plugin.DataKey]any{prefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName("prefix"): prefix.PrefixCacheMatchInfo{}}
}

func (p *blockedPrefix) Produce(ctx context.Context, r *fwksched.InferenceRequest, eps []fwksched.Endpoint) error {
	p.started.Add(1)
	select {
	case <-p.gate:
	case <-ctx.Done():
		return ctx.Err()
	}
	for _, e := range eps {
		hits := 0
		if !p.stale.Load() && e.GetMetadata().ID.Name == r.Headers["warm"] {
			hits = coldTokens / 128
		}
		e.Put(prefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName("prefix"), prefix.NewPrefixCacheMatchInfo(hits, coldTokens/128, 128).WithCachedBlockCount(hits))
	}
	return nil
}

type projectedHarness struct {
	d      *Director
	reg    *registry.FlowRegistry
	prefix *blockedPrefix
	load   *inflightload.InFlightLoadProducer
	pool   []dl.Endpoint
	ids    []uint32
	ttl    string
}

func newProjectedHarness(ctx context.Context, t *testing.T) *projectedHarness {
	t.Helper()
	return newAdmissionHarness(ctx, t, `"projectedAdmission":true,`, "")
}

func newAdmissionHarness(ctx context.Context, t *testing.T, options, affinityOptions string) *projectedHarness {
	t.Helper()
	h := &projectedHarness{prefix: &blockedPrefix{gate: make(chan struct{})}, ids: make([]uint32, coldTokens)}
	handle := plugin.NewEppHandle(ctx, nil, plugin.WithMetricsRecorder(prometheus.NewRegistry()))
	dec := func(s string) *json.Decoder { return plugin.StrictDecoder(json.RawMessage(s)) }
	build := func(p plugin.Plugin, err error) plugin.Plugin { require.NoError(t, err); return p }
	h.load = build(inflightload.InFlightLoadProducerFactory("projected-test-load", dec(`{"prefixMatchInfoProducerName":"prefix"}`), handle)).(*inflightload.InFlightLoadProducer)
	for i := range 10 {
		ep := dl.NewEndpoint(&dl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: fmt.Sprintf("e%d", i)}, Address: fmt.Sprintf("10.0.0.%d", i+1), Port: "8000"}, nil)
		require.NoError(t, h.load.Extract(ctx, dl.EndpointEvent{Type: dl.EventAddOrUpdate, Endpoint: ep}))
		h.pool = append(h.pool, ep)
	}
	guard := build(concurrency.ConcurrencyDetectorFactory("guard", dec(`{`+options+`"concurrencyMode":"hybrid","maxConcurrency":16,"maxTokenConcurrency":1000000,"headroom":0.25,"inFlightLoadProducerName":"projected-test-load"}`), handle))
	handle.AddPlugin("guard", guard)
	saturation := build(composite.MaxSaturationDetectorFactory("saturation", dec(`{"detectors":["guard"]}`), handle))
	affinity := build(prefixcacheaffinity.Factory("aff", dec(`{`+affinityOptions+`"prefixMatchInfoProducerName":"prefix","affinityThreshold":0.5,"explorationProbability":0,"maxTTFTPenaltyMs":4460,"peakPrefillThroughput":71700,"inFlightLoadProducerName":"projected-test-load"}`), handle))
	scorer := build(tokenload.TokenLoadScorerFactory("load", dec(`{"inFlightLoadProducerName":"projected-test-load"}`), handle))
	picker := build(maxscore.MaxScorePickerFactory("pick", nil, handle))
	profile := scheduling.NewSchedulerProfile().WithName("default")
	require.NoError(t, profile.AddPlugins(guard, affinity, scheduling.NewWeightedScorer(scorer.(fwksched.Scorer), 1), picker))
	scheduler := scheduling.NewSchedulerWithConfig(scheduling.NewSchedulerConfig(single.NewSingleProfileHandler(), map[string]fwksched.SchedulerProfile{"default": profile}))
	defaults := registry.PriorityBandPolicyDefaults{OrderingPolicy: build(fcfs.FCFSOrderingPolicyFactory("order", nil, handle)).(fwkfc.OrderingPolicy), FairnessPolicy: build(roundrobin.RoundRobinFairnessPolicyFactory("fair", nil, handle)).(fwkfc.FairnessPolicy)}
	opts := make([]registry.ConfigOption, 0, 4)
	for _, priority := range []int{0, 40, 60, 80} {
		band, err := registry.NewPriorityBandConfig(priority, defaults)
		require.NoError(t, err)
		opts = append(opts, registry.WithPriorityBand(band))
	}
	regCfg, err := registry.NewConfig(defaults, opts...)
	require.NoError(t, err)
	h.reg = registry.NewFlowRegistry(regCfg, logr.Discard())
	go h.reg.RunMaintenanceLoop(ctx)
	pool := &mocks.MockEndpointCandidates{Candidates: h.pool}
	hold := build(priorityholdback.PolicyFactory("hold", dec(`{"domain":"explicit","ceilings":{"0":0.55,"40":0.55,"60":0.9375,"80":1.0}}`), handle))
	c := controller.NewFlowController(ctx, "pool", &controller.Config{DefaultRequestTTL: time.Minute, NoEndpointRequestTTL: time.Minute, ExpiryCleanupInterval: 10 * time.Millisecond, EnqueueChannelBufferSize: 100}, controller.Deps{Registry: h.reg, SaturationDetector: saturation.(fwkfc.SaturationDetector), EndpointCandidates: pool, UsageLimitPolicy: hold.(fwkfc.UsageLimitPolicy), BandSelectionPolicy: bandselection.DefaultPolicy()})
	cfg := NewConfig()
	cfg.AddPlugins(guard, h.prefix, h.load)
	h.d = NewDirectorWithConfig(&mockDatastore{}, scheduler, NewFlowControlAdmissionController(c, "pool", pool), pool, cfg, "pool")
	return h
}

type admissionResult struct {
	req *handlers.RequestContext
	err error
}

func (h *projectedHarness) submit(ctx context.Context, priority int32, tenant, id, warm string, out chan<- admissionResult) {
	d := NewDirectorWithConfig(h.d.datastore, h.d.scheduler, h.d.admissionController, h.d.endpointCandidates, &h.d.requestControlPlugins, h.d.poolName)
	d.defaultPriority = priority
	r := newSeamRequestContext(id)
	r.Request.ID = id
	r.Request.Headers = map[string]string{metadata.FlowFairnessIDKey: tenant, "warm": warm}
	if h.ttl != "" {
		r.Request.Headers[metadata.InferenceTTLHeaderKey] = h.ttl
	}
	body := &fwkrequest.InferenceRequestBody{Model: "test", TokenizedRequest: fwkrequest.NewTokenizedRequest([][]uint32{h.ids})}
	go func() { req, err := d.HandleRequest(ctx, r, body); out <- admissionResult{req, err} }()
}

func (h *projectedHarness) tokens() int64 {
	var n int64
	for _, e := range h.pool {
		n += h.load.GetTokens(e.GetMetadata().ID.String())
	}
	return n
}

func advanceQueue() { synctest.Wait(); <-time.After(120 * time.Millisecond); synctest.Wait() }

func TestProjectedBurst(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		h := newProjectedHarness(ctx, t)
		out := make(chan admissionResult, 39)
		for i := range cap(out) {
			h.submit(ctx, 40, "z", strconv.Itoa(i), "", out)
		}
		advanceQueue()
		require.EqualValues(t, 39, h.reg.Stats().Global.Len)
		t.Logf("blocked producers=%d queued=%d", h.prefix.started.Load(), h.reg.Stats().Global.Len)
		close(h.prefix.gate)
		advanceQueue()
		t.Logf("P40 released=%d queued=%d tracked=%d", len(out), h.reg.Stats().Global.Len, h.tokens())
		require.Equal(t, int64(8*coldTokens), h.tokens())
		require.Len(t, out, 8)
		high := make(chan admissionResult, 1)
		h.submit(ctx, 60, "b", "urgent", "", high)
		advanceQueue()
		require.Len(t, high, 1)
		require.NoError(t, (<-high).err)
		t.Logf("P60 released with P40 backlog=%d total=%d", h.reg.Stats().Global.Len, h.tokens())
		require.Equal(t, int64(9*coldTokens), h.tokens())
	})
}

func TestProjectedDefaultOff(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		h := newAdmissionHarness(ctx, t, "", "")
		out := make(chan admissionResult, 39)
		for i := range cap(out) {
			h.submit(ctx, 40, "z", strconv.Itoa(i), "", out)
		}
		advanceQueue()
		require.EqualValues(t, 39, h.prefix.started.Load())
		require.Zero(t, h.reg.Stats().Global.Len)
		close(h.prefix.gate)
		advanceQueue()
		require.EqualValues(t, 39*coldTokens, h.tokens())
	})
}

func TestProjectedWarmAndCold(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		h := newProjectedHarness(ctx, t)
		close(h.prefix.gate)
		out := make(chan admissionResult, 10)
		for i := range 9 {
			h.submit(ctx, 40, "z", strconv.Itoa(i), "", out)
		}
		advanceQueue()
		require.Len(t, out, 8)
		first := <-out
		require.NoError(t, first.err)
		target := first.req.TargetPod
		warm := make(chan admissionResult, 1)
		h.submit(ctx, 40, "other", "warm", target.ID.Name, warm)
		advanceQueue()
		require.Len(t, warm, 1)
		hit := <-warm
		require.NoError(t, hit.err)
		require.Equal(t, target.ID, hit.req.TargetPod.ID)
		require.EqualValues(t, 8*coldTokens+coldTokens%128, h.tokens())
		require.EqualValues(t, 2, h.load.GetRequests(target.ID.String()))
		finish := func(r admissionResult, start, end bool) {
			h.load.ResponseBody(ctx, r.req.SchedulingRequest, &fwkrh.Response{StartOfStream: start, EndOfStream: end}, r.req.TargetPod)
		}
		finish(hit, true, false)
		require.EqualValues(t, 8*coldTokens, h.tokens())
		require.EqualValues(t, 2, h.load.GetRequests(target.ID.String()))
		finish(hit, false, true)
		require.EqualValues(t, 1, h.load.GetRequests(target.ID.String()))
		finish(first, true, true)
		advanceQueue()
		require.Zero(t, h.reg.Stats().Global.Len)
		require.Len(t, out, 8)
		require.EqualValues(t, 8*coldTokens, h.tokens())
	})
}

func TestProjectedPrepareInParallel(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		h := newProjectedHarness(ctx, t)
		out := make(chan admissionResult, 8)
		for i := range cap(out) {
			h.submit(ctx, 60, "tenant", strconv.Itoa(i), "e0", out)
			synctest.Wait()
			<-time.After(time.Microsecond)
		}
		<-time.After(200 * time.Millisecond)
		synctest.Wait()
		require.EqualValues(t, 8, h.prefix.started.Load())
		require.Len(t, out, 0)
		close(h.prefix.gate)
		<-time.After(40 * time.Millisecond)
		synctest.Wait()
		require.Len(t, out, 8)
		for i := range cap(out) {
			r := <-out
			require.NoError(t, r.err)
			require.Equal(t, strconv.Itoa(i), r.req.Request.ID)
		}
	})
}

func TestProjectedBlockedFlowDoesNotStallPeers(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		h := newAdmissionHarness(ctx, t, `"projectedAdmission":true,`, `"ttftEstimate":"backlog",`)
		close(h.prefix.gate)
		out := make(chan admissionResult, 9)
		for i := range cap(out) {
			h.submit(ctx, 40, "z", strconv.Itoa(i), "", out)
		}
		advanceQueue()
		require.Len(t, out, 8)
		first := <-out
		second := <-out
		<-time.After(930 * time.Millisecond)
		synctest.Wait()
		warm := make(chan admissionResult, 1)
		h.submit(ctx, 40, "w", "warm", second.req.TargetPod.ID.Name, warm)
		<-time.After(20 * time.Millisecond)
		synctest.Wait()
		require.Len(t, warm, 1)
		hit := <-warm
		require.NoError(t, hit.err)
		require.Equal(t, second.req.TargetPod.ID, hit.req.TargetPod.ID)
		require.Len(t, out, 6)
		require.EqualValues(t, 8*coldTokens+coldTokens%128, h.tokens())
		high := make(chan admissionResult, 1)
		h.submit(ctx, 60, "b", "urgent", second.req.TargetPod.ID.Name, high)
		<-time.After(20 * time.Millisecond)
		synctest.Wait()
		require.Len(t, high, 1)
		urgent := <-high
		require.NoError(t, urgent.err)
		require.NotEqual(t, second.req.TargetPod.ID, urgent.req.TargetPod.ID)
		require.EqualValues(t, 9*coldTokens+coldTokens%128, h.tokens())
		h.load.ResponseBody(ctx, urgent.req.SchedulingRequest, &fwkrh.Response{EndOfStream: true}, urgent.req.TargetPod)
		h.load.ResponseBody(ctx, first.req.SchedulingRequest, &fwkrh.Response{EndOfStream: true}, first.req.TargetPod)
		<-time.After(50 * time.Millisecond)
		synctest.Wait()
		require.Len(t, out, 7)
		require.EqualValues(t, 8*coldTokens+coldTokens%128, h.tokens())
	})
}

func TestProjectedMissAfterWait(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		h := newProjectedHarness(ctx, t)
		close(h.prefix.gate)
		out := make(chan admissionResult, 9)
		for i := range cap(out) {
			h.submit(ctx, 60, "b", strconv.Itoa(i), "", out)
		}
		advanceQueue()
		require.Len(t, out, 9)
		first := <-out
		second := <-out
		warm := make(chan admissionResult, 1)
		h.submit(ctx, 40, "z", "wait", second.req.TargetPod.ID.Name, warm)
		advanceQueue()
		require.Len(t, warm, 0)
		h.prefix.stale.Store(true)
		<-time.After(300 * time.Millisecond)
		h.load.ResponseBody(ctx, first.req.SchedulingRequest, &fwkrh.Response{EndOfStream: true}, first.req.TargetPod)
		advanceQueue()
		require.Len(t, warm, 0)
		h.load.ResponseBody(ctx, second.req.SchedulingRequest, &fwkrh.Response{EndOfStream: true}, second.req.TargetPod)
		advanceQueue()
		require.Len(t, warm, 1)
		require.NoError(t, (<-warm).err)
		require.EqualValues(t, 8*coldTokens, h.tokens())
	})
}

func TestProjectedNoEndpointFits(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		h := newProjectedHarness(ctx, t)
		close(h.prefix.gate)
		out := make(chan admissionResult, 30)
		for i := range 9 {
			h.submit(ctx, 60, "b", strconv.Itoa(i), "", out)
		}
		advanceQueue()
		require.Len(t, out, 9)
		var idle string
		for _, ep := range h.pool {
			if h.load.GetRequests(ep.GetMetadata().ID.String()) == 0 {
				idle = ep.GetMetadata().ID.Name
			}
		}
		require.NotEmpty(t, idle)
		for i := range 21 {
			h.submit(ctx, 60, "other", fmt.Sprint("hit", i), idle, out)
		}
		advanceQueue()
		require.Len(t, out, 29)
		require.EqualValues(t, 20, h.load.GetRequests("default/"+idle))
		require.EqualValues(t, 1, h.reg.Stats().Global.Len)
		require.EqualValues(t, 9*coldTokens+20*(coldTokens%128), h.tokens())
		first := <-out
		require.NoError(t, first.err)
		h.load.ResponseBody(ctx, first.req.SchedulingRequest, &fwkrh.Response{EndOfStream: true}, first.req.TargetPod)
		advanceQueue()
		require.Len(t, out, 29)
		for range 29 {
			require.NoError(t, (<-out).err)
		}
		require.EqualValues(t, 20, h.load.GetRequests("default/"+idle))
		require.EqualValues(t, 9*coldTokens+20*(coldTokens%128), h.tokens())
	})
}

func TestProjectedPriorityCeiling(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		h := newProjectedHarness(ctx, t)
		h.ids = make([]uint32, 940000)
		close(h.prefix.gate)
		out := make(chan admissionResult, 11)
		for i := range 10 {
			h.submit(ctx, 60, "b", strconv.Itoa(i), "", out)
		}
		advanceQueue()
		require.Len(t, out, 9)
		require.EqualValues(t, 9*len(h.ids), h.tokens())
		h.submit(ctx, 80, "a", "top", "", out)
		advanceQueue()
		require.Len(t, out, 10)
		require.EqualValues(t, 10*len(h.ids), h.tokens())
	})
}

func TestProjectedCancelPreparation(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		h := newProjectedHarness(ctx, t)
		req, abort := context.WithCancel(ctx)
		defer abort()
		out := make(chan admissionResult, 1)
		h.submit(req, 40, "b", "cancel", "", out)
		advanceQueue()
		require.EqualValues(t, 1, h.prefix.started.Load())
		abort()
		advanceQueue()
		require.Len(t, out, 1)
		require.Error(t, (<-out).err)
		require.Zero(t, h.reg.Stats().Global.Len)
		require.Zero(t, h.tokens())
	})
}

func TestProjectedInvalidPreparation(t *testing.T) {
	for _, missing := range []bool{true, false} {
		t.Run(fmt.Sprintf("empty_%t", missing), func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				ctx, cancel := context.WithCancel(t.Context())
				defer cancel()
				h := newProjectedHarness(ctx, t)
				if missing {
					h.ids = nil
					close(h.prefix.gate)
				}
				out := make(chan admissionResult, 1)
				h.submit(ctx, 40, "b", "invalid", "", out)
				<-time.After(time.Second)
				synctest.Wait()
				require.Len(t, out, 1)
				require.Error(t, (<-out).err)
				require.Zero(t, h.tokens())
			})
		})
	}
}

func TestProjectedWaitKeepsOriginalTTL(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		h := newProjectedHarness(ctx, t)
		close(h.prefix.gate)
		out := make(chan admissionResult, 8)
		for i := range cap(out) {
			h.submit(ctx, 40, "tenant", strconv.Itoa(i), "", out)
		}
		advanceQueue()
		require.Len(t, out, 8)
		h.ttl = "300ms"
		blocked := make(chan admissionResult, 1)
		h.submit(ctx, 40, "tenant", "waiting", "", blocked)
		advanceQueue()
		require.Empty(t, blocked)
		calls := h.prefix.started.Load()
		advanceQueue()
		require.Equal(t, calls, h.prefix.started.Load())
		require.Empty(t, blocked)
		advanceQueue()
		require.Len(t, blocked, 1)
		requireDropped(t, (<-blocked).err, errcommon.ResourceExhausted, errcommon.RequestDroppedReasonTTLExpired)
		require.Zero(t, h.reg.Stats().Global.Len)
		require.EqualValues(t, 8*coldTokens, h.tokens())
	})
}

// Hold placement after the picker has selected a target, before the load producer charges it.
func TestProjectedConcurrentPlacements(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		h := newProjectedHarness(ctx, t)
		close(h.prefix.gate)
		started := make(chan string, 4)
		gate := make(chan struct{})
		defer close(gate)
		out := make(chan admissionResult, 10)
		for i := range 6 {
			h.submit(ctx, 40, "tenant", strconv.Itoa(i), "", out)
		}
		advanceQueue()
		require.Len(t, out, 6)
		first := <-out
		require.NoError(t, first.err)
		h.d.requestControlPlugins.WithPreRequestPlugins(&mockPreRequestPlugin{name: "pause", modifyFn: func(r *fwksched.InferenceRequest) {
			started <- r.RequestID
			select {
			case <-gate:
			case <-ctx.Done():
			}
		}}, h.load)
		for i := range 3 {
			h.submit(ctx, 40, "tenant", fmt.Sprintf("pending-%d", i), "", out)
		}
		advanceQueue()
		require.Len(t, started, 2)
		require.EqualValues(t, 1, h.reg.Stats().Global.Len)
		require.EqualValues(t, 6*coldTokens, h.tokens())
		// A warm request still fits on an occupied endpoint.
		h.submit(ctx, 40, "other", "hit", first.req.TargetPod.ID.Name, out)
		advanceQueue()
		require.Len(t, started, 3)
		for range 3 {
			gate <- struct{}{}
		}
		advanceQueue()
		require.EqualValues(t, 8*coldTokens+coldTokens%128, h.tokens())
		require.EqualValues(t, 1, h.reg.Stats().Global.Len)
		h.load.ResponseBody(ctx, first.req.SchedulingRequest, &fwkrh.Response{EndOfStream: true}, first.req.TargetPod)
		advanceQueue()
		require.Len(t, started, 4)
		gate <- struct{}{}
		advanceQueue()
		require.Zero(t, h.reg.Stats().Global.Len)
		require.EqualValues(t, 8*coldTokens+coldTokens%128, h.tokens())
	})
}

func TestProjectedPendingPicker(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		h := newProjectedHarness(ctx, t)
		close(h.prefix.gate)
		out := make(chan admissionResult, 10)
		for i := range 7 {
			h.submit(ctx, 40, "tenant", strconv.Itoa(i), "", out)
		}
		advanceQueue()
		require.Len(t, out, 7)
		// 1,111,000 tokens remain below the ceiling. Two requests fit even if
		// they choose the same idle endpoint. A third would exceed the pool budget.
		h.ids = h.ids[:400000]
		gate := make(chan struct{})
		started := make(chan string, 3)
		h.d.requestControlPlugins.WithAdmissionPlugins(&declaringPlugin{name: "pause", visit: func(r *fwksched.InferenceRequest, _ []fwksched.Endpoint) {
			started <- r.RequestID
			select {
			case <-gate:
			case <-ctx.Done():
			}
		}})
		for i := range 3 {
			h.submit(ctx, 40, "tenant", fmt.Sprintf("pending-%d", i), "", out)
		}
		advanceQueue()
		require.Len(t, started, 2)
		require.EqualValues(t, 1, h.reg.Stats().Global.Len)
		close(gate)
		advanceQueue()
		require.Len(t, out, 9)
		require.EqualValues(t, 7*coldTokens+800000, h.tokens())
	})
}
