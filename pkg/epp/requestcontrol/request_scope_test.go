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
	"errors"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/go-logr/logr"
	"github.com/google/uuid"
	"github.com/prometheus/client_golang/prometheus"
	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/log"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	apixv1 "github.com/llm-d/llm-d-router/apix/v1"
	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkfc "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attr "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrlatency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/latency"
	srckvevents "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/kvevents"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/saturationdetector/composite"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/saturationdetector/concurrency"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/saturationdetector/utilization"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/admitter/latencyslo"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/admitter/prefixcacheaware"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/admitter/probabilisticadmitter"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/inflightload"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/prefixmetrics"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
	"github.com/llm-d/llm-d-router/pkg/kvevents"
)

type scopeRig struct {
	s          *RequestScope
	load       atomic.Int64
	admissions int
	saturation func() float64
}

func newScopeRig(t *testing.T) *scopeRig {
	t.Helper()
	return newScopeRigWithContext(t.Context(), t)
}

func newScopeRigWithContext(pipelineCtx context.Context, t *testing.T) *scopeRig {
	t.Helper()
	p, err := concurrency.ConcurrencyDetectorFactory("test", fwkplugin.StrictDecoder([]byte(`{"maxConcurrency":1}`)), fwkplugin.NewEppHandle(t.Context(), nil))
	require.NoError(t, err)
	r := &scopeRig{s: NewRequestScope(pipelineCtx, p.(fwkfc.StageHoldTracker))}
	ep := fwkdl.NewEndpoint(nil, nil)
	ep.GetAttributes().Put(attr.InFlightLoadDataKey, &fwkdl.DynamicAttribute{Get: func() fwkdl.Cloneable { return &attr.InFlightLoad{Requests: r.load.Load()} }})
	ctx := fwkfc.WithSaturationStage(t.Context(), fwkfc.SaturationStageDecode)
	r.saturation = func() float64 { return p.(fwkfc.SaturationDetector).Saturation(ctx, []fwkdl.Endpoint{ep}) }
	return r
}

func (r *scopeRig) start(t *testing.T, id, role string, decode bool) {
	t.Helper()
	leader, cont, err := r.s.enterLeg(t.Context(), decode)
	require.NoError(t, err)
	require.Equal(t, decode && !leader, cont)
	if leader {
		r.admissions++
		require.True(t, r.s.tracker.ReserveDispatch(id))
		require.Equal(t, 1.0, r.saturation())
	}
	meta := &fwkdl.EndpointMetadata{Labels: map[string]string{bylabel.RoleLabel: role}}
	require.NoError(t, r.s.wrapPreRequestLoad(id, decode, meta, func() error {
		if _, d := bylabel.EndpointServesStages(meta); d {
			r.load.Add(1)
		}
		runtime.Gosched()
		return nil
	}))
	r.s.commitLeader()
	require.Equal(t, 1.0, r.saturation())
}

func (r *scopeRig) end(id string, charged bool, c RequestContext) {
	r.s.wrapResponseComplete(id, &c, func() {
		if charged {
			r.load.Add(-1)
		}
		runtime.Gosched()
	})
}

func (r *scopeRig) finish(t *testing.T) {
	t.Helper()
	r.start(t, "decode", bylabel.RoleDecode, true)
	r.end("decode", true, RequestContext{})
	require.Equal(t, scopeDone, r.s.state)
	require.Zero(t, r.saturation())
	require.Equal(t, 1, r.admissions)
	r.s.Close()
	r.s.Close()
	require.Equal(t, scopeReleased, r.s.state)
}

func TestRequestScope(t *testing.T) {
	t.Run("prefill_then_decode_success", func(t *testing.T) {
		r := newScopeRig(t)
		r.start(t, "p", bylabel.RolePrefill, false)
		r.end("p", false, RequestContext{})
		require.True(t, r.s.holdHeld)
		require.False(t, r.s.tracker.AcquireHold("p", fwkfc.SaturationStageDecode))
		r.finish(t)
	})
	t.Run("concurrent_saturation_observer_zero_gap_zero_double_count", func(t *testing.T) {
		for range 50 {
			r := newScopeRig(t)
			leader, _, err := r.s.enterLeg(t.Context(), false)
			require.NoError(t, err)
			require.True(t, leader)
			r.s.tracker.ReserveDispatch("p")
			stop, started := make(chan struct{}), make(chan struct{})
			samples := make(chan []float64, 1)
			go func() {
				var bad []float64
				for n := 0; ; n++ {
					if got := r.saturation(); got != 1 {
						bad = append(bad, got)
					}
					if n == 0 {
						close(started)
					}
					select {
					case <-stop:
						samples <- bad
						return
					default:
					}
				}
			}()
			<-started
			err = r.s.wrapPreRequestLoad("p", false, &fwkdl.EndpointMetadata{Labels: map[string]string{bylabel.RoleLabel: bylabel.RolePrefill}}, func() error { return nil })
			require.NoError(t, err)
			r.s.commitLeader()
			r.end("p", false, RequestContext{})
			r.start(t, "probe", bylabel.RoleDecode, true)
			r.end("probe", true, RequestContext{SchedulingRequest: &fwksched.InferenceRequest{Headers: map[string]string{routing.PreferHeader: routing.PreferIfAvailable}}})
			r.start(t, "d", bylabel.RoleDecode, true)
			close(stop)
			require.Empty(t, <-samples)
			r.end("d", true, RequestContext{})
			require.Zero(t, r.saturation())
		}
	})
	t.Run("conditional_decode_hit_early_completion", func(t *testing.T) {
		r := newScopeRig(t)
		r.finish(t)
	})
	for _, tc := range []struct {
		name   string
		status int
	}{
		{"conditional_decode_miss_204_atomic_rollback", 204}, {"conditional_decode_miss_412_unclaimed_atomic_rollback", 412},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := newScopeRig(t)
			runConditionalProbe(t, r, tc.status)
			require.Equal(t, 1.0, r.saturation())
			r.start(t, "p", bylabel.RolePrefill, false)
			r.end("p", false, RequestContext{})
			r.finish(t)
		})
	}
	t.Run("max_step_reruns_retryable_decode_failure", func(t *testing.T) {
		for _, c := range []RequestContext{{TerminationCause: fwkrh.TerminationCauseError}, {ResponseGRPCStatus: "14"}, {Response: &Response{Headers: map[string]string{reqcommon.PseudoHeaderStatus: "503"}}}} {
			r := newScopeRig(t)
			r.s.SetRerunsRemaining(1)
			r.start(t, "d", bylabel.RoleDecode, true)
			r.end("d", true, c)
			require.Equal(t, 1.0, r.saturation())
			r.s.SetRerunsRemaining(0)
			r.start(t, "p", bylabel.RolePrefill, false)
			r.end("p", false, RequestContext{})
			r.finish(t)
		}
	})
	t.Run("max_step_reruns_non_retryable_decode_failure_releases_on_close", func(t *testing.T) {
		r := newScopeRig(t)
		r.s.SetRerunsRemaining(1)
		r.start(t, "d", bylabel.RoleDecode, true)
		r.end("d", true, RequestContext{TerminationCause: fwkrh.TerminationCauseError})
		require.True(t, r.s.holdHeld)
		r.s.Close()
		require.Zero(t, r.saturation())
	})
	t.Run("parallel_encode_single_flight_admission", func(t *testing.T) {
		for _, fail := range []bool{false, true} {
			r := newScopeRig(t)
			var leaders atomic.Int32
			var wg sync.WaitGroup
			errs := make(chan error, 8)
			start := make(chan struct{})
			rejected := errors.New("rejected")
			for i := range 8 {
				wg.Go(func() {
					<-start
					leader, _, err := r.s.enterLeg(t.Context(), false)
					if leader {
						leaders.Add(1)
						if fail {
							r.s.onLegAdmissionFailed(true, false, rejected)
							err = rejected
						}
					}
					if err == nil {
						err = r.s.wrapPreRequestLoad(strconv.Itoa(i), false, &fwkdl.EndpointMetadata{Labels: map[string]string{bylabel.RoleLabel: bylabel.RoleEncode}}, func() error { return nil })
					}
					if leader && err == nil {
						r.s.commitLeader()
					}
					errs <- err
				})
			}
			close(start)
			wg.Wait()
			close(errs)
			require.EqualValues(t, 1, leaders.Load())
			for err := range errs {
				if fail {
					require.ErrorIs(t, err, rejected)
				} else {
					require.NoError(t, err)
				}
			}
			if fail {
				require.Zero(t, r.saturation())
			} else {
				require.Equal(t, 1.0, r.saturation())
			}
			r.s.Close()
		}
	})
	t.Run("detached_sglang_prefill_close_during_decode", func(t *testing.T) {
		r := newScopeRig(t)
		ctx := context.WithoutCancel(WithRequestScope(t.Context(), r.s))
		require.Same(t, r.s, ctx.Value(scopeKey{}))
		r.start(t, "p", bylabel.RolePrefill, false)
		r.start(t, "d", bylabel.RoleDecode, true)
		r.end("p", false, RequestContext{})
		require.Equal(t, scopeDecoding, r.s.state)
		require.Equal(t, 1.0, r.saturation())
		r.end("d", true, RequestContext{})
		require.Zero(t, r.saturation())
	})
	for _, tc := range []struct {
		name  string
		first bool
	}{{"mixed_role_prefill_decode_no_double_count", false}, {"mixed_role_first_leg_prefill_on_prefill_decode", true}} {
		t.Run(tc.name, func(t *testing.T) {
			for _, role := range []string{bylabel.RolePrefillDecode, bylabel.RoleEncodePrefillDecode, bylabel.RoleDecode} {
				r := newScopeRig(t)
				if !tc.first {
					r.start(t, "e", bylabel.RoleEncode, false)
					r.end("e", false, RequestContext{})
				}
				r.start(t, "p", role, false)
				require.False(t, r.s.holdHeld)
				r.end("p", true, RequestContext{})
				require.True(t, r.s.holdHeld)
				r.finish(t)
			}
		})
	}
	t.Run("prefill_worker_error_and_missing_required_endpoint", func(t *testing.T) {
		r := newScopeRig(t)
		r.start(t, "p", bylabel.RolePrefill, false)
		r.end("p", false, RequestContext{TerminationCause: fwkrh.TerminationCauseError})
		_, _, err := r.s.enterLeg(t.Context(), true)
		require.NoError(t, err)
		r.s.onLegAdmissionFailed(false, true, errors.New("missing endpoint"))
		require.Equal(t, scopeAdmittedAhead, r.s.state)
		r.s.Close()
		require.Zero(t, r.saturation())
	})
	t.Run("client_cancel_and_timeout_during_prefill_and_decode", func(t *testing.T) {
		for _, timeout := range []time.Duration{0, time.Hour} {
			r := newScopeRig(t)
			_, _, err := r.s.enterLeg(t.Context(), false)
			require.NoError(t, err)
			ctx, cancel := context.WithTimeout(t.Context(), timeout)
			cancel()
			_, _, err = r.s.enterLeg(ctx, false)
			require.ErrorIs(t, err, ctx.Err())
			r.s.onLegAdmissionFailed(true, false, err)
			r.s.Close()
			require.Zero(t, r.saturation())
		}
		checkTerminated(t, fwkrh.TerminationCauseClientDisconnect)
	})
	t.Run("eviction_during_prefill_and_during_decode", func(t *testing.T) { checkTerminated(t, fwkrh.TerminationCauseEvicted) })
	t.Run("disabled_passthrough_and_standalone_noop", func(t *testing.T) {
		require.Nil(t, t.Context().Value(scopeKey{}))
		require.False(t, fwkfc.IsAdmittedDecodeContinuation(t.Context()))
	})
}

func runConditionalProbe(t *testing.T, r *scopeRig, status int) {
	t.Helper()
	h := fwkplugin.NewEppHandle(t.Context(), nil, fwkplugin.WithMetricsRecorder(prometheus.NewRegistry()))
	cfg := NewConfig()
	for _, name := range []string{"local", "aggregate"} {
		p, err := inflightload.InFlightLoadProducerFactory(name, fwkplugin.StrictDecoder([]byte("{}")), h)
		require.NoError(t, err)
		cfg.AddPlugins(p)
	}
	if status == 204 {
		cfg.AddPlugins(&mockPreRequestPlugin{name: "gate", modifyFn: func(req *fwksched.InferenceRequest) {
			fwkrh.PutConditionalDecodeDecision(req, fwkrh.ConditionalDecodeMiss)
		}, produces: map[fwkplugin.DataKey]any{fwkrh.ConditionalDecodeHandledAttributeKey: fwkrh.ConditionalDecodeForward}})
	}
	dir := &Director{requestControlPlugins: *cfg}
	headers := map[string]string{routing.PreferHeader: routing.PreferIfAvailable}
	meta := &fwkdl.EndpointMetadata{Address: "127.0.0.1", Port: "8080"}
	meta.ID.Name = "d"
	res := &fwksched.SchedulingResult{PrimaryProfileName: "decode", ProfileResults: map[string]*fwksched.ProfileRunResult{"decode": {TargetEndpoints: []fwksched.Endpoint{fwksched.NewEndpoint(meta, nil, nil)}}}}
	leader, _, err := r.s.enterLeg(t.Context(), true)
	require.NoError(t, err)
	require.True(t, leader)
	r.admissions++
	r.s.tracker.ReserveDispatch("probe")
	c := setScope(&RequestContext{Request: &Request{ID: "probe", Headers: headers}, Response: &Response{}, SchedulingRequest: &fwksched.InferenceRequest{RequestID: "probe", Headers: headers, SchedulingResult: res}}, r.s)
	_, err = dir.prepareRequest(t.Context(), c, res)
	if status == 204 {
		require.NoError(t, err)
		require.Equal(t, status, c.AnswerStatus)
	} else {
		require.Error(t, err)
	}
	require.True(t, c.conditionalDecodeMissed())
	require.Equal(t, scopeDecoding, r.s.state)
	dir.HandleResponseBody(context.Background(), c, true)
	require.Equal(t, scopeAdmittedAhead, r.s.state)
}

func checkTerminated(t *testing.T, cause fwkrh.TerminationCause) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	if cause == fwkrh.TerminationCauseClientDisconnect {
		cancel()
	}
	for _, decode := range []bool{false, true} {
		r := newScopeRigWithContext(ctx, t)
		r.s.SetRerunsRemaining(1)
		role := bylabel.RolePrefill
		if decode {
			role = bylabel.RoleDecode
		}
		r.start(t, "leg", role, decode)
		r.end("leg", decode, RequestContext{TerminationCause: cause, ResponseStreamErrorStatus: 500})
		if decode {
			require.Equal(t, scopeDone, r.s.state)
		}
		r.s.Close()
		require.Zero(t, r.saturation())
	}
}

func TestRequestScope_StreamingMixedRoleFirstChunkZeroGap(t *testing.T) {
	checkMixedPrefillRelease(t, false)
}

func TestRequestScope_MixedRoleKVEventBeforeFirstChunk(t *testing.T) {
	checkMixedPrefillRelease(t, true)
}

func checkMixedPrefillRelease(t *testing.T, kvEvent bool) {
	t.Helper()
	r := newScopeRig(t)
	defer r.s.Close()
	h := fwkplugin.NewEppHandle(t.Context(), nil, fwkplugin.WithMetricsRecorder(prometheus.NewRegistry()))
	params := "{}"
	if kvEvent {
		sourceCfg := kvevents.DefaultConfig()
		sourceCfg.PodDiscoveryConfig.PodLabelSelector = ""
		source, err := srckvevents.New(t.Context(), "events", sourceCfg)
		require.NoError(t, err)
		h.AddPlugin("events", source)
		params = `{"kvEventsSourceRef":"events"}`
	}
	p, err := inflightload.InFlightLoadProducerFactory("inflight-load-producer", fwkplugin.StrictDecoder([]byte(params)), h)
	require.NoError(t, err)
	cfg := NewConfig()
	cfg.AddPlugins(p)
	dir := &Director{requestControlPlugins: *cfg}
	dir.SetLocalLoadReader(p.(AuthoritativeLoadReader))
	meta := &fwkdl.EndpointMetadata{Address: "127.0.0.1", Port: "8080", Labels: map[string]string{bylabel.RoleLabel: bylabel.RoleEncodePrefillDecode}}
	meta.ID.Name = "mixed"
	ep := fwkdl.NewEndpoint(meta, nil)
	reader := p.(fwkdl.LocalInFlightLoadReader)
	live := func() int64 { n, _ := reader.LocalInFlightLoad(meta.ID.String()); return n }
	ep.GetAttributes().Put(attr.InFlightLoadDataKey, &fwkdl.DynamicAttribute{Get: func() fwkdl.Cloneable { return &attr.InFlightLoad{Requests: live()} }})
	ctx := fwkfc.WithSaturationStage(t.Context(), fwkfc.SaturationStageDecode)
	saturation := func() float64 { return r.s.tracker.(fwkfc.SaturationDetector).Saturation(ctx, []fwkdl.Endpoint{ep}) }
	headers := map[string]string{reqcommon.EPPProfileHeaderKey: bylabel.RolePrefill}
	res := &fwksched.SchedulingResult{PrimaryProfileName: bylabel.RolePrefill, PrefillProfileName: bylabel.RolePrefill, ProfileResults: map[string]*fwksched.ProfileRunResult{bylabel.RolePrefill: {TargetEndpoints: []fwksched.Endpoint{fwksched.NewEndpoint(meta, nil, nil)}}}}
	leader, _, err := r.s.enterLeg(ctx, false)
	require.NoError(t, err)
	require.True(t, leader)
	require.True(t, r.s.tracker.ReserveDispatch("stream"))
	c := setScope(&RequestContext{Request: &Request{ID: "stream", Headers: headers}, Response: &Response{}, SchedulingRequest: &fwksched.InferenceRequest{RequestID: "stream", Headers: headers, SchedulingResult: res}}, r.s)
	tokens := []uint32{1, 2, 3, 4}
	c.SchedulingRequest.Body = &fwkrequest.InferenceRequestBody{TokenizedRequest: &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{TokenIDs: tokens}}}}
	_, err = dir.prepareRequest(ctx, c, res)
	require.NoError(t, err)
	require.EqualValues(t, 1, live())
	require.Equal(t, 1.0, saturation())
	if kvEvent {
		batch := kvevents.EventBatch{Events: []kvevents.GenericEvent{&kvevents.BlockStoredEvent{SessionID: &c.Request.ID, BlockSize: 4, Tokens: tokens, BlockHashes: []uint64{1}}}}
		require.NoError(t, p.(kvevents.EventConsumer).ProcessEvents(ctx, kvevents.EventSource{Endpoint: "127.0.0.1:8080"}, batch))
		require.Zero(t, live())
		require.Equal(t, 1.0, saturation())
	}
	dir.HandleResponseBody(context.Background(), c, false)
	require.EventuallyWithT(t, func(collect *assert.CollectT) { require.Zero(collect, live()) }, time.Second, time.Millisecond)
	require.Equal(t, 1.0, saturation())
	dir.HandleResponseBody(context.Background(), c, true)
	require.Equal(t, 1.0, saturation())
	r.s.Close()
	require.Zero(t, saturation())
}

func TestDeltaSecondaryKV(t *testing.T) {
	checkSecondaryKV(t, "", "")
}

func TestRequestScope_NamedDecodeProducer(t *testing.T) {
	checkSecondaryKV(t, "authoritative", "")
}

func TestRequestScope_EndpointOnlyReader(t *testing.T) {
	var _ interface{ SetLocalLoadReader(AuthoritativeLoadReader) } = (*Director)(nil)
	var endpointOnly any = struct{ fwkdl.LocalInFlightLoadReader }{}
	_, ok := endpointOnly.(AuthoritativeLoadReader)
	require.False(t, ok)
}

func TestRequestScope_SharedDecodeProducer(t *testing.T) {
	for _, tc := range []struct{ name, children string }{
		{"wide_first", `{"detectors":["wide","tight"]}`},
		{"tight_first", `{"detectors":["tight","wide"]}`},
	} {
		t.Run(tc.name, func(t *testing.T) { checkSecondaryKV(t, "authoritative", tc.children) })
	}
}

func checkSecondaryKV(t *testing.T, producerName, children string) {
	t.Helper()
	r := newScopeRig(t)
	defer r.s.Close()
	h := fwkplugin.NewEppHandle(t.Context(), nil, fwkplugin.WithMetricsRecorder(prometheus.NewRegistry()))

	sourceCfg := kvevents.DefaultConfig()
	sourceCfg.PodDiscoveryConfig.PodLabelSelector = ""
	source, err := srckvevents.New(t.Context(), "events", sourceCfg)
	require.NoError(t, err)
	h.AddPlugin("events", source)
	params := `{"kvEventsSourceRef":"events"}`
	p, err := inflightload.InFlightLoadProducerFactory("secondary", fwkplugin.StrictDecoder([]byte(params)), h)
	require.NoError(t, err)
	cfg := NewConfig()
	name := producerName
	if name == "" {
		name = inflightload.InFlightLoadProducerType
	}
	primary, err := inflightload.InFlightLoadProducerFactory(name, fwkplugin.StrictDecoder([]byte("{}")), h)
	require.NoError(t, err)
	dir := &Director{}
	if producerName != "" {
		h.AddPlugin(name, primary)
		detector, err := concurrency.ConcurrencyDetectorFactory("tight", fwkplugin.StrictDecoder([]byte(`{"maxConcurrency":1,"inFlightLoadProducerName":"authoritative"}`)), h)
		require.NoError(t, err)
		r.s.tracker = detector.(fwkfc.StageHoldTracker)
		cfg.AddPlugins(p, primary)
		if children != "" {
			h.AddPlugin("tight", detector)
			wide, err := concurrency.ConcurrencyDetectorFactory("wide", fwkplugin.StrictDecoder([]byte(`{"maxConcurrency":2,"inFlightLoadProducerName":"authoritative"}`)), h)
			require.NoError(t, err)
			h.AddPlugin("wide", wide)
			both, err := composite.MaxSaturationDetectorFactory("both", fwkplugin.StrictDecoder([]byte(children)), h)
			require.NoError(t, err)
			r.s.tracker = both.(fwkfc.StageHoldTracker)
		}
	} else {
		cfg.AddPlugins(primary, p)
	}
	dir.SetLocalLoadReader(primary.(AuthoritativeLoadReader))
	dir.requestControlPlugins = *cfg
	meta := &fwkdl.EndpointMetadata{Address: "127.0.0.1", Port: "8080", Labels: map[string]string{bylabel.RoleLabel: bylabel.RoleEncodePrefillDecode}}
	meta.ID.Name = "mixed"
	ep := fwkdl.NewEndpoint(meta, nil)
	reader := primary.(fwkdl.LocalInFlightLoadReader)
	live := func() int64 { n, _ := reader.LocalInFlightLoad(meta.ID.String()); return n }
	ep.GetAttributes().Put(attr.InFlightLoadDataKey.WithNonEmptyProducerName(producerName), &fwkdl.DynamicAttribute{Get: func() fwkdl.Cloneable { return &attr.InFlightLoad{Requests: live()} }})
	ctx := fwkfc.WithSaturationStage(t.Context(), fwkfc.SaturationStageDecode)
	saturation := func() float64 { return r.s.tracker.(fwkfc.SaturationDetector).Saturation(ctx, []fwkdl.Endpoint{ep}) }
	headers := map[string]string{reqcommon.EPPProfileHeaderKey: bylabel.RolePrefill}
	res := &fwksched.SchedulingResult{PrimaryProfileName: bylabel.RolePrefill, PrefillProfileName: bylabel.RolePrefill, ProfileResults: map[string]*fwksched.ProfileRunResult{bylabel.RolePrefill: {TargetEndpoints: []fwksched.Endpoint{fwksched.NewEndpoint(meta, nil, nil)}}}}
	leader, _, err := r.s.enterLeg(ctx, false)
	require.NoError(t, err)
	require.True(t, leader)
	require.True(t, r.s.tracker.ReserveDispatch("stream"))
	c := setScope(&RequestContext{Request: &Request{ID: "stream", Headers: headers}, Response: &Response{}, SchedulingRequest: &fwksched.InferenceRequest{RequestID: "stream", Headers: headers, SchedulingResult: res}}, r.s)
	tokens := []uint32{1, 2, 3, 4}
	c.SchedulingRequest.Body = &fwkrequest.InferenceRequestBody{TokenizedRequest: &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{TokenIDs: tokens}}}}
	_, err = dir.prepareRequest(ctx, c, res)
	require.NoError(t, err)
	require.EqualValues(t, 1, live())
	assert.Equal(t, 1.0, saturation())
	batch := kvevents.EventBatch{Events: []kvevents.GenericEvent{&kvevents.BlockStoredEvent{SessionID: &c.Request.ID, BlockSize: 4, Tokens: tokens, BlockHashes: []uint64{1}}}}
	require.NoError(t, p.(kvevents.EventConsumer).ProcessEvents(ctx, kvevents.EventSource{Endpoint: "127.0.0.1:8080"}, batch))
	other, _ := p.(fwkdl.LocalInFlightLoadReader).LocalInFlightLoad(meta.ID.String())
	require.EqualValues(t, 1, live())
	require.Zero(t, other)
	assert.True(t, r.s.hasMixedNonDecodeSession("stream"))
	assert.False(t, r.s.holdHeld)
	assert.Equal(t, 1.0, saturation())
	dir.HandleResponseBody(context.Background(), c, false)
	require.EventuallyWithT(t, func(collect *assert.CollectT) { require.Zero(collect, live()) }, time.Second, time.Millisecond)
	assert.Equal(t, 1.0, saturation())
	assert.False(t, r.s.hasMixedNonDecodeSession("stream"))
	assert.True(t, r.s.holdHeld)
	dir.HandleResponseBody(context.Background(), c, true)
	assert.Equal(t, 1.0, saturation())
	r.s.Close()
	require.Zero(t, saturation())
}

type deltaProducer struct {
	*inflightload.InFlightLoadProducer
	dropped, resume chan struct{}
}

func (p *deltaProducer) ResponseBody(ctx context.Context, req *fwksched.InferenceRequest, resp *fwkrh.Response, target *fwkdl.EndpointMetadata) {
	p.InFlightLoadProducer.ResponseBody(ctx, req, resp, target)
	if req.RequestID == "stream" && !resp.EndOfStream {
		close(p.dropped)
		<-p.resume
	}
}

func TestDeltaReservedDecode(t *testing.T) {
	r := newScopeRig(t)
	detector, e := concurrency.ConcurrencyDetectorFactory("test", fwkplugin.StrictDecoder([]byte(`{"maxConcurrency":2}`)), fwkplugin.NewEppHandle(t.Context(), nil))
	require.NoError(t, e)
	r.s.tracker = detector.(fwkfc.StageHoldTracker)
	d := r.s.tracker
	defer r.s.Close()
	h := fwkplugin.NewEppHandle(t.Context(), nil, fwkplugin.WithMetricsRecorder(prometheus.NewRegistry()))
	params := "{}"
	p, err := inflightload.InFlightLoadProducerFactory("inflight-load-producer", fwkplugin.StrictDecoder([]byte(params)), h)
	require.NoError(t, err)
	cfg := NewConfig()
	w := &deltaProducer{p.(*inflightload.InFlightLoadProducer), make(chan struct{}), make(chan struct{})}
	cfg.AddPlugins(w)
	dir := &Director{requestControlPlugins: *cfg}
	dir.SetLocalLoadReader(p.(AuthoritativeLoadReader))
	meta := &fwkdl.EndpointMetadata{Address: "127.0.0.1", Port: "8080", Labels: map[string]string{bylabel.RoleLabel: bylabel.RoleEncodePrefillDecode}}
	meta.ID.Name = "mixed"
	ep := fwkdl.NewEndpoint(meta, nil)
	reader := p.(fwkdl.LocalInFlightLoadReader)
	live := func() int64 { n, _ := reader.LocalInFlightLoad(meta.ID.String()); return n }
	ep.GetAttributes().Put(attr.InFlightLoadDataKey, &fwkdl.DynamicAttribute{Get: func() fwkdl.Cloneable { return &attr.InFlightLoad{Requests: live()} }})
	ctx := fwkfc.WithSaturationStage(t.Context(), fwkfc.SaturationStageDecode)
	saturation := func() float64 { return r.s.tracker.(fwkfc.SaturationDetector).Saturation(ctx, []fwkdl.Endpoint{ep}) }
	headers := map[string]string{reqcommon.EPPProfileHeaderKey: bylabel.RolePrefill}
	res := &fwksched.SchedulingResult{PrimaryProfileName: bylabel.RolePrefill, PrefillProfileName: bylabel.RolePrefill, ProfileResults: map[string]*fwksched.ProfileRunResult{bylabel.RolePrefill: {TargetEndpoints: []fwksched.Endpoint{fwksched.NewEndpoint(meta, nil, nil)}}}}
	leader, _, err := r.s.enterLeg(ctx, false)
	require.NoError(t, err)
	require.True(t, leader)
	require.True(t, r.s.tracker.ReserveDispatch("stream"))
	c := setScope(&RequestContext{Request: &Request{ID: "stream", Headers: headers}, Response: &Response{}, SchedulingRequest: &fwksched.InferenceRequest{RequestID: "stream", Headers: headers, SchedulingResult: res}}, r.s)
	tokens := []uint32{1, 2, 3, 4}
	c.SchedulingRequest.Body = &fwkrequest.InferenceRequestBody{TokenizedRequest: &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{TokenIDs: tokens}}}}
	_, err = dir.prepareRequest(ctx, c, res)
	require.NoError(t, err)
	require.EqualValues(t, 1, live())
	require.Equal(t, 0.5, saturation())

	require.True(t, d.ReserveDispatch("other"))
	require.Equal(t, 1.0, saturation())
	dir.HandleResponseBody(context.Background(), c, false)
	select {
	case <-w.dropped:
	case <-time.After(time.Second):
		t.Fatal("no chunk")
	}
	n := live()
	dec := &fwksched.SchedulingResult{PrimaryProfileName: bylabel.RoleDecode, PrefillProfileName: bylabel.RolePrefill, ProfileResults: map[string]*fwksched.ProfileRunResult{bylabel.RoleDecode: {TargetEndpoints: []fwksched.Endpoint{fwksched.NewEndpoint(meta, nil, nil)}}}}
	other := &RequestContext{Request: &Request{ID: "other", Headers: map[string]string{}}, Response: &Response{}, SchedulingRequest: &fwksched.InferenceRequest{RequestID: "other", Headers: map[string]string{}, SchedulingResult: dec}}
	_, err = dir.prepareRequest(ctx, other, dec)
	released := d.ReleaseDispatch("other")
	close(w.resume)
	require.True(t, released)
	require.Zero(t, n)
	require.NoError(t, err)
	assert.Equal(t, 1.0, saturation())
	assert.False(t, r.s.hasMixedNonDecodeSession("stream"))
	assert.True(t, r.s.holdHeld)
	dir.HandleResponseBody(context.Background(), other, true)
	assert.Equal(t, 0.5, saturation())
	dir.HandleResponseBody(context.Background(), c, true)
	require.Equal(t, 0.5, saturation())
	r.s.Close()
	require.Zero(t, saturation())
}

func setScope(c *RequestContext, s *RequestScope) *RequestContext {
	c.SchedulingRequest.PutAttribute(requestScopeAttrKey, s)
	return c
}

func TestRequestScope_WithoutLoadPlugins(t *testing.T) {
	require.Nil(t, NewRequestScope(t.Context(), nil))
	for _, tc := range []struct {
		name string
		c    RequestContext
	}{
		{"conditional_miss_204", RequestContext{Response: &Response{Headers: map[string]string{reqcommon.PseudoHeaderStatus: "204"}}}},
		{"conditional_miss_412", RequestContext{Response: &Response{Headers: map[string]string{reqcommon.PseudoHeaderStatus: "412"}}}},
		{"peer_cancel", RequestContext{TerminationCause: fwkrh.TerminationCauseClientDisconnect}},
		{"pod_failure", RequestContext{TerminationCause: fwkrh.TerminationCauseError}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := newScopeRig(t)
			defer r.s.Close()
			r.s.SetRerunsRemaining(1)
			dir := &Director{}
			for i, profile := range []string{"decode", "prefill", "decode"} {
				leader, continuation, err := r.s.enterLeg(t.Context(), profile == "decode")
				require.NoError(t, err)
				require.Equal(t, i == 0, leader)
				require.Equal(t, i > 0 && profile == "decode", continuation)
				c := &RequestContext{Response: &Response{}}
				if i == 0 {
					c = &tc.c
					if c.Response == nil {
						c.Response = &Response{}
					}
				}
				id := strconv.Itoa(i)
				c.Request = &Request{ID: id}
				c.SchedulingRequest = &fwksched.InferenceRequest{RequestID: id, Headers: map[string]string{reqcommon.EPPProfileHeaderKey: profile}}
				setScope(c, r.s)
				if i == 0 && c.Response.Headers != nil {
					c.SchedulingRequest.Headers[routing.PreferHeader] = routing.PreferIfAvailable
					if c.Response.Headers[reqcommon.PseudoHeaderStatus] == "204" {
						fwkrh.PutConditionalDecodeDecision(c.SchedulingRequest, fwkrh.ConditionalDecodeMiss)
					}
					r.s.SetRerunsRemaining(0)
				}
				role := bylabel.RolePrefill
				if profile == "decode" {
					role = bylabel.RoleDecode
				}
				c.TargetPod = &fwkdl.EndpointMetadata{Labels: map[string]string{bylabel.RoleLabel: role}}
				require.NoError(t, dir.runPreRequestPlugins(t.Context(), c, &fwksched.SchedulingResult{PrimaryProfileName: profile, PrefillProfileName: "prefill"}))
				require.NotEqual(t, scopeAdmitting, r.s.state)
				require.Empty(t, r.s.mixedNonDecodeSessions)
				dir.HandleResponseBody(t.Context(), c, true)
				require.Equal(t, []scopeState{scopeAdmittedAhead, scopeAdmittedAhead, scopeDone}[i], r.s.state)
			}
			r.s.Close()
			require.Zero(t, r.saturation())
		})
	}
}

func TestRequestScope_FailedPod503(t *testing.T) {
	r := newScopeRig(t)
	r.s.SetRerunsRemaining(1)
	r.start(t, "p", bylabel.RolePrefill, false)
	r.end("p", false, RequestContext{})
	r.start(t, "d", bylabel.RoleDecode, true)
	r.end("d", true, RequestContext{TerminationCause: fwkrh.TerminationCauseError, Response: &Response{Headers: map[string]string{reqcommon.PseudoHeaderStatus: "503"}}})
	require.Equal(t, scopeAdmittedAhead, r.s.state)
	require.Equal(t, 1.0, r.saturation())
	r.s.Close()
	require.Zero(t, r.saturation())
}

func TestRequestScope_DecodeStatus(t *testing.T) {
	for _, tc := range []struct {
		name, status, grpc string
		probe              bool
		budget             int
		want               scopeState
	}{
		{"forward_204", "204", "", true, 0, scopeAdmittedAhead},
		{"forward_412", "412", "", true, 0, scopeAdmittedAhead},
		{"forward_grpc", "", "9", true, 0, scopeAdmittedAhead},
		{"forward_hit", "200", "", true, 0, scopeDone},
		{"regular_412", "412", "", false, 1, scopeDone},
		{"regular_400", "400", "", false, 1, scopeDone},
		{"regular_grpc", "", "9", false, 1, scopeDone},
		{"bad_gateway", "502", "", false, 1, scopeAdmittedAhead},
		{"gateway_timeout", "504", "", false, 1, scopeAdmittedAhead},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := newScopeRig(t)
			defer r.s.Close()
			r.s.SetRerunsRemaining(tc.budget)
			r.start(t, "d", bylabel.RoleDecode, true)
			req := &fwksched.InferenceRequest{Headers: map[string]string{}}
			if tc.probe {
				req.Headers[routing.PreferHeader] = routing.PreferIfAvailable
				fwkrh.PutConditionalDecodeDecision(req, fwkrh.ConditionalDecodeForward)
			}
			r.end("d", true, RequestContext{SchedulingRequest: req, ResponseGRPCStatus: tc.grpc, Response: &Response{Headers: map[string]string{reqcommon.PseudoHeaderStatus: tc.status}}})
			assert.Equal(t, tc.want, r.s.state)
			assert.Equal(t, tc.want == scopeAdmittedAhead, r.s.holdHeld)
		})
	}
}

type scopeLoadPlugin struct{ *mockPreRequestPlugin }

func (*scopeLoadPlugin) LocalInFlightLoad(string) (int64, int64) { return 0, 0 }

func TestRequestScope_LeaderPluginFailure(t *testing.T) {
	for _, tc := range []struct {
		name string
		load bool
	}{{"with_reader", true}, {"without_reader", false}} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				r := newScopeRig(t)
				defer r.s.Close()
				leader, _, err := r.s.enterLeg(t.Context(), false)
				require.NoError(t, err)
				require.True(t, leader)
				result := make(chan error, 1)
				go func() {
					_, _, e := r.s.enterLeg(t.Context(), false)
					result <- e
				}()
				synctest.Wait()
				dir := &Director{}
				if tc.load {
					dir.requestControlPlugins.AddPlugins(&scopeLoadPlugin{&mockPreRequestPlugin{name: "reader"}})
				}
				denied := errors.New("encode rejected")
				dir.requestControlPlugins.AddPlugins(&mockPreRequestPlugin{name: "reject", err: denied})
				c := setScope(&RequestContext{
					TargetPod:         &fwkdl.EndpointMetadata{Labels: map[string]string{bylabel.RoleLabel: bylabel.RoleEncode}},
					SchedulingRequest: &fwksched.InferenceRequest{RequestID: "leader", Headers: map[string]string{reqcommon.EPPProfileHeaderKey: "encode"}},
				}, r.s)
				err = dir.runPreRequestPlugins(t.Context(), c, &fwksched.SchedulingResult{PrimaryProfileName: "encode"})
				require.ErrorIs(t, err, denied)
				synctest.Wait()
				assert.Empty(t, result)
				afterLoad := make(chan error, 1)
				go func() {
					_, _, e := r.s.enterLeg(t.Context(), false)
					afterLoad <- e
				}()
				synctest.Wait()
				assert.Empty(t, afterLoad)
				r.s.onLegAdmissionFailed(true, false, err)
				_, _, late := r.s.enterLeg(t.Context(), false)
				assert.ErrorIs(t, late, err)
				assert.False(t, r.s.holdHeld)
				assert.Zero(t, r.saturation())
				r.s.SetRerunsRemaining(0)
				assert.ErrorIs(t, <-result, err)
				assert.ErrorIs(t, <-afterLoad, err)
			})
		})
	}
}

func TestRequestScope_RerunFirstAdmission(t *testing.T) {
	r := newScopeRig(t)
	r.s.SetRerunsRemaining(1)
	leader, _, err := r.s.enterLeg(t.Context(), false)
	require.NoError(t, err)
	rejection := &errcommon.Error{Code: errcommon.ServiceUnavailable}
	r.s.onLegAdmissionFailed(leader, false, rejection)
	_, _, err = r.s.enterLeg(t.Context(), false)
	require.ErrorIs(t, err, rejection)
	r.s.SetRerunsRemaining(0)
	r.start(t, "p", bylabel.RolePrefill, false)
	r.end("p", false, RequestContext{})
	r.finish(t)
}

func TestRequestScope_PrefixOutcome(t *testing.T) {
	r := newScopeRig(t)
	defer r.s.Close()
	_, _, err := r.s.enterLeg(t.Context(), true)
	require.NoError(t, err)
	prefixmetrics.Register()
	name := "scope-" + uuid.NewString()
	req := &fwksched.InferenceRequest{RequestID: "decode"}
	req.PutAttribute(prefixmetrics.OutcomeKey(name), prefixmetrics.Outcome{Prediction: prefixmetrics.Prediction{PromptTokens: 64}})
	dir := &Director{}
	dir.requestControlPlugins.AddPlugins(&mockPreRequestPlugin{name: name})
	ep := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, nil, nil)
	result := &fwksched.SchedulingResult{PrimaryProfileName: "decode", ProfileResults: map[string]*fwksched.ProfileRunResult{"decode": {TargetEndpoints: []fwksched.Endpoint{ep}}}}
	require.NoError(t, dir.runPreRequestPlugins(t.Context(), setScope(&RequestContext{SchedulingRequest: req, TargetPod: ep.GetMetadata()}, r.s), result))
	require.Equal(t, scopeDecoding, r.s.state)
	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	var count float64
	for _, f := range families {
		if f.GetName() != "llm_d_epp_prefix_cache_outcome_requests_total" {
			continue
		}
		for _, m := range f.GetMetric() {
			for _, label := range m.GetLabel() {
				if label.GetName() == "plugin_name" && label.GetValue() == name {
					count += m.GetCounter().GetValue()
				}
			}
		}
	}
	require.Equal(t, 1.0, count)
}

func TestRequestScope_ForcedStreamCompletion(t *testing.T) {
	r := newScopeRig(t)
	defer r.s.Close()
	r.s.BeginDecodeFallback()
	r.start(t, "d", bylabel.RoleDecode, true)
	r.end("d", true, RequestContext{})
	require.Equal(t, 1.0, r.saturation())
	r.s.EndDecodeFallback(false)
	require.Equal(t, scopeDone, r.s.state)
	require.Zero(t, r.saturation())
}

func TestRequestScope_MissingMetadata(t *testing.T) {
	r := newScopeRig(t)
	defer r.s.Close()
	_, _, err := r.s.enterLeg(t.Context(), true)
	require.NoError(t, err)
	require.NoError(t, r.s.wrapPreRequestLoad("d", true, nil, func() error { return nil }))
	r.s.commitLeader()
	r.s.SetRerunsRemaining(1)
	require.Equal(t, scopeDecoding, r.s.state)
	r.end("d", false, RequestContext{ResponseStreamErrorStatus: 500})
	require.Equal(t, scopeDone, r.s.state)
}

func TestRequestScope_ClosePendingAdmission(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		r := newScopeRig(t)
		_, _, err := r.s.enterLeg(t.Context(), false)
		require.NoError(t, err)
		result := make(chan error, 1)
		go func() {
			_, _, e := r.s.enterLeg(t.Context(), false)
			result <- e
		}()
		synctest.Wait()
		r.s.Close()
		r.s.Close()
		require.ErrorIs(t, <-result, context.Canceled)
	})
}

func TestRequestScope_NilPipelineContext(t *testing.T) {
	var ctx context.Context
	r := newScopeRigWithContext(ctx, t)
	r.finish(t)
}

func TestRequestScope_UtilizationNilLimitNoOp(t *testing.T) {
	det := utilization.NewDetector("util-nil-limit", utilization.Config{
		QueueDepthThreshold:       4,
		KVCacheUtilThreshold:      1.0,
		MetricsStalenessThreshold: time.Minute,
	}, logr.Discard())
	decodeCtx := fwkfc.WithSaturationStage(t.Context(), fwkfc.SaturationStageDecode)
	withoutCtx := fwkfc.WithoutStageHolds(decodeCtx)
	now := time.Now()
	idle := []fwkdl.Endpoint{fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{}, &fwkdl.Metrics{UpdateTime: now})}
	loaded := []fwkdl.Endpoint{fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{}, &fwkdl.Metrics{UpdateTime: now, WaitingQueueSize: 2})}

	require.Equal(t, det.Saturation(decodeCtx, idle), det.Saturation(withoutCtx, idle))
	require.Equal(t, 0.0, det.Saturation(withoutCtx, idle))
	require.Equal(t, det.Saturation(decodeCtx, loaded), det.Saturation(withoutCtx, loaded))
	require.InDelta(t, 0.5, det.Saturation(withoutCtx, loaded), 1e-9)
	require.Nil(t, NewRequestScope(t.Context(), nil))
}

type contextRecordingScheduler struct {
	gotCtx context.Context
	result *fwksched.SchedulingResult
}

func (s *contextRecordingScheduler) Schedule(ctx context.Context, _ *fwksched.InferenceRequest, _ []fwksched.Endpoint) (*fwksched.SchedulingResult, error) {
	s.gotCtx = ctx
	return s.result, nil
}

type priorityDatastore struct {
	*mockDatastore
	priority int32
}

func (d *priorityDatastore) ObjectiveGet(_ string) *apixv1.InferenceObjective {
	return &apixv1.InferenceObjective{Spec: apixv1.InferenceObjectiveSpec{Priority: ptr.To(d.priority)}}
}

func gatherGaugeValue(t *testing.T, g prometheus.Gatherer, metricName, labelVal string) float64 {
	t.Helper()
	families, err := g.Gather()
	require.NoError(t, err)
	for _, family := range families {
		if family.GetName() != metricName {
			continue
		}
		for _, m := range family.GetMetric() {
			if slices.ContainsFunc(m.GetLabel(), func(l *dto.LabelPair) bool { return l.GetValue() == labelVal }) {
				return m.GetGauge().GetValue()
			}
		}
	}
	return -1
}

func gatherCounterTotal(t *testing.T, g prometheus.Gatherer, metricName, labelVal string) float64 {
	t.Helper()
	families, err := g.Gather()
	require.NoError(t, err)
	var total float64
	for _, family := range families {
		if family.GetName() != metricName {
			continue
		}
		for _, m := range family.GetMetric() {
			if slices.ContainsFunc(m.GetLabel(), func(l *dto.LabelPair) bool { return l.GetValue() == labelVal }) {
				total += m.GetCounter().GetValue()
			}
		}
	}
	return total
}

func TestRequestScope_FollowUpSkipsPrefixCacheAdmitter(t *testing.T) {
	metrics.Register()
	for _, tc := range []struct {
		name                 string
		limit                int64
		decodeLive           int64
		holds                int
		prefillLive          int64
		threshold            float64
		profile              string
		wantState            scopeState
		wantHold             bool
		wantContinuationFlag bool
	}{
		{"limit_2_eight_decoding_two_held", 2, 8, 2, -1, 1.0, "decode", scopeDecoding, false, true},
		{"limit_0_idle_decode_eight_held_saturated_prefill", 0, 0, 8, 8, 0.8, "decode", scopeDecoding, false, true},
		{"limit_0_seven_decoding_one_held", 0, 7, 1, -1, 0.8, "decode", scopeDecoding, false, true},
		{"limit_0_non_decode_followup_eight_held", 0, 0, 8, 0, 0.8, "prefill", scopeAdmittedAhead, true, false},
		{"limit_0_idle_decode_eight_held_preserves_gauges", 0, 0, 8, -1, 0.8, "decode", scopeDecoding, false, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			reg := prometheus.NewRegistry()
			handle := fwkplugin.NewEppHandle(t.Context(), nil, fwkplugin.WithMetricsRecorder(reg))
			childName := "admitter-held-decode-" + uuid.NewString()
			admitterName := "pca-" + uuid.NewString()
			conc, err := concurrency.ConcurrencyDetectorFactory(childName, fwkplugin.StrictDecoder([]byte(`{"maxConcurrency":8}`)), handle)
			require.NoError(t, err)
			handle.AddPlugin(childName, conc)
			comp, err := composite.MaxSaturationDetectorFactory("admitter-max", fwkplugin.StrictDecoder([]byte(`{"detectors":["`+childName+`"]}`)), handle)
			require.NoError(t, err)
			handle.AddPlugin("admitter-max", comp)
			params := `{"saturationDetectorRef":"admitter-max","shedThreshold":` + strconv.FormatFloat(tc.threshold, 'f', -1, 64) + `,"minHitRatio":0.5,"sheddablePriorityBelow":1}`
			admitter, err := prefixcacheaware.Factory(admitterName, fwkplugin.StrictDecoder([]byte(params)), handle)
			require.NoError(t, err)

			tracker := comp.(fwkfc.StageHoldTracker)
			require.NoError(t, tracker.SetRunAheadLimit(fwkfc.SaturationStageDecode, tc.limit))
			for i := range tc.holds {
				require.True(t, tracker.AcquireHold("h"+strconv.Itoa(i), fwkfc.SaturationStageDecode))
			}

			decodeEp := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{Labels: map[string]string{bylabel.RoleLabel: bylabel.RoleDecode}}, nil)
			decodeEp.GetAttributes().Put(attr.InFlightLoadDataKey, &attr.InFlightLoad{Requests: tc.decodeLive})
			pods := []fwkdl.Endpoint{decodeEp}
			targetEp := decodeEp
			if tc.prefillLive >= 0 {
				prefillEp := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{Labels: map[string]string{bylabel.RoleLabel: bylabel.RolePrefill}}, nil)
				prefillEp.GetAttributes().Put(attr.InFlightLoadDataKey, &attr.InFlightLoad{Requests: tc.prefillLive})
				pods = append(pods, prefillEp)
				if tc.profile == "prefill" {
					targetEp = prefillEp
				}
			}
			ds := &mockDatastore{pods: pods}
			sched := &contextRecordingScheduler{result: &fwksched.SchedulingResult{
				PrimaryProfileName: tc.profile,
				ProfileResults:     map[string]*fwksched.ProfileRunResult{tc.profile: {TargetEndpoints: []fwksched.Endpoint{fwksched.NewEndpoint(targetEp.GetMetadata(), nil, targetEp.GetAttributes())}}},
			}}
			ac := &mockAdmissionController{}
			rcCfg := NewConfig()
			rcCfg.AddPlugins(admitter)
			dir := &Director{
				datastore:             ds,
				scheduler:             sched,
				admissionController:   ac,
				endpointCandidates:    NewDatastoreEndpointCandidates(ds),
				requestControlPlugins: *rcCfg,
			}

			unscoped := &RequestContext{
				Request:                  &Request{ID: "unscoped", Headers: map[string]string{}},
				RequestReceivedTimestamp: time.Now(),
				TargetModelName:          "m",
			}
			_, err = dir.HandleRequest(t.Context(), unscoped, &fwkrequest.InferenceRequestBody{Model: "m"})
			var e errcommon.Error
			require.ErrorAs(t, err, &e)
			assert.Equal(t, errcommon.ResourceExhausted, e.Code)
			require.Len(t, ac.admitPriorities, 1)
			require.InDelta(t, 1.0, gatherGaugeValue(t, ctrlmetrics.Registry, "llm_d_epp_flow_control_detector_saturation", childName), 1e-9)
			require.InDelta(t, 1.0, gatherGaugeValue(t, reg, "llm_d_epp_prefix_cache_aware_admitter_saturation", admitterName), 1e-9)
			decisionsBefore := gatherCounterTotal(t, reg, "llm_d_epp_prefix_cache_aware_admitter_decisions_total", admitterName)
			require.InDelta(t, 1.0, decisionsBefore, 1e-9)

			scope := NewRequestScope(t.Context(), tracker)
			defer scope.Close()
			scope.state = scopeAdmittedAhead
			scope.holdID = "h0"
			scope.holdHeld = true
			followUp := &RequestContext{
				Request:                  &Request{ID: "followup", Headers: map[string]string{reqcommon.EPPProfileHeaderKey: tc.profile}},
				RequestReceivedTimestamp: time.Now(),
				TargetModelName:          "m",
			}
			_, err = dir.HandleRequest(WithRequestScope(t.Context(), scope), followUp, &fwkrequest.InferenceRequestBody{Model: "m"})
			require.NoError(t, err)
			require.Len(t, ac.admitPriorities, 1)
			assert.Equal(t, tc.wantContinuationFlag, fwkfc.IsAdmittedDecodeContinuation(sched.gotCtx))
			assert.False(t, fwkfc.StageHoldsExcluded(sched.gotCtx))
			assert.Equal(t, tc.wantState, scope.state)
			assert.Equal(t, tc.wantHold, scope.holdHeld)
			require.InDelta(t, 1.0, gatherGaugeValue(t, ctrlmetrics.Registry, "llm_d_epp_flow_control_detector_saturation", childName), 1e-9)
			require.InDelta(t, 1.0, gatherGaugeValue(t, reg, "llm_d_epp_prefix_cache_aware_admitter_saturation", admitterName), 1e-9)
			require.InDelta(t, decisionsBefore, gatherCounterTotal(t, reg, "llm_d_epp_prefix_cache_aware_admitter_decisions_total", admitterName), 1e-9)
		})
	}
}

func TestRequestScope_FollowUpSkipsOtherAdmitters(t *testing.T) {
	for _, tc := range []struct {
		name  string
		setup func(t *testing.T, handle fwkplugin.Handle) (fwkrh.Admitter, fwkdl.Endpoint, map[string]string)
	}{
		{
			name: "probabilistic_admitter",
			setup: func(t *testing.T, handle fwkplugin.Handle) (fwkrh.Admitter, fwkdl.Endpoint, map[string]string) {
				t.Helper()
				p, err := probabilisticadmitter.Factory("prob", fwkplugin.StrictDecoder([]byte(`{"queueDepthThreshold":1,"kvCacheUtilThreshold":0.5,"power":1,"k":10}`)), handle)
				require.NoError(t, err)
				admitter := p.(*probabilisticadmitter.ProbabilisticAdmitter).WithRandFn(func() float64 { return 0 })
				ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{Labels: map[string]string{bylabel.RoleLabel: bylabel.RoleDecode}}, &fwkdl.Metrics{
					UpdateTime:          time.Now(),
					WaitingQueueSize:    2,
					KVCacheUsagePercent: 0.9,
				})
				return admitter, ep, map[string]string{}
			},
		},
		{
			name: "latency_slo_admitter",
			setup: func(t *testing.T, handle fwkplugin.Handle) (fwkrh.Admitter, fwkdl.Endpoint, map[string]string) {
				t.Helper()
				p, err := latencyslo.LatencyAdmissionFactory("slo", nil, handle)
				require.NoError(t, err)
				ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{Labels: map[string]string{bylabel.RoleLabel: bylabel.RoleDecode}}, &fwkdl.Metrics{
					UpdateTime:          time.Now(),
					RunningRequestsSize: 2,
					KVCacheUsagePercent: 0.5,
				})
				ep.GetAttributes().Put(attrlatency.LatencyPredictionInfoDataKey, attrlatency.NewLatencyPredictionInfo(false, false, -50, -10, 200, 50, 2))
				return p.(fwkrh.Admitter), ep, map[string]string{metadata.TTFTSLOHeaderKey: "100"}
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			handle := fwkplugin.NewEppHandle(t.Context(), nil, fwkplugin.WithMetricsRecorder(prometheus.NewRegistry()))
			admitter, ep, headers := tc.setup(t, handle)
			r := newScopeRig(t)
			defer r.s.Close()
			r.s.state = scopeAdmittedAhead
			r.s.holdID = "h0"
			r.s.holdHeld = true
			require.True(t, r.s.tracker.AcquireHold("h0", fwkfc.SaturationStageDecode))

			ds := &priorityDatastore{mockDatastore: &mockDatastore{pods: []fwkdl.Endpoint{ep}}, priority: -1}
			sched := &contextRecordingScheduler{result: &fwksched.SchedulingResult{
				PrimaryProfileName: "decode",
				ProfileResults:     map[string]*fwksched.ProfileRunResult{"decode": {TargetEndpoints: []fwksched.Endpoint{fwksched.NewEndpoint(ep.GetMetadata(), ep.GetMetrics(), ep.GetAttributes())}}},
			}}
			ac := &mockAdmissionController{}
			rcCfg := NewConfig()
			rcCfg.AddPlugins(admitter)
			dir := &Director{
				datastore:             ds,
				scheduler:             sched,
				admissionController:   ac,
				endpointCandidates:    NewDatastoreEndpointCandidates(ds),
				requestControlPlugins: *rcCfg,
			}

			unscoped := &RequestContext{
				Request:                  &Request{ID: "unscoped", Headers: headers},
				RequestReceivedTimestamp: time.Now(),
				TargetModelName:          "m",
			}
			_, err := dir.HandleRequest(t.Context(), unscoped, &fwkrequest.InferenceRequestBody{Model: "m"})
			var e errcommon.Error
			require.ErrorAs(t, err, &e)
			assert.Equal(t, errcommon.ResourceExhausted, e.Code)
			require.Len(t, ac.admitPriorities, 1)

			cont := &RequestContext{
				Request:                  &Request{ID: "cont", Headers: headers},
				RequestReceivedTimestamp: time.Now(),
				TargetModelName:          "m",
			}
			_, err = dir.HandleRequest(WithRequestScope(t.Context(), r.s), cont, &fwkrequest.InferenceRequestBody{Model: "m"})
			require.NoError(t, err)
			require.Len(t, ac.admitPriorities, 1)
			assert.True(t, fwkfc.IsAdmittedDecodeContinuation(sched.gotCtx))
			assert.Equal(t, scopeDecoding, r.s.state)
			assert.False(t, r.s.holdHeld)
		})
	}
}

func TestRequestScope_RejectedLegNoAttribute(t *testing.T) {
	r := newScopeRig(t)
	defer r.s.Close()
	r.s.state = scopeDone
	dir := &Director{datastore: &mockDatastore{}}
	reqCtx := &RequestContext{
		Request:                  &Request{ID: "rejected", Headers: map[string]string{}},
		RequestReceivedTimestamp: time.Now(),
		TargetModelName:          "m",
	}
	_, err := dir.HandleRequest(WithRequestScope(t.Context(), r.s), reqCtx, &fwkrequest.InferenceRequestBody{Model: "m"})
	require.Error(t, err)
	require.Nil(t, requestScopeOf(reqCtx.SchedulingRequest))

	emptyResRig := newScopeRig(t)
	defer emptyResRig.s.Close()
	leader, _, err := emptyResRig.s.enterLeg(t.Context(), true)
	require.NoError(t, err)
	require.True(t, leader)
	c := setScope(&RequestContext{
		Request:           &Request{ID: "empty-profile", Headers: map[string]string{}},
		SchedulingRequest: &fwksched.InferenceRequest{RequestID: "empty-profile", Headers: map[string]string{}},
		TargetPod:         &fwkdl.EndpointMetadata{Labels: map[string]string{bylabel.RoleLabel: bylabel.RoleDecode}},
	}, emptyResRig.s)
	require.NoError(t, dir.runPreRequestPlugins(t.Context(), c, &fwksched.SchedulingResult{}))
	assert.Equal(t, scopeDecoding, emptyResRig.s.state)
	assert.Empty(t, emptyResRig.s.mixedNonDecodeSessions)
}

type countingHoldTracker struct {
	fwkfc.StageHoldTracker
	acquires      atomic.Int64
	releases      atomic.Int64
	doubleRelease atomic.Bool
}

func (c *countingHoldTracker) AcquireHold(requestID, stage string) bool {
	ok := c.StageHoldTracker.AcquireHold(requestID, stage)
	if ok {
		c.acquires.Add(1)
	}
	return ok
}

func (c *countingHoldTracker) ReleaseHold(requestID, stage string) bool {
	ok := c.StageHoldTracker.ReleaseHold(requestID, stage)
	if ok {
		c.releases.Add(1)
	} else {
		c.doubleRelease.Store(true)
	}
	return ok
}

type reservingAdmissionController struct {
	mockAdmissionController
	tracker fwkfc.StageHoldTracker
}

func (m *reservingAdmissionController) Admit(ctx context.Context, reqCtx *RequestContext, priority int) error {
	if err := m.mockAdmissionController.Admit(ctx, reqCtx, priority); err != nil {
		return err
	}
	m.tracker.ReserveDispatch(reqCtx.SchedulingRequest.RequestID)
	return nil
}

func (m *reservingAdmissionController) ReleaseDispatchReservation(requestID string) {
	m.tracker.ReleaseDispatch(requestID)
	m.mockAdmissionController.ReleaseDispatchReservation(requestID)
}

type scopeTrackedLoadPlugin struct {
	name     string
	panicIn  string
	load     *atomic.Int64
	mu       sync.Mutex
	inflight map[string]bool
}

func newScopeTrackedLoadPlugin(name, panicIn string, load *atomic.Int64) *scopeTrackedLoadPlugin {
	p := &scopeTrackedLoadPlugin{
		name:     name,
		panicIn:  panicIn,
		load:     load,
		inflight: map[string]bool{},
	}
	datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{p})
	return p
}

func (p *scopeTrackedLoadPlugin) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "scope-load", Name: p.name}
}

func (p *scopeTrackedLoadPlugin) LocalInFlightLoad(string) (int64, int64) {
	return p.load.Load(), 0
}

func (p *scopeTrackedLoadPlugin) HasInFlightRequest(id string) bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.inflight[id]
}

func (p *scopeTrackedLoadPlugin) PreRequest(_ context.Context, req *fwksched.InferenceRequest, _ *fwksched.SchedulingResult) error {
	if p.panicIn == fwkrh.PreRequestExtensionPoint {
		panic("load boom")
	}
	p.mu.Lock()
	p.inflight[req.RequestID] = true
	p.load.Add(1)
	p.mu.Unlock()
	return nil
}

func (p *scopeTrackedLoadPlugin) ResponseBody(_ context.Context, req *fwksched.InferenceRequest, resp *fwkrh.Response, _ *fwkdl.EndpointMetadata) {
	if req == nil || resp == nil || !resp.EndOfStream {
		return
	}
	p.mu.Lock()
	if p.inflight[req.RequestID] {
		delete(p.inflight, req.RequestID)
		p.load.Add(-1)
	}
	p.mu.Unlock()
}

func newTrackedScopeRig(t *testing.T, role string) (*scopeRig, *countingHoldTracker, fwkdl.Endpoint) {
	t.Helper()
	det, err := concurrency.ConcurrencyDetectorFactory("test", fwkplugin.StrictDecoder([]byte(`{"maxConcurrency":1}`)), fwkplugin.NewEppHandle(t.Context(), nil))
	require.NoError(t, err)
	tracker := &countingHoldTracker{StageHoldTracker: det.(fwkfc.StageHoldTracker)}
	r := &scopeRig{s: NewRequestScope(t.Context(), tracker)}
	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{Labels: map[string]string{bylabel.RoleLabel: role}}, nil)
	ep.GetAttributes().Put(attr.InFlightLoadDataKey, &fwkdl.DynamicAttribute{Get: func() fwkdl.Cloneable { return &attr.InFlightLoad{Requests: r.load.Load()} }})
	satCtx := fwkfc.WithSaturationStage(t.Context(), fwkfc.SaturationStageDecode)
	r.saturation = func() float64 { return det.(fwkfc.SaturationDetector).Saturation(satCtx, []fwkdl.Endpoint{ep}) }
	return r, tracker, ep
}

func TestRequestScope_RecoveredRequestPluginPanics(t *testing.T) {
	tests := []struct {
		name              string
		continuation      bool
		panicScreener     bool
		panicAdmitter     bool
		panicLoadPreReq   bool
		panicSiblingPreEq bool
	}{
		{name: "screener_leader", panicScreener: true},
		{name: "screener_decode_continuation", continuation: true, panicScreener: true},
		{name: "admitter_leader", panicAdmitter: true},
		{name: "prerequest_load_plugin_leader", panicLoadPreReq: true},
		{name: "prerequest_sibling_panic_leader", panicSiblingPreEq: true},
		{name: "prerequest_sibling_panic_decode_continuation", continuation: true, panicSiblingPreEq: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			role := bylabel.RolePrefill
			profile := "prefill"
			headers := map[string]string{reqcommon.EPPProfileHeaderKey: profile}
			if tc.continuation {
				role = bylabel.RoleDecode
				profile = "decode"
				headers = map[string]string{}
			}
			r, tracker, ep := newTrackedScopeRig(t, role)
			if tc.continuation {
				r.s.state = scopeAdmittedAhead
				r.s.holdID = "h0"
				r.s.holdHeld = true
				require.True(t, tracker.AcquireHold("h0", fwkfc.SaturationStageDecode))
			}

			loadPanic := ""
			if tc.panicLoadPreReq {
				loadPanic = fwkrh.PreRequestExtensionPoint
			}
			loadPlugin := newScopeTrackedLoadPlugin(tc.name+"-load", loadPanic, &r.load)
			rcCfg := NewConfig().WithPreRequestPlugins(loadPlugin).WithResponseStreamingPlugins(loadPlugin)
			if tc.panicScreener {
				rcCfg.WithScreeners(newPanicPlugin(tc.name+"-screen", fwkrh.ScreenerExtensionPoint))
			}
			if tc.panicAdmitter {
				rcCfg.WithAdmissionPlugins(newPanicPlugin(tc.name+"-admit", fwkrh.AdmissionExtensionPoint))
			}
			if tc.panicSiblingPreEq {
				rcCfg.WithPreRequestPlugins(loadPlugin, newPanicPlugin(tc.name+"-prereq", fwkrh.PreRequestExtensionPoint))
			}

			ds := &priorityDatastore{mockDatastore: &mockDatastore{pods: []fwkdl.Endpoint{ep}}, priority: -1}
			schedResult := &fwksched.SchedulingResult{
				PrimaryProfileName: profile,
				ProfileResults:     map[string]*fwksched.ProfileRunResult{profile: {TargetEndpoints: []fwksched.Endpoint{fwksched.NewEndpoint(ep.GetMetadata(), ep.GetMetrics(), ep.GetAttributes())}}},
			}
			if !tc.continuation {
				schedResult.PrefillProfileName = profile
			}
			dir := &Director{
				datastore:             ds,
				scheduler:             &mockScheduler{scheduleResults: schedResult},
				admissionController:   &reservingAdmissionController{tracker: tracker},
				endpointCandidates:    NewDatastoreEndpointCandidates(ds),
				requestControlPlugins: *rcCfg,
				localLoadReader:       loadPlugin,
			}
			reqCtx := &RequestContext{
				Request:                  &Request{ID: tc.name, Headers: headers},
				Response:                 &Response{Headers: map[string]string{}},
				RequestReceivedTimestamp: time.Now(),
				TargetModelName:          "m",
			}
			_, err := dir.HandleRequest(WithRequestScope(t.Context(), r.s), reqCtx, &fwkrequest.InferenceRequestBody{Model: "m"})
			var e errcommon.Error
			require.ErrorAs(t, err, &e)
			assert.Equal(t, errcommon.Internal, e.Code)

			if reqCtx.TargetPod != nil {
				reqCtx.TerminationCause = fwkrh.TerminationCauseError
				dir.HandleResponseBody(t.Context(), reqCtx, true)
			}
			r.s.Close()

			assert.Zero(t, r.load.Load())
			assert.Zero(t, r.saturation())
			assert.False(t, r.s.holdHeld)
			assert.Equal(t, scopeReleased, r.s.state)
			assert.Equal(t, tracker.acquires.Load(), tracker.releases.Load())
			assert.False(t, tracker.doubleRelease.Load())
		})
	}
}

func TestRequestScope_RecoveredResponseBodyPanics(t *testing.T) {
	tests := []struct {
		name  string
		mixed bool
	}{
		{name: "mixed_prefill_chunks_and_eos", mixed: true},
		{name: "decode_chunks_and_eos", mixed: false},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			role := bylabel.RoleDecode
			profile := "decode"
			headers := map[string]string{}
			if tc.mixed {
				role = bylabel.RolePrefillDecode
				profile = "prefill"
				headers = map[string]string{reqcommon.EPPProfileHeaderKey: profile}
			}
			r, tracker, ep := newTrackedScopeRig(t, role)
			loadPlugin := newScopeTrackedLoadPlugin(tc.name+"-load", "", &r.load)
			boom := newPanicPlugin("scope-body-boom", fwkrh.ResponseStreamingExtensionPoint)
			rcCfg := NewConfig().WithPreRequestPlugins(loadPlugin).WithResponseStreamingPlugins(boom, loadPlugin)
			ds := &priorityDatastore{mockDatastore: &mockDatastore{pods: []fwkdl.Endpoint{ep}}, priority: -1}
			schedResult := &fwksched.SchedulingResult{
				PrimaryProfileName: profile,
				ProfileResults:     map[string]*fwksched.ProfileRunResult{profile: {TargetEndpoints: []fwksched.Endpoint{fwksched.NewEndpoint(ep.GetMetadata(), ep.GetMetrics(), ep.GetAttributes())}}},
			}
			if tc.mixed {
				schedResult.PrefillProfileName = profile
			}
			dir := &Director{
				datastore:             ds,
				scheduler:             &mockScheduler{scheduleResults: schedResult},
				admissionController:   &reservingAdmissionController{tracker: tracker},
				endpointCandidates:    NewDatastoreEndpointCandidates(ds),
				requestControlPlugins: *rcCfg,
				localLoadReader:       loadPlugin,
			}
			logs := &strings.Builder{}
			ctx := log.IntoContext(t.Context(), logutil.NewTestLoggerWithWriter(logs))
			reqCtx := &RequestContext{
				Request:                  &Request{ID: tc.name, Headers: headers},
				Response:                 &Response{Headers: map[string]string{}},
				RequestReceivedTimestamp: time.Now(),
				TargetModelName:          "m",
			}
			_, err := dir.HandleRequest(WithRequestScope(ctx, r.s), reqCtx, &fwkrequest.InferenceRequestBody{Model: "m"})
			require.NoError(t, err)
			require.Equal(t, int64(1), r.load.Load())

			dir.HandleResponseBody(ctx, reqCtx, false)
			dir.HandleResponseBody(ctx, reqCtx, false)
			dir.HandleResponseBody(ctx, reqCtx, true)

			assert.Equal(t, 3, boom.calls[fwkrh.ResponseStreamingExtensionPoint])
			assert.Equal(t, 1, strings.Count(logs.String(), "Plugin panicked"))
			assert.Zero(t, r.load.Load())
			if tc.mixed {
				assert.True(t, r.s.holdHeld)
				assert.Equal(t, 1.0, r.saturation())
				r.s.Close()
				assert.False(t, r.s.holdHeld)
				assert.Zero(t, r.saturation())
			} else {
				assert.Equal(t, scopeDone, r.s.state)
				assert.False(t, r.s.holdHeld)
				assert.Zero(t, r.saturation())
				r.s.Close()
			}
			assert.Equal(t, tracker.acquires.Load(), tracker.releases.Load())
			assert.False(t, tracker.doubleRelease.Load())
		})
	}
}
