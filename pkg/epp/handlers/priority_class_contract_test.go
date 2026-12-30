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

package handlers

import (
	"context"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	configPb "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	envoyTypePb "github.com/envoyproxy/go-control-plane/envoy/type/v3"
	"github.com/go-logr/logr"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/require"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/log"

	apixv1 "github.com/llm-d/llm-d-router/apix/v1"
	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/common/observability/semconv"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	epdatalayer "github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	contractmocks "github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts/mocks"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/controller"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/registry"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkfc "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/bandselection"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/fairness/globalstrict"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/ordering/fcfs"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/usagelimits"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

const (
	objectivePriority10    = "priority-10"
	objectivePriorityMinus = "priority-minus-5"
)

// slotDetector reports a pool with a fixed number of free slots. Each evaluation of a pool with a
// free slot takes one, so one slot lets flow control dispatch one request.
type slotDetector struct {
	slots atomic.Int64
}

func (*slotDetector) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "slot-detector", Name: "slot-detector"}
}

func (d *slotDetector) Saturation(context.Context, []fwkdl.Endpoint) float64 {
	if d.slots.Add(-1) >= 0 {
		return 0
	}
	d.slots.Store(0)
	return 1
}

// scheduledRequest is one request that admission let through to the scheduler.
type scheduledRequest struct {
	priority int
	class    string
}

type recordingScheduler struct {
	mu        sync.Mutex
	scheduled []scheduledRequest
}

func (s *recordingScheduler) Schedule(_ context.Context, req *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) (*fwksched.SchedulingResult, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.scheduled = append(s.scheduled, scheduledRequest{priority: req.Objectives.Priority, class: req.PriorityClass})
	return &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults:     map[string]*fwksched.ProfileRunResult{"default": {TargetEndpoints: endpoints[:1]}},
	}, nil
}

func (s *recordingScheduler) requests() []scheduledRequest {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]scheduledRequest(nil), s.scheduled...)
}

// priorityClassPicker is an EPP from the ext_proc wire down to admission. Only the saturation
// signal and the scheduler are test doubles.
type priorityClassPicker struct {
	server    *StreamingServer
	datastore datastore.Datastore
	detector  *slotDetector
	scheduler *recordingScheduler
	registry  *registry.FlowRegistry // nil when flow control is off
}

func newPriorityClassPicker(t *testing.T, flowControl bool, freeSlots int64) *priorityClassPicker {
	t.Helper()
	ctx := t.Context()

	ds := datastore.NewDatastore(ctx, epdatalayer.NewTestRuntime(t, time.Second))
	priorities := map[int]struct{}{}
	for name, priority := range map[string]int32{objectivePriority10: 10, objectivePriorityMinus: -5} {
		ds.ObjectiveSet(&apixv1.InferenceObjective{
			ObjectMeta: metav1.ObjectMeta{Name: name, Namespace: "default"},
			Spec:       apixv1.InferenceObjectiveSpec{Priority: ptr.To(priority)},
		})
		priorities[int(priority)] = struct{}{}
	}

	picker := &priorityClassPicker{datastore: ds, detector: &slotDetector{}, scheduler: &recordingScheduler{}}
	picker.detector.slots.Store(freeSlots)
	candidates := &contractmocks.MockEndpointCandidates{Candidates: []fwkdl.Endpoint{
		fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "8000"}, fwkdl.NewMetrics()),
	}}

	admission := requestcontrol.AdmissionController(requestcontrol.NewLegacyAdmissionController(picker.detector, candidates))
	if flowControl {
		handle := testutils.NewTestHandle(ctx)
		ordering, err := fcfs.FCFSOrderingPolicyFactory("fcfs", nil, handle)
		require.NoError(t, err)
		fairness, err := globalstrict.GlobalStrictFairnessPolicyFactory("global-strict", nil, handle)
		require.NoError(t, err)
		cfg, err := registry.NewConfig(registry.PriorityBandPolicyDefaults{
			OrderingPolicy: ordering.(fwkfc.OrderingPolicy),
			FairnessPolicy: fairness.(fwkfc.FairnessPolicy),
		})
		require.NoError(t, err)
		picker.registry = registry.NewFlowRegistry(cfg, logr.Discard())
		engine.ProvisionObjectiveBands(picker.registry, priorities)
		admission = requestcontrol.NewFlowControlAdmissionController(
			controller.NewFlowController(ctx, "test-pool", &controller.Config{
				DefaultRequestTTL:        time.Minute,
				NoEndpointRequestTTL:     time.Minute,
				ExpiryCleanupInterval:    10 * time.Millisecond,
				EnqueueChannelBufferSize: 10,
			}, controller.Deps{
				Registry:            picker.registry,
				SaturationDetector:  picker.detector,
				EndpointCandidates:  candidates,
				UsageLimitPolicy:    usagelimits.DefaultPolicy(),
				BandSelectionPolicy: bandselection.DefaultPolicy(),
			}), "test-pool", candidates)
	}

	picker.server = newTestStreamingServer(engine.Dependencies{
		Director: requestcontrol.NewDirectorWithConfig(
			ds, picker.scheduler, admission, candidates, requestcontrol.NewConfig(), "test-pool"),
		ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard()),
	})
	return picker
}

func header(key, value string) *configPb.HeaderValue {
	return &configPb.HeaderValue{Key: key, RawValue: []byte(value)}
}

// send runs one completion request and returns the immediate response, or nil when the request
// was routed. It is safe to call from any goroutine.
func (p *priorityClassPicker) send(ctx context.Context, headers ...*configPb.HeaderValue) (*extProcPb.ImmediateResponse, error) {
	stream := &replayProcessServer{
		ctx: log.IntoContext(ctx, logr.Discard()),
		reqs: []*extProcPb.ProcessingRequest{
			{Request: &extProcPb.ProcessingRequest_RequestHeaders{RequestHeaders: &extProcPb.HttpHeaders{
				Headers: &configPb.HeaderMap{Headers: append([]*configPb.HeaderValue{
					header(":method", "POST"),
					header(":path", reqcommon.PathCompletions),
				}, headers...)},
			}}},
			{Request: &extProcPb.ProcessingRequest_RequestBody{RequestBody: &extProcPb.HttpBody{
				Body: []byte(`{"model":"m","prompt":"hi"}`), EndOfStream: true,
			}}},
		},
	}
	err := p.server.Process(stream)
	for _, resp := range stream.sentResponses {
		if immediate := resp.GetImmediateResponse(); immediate != nil {
			return immediate, err
		}
	}
	return nil, err
}

func requestsTotal(class, fairnessID string) float64 {
	return testutil.ToFloat64(metrics.LlmdPriorityClassRequestsTotal.WithLabelValues(class, fairnessID))
}

func sheddableShedTotal(fairnessID string) float64 {
	return testutil.ToFloat64(metrics.LlmdPriorityClassShedTotal.WithLabelValues(metadata.PriorityClassSheddable, fairnessID))
}

func invalidTotal() float64 {
	return testutil.ToFloat64(metrics.LlmdPriorityClassUnknownTotal.WithLabelValues(metrics.PriorityClassUnknownReasonInvalid))
}

func requireSaturated429(t *testing.T, resp *extProcPb.ImmediateResponse) {
	t.Helper()
	require.NotNil(t, resp, "the request must be rejected")
	require.Equal(t, envoyTypePb.StatusCode_TooManyRequests, resp.GetStatus().GetCode())
	reasons := map[string]string{}
	for _, h := range resp.GetHeaders().GetSetHeaders() {
		reasons[h.GetHeader().GetKey()] = string(h.GetHeader().GetRawValue())
	}
	require.Equal(t, string(errcommon.RequestDroppedReasonSaturated), reasons[errcommon.RequestDroppedReasonHeaderKey])
}

// A free pool admits every request, so the scheduler sees the admission priority the header chose.
func TestPriorityClassContract_AdmissionPriority(t *testing.T) {
	const wireName = metadata.PriorityClassKey
	tests := []struct {
		name         string
		objective    string
		classHeaders []*configPb.HeaderValue
		want         scheduledRequest
		wantInvalid  bool
	}{
		{"sheddable_replaces_priority_10", objectivePriority10, []*configPb.HeaderValue{header(wireName, "sheddable")}, scheduledRequest{-1, "sheddable"}, false},
		{"header_name_is_case_insensitive", objectivePriority10, []*configPb.HeaderValue{header("X-LLM-D-Inference-Priority-Class", "sheddable")}, scheduledRequest{-1, "sheddable"}, false},
		{"critical_keeps_priority_minus_5", objectivePriorityMinus, []*configPb.HeaderValue{header(wireName, "critical")}, scheduledRequest{-5, "critical"}, false},
		{"missing_keeps_priority_minus_5", objectivePriorityMinus, nil, scheduledRequest{-5, "critical"}, false},
		{"unknown_word_keeps_priority_minus_5", objectivePriorityMinus, []*configPb.HeaderValue{header(wireName, "medium")}, scheduledRequest{-5, "critical"}, true},
		{"another_case_keeps_priority_minus_5", objectivePriorityMinus, []*configPb.HeaderValue{header(wireName, "Sheddable")}, scheduledRequest{-5, "critical"}, true},
		{"empty_keeps_priority_minus_5", objectivePriorityMinus, []*configPb.HeaderValue{header(wireName, "")}, scheduledRequest{-5, "critical"}, true},
		{"repeated_ending_in_critical_keeps_priority_minus_5", objectivePriorityMinus, []*configPb.HeaderValue{header(wireName, "sheddable"), header(wireName, "critical")}, scheduledRequest{-5, "critical"}, true},
		{"repeated_ending_in_sheddable_keeps_priority_minus_5", objectivePriorityMinus, []*configPb.HeaderValue{header(wireName, "critical"), header(wireName, "sheddable")}, scheduledRequest{-5, "critical"}, true},
		{"comma_joined_keeps_priority_minus_5", objectivePriorityMinus, []*configPb.HeaderValue{header(wireName, "sheddable, critical")}, scheduledRequest{-5, "critical"}, true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			picker := newPriorityClassPicker(t, false, 1)
			before := *picker.datastore.ObjectiveGet(tc.objective).Spec.Priority
			requestsBefore, invalidBefore := requestsTotal(tc.want.class, tc.name), invalidTotal()

			resp, err := picker.send(t.Context(), append(tc.classHeaders,
				header(metadata.ObjectiveKey, tc.objective), header(metadata.FlowFairnessIDKey, tc.name))...)

			require.NoError(t, err)
			require.Nil(t, resp)
			require.Equal(t, []scheduledRequest{tc.want}, picker.scheduler.requests())
			require.Equal(t, before, *picker.datastore.ObjectiveGet(tc.objective).Spec.Priority, "the InferenceObjective is not edited")
			require.Equal(t, requestsBefore+1, requestsTotal(tc.want.class, tc.name))
			wantInvalid := invalidBefore
			if tc.wantInvalid {
				wantInvalid++
			}
			require.Equal(t, wantInvalid, invalidTotal())
			require.Equal(t, 1, testutil.CollectAndCount(metrics.LlmdPriorityClassUnknownTotal), "reason=invalid is the only series")
		})
	}
}

func TestPriorityClassContract_SaturationWithoutFlowControl(t *testing.T) {
	sheddable := header(metadata.PriorityClassKey, "sheddable")
	objective := header(metadata.ObjectiveKey, objectivePriority10)

	t.Run("full_pool_rejects_without_queueing", func(t *testing.T) {
		const tenant = "legacy-full"
		shedBefore := sheddableShedTotal(tenant)
		picker := newPriorityClassPicker(t, false, 0)
		resp, err := picker.send(t.Context(), sheddable, objective, header(metadata.FlowFairnessIDKey, tenant))
		require.NoError(t, err)
		requireSaturated429(t, resp)
		require.Empty(t, picker.scheduler.requests())
		require.Equal(t, shedBefore+1, sheddableShedTotal(tenant))
	})

	t.Run("pool_with_room_admits", func(t *testing.T) {
		const tenant = "legacy-room"
		picker := newPriorityClassPicker(t, false, 1)
		resp, err := picker.send(t.Context(), sheddable, objective, header(metadata.FlowFairnessIDKey, tenant))
		require.NoError(t, err)
		require.Nil(t, resp)
		require.Len(t, picker.scheduler.requests(), 1)
		require.Zero(t, sheddableShedTotal(tenant))
	})
}

// The sheddable request is queued first, so only its band can put it behind the critical one.
func TestPriorityClassContract_FlowControlDispatchesCriticalFirst(t *testing.T) {
	picker := newPriorityClassPicker(t, true, 0)
	objective := header(metadata.ObjectiveKey, objectivePriority10)
	errs := make(chan error, 2)
	enqueue := func(class string, wantQueued uint64) {
		go func() {
			_, err := picker.send(t.Context(), header(metadata.PriorityClassKey, class), objective)
			errs <- err
		}()
		require.Eventually(t, func() bool {
			return picker.registry.Stats().Global.Len == wantQueued
		}, 5*time.Second, time.Millisecond)
	}
	enqueue("sheddable", 1)
	enqueue("critical", 2)
	require.Empty(t, picker.scheduler.requests(), "a full pool dispatches nothing")

	picker.detector.slots.Store(1)
	require.NoError(t, <-errs)
	require.Equal(t, []scheduledRequest{{10, "critical"}}, picker.scheduler.requests(), "the sheddable request is still queued")

	picker.detector.slots.Store(1)
	require.NoError(t, <-errs)
	require.Equal(t, []scheduledRequest{{10, "critical"}, {-1, "sheddable"}}, picker.scheduler.requests())
}

func TestPriorityClassContract_FlowControlAdmitsSheddableWithRoom(t *testing.T) {
	const tenant = "flow-control-room"
	previous := otel.GetTracerProvider()
	recorder := tracetest.NewSpanRecorder()
	provider := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(recorder))
	otel.SetTracerProvider(provider)
	t.Cleanup(func() { otel.SetTracerProvider(previous); _ = provider.Shutdown(context.Background()) })

	picker := newPriorityClassPicker(t, true, 1<<40)
	resp, err := picker.send(t.Context(), header(metadata.PriorityClassKey, "sheddable"),
		header(metadata.ObjectiveKey, objectivePriority10), header(metadata.FlowFairnessIDKey, tenant))
	require.NoError(t, err)
	require.Nil(t, resp)
	require.Equal(t, []scheduledRequest{{-1, "sheddable"}}, picker.scheduler.requests())
	require.Zero(t, sheddableShedTotal(tenant))

	var found bool
	for _, span := range recorder.Ended() {
		attrs := attribute.NewSet(span.Attributes()...)
		class, ok := attrs.Value(semconv.LLMDEPPPriorityClassKey)
		if !ok {
			continue
		}
		found = true
		prio, _ := attrs.Value("request_prio")
		require.Equal(t, int64(-1), prio.AsInt64())
		require.Equal(t, "sheddable", class.AsString())
	}
	require.True(t, found, "a span carries llm_d.epp.priority_class")
}

// Traffic with no class header keeps the outcomes of the priority rule that predates the header: a
// full pool rejects a negative priority and admits the rest at their objective priority.
func TestPriorityClassContract_MissingHeaderKeepsExistingAdmission(t *testing.T) {
	const tenant = "unstamped"
	sent := requestsTotal("critical", tenant)
	for _, tc := range []struct {
		name      string
		objective string
		freeSlots int64
		want      []scheduledRequest
	}{
		{"priority_10_with_room", objectivePriority10, 1, []scheduledRequest{{10, "critical"}}},
		{"priority_10_full", objectivePriority10, 0, []scheduledRequest{{10, "critical"}}},
		{"unset_objective_full", "", 0, []scheduledRequest{{0, "critical"}}},
		{"priority_minus_5_with_room", objectivePriorityMinus, 1, []scheduledRequest{{-5, "critical"}}},
		{"priority_minus_5_full", objectivePriorityMinus, 0, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			picker := newPriorityClassPicker(t, false, tc.freeSlots)
			resp, err := picker.send(t.Context(), header(metadata.ObjectiveKey, tc.objective), header(metadata.FlowFairnessIDKey, tenant))
			require.NoError(t, err)
			require.Equal(t, tc.want == nil, resp != nil)
			require.Equal(t, tc.want, picker.scheduler.requests())
			sent++
			require.Equal(t, sent, requestsTotal("critical", tenant))
		})
	}
}

func TestPriorityClassContract_DefaultTenantRates(t *testing.T) {
	const tenant = reqcommon.DefaultFairnessID
	critical, sheddable, shed := requestsTotal("critical", tenant), requestsTotal("sheddable", tenant), sheddableShedTotal(tenant)

	// One sheddable request is admitted, three are shed, and four requests are committed.
	picker := newPriorityClassPicker(t, false, 1)
	for range 4 {
		_, err := picker.send(t.Context(), header(metadata.PriorityClassKey, "sheddable"))
		require.NoError(t, err)
		_, err = picker.send(t.Context())
		require.NoError(t, err)
	}

	critical, sheddable, shed = requestsTotal("critical", tenant)-critical, requestsTotal("sheddable", tenant)-sheddable, sheddableShedTotal(tenant)-shed
	require.Equal(t, 0.5, critical/(critical+sheddable), "committed fraction")
	require.Equal(t, 0.75, shed/sheddable, "excess shed rate")
}
