/*
Copyright 2025 The llm-d Authors.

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

package scheduling

import (
	"context"
	"reflect"
	"testing"

	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"go.opentelemetry.io/otel/trace"
	k8stypes "k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/observability/semconv"
	"github.com/llm-d/llm-d-router/pkg/common/observability/tracing"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

// setupPickerSpanRecorder installs an in-memory span recorder as the global
// tracer provider and returns it, restoring the previous provider on cleanup.
func setupPickerSpanRecorder(t *testing.T) *tracetest.SpanRecorder {
	t.Helper()
	recorder := tracetest.NewSpanRecorder()
	tp := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(recorder))
	origTP := otel.GetTracerProvider()
	otel.SetTracerProvider(tp)
	t.Cleanup(func() { otel.SetTracerProvider(origTP) })
	return recorder
}

func findPickerSpans(spans []sdktrace.ReadOnlySpan, name string) []sdktrace.ReadOnlySpan {
	var out []sdktrace.ReadOnlySpan
	for _, s := range spans {
		if s.Name() == name {
			out = append(out, s)
		}
	}
	return out
}

func pickerSpanAttributes(span sdktrace.ReadOnlySpan) map[attribute.Key]attribute.Value {
	attrs := make(map[attribute.Key]attribute.Value)
	for _, kv := range span.Attributes() {
		attrs[kv.Key] = kv.Value
	}
	return attrs
}

func newWeightedScores(names ...string) ([]fwksched.Endpoint, []fwksched.ScoredEndpoint) {
	endpoints := make([]fwksched.Endpoint, len(names))
	storage := make([]fwksched.ScoredEndpoint, len(names))
	for i, name := range names {
		endpoints[i] = fwksched.NewEndpoint(
			&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: name}}, nil, nil)
		storage[i].Score = float64(i)
	}
	return endpoints, storage
}

// fakePicker returns the named candidates in order when pickNames is set,
// otherwise the first selected candidates as targets, or a nil result when
// nilResult is set, and optionally emits a child span from its context.
type fakePicker struct {
	typedName fwkplugin.TypedName
	selected  int
	pickNames []string
	nilResult bool
	emitChild bool
}

var _ fwksched.Picker = &fakePicker{}

func (f *fakePicker) TypedName() fwkplugin.TypedName { return f.typedName }

func (f *fakePicker) Pick(ctx context.Context, scoredPods []*fwksched.ScoredEndpoint) *fwksched.ProfileRunResult {
	if f.emitChild {
		_, span := otel.Tracer("test").Start(ctx, "inner_picker_span")
		span.End()
	}
	if f.nilResult {
		return nil
	}
	if len(f.pickNames) > 0 {
		byName := make(map[string]fwksched.Endpoint, len(scoredPods))
		for _, se := range scoredPods {
			byName[se.GetMetadata().ID.Name] = se.Endpoint
		}
		targets := make([]fwksched.Endpoint, 0, len(f.pickNames))
		for _, name := range f.pickNames {
			if ep, ok := byName[name]; ok {
				targets = append(targets, ep)
			}
		}
		return &fwksched.ProfileRunResult{TargetEndpoints: targets}
	}
	targets := make([]fwksched.Endpoint, 0, f.selected)
	for i := 0; i < f.selected && i < len(scoredPods); i++ {
		targets = append(targets, scoredPods[i].Endpoint)
	}
	return &fwksched.ProfileRunResult{TargetEndpoints: targets}
}

func TestRunPickerPluginSingleSpan(t *testing.T) {
	recorder := setupPickerSpanRecorder(t)

	picker := &fakePicker{typedName: fwkplugin.TypedName{Type: "max-score", Name: "instance-a"}, selected: 1}
	profile := NewSchedulerProfile().WithPicker(picker)
	endpoints, storage := newWeightedScores("pod1", "pod2", "pod3")

	ctx, root := otel.Tracer("test").Start(context.Background(), "root")
	result := profile.runPickerPlugin(ctx, log.FromContext(ctx), tracing.Tracer(TracerScope), &datalayer.ScopeBuffer{}, true, &fwksched.InferenceRequest{TargetModel: "m1", Headers: map[string]string{reqcommon.RequestIDHeaderKey: "r1"}}, endpoints, storage)
	root.End()

	if result == nil || len(result.TargetEndpoints) != 1 {
		t.Fatalf("runPickerPlugin returned %v, want 1 target", result)
	}

	spans := findPickerSpans(recorder.Ended(), "pick_endpoints")
	if len(spans) != 1 {
		t.Fatalf("got %d pick_endpoints spans, want 1", len(spans))
	}
	span := spans[0]
	if span.SpanKind() != trace.SpanKindInternal {
		t.Errorf("span kind = %v, want Internal", span.SpanKind())
	}
	if span.Parent().SpanID() != root.SpanContext().SpanID() {
		t.Errorf("parent span ID = %v, want root %v", span.Parent().SpanID(), root.SpanContext().SpanID())
	}

	attrs := pickerSpanAttributes(span)
	for _, tc := range []struct {
		key  attribute.Key
		want string
	}{
		{semconv.GenAIRequestModelKey, "m1"},
		{semconv.GenAIRequestIDKey, "r1"},
	} {
		if got := attrs[tc.key].AsString(); got != tc.want {
			t.Errorf("%s = %q, want %q", tc.key, got, tc.want)
		}
	}
	if got := attrs[semconv.LLMDEPPPickerCandidateEndpointsKey].AsInt64(); got != 3 {
		t.Errorf("candidate_endpoints = %d, want 3", got)
	}
	// newWeightedScores assigns score i to the i-th name, so the span records
	// candidates highest score first.
	if got, want := attrs[semconv.LLMDEPPPickerTopEndpointsKey].AsStringSlice(), []string{"/pod3", "/pod2", "/pod1"}; !reflect.DeepEqual(got, want) {
		t.Errorf("top_endpoints = %v, want %v", got, want)
	}
	if got, want := attrs[semconv.LLMDEPPPickerTopScoresKey].AsFloat64Slice(), []float64{2, 1, 0}; !reflect.DeepEqual(got, want) {
		t.Errorf("top_scores = %v, want %v", got, want)
	}
	if got, want := attrs[semconv.LLMDEPPPickerTargetEndpointsKey].AsStringSlice(), []string{result.TargetEndpoints[0].GetMetadata().ID.String()}; !reflect.DeepEqual(got, want) {
		t.Errorf("target_endpoints = %v, want %v", got, want)
	}
}

func TestRunPickerPluginTopScoresCapped(t *testing.T) {
	recorder := setupPickerSpanRecorder(t)

	picker := &fakePicker{typedName: fwkplugin.TypedName{Type: "max-score", Name: "multi"}, selected: 2}
	profile := NewSchedulerProfile().WithPicker(picker)
	// Seven candidates (scores 0..6) exceed the cap of five.
	endpoints, storage := newWeightedScores("pod1", "pod2", "pod3", "pod4", "pod5", "pod6", "pod7")

	ctx, root := otel.Tracer("test").Start(context.Background(), "root")
	profile.runPickerPlugin(ctx, log.FromContext(ctx), tracing.Tracer(TracerScope), &datalayer.ScopeBuffer{}, true, &fwksched.InferenceRequest{}, endpoints, storage)
	root.End()

	spans := findPickerSpans(recorder.Ended(), "pick_endpoints")
	if len(spans) != 1 {
		t.Fatalf("got %d pick_endpoints spans, want 1", len(spans))
	}
	attrs := pickerSpanAttributes(spans[0])
	if got, want := attrs[semconv.LLMDEPPPickerTopEndpointsKey].AsStringSlice(), []string{"/pod7", "/pod6", "/pod5", "/pod4", "/pod3"}; !reflect.DeepEqual(got, want) {
		t.Errorf("top_endpoints = %v, want the 5 highest-scoring %v", got, want)
	}
	if got, want := attrs[semconv.LLMDEPPPickerTopScoresKey].AsFloat64Slice(), []float64{6, 5, 4, 3, 2}; !reflect.DeepEqual(got, want) {
		t.Errorf("top_scores = %v, want %v", got, want)
	}
}

func TestRunPickerPluginNilResult(t *testing.T) {
	recorder := setupPickerSpanRecorder(t)

	picker := &fakePicker{typedName: fwkplugin.TypedName{Type: "noop-picker", Name: "noop"}, nilResult: true}
	profile := NewSchedulerProfile().WithPicker(picker)
	endpoints, storage := newWeightedScores("pod1", "pod2")

	ctx, root := otel.Tracer("test").Start(context.Background(), "root")
	result := profile.runPickerPlugin(ctx, log.FromContext(ctx), tracing.Tracer(TracerScope), &datalayer.ScopeBuffer{}, true, &fwksched.InferenceRequest{}, endpoints, storage)
	root.End()

	if result != nil {
		t.Fatalf("runPickerPlugin returned %v, want nil", result)
	}
	spans := findPickerSpans(recorder.Ended(), "pick_endpoints")
	if len(spans) != 1 {
		t.Fatalf("got %d pick_endpoints spans, want 1 (span must end on nil result)", len(spans))
	}
	// Scores are captured from the candidates before Pick, so they are recorded
	// even when the picker selects nothing.
	attrs := pickerSpanAttributes(spans[0])
	if got, want := attrs[semconv.LLMDEPPPickerTopScoresKey].AsFloat64Slice(), []float64{1, 0}; !reflect.DeepEqual(got, want) {
		t.Errorf("top_scores = %v, want %v", got, want)
	}
	if _, ok := attrs[semconv.LLMDEPPPickerTargetEndpointsKey]; ok {
		t.Errorf("%s set when picker returned nil", semconv.LLMDEPPPickerTargetEndpointsKey)
	}
}

func TestRunPickerPluginNestsDelegateSpan(t *testing.T) {
	recorder := setupPickerSpanRecorder(t)

	picker := &fakePicker{typedName: fwkplugin.TypedName{Type: "child", Name: "c"}, selected: 1, emitChild: true}
	profile := NewSchedulerProfile().WithPicker(picker)
	endpoints, storage := newWeightedScores("pod1")

	ctx, root := otel.Tracer("test").Start(context.Background(), "root")
	profile.runPickerPlugin(ctx, log.FromContext(ctx), tracing.Tracer(TracerScope), &datalayer.ScopeBuffer{}, true, &fwksched.InferenceRequest{}, endpoints, storage)
	root.End()

	outer := findPickerSpans(recorder.Ended(), "pick_endpoints")
	inner := findPickerSpans(recorder.Ended(), "inner_picker_span")
	if len(outer) != 1 || len(inner) != 1 {
		t.Fatalf("got %d pick_endpoints and %d inner spans, want 1 each", len(outer), len(inner))
	}
	if inner[0].Parent().SpanID() != outer[0].SpanContext().SpanID() {
		t.Errorf("inner span parent = %v, want pick_endpoints span %v",
			inner[0].Parent().SpanID(), outer[0].SpanContext().SpanID())
	}
}

func TestRunPickerPluginOmitsEmptyGenAI(t *testing.T) {
	recorder := setupPickerSpanRecorder(t)

	picker := &fakePicker{typedName: fwkplugin.TypedName{Type: "p", Name: "n"}, selected: 1}
	profile := NewSchedulerProfile().WithPicker(picker)
	endpoints, storage := newWeightedScores("pod1")

	ctx, root := otel.Tracer("test").Start(context.Background(), "root")
	profile.runPickerPlugin(ctx, log.FromContext(ctx), tracing.Tracer(TracerScope), &datalayer.ScopeBuffer{}, true, &fwksched.InferenceRequest{}, endpoints, storage)
	root.End()

	spans := findPickerSpans(recorder.Ended(), "pick_endpoints")
	if len(spans) != 1 {
		t.Fatalf("got %d pick_endpoints spans, want 1", len(spans))
	}
	attrs := pickerSpanAttributes(spans[0])
	if _, ok := attrs[semconv.GenAIRequestModelKey]; ok {
		t.Errorf("%s set for empty TargetModel", semconv.GenAIRequestModelKey)
	}
	if _, ok := attrs[semconv.GenAIRequestIDKey]; ok {
		t.Errorf("%s set without x-request-id", semconv.GenAIRequestIDKey)
	}
}

func TestRunPickerPluginTargetEndpointsFollowsPickOrder(t *testing.T) {
	recorder := setupPickerSpanRecorder(t)

	picker := &fakePicker{
		typedName: fwkplugin.TypedName{Type: "weighted-random", Name: "wr"},
		pickNames: []string{"pod1", "pod2"},
	}
	profile := NewSchedulerProfile().WithPicker(picker)
	// pod3 has the highest score (2), while the picker chooses pod1 then pod2.
	endpoints, storage := newWeightedScores("pod1", "pod2", "pod3")

	ctx, root := otel.Tracer("test").Start(context.Background(), "root")
	profile.runPickerPlugin(ctx, log.FromContext(ctx), tracing.Tracer(TracerScope), &datalayer.ScopeBuffer{}, true, &fwksched.InferenceRequest{}, endpoints, storage)
	root.End()

	spans := findPickerSpans(recorder.Ended(), "pick_endpoints")
	if len(spans) != 1 {
		t.Fatalf("got %d pick_endpoints spans, want 1", len(spans))
	}
	attrs := pickerSpanAttributes(spans[0])
	if got, want := attrs[semconv.LLMDEPPPickerTopEndpointsKey].AsStringSlice(), []string{"/pod3", "/pod2", "/pod1"}; !reflect.DeepEqual(got, want) {
		t.Errorf("top_endpoints = %v, want %v", got, want)
	}
	if got, want := attrs[semconv.LLMDEPPPickerTargetEndpointsKey].AsStringSlice(), []string{"/pod1", "/pod2"}; !reflect.DeepEqual(got, want) {
		t.Errorf("target_endpoints = %v, want %v", got, want)
	}
}

func TestRunPickerPluginOmitsEmptyTargetEndpoints(t *testing.T) {
	recorder := setupPickerSpanRecorder(t)

	picker := &fakePicker{typedName: fwkplugin.TypedName{Type: "empty", Name: "empty"}, selected: 0}
	profile := NewSchedulerProfile().WithPicker(picker)
	endpoints, storage := newWeightedScores("pod1")

	ctx, root := otel.Tracer("test").Start(context.Background(), "root")
	profile.runPickerPlugin(ctx, log.FromContext(ctx), tracing.Tracer(TracerScope), &datalayer.ScopeBuffer{}, true, &fwksched.InferenceRequest{}, endpoints, storage)
	root.End()

	spans := findPickerSpans(recorder.Ended(), "pick_endpoints")
	if len(spans) != 1 {
		t.Fatalf("got %d pick_endpoints spans, want 1", len(spans))
	}
	attrs := pickerSpanAttributes(spans[0])
	if _, ok := attrs[semconv.LLMDEPPPickerTargetEndpointsKey]; ok {
		t.Errorf("%s set when picker returned empty TargetEndpoints", semconv.LLMDEPPPickerTargetEndpointsKey)
	}
}
