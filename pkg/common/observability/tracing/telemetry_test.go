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

package tracing

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"net/http"
	"net/http/httptest"
	"os"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/go-logr/logr/funcr"
	"github.com/go-logr/logr/testr"
	"go.opentelemetry.io/contrib/instrumentation/net/http/otelhttp"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/propagation"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	semconv "go.opentelemetry.io/otel/semconv/v1.41.0"
	"go.opentelemetry.io/otel/trace"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/version"
)

const testServiceName = "llm-d-test"

func TestMain(m *testing.M) {
	// The first otel.SetErrorHandler call in a process permanently forwards the
	// default handler to its argument. Claim that call with a handler that outlives
	// every test, so a test restoring otel.GetErrorHandler() in cleanup does not
	// leave errors routed to a completed test's logger.
	otel.SetErrorHandler(otel.ErrorHandlerFunc(func(err error) { log.Print(err) }))
	// Tests that call InitTracing would otherwise filter scopes for every later test.
	os.Unsetenv("OTEL_TRACES_ENABLED_SCOPES")
	os.Exit(m.Run())
}

// clearEnv unsets keys for the duration of the test. t.Setenv records the original
// value so its cleanup restores it; the value it writes is discarded immediately.
func clearEnv(t *testing.T, keys ...string) {
	t.Helper()

	for _, key := range keys {
		if v, ok := os.LookupEnv(key); ok {
			t.Setenv(key, v)
			os.Unsetenv(key)
		}
	}
}

// attrValue returns the value of key in set, or "" when unset.
func attrValue(set *attribute.Set, key attribute.Key) string {
	v, ok := set.Value(key)
	if !ok {
		return ""
	}
	return v.AsString()
}

func TestNewResource(t *testing.T) {
	origBuildRef := version.BuildRef
	version.BuildRef = "test-build-ref"
	t.Cleanup(func() { version.BuildRef = origBuildRef })

	tests := []struct {
		name        string
		env         map[string]string
		wantService string
		wantExtra   map[attribute.Key]string
	}{
		{
			name:        "defaults when environment is empty",
			wantService: testServiceName,
		},
		{
			name:        "OTEL_SERVICE_NAME overrides the default",
			env:         map[string]string{"OTEL_SERVICE_NAME": "llm-d-epp"},
			wantService: "llm-d-epp",
		},
		{
			name:        "OTEL_RESOURCE_ATTRIBUTES service.name overrides the default",
			env:         map[string]string{"OTEL_RESOURCE_ATTRIBUTES": "service.name=from-attrs"},
			wantService: "from-attrs",
		},
		{
			name: "OTEL_SERVICE_NAME wins over OTEL_RESOURCE_ATTRIBUTES",
			env: map[string]string{
				"OTEL_SERVICE_NAME":        "from-service-name",
				"OTEL_RESOURCE_ATTRIBUTES": "service.name=from-attrs",
			},
			wantService: "from-service-name",
		},
		{
			name:        "OTEL_RESOURCE_ATTRIBUTES adds attributes alongside the defaults",
			env:         map[string]string{"OTEL_RESOURCE_ATTRIBUTES": "k8s.pod.name=epp-0,k8s.node.name=node-1"},
			wantService: testServiceName,
			wantExtra: map[attribute.Key]string{
				"k8s.pod.name":  "epp-0",
				"k8s.node.name": "node-1",
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			clearEnv(t, "OTEL_SERVICE_NAME", "OTEL_RESOURCE_ATTRIBUTES")
			for k, v := range tc.env {
				t.Setenv(k, v)
			}

			res, err := newResource(context.Background(), testServiceName)
			if err != nil {
				t.Fatalf("newResource() error = %v", err)
			}

			if res.SchemaURL() != semconv.SchemaURL {
				t.Errorf("schema URL = %q, want %q", res.SchemaURL(), semconv.SchemaURL)
			}

			set := res.Set()
			if got := attrValue(set, semconv.ServiceNameKey); got != tc.wantService {
				t.Errorf("service.name = %q, want %q", got, tc.wantService)
			}
			if got := attrValue(set, semconv.ServiceVersionKey); got != version.BuildRef {
				t.Errorf("service.version = %q, want %q", got, version.BuildRef)
			}
			for key, want := range tc.wantExtra {
				if got := attrValue(set, key); got != want {
					t.Errorf("%s = %q, want %q", key, got, want)
				}
			}
		})
	}
}

// resource.New reports a malformed OTEL_RESOURCE_ATTRIBUTES entry alongside a
// resource holding the entries it could parse. Tracing must keep that resource
// instead of failing, since InitTracing failing stops process startup.
func TestMalformedResourceAttributesDegradeRatherThanFail(t *testing.T) {
	clearEnv(t, "OTEL_SERVICE_NAME", "OTEL_RESOURCE_ATTRIBUTES", "OTEL_TRACES_EXPORTER")
	t.Setenv("OTEL_RESOURCE_ATTRIBUTES", "k8s.pod.name=epp-0,malformed,k8s.node.name=node-1")

	res, err := newResource(context.Background(), testServiceName)
	if err == nil {
		t.Fatal("newResource() error = nil, want the malformed entry reported")
	}

	set := res.Set()
	for key, want := range map[attribute.Key]string{
		"k8s.pod.name":  "epp-0",
		"k8s.node.name": "node-1",
		"service.name":  testServiceName,
	} {
		if got := attrValue(set, key); got != want {
			t.Errorf("%s = %q, want %q", key, got, want)
		}
	}

	origTP, origHandler, origProp := otel.GetTracerProvider(), otel.GetErrorHandler(), otel.GetTextMapPropagator()
	t.Cleanup(func() {
		otel.SetTracerProvider(origTP)
		otel.SetErrorHandler(origHandler)
		otel.SetTextMapPropagator(origProp)
	})

	shutdown, err := InitTracing(context.Background(), testr.New(t), testServiceName)
	if err != nil {
		t.Fatalf("InitTracing() error = %v, want startup to continue with the degraded resource", err)
	}
	t.Cleanup(func() {
		if err := shutdown(context.Background()); err != nil {
			t.Errorf("shutdown() error = %v", err)
		}
	})
}

// InitTracing must configure the SDK without writing to the process environment.
func TestInitTracingDoesNotMutateEnvironment(t *testing.T) {
	watched := []string{
		"OTEL_SERVICE_NAME",
		"OTEL_EXPORTER_OTLP_ENDPOINT",
		"OTEL_TRACES_EXPORTER",
		"OTEL_TRACES_SAMPLER",
		"OTEL_TRACES_SAMPLER_ARG",
	}
	clearEnv(t, watched...)

	origTP, origHandler, origProp := otel.GetTracerProvider(), otel.GetErrorHandler(), otel.GetTextMapPropagator()
	t.Cleanup(func() {
		otel.SetTracerProvider(origTP)
		otel.SetErrorHandler(origHandler)
		otel.SetTextMapPropagator(origProp)
	})

	shutdown, err := InitTracing(context.Background(), testr.New(t), testServiceName)
	if err != nil {
		t.Fatalf("InitTracing() error = %v", err)
	}
	t.Cleanup(func() {
		if err := shutdown(context.Background()); err != nil {
			t.Errorf("shutdown() error = %v", err)
		}
	})

	for _, key := range watched {
		if v, ok := os.LookupEnv(key); ok {
			t.Errorf("InitTracing set %s = %q, want unset", key, v)
		}
	}
}

func TestTracer(t *testing.T) {
	const (
		testBuildRef  = "test-build-ref"
		testCommitSHA = "test-commit-sha"
	)

	origBuildRef, origCommitSHA := version.BuildRef, version.CommitSHA
	version.BuildRef, version.CommitSHA = testBuildRef, testCommitSHA
	t.Cleanup(func() {
		version.BuildRef, version.CommitSHA = origBuildRef, origCommitSHA
	})

	recorder := tracetest.NewSpanRecorder()
	tp := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(recorder))
	origTP := otel.GetTracerProvider()
	otel.SetTracerProvider(tp)
	t.Cleanup(func() { otel.SetTracerProvider(origTP) })

	tests := []struct {
		name      string
		scope     []string
		wantScope string
	}{
		{name: "default scope", scope: nil, wantScope: instrumentationName},
		{name: "custom scope", scope: []string{"llm-d-router/pkg/epp/handlers"}, wantScope: "llm-d-router/pkg/epp/handlers"},
		{name: "empty scope falls back to default", scope: []string{""}, wantScope: instrumentationName},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			recorder.Reset()

			_, span := Tracer(tc.scope...).Start(context.Background(), "test-span")
			span.End()

			ended := recorder.Ended()
			if len(ended) != 1 {
				t.Fatalf("expected 1 recorded span, got %d", len(ended))
			}

			scope := ended[0].InstrumentationScope()
			if scope.Name != tc.wantScope {
				t.Errorf("scope name = %q, want %q", scope.Name, tc.wantScope)
			}
			if scope.Version != testBuildRef {
				t.Errorf("scope version = %q, want %q", scope.Version, testBuildRef)
			}

			commitSHA, ok := scope.Attributes.Value(attribute.Key("commit-sha"))
			if !ok {
				t.Fatal("commit-sha scope attribute not set")
			}
			if commitSHA.AsString() != testCommitSHA {
				t.Errorf("commit-sha = %q, want %q", commitSHA.AsString(), testCommitSHA)
			}
		})
	}
}

// samplerEnv are the variables newSampler reads. Each subtest starts from them
// unset so an inherited value cannot decide the result.
var samplerEnv = []string{"OTEL_TRACES_SAMPLER", "OTEL_TRACES_SAMPLER_ARG"}

func TestNewSampler(t *testing.T) {
	tests := []struct {
		name    string
		env     map[string]string
		want    sdktrace.Sampler
		wantErr bool
	}{
		{
			name: "unset defaults to a tenth of traces",
			want: sdktrace.ParentBased(sdktrace.TraceIDRatioBased(0.1)),
		},
		{
			name: "always_on",
			env:  map[string]string{"OTEL_TRACES_SAMPLER": "always_on"},
			want: sdktrace.AlwaysSample(),
		},
		{
			name: "always_off",
			env:  map[string]string{"OTEL_TRACES_SAMPLER": "always_off"},
			want: sdktrace.NeverSample(),
		},
		{
			name: "parentbased_always_on",
			env:  map[string]string{"OTEL_TRACES_SAMPLER": "parentbased_always_on"},
			want: sdktrace.ParentBased(sdktrace.AlwaysSample()),
		},
		{
			name: "parentbased_always_off",
			env:  map[string]string{"OTEL_TRACES_SAMPLER": "parentbased_always_off"},
			want: sdktrace.ParentBased(sdktrace.NeverSample()),
		},
		{
			name: "the sampler name is matched case-insensitively",
			env:  map[string]string{"OTEL_TRACES_SAMPLER": "Always_Off"},
			want: sdktrace.NeverSample(),
		},
		{
			name: "a mixed-case parent-based sampler name is accepted",
			env:  map[string]string{"OTEL_TRACES_SAMPLER": "ParentBased_Always_On"},
			want: sdktrace.ParentBased(sdktrace.AlwaysSample()),
		},
		{
			name: "traceidratio is not wrapped in a parent-based decorator",
			env:  map[string]string{"OTEL_TRACES_SAMPLER": "traceidratio", "OTEL_TRACES_SAMPLER_ARG": "0.25"},
			want: sdktrace.TraceIDRatioBased(0.25),
		},
		{
			name: "parentbased_traceidratio",
			env:  map[string]string{"OTEL_TRACES_SAMPLER": "parentbased_traceidratio", "OTEL_TRACES_SAMPLER_ARG": "0.5"},
			want: sdktrace.ParentBased(sdktrace.TraceIDRatioBased(0.5)),
		},
		{
			name: "ratio sampler without an argument keeps the default ratio",
			env:  map[string]string{"OTEL_TRACES_SAMPLER": "traceidratio"},
			want: sdktrace.TraceIDRatioBased(0.1),
		},
		{
			name: "the argument is ignored by samplers that take none",
			env:  map[string]string{"OTEL_TRACES_SAMPLER": "always_off", "OTEL_TRACES_SAMPLER_ARG": "nonsense"},
			want: sdktrace.NeverSample(),
		},
		{
			name:    "an unsupported sampler is reported",
			env:     map[string]string{"OTEL_TRACES_SAMPLER": "jaeger_remote"},
			want:    sdktrace.ParentBased(sdktrace.TraceIDRatioBased(0.1)),
			wantErr: true,
		},
		{
			name:    "an empty sampler is reported rather than treated as unset",
			env:     map[string]string{"OTEL_TRACES_SAMPLER": ""},
			want:    sdktrace.ParentBased(sdktrace.TraceIDRatioBased(0.1)),
			wantErr: true,
		},
		{
			name:    "an unparsable argument is reported and does not change the sampler shape",
			env:     map[string]string{"OTEL_TRACES_SAMPLER": "traceidratio", "OTEL_TRACES_SAMPLER_ARG": "0.1percent"},
			want:    sdktrace.TraceIDRatioBased(0.1),
			wantErr: true,
		},
		{
			name:    "an argument above one is reported instead of clamping to always-on",
			env:     map[string]string{"OTEL_TRACES_SAMPLER": "parentbased_traceidratio", "OTEL_TRACES_SAMPLER_ARG": "10"},
			want:    sdktrace.ParentBased(sdktrace.TraceIDRatioBased(0.1)),
			wantErr: true,
		},
		{
			name:    "a negative argument is reported instead of clamping to always-off",
			env:     map[string]string{"OTEL_TRACES_SAMPLER": "parentbased_traceidratio", "OTEL_TRACES_SAMPLER_ARG": "-1"},
			want:    sdktrace.ParentBased(sdktrace.TraceIDRatioBased(0.1)),
			wantErr: true,
		},
		{
			name: "the range bounds are accepted",
			env:  map[string]string{"OTEL_TRACES_SAMPLER": "parentbased_traceidratio", "OTEL_TRACES_SAMPLER_ARG": "1"},
			want: sdktrace.ParentBased(sdktrace.TraceIDRatioBased(1)),
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			clearEnv(t, samplerEnv...)
			for key, value := range tc.env {
				t.Setenv(key, value)
			}

			got, err := newSampler()
			if (err != nil) != tc.wantErr {
				t.Fatalf("newSampler() error = %v, wantErr %v", err, tc.wantErr)
			}
			if got.Description() != tc.want.Description() {
				t.Errorf("newSampler() = %s, want %s", got.Description(), tc.want.Description())
			}
		})
	}
}

// A rejected sampler configuration must not stop process startup, since sampling
// is a runtime knob rather than a precondition for serving traffic.
func TestInitTracingSurvivesRejectedSampler(t *testing.T) {
	clearEnv(t, append(samplerEnv, "OTEL_TRACES_EXPORTER")...)
	t.Setenv("OTEL_TRACES_SAMPLER", "parentbased_traceidratio")
	t.Setenv("OTEL_TRACES_SAMPLER_ARG", "not-a-ratio")

	origTP, origHandler, origProp := otel.GetTracerProvider(), otel.GetErrorHandler(), otel.GetTextMapPropagator()
	t.Cleanup(func() {
		otel.SetTracerProvider(origTP)
		otel.SetErrorHandler(origHandler)
		otel.SetTextMapPropagator(origProp)
	})

	shutdown, err := InitTracing(context.Background(), testr.New(t), testServiceName)
	if err != nil {
		t.Fatalf("InitTracing() error = %v, want startup to continue at the default ratio", err)
	}
	t.Cleanup(func() {
		if err := shutdown(context.Background()); err != nil {
			t.Errorf("shutdown() error = %v", err)
		}
	})
}

func TestTraceExporterType(t *testing.T) {
	tests := []struct {
		name    string
		env     *string
		want    string
		wantErr bool
	}{
		{name: "unset defaults to otlp", env: nil, want: "otlp"},
		{name: "otlp", env: ptr("otlp"), want: "otlp"},
		{name: "console", env: ptr("console"), want: "console"},
		{name: "none", env: ptr("none"), want: "none"},
		{name: "the exporter name is matched case-insensitively", env: ptr("NONE"), want: "none"},
		{name: "a mixed-case exporter name is accepted", env: ptr("Console"), want: "console"},
		{name: "an unrecognised value is reported", env: ptr("jaeger"), want: "otlp", wantErr: true},
		{name: "an empty value is reported rather than treated as unset", env: ptr(""), want: "otlp", wantErr: true},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			clearEnv(t, "OTEL_TRACES_EXPORTER")
			if tc.env != nil {
				t.Setenv("OTEL_TRACES_EXPORTER", *tc.env)
			}

			got, err := traceExporterType()
			if (err != nil) != tc.wantErr {
				t.Fatalf("traceExporterType() error = %v, wantErr %v", err, tc.wantErr)
			}
			if got != tc.want {
				t.Errorf("traceExporterType() = %q, want %q", got, tc.want)
			}
		})
	}
}

func ptr(s string) *string { return &s }

// newTraceExporter must build exactly the exporter it was asked for. The stdout
// exporter in particular must not be constructed for the otlp type.
func TestNewTraceExporter(t *testing.T) {
	clearEnv(t, otlpTransportEnv...)

	tests := []struct {
		exporterType string
		wantType     string
	}{
		{exporterType: "otlp", wantType: "*otlptrace.Exporter"},
		{exporterType: "console", wantType: "*stdouttrace.Exporter"},
	}

	for _, tc := range tests {
		t.Run(tc.exporterType, func(t *testing.T) {
			exporter, err := newTraceExporter(context.Background(), &errorHandler{logger: testr.New(t)}, tc.exporterType)
			if err != nil {
				t.Fatalf("newTraceExporter(%q) error = %v", tc.exporterType, err)
			}
			t.Cleanup(func() { _ = exporter.Shutdown(context.Background()) })

			if got := fmt.Sprintf("%T", exporter); got != tc.wantType {
				t.Errorf("newTraceExporter(%q) = %s, want %s", tc.exporterType, got, tc.wantType)
			}
		})
	}
}

func TestInitTextMapPropagator(t *testing.T) {
	orig := otel.GetTextMapPropagator()
	t.Cleanup(func() { otel.SetTextMapPropagator(orig) })

	InitTextMapPropagator()

	carrier := propagation.MapCarrier{
		"traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0c9902b7-01",
	}
	ctx := otel.GetTextMapPropagator().Extract(context.Background(), carrier)
	if !trace.SpanContextFromContext(ctx).IsValid() {
		t.Fatal("expected InitTextMapPropagator to install a working TraceContext propagator")
	}
}

// "none" registers no exporter while leaving span creation, sampling and
// propagation intact, so instrumented code and context propagation are unaffected
// by the decision not to export.
func TestNoneExporterStillCreatesSpans(t *testing.T) {
	clearEnv(t, "OTEL_TRACES_SAMPLER", "OTEL_TRACES_SAMPLER_ARG")
	t.Setenv("OTEL_TRACES_EXPORTER", "none")
	t.Setenv("OTEL_TRACES_SAMPLER", "always_on")

	origTP, origHandler, origProp := otel.GetTracerProvider(), otel.GetErrorHandler(), otel.GetTextMapPropagator()
	t.Cleanup(func() {
		otel.SetTracerProvider(origTP)
		otel.SetErrorHandler(origHandler)
		otel.SetTextMapPropagator(origProp)
	})

	shutdown, err := InitTracing(context.Background(), testr.New(t), testServiceName)
	if err != nil {
		t.Fatalf("InitTracing() error = %v", err)
	}
	t.Cleanup(func() {
		if err := shutdown(context.Background()); err != nil {
			t.Errorf("shutdown() error = %v", err)
		}
	})

	_, span := Tracer().Start(context.Background(), "none-exporter-span")
	if !span.SpanContext().IsValid() {
		t.Error("span context is not valid, want spans to still be created and propagated")
	}
	if !span.SpanContext().IsSampled() {
		t.Error("span is not sampled, want the sampler to be unaffected by the exporter")
	}
	span.End()
}

// "none" exports nothing, so the line naming the selected exporter is the only
// evidence that tracing initialised rather than failed silently.
func TestNoneExporterReportsSelection(t *testing.T) {
	clearEnv(t, "OTEL_TRACES_SAMPLER", "OTEL_TRACES_SAMPLER_ARG")
	t.Setenv("OTEL_TRACES_EXPORTER", "none")

	origTP, origHandler, origProp := otel.GetTracerProvider(), otel.GetErrorHandler(), otel.GetTextMapPropagator()
	t.Cleanup(func() {
		otel.SetTracerProvider(origTP)
		otel.SetErrorHandler(origHandler)
		otel.SetTextMapPropagator(origProp)
	})

	var logged []string
	logger := funcr.New(func(_, args string) {
		logged = append(logged, args)
	}, funcr.Options{})

	shutdown, err := InitTracing(context.Background(), logger, testServiceName)
	if err != nil {
		t.Fatalf("InitTracing() error = %v", err)
	}
	t.Cleanup(func() {
		if err := shutdown(context.Background()); err != nil {
			t.Errorf("shutdown() error = %v", err)
		}
	})

	for _, line := range logged {
		if strings.Contains(line, "init OTel trace exporter") && strings.Contains(line, exporterTypeNone) {
			return
		}
	}
	t.Errorf("logged %q, want the selected exporter type reported", logged)
}

// An exporter that cannot reach its collector fails the same way on every batch.
// The handler reports each distinct error once at Error, then repeats of it at most
// once per repeatedErrorInterval at Info with the count it held back.
func TestErrorHandlerThrottlesRepeatedErrors(t *testing.T) {
	const (
		refused  = "dial tcp 127.0.0.1:4317: connect: connection refused"
		refused6 = "dial tcp [::1]:4317: connect: connection refused"
		sampler  = "unsupported OTEL_TRACES_SAMPLER"
	)
	errLine := func(err string) string { return fmt.Sprintf("error %q %s", "trace error occurred", err) }
	repeatLine := func(err string, n int) string {
		return fmt.Sprintf("info(v%d) %q %s suppressed=%d", logging.DEFAULT, "trace error still occurring", err, n)
	}
	type event struct {
		err   string
		after time.Duration // since the first event
	}

	cases := []struct {
		name   string
		events []event
		want   []string
	}{
		{
			name:   "first error logs at error",
			events: []event{{refused, 0}},
			want:   []string{errLine(refused)},
		},
		{
			name:   "repeats inside the interval are held back",
			events: []event{{refused, 0}, {refused, time.Second}, {refused, time.Minute}},
			want:   []string{errLine(refused)},
		},
		{
			name: "a repeat after the interval logs at info with the held back count",
			events: []event{
				{refused, 0}, {refused, time.Second}, {refused, time.Minute},
				{refused, repeatedErrorInterval},
			},
			want: []string{errLine(refused), repeatLine(refused, 2)},
		},
		{
			name: "the interval restarts after a repeat is logged",
			events: []event{
				{refused, 0}, {refused, time.Minute}, {refused, repeatedErrorInterval},
				{refused, repeatedErrorInterval + time.Minute},
				{refused, 2*repeatedErrorInterval + time.Second},
			},
			want: []string{
				errLine(refused),
				repeatLine(refused, 1),
				repeatLine(refused, 1),
			},
		},
		{
			name:   "an error that stops for the interval logs at error again",
			events: []event{{refused, 0}, {refused, time.Second}, {refused, repeatedErrorInterval + time.Second}},
			want:   []string{errLine(refused), errLine(refused)},
		},
		{
			name:   "a different error logs at error right away",
			events: []event{{refused, 0}, {sampler, time.Second}},
			want:   []string{errLine(refused), errLine(sampler)},
		},
		{
			// localhost resolves to both loopback addresses, so the dial error
			// alternates between them against an absent collector.
			name: "alternating errors are each throttled",
			events: []event{
				{refused, 0}, {refused6, time.Second}, {refused, 2 * time.Second},
				{refused6, 3 * time.Second}, {refused, repeatedErrorInterval},
			},
			want: []string{
				errLine(refused),
				errLine(refused6),
				repeatLine(refused, 1),
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var got []string
			logger := funcr.NewJSON(func(obj string) {
				// funcr sets "level" only on Info entries, so its absence marks an
				// Error call: the only kind a zap logger attaches a stack trace to.
				var entry struct {
					Level      *int   `json:"level"`
					Msg        string `json:"msg"`
					Error      string `json:"error"`
					Suppressed *int   `json:"suppressed"`
				}
				if err := json.Unmarshal([]byte(obj), &entry); err != nil {
					t.Fatalf("decode log entry %q: %v", obj, err)
				}
				if entry.Level == nil {
					got = append(got, fmt.Sprintf("error %q %s", entry.Msg, entry.Error))
					return
				}
				suppressed := "<missing>"
				if entry.Suppressed != nil {
					suppressed = strconv.Itoa(*entry.Suppressed)
				}
				got = append(got, fmt.Sprintf("info(v%d) %q %s suppressed=%s", *entry.Level, entry.Msg, entry.Error, suppressed))
			}, funcr.Options{Verbosity: logging.DEBUG})

			start := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
			var now time.Time
			h := &errorHandler{logger: logger, now: func() time.Time { return now }}
			for _, e := range tc.events {
				now = start.Add(e.after)
				h.Handle(errors.New(e.err))
			}

			if !slices.Equal(got, tc.want) {
				t.Errorf("logged\n  %q\nwant\n  %q", got, tc.want)
			}
		})
	}
}

func TestTracerEnabledScopes(t *testing.T) {
	const (
		scopeA = "llm-d-router/pkg/epp/handlers"
		scopeB = "llm-d-router/pkg/epp/scheduling"
		scopeC = "llm-d-router/pkg/kvcache"
	)
	clearEnv(t, "OTEL_TRACES_SAMPLER", "OTEL_TRACES_SAMPLER_ARG")
	t.Setenv("OTEL_TRACES_EXPORTER", "none")

	// Subtests share one recorder and mutate process globals; never call t.Parallel here.
	recorder := tracetest.NewSpanRecorder()
	tp := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(recorder))
	origTP, origHandler, origProp := otel.GetTracerProvider(), otel.GetErrorHandler(), otel.GetTextMapPropagator()
	t.Cleanup(func() {
		enabledScopes.Store(nil)
		otel.SetTracerProvider(origTP)
		otel.SetErrorHandler(origHandler)
		otel.SetTextMapPropagator(origProp)
		_ = tp.Shutdown(context.Background())
	})

	// initScopes runs InitTracing with env as OTEL_TRACES_ENABLED_SCOPES (nil unsets
	// it), then points the global provider at the shared recorder.
	initScopes := func(t *testing.T, env *string) {
		t.Helper()
		clearEnv(t, "OTEL_TRACES_ENABLED_SCOPES")
		if env != nil {
			t.Setenv("OTEL_TRACES_ENABLED_SCOPES", *env)
		}
		shutdown, err := InitTracing(t.Context(), testr.New(t), testServiceName)
		if err != nil {
			t.Fatalf("InitTracing() error = %v", err)
		}
		t.Cleanup(func() { _ = shutdown(context.Background()) })
		otel.SetTracerProvider(tp)
		recorder.Reset()
	}

	tests := []struct {
		name    string
		env     *string // nil leaves OTEL_TRACES_ENABLED_SCOPES unset
		scope   string
		wantRec bool
	}{
		{name: "unset_records_every_scope", env: nil, scope: scopeA, wantRec: true},
		{name: "empty_records_every_scope", env: ptr(""), scope: scopeA, wantRec: true},
		{name: "listed_scope_records", env: ptr(scopeA), scope: scopeA, wantRec: true},
		{name: "unlisted_scope_records_nothing", env: ptr(scopeB), scope: scopeA, wantRec: false},
		{name: "reinit_with_unset_records_every_scope", env: nil, scope: scopeA, wantRec: true},
		{name: "scope_names_match_case_sensitively", env: ptr(strings.ToUpper(scopeA)), scope: scopeA, wantRec: false},
		{name: "whitespace_around_entries_is_trimmed", env: ptr(" " + scopeB + " , " + scopeA + " "), scope: scopeA, wantRec: true},
		{name: "default_scope_is_filtered_like_any_other", env: ptr(scopeA), scope: "", wantRec: false},
		{name: "default_scope_records_when_listed", env: ptr(instrumentationName), scope: "", wantRec: true},
		{name: "whitespace_only_records_every_scope", env: ptr("   "), scope: scopeA, wantRec: true},
		{name: "separators_only_records_every_scope", env: ptr(" , ,"), scope: scopeA, wantRec: true},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			initScopes(t, tc.env)

			_, span := Tracer(tc.scope).Start(t.Context(), "test-span")
			span.End()

			if got := len(recorder.Ended()) == 1; got != tc.wantRec {
				t.Errorf("span recorded = %v, want %v", got, tc.wantRec)
			}
		})
	}

	remote := trace.NewSpanContext(trace.SpanContextConfig{
		TraceID:    trace.TraceID{0x0a, 0xf7, 0x65, 0x19, 0x16, 0xcd, 0x43, 0xdd, 0x84, 0x48, 0xeb, 0x21, 0x1c, 0x80, 0x31, 0x9c},
		SpanID:     trace.SpanID{0xb7, 0xad, 0x6b, 0x71, 0x69, 0x20, 0x33, 0x31},
		TraceFlags: trace.FlagsSampled,
		Remote:     true,
	})
	nestedTests := []struct {
		name     string
		remote   bool
		excluded []func() trace.Tracer // started in order between the parent and the leaf
	}{
		{name: "one_excluded_scope_under_local_parent", excluded: []func() trace.Tracer{func() trace.Tracer { return Tracer(scopeB) }}},
		{name: "two_excluded_scopes_under_local_parent", excluded: []func() trace.Tracer{func() trace.Tracer { return Tracer(scopeB) }, func() trace.Tracer { return Tracer(scopeC) }}},
		{name: "two_excluded_scopes_under_remote_parent", remote: true, excluded: []func() trace.Tracer{func() trace.Tracer { return Tracer(scopeB) }, func() trace.Tracer { return Tracer(scopeC) }}},
		{name: "zero_arg_tracer_excluded_under_local_parent", excluded: []func() trace.Tracer{func() trace.Tracer { return Tracer() }, func() trace.Tracer { return Tracer(scopeB) }}},
		{name: "zero_arg_tracer_excluded_under_remote_parent", remote: true, excluded: []func() trace.Tracer{func() trace.Tracer { return Tracer() }, func() trace.Tracer { return Tracer(scopeB) }}},
	}
	for _, tc := range nestedTests {
		t.Run(tc.name, func(t *testing.T) {
			initScopes(t, ptr(scopeA))

			ctx := trace.ContextWithRemoteSpanContext(t.Context(), remote)
			wantParent := remote
			var root trace.Span
			if !tc.remote {
				ctx, root = Tracer(scopeA).Start(t.Context(), "root")
				wantParent = root.SpanContext()
			}
			for _, tracer := range tc.excluded {
				var span trace.Span
				ctx, span = tracer().Start(ctx, "excluded") //nolint:fatcontext // nesting is what this test checks
				defer span.End()
			}

			got := trace.SpanFromContext(ctx)
			if got.IsRecording() {
				t.Fatal("excluded scope exposed a recording span")
			}
			ps, ok := got.(providerSpan)
			if !ok {
				t.Fatalf("context span is %T, want providerSpan so otelhttp children still record", got)
			}
			if _, nested := ps.Span.(providerSpan); nested {
				t.Error("providerSpan wrapped another providerSpan")
			}
			if ps.TracerProvider() != trace.TracerProvider(tp) {
				t.Errorf("context span provider = %T, want the SDK provider", ps.TracerProvider())
			}

			_, leaf := Tracer(scopeA).Start(ctx, "leaf")
			leaf.End()
			if root != nil {
				root.End()
			}

			var leafParent trace.SpanContext
			for _, s := range recorder.Ended() {
				if s.Name() == "excluded" {
					t.Error("excluded span was recorded")
				}
				if s.Name() == "leaf" {
					leafParent = s.Parent()
				}
			}
			if leafParent.SpanID() != wantParent.SpanID() || leafParent.TraceID() != wantParent.TraceID() {
				t.Errorf("leaf parent = %s/%s, want %s/%s",
					leafParent.TraceID(), leafParent.SpanID(), wantParent.TraceID(), wantParent.SpanID())
			}
		})
	}
	t.Run("http_client_span_records_under_excluded_scope", func(t *testing.T) {
		initScopes(t, ptr(scopeA))

		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.WriteHeader(http.StatusOK)
		}))
		t.Cleanup(srv.Close)

		ctx, root := Tracer(scopeA).Start(t.Context(), "root")
		ctx, excluded := Tracer(scopeB).Start(ctx, "excluded")

		req, err := http.NewRequestWithContext(ctx, http.MethodGet, srv.URL, nil)
		if err != nil {
			t.Fatal(err)
		}
		client := &http.Client{Transport: otelhttp.NewTransport(http.DefaultTransport)}
		resp, err := client.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		excluded.End()
		root.End()

		ended := recorder.Ended()
		var rootSC trace.SpanContext
		var clientSpan sdktrace.ReadOnlySpan
		clientSpans := 0
		for _, s := range ended {
			switch {
			case s.Name() == "root":
				rootSC = s.SpanContext()
			case s.SpanKind() == trace.SpanKindClient:
				clientSpan = s
				clientSpans++
			}
		}
		if len(ended) != 2 || clientSpans != 1 {
			t.Fatalf("recorded %d spans with %d client spans, want 2 spans and exactly 1 client span", len(ended), clientSpans)
		}
		if !rootSC.IsValid() {
			t.Fatal("root span missing from the recorder")
		}
		if got := clientSpan.Parent(); got.SpanID() != rootSC.SpanID() || got.TraceID() != rootSC.TraceID() {
			t.Errorf("client span parent = %s/%s, want root %s/%s",
				got.TraceID(), got.SpanID(), rootSC.TraceID(), rootSC.SpanID())
		}
	})
	t.Run("http_client_span_records_under_excluded_scope_with_remote_parent", func(t *testing.T) {
		initScopes(t, ptr(scopeA))

		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.WriteHeader(http.StatusOK)
		}))
		t.Cleanup(srv.Close)

		ctx := trace.ContextWithRemoteSpanContext(t.Context(), remote)
		ctx, excluded := Tracer(scopeB).Start(ctx, "excluded")

		req, err := http.NewRequestWithContext(ctx, http.MethodGet, srv.URL, nil)
		if err != nil {
			t.Fatal(err)
		}
		client := &http.Client{Transport: otelhttp.NewTransport(http.DefaultTransport)}
		resp, err := client.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		excluded.End()

		ended := recorder.Ended()
		if len(ended) != 1 || ended[0].SpanKind() != trace.SpanKindClient {
			t.Fatalf("recorded %d spans, want 1 otelhttp client span", len(ended))
		}
		if got := ended[0].Parent(); got.SpanID() != remote.SpanID() || got.TraceID() != remote.TraceID() {
			t.Errorf("client span parent = %s/%s, want remote %s/%s",
				got.TraceID(), got.SpanID(), remote.TraceID(), remote.SpanID())
		}
	})
}
