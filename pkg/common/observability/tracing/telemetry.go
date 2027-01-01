/*
Copyright 2025 The Kubernetes Authors.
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

package tracing

import (
	"context"
	"errors"
	"fmt"
	"os"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/go-logr/logr"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/exporters/otlp/otlptrace/otlptracegrpc"
	"go.opentelemetry.io/otel/exporters/otlp/otlptrace/otlptracehttp"
	"go.opentelemetry.io/otel/exporters/stdout/stdouttrace"
	"go.opentelemetry.io/otel/propagation"
	"go.opentelemetry.io/otel/sdk/resource"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	semconv "go.opentelemetry.io/otel/semconv/v1.41.0"
	"go.opentelemetry.io/otel/trace"
	"go.opentelemetry.io/otel/trace/noop"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/version"
)

// repeatedErrorInterval is how often an error the handler has already logged is
// logged again. An exporter that cannot reach its collector fails the same way on
// every batch, every few seconds, for as long as the process runs.
const repeatedErrorInterval = 5 * time.Minute

// maxTrackedErrors bounds how many distinct messages the handler remembers. Past it
// the handler forgets them all, so each logs at Error once more.
const maxTrackedErrors = 32

type errorHandler struct {
	logger logr.Logger
	now    func() time.Time // time.Now when nil

	mu   sync.Mutex
	seen map[string]*errorRepeat
}

type errorRepeat struct {
	lastLogged time.Time
	lastSeen   time.Time
	suppressed int
}

// Handle logs the first occurrence of each error at Error. Repeats of it are held
// back and logged at most once per repeatedErrorInterval, at Info and without a
// stack trace, with the number held back since the last one. An error that has not
// occurred for repeatedErrorInterval logs at Error again.
func (h *errorHandler) Handle(err error) {
	if err == nil {
		return
	}
	now := time.Now
	if h.now != nil {
		now = h.now
	}
	msg := err.Error()

	h.mu.Lock()
	defer h.mu.Unlock()

	t := now()
	r, ok := h.seen[msg]
	if !ok || t.Sub(r.lastSeen) >= repeatedErrorInterval {
		if !ok && (h.seen == nil || len(h.seen) >= maxTrackedErrors) {
			h.seen = make(map[string]*errorRepeat)
		}
		h.seen[msg] = &errorRepeat{lastLogged: t, lastSeen: t}
		h.logger.V(logging.DEFAULT).Error(err, "trace error occurred")
		return
	}

	r.lastSeen = t
	if t.Sub(r.lastLogged) < repeatedErrorInterval {
		r.suppressed++
		return
	}
	h.logger.V(logging.DEFAULT).Info("trace error still occurring", "error", msg, "suppressed", r.suppressed)
	r.lastLogged, r.suppressed = t, 0
}

// InitTextMapPropagator installs W3C trace context and baggage propagators.
// Processes call this at startup so extract/inject work when span export is disabled.
func InitTextMapPropagator() {
	otel.SetTextMapPropagator(propagation.NewCompositeTextMapPropagator(propagation.TraceContext{}, propagation.Baggage{}))
}

func InitTracing(ctx context.Context, logger logr.Logger, defaultServiceName string) (func(context.Context) error, error) {
	logger = logger.WithName("trace")
	loggerWrap := &errorHandler{logger: logger}

	// resource.New reports malformed OTEL_RESOURCE_ATTRIBUTES entries alongside a
	// resource holding everything it could parse. Tracing degrades to that resource
	// rather than stopping process startup.
	res, err := newResource(ctx, defaultServiceName)
	if err != nil {
		loggerWrap.Handle(fmt.Errorf("%s: %v", "build trace resource degraded", err))
	}

	exporterType, err := traceExporterType()
	if err != nil {
		loggerWrap.Handle(fmt.Errorf("trace exporter configuration degraded: %w", err))
	}

	sampler, err := newSampler()
	if err != nil {
		loggerWrap.Handle(fmt.Errorf("trace sampler configuration degraded: %w", err))
	}

	opt := []sdktrace.TracerProviderOption{
		sdktrace.WithSampler(sampler),
		sdktrace.WithResource(res),
		sdktrace.WithSpanProcessor(NewRequestAttributionProcessor()),
	}

	// "none" skips the exporter batcher. The attribution processor above still runs.
	if exporterType == exporterTypeNone {
		logger.Info("init OTel trace exporter", "type", exporterType)
	} else {
		traceExporter, err := newTraceExporter(ctx, loggerWrap, exporterType)
		if err != nil {
			loggerWrap.Handle(fmt.Errorf("%s: %v", "init trace exporter failed", err))
			return nil, err
		}
		opt = append(opt, sdktrace.WithBatcher(validUTF8Exporter{SpanExporter: traceExporter}))
	}

	enabledScopes.Store(parseEnabledScopes(os.Getenv("OTEL_TRACES_ENABLED_SCOPES")))
	tracerProvider := sdktrace.NewTracerProvider(opt...)
	otel.SetTracerProvider(tracerProvider)
	InitTextMapPropagator()
	otel.SetErrorHandler(loggerWrap)

	return tracerProvider.Shutdown, nil
}

// newResource builds the resource describing this process. Detectors are applied
// in order and later ones win, so OTEL_SERVICE_NAME and OTEL_RESOURCE_ATTRIBUTES
// override the built-in defaults.
//
// resource.Default is deliberately not merged in: it carries a newer semantic
// convention schema URL than the one used here, and merging conflicting schema
// URLs drops the schema URL from the result.
func newResource(ctx context.Context, defaultServiceName string) (*resource.Resource, error) {
	return resource.New(ctx,
		resource.WithSchemaURL(semconv.SchemaURL),
		resource.WithAttributes(
			semconv.ServiceNameKey.String(defaultServiceName),
			semconv.ServiceVersionKey.String(version.BuildRef),
		),
		resource.WithFromEnv(),
	)
}

// Sampler defaults. The OpenTelemetry specification defaults OTEL_TRACES_SAMPLER
// to parentbased_always_on; this package keeps a ratio instead, so a deployment
// that sets neither variable samples a tenth of its requests rather than all of
// them.
const (
	defaultSamplerType = "parentbased_traceidratio"
	defaultSamplerArg  = 0.1
)

// newSampler builds the sampler from OTEL_TRACES_SAMPLER and OTEL_TRACES_SAMPLER_ARG.
// The Go SDK has no built-in mapping from those variables to a Sampler, so the
// specification's values are mapped here.
//
// A rejected value is returned as an error alongside a usable sampler: sampling is
// a runtime knob, and refusing to start the process over a typo in it would be
// worse than running at the documented default.
//
// jaeger_remote and parentbased_jaeger_remote are reported as unsupported. They
// need go.opentelemetry.io/contrib/samplers/jaegerremote, which is not a dependency
// of this module.
func newSampler() (sdktrace.Sampler, error) {
	samplerType, ok := os.LookupEnv("OTEL_TRACES_SAMPLER")
	if !ok {
		samplerType = defaultSamplerType
	}
	// The specification matches enum values case-insensitively, as the SDK's own parser does.
	samplerType = strings.ToLower(samplerType)

	switch samplerType {
	case "always_on":
		return sdktrace.AlwaysSample(), nil
	case "always_off":
		return sdktrace.NeverSample(), nil
	case "parentbased_always_on":
		return sdktrace.ParentBased(sdktrace.AlwaysSample()), nil
	case "parentbased_always_off":
		return sdktrace.ParentBased(sdktrace.NeverSample()), nil
	case "traceidratio":
		fraction, err := samplerFraction()
		return sdktrace.TraceIDRatioBased(fraction), err
	case "parentbased_traceidratio":
		fraction, err := samplerFraction()
		return sdktrace.ParentBased(sdktrace.TraceIDRatioBased(fraction)), err
	default:
		return sdktrace.ParentBased(sdktrace.TraceIDRatioBased(defaultSamplerArg)),
			fmt.Errorf("unsupported OTEL_TRACES_SAMPLER %q, falling back to %s at %v", samplerType, defaultSamplerType, defaultSamplerArg)
	}
}

// samplerFraction reads the ratio for the traceidratio samplers, and is not consulted
// for the samplers that take no argument. The returned fraction is always usable; an
// error accompanies it when the configured value was rejected.
//
// The range check runs before the SDK sees the value. TraceIDRatioBased clamps a
// fraction outside [0, 1] to always-on or always-off, so an operator who writes 10
// meaning ten percent would otherwise sample everything with no diagnostic.
func samplerFraction() (float64, error) {
	arg, ok := os.LookupEnv("OTEL_TRACES_SAMPLER_ARG")
	if !ok {
		return defaultSamplerArg, nil
	}

	fraction, err := strconv.ParseFloat(arg, 64)
	if err != nil {
		return defaultSamplerArg, fmt.Errorf("invalid OTEL_TRACES_SAMPLER_ARG %q, falling back to %v: %w", arg, defaultSamplerArg, err)
	}
	if fraction < 0 || fraction > 1 {
		return defaultSamplerArg, fmt.Errorf("OTEL_TRACES_SAMPLER_ARG %v outside [0, 1], falling back to %v", fraction, defaultSamplerArg)
	}

	return fraction, nil
}

// The exporter types OTEL_TRACES_EXPORTER selects between. The default sends spans
// to a collector: console pretty print writes a multi-line JSON block per span onto
// the same stream as the structured logs, so it is selected explicitly.
const (
	exporterTypeOTLP    = "otlp"
	exporterTypeConsole = "console"
	exporterTypeNone    = "none"

	defaultExporterType = exporterTypeOTLP
)

// traceExporterType resolves OTEL_TRACES_EXPORTER to one of the types
// newTraceExporter builds:
//
//   - otlp: export spans through gRPC to an opentelemetry collector
//   - console: pretty print spans on stdout, for development
//   - none: create spans but export nothing
//
// An unrecognised value is returned as an error alongside the default type, so a
// typo is reported rather than quietly selecting an exporter the operator did not
// ask for. The exporter is not worth failing startup over.
func traceExporterType() (string, error) {
	exporterType, ok := os.LookupEnv("OTEL_TRACES_EXPORTER")
	if !ok {
		return defaultExporterType, nil
	}
	exporterType = strings.ToLower(exporterType)

	switch exporterType {
	case exporterTypeOTLP, exporterTypeConsole, exporterTypeNone:
		return exporterType, nil
	default:
		return defaultExporterType, fmt.Errorf("unsupported OTEL_TRACES_EXPORTER %q, falling back to %s", exporterType, defaultExporterType)
	}
}

// The OTLP transports OTEL_EXPORTER_OTLP_PROTOCOL selects between. http/json is not
// among them: the Go SDK ships no JSON encoder for OTLP, so it is unsupported like any
// value outside this set.
const (
	protocolGRPC = "grpc"
	protocolHTTP = "http/protobuf"

	defaultProtocol = protocolGRPC
)

// otlpProtocolEnv are the variables that select the OTLP transport, per-signal first.
var otlpProtocolEnv = []string{
	"OTEL_EXPORTER_OTLP_TRACES_PROTOCOL",
	"OTEL_EXPORTER_OTLP_PROTOCOL",
}

// otlpProtocol resolves the OTLP transport. The per-signal variable wins when both name
// a supported one.
//
// The specification governs the rest: an empty value reads the same as unset, enum
// values match case-insensitively, and a value the implementation does not recognise is
// reported and then ignored, leaving the next variable to apply. gRPC applies when none
// of them resolves.
//
// Ignored values are returned alongside the protocol that won, so a misconfiguration is
// still reported even when a later variable supplies a usable transport.
func otlpProtocol() (string, error) {
	var ignored []error

	for _, key := range otlpProtocolEnv {
		protocol := strings.ToLower(strings.TrimSpace(os.Getenv(key)))
		if protocol == "" {
			continue
		}

		switch protocol {
		case protocolGRPC, protocolHTTP:
			return protocol, errors.Join(ignored...)
		default:
			ignored = append(ignored, fmt.Errorf("unsupported %s %q, ignored", key, protocol))
		}
	}

	if len(ignored) > 0 {
		ignored = append(ignored, fmt.Errorf("no supported OTLP protocol configured, falling back to %s", defaultProtocol))
	}

	return defaultProtocol, errors.Join(ignored...)
}

// newTraceExporter builds the exporter named by exporterType, which traceExporterType
// has already narrowed. Exactly one exporter is constructed; exporterTypeNone builds
// none and is handled by the caller.
//
// Transport security, authentication headers and timeouts for the otlp exporter come
// from the standard OTEL_EXPORTER_OTLP_* environment variables. Passing any of them as
// an explicit option here would override the operator's setting, since the exporter
// applies explicit options after the environment. The one exception is the loopback
// fallback, which applies only when the environment sets none of them.
func newTraceExporter(ctx context.Context, h *errorHandler, exporterType string) (sdktrace.SpanExporter, error) {
	if exporterType == exporterTypeConsole {
		h.logger.Info("init OTel trace exporter", "type", exporterType)

		traceExporter, err := stdouttrace.New(stdouttrace.WithPrettyPrint())
		if err != nil {
			return nil, fmt.Errorf("failed to create stdouttrace exporter: %w", err)
		}
		return traceExporter, nil
	}

	protocol, err := otlpProtocol()
	if err != nil {
		h.Handle(fmt.Errorf("trace exporter protocol configuration degraded: %w", err))
	}
	h.logger.Info("init OTel trace exporter", "type", exporterType, "protocol", protocol)

	if protocol == protocolHTTP {
		traceExporter, err := otlptracehttp.New(ctx, localHTTPCollectorOptions()...)
		if err != nil {
			return nil, fmt.Errorf("failed to create otlp-http exporter: %w", err)
		}
		return traceExporter, nil
	}

	traceExporter, err := otlptracegrpc.New(ctx, localGRPCCollectorOptions()...)
	if err != nil {
		return nil, fmt.Errorf("failed to create otlp-grpc exporter: %w", err)
	}
	return traceExporter, nil
}

// otlpTransportEnv are the variables that select where spans are sent and how the
// connection is secured.
var otlpTransportEnv = []string{
	"OTEL_EXPORTER_OTLP_ENDPOINT",
	"OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
	"OTEL_EXPORTER_OTLP_INSECURE",
	"OTEL_EXPORTER_OTLP_TRACES_INSECURE",
	"OTEL_EXPORTER_OTLP_CERTIFICATE",
	"OTEL_EXPORTER_OTLP_TRACES_CERTIFICATE",
}

// The loopback ports the two OTLP transports serve on.
const (
	localGRPCEndpoint = "localhost:4317"
	localHTTPEndpoint = "localhost:4318"
)

// transportConfigured reports whether the environment says where spans go or how the
// connection is secured. The loopback fallback applies only when it says neither, so
// an operator's endpoint and its scheme still decide both.
func transportConfigured() bool {
	for _, key := range otlpTransportEnv {
		// An empty value counts as unset, as it does for the SDK.
		if strings.TrimSpace(os.Getenv(key)) != "" {
			return true
		}
	}

	return false
}

// localGRPCCollectorOptions targets a plaintext collector on the loopback address when
// the environment configures no transport. The SDK's own default reaches the same host
// and port but negotiates TLS, which a local collector does not serve.
func localGRPCCollectorOptions() []otlptracegrpc.Option {
	if transportConfigured() {
		return nil
	}

	return []otlptracegrpc.Option{
		otlptracegrpc.WithEndpoint(localGRPCEndpoint),
		otlptracegrpc.WithInsecure(),
	}
}

// localHTTPCollectorOptions is localGRPCCollectorOptions for the HTTP transport, which
// serves on its own port and takes an unrelated option type.
func localHTTPCollectorOptions() []otlptracehttp.Option {
	if transportConfigured() {
		return nil
	}

	return []otlptracehttp.Option{
		otlptracehttp.WithEndpoint(localHTTPEndpoint),
		otlptracehttp.WithInsecure(),
	}
}

const instrumentationName = "llm-d-router"

// Tracer returns a tracer for the given instrumentation scope, defaulting to
// "llm-d-router". Build version and commit SHA are attached so every span in a
// trace carries consistent scope metadata.
//
// When OTEL_TRACES_ENABLED_SCOPES, read once by InitTracing, holds a comma-separated
// list of scope names, a scope not on the list gets a no-op tracer. Its spans record nothing and carry the
// parent's span context, so spans from enabled scopes still nest under their
// nearest enabled ancestor. Unset, empty or separator-only enables every scope.
//
// Spans started from a context carrying request attribution are enriched with the
// attribution pair by the span processor InitTracing installs. See
// BeginRequestAttribution.
func Tracer(scope ...string) trace.Tracer {
	name := instrumentationName
	if len(scope) > 0 && scope[0] != "" {
		name = scope[0]
	}
	if !scopeEnabled(name) {
		return excludedTracer{}
	}
	return otel.Tracer(
		name,
		trace.WithInstrumentationVersion(version.BuildRef),
		trace.WithInstrumentationAttributes(
			attribute.String("commit-sha", version.CommitSHA),
		),
	)
}

// excludedTracer is the tracer for a scope OTEL_TRACES_ENABLED_SCOPES leaves out.
// Its spans are no-op spans, but under a recording parent they report the parent's
// provider: otelhttp picks its tracer from the context span's TracerProvider(), so
// the noop provider would silently drop HTTP spans made under an excluded scope.
type excludedTracer struct{ noop.Tracer }

func (t excludedTracer) Start(ctx context.Context, name string, opts ...trace.SpanStartOption) (context.Context, trace.Span) {
	parent := trace.SpanFromContext(ctx)
	// Nested excluded scope: reuse the wrapper instead of wrapping it again under a remote parent.
	if _, ok := parent.(providerSpan); ok {
		return ctx, parent
	}
	ctx, span := t.Tracer.Start(ctx, name, opts...)
	switch {
	case parent.IsRecording():
		span = providerSpan{Span: span, tp: parent.TracerProvider()}
		ctx = trace.ContextWithSpan(ctx, span)
	case parent.SpanContext().IsRemote():
		// An extracted remote parent reports the noop provider; use the global one so otelhttp children still record.
		span = providerSpan{Span: span, tp: otel.GetTracerProvider()}
		ctx = trace.ContextWithSpan(ctx, span)
	}
	return ctx, span
}

// providerSpan is a non-recording span that reports the provider it was given.
type providerSpan struct {
	trace.Span
	tp trace.TracerProvider
}

func (s providerSpan) TracerProvider() trace.TracerProvider { return s.tp }

// enabledScopes holds the scopes InitTracing parsed from OTEL_TRACES_ENABLED_SCOPES.
// nil enables every scope.
var enabledScopes atomic.Pointer[map[string]struct{}]

func scopeEnabled(name string) bool {
	allowed := enabledScopes.Load()
	if allowed == nil {
		return true
	}
	_, ok := (*allowed)[name]
	return ok
}

// parseEnabledScopes returns the set of non-empty, trimmed entries in a
// comma-separated list, or nil when there are none.
func parseEnabledScopes(v string) *map[string]struct{} {
	scopes := map[string]struct{}{}
	for _, entry := range strings.Split(v, ",") {
		if entry = strings.TrimSpace(entry); entry != "" {
			scopes[entry] = struct{}{}
		}
	}
	if len(scopes) == 0 {
		return nil
	}
	return &scopes
}
