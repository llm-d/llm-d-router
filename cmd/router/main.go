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

// Package main contains cmd/router: the Coordinator pipeline and one EPP
// engine in one process. Worker calls of the pipeline go through
// pkg/epp/proxy to the pod the engine selects, with no gateway or ext_proc hop.
package main

import (
	"context"
	"crypto/rand"
	"errors"
	"fmt"
	"maps"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/prometheus/client_golang/prometheus/promhttp"
	"github.com/spf13/pflag"
	"go.opentelemetry.io/otel/trace"
	"k8s.io/client-go/rest"
	ctrl "sigs.k8s.io/controller-runtime"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"
	"sigs.k8s.io/controller-runtime/pkg/metrics/filters"
	metricsserver "sigs.k8s.io/controller-runtime/pkg/metrics/server"

	configapiv1 "github.com/llm-d/llm-d-router/apix/config/v1"
	sglangapiv1 "github.com/llm-d/llm-d-router/pkg/common/grpc/sglang/gen/apiv1"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/common/observability/profiling"
	"github.com/llm-d/llm-d-router/pkg/common/observability/tracing"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline/builder"
	"github.com/llm-d/llm-d-router/pkg/coordinator/server"
	"github.com/llm-d/llm-d-router/pkg/coordinator/steps"
	"github.com/llm-d/llm-d-router/pkg/epp/controller"
	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	k8sdiscovery "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/discovery/k8s"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics/collectors"
	"github.com/llm-d/llm-d-router/pkg/epp/proxy"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling/capture"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling/decisionhistory"
	"github.com/llm-d/llm-d-router/version"
)

// componentName names the router in logs, traces, and the startup build message.
const componentName = "llm-d-router"

// baseURL is the gateway URL the pipeline builds worker calls against.
// proxy.RoundTripper replaces its scheme and host with the selected pod.
const baseURL = "http://epp.local"

var setupLog = ctrl.Log.WithName("setup")

func main() {
	os.Exit(run())
}

func run() int {
	configPath := pflag.String("config", "", "path to the cmd/router configuration file")
	logOpts := logutil.NewOptions()
	logOpts.AddFlags(pflag.CommandLine)
	pflag.Parse()

	// Request handlers log, so a stdout nobody reads must not stall them.
	logutil.InitSetupLogging(componentName, logutil.NonBlockingStdout(componentName))
	defer logutil.Flush()
	setupLog.Info(componentName+" build", "commit-sha", version.CommitSHA, "build-ref", version.BuildRef)

	if *configPath == "" {
		setupLog.Error(errors.New("--config is required"), "Invalid flags")
		return 1
	}
	cfg, err := loadConfig(*configPath)
	if err != nil {
		setupLog.Error(err, "Failed to load config")
		return 1
	}
	for _, key := range cfg.coordinator.DeprecatedKeys {
		setupLog.Info("config key is deprecated and ignored", "key", key)
	}
	for _, alias := range cfg.coordinator.DeprecatedAliases {
		setupLog.Info("config key is deprecated", "key", alias.Key, "replacement", alias.Replacement)
	}
	// CLI -v wins over config log_level.
	if f := pflag.CommandLine.Lookup("v"); f != nil && !f.Changed {
		logOpts.LogVerbosity = cfg.coordinator.LogLevel
	}
	if err := logOpts.Validate(); err != nil {
		setupLog.Error(err, "Invalid logging options")
		return 1
	}
	if err := logOpts.Complete(); err != nil {
		setupLog.Error(err, "Failed to complete logging options")
		return 1
	}
	logutil.InitLogging(&logOpts.ZapOptions)
	tracing.InitTextMapPropagator()

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	var shutdownTracing func(context.Context) error
	if cfg.coordinator.Tracing {
		// A collector that cannot be reached must not stop the router from serving.
		if shutdownTracing, err = tracing.InitTracing(ctx, setupLog, componentName); err != nil {
			setupLog.Error(err, "Failed to initialize tracing")
		}
	}
	err = runRouter(ctx, cfg, nil, hasPreDecodeWorkerStage(cfg.coordinator.Pipeline.Steps))
	if shutdownTracing != nil {
		flushCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		if flushErr := shutdownTracing(flushCtx); flushErr != nil {
			setupLog.Error(flushErr, "Failed to shut down tracing")
		}
		cancel()
	}
	if err != nil {
		setupLog.Error(err, "Router failed")
		return 1
	}
	return 0
}

func hasPreDecodeWorkerStage(stages []config.StepConfig) bool {
	workers := []string{steps.PrefillStepName, steps.EncodeStepName, steps.ConditionalDecodeStepName, steps.OmniStageStepName}
	return slices.ContainsFunc(stages, func(s config.StepConfig) bool { return s.Type == steps.DecodeStepName }) &&
		slices.ContainsFunc(stages, func(s config.StepConfig) bool { return slices.Contains(workers, s.Type) })
}

// runRouter assembles the engine, the pipeline, and the server from cfg and
// serves until ctx ends or a component fails. lis, when non-nil, is the bound
// listener of the server; production passes nil.
func runRouter(ctx context.Context, cfg *routerConfig, lis net.Listener, multiStage bool) error {
	// The engine outlives ctx so it keeps routing during the drain window.
	servingCtx, cancelServing := context.WithCancel(context.WithoutCancel(ctx))
	defer cancelServing()

	loaded, err := engine.LoadRawConfig(ctx, &cfg.engine)
	if err != nil {
		return fmt.Errorf("load EPP configuration: %w", err)
	}
	_, mode, err := engine.SelectDiscovery(&cfg.engine, loaded.RawConfig)
	if err != nil {
		return err
	}
	var recorder *decisionhistory.Recorder
	if cfg.decisionsHistory > 0 {
		if mode == engine.RunModeNonK8s {
			// The file-discovery metrics server has no authentication filter, and
			// a scheduling decision exposes request IDs and model names.
			return errors.New("epp.scheduling_decisions_history is not supported with file discovery: the metrics server has no authentication")
		}
		recorder = decisionhistory.NewRecorder(cfg.decisionsHistory, cfg.decisionsTopEndpoints)
	}
	var captureRecorder *capture.Recorder
	if cfg.schedulingCapture {
		if mode == engine.RunModeNonK8s {
			return errors.New("epp.enable_scheduling_capture is not supported with file discovery: the metrics server has no authentication")
		}
		captureRecorder = &capture.Recorder{}
	}

	engineOpts := []engine.Option{
		engine.WithLogger(ctrl.Log.WithName("engine")),
		engine.WithRawConfig(loaded),
		engine.WithDecisionRecorder(recorder),
		engine.WithCaptureRecorder(captureRecorder),
		// The EPP spans are children of a Coordinator span: the step span, or
		// the server span on passthrough.
		engine.WithSpanKind(trace.SpanKindInternal),
	}
	var flagDiscovery engine.KubernetesDiscovery
	if mode == engine.RunModeK8s && !engine.KubernetesDiscoveryPlugin(loaded.RawConfig) {
		if flagDiscovery, err = engine.NewKubernetesDiscovery(&cfg.engine); err != nil {
			return err
		}
		engineOpts = append(engineOpts, engine.WithEndpointDiscovery(flagDiscovery))
	}
	if multiStage {
		engineOpts = append(engineOpts, engine.WithRequestScopes())
	}
	eng, err := engine.New(servingCtx, cfg.engine, engineOpts...)
	if err != nil {
		return fmt.Errorf("build EPP engine: %w", err)
	}
	defer engine.CloseCrossReplicaSyncers(eng.PluginHandle())

	// Passthrough calls carry no trust token, so the engine drops a client
	// copy of a protected routing header on them.
	if len(cfg.coordinator.Pipeline.Steps) > 0 {
		if err := requireForwardedRoutingHeaders(eng.PluginHandle(), cfg.coordinator.Pipeline.ForwardResponseHeaders); err != nil {
			return err
		}
	}
	gknn := eng.GKNN()

	if err := coordmetrics.Register(ctrlmetrics.Registry); err != nil {
		return fmt.Errorf("register coordinator metrics: %w", err)
	}
	coordmetrics.RecordBuildInfo(version.CommitSHA, version.BuildRef)
	registerEPPMetrics(loaded.RawConfig, eng.Datastore(), gknn.Name)

	podTransport, certWatcher, err := cfg.backend.podTransport()
	if err != nil {
		return err
	}
	trustToken := rand.Text()
	rt := proxy.NewRoundTripper(eng, proxy.Config{
		PodTransport:  podTransport,
		BackendScheme: cfg.backend.Scheme,
		HeaderTimeout: cfg.backend.Timeout,
		// The pipeline stamps the token on every worker call. Passthrough calls
		// carry none, so the engine sanitizes them.
		TrustToken: trustToken,
	})
	gwClient := gateway.NewWithRoundTripper(rt, baseURL, gateway.WithInProcessTrustToken(trustToken))

	if len(cfg.coordinator.Pipeline.Steps) == 0 {
		// With no steps, server.New registers no gRPC routes, so the generate
		// RPCs reach the passthrough and need its allowlist.
		cfg.coordinator.Server.GRPCAllowedMethods = append(cfg.coordinator.Server.GRPCAllowedMethods,
			vllmpb.Inference_Generate_FullMethodName,
			vllmpb.Inference_GenerateStream_FullMethodName,
			sglangapiv1.SglangService_Generate_FullMethodName)
	}
	p, err := builder.Build(cfg.coordinator, gwClient)
	if err != nil {
		return fmt.Errorf("build pipeline: %w", err)
	}
	defer func() {
		if err := p.Close(); err != nil {
			setupLog.Error(err, "Failed to close pipeline steps")
		}
	}()
	if multiStage && eng.RequestScopesEnabled() {
		p.SetRequestScopeFunc(func(ctx context.Context) (context.Context, pipeline.RequestScopeHooks) {
			ctx, scope := eng.OpenRequestScope(ctx)
			return ctx, pipeline.RequestScopeHooks{Close: scope.Close, SetRerunsRemaining: scope.SetRerunsRemaining,
				BeginDecodeFallback: scope.BeginDecodeFallback, EndDecodeFallback: scope.EndDecodeFallback}
		})
	}
	srv, err := server.New(cfg.coordinator.Server, p, gwClient,
		server.WithWorkerProtocol(cfg.coordinator.Pipeline.WorkerProtocol),
		server.WithRealIP(cfg.server.TrustForwardedHeaders),
		server.WithReadinessCheck(eng.Ready))
	if err != nil {
		return fmt.Errorf("create server: %w", err)
	}

	setupLog.Info("Starting router",
		"addr", cfg.coordinator.Server.ListenAddr,
		"mode", mode,
		"pool", gknn.NamespacedName,
		"metrics_port", cfg.coordinator.Server.MetricsPort,
		"backend_scheme", cfg.backend.Scheme,
		"drain_timeout", cfg.coordinator.Server.DrainTimeout,
		"shutdown_timeout", cfg.coordinator.Server.ShutdownTimeout)

	onDrain := func() { drainPlugins(eng.PluginHandle()) }
	// servingCtx ends when runRouter returns, after every component stopped.
	components := []component{{name: "engine", run: eng.Start}}
	if certWatcher != nil {
		components = append(components, component{name: "backend-cert-watcher", run: certWatcher.Start})
	}
	if mode == engine.RunModeNonK8s {
		if cfg.coordinator.Server.MetricsCertDir != "" {
			return errors.New("server.metrics_cert_dir is not supported with file discovery: the metrics server serves plain HTTP")
		}
		if cfg.coordinator.Server.MetricsPort > 0 {
			addr := net.JoinHostPort(cfg.server.MetricsBindAddress, strconv.Itoa(cfg.coordinator.Server.MetricsPort))
			mux := fileModeMetricsMux(cfg, eng)
			components = append(components, component{name: "metrics", run: func(ctx context.Context) error { return serveMetrics(ctx, addr, mux) }})
		}
		// Requests must not observe an empty datastore.
		return serve(ctx, srv, cfg.coordinator.Server, lis, eng.EndpointDiscovery().Ready(), onDrain, components...)
	}

	restCfg, err := ctrl.GetConfig()
	if err != nil {
		return fmt.Errorf("get Kubernetes rest config: %w", err)
	}
	mgr, err := newManager(restCfg, cfg, eng, flagDiscovery, loaded.FeatureGates[controller.HAPopulateNonLeaderDatastoreFeatureGate])
	if err != nil {
		return err
	}
	return serve(ctx, srv, cfg.coordinator.Server, lis, nil, onDrain, append(components, component{name: "manager", run: mgr.Start})...)
}

// newManager builds the controller manager and registers the engine and the
// admin handlers with it. The router runs Active-Active, so leader election is
// off. overrides apply to the manager options last.
func newManager(restCfg *rest.Config, cfg *routerConfig, eng *engine.Engine, flagDiscovery engine.KubernetesDiscovery,
	populateNonLeaderDatastore bool, overrides ...func(*ctrl.Options)) (ctrl.Manager, error) {
	// Without the files, controller-runtime generates a self-signed certificate
	// for localhost. cmd/epp fails startup instead.
	if dir := cfg.coordinator.Server.MetricsCertDir; dir != "" {
		for _, name := range []string{"tls.crt", "tls.key"} {
			if _, err := os.Stat(filepath.Join(dir, name)); err != nil {
				return nil, fmt.Errorf("server.metrics_cert_dir: %w", err)
			}
		}
	}
	// The InferenceObjective and InferenceModelRewrite reconcilers target the
	// InferencePool the discovery plugin serves.
	startCrdReconcilers := flagDiscovery != nil && flagDiscovery.TypedName().Type == k8sdiscovery.InferencePoolPluginType
	controllerCfg := controller.NewControllerConfig(startCrdReconcilers)
	controllerCfg.PopulateNonLeaderDatastore = populateNonLeaderDatastore
	if err := controllerCfg.PopulateControllerConfig(restCfg); err != nil {
		return nil, fmt.Errorf("populate controller config: %w", err)
	}

	bindAddress := "0" // disables the metrics server
	if port := cfg.coordinator.Server.MetricsPort; port > 0 {
		bindAddress = net.JoinHostPort(cfg.server.MetricsBindAddress, strconv.Itoa(port))
	}
	metricsOpts := metricsserver.Options{
		BindAddress: bindAddress,
		// Exemplars only exist in the OpenMetrics format.
		HandlerOpts: []func(*promhttp.HandlerOpts){func(o *promhttp.HandlerOpts) { o.EnableOpenMetrics = true }},
		CertDir:     cfg.coordinator.Server.MetricsCertDir,
	}
	metricsOpts.SecureServing = metricsOpts.CertDir != ""
	if cfg.server.MetricsEndpointAuth {
		metricsOpts.FilterProvider = filters.WithAuthenticationAndAuthorization
	}

	mgr, err := controller.NewDefaultManager(controllerCfg, eng.GKNN(), restCfg, metricsOpts, false,
		append([]func(*ctrl.Options){eng.NotificationCacheOverride()}, overrides...)...)
	if err != nil {
		return nil, fmt.Errorf("create controller manager: %w", err)
	}
	if cfg.server.EnablePprof {
		if err := profiling.SetupPprofHandlers(mgr); err != nil {
			return nil, fmt.Errorf("setup pprof handlers: %w", err)
		}
	}
	handlers := eng.AdminHandlers()
	if !cfg.server.EnableEndpointsAPI {
		delete(handlers, engine.EndpointsAPIPath)
	}
	if cfg.server.MetricsEndpointAuth {
		handlers[logutil.LogLevelDebugPath] = logutil.NewLogLevelHandler(logutil.AtomicLevel(), ctrl.Log.WithName("logging"))
	}
	for _, path := range slices.Sorted(maps.Keys(handlers)) {
		if err := mgr.AddMetricsServerExtraHandler(path, handlers[path]); err != nil {
			return nil, fmt.Errorf("register admin handler %s: %w", path, err)
		}
	}
	if err := eng.SetupWithManager(mgr, controllerCfg); err != nil {
		return nil, fmt.Errorf("setup EPP engine: %w", err)
	}
	return mgr, nil
}

// fileModeMetricsMux serves /metrics and the admin handlers without
// authentication, as cmd/epp does with file discovery.
func fileModeMetricsMux(cfg *routerConfig, eng *engine.Engine) *http.ServeMux {
	mux := http.NewServeMux()
	mux.Handle("/metrics", promhttp.HandlerFor(ctrlmetrics.Registry, promhttp.HandlerOpts{EnableOpenMetrics: true}))
	if cfg.server.EnablePprof {
		for path, h := range profiling.PprofHandlers() {
			mux.Handle(path, h)
		}
	}
	handlers := eng.AdminHandlers()
	if !cfg.server.EnableEndpointsAPI {
		delete(handlers, engine.EndpointsAPIPath)
	}
	for path, h := range handlers {
		mux.Handle(path, h)
	}
	return mux
}

// registerEPPMetrics registers the EPP metrics as cmd/epp does: the
// configured histogram buckets, the InferencePool collector, the fairness ID
// resolution metrics, and build info.
func registerEPPMetrics(raw *configapiv1.EndpointPickerConfig, ds datastore.Datastore, poolName string) {
	var opts metrics.RegisterOptions
	if raw != nil && raw.Metrics != nil {
		opts.RequestTPOTBuckets = raw.Metrics.RequestTPOTBuckets
		opts.RequestITLBuckets = raw.Metrics.RequestITLBuckets
	}
	metrics.RegisterWithOptions(opts, collectors.NewInferencePoolMetricsCollector(ds))
	metrics.InitFairnessIDResolutionMetrics(poolName)
	metrics.RecordInferenceExtensionInfo(version.CommitSHA, version.BuildRef)
}

// drainPlugins tells every plugin that implements fwkplugin.Drainer that the
// router started to drain.
func drainPlugins(handle fwkplugin.Handle) {
	if handle == nil {
		return
	}
	for _, p := range handle.GetAllPlugins() {
		if d, ok := p.(fwkplugin.Drainer); ok {
			d.StartDrain()
		}
	}
}

// requireForwardedRoutingHeaders fails when the trusted routing header of a
// screener is missing from forwarded, the pipeline.forward_response_headers.
// The engine keeps such a header on a trusted pipeline call as the call
// carries it, and the pipeline drops a client copy of a header only when
// forwarded lists it.
func requireForwardedRoutingHeaders(handle fwkplugin.Handle, forwarded []string) error {
	if handle == nil {
		return nil
	}
	for _, p := range handle.GetAllPlugins() {
		s, ok := p.(fwkrh.TrustedRoutingHeaderScreener)
		if !ok {
			continue
		}
		name := s.TrustedRoutingHeaderName()
		if name == "" || slices.ContainsFunc(forwarded, func(h string) bool { return strings.EqualFold(strings.TrimSpace(h), name) }) {
			continue
		}
		return fmt.Errorf("pipeline.forward_response_headers must list %q, the routing header of plugin %s, or a client can set it", name, p.TypedName())
	}
	return nil
}
