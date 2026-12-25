/*
Copyright 2026 The Kubernetes Authors.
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

package runner

import (
	"context"
	"crypto/tls"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"sync"
	"sync/atomic"
	"time"

	"github.com/go-logr/logr"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/promhttp"
	"github.com/spf13/pflag"
	"google.golang.org/grpc"
	healthPb "google.golang.org/grpc/health/grpc_health_v1"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/client-go/rest"
	ctrl "sigs.k8s.io/controller-runtime"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"
	"sigs.k8s.io/controller-runtime/pkg/metrics/filters"
	metricsserver "sigs.k8s.io/controller-runtime/pkg/metrics/server"

	configapiv1 "github.com/llm-d/llm-d-router/apix/config/v1"
	"github.com/llm-d/llm-d-router/internal/runnable"
	"github.com/llm-d/llm-d-router/pkg/common"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	"github.com/llm-d/llm-d-router/pkg/common/observability/profiling"
	"github.com/llm-d/llm-d-router/pkg/common/observability/tracing"
	"github.com/llm-d/llm-d-router/pkg/epp/config"
	"github.com/llm-d/llm-d-router/pkg/epp/controller"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	k8sdiscovery "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/discovery/k8s"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics/collectors"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling/capture"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling/decisionhistory"
	runserver "github.com/llm-d/llm-d-router/pkg/epp/server"
	"github.com/llm-d/llm-d-router/version"
)

// eppComponentName names the EPP in logs, tracing and the startup build message.
const eppComponentName = "llm-d-epp"

var setupLog = ctrl.Log.WithName("setup")

// NewRunner initializes a new EPP Runner and returns its pointer.
func NewRunner() *Runner {
	return &Runner{
		eppExecutableName:    eppComponentName,
		requestControlConfig: requestcontrol.NewConfig(), // default requestcontrol config has empty plugin list
		customCollectors:     []prometheus.Collector{},
	}
}

// Runner is used to run epp with its plugins
type Runner struct {
	eppExecutableName    string // the EPP executable name
	featureGates         map[string]bool
	requestControlConfig *requestcontrol.Config
	schedulerConfig      *scheduling.SchedulerConfig
	customCollectors     []prometheus.Collector
	dlRuntime            *datalayer.Runtime
	// Serving dependencies must outlive SIGTERM until ext_proc finishes its streams.
	servingCtx    context.Context
	cancelServing context.CancelFunc
	stopOnce      sync.Once
	PluginHandle  fwkplugin.Handle
	// rawConfig caches the result of parseConfigurationPhaseOne.
	rawConfig           *configapiv1.EndpointPickerConfig
	startupSourceConfig *configapiv1.EndpointPickerConfig
	startupConfigBytes  []byte
	reloadableScheduler *scheduling.ReloadableScheduler
	// decisionRecorder backs /debug/scheduling/recent. Nil unless
	// --scheduling-decisions-history is set.
	decisionRecorder *decisionhistory.Recorder

	// Populated by setup(); see runWithGracefulShutdown.
	serverRunner     *runserver.ExtProcServerRunner
	healthGRPCServer *grpc.Server
	healthGRPCPort   uint16
	draining         *atomic.Bool
	isLeader         *atomic.Bool

	// grpcListener and healthListener are optional pre-bound listeners for the
	// runWithFileDiscovery path; when set, the ext_proc and health servers serve
	// on them instead of binding opts.GRPCPort / opts.GRPCHealthPort.
	grpcListener   net.Listener
	healthListener net.Listener
}

// WithExecutableName sets the name of the executable containing the runner.
// The name is used in the version log upon startup and is otherwise opaque.
func (r *Runner) WithExecutableName(exeName string) *Runner {
	r.eppExecutableName = exeName
	return r
}

func (r *Runner) WithRequestControlConfig(requestControlConfig *requestcontrol.Config) *Runner {
	r.requestControlConfig = requestControlConfig
	return r
}

func (r *Runner) WithSchedulerConfig(schedulerConfig *scheduling.SchedulerConfig) *Runner {
	r.schedulerConfig = schedulerConfig
	return r
}

func (r *Runner) WithCustomCollectors(collectors ...prometheus.Collector) *Runner {
	r.customCollectors = collectors
	return r
}

func (r *Runner) Run(ctx context.Context) error {
	// Setup a very basic logger in case command line argument parsing fails
	// Request handlers log, so a stdout nobody reads must not stall them.
	logutil.InitSetupLogging(eppComponentName, logutil.NonBlockingStdout(eppComponentName))
	defer logutil.Flush()

	setupLog.Info(r.eppExecutableName+" build", "commit-sha", version.CommitSHA, "build-ref", version.BuildRef)

	opts := runserver.NewOptions()
	opts.AddFlags(pflag.CommandLine)
	pflag.Parse()

	if err := opts.Complete(); err != nil {
		setupLog.Error(err, "Failed to complete flags")
		return err
	}
	if err := opts.Validate(); err != nil {
		setupLog.Error(err, "Failed to validate flags")
		return err
	}

	// Apply process-wide settings before any plugin is instantiated.
	opts.ApplyProcessSettings()
	resolveEnvDefaults(opts)

	// Print flag values, skipping deprecated metric flags configured via engineConfigs
	flags := make(map[string]any)
	pflag.VisitAll(func(f *pflag.Flag) {
		if !runserver.IsDeprecatedMetricFlag(f.Name) {
			flags[f.Name] = f.Value
		}
	})
	setupLog.Info("Flags processed", "flags", flags)

	logutil.InitLogging(&opts.ZapOptions)
	tracing.InitTextMapPropagator()

	if opts.Tracing {
		shutdown, err := tracing.InitTracing(ctx, setupLog, eppComponentName)
		if err != nil {
			return fmt.Errorf("failed to init tracing %w", err)
		}
		if shutdown != nil {
			defer func() {
				if err := shutdown(context.Background()); err != nil {
					setupLog.Error(err, "Failed to shutdown tracing")
				}
			}()
		}
	}

	rawConfig, err := r.parseConfigurationPhaseOne(ctx, opts)
	if err != nil {
		setupLog.Error(err, "Failed to parse configuration")
		return err
	}
	if opts.ValidateConfig {
		if err := r.validateConfig(ctx, opts, rawConfig); err != nil {
			setupLog.Error(err, "Configuration is invalid")
			return err
		}
		setupLog.Info("Configuration is valid")
		return nil
	}
	_, mode, err := engine.SelectDiscovery(&opts.Config, rawConfig)
	if err != nil {
		setupLog.Error(err, "Failed to validate flags")
		return err
	}
	if mode == engine.RunModeNonK8s {
		return r.runFileDiscovery(ctx, opts, rawConfig)
	}

	// --- Get Kubernetes Config ---
	cfg, err := ctrl.GetConfig()
	if err != nil {
		setupLog.Error(err, "Failed to get Kubernetes rest config")
		return err
	}

	r.servingCtx, r.cancelServing = context.WithCancel(context.WithoutCancel(ctx))
	mgr, _, err := r.setup(ctx, r.servingCtx, cfg, opts, nil)
	if err != nil {
		r.stopServing()
		return err
	}

	extProc := func(c context.Context) error {
		return r.serverRunner.AsRunnable(ctrl.Log.WithName("ext-proc")).Start(c)
	}
	health := func(c context.Context) error {
		return runnable.NoLeaderElection(runnable.GRPCServer("health", r.healthGRPCServer, r.healthGRPCPort)).Start(c)
	}
	// Without leader election setup() sets isLeader for readiness alone, so it
	// says nothing about a lease.
	var elected *atomic.Bool
	if opts.EnableLeaderElection {
		elected = r.isLeader
	}
	return r.runWithGracefulShutdown(ctx, mgr.Start, extProc, health, elected, opts.DrainTimeout)
}

// runWithGracefulShutdown keeps serving dependencies alive until both servers stop.
func (r *Runner) runWithGracefulShutdown(ctx context.Context, startManager, extProc, health func(context.Context) error,
	elected *atomic.Bool, drainTimeout time.Duration) error {
	defer r.stopServing()
	stop := context.AfterFunc(ctx, r.drainPlugins)
	defer stop()
	return serveWithDrain(ctx, startManager, extProc, health, r.draining, elected, drainTimeout)
}

// drainPlugins tells every plugin that implements fwkplugin.Drainer that this
// replica stopped taking new requests.
func (r *Runner) drainPlugins() {
	if r.PluginHandle == nil {
		return
	}
	for _, p := range r.PluginHandle.GetAllPlugins() {
		if d, ok := p.(fwkplugin.Drainer); ok {
			d.StartDrain()
		}
	}
}

// extProcReadiness keeps readiness NOT_SERVING until the ext_proc server has
// finished TLS setup and is serving on its port.
type extProcReadiness struct {
	sr *runserver.ExtProcServerRunner
}

func (extProcReadiness) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "ext-proc", Name: "server"}
}

func (c extProcReadiness) CheckReady() error {
	if !c.sr.Serving() {
		return errors.New("ext-proc server is not serving")
	}
	return nil
}

func (r *Runner) stopServing() {
	if r.cancelServing == nil {
		return
	}
	r.stopOnce.Do(func() {
		defer r.cancelServing()
		engine.CloseCrossReplicaSyncers(r.PluginHandle)
	})
}

// serveWithDrain runs extProc and health on a context that outlives the manager.
// The drain starts on SIGTERM (ctx cancelled; the manager stops and releases its
// leader lease) and when the manager stops on its own after this instance was
// elected, which is how a lost lease surfaces. The pod is marked NotServing (so
// Kubernetes drains it from the Service endpoints), and the ext_proc server keeps
// accepting requests for drainTimeout so in-flight and pre-DNS-refresh requests
// are served rather than rejected. ext_proc then stops gracefully, finishing its
// streams, and the health server stops after it so liveness holds meanwhile.
// Serving dependencies stop after the servers return.
// A drainTimeout of 0 stops ext_proc as soon as the manager terminates. A manager
// that fails before election, or with leader election disabled (elected is nil),
// stops both servers at once.
func serveWithDrain(ctx context.Context, startManager func(context.Context) error, extProc, health func(context.Context) error,
	draining, elected *atomic.Bool, drainTimeout time.Duration) error {
	// serveCtx is intentionally rooted at Background, not ctx, so SIGTERM does not
	// immediately stop the ext_proc/health servers. stopExtProc ends ext_proc alone.
	serveCtx, serveCancel := context.WithCancel(context.Background())
	defer serveCancel()
	extProcStop, stopExtProc := context.WithCancel(context.Background())
	defer stopExtProc()

	extProcDone := make(chan struct{})
	serveErr := make(chan error, 1)
	go func() {
		g := newRunnableGroup()
		g.Add("ext-proc", func(c context.Context) error {
			defer close(extProcDone)
			c, cancel := context.WithCancel(c)
			defer cancel()
			defer context.AfterFunc(extProcStop, cancel)()
			return extProc(c)
		})
		g.Add("health", health)
		serveErr <- g.Run(serveCtx)
	}()

	// Flip readiness to NotServing as soon as SIGTERM arrives (concurrently with
	// the manager's shutdown/lease release), so Kubernetes starts draining us from
	// the Service endpoints while we keep serving in-flight traffic.
	go func() {
		<-ctx.Done()
		draining.Store(true)
		setupLog.Info("Shutdown signal received: draining (NotServing) while finishing in-flight requests", "drainTimeout", drainTimeout)
	}()

	// Blocks until SIGTERM cancels ctx; returns once the manager has stopped and
	// released the leader lease (LeaderElectionReleaseOnCancel).
	setupLog.Info("Controller manager starting")
	mgrErr := startManager(ctx)
	switch {
	case mgrErr == nil:
		setupLog.Info("Controller manager terminated; starting drain window")
	case elected != nil && elected.Load() && ctx.Err() == nil:
		draining.Store(true)
		setupLog.Error(mgrErr, "Controller manager stopped after this instance led: draining (NotServing) while finishing in-flight requests", "drainTimeout", drainTimeout)
	default:
		setupLog.Error(mgrErr, "Error starting controller manager")
		serveCancel()
		<-serveErr
		return mgrErr
	}

	// Keep serving ext_proc for the drain window, then stop it. GracefulStop
	// drains in-flight streams while the health server keeps answering.
	select {
	case <-time.After(drainTimeout):
		setupLog.Info("Drain window elapsed, stopping ext_proc server")
	case err := <-serveErr:
		// The servers exited on their own (e.g. listener error) during the drain.
		return errors.Join(mgrErr, err)
	}
	stopExtProc()
	<-extProcDone
	serveCancel()
	return errors.Join(mgrErr, <-serveErr)
}

// setup configures the internal state of the Runner, including the manager,
// datastore, and other server components. It returns the initialized Manager
// without starting it, allowing for flexible use in integration tests.
//
// The returned Datastore is **only** meant to be used in the integration test.
// Optional managerOverrides are applied to the controller manager options before creation.
// servingCtx controls the lifetime of endpoint metrics, plugins, and flow control.

func (r *Runner) setup(ctx, servingCtx context.Context, cfg *rest.Config, opts *runserver.Options, managerOverrides []func(*ctrl.Options)) (ctrl.Manager, datastore.Datastore, error) {
	resolveEnvDefaults(opts)
	rawConfig, err := r.parseConfigurationPhaseOne(ctx, opts)
	if err != nil {
		setupLog.Error(err, "Failed to parse configuration")
		return nil, nil, err
	}
	setupLog.Info("Raw config after phase one", "config", toRawMap(rawConfig))

	var recorder *decisionhistory.Recorder
	if opts.SchedulingDecisionsHistory > 0 {
		recorder = decisionhistory.NewRecorder(opts.SchedulingDecisionsHistory, opts.SchedulingDecisionsTopEndpoints)
	}

	var captureRecorder *capture.Recorder
	if opts.EnableSchedulingCapture {
		captureRecorder = &capture.Recorder{}
	}

	engineOpts := []engine.Option{
		engine.WithLogger(ctrl.Log.WithName("engine")),
		engine.WithRawConfig(r.rawConfigResult(rawConfig)),
		engine.WithRequestControlConfig(r.requestControlConfig),
		engine.WithDecisionRecorder(recorder),
		engine.WithCaptureRecorder(captureRecorder),
	}
	// configuredDiscovery is set when a configured plugin registered with
	// RegisterKubernetesDiscovery supplies the endpoints. Otherwise the flags
	// select a built-in Kubernetes discovery plugin.
	configuredDiscovery := engine.KubernetesDiscoveryPlugin(rawConfig)
	var flagDiscovery engine.KubernetesDiscovery
	if !configuredDiscovery {
		flagDiscovery, err = engine.NewKubernetesDiscovery(&opts.Config)
		if err != nil {
			setupLog.Error(err, "Failed to extract GKNN")
			return nil, nil, err
		}
		engineOpts = append(engineOpts, engine.WithEndpointDiscovery(flagDiscovery))
	}

	// Build the engine before the manager exists, so the manager's cache can be
	// scoped to the objects the notification sources watch.
	eng, err := engine.New(servingCtx, opts.Config, engineOpts...)
	if err != nil {
		setupLog.Error(err, "Failed to build EPP engine")
		return nil, nil, err
	}
	r.syncFromEngine(eng, recorder)
	gknn := eng.GKNN()
	ds := eng.Datastore()
	disc := eng.EndpointDiscovery()
	if configuredDiscovery {
		setupLog.Info("Kubernetes-backed discovery plugin supplies the endpoints; "+
			"built-in Pod discovery and the InferenceObjective and InferenceModelRewrite reconcilers are off",
			"discoveryPlugin", disc.TypedName(), "pool", gknn.Name, "namespace", gknn.Namespace)
	}

	// The InferenceObjective and InferenceModelRewrite reconcilers target the
	// InferencePool the discovery plugin serves.
	startCrdReconcilers := flagDiscovery != nil && flagDiscovery.TypedName().Type == k8sdiscovery.InferencePoolPluginType
	controllerCfg := controller.NewControllerConfig(startCrdReconcilers)
	controllerCfg.PopulateNonLeaderDatastore = r.featureGates[controller.HAPopulateNonLeaderDatastoreFeatureGate]
	if err := controllerCfg.PopulateControllerConfig(cfg); err != nil {
		setupLog.Error(err, "Failed to populate controller config")
		return nil, nil, err
	}

	// --- Setup Metrics Server ---
	r.registerMetrics(opts, rawConfig, ds, gknn.Name)
	// Register metrics handler.
	// Metrics endpoint is enabled in 'config/default/kustomization.yaml'. The Metrics options configure the server.
	// More info:
	// - https://pkg.go.dev/sigs.k8s.io/controller-runtime/pkg/metrics/server
	// - https://book.kubebuilder.io/reference/metrics.html
	metricsServerOptions := newMetricsServerOptions(opts.MetricsAddr(), opts.MetricsEndpointAuth)

	if err := runserver.ConfigureMetricsTLS(opts, &metricsServerOptions); err != nil {
		return nil, nil, err
	}

	isLeader := &atomic.Bool{}
	isLeader.Store(false)
	r.isLeader = isLeader

	overrides := append([]func(*ctrl.Options){opts.LeaderElectionOverride(),
		eng.NotificationCacheOverride()}, managerOverrides...)
	mgr, err := controller.NewDefaultManager(controllerCfg, gknn, cfg, metricsServerOptions, opts.EnableLeaderElection, overrides...)
	if err != nil {
		setupLog.Error(err, "Failed to create controller manager")
		return nil, nil, err
	}

	if opts.EnableLeaderElection {
		setupLog.Info("Leader election enabled")
		go func() {
			<-mgr.Elected()
			isLeader.Store(true)
			setupLog.Info("This instance is now the leader!")
		}()
	} else {
		// If leader election is disabled, all instances are "leaders" for readiness purposes.
		isLeader.Store(true)
	}

	if opts.EnablePprof {
		setupLog.Info("Setting pprof handlers")
		setPprofProfileRates(opts)
		if err = profiling.SetupPprofHandlers(mgr); err != nil {
			setupLog.Error(err, "Failed to setup pprof handlers")
			return nil, nil, err
		}
	}

	// --- Initialize Core EPP Components ---
	serverRunner := runserver.NewExtProcServerRunner(opts, controllerCfg, eng)
	adminHandlers := eng.AdminHandlers()
	if !opts.MetricsEndpointAuth {
		setupLog.Info("Config endpoint disabled: metrics-endpoint-auth is disabled", "path", engine.ConfigDebugPath)
	} else {
		adminHandlers[engine.ConfigDebugPath] = eng.ConfigDebugHandler()
	}
	if err = registerAdminHandlers(mgr, adminHandlers, opts.EnableEndpointsAPI); err != nil {
		setupLog.Error(err, "Failed to setup admin handlers")
		return nil, nil, err
	}
	if captureRecorder != nil {
		if err = runserver.SetupSchedulingCaptureHandlers(mgr, captureRecorder); err != nil {
			setupLog.Error(err, "Failed to setup scheduling capture handlers")
			return nil, nil, err
		}
	}
	if err = registerLogLevelHandler(mgr, opts.MetricsEndpointAuth); err != nil {
		setupLog.Error(err, "Failed to setup log-level handler")
		return nil, nil, err
	}
	if err := serverRunner.SetupWithManager(mgr); err != nil {
		setupLog.Error(err, "Failed to setup EPP engine")
		return nil, nil, err
	}

	// --- Configure ExtProc and Health Servers ---
	// Keep the ext_proc and health servers OUT of the manager so they outlive
	// it. Run() runs them on a context that is only cancelled after the drain
	// window, so on SIGTERM the manager stops (releasing the leader lease) while
	// these keep serving. `draining` is flipped by Run() so readiness/ext_proc
	// health go NOT_SERVING and the pod is drained from the Service endpoints. A
	// DrainTimeout of 0 stops them as soon as the manager terminates.
	r.draining = &atomic.Bool{}
	r.serverRunner = serverRunner
	r.healthGRPCPort = opts.GRPCHealthPort
	r.healthGRPCServer = newHealthGRPCServer(ctrl.Log.WithName("health"), eng, isLeader, r.draining, opts.EnableLeaderElection, extProcReadiness{serverRunner})
	return mgr, ds, nil
}

// registerMetrics registers the EPP metrics, labeled with poolName, and the
// collectors that report ds.
func (r *Runner) registerMetrics(opts *runserver.Options, rawConfig *configapiv1.EndpointPickerConfig, ds datastore.Datastore, poolName string) {
	setupLog.Info("fairness_id metric label cap", "limit", opts.FairnessIDMetricLabelLimit, "pinnedFairnessIDs", metricsutil.PinnedFairnessIDCount())
	r.customCollectors = append(r.customCollectors, collectors.NewInferencePoolMetricsCollector(ds))
	metrics.RegisterWithOptions(metricsRegisterOptions(rawConfig), r.customCollectors...)
	metrics.InitFairnessIDResolutionMetrics(poolName)
	metrics.RecordInferenceExtensionInfo(version.CommitSHA, version.BuildRef)
}

func (r *Runner) rawConfigResult(rawConfig *configapiv1.EndpointPickerConfig) *engine.RawConfigResult {
	if rawConfig == nil {
		return nil
	}
	if r.rawConfig == rawConfig {
		return &engine.RawConfigResult{
			RawConfig:           r.rawConfig,
			StartupSourceConfig: r.startupSourceConfig,
			StartupConfigBytes:  r.startupConfigBytes,
			FeatureGates:        r.featureGates,
		}
	}
	return &engine.RawConfigResult{
		RawConfig:           rawConfig,
		StartupSourceConfig: rawConfig.DeepCopy(),
		FeatureGates:        r.featureGates,
	}
}

func (r *Runner) syncFromEngine(eng *engine.Engine, recorder *decisionhistory.Recorder) {
	r.PluginHandle = eng.PluginHandle()
	r.reloadableScheduler = eng.ReloadableScheduler()
	r.decisionRecorder = recorder
}

// metricsRegisterOptions maps the configuration file's metrics section onto the
// metrics package. Both discovery paths call it with the same parsed config, and
// both call it before registration because the histograms are built there and
// are process-wide. The edges themselves are validated with the rest of the
// configuration in pkg/epp/config/loader, so startup has already failed by here
// if they are unusable.
func metricsRegisterOptions(rawConfig *configapiv1.EndpointPickerConfig) metrics.RegisterOptions {
	if rawConfig == nil || rawConfig.Metrics == nil {
		return metrics.RegisterOptions{}
	}
	return metrics.RegisterOptions{
		RequestTPOTBuckets: rawConfig.Metrics.RequestTPOTBuckets,
		RequestITLBuckets:  rawConfig.Metrics.RequestITLBuckets,
	}
}

// newMetricsServerOptions configures the EPP metrics server. OpenMetrics is
// enabled because exemplars only exist in that format.
func newMetricsServerOptions(addr string, authEnabled bool) metricsserver.Options {
	opts := metricsserver.Options{
		BindAddress: addr,
		HandlerOpts: []func(*promhttp.HandlerOpts){
			func(o *promhttp.HandlerOpts) { o.EnableOpenMetrics = true },
		},
	}
	if authEnabled {
		opts.FilterProvider = filters.WithAuthenticationAndAuthorization
	}
	return opts
}

// NewEndpointPoolFromOptions constructs an EndpointPool from standalone options.
// This is shared between the production runner and standalone integration tests.
func NewEndpointPoolFromOptions(
	namespace string,
	name string,
	endpointSelector labels.Selector,
	endpointTargetPorts []int,
) (*datalayer.EndpointPool, error) {
	return engine.NewEndpointPoolFromOptions(namespace, name, endpointSelector, endpointTargetPorts)
}

func (r *Runner) parseConfigurationPhaseOne(ctx context.Context, opts *runserver.Options) (*configapiv1.EndpointPickerConfig, error) {
	// parseConfigurationPhaseOne is idempotent: Run() calls it to decide
	// between the K8s and file-discovery paths, and the K8s path's setup()
	// then calls it a second time. Cache the parsed config so we don't
	// re-read the file, re-register plugins/feature gates, or re-emit the
	// data-layer setup logs.
	if r.rawConfig != nil {
		return r.rawConfig, nil
	}

	loadRawConfig := engine.LoadRawConfig
	if opts.ValidateConfig {
		loadRawConfig = engine.LoadRawConfigForValidation
	}
	loaded, err := loadRawConfig(ctx, &opts.Config)
	if err != nil {
		return nil, err
	}
	r.featureGates = loaded.FeatureGates
	setupLog.Info("Data layer: ENABLED")
	r.rawConfig = loaded.RawConfig
	r.startupSourceConfig = loaded.StartupSourceConfig
	r.startupConfigBytes = loaded.StartupConfigBytes
	return r.rawConfig, nil
}

func (r *Runner) parseConfigurationPhaseTwo(ctx context.Context, rawConfig *configapiv1.EndpointPickerConfig, ds datastore.Datastore, refreshMetricsInterval time.Duration) (*config.Config, error) {
	cfg, handle, rcCfg, err := engine.InstantiateConfig(ctx, rawConfig, ds, r.dlRuntime, refreshMetricsInterval, r.requestControlConfig, nil)
	if err != nil {
		return nil, err
	}
	r.PluginHandle = handle
	r.requestControlConfig = rcCfg
	r.schedulerConfig = cfg.SchedulerConfig
	return cfg, nil
}

func (r *Runner) newRuntimeScheduler(opts *runserver.Options, initial *scheduling.Scheduler) requestcontrol.Scheduler {
	sched, reloadable := engine.NewRuntimeScheduler(opts.WatchConfigFile, initial)
	r.reloadableScheduler = reloadable
	return sched
}

func (r *Runner) runConfigWatcher(ctx context.Context, opts *runserver.Options) error {
	return engine.RunConfigWatcher(ctx, engine.ConfigReloaderConfig{
		ConfigFile:          opts.ConfigFile,
		FeatureGates:        opts.FeatureGates,
		StartupSourceConfig: r.startupSourceConfig,
		StartupConfigBytes:  r.startupConfigBytes,
		Profiles:            r.rawConfig.SchedulingProfiles,
		PluginHandle:        r.PluginHandle,
		Scheduler:           r.reloadableScheduler,
		DecisionRecorder:    r.decisionRecorder,
	})
}

func (r *Runner) setupMetricsCollection(opts *runserver.Options) datalayer.EndpointFactory {
	r.dlRuntime = datalayer.NewRuntime(opts.RefreshMetricsInterval)
	return r.dlRuntime
}

// newHealthGRPCServer builds the gRPC health server backed by eng. draining may
// be nil (graceful drain disabled); when non-nil and set, non-liveness checks
// report NOT_SERVING.
func newHealthGRPCServer(logger logr.Logger, eng *engine.Engine, isLeader, draining *atomic.Bool, leaderElectionEnabled bool, extraReadinessCheckers ...fwkplugin.ReadinessChecker) *grpc.Server {
	// Envoy health-checks over the ext_proc cluster's connection, so it sends that cluster's keepalive pings here too.
	srv := grpc.NewServer(runserver.KeepaliveEnforcementPolicy())
	healthPb.RegisterHealthServer(srv, &healthServer{
		logger:                logger,
		engine:                eng,
		isLeader:              isLeader,
		leaderElectionEnabled: leaderElectionEnabled,
		readinessCheckers:     extraReadinessCheckers,
		draining:              draining,
	})
	return srv
}

// setPprofProfileRates sets the process-wide mutex and block profile rates that
// feed the /debug/pprof/mutex and /debug/pprof/block handlers.
func setPprofProfileRates(opts *runserver.Options) {
	runtime.SetMutexProfileFraction(opts.PprofMutexProfileFraction)
	runtime.SetBlockProfileRate(opts.PprofBlockProfileRate)
}

// resolveEnvDefaults fills unset engine configuration fields from the environment.
func resolveEnvDefaults(opts *runserver.Options) {
	if opts.PoolNamespace == "" {
		opts.PoolNamespace = os.Getenv("NAMESPACE")
	}
	if opts.PodName == "" {
		opts.PodName = os.Getenv("POD_NAME")
	}
	if opts.StartupConfigRevision == "" {
		opts.StartupConfigRevision = os.Getenv("EPP_STARTUP_CONFIG_REVISION")
	}
}

func (r *Runner) validateConfig(ctx context.Context, opts *runserver.Options, rawConfig *configapiv1.EndpointPickerConfig) error {
	resolveEnvDefaults(opts)
	return engine.ValidateConfig(ctx, opts.Config,
		engine.WithLogger(setupLog),
		engine.WithRawConfig(r.rawConfigResult(rawConfig)),
		engine.WithRequestControlConfig(r.requestControlConfig),
	)
}

// runWithFileDiscovery runs the EPP in engine.RunModeNonK8s: it builds the EPP
// server stack without a Kubernetes cluster or controller manager and runs the
// configured discovery plugin in a runnable group.
// SIGTERM starts GracefulStop immediately, without a DrainTimeout window or
// readiness draining. Only already-open streams finish.
func (r *Runner) runWithFileDiscovery(ctx context.Context, opts *runserver.Options, rawConfig *configapiv1.EndpointPickerConfig) error {
	// The standalone metrics server serves its handlers without the
	// metrics-endpoint authentication and authorization filters, and the
	// capture endpoints start captures and serve request IDs, so the flag is
	// refused rather than served unauthenticated.
	if opts.EnableSchedulingCapture {
		return fmt.Errorf("flag %q is not supported in file-discovery mode: the standalone metrics server has no metrics-endpoint authentication", "enable-scheduling-capture")
	}
	r.servingCtx, r.cancelServing = context.WithCancel(context.WithoutCancel(ctx))
	defer r.stopServing()

	// The standalone metrics server serves its handlers without the
	// metrics-endpoint authentication and authorization filters, and a
	// scheduling decision exposes request IDs and model names, so decision
	// history is refused here rather than served unauthenticated.
	if opts.SchedulingDecisionsHistory > 0 {
		err := fmt.Errorf("flag %q is not supported in file-discovery mode: the standalone metrics server serves the decision endpoint without metrics-endpoint authentication", "scheduling-decisions-history")
		setupLog.Error(err, "Failed to start EPP")
		return err
	}

	if opts.EnablePprof {
		setPprofProfileRates(opts)
	}

	// On bare metal / Slurm / Ray (or any deployment without the K8s Downward
	// API), neither --pool-namespace nor the NAMESPACE env var is set, so the
	// pool ends up labeled with the literal "default" -- a Kubernetes-flavored
	// string that is meaningless outside K8s. Behavior is unaffected; only
	// metrics labels and log fields look wrong. Warn so operators set
	// --pool-namespace explicitly for their environment.
	if opts.PoolNamespace == "" && os.Getenv("NAMESPACE") == "" {
		setupLog.Info("file-discovery mode: pool namespace defaulted to "+
			engine.DefaultPoolNamespace+"; pass --pool-namespace to label "+
			"metrics and logs for your environment",
			"namespace", engine.DefaultPoolNamespace)
	}
	resolveEnvDefaults(opts)

	// File mode runs without a controller manager, so several Kubernetes-only
	// features are inactive: the InferenceModelRewrite and InferenceObjective
	// reconcilers never start, any "k8s-notification-source" plugin cannot
	// bind without a controller manager, and peer discovery does not run.
	// Cross-replica syncing remains active for syncers that do not consume the
	// peer set.
	// Surface this once at startup so operators porting a K8s config see why
	// related behavior differs.
	//
	// Note on InferenceObjective: without --objectives-file, per-request
	// priority falls back to Director.defaultPriority (see
	// pkg/epp/requestcontrol/director.go). Static priority bands configured in
	// EndpointPickerConfig.flowControl are honored and applied via the FlowControl
	// layer when the feature gate is enabled.
	setupLog.Info("file-discovery mode: Kubernetes-only features are inactive " +
		"(InferenceModelRewrite, InferenceObjective reconciler, peer discovery, " +
		"and any k8s-notification-source data layer plugins); see docs/discovery.md")

	var metricsTLS *tls.Config
	if opts.MetricsCertDir != "" {
		var err error
		if metricsTLS, err = metricsTLSConfig(ctx, opts); err != nil {
			return err
		}
	}

	eng, err := engine.New(r.servingCtx, opts.Config,
		engine.WithLogger(ctrl.Log.WithName("engine")),
		engine.WithRawConfig(r.rawConfigResult(rawConfig)),
		engine.WithRequestControlConfig(r.requestControlConfig),
	)
	if err != nil {
		return err
	}
	r.syncFromEngine(eng, nil)
	stop := context.AfterFunc(ctx, r.drainPlugins)
	defer stop()
	ds := eng.Datastore()
	disc := eng.EndpointDiscovery()
	gknn := eng.GKNN()
	namespace, poolName := gknn.Namespace, gknn.Name

	serverRunner := runserver.NewExtProcServerRunner(opts, controller.NewControllerConfig(false), eng)
	if r.grpcListener != nil {
		serverRunner.GrpcListener = r.grpcListener
	}

	r.registerMetrics(opts, rawConfig, ds, poolName)

	setupLog.Info("EPP starting (file discovery mode)",
		"grpcPort", opts.GRPCPort,
		"pool", poolName,
		"namespace", namespace,
		"discoveryPlugin", disc.TypedName())

	isLeader := &atomic.Bool{}
	isLeader.Store(true)

	healthSrv := newHealthGRPCServer(ctrl.Log.WithName("health"), eng, isLeader, nil, false, extProcReadiness{serverRunner})

	g := newRunnableGroup()
	g.Add("engine", eng.Start)
	// epp-server and health wait for the discovery plugin's initial sync before
	// going live, so requests and probes never observe an empty datastore. See
	// EndpointDiscovery.Ready contract.
	g.Add("epp-server", func(ctx context.Context) error {
		select {
		case <-disc.Ready():
		case <-ctx.Done():
			return ctx.Err()
		}
		return serverRunner.AsRunnable(ctrl.Log.WithName("ext-proc")).Start(ctx)
	})
	g.Add("health", func(ctx context.Context) error {
		select {
		case <-disc.Ready():
		case <-ctx.Done():
			return ctx.Err()
		}
		if r.healthListener != nil {
			return runnable.NoLeaderElection(runnable.GRPCServerOnListener("health", healthSrv, r.healthListener)).Start(ctx)
		}
		return runnable.NoLeaderElection(runnable.GRPCServer("health", healthSrv, opts.GRPCHealthPort)).Start(ctx)
	})
	g.Add("metrics", func(ctx context.Context) error {
		var endpointsAPI http.Handler
		if opts.EnableEndpointsAPI {
			endpointsAPI = serverRunner.Engine.AdminHandlers()[engine.EndpointsAPIPath]
		}
		return serveMetrics(ctx, opts.MetricsAddr(), metricsTLS, opts.EnablePprof, r.PluginHandle, endpointsAPI)
	})
	// A canceled context is the normal shutdown. Any other error ends the
	// process with exit status 1 and is logged by runFileDiscovery. The error is
	// returned unwrapped so errors.Is still matches context.Canceled.
	return g.Run(ctx)
}

// runFileDiscovery runs the EPP in runModeNonK8s and logs the error it
// returns, so every failure of the mode is named in one place. A canceled
// context is the normal shutdown and stays unlogged. The mode serves every
// configured discovery plugin that needs no Kubernetes objects; file-discovery
// is the in-tree one.
func (r *Runner) runFileDiscovery(ctx context.Context, opts *runserver.Options, rawConfig *configapiv1.EndpointPickerConfig) error {
	err := r.runWithFileDiscovery(ctx, opts, rawConfig)
	if err != nil && !errors.Is(err, context.Canceled) {
		setupLog.Error(err, "File discovery mode failed")
	}
	return err
}

func registerAdminHandlers(registrar engine.MetricsHandlerRegistrar, handlers map[string]http.Handler, enableEndpointsAPI bool) error {
	for _, path := range slices.Sorted(maps.Keys(handlers)) {
		if path == engine.EndpointsAPIPath && !enableEndpointsAPI {
			continue
		}
		if err := registrar.AddMetricsServerExtraHandler(path, handlers[path]); err != nil {
			return fmt.Errorf("register admin handler %s: %w", path, err)
		}
	}
	return nil
}

func registerLogLevelHandler(registrar engine.MetricsHandlerRegistrar, authEnabled bool) error {
	if !authEnabled {
		setupLog.Info("Dynamic log-level endpoint disabled: metrics-endpoint-auth is disabled", "path", logutil.LogLevelDebugPath)
		return nil
	}
	if err := registrar.AddMetricsServerExtraHandler(
		logutil.LogLevelDebugPath,
		logutil.NewLogLevelHandler(logutil.AtomicLevel(), ctrl.Log.WithName("logging")),
	); err != nil {
		return fmt.Errorf("register log-level handler %s: %w", logutil.LogLevelDebugPath, err)
	}
	return nil
}

// metricsShutdownTimeout bounds graceful shutdown of the metrics server so a
// scraper holding a connection at process exit cannot block termination.
const metricsShutdownTimeout = 5 * time.Second

// metricsTLSConfig returns the TLS config of the standalone metrics server. It
// applies the same settings as the controller-runtime metrics server. A changed
// key pair in --metrics-cert-dir is reloaded until ctx ends.
func metricsTLSConfig(ctx context.Context, opts *runserver.Options) (*tls.Config, error) {
	var mo metricsserver.Options
	if err := runserver.ConfigureMetricsTLS(opts, &mo); err != nil {
		return nil, err
	}
	cert, err := tls.LoadX509KeyPair(filepath.Join(mo.CertDir, "tls.crt"), filepath.Join(mo.CertDir, "tls.key"))
	if err != nil {
		return nil, fmt.Errorf("metrics TLS: load key pair from %q: %w", mo.CertDir, err)
	}
	reloader, err := common.NewCertReloader(ctx, mo.CertDir, &cert)
	if err != nil {
		return nil, fmt.Errorf("metrics TLS: start certificate reloader: %w", err)
	}
	cfg := &tls.Config{
		MinVersion: tls.VersionTLS12,
		GetCertificate: func(*tls.ClientHelloInfo) (*tls.Certificate, error) {
			return reloader.Get(), nil
		},
	}
	for _, opt := range mo.TLSOpts {
		opt(cfg)
	}
	return cfg, nil
}

// serveMetrics starts a standalone Prometheus metrics server. It serves HTTPS
// with tlsConfig when non-nil and plain HTTP otherwise.
//
// EPP metrics are registered with controller-runtime's registry (see
// pkg/epp/metrics.Register), not the prometheus default registry. The handler
// must serve ctrlmetrics.Registry directly; promhttp.Handler() would expose only
// Go runtime/process metrics and silently omit every EPP metric.
// endpointsAPI is served at engine.EndpointsAPIPath when non-nil.
func serveMetrics(ctx context.Context, addr string, tlsConfig *tls.Config, enablePprof bool, plugins fwkplugin.HandlePlugins, endpointsAPI http.Handler) error {
	mux := http.NewServeMux()
	mux.Handle("/metrics", promhttp.HandlerFor(ctrlmetrics.Registry, promhttp.HandlerOpts{EnableOpenMetrics: true}))
	if enablePprof {
		for path, h := range profiling.PprofHandlers() {
			mux.Handle(path, h)
		}
	}
	mux.Handle(engine.PluginStateDebugPath, engine.NewPluginStateDebugHandler(plugins))
	if endpointsAPI != nil {
		mux.Handle(engine.EndpointsAPIPath, endpointsAPI)
	}
	srv := &http.Server{Addr: addr, Handler: mux, TLSConfig: tlsConfig, ReadHeaderTimeout: 10 * time.Second}
	go func() {
		<-ctx.Done()
		shutdownCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), metricsShutdownTimeout)
		defer cancel()
		_ = srv.Shutdown(shutdownCtx)
	}()
	listenAndServe := srv.ListenAndServe
	if tlsConfig != nil {
		listenAndServe = func() error { return srv.ListenAndServeTLS("", "") }
	}
	if err := listenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
		return fmt.Errorf("metrics server: %w", err)
	}
	return nil
}

func toRawMap(cfg *configapiv1.EndpointPickerConfig) map[string]any {
	if cfg == nil {
		return nil
	}
	var rawMap map[string]any
	bytes, err := json.Marshal(cfg)
	if err != nil {
		return map[string]any{
			"error": fmt.Sprintf("failed to marshal raw config: %v", err),
		}
	}
	if err := json.Unmarshal(bytes, &rawMap); err != nil {
		return map[string]any{
			"error": fmt.Sprintf("failed to unmarshal raw config map: %v", err),
		}
	}
	return rawMap
}
