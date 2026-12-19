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
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"net"
	"net/http"
	"os"
	"slices"
	"sync/atomic"
	"time"

	"github.com/go-logr/logr"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/promhttp"
	"github.com/spf13/pflag"
	"go.opentelemetry.io/otel/trace"
	"google.golang.org/grpc"
	healthPb "google.golang.org/grpc/health/grpc_health_v1"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	clientgoscheme "k8s.io/client-go/kubernetes/scheme"
	"k8s.io/client-go/rest"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/cache"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/apiutil"
	"sigs.k8s.io/controller-runtime/pkg/manager"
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
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts"
	fccontroller "github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/controller"
	fceviction "github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/eviction"
	fcregistry "github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/registry"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkfc "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	k8sdiscovery "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/discovery/k8s"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/discovery/k8speer"
	evictfiltering "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/eviction/filtering"
	evictordering "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/eviction/ordering"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/saturationdetector/concurrency"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/saturationdetector/utilization"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics/collectors"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling/decisionhistory"
	runserver "github.com/llm-d/llm-d-router/pkg/epp/server"
	"github.com/llm-d/llm-d-router/pkg/epp/statesync"
	"github.com/llm-d/llm-d-router/version"
)

// eppComponentName names the EPP in logs, tracing and the startup build message.
const eppComponentName = "llm-d-epp"

var (
	setupLog = ctrl.Log.WithName("setup")

	// errSchedulerConfigMissing reports a configuration that sets no scheduler.
	errSchedulerConfigMissing = errors.New("scheduler config must be set either by config api or through code")
)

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
	parserRegistry       *parsing.ParserRegistry
	dlRuntime            *datalayer.Runtime
	// flowControlSyncer is the syncer set under flowControl.crossReplica, nil when unset or when the
	// flowControl feature gate is off.
	flowControlSyncer fwkdl.CrossReplicaSyncer
	// Serving dependencies must outlive SIGTERM until ext_proc finishes its streams.
	servingCtx    context.Context
	cancelServing context.CancelFunc
	PluginHandle  fwkplugin.Handle
	// rawConfig caches the result of parseConfigurationPhaseOne.
	rawConfig           *configapiv1.EndpointPickerConfig
	startupSourceConfig *configapiv1.EndpointPickerConfig
	startupConfigBytes  []byte
	reloadableScheduler *scheduling.ReloadableScheduler
	// decisionRecorder backs /debug/scheduling/recent. Nil unless
	// --scheduling-decisions-history is set.
	decisionRecorder *decisionhistory.Recorder
	// endpointDiscovery is the Kubernetes discovery plugin setup() builds from
	// the flags. parseConfigurationPhaseTwo adds it to the plugin handle.
	endpointDiscovery engine.KubernetesDiscovery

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

	// Apply the process-wide plugin-state staleness threshold before any plugin is instantiated.
	fwkplugin.SetDefaultStalenessThreshold(opts.PluginStateStalenessThreshold)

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

	r.servingCtx, r.cancelServing = context.WithCancel(context.WithoutCancel(ctx))
	defer r.cancelServing()

	// --- Get Kubernetes Config ---
	cfg, err := ctrl.GetConfig()
	if err != nil {
		setupLog.Error(err, "Failed to get Kubernetes rest config")
		return err
	}

	mgr, _, err := r.setup(ctx, r.servingCtx, cfg, opts, nil)
	if err != nil {
		return err
	}

	return r.runWithGracefulShutdown(ctx, mgr, opts.EnableLeaderElection, opts.DrainTimeout)
}

// runWithGracefulShutdown runs the ext_proc and health servers on a context that
// outlives the manager; see serveWithDrain. setup() has stashed the servers on r.
func (r *Runner) runWithGracefulShutdown(ctx context.Context, mgr ctrl.Manager, leaderElection bool, drainTimeout time.Duration) error {
	extProc := func(c context.Context) error {
		return r.serverRunner.AsRunnable(ctrl.Log.WithName("ext-proc")).Start(c)
	}
	health := func(c context.Context) error {
		return runnable.NoLeaderElection(runnable.GRPCServer("health", r.healthGRPCServer, r.healthGRPCPort)).Start(c)
	}
	// Without leader election setup() sets isLeader for readiness alone, so it
	// says nothing about a lease.
	var elected *atomic.Bool
	if leaderElection {
		elected = r.isLeader
	}
	return serveWithDrain(ctx, mgr.Start, extProc, health, r.draining, elected, drainTimeout)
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
	if r.cancelServing != nil {
		r.cancelServing()
	}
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
	rawConfig, err := r.parseConfigurationPhaseOne(ctx, opts)
	if err != nil {
		setupLog.Error(err, "Failed to parse configuration")
		return nil, nil, err
	}
	setupLog.Info("Raw config after phase one", "config", toRawMap(rawConfig))

	epf := r.setupMetricsCollection(opts)
	// configuredDiscovery is set when a configured plugin registered with
	// RegisterKubernetesDiscovery supplies the endpoints. Otherwise the flags
	// select a built-in Kubernetes discovery plugin.
	configuredDiscovery := engine.KubernetesDiscoveryPlugin(rawConfig)
	var gknn common.GKNN
	if configuredDiscovery {
		pluginGKNN, err := engine.PluginDiscoveryGKNN(opts.PoolName, opts.PoolNamespace)
		if err != nil {
			setupLog.Error(err, "Failed to extract GKNN")
			return nil, nil, err
		}
		gknn = *pluginGKNN
	} else {
		flagDiscovery, err := engine.NewKubernetesDiscovery(&opts.Config)
		if err != nil {
			setupLog.Error(err, "Failed to extract GKNN")
			return nil, nil, err
		}
		r.endpointDiscovery = flagDiscovery
		gknn = flagDiscovery.PoolGKNN()
	}

	// The InferenceObjective and InferenceModelRewrite reconcilers target the
	// InferencePool the discovery plugin serves.
	startCrdReconcilers := r.endpointDiscovery != nil && r.endpointDiscovery.TypedName().Type == k8sdiscovery.InferencePoolPluginType
	controllerCfg := controller.NewControllerConfig(startCrdReconcilers)
	controllerCfg.PopulateNonLeaderDatastore = r.featureGates[controller.HAPopulateNonLeaderDatastoreFeatureGate]
	if err := controllerCfg.PopulateControllerConfig(cfg); err != nil {
		setupLog.Error(err, "Failed to populate controller config")
		return nil, nil, err
	}

	var ds datastore.Datastore
	if configuredDiscovery {
		// No InferencePool exists; the pool only names the endpoints the
		// discovery plugin reports.
		ds = datastore.NewDatastore(servingCtx, epf).WithEndpointPool(datalayer.NewEndpointPool(gknn.Namespace, gknn.Name))
	} else {
		ds, err = setupDatastore(servingCtx, epf, startCrdReconcilers,
			gknn.Namespace, gknn.Name, opts.EndpointSelector, opts.EndpointTargetPorts)
		if err != nil {
			setupLog.Error(err, "Failed to setup datastore")
			return nil, nil, err
		}
	}
	ds.WithDataParallelStartRankLabel(opts.DataParallelStartRankLabel)
	eppConfig, err := r.parseConfigurationPhaseTwo(servingCtx, rawConfig, ds, opts.RefreshMetricsInterval)
	if err != nil {
		setupLog.Error(err, "Failed to parse configuration")
		return nil, nil, err
	}
	setupLog.Info("EPP config after phase two", "config", eppConfig)

	var disc fwkdl.EndpointDiscovery
	if configuredDiscovery {
		if disc, err = engine.ResolveEndpointDiscovery(r.PluginHandle, rawConfig); err != nil {
			setupLog.Error(err, "Failed to resolve discovery plugin")
			return nil, nil, err
		}
		setupLog.Info("Kubernetes-backed discovery plugin supplies the endpoints; "+
			"built-in Pod discovery and the InferenceObjective and InferenceModelRewrite reconcilers are off",
			"discoveryPlugin", disc.TypedName(), "pool", gknn.Name, "namespace", gknn.Namespace)
	} else {
		disc = r.endpointDiscovery
	}

	// Configure the data layer before the manager exists, so the manager's
	// cache can be scoped to the objects the notification sources watch.
	scheduler, err := r.configureServing(opts, eppConfig)
	if err != nil {
		setupLog.Error(err, "Failed to configure EPP components")
		return nil, nil, err
	}
	if configuredDiscovery {
		if err := engine.CheckKubernetesDiscoveryNotificationSource(r.dlRuntime, disc); err != nil {
			setupLog.Error(err, "Invalid discovery plugin")
			return nil, nil, err
		}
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
		notificationCacheOverride(r.dlRuntime.NotificationCacheByObject())}, managerOverrides...)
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
		if err = profiling.SetupPprofHandlers(mgr); err != nil {
			setupLog.Error(err, "Failed to setup pprof handlers")
			return nil, nil, err
		}
	}

	if opts.SchedulingDecisionsHistory > 0 {
		r.decisionRecorder = decisionhistory.NewRecorder(opts.SchedulingDecisionsHistory, opts.SchedulingDecisionsTopEndpoints)
	}

	// --- Initialize Core EPP Components ---
	// The discovery plugin's notification sources populate the datastore, so
	// they follow the same leader-election rule as the datastore reconcilers.
	if r.endpointDiscovery != nil {
		r.endpointDiscovery.Bind(ds, mgr.GetCache())
	}
	r.dlRuntime.RunNotificationsOnNonLeaders(controllerCfg.PopulateNonLeaderDatastore)
	if err := r.dlRuntime.Start(servingCtx, mgr); err != nil {
		setupLog.Error(err, "failed to initialize data layer")
		return nil, nil, err
	}
	if err := mgr.Add(runnable.NoLeaderElection(manager.RunnableFunc(func(ctx context.Context) error {
		return disc.Start(ctx, fwkdl.NewDiscoveryNotifier(ds))
	}))); err != nil {
		setupLog.Error(err, "Failed to setup endpoint discovery")
		return nil, nil, err
	}

	var engineCheckers []fwkplugin.ReadinessChecker
	if r.PluginHandle != nil {
		engineCheckers = pluginReadinessCheckers(r.PluginHandle.GetAllPlugins())
	}
	engineCheckers = append(engineCheckers, r.dlRuntime)
	if configuredDiscovery {
		engineCheckers = append(engineCheckers, engine.DiscoveryReadiness{EndpointDiscovery: disc})
	}
	endpointsReady := engine.EndpointsAPIReady(ds, disc, configuredDiscovery)
	serverRunner, _ := r.newServerRunner(servingCtx, opts, eppConfig, ds, scheduler, gknn, controllerCfg, nil, engineCheckers, endpointsReady)

	if r.PluginHandle == nil {
		setupLog.Info("Plugin state debug handler not registered: plugin handle unavailable")
	}
	if err = registerAdminHandlers(mgr, serverRunner.Engine.AdminHandlers(), opts.EnableEndpointsAPI); err != nil {
		setupLog.Error(err, "Failed to setup admin handlers")
		return nil, nil, err
	}

	if err := serverRunner.SetupWithManager(mgr); err != nil {
		setupLog.Error(err, "Failed to setup EPP controllers")
		return nil, nil, err
	}
	if err := r.setupPeerDiscovery(mgr, rawConfig, gknn.Namespace); err != nil {
		setupLog.Error(err, "Failed to setup peer discovery")
		return nil, nil, err
	}

	// --- Add Runnables to Manager ---
	// Keep the ext_proc and health servers OUT of the manager so they outlive
	// it. Run() runs them on a context that is only cancelled after the drain
	// window, so on SIGTERM the manager stops (releasing the leader lease) while
	// these keep serving. `draining` is flipped by Run() so readiness/ext_proc
	// health go NOT_SERVING and the pod is drained from the Service endpoints. A
	// DrainTimeout of 0 stops them as soon as the manager terminates.
	r.draining = &atomic.Bool{}
	r.serverRunner = serverRunner
	r.healthGRPCPort = opts.GRPCHealthPort
	readinessCheckers := append(slices.Clone(engineCheckers), extProcReadiness{serverRunner})
	r.healthGRPCServer = newHealthGRPCServer(ctrl.Log.WithName("health"), ds, isLeader, r.draining, opts.EnableLeaderElection, r.appProtocolSupporters(), readinessCheckers)
	if opts.WatchConfigFile {
		if err := mgr.Add(runnable.NoLeaderElection(manager.RunnableFunc(func(ctx context.Context) error {
			return r.runConfigWatcher(ctx, opts)
		}))); err != nil {
			return nil, nil, err
		}
	}
	return mgr, ds, nil
}

// notificationCacheOverride returns a manager option override that adds the
// cache scopes of scoped notification sources (see
// datalayer.Runtime.NotificationCacheByObject). A GVK the manager already
// scopes, such as Pods in the pool namespace, keeps the manager's scope.
func notificationCacheOverride(byObject map[client.Object]cache.ByObject) func(*ctrl.Options) {
	return func(o *ctrl.Options) {
		if len(byObject) == 0 {
			return
		}
		if o.Cache.ByObject == nil {
			o.Cache.ByObject = make(map[client.Object]cache.ByObject, len(byObject))
		}
		scoped := make(map[schema.GroupVersionKind]bool, len(o.Cache.ByObject))
		for obj := range o.Cache.ByObject {
			if gvk, err := apiutil.GVKForObject(obj, o.Scheme); err == nil {
				scoped[gvk] = true
			}
		}
		for obj, scope := range byObject {
			gvk := obj.GetObjectKind().GroupVersionKind()
			if scoped[gvk] {
				setupLog.Info("Notification source scope ignored: the manager already scopes this kind", "gvk", gvk.String())
				continue
			}
			o.Cache.ByObject[obj] = scope
		}
	}
}

// registerMetrics registers the EPP metrics, labeled with poolName, and the
// collectors that report ds.
func (r *Runner) registerMetrics(opts *runserver.Options, rawConfig *configapiv1.EndpointPickerConfig, ds datastore.Datastore, poolName string) {
	metricsutil.SetFairnessIDLabelLimit(opts.FairnessIDMetricLabelLimit)
	setupLog.Info("fairness_id metric label cap", "limit", opts.FairnessIDMetricLabelLimit, "pinnedFairnessIDs", metricsutil.PinnedFairnessIDCount())
	r.customCollectors = append(r.customCollectors, collectors.NewInferencePoolMetricsCollector(ds))
	metrics.RegisterWithOptions(metricsRegisterOptions(rawConfig), r.customCollectors...)
	metrics.InitFairnessIDResolutionMetrics(poolName)
	metrics.RecordInferenceExtensionInfo(version.CommitSHA, version.BuildRef)
}

// configureServing builds the scheduler, validates the stability of the
// instantiated plugins and configures the data layer. It runs after
// parseConfigurationPhaseTwo. Starting the data layer is left to the caller.
func (r *Runner) configureServing(opts *runserver.Options, eppConfig *config.Config) (requestcontrol.Scheduler, error) {
	if r.schedulerConfig == nil {
		return nil, errSchedulerConfigMissing
	}
	setupLog.Info("parsed config", "scheduler-config", r.schedulerConfig)
	scheduler := r.newRuntimeScheduler(opts, scheduling.NewSchedulerWithConfig(r.schedulerConfig).WithDecisionRecorder(r.decisionRecorder))

	if err := fwkplugin.ValidatePluginStability(r.PluginHandle, opts.AllowExperimentalPlugins); err != nil {
		return nil, fmt.Errorf("plugin stability validation failed: %w", err)
	}
	if err := r.configureDatalayer(eppConfig.DataConfig); err != nil {
		return nil, fmt.Errorf("failed to configure datalayer: %w", err)
	}
	return scheduler, nil
}

// newServerRunner builds admission control, the director and the ext_proc
// server runner for the pool identified by gknn. objectivePriorities are
// provisioned as flow control priority bands before the server runner is
// returned.
func (r *Runner) newServerRunner(ctx context.Context, opts *runserver.Options, eppConfig *config.Config, ds datastore.Datastore,
	scheduler requestcontrol.Scheduler, gknn common.GKNN, controllerCfg controller.ControllerConfig,
	objectivePriorities map[int]struct{}, readinessCheckers []fwkplugin.ReadinessChecker, endpointsReady func() bool) (*runserver.ExtProcServerRunner, contracts.PriorityBandControlPlane) {
	endpointCandidates := contracts.EndpointCandidates(requestcontrol.NewDatastoreEndpointCandidates(ds,
		requestcontrol.WithDisableEndpointSubsetFilter(opts.DisableEndpointSubsetFilter)))
	endpointCandidates, admissionController, bandControlPlane, requestEvictor := r.initAdmissionControl(ctx, opts, eppConfig, endpointCandidates, gknn.Name, gknn.NamespacedName.String())
	engine.ProvisionObjectiveBands(bandControlPlane, objectivePriorities)

	director := requestcontrol.NewDirectorWithConfig(ds, scheduler, admissionController, endpointCandidates, r.requestControlConfig, gknn.Name)
	var evictionLookup engine.EvictionLookup
	if requestEvictor != nil {
		director.SetRequestEvictor(requestEvictor)
		if reg := requestEvictor.EvictionRegistry(); reg != nil {
			evictionLookup = reg
		}
	}

	responders := r.requestControlConfig.Responders()
	eng := engine.NewWithDependencies(engine.Dependencies{
		Config:                     opts.Config,
		GKNN:                       gknn,
		Datastore:                  ds,
		Director:                   director,
		ParserRegistry:             r.parserRegistry,
		PriorityBandControlPlane:   bandControlPlane,
		EvictionLookup:             evictionLookup,
		Responders:                 responders,
		PluginHandle:               r.PluginHandle,
		DecisionRecorder:           r.decisionRecorder,
		ReadinessCheckers:          readinessCheckers,
		EndpointsReady:             endpointsReady,
		SpanKind:                   trace.SpanKindServer,
		Logger:                     ctrl.Log.WithName("engine"),
		ForwardInputControlHeaders: eppConfig.ForwardInputControlHeaders,
	})

	return runserver.NewExtProcServerRunner(opts, controllerCfg, eng), bandControlPlane
}

// appProtocolSupporters returns the configured parsers as the app protocol
// supporters the health server reports.
func (r *Runner) appProtocolSupporters() []appProtocolSupporter {
	parsers := r.parserRegistry.Parsers()
	supporters := make([]appProtocolSupporter, len(parsers))
	for i, p := range parsers {
		supporters[i] = p
	}
	return supporters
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
	if namespace == "" {
		return nil, errors.New("namespace must not be empty")
	}
	if name == "" {
		return nil, errors.New("name must not be empty")
	}
	if endpointSelector == nil {
		return nil, errors.New("endpoint selector must not be nil")
	}
	if len(endpointTargetPorts) == 0 {
		return nil, errors.New("endpoint target ports must not be empty")
	}

	pool := datalayer.NewEndpointPool(namespace, name)
	pool.Selector = endpointSelector
	pool.TargetPorts = append(pool.TargetPorts, endpointTargetPorts...)

	return pool, nil
}

func setupDatastore(ctx context.Context, epFactory datalayer.EndpointFactory,
	startCrdReconcilers bool, namespace, name string, endpointSelector labels.Selector, endpointTargetPorts []int) (datastore.Datastore, error) {

	if startCrdReconcilers {
		return datastore.NewDatastore(ctx, epFactory), nil
	}
	endpointPool, err := NewEndpointPoolFromOptions(namespace, name, endpointSelector, endpointTargetPorts)
	if err != nil {
		setupLog.Error(err, "Failed to construct endpoint pool from options")
		return nil, err
	}
	return datastore.NewDatastore(ctx, epFactory).WithEndpointPool(endpointPool), nil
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

	loaded, err := engine.LoadRawConfig(ctx, &opts.Config)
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
	var extra []fwkplugin.Plugin
	if r.endpointDiscovery != nil {
		extra = append(extra, r.endpointDiscovery)
	}
	cfg, handle, rcCfg, err := engine.InstantiateConfig(ctx, rawConfig, ds, r.dlRuntime, refreshMetricsInterval, r.requestControlConfig, extra...)
	if err != nil {
		return nil, err
	}
	r.PluginHandle = handle
	r.requestControlConfig = rcCfg
	r.schedulerConfig = cfg.SchedulerConfig
	r.flowControlSyncer = nil
	if cfg.FlowControlConfig != nil {
		r.flowControlSyncer = cfg.FlowControlConfig.CrossReplica.Syncer
	}
	r.parserRegistry = cfg.ParserRegistry
	return cfg, nil
}

// configureDatalayer configures the data layer runtime and registers the flow control syncer, so
// StartCrossReplicaSync starts it once even when the data layer has no contributors or shares it.
func (r *Runner) configureDatalayer(cfg *datalayer.Config) error {
	if err := r.dlRuntime.Configure(cfg, setupLog); err != nil {
		return err
	}
	r.dlRuntime.RegisterCrossReplicaSyncer(r.flowControlSyncer)
	return nil
}

// crossReplicaSyncers returns the data layer's cross-replica syncer and the flow control one,
// each once, skipping unset ones.
func (r *Runner) crossReplicaSyncers() []fwkplugin.Plugin {
	var syncers []fwkplugin.Plugin
	dl := r.PluginHandle.CrossReplicaSyncer()
	if dl != nil {
		syncers = append(syncers, dl)
	}
	if r.flowControlSyncer != nil && (dl == nil || r.flowControlSyncer.TypedName() != dl.TypedName()) {
		syncers = append(syncers, r.flowControlSyncer)
	}
	return syncers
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

// newHealthGRPCServer builds the gRPC health server. draining may be nil (graceful
// drain disabled); when non-nil and set, non-liveness checks report NOT_SERVING.
func newHealthGRPCServer(logger logr.Logger, ds datastore.Datastore, isLeader, draining *atomic.Bool, leaderElectionEnabled bool, supporters []appProtocolSupporter, readinessCheckers []fwkplugin.ReadinessChecker) *grpc.Server {
	// Envoy health-checks over the ext_proc cluster's connection, so it sends that cluster's keepalive pings here too.
	srv := grpc.NewServer(runserver.KeepaliveEnforcementPolicy())
	healthPb.RegisterHealthServer(srv, &healthServer{
		logger:                logger,
		datastore:             ds,
		isLeader:              isLeader,
		leaderElectionEnabled: leaderElectionEnabled,
		supporters:            supporters,
		readinessCheckers:     readinessCheckers,
		draining:              draining,
	})
	return srv
}

func pluginReadinessCheckers(plugins []fwkplugin.Plugin) []fwkplugin.ReadinessChecker {
	checkers := make([]fwkplugin.ReadinessChecker, 0)
	for _, p := range plugins {
		if checker, ok := p.(fwkplugin.ReadinessChecker); ok {
			checkers = append(checkers, checker)
		}
	}
	return checkers
}

// setupPeerDiscovery runs the PeerDiscovery plugin referenced by
// rawConfig.DataLayer.Discovery.Peers, when set, as a manager runnable on
// every replica. See peerDiscoveryRunner.
func (r *Runner) setupPeerDiscovery(mgr ctrl.Manager, rawConfig *configapiv1.EndpointPickerConfig, poolNamespace string) error {
	run, err := r.peerDiscoveryRunner(rawConfig, poolNamespace)
	if err != nil || run == nil {
		return err
	}
	return mgr.Add(runnable.NoLeaderElection(manager.RunnableFunc(run)))
}

// peerDiscoveryRunner returns a function that runs the PeerDiscovery plugin
// referenced by rawConfig.DataLayer.Discovery.Peers, or nil when it is unset.
// Discovered peers land in a store handed to each cross-replica syncer that
// consumes them. A syncer that consumes them fails setup without it, since it
// would never exchange state. The plugin is expected to have been
// instantiated and registered in r.PluginHandle by parseConfigurationPhaseTwo.
func (r *Runner) peerDiscoveryRunner(rawConfig *configapiv1.EndpointPickerConfig, poolNamespace string) (func(context.Context) error, error) {
	disc, err := r.resolvePeerDiscovery(rawConfig, poolNamespace)
	if err != nil || disc == nil {
		return nil, err
	}

	peerStore := statesync.NewMemoryPeerStore()
	r.connectPeerStore(peerStore)
	notifier := fwkdl.NewPeerNotifier(peerStore)
	return func(ctx context.Context) error {
		return disc.Start(ctx, notifier)
	}, nil
}

// resolvePeerDiscovery returns the PeerDiscovery plugin referenced by
// rawConfig.DataLayer.Discovery.Peers, or nil when no peer discovery is
// configured. It fails when peers are not configured but the cross-replica
// syncer consumes them, or when the reference names no plugin, a plugin that
// is not a PeerDiscovery, or a k8s-peer-discovery plugin outside poolNamespace.
func (r *Runner) resolvePeerDiscovery(rawConfig *configapiv1.EndpointPickerConfig, poolNamespace string) (fwkdl.PeerDiscovery, error) {
	dl := rawConfig.DataLayer
	if dl == nil || dl.Discovery == nil || dl.Discovery.Peers == nil {
		for _, syncer := range r.crossReplicaSyncers() {
			if _, ok := syncer.(fwkdl.PeerConsumer); ok {
				return nil, fmt.Errorf("peerDiscovery: cross-replica syncer %q consumes the peer set, but dataLayer.discovery.peers is not configured",
					syncer.TypedName().Name)
			}
		}
		return nil, nil //nolint:nilnil // no peer discovery configured is not an error
	}

	ref := dl.Discovery.Peers.PluginRef
	p := r.PluginHandle.Plugin(ref)
	if p == nil {
		return nil, fmt.Errorf("peerDiscovery: no plugin found with name %q", ref)
	}
	disc, ok := p.(fwkdl.PeerDiscovery)
	if !ok {
		return nil, fmt.Errorf("peerDiscovery: plugin %q does not implement PeerDiscovery", ref)
	}
	if k8sPeers, ok := p.(*k8speer.Plugin); ok && k8sPeers.Namespace() != poolNamespace {
		return nil, fmt.Errorf("peerDiscovery: plugin %q namespace %q must match pool namespace %q: the EPP Pod cache only covers the pool namespace, so peer Pods would never be seen",
			ref, k8sPeers.Namespace(), poolNamespace)
	}
	return disc, nil
}

// connectPeerStore gives the peer set to each configured cross-replica syncer
// that consumes peers. A syncer backed by its own store does not implement
// PeerConsumer, so discovery runs and the set stays unread; the log line says
// so, because the peer set is then maintained for nothing.
func (r *Runner) connectPeerStore(source fwkdl.PeerSource) {
	syncers := r.crossReplicaSyncers()
	connected := false
	for _, syncer := range syncers {
		if consumer, ok := syncer.(fwkdl.PeerConsumer); ok {
			consumer.SetPeerSource(source)
			connected = true
			setupLog.Info("Connected the peer set to the cross-replica syncer",
				"syncer", syncer.TypedName().String())
		}
	}
	if !connected {
		setupLog.Info("Peer discovery is configured but no cross-replica syncer consumes the peer set",
			"syncerConfigured", len(syncers) > 0)
	}
}

// initAdmissionControl builds the request admission controller, gated by the
// FlowControl feature gate. With FC on it constructs the FlowRegistry and
// FlowController; with FC off it returns the legacy saturation-only controller.
// Shared by the K8s and file-discovery startup paths so the two cannot drift.
// poolName is the resolved pool name that labels the flow control metrics and
// admission records, so it is set even when --pool-name is not.
func (r *Runner) initAdmissionControl(
	ctx context.Context,
	opts *runserver.Options,
	eppConfig *config.Config,
	endpointCandidates contracts.EndpointCandidates,
	poolName string,
	crossReplicaScope string,
) (contracts.EndpointCandidates, requestcontrol.AdmissionController, contracts.PriorityBandControlPlane, *fceviction.RequestEvictor) {
	if !r.featureGates[flowcontrol.FeatureGate] {
		setupLog.Info("Flow Control layer is disabled via the flowControl feature gate, using legacy admission control")
		return endpointCandidates,
			requestcontrol.NewLegacyAdmissionController(eppConfig.SaturationDetector, endpointCandidates),
			nil,
			nil
	}
	setupLog.Info("Initializing Flow Control layer")
	registry := fcregistry.NewFlowRegistry(eppConfig.FlowControlConfig.Registry, setupLog)

	deps := fccontroller.Deps{
		Registry:            registry,
		SaturationDetector:  eppConfig.SaturationDetector,
		EndpointCandidates:  endpointCandidates,
		UsageLimitPolicy:    eppConfig.FlowControlConfig.UsageLimitPolicy,
		BandSelectionPolicy: eppConfig.FlowControlConfig.BandSelectionPolicy,
		CrossReplica:        eppConfig.FlowControlConfig.CrossReplica,
	}
	deps.CrossReplica.Scope = crossReplicaScope

	var requestEvictor *fceviction.RequestEvictor
	if eppConfig.FlowControlConfig.Controller.EnableEviction {
		var err error
		requestEvictor, err = buildRequestEvictor()
		if err != nil {
			setupLog.Error(err, "Failed to build eviction plumbing; in-flight eviction disabled")
		} else {
			deps.InFlightEvictor = requestEvictor
			grace := deriveEvictionConfirmationGrace(eppConfig.SaturationDetector, opts)
			eppConfig.FlowControlConfig.Controller.EvictionConfirmationGrace = grace
			setupLog.Info("In-flight eviction plumbing initialized",
				"filter", evictfiltering.SheddableFilterType,
				"ordering", evictordering.PriorityThenTimeOrderingType,
				"confirmationGrace", grace)
		}
	}

	fc := fccontroller.NewFlowController(ctx, poolName, eppConfig.FlowControlConfig.Controller, deps)
	return endpointCandidates,
		requestcontrol.NewFlowControlAdmissionController(fc, poolName, endpointCandidates),
		registry,
		requestEvictor
}

const (
	// evictionEngineReclaimBudget covers the engine-side abort and KV garbage-collection time
	// between a revoked request's stream termination and the freed capacity appearing in scraped
	// metrics.
	evictionEngineReclaimBudget = 250 * time.Millisecond
	// evictionLeadingSensorGrace covers scheduling jitter for sensors whose gauge updates in the
	// same event chain as the confirmation (a few dispatch ticks).
	evictionLeadingSensorGrace = 10 * time.Millisecond
)

// deriveEvictionConfirmationGrace computes the reclamation pacing grace from the paired saturation
// detector's confirmation-to-visibility lag. The grace is a property of the sensor, not a
// preference, so it is derived rather than configured (see docs/flow-control-eviction.md).
func deriveEvictionConfirmationGrace(detector fwkfc.SaturationDetector, opts *runserver.Options) time.Duration {
	if detector != nil && detector.TypedName().Type == concurrency.ConcurrencyDetectorType {
		// The concurrency detector's counters decrement when the stream terminates: the gauge leads
		// physical reclamation, and only dispatch-loop jitter separates confirmation from visibility.
		return evictionLeadingSensorGrace
	}
	// Scraped sensors (utilization detector, or any custom detector, conservatively): the freed
	// capacity is visible only after the engine reclaims it and the next non-stale scrape lands.
	// The utilization detector's staleness window is its metricsStalenessThreshold parameter. For
	// any other detector the window is unknown, so the grace falls back to
	// --metrics-staleness-threshold. The grace takes the larger of the two, so raising the
	// detector's threshold above the flag lengthens the grace and the default is unchanged.
	staleness := opts.MetricsStalenessThreshold
	if d, ok := detector.(*utilization.Detector); ok {
		staleness = max(staleness, d.MetricsStalenessThreshold())
	}
	return opts.RefreshMetricsInterval + staleness + evictionEngineReclaimBudget
}

// buildRequestEvictor assembles the in-flight eviction plumbing: the victim filter and ordering
// policies, the ImmediateResponse eviction mechanism, and the tracking queue that ties them
// together. See docs/flow-control-eviction.md.
func buildRequestEvictor() (*fceviction.RequestEvictor, error) {
	orderingPlugin, err := evictordering.PriorityThenTimeOrderingFactory(evictordering.PriorityThenTimeOrderingType, fwkplugin.StrictDecoder(nil), nil)
	if err != nil {
		return nil, fmt.Errorf("failed to create eviction ordering policy: %w", err)
	}
	filterPlugin, err := evictfiltering.SheddableFilterFactory(evictfiltering.SheddableFilterType, fwkplugin.StrictDecoder(nil), nil)
	if err != nil {
		return nil, fmt.Errorf("failed to create eviction filter policy: %w", err)
	}
	return fceviction.NewRequestEvictor(
		orderingPlugin.(fwkfc.EvictionOrderingPolicy),
		filterPlugin.(fwkfc.EvictionFilterPolicy),
		fceviction.NewImmediateResponseEvictor(),
	), nil
}

// bindFileModeNotifications binds the data layer notification sources, such as the Pod source
// k8s-peer-discovery registers, to a manager that only runs their watches, since file-discovery
// mode has no EPP controller manager. It returns nil when no source is configured. As in
// Kubernetes mode, Pods are watched in namespace, a scoped source keeps its scope and other
// kinds are watched cluster-wide.
func (r *Runner) bindFileModeNotifications(namespace string) (ctrl.Manager, error) {
	if !r.dlRuntime.HasNotificationSources() {
		return nil, nil //nolint:nilnil // no notification source is not an error
	}
	cfg, err := ctrl.GetConfig()
	if err != nil {
		return nil, fmt.Errorf("notification sources need Kubernetes API access: %w", err)
	}
	mgrOpts := ctrl.Options{
		Scheme: clientgoscheme.Scheme,
		Cache: cache.Options{ByObject: map[client.Object]cache.ByObject{
			&corev1.Pod{}: {Namespaces: map[string]cache.Config{namespace: {}}},
		}},
		Metrics: metricsserver.Options{BindAddress: "0"},
	}
	notificationCacheOverride(r.dlRuntime.NotificationCacheByObject())(&mgrOpts)
	mgr, err := ctrl.NewManager(cfg, mgrOpts)
	if err != nil {
		return nil, err
	}
	if err := r.dlRuntime.BindNotificationSources(mgr); err != nil {
		return nil, fmt.Errorf("failed to bind notification sources: %w", err)
	}
	return mgr, nil
}

// validateConfig runs the configuration checks of a real start against an
// empty datastore: the discovery flags of Kubernetes mode, the objectives
// file of file-discovery mode, plugin instantiation and the config checks of
// phase two, the discovery plugin of file-discovery mode, the peer discovery
// of both modes, plugin stability, and the data layer configuration. It
// needs no Kubernetes cluster and starts no server or data source.
func (r *Runner) validateConfig(ctx context.Context, opts *runserver.Options, rawConfig *configapiv1.EndpointPickerConfig) error {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	source, mode, err := engine.SelectDiscovery(&opts.Config, rawConfig)
	if err != nil {
		return err
	}

	namespace := engine.ResolvePoolNamespace(opts.PoolNamespace)
	pool := datalayer.NewEndpointPool(namespace, "epp")
	ds := datastore.NewDatastore(ctx, r.setupMetricsCollection(opts)).WithEndpointPool(pool)
	if _, err := engine.LoadObjectivesFile(opts.ObjectivesFile, ds); err != nil {
		return err
	}
	if mode == engine.RunModeK8s && source != engine.DiscoverySourceConfig {
		// Without a configured Kubernetes discovery plugin, setup adds the
		// built-in one to the handle before Configure, where it registers its
		// notification sources, so validate the data layer with it too. Use a
		// synthetic GKNN so --validate-config works offline with
		// --endpoint-selector when POD_NAME is unset.
		gknn := common.GKNN{
			NamespacedName: types.NamespacedName{Namespace: namespace, Name: "epp"},
			GroupKind:      schema.GroupKind{Group: opts.PoolGroup, Kind: "InferencePool"},
		}
		r.endpointDiscovery = engine.NewKubernetesDiscoveryForGKNN(source, gknn)
	}
	eppConfig, err := r.parseConfigurationPhaseTwo(ctx, rawConfig, ds, opts.RefreshMetricsInterval)
	if err != nil {
		return err
	}
	var configuredDisc fwkdl.EndpointDiscovery
	if source == engine.DiscoverySourceConfig {
		if configuredDisc, err = engine.ResolveEndpointDiscovery(r.PluginHandle, rawConfig); err != nil {
			return fmt.Errorf("failed to resolve discovery plugin: %w", err)
		}
	}
	if _, err := r.resolvePeerDiscovery(rawConfig, engine.ResolvePoolNamespace(opts.PoolNamespace)); err != nil {
		return err
	}
	if err := fwkplugin.ValidatePluginStability(r.PluginHandle, opts.AllowExperimentalPlugins); err != nil {
		return err
	}
	if err := r.configureDatalayer(eppConfig.DataConfig); err != nil {
		return fmt.Errorf("failed to configure datalayer: %w", err)
	}
	if mode == engine.RunModeK8s && configuredDisc != nil {
		if err := engine.CheckKubernetesDiscoveryNotificationSource(r.dlRuntime, configuredDisc); err != nil {
			return err
		}
	}
	if r.schedulerConfig == nil {
		return errSchedulerConfigMissing
	}
	return nil
}

// runWithFileDiscovery runs the EPP in engine.RunModeNonK8s: it builds the EPP
// server stack without a Kubernetes cluster or controller manager and runs the
// configured discovery plugin in a runnable group.
// SIGTERM starts GracefulStop immediately, without a DrainTimeout window or
// readiness draining. Only already-open streams finish.
func (r *Runner) runWithFileDiscovery(ctx context.Context, opts *runserver.Options, rawConfig *configapiv1.EndpointPickerConfig) error {
	r.servingCtx, r.cancelServing = context.WithCancel(context.WithoutCancel(ctx))
	defer r.cancelServing()

	// The standalone metrics server serves its handlers without the
	// metrics-endpoint authentication and authorization filters, and a
	// scheduling decision exposes request IDs and model names, so decision
	// history is refused here rather than served unauthenticated.
	if opts.SchedulingDecisionsHistory > 0 {
		err := fmt.Errorf("flag %q is not supported in file-discovery mode: the standalone metrics server serves the decision endpoint without metrics-endpoint authentication", "scheduling-decisions-history")
		setupLog.Error(err, "Failed to start EPP")
		return err
	}

	epf := r.setupMetricsCollection(opts)

	namespace := engine.ResolvePoolNamespace(opts.PoolNamespace)
	poolName := opts.PoolName
	if poolName == "" {
		poolName = "epp"
	}
	pool := datalayer.NewEndpointPool(namespace, poolName)
	ds := datastore.NewDatastore(r.servingCtx, epf).WithEndpointPool(pool)
	objectivePriorities, err := engine.LoadObjectivesFile(opts.ObjectivesFile, ds)
	if err != nil {
		return fmt.Errorf("failed to load objectives file %q: %w", opts.ObjectivesFile, err)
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

	// File mode runs without a controller manager, so several Kubernetes-only
	// features are inactive: the InferenceModelRewrite and InferenceObjective
	// reconcilers never start. Data layer notification sources, such as
	// "k8s-notification-source", still run on a manager of their own when
	// configured. Cross-replica syncing remains active.
	// Surface this once at startup so operators porting a K8s config see why
	// related behavior differs.
	//
	// Note on InferenceObjective: without --objectives-file, per-request
	// priority falls back to Director.defaultPriority (see
	// pkg/epp/requestcontrol/director.go). Static priority bands configured in
	// EndpointPickerConfig.flowControl are honored and applied via the FlowControl
	// layer when the feature gate is enabled.
	setupLog.Info("file-discovery mode: Kubernetes-only features are inactive " +
		"(InferenceModelRewrite and InferenceObjective reconcilers); see docs/discovery.md")

	eppConfig, err := r.parseConfigurationPhaseTwo(r.servingCtx, rawConfig, ds, opts.RefreshMetricsInterval)
	if err != nil {
		return err
	}

	disc, err := engine.ResolveEndpointDiscovery(r.PluginHandle, rawConfig)
	if err != nil {
		return fmt.Errorf("failed to resolve discovery plugin: %w", err)
	}
	runPeerDiscovery, err := r.peerDiscoveryRunner(rawConfig, namespace)
	if err != nil {
		return err
	}
	scheduler, err := r.configureServing(opts, eppConfig)
	if err != nil {
		return err
	}
	notificationMgr, err := r.bindFileModeNotifications(namespace)
	if err != nil {
		return err
	}
	// Syncers start before newServerRunner, whose flow control publisher uses them right away.
	if err := r.dlRuntime.StartCrossReplicaSync(r.servingCtx); err != nil {
		return err
	}

	gknn := common.GKNN{
		NamespacedName: types.NamespacedName{Name: poolName, Namespace: namespace},
	}
	// Per-request priority comes from --objectives-file; a request whose
	// objective is not loaded gets Director.defaultPriority. Static bands from
	// config apply at registry construction; --objectives-file bands are
	// provisioned before the server starts serving.
	// The objectives-file bands are provisioned inside newServerRunner. The server
	// runner's band control plane is read only by SetupWithManager, which this
	// mode never calls, and NewControllerConfig(false) starts no
	// InferenceObjective reconciler, so nothing updates the bands at runtime.
	pluginCheckers := pluginReadinessCheckers(r.PluginHandle.GetAllPlugins())
	engineCheckers := append(slices.Clone(pluginCheckers), engine.DiscoveryReadiness{EndpointDiscovery: disc})
	serverRunner, _ := r.newServerRunner(r.servingCtx, opts, eppConfig, ds, scheduler, gknn,
		controller.NewControllerConfig(false), objectivePriorities, engineCheckers, engine.EndpointsAPIReady(ds, disc, true))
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

	readinessCheckers := append(slices.Clone(pluginCheckers), extProcReadiness{serverRunner})
	if notificationMgr != nil {
		// As in Kubernetes mode, stay not ready until every source has processed its initial list.
		readinessCheckers = append(readinessCheckers, r.dlRuntime)
	}
	healthSrv := grpc.NewServer()
	healthPb.RegisterHealthServer(healthSrv, &healthServer{
		logger:                ctrl.Log.WithName("health"),
		datastore:             ds,
		isLeader:              isLeader,
		leaderElectionEnabled: false,
		supporters:            r.appProtocolSupporters(),
		readinessCheckers:     readinessCheckers,
	})

	// Before discovery adds endpoints, as dlRuntime.Start does in Kubernetes mode.
	if err := r.dlRuntime.StartPollingSources(r.servingCtx); err != nil {
		return err
	}

	g := newRunnableGroup()
	if opts.WatchConfigFile {
		g.Add("config-watcher", func(ctx context.Context) error {
			return r.runConfigWatcher(ctx, opts)
		})
	}
	g.Add("discovery", func(ctx context.Context) error {
		return disc.Start(ctx, fwkdl.NewDiscoveryNotifier(ds))
	})
	if runPeerDiscovery != nil {
		g.Add("peer-discovery", runPeerDiscovery)
	}
	if notificationMgr != nil {
		g.Add("notification-sources", notificationMgr.Start)
	}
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
		return serveMetrics(ctx, opts.MetricsAddr(), opts.EnablePprof, r.PluginHandle, endpointsAPI)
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

// metricsShutdownTimeout bounds graceful shutdown of the metrics server so a
// scraper holding a connection at process exit cannot block termination.
const metricsShutdownTimeout = 5 * time.Second

// serveMetrics starts a standalone Prometheus metrics HTTP server.
//
// EPP metrics are registered with controller-runtime's registry (see
// pkg/epp/metrics.Register), not the prometheus default registry. The handler
// must serve ctrlmetrics.Registry directly; promhttp.Handler() would expose only
// Go runtime/process metrics and silently omit every EPP metric.
// endpointsAPI is served at engine.EndpointsAPIPath when non-nil.
func serveMetrics(ctx context.Context, addr string, enablePprof bool, plugins fwkplugin.HandlePlugins, endpointsAPI http.Handler) error {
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
	srv := &http.Server{Addr: addr, Handler: mux, ReadHeaderTimeout: 10 * time.Second}
	go func() {
		<-ctx.Done()
		shutdownCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), metricsShutdownTimeout)
		defer cancel()
		_ = srv.Shutdown(shutdownCtx)
	}()
	if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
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
