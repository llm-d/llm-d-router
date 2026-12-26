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

package engine

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"net/http"
	"slices"
	"strings"
	"sync/atomic"
	"time"

	"github.com/go-logr/logr"
	"go.opentelemetry.io/otel/trace"
	"golang.org/x/sync/errgroup"
	"k8s.io/apimachinery/pkg/runtime/schema"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/cache"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/apiutil"
	"sigs.k8s.io/controller-runtime/pkg/log"
	"sigs.k8s.io/controller-runtime/pkg/manager"

	configapiv1 "github.com/llm-d/llm-d-router/apix/config/v1"
	"github.com/llm-d/llm-d-router/internal/runnable"
	"github.com/llm-d/llm-d-router/pkg/common"
	"github.com/llm-d/llm-d-router/pkg/epp/controller"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	datalayerlogger "github.com/llm-d/llm-d-router/pkg/epp/datalayer/logger"
	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling/capture"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling/decisionhistory"
)

// Dependencies holds the assembled components and runtime configuration for an Engine.
type Dependencies struct {
	Config Config

	GKNN                     common.GKNN
	Datastore                datastore.Datastore
	Director                 Director
	ParserRegistry           *parsing.ParserRegistry
	PriorityBandControlPlane contracts.PriorityBandControlPlane
	EvictionLookup           EvictionLookup
	Responders               []fwkrh.Responder
	PluginHandle             fwkplugin.HandlePlugins
	DecisionRecorder         *decisionhistory.Recorder
	CaptureRecorder          *capture.Recorder
	ReadinessCheckers        []fwkplugin.ReadinessChecker
	EndpointsReady           func() bool
	SpanKind                 trace.SpanKind
	Logger                   logr.Logger

	ForwardInputControlHeaders bool
}

// Engine owns the transport-neutral Endpoint Picker runtime state and opens
// per-request Sessions for an adapter (such as ext_proc or an in-process proxy).
// It starts no network listener and owns neither the controller manager nor the
// leader election lease.
type Engine struct {
	gknn                             common.GKNN
	datastore                        datastore.Datastore
	priorityBandControlPlane         contracts.PriorityBandControlPlane
	pluginHandle                     fwkplugin.HandlePlugins
	decisionRecorder                 *decisionhistory.Recorder
	captureRecorder                  *capture.Recorder
	readinessCheckers                []fwkplugin.ReadinessChecker
	protocolSupporters               []AppProtocolSupporter
	endpointsReady                   func() bool
	sessionDeps                      SessionDeps // set once: every Session reads it in place, so never write it later
	maxRequestBodySize               int
	requestBodyMemoryLimit           int64
	requestBodyBudget                *RequestBodyBudget
	refreshPrometheusMetricsInterval time.Duration
	metricsStalenessThreshold        time.Duration
	logger                           logr.Logger
	dlRuntime                        *datalayer.Runtime
	dataLayerSyncer                  fwkdl.CrossReplicaSyncer
	flowControlSyncer                fwkdl.CrossReplicaSyncer
	endpointDiscovery                fwkdl.EndpointDiscovery
	reloadableScheduler              *scheduling.ReloadableScheduler
	runMode                          RunMode
	startCrossReplicaPublisher       func()
	ctx                              context.Context
	rawConfig                        *configapiv1.EndpointPickerConfig
	startupSourceConfig              *configapiv1.EndpointPickerConfig
	startupConfigBytes               []byte
	configFile                       string
	featureGates                     []string
	watchConfigFile                  bool
	started                          atomic.Bool
	configSnapshot                   atomic.Pointer[json.RawMessage] // redacted; set by New and after each applied reload
}

// NewWithDependencies wraps already-assembled Endpoint Picker dependencies in an Engine.
// Slice fields on deps are cloned so later caller mutations do not race with serving requests.
func NewWithDependencies(deps Dependencies) *Engine {
	spanKind := deps.SpanKind
	if spanKind == 0 {
		spanKind = trace.SpanKindServer
	}
	var supporters []AppProtocolSupporter
	if deps.ParserRegistry != nil {
		parsers := deps.ParserRegistry.Parsers()
		supporters = make([]AppProtocolSupporter, len(parsers))
		for i, p := range parsers {
			supporters[i] = p
		}
	}
	return &Engine{
		gknn:                     deps.GKNN,
		datastore:                deps.Datastore,
		priorityBandControlPlane: deps.PriorityBandControlPlane,
		pluginHandle:             deps.PluginHandle,
		decisionRecorder:         deps.DecisionRecorder,
		captureRecorder:          deps.CaptureRecorder,
		readinessCheckers:        slices.Clone(deps.ReadinessCheckers),
		protocolSupporters:       supporters,
		endpointsReady:           deps.EndpointsReady,
		sessionDeps: SessionDeps{
			Datastore:                   deps.Datastore,
			Director:                    deps.Director,
			ParserRegistry:              deps.ParserRegistry,
			EvictionLookup:              deps.EvictionLookup,
			Responders:                  slices.Clone(deps.Responders),
			TraceBaggageKeys:            trimTraceBaggageKeys(deps.Config.TraceBaggageKeys),
			SpanKind:                    spanKind,
			EmitEndpointScores:          deps.Config.EmitEndpointScores,
			ToolCallingTelemetryEnabled: deps.Config.EnableToolCallingTelemetry,
			ForwardInputControlHeaders:  deps.ForwardInputControlHeaders,
			RequestIDResponseHeader:     deps.Config.EnableRequestIDResponseHeader,
			TraceparentResponseHeader:   deps.Config.EnableTraceparentResponseHeader,
		},
		maxRequestBodySize:               deps.Config.MaxRequestBodySize,
		requestBodyMemoryLimit:           deps.Config.RequestBodyMemoryLimit,
		requestBodyBudget:                NewRequestBodyBudget(deps.Config.RequestBodyMemoryLimit),
		refreshPrometheusMetricsInterval: deps.Config.RefreshPrometheusMetricsInterval,
		metricsStalenessThreshold:        deps.Config.MetricsStalenessThreshold,
		logger:                           deps.Logger,
	}
}

func trimTraceBaggageKeys(keys []string) []string {
	var trimmed []string
	for _, key := range keys {
		if key = strings.TrimSpace(key); key != "" {
			trimmed = append(trimmed, key)
		}
	}
	return trimmed
}

// NotificationCacheOverride returns a manager option override that adds the
// cache scopes of scoped notification sources. A GVK the manager already
// scopes, such as Pods in the pool namespace, keeps the manager's scope.
func (e *Engine) NotificationCacheOverride() func(*ctrl.Options) {
	if e.dlRuntime == nil {
		return func(*ctrl.Options) {}
	}
	return NotificationCacheOverride(e.dlRuntime.NotificationCacheByObject(), e.logger)
}

// NotificationCacheOverride returns a manager option override that adds the
// cache scopes of scoped notification sources (see
// datalayer.Runtime.NotificationCacheByObject). A GVK the manager already
// scopes, such as Pods in the pool namespace, keeps the manager's scope.
func NotificationCacheOverride(byObject map[client.Object]cache.ByObject, logger logr.Logger) func(*ctrl.Options) {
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
				logger.Info("Notification source scope ignored: the manager already scopes this kind", "gvk", gvk.String())
				continue
			}
			o.Cache.ByObject[obj] = scope
		}
	}
}

// SetupWithManager binds Kubernetes endpoint discovery, starts the data layer
// runtime and flow-control cross-replica publisher on the engine's lifetime
// context, registers discovery, peer discovery, and config-watcher runnables,
// and registers the Kubernetes reconcilers on mgr.
func (e *Engine) SetupWithManager(mgr ctrl.Manager, controllerCfg controller.ControllerConfig) error {
	if e.dlRuntime != nil {
		if mgr == nil {
			return errors.New("manager must not be nil")
		}
		if e.rawConfig != nil && e.PluginHandle() != nil {
			if err := SetupPeerDiscovery(mgr, e.PluginHandle(), e.rawConfig, e.gknn.Namespace, e.logger, e.flowControlSyncer); err != nil {
				return fmt.Errorf("setup peer discovery: %w", err)
			}
		}
		if k8sDisc, ok := e.endpointDiscovery.(KubernetesDiscovery); ok {
			k8sDisc.Bind(e.datastore, mgr.GetCache())
		}
		e.dlRuntime.RunNotificationsOnNonLeaders(controllerCfg.PopulateNonLeaderDatastore)
		lifeCtx := e.ctx
		if lifeCtx == nil {
			lifeCtx = context.Background()
		}
		if err := e.dlRuntime.Start(lifeCtx, mgr); err != nil {
			return fmt.Errorf("initialize data layer: %w", err)
		}
		if err := e.startFlowControlSyncer(lifeCtx); err != nil {
			return fmt.Errorf("start flow-control cross-replica syncer: %w", err)
		}
		e.startCrossReplica()
		if e.endpointDiscovery != nil {
			if err := mgr.Add(runnable.NoLeaderElection(manager.RunnableFunc(func(ctx context.Context) error {
				return e.endpointDiscovery.Start(ctx, fwkdl.NewDiscoveryNotifier(e.datastore))
			}))); err != nil {
				return fmt.Errorf("setup endpoint discovery: %w", err)
			}
		}
	}
	if err := controllerCfg.SetupWithManager(mgr, e.gknn, e.datastore, e.priorityBandControlPlane); err != nil {
		return err
	}
	if e.watchConfigFile && e.reloadableScheduler != nil {
		if mgr == nil {
			return errors.New("manager must not be nil")
		}
		if err := mgr.Add(runnable.NoLeaderElection(manager.RunnableFunc(e.runConfigWatcher))); err != nil {
			return fmt.Errorf("setup config watcher: %w", err)
		}
	}
	return nil
}

// Start runs the engine's serving background loops and blocks until ctx ends.
// In RunModeNonK8s, Start also runs polling sources, endpoint discovery,
// cross-replica syncing, and the config file watcher when enabled. Subsequent
// or concurrent calls after the first Start wait until ctx ends without
// restarting background loops.
func (e *Engine) Start(ctx context.Context) error {
	if !e.started.CompareAndSwap(false, true) {
		<-ctx.Done()
		return nil
	}
	if e.requestBodyBudget != nil {
		metrics.SetRequestBodyBufferedBytesProvider(e.requestBodyBudget.UsedBytes)
	} else {
		metrics.SetRequestBodyBufferedBytesProvider(nil)
	}
	if e.datastore != nil && e.refreshPrometheusMetricsInterval > 0 {
		logCtx := ctx
		if e.logger.GetSink() != nil {
			logCtx = log.IntoContext(ctx, e.logger)
		}
		datalayerlogger.StartMetricsLogger(logCtx, e.datastore, e.refreshPrometheusMetricsInterval, e.metricsStalenessThreshold)
	}
	if e.runMode != RunModeNonK8s {
		<-ctx.Done()
		return nil
	}
	return e.startNonK8s(ctx)
}

func (e *Engine) startNonK8s(ctx context.Context) error {
	lifeCtx := e.ctx
	if lifeCtx == nil {
		lifeCtx = ctx
	}
	var runPeerDiscovery func(context.Context) error
	if e.dlRuntime != nil {
		// Connect the peer set before the cross-replica syncers start,
		// matching SetupPeerDiscovery in Kubernetes mode.
		if e.rawConfig != nil && e.PluginHandle() != nil {
			disc, err := nonK8sPeerDiscovery(e.PluginHandle(), e.rawConfig, e.flowControlSyncer)
			if err != nil {
				return err
			}
			if disc != nil {
				runPeerDiscovery = peerDiscoveryRunner(disc, e.PluginHandle(), e.logger, e.flowControlSyncer)
			}
		}
		// Start polling sources before discovery adds endpoints, matching
		// dlRuntime.Start in Kubernetes mode.
		if err := e.dlRuntime.StartPollingSources(lifeCtx); err != nil {
			return fmt.Errorf("polling sources: %w", err)
		}
	}

	eg, egCtx := errgroup.WithContext(ctx)
	if runPeerDiscovery != nil {
		eg.Go(func() error {
			if err := runPeerDiscovery(egCtx); err != nil {
				return fmt.Errorf("peer-discovery: %w", err)
			}
			return nil
		})
	}
	if e.watchConfigFile && e.reloadableScheduler != nil {
		eg.Go(func() error {
			if err := e.runConfigWatcher(egCtx); err != nil {
				return fmt.Errorf("config-watcher: %w", err)
			}
			return nil
		})
	}
	if e.endpointDiscovery != nil {
		eg.Go(func() error {
			if err := e.endpointDiscovery.Start(egCtx, fwkdl.NewDiscoveryNotifier(e.datastore)); err != nil {
				return fmt.Errorf("discovery: %w", err)
			}
			return nil
		})
	}
	if e.dlRuntime != nil {
		eg.Go(func() error {
			if err := e.dlRuntime.StartCrossReplicaSync(lifeCtx); err != nil {
				return fmt.Errorf("cross-replica-sync: %w", err)
			}
			if err := e.startFlowControlSyncer(lifeCtx); err != nil {
				return fmt.Errorf("cross-replica-sync: %w", err)
			}
			e.startCrossReplica()
			<-egCtx.Done()
			return nil
		})
	}
	eg.Go(func() error {
		<-egCtx.Done()
		return nil
	})
	if err := eg.Wait(); err != nil && ctx.Err() == nil {
		return err
	}
	return nil
}

func (e *Engine) startFlowControlSyncer(ctx context.Context) error {
	if e.flowControlSyncer == nil || samePlugin(e.flowControlSyncer, e.dataLayerSyncer) {
		return nil
	}
	if starter, ok := e.flowControlSyncer.(fwkdl.CrossReplicaStarter); ok {
		if err := starter.Start(ctx); err != nil {
			return fmt.Errorf("failed to start flow-control cross-replica syncer: %w", err)
		}
	}
	return nil
}

func (e *Engine) startCrossReplica() {
	if e.startCrossReplicaPublisher != nil {
		e.startCrossReplicaPublisher()
	}
}

// CloseCrossReplicaSyncers gives syncers up to one second to notify peers.
// Call it after requests drain and before canceling the serving context.
func CloseCrossReplicaSyncers(handle fwkplugin.Handle) {
	if handle == nil {
		return
	}
	servingCtx := handle.Context()
	if servingCtx == nil || servingCtx.Err() != nil {
		return
	}
	// Data layer and flow control may use separate syncers. Give both the
	// same shutdown window even when one has an unresponsive peer.
	ctx, cancel := context.WithTimeout(servingCtx, time.Second)
	defer cancel()
	plugins := handle.GetAllPlugins()
	done := make(chan struct{}, len(plugins))
	pending := 0
	for _, p := range plugins {
		if closer, ok := p.(fwkdl.CrossReplicaCloser); ok {
			pending++
			go func() {
				closer.Close(ctx)
				done <- struct{}{}
			}()
		}
	}
	for range pending {
		select {
		case <-done:
		case <-ctx.Done():
			return
		}
	}
}

func (e *Engine) runConfigWatcher(ctx context.Context) error {
	var profiles []configapiv1.SchedulingProfile
	if e.rawConfig != nil {
		profiles = e.rawConfig.SchedulingProfiles
	}
	return RunConfigWatcher(ctx, ConfigReloaderConfig{
		ConfigFile:          e.configFile,
		FeatureGates:        e.featureGates,
		StartupSourceConfig: e.startupSourceConfig,
		StartupConfigBytes:  e.startupConfigBytes,
		Profiles:            profiles,
		PluginHandle:        e.PluginHandle(),
		Scheduler:           e.reloadableScheduler,
		DecisionRecorder:    e.decisionRecorder,
		OnReload:            e.publishReloadedConfig,
	})
}

// AdminHandlers returns the transport-neutral HTTP debug and inspection handlers
// keyed by URL path for whichever backing components are configured. Callers
// decide which paths to expose (for example gating /v1/endpoints on a flag).
// The scheduling capture paths start and stop captures and serve request IDs,
// so a caller that sets a capture recorder must authenticate their clients.
func (e *Engine) AdminHandlers() map[string]http.Handler {
	handlers := make(map[string]http.Handler, 3)
	if e.pluginHandle != nil {
		handlers[PluginStateDebugPath] = NewPluginStateDebugHandler(e.pluginHandle)
	}
	if e.datastore != nil {
		ready := e.endpointsReady
		if ready == nil {
			ready = e.datastore.PoolHasSynced
		}
		handlers[EndpointsAPIPath] = NewEndpointsAPIHandler(e.datastore, ready)
	}
	if e.decisionRecorder != nil {
		handlers[SchedulingDecisionsDebugPath] = NewSchedulingDecisionsDebugHandler(e.decisionRecorder)
	}
	if e.captureRecorder != nil {
		maps.Copy(handlers, schedulingCaptureHandlers(e.captureRecorder))
	}
	return handlers
}

// NewSession opens a transport-neutral Session bound to ctx.
func (e *Engine) NewSession(ctx context.Context) *Session {
	return newSession(ctx, &e.sessionDeps)
}

// MaxRequestBodySize returns the configured per-request body limit in bytes (0 means unlimited).
func (e *Engine) MaxRequestBodySize() int {
	return e.maxRequestBodySize
}

// RequestBodyMemoryLimit returns the configured shared buffered request-body limit in bytes.
func (e *Engine) RequestBodyMemoryLimit() int64 {
	return e.requestBodyMemoryLimit
}

// RequestBodyBudget returns the shared buffered request-body budget, or nil when unlimited.
func (e *Engine) RequestBodyBudget() *RequestBodyBudget {
	return e.requestBodyBudget
}

// GKNN returns the resolved GroupKind and NamespacedName for the pool served by e.
func (e *Engine) GKNN() common.GKNN {
	return e.gknn
}

// Datastore returns the datastore owned by e.
func (e *Engine) Datastore() datastore.Datastore {
	return e.datastore
}

// PluginHandle returns the full plugin handle when e holds one, or nil otherwise.
func (e *Engine) PluginHandle() fwkplugin.Handle {
	h, _ := e.pluginHandle.(fwkplugin.Handle)
	return h
}

// EndpointDiscovery returns the endpoint discovery plugin resolved by New, or
// nil when e was constructed with NewWithDependencies.
func (e *Engine) EndpointDiscovery() fwkdl.EndpointDiscovery {
	return e.endpointDiscovery
}

// ReloadableScheduler returns the reloadable scheduler built when
// WatchConfigFile is enabled, or nil otherwise.
func (e *Engine) ReloadableScheduler() *scheduling.ReloadableScheduler {
	return e.reloadableScheduler
}

// RunMode returns the run mode selected by New, or RunModeUnknown when e was
// constructed with NewWithDependencies.
func (e *Engine) RunMode() RunMode {
	return e.runMode
}
