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
	"net/http"
	"slices"
	"strings"
	"time"

	"github.com/go-logr/logr"
	"go.opentelemetry.io/otel/trace"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/log"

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
	readinessCheckers                []fwkplugin.ReadinessChecker
	protocolSupporters               []AppProtocolSupporter
	endpointsReady                   func() bool
	sessionDeps                      SessionDeps
	maxRequestBodySize               int
	requestBodyMemoryLimit           int64
	requestBodyBudget                *RequestBodyBudget
	refreshPrometheusMetricsInterval time.Duration
	metricsStalenessThreshold        time.Duration
	logger                           logr.Logger
	dlRuntime                        *datalayer.Runtime
	endpointDiscovery                fwkdl.EndpointDiscovery
	reloadableScheduler              *scheduling.ReloadableScheduler
	runMode                          RunMode
	startCrossReplicaPublisher       func()
	flowControlSyncer                fwkdl.CrossReplicaSyncer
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

// SetupWithManager registers the engine's Kubernetes reconcilers on mgr.
func (e *Engine) SetupWithManager(mgr ctrl.Manager, controllerCfg controller.ControllerConfig) error {
	return controllerCfg.SetupWithManager(mgr, e.gknn, e.datastore, e.priorityBandControlPlane)
}

// Start runs the engine's serving background loops and blocks until ctx ends.
func (e *Engine) Start(ctx context.Context) error {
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
	<-ctx.Done()
	return nil
}

// AdminHandlers returns the transport-neutral HTTP debug and inspection handlers
// keyed by URL path for whichever backing components are configured. Callers
// decide which paths to expose (for example gating /v1/endpoints on a flag).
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
	return handlers
}

// NewSession opens a transport-neutral Session bound to ctx.
func (e *Engine) NewSession(ctx context.Context) *Session {
	return NewSession(ctx, e.sessionDeps)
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

// DataLayerRuntime returns the data layer runtime built by New, or nil when e
// was constructed with NewWithDependencies.
func (e *Engine) DataLayerRuntime() *datalayer.Runtime {
	return e.dlRuntime
}

// PluginHandle returns the full plugin handle when e holds one, or nil otherwise.
func (e *Engine) PluginHandle() fwkplugin.Handle {
	h, _ := e.pluginHandle.(fwkplugin.Handle)
	return h
}

// ParserRegistry returns the parser registry configured on e.
func (e *Engine) ParserRegistry() *parsing.ParserRegistry {
	return e.sessionDeps.ParserRegistry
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

// ReadinessCheckers returns a copy of the readiness checkers evaluated by Ready.
func (e *Engine) ReadinessCheckers() []fwkplugin.ReadinessChecker {
	return slices.Clone(e.readinessCheckers)
}

// RunMode returns the run mode selected by New, or RunModeUnknown when e was
// constructed with NewWithDependencies.
func (e *Engine) RunMode() RunMode {
	return e.runMode
}

// FlowControlSyncer returns the syncer set under flowControl.crossReplica, or
// nil when it is unset or the flowControl feature gate is off.
func (e *Engine) FlowControlSyncer() fwkdl.CrossReplicaSyncer {
	return e.flowControlSyncer
}

// StartCrossReplicaPublisher starts the flow-control band demand publisher on
// the engine's lifecycle context. Call it after starting DataLayerRuntime (or
// DataLayerRuntime().StartCrossReplicaSync) so a shared CrossReplicaStarter
// finishes Start before the publisher writes to it. Repeated calls and calls
// when flow-control cross-replica syncing is disabled are no-ops.
func (e *Engine) StartCrossReplicaPublisher() {
	if e.startCrossReplicaPublisher != nil {
		e.startCrossReplicaPublisher()
	}
}
