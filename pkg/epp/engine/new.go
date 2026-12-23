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
	"errors"
	"fmt"
	"slices"

	"github.com/go-logr/logr"
	"go.opentelemetry.io/otel/trace"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/log"

	configapiv1 "github.com/llm-d/llm-d-router/apix/config/v1"
	"github.com/llm-d/llm-d-router/pkg/common"
	"github.com/llm-d/llm-d-router/pkg/epp/config"
	"github.com/llm-d/llm-d-router/pkg/epp/config/loader"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkfc "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	attr "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	k8sdiscovery "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/discovery/k8s"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/inflightload"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling/capture"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling/decisionhistory"
)

const defaultPoolName = "epp"

// ErrSchedulerConfigMissing reports a configuration that defines no scheduler.
var ErrSchedulerConfigMissing = errors.New("scheduler config must be set either by config api or through code")

type newOptions struct {
	requestScopes        bool
	endpointDiscovery    fwkdl.EndpointDiscovery
	logger               logr.Logger
	rawConfig            *RawConfigResult
	requestControlConfig *requestcontrol.Config
	decisionRecorder     *decisionhistory.Recorder
	captureRecorder      *capture.Recorder
	spanKind             trace.SpanKind
}

// Option configures optional dependencies supplied to New.
type Option func(*newOptions)

// WithEndpointDiscovery injects an EndpointDiscovery plugin instead of
// selecting one from cfg and the raw configuration. When disc implements
// KubernetesDiscovery, New selects RunModeK8s and uses disc.PoolGKNN(). Plugins
// registered with fwkplugin.RegisterKubernetesDiscovery must implement
// KubernetesDiscovery when injected. WithEndpointDiscovery cannot be combined
// with a configuration that selects a Kubernetes discovery plugin.
func WithEndpointDiscovery(disc fwkdl.EndpointDiscovery) Option {
	return func(o *newOptions) { o.endpointDiscovery = disc }
}

// WithLogger sets the logger used during assembly and engine runtime.
func WithLogger(logger logr.Logger) Option {
	return func(o *newOptions) { o.logger = logger }
}

// WithRawConfig reuses a RawConfigResult produced by LoadRawConfig so the host
// avoids reading the configuration source twice.
func WithRawConfig(raw *RawConfigResult) Option {
	return func(o *newOptions) { o.rawConfig = raw }
}

// WithRequestControlConfig supplies a pre-created requestcontrol.Config to
// populate during plugin instantiation.
func WithRequestControlConfig(rcCfg *requestcontrol.Config) Option {
	return func(o *newOptions) { o.requestControlConfig = rcCfg }
}

// WithDecisionRecorder attaches recorder to the scheduler and to the
// scheduling decisions debug handler returned by AdminHandlers.
func WithDecisionRecorder(recorder *decisionhistory.Recorder) Option {
	return func(o *newOptions) { o.decisionRecorder = recorder }
}

// WithCaptureRecorder has the director sample scheduling decisions into
// recorder, which the scheduling capture handlers returned by AdminHandlers
// control. Nil leaves capture off.
func WithCaptureRecorder(recorder *capture.Recorder) Option {
	return func(o *newOptions) { o.captureRecorder = recorder }
}

// WithSpanKind sets the kind of the request and request_orchestration spans.
// The default is trace.SpanKindServer. A host that calls the engine under a
// span of its own, such as an in-process proxy, sets trace.SpanKindInternal.
func WithSpanKind(kind trace.SpanKind) Option {
	return func(o *newOptions) { o.spanKind = kind }
}

// ValidateEndpointTargetPorts checks that ports has between 1 and 8 entries and
// that every port is in the valid TCP/UDP range (1 to 65535).
func ValidateEndpointTargetPorts(ports []int) error {
	if len(ports) == 0 || len(ports) > 8 {
		return errors.New("endpoint-target-ports must have length from 1 to 8")
	}
	for _, port := range ports {
		if port < 1 || port > 65535 {
			return fmt.Errorf("invalid port number %d in endpoint-target-ports", port)
		}
	}
	return nil
}

// NewEndpointPoolFromOptions constructs an EndpointPool from standalone selector
// settings.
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
	if err := ValidateEndpointTargetPorts(endpointTargetPorts); err != nil {
		return nil, err
	}

	pool := datalayer.NewEndpointPool(namespace, name)
	pool.Selector = endpointSelector
	pool.TargetPorts = append(pool.TargetPorts, endpointTargetPorts...)
	return pool, nil
}

func setupDatastore(
	ctx context.Context,
	epFactory datalayer.EndpointFactory,
	startCrdReconcilers bool,
	namespace string,
	name string,
	endpointSelector labels.Selector,
	endpointTargetPorts []int,
) (datastore.Datastore, error) {
	if startCrdReconcilers {
		return datastore.NewDatastore(ctx, epFactory), nil
	}
	endpointPool, err := NewEndpointPoolFromOptions(namespace, name, endpointSelector, endpointTargetPorts)
	if err != nil {
		return nil, err
	}
	return datastore.NewDatastore(ctx, epFactory).WithEndpointPool(endpointPool), nil
}

func defaultPoolGKNN(poolNamespace, poolName string) common.GKNN {
	if poolName == "" {
		poolName = defaultPoolName
	}
	return common.GKNN{
		NamespacedName: types.NamespacedName{
			Namespace: ResolvePoolNamespace(poolNamespace),
			Name:      poolName,
		},
	}
}

type discoveryAssembly struct {
	mode                RunMode
	gknn                common.GKNN
	datastore           datastore.Datastore
	extraDiscovery      fwkdl.EndpointDiscovery
	configuredDiscovery bool
	objectivePriorities map[int]struct{}
}

func (da discoveryAssembly) withObjectivesFile(path string) (discoveryAssembly, error) {
	if path == "" {
		return da, nil
	}
	priorities, err := LoadObjectivesFile(path, da.datastore)
	if err != nil {
		return discoveryAssembly{}, fmt.Errorf("failed to load objectives file %q: %w", path, err)
	}
	da.objectivePriorities = priorities
	return da, nil
}

func assembleKubernetesFlagDiscovery(
	ctx context.Context,
	cfg *Config,
	dlRuntime *datalayer.Runtime,
	k8sDisc KubernetesDiscovery,
) (discoveryAssembly, error) {
	gknn := k8sDisc.PoolGKNN()
	discoveryType := k8sDisc.TypedName().Type
	// WithEndpointDiscovery bypasses SelectDiscovery's flag checks.
	if cfg.ObjectivesFile != "" && discoveryType != k8sdiscovery.StaticSelectorPluginType {
		return discoveryAssembly{}, errUnsupportedObjectivesFile
	}
	startCrdReconcilers := discoveryType == k8sdiscovery.InferencePoolPluginType
	ds, err := setupDatastore(ctx, dlRuntime, startCrdReconcilers,
		gknn.Namespace, gknn.Name, cfg.EndpointSelector, cfg.EndpointTargetPorts)
	if err != nil {
		return discoveryAssembly{}, err
	}
	ds.WithDataParallelStartRankLabel(cfg.DataParallelStartRankLabel)
	return discoveryAssembly{
		mode:           RunModeK8s,
		gknn:           gknn,
		datastore:      ds,
		extraDiscovery: k8sDisc,
	}.withObjectivesFile(cfg.ObjectivesFile)
}

func assembleNonK8sDiscovery(
	ctx context.Context,
	cfg *Config,
	dlRuntime *datalayer.Runtime,
	extraDiscovery fwkdl.EndpointDiscovery,
) (discoveryAssembly, error) {
	gknn := defaultPoolGKNN(cfg.PoolNamespace, cfg.PoolName)
	ds := datastore.NewDatastore(ctx, dlRuntime).WithEndpointPool(datalayer.NewEndpointPool(gknn.Namespace, gknn.Name))
	return discoveryAssembly{
		mode:                RunModeNonK8s,
		gknn:                gknn,
		datastore:           ds,
		extraDiscovery:      extraDiscovery,
		configuredDiscovery: true,
	}.withObjectivesFile(cfg.ObjectivesFile)
}

func assembleDiscovery(
	ctx context.Context,
	cfg *Config,
	rawConfig *configapiv1.EndpointPickerConfig,
	dlRuntime *datalayer.Runtime,
	injected fwkdl.EndpointDiscovery,
	offline bool,
) (discoveryAssembly, error) {
	if err := validateKubernetesDiscoveryPluginsSelected(rawConfig); err != nil {
		return discoveryAssembly{}, err
	}
	if injected != nil && KubernetesDiscoveryPlugin(rawConfig) {
		return discoveryAssembly{}, errors.New("cannot use WithEndpointDiscovery when the configuration selects a Kubernetes discovery plugin")
	}
	if injected != nil {
		if k8sDisc, ok := injected.(KubernetesDiscovery); ok {
			return assembleKubernetesFlagDiscovery(ctx, cfg, dlRuntime, k8sDisc)
		}
		if fwkplugin.IsKubernetesDiscovery(injected.TypedName().Type) {
			return discoveryAssembly{}, fmt.Errorf("injected endpoint discovery plugin %q requires KubernetesDiscovery", injected.TypedName())
		}
		return assembleNonK8sDiscovery(ctx, cfg, dlRuntime, injected)
	}

	source, mode, err := SelectDiscovery(cfg, rawConfig)
	if err != nil {
		return discoveryAssembly{}, err
	}
	if mode == RunModeNonK8s {
		return assembleNonK8sDiscovery(ctx, cfg, dlRuntime, nil)
	}
	if source == DiscoverySourceConfig {
		var gknn common.GKNN
		if offline {
			gknn = defaultPoolGKNN(cfg.PoolNamespace, cfg.PoolName)
		} else {
			resolved, err := PluginDiscoveryGKNN(cfg.PoolName, cfg.PoolNamespace, cfg.PodName)
			if err != nil {
				return discoveryAssembly{}, err
			}
			gknn = *resolved
		}
		ds := datastore.NewDatastore(ctx, dlRuntime).WithEndpointPool(datalayer.NewEndpointPool(gknn.Namespace, gknn.Name))
		ds.WithDataParallelStartRankLabel(cfg.DataParallelStartRankLabel)
		return discoveryAssembly{
			mode:                RunModeK8s,
			gknn:                gknn,
			datastore:           ds,
			configuredDiscovery: true,
		}, nil
	}

	var k8sDisc KubernetesDiscovery
	if offline {
		// Without a configured Kubernetes discovery plugin, setup adds the
		// built-in one to the handle before Configure, where it registers its
		// notification sources, so validate the data layer with it too. Use a
		// synthetic GKNN so offline validation works with EndpointSelector
		// when PodName is unset.
		gknn := common.GKNN{
			NamespacedName: types.NamespacedName{
				Namespace: ResolvePoolNamespace(cfg.PoolNamespace),
				Name:      defaultPoolName,
			},
			GroupKind: schema.GroupKind{Group: cfg.PoolGroup, Kind: "InferencePool"},
		}
		k8sDisc = NewKubernetesDiscoveryForGKNN(source, gknn)
	} else {
		k8sDisc, err = NewKubernetesDiscovery(cfg)
		if err != nil {
			return discoveryAssembly{}, err
		}
	}
	return assembleKubernetesFlagDiscovery(ctx, cfg, dlRuntime, k8sDisc)
}

type checkedConfig struct {
	stageHolds           fwkfc.StageHoldTracker
	decodeLoadReader     requestcontrol.AuthoritativeLoadReader
	eppConfig            *config.Config
	handle               fwkplugin.Handle
	requestControlConfig *requestcontrol.Config
	endpointDiscovery    fwkdl.EndpointDiscovery
}

// instantiateAndCheckConfig instantiates the configured plugins and runs every
// check that follows instantiation. New and ValidateConfig both call it, so a
// check added here applies to a real start and to offline validation.
func instantiateAndCheckConfig(
	ctx context.Context,
	cfg *Config,
	rawConfig *configapiv1.EndpointPickerConfig,
	dlRuntime *datalayer.Runtime,
	da discoveryAssembly,
	o *newOptions,
	logger logr.Logger,
	validateOnly bool,
) (*checkedConfig, error) {
	eppConfig, handle, rcCfg, err := InstantiateConfig(ctx, rawConfig, da.datastore, dlRuntime, cfg.RefreshMetricsInterval, o.requestControlConfig, da.extraDiscovery)
	if err != nil {
		return nil, err
	}

	disc := o.endpointDiscovery
	if disc == nil {
		if da.configuredDiscovery {
			disc, err = ResolveEndpointDiscovery(handle, rawConfig)
			if err != nil {
				return nil, fmt.Errorf("failed to resolve discovery plugin: %w", err)
			}
		} else {
			disc = da.extraDiscovery
		}
	}
	var peers fwkdl.PeerDiscovery
	if da.mode == RunModeK8s {
		var fcSyncer fwkplugin.Plugin
		if eppConfig.FlowControlConfig != nil {
			fcSyncer = eppConfig.FlowControlConfig.CrossReplica.Syncer
		}
		if peers, err = ResolvePeerDiscovery(handle, rawConfig, da.gknn.Namespace, fcSyncer); err != nil {
			return nil, err
		}
	}
	if da.mode == RunModeNonK8s {
		if err := rejectPeerConsumer(handle, eppConfig); err != nil {
			return nil, err
		}
	}

	if eppConfig.SchedulerConfig == nil {
		return nil, ErrSchedulerConfigMissing
	}
	if err := fwkplugin.ValidatePluginStability(handle, cfg.AllowExperimentalPlugins); err != nil {
		return nil, fmt.Errorf("plugin stability validation failed: %w", err)
	}
	if err := dlRuntime.Configure(eppConfig.DataConfig, logger); err != nil {
		return nil, fmt.Errorf("failed to configure datalayer: %w", err)
	}
	if _, ok := peers.(fwkdl.SelfIdentifier); ok {
		if err := loader.ValidateScrapeSharding(handle, dlRuntime.ShardedSources(), cfg.MetricsStalenessThreshold); err != nil {
			return nil, err
		}
	}
	if da.mode == RunModeK8s && da.configuredDiscovery && o.endpointDiscovery == nil {
		if err := CheckKubernetesDiscoveryNotificationSource(dlRuntime, disc); err != nil {
			return nil, err
		}
	}
	checked := &checkedConfig{
		eppConfig:            eppConfig,
		handle:               handle,
		requestControlConfig: rcCfg,
		endpointDiscovery:    disc,
	}
	return checked, checked.resolveRunAhead(o.requestScopes, validateOnly, logger)
}

// New loads and validates configuration, instantiates plugins, configures the
// data layer, builds admission control and the director, and returns an Engine.
// New starts no listeners and builds no controller manager. In Kubernetes mode,
// callers pass NotificationCacheOverride when creating the controller manager
// and call SetupWithManager before starting it. Call Start to run serving
// background loops (and, in RunModeNonK8s, discovery, polling, cross-replica
// syncing, and config reload).
//
// ctx controls the lifetime of the datastore, instantiated plugins, data layer
// pollers, cross-replica sync, and flow controller. Callers must cancel ctx
// when New returns an error or after serving stops. Callers should start from
// DefaultConfig. New validates cfg (clamping RefreshMetricsInterval to
// MinRefreshMetricsInterval when lower) and applies process-wide
// PluginStateStalenessThreshold and FairnessIDMetricLabelLimit before
// instantiating plugins.
//
// Only one Engine may be constructed per process. New writes process-wide
// PluginStateStalenessThreshold and FairnessIDMetricLabelLimit globals, so
// concurrent calls race and constructing a second Engine resets the
// fairness_id limiter and drops admitted IDs.
func New(ctx context.Context, cfg Config, opts ...Option) (*Engine, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	var o newOptions
	for _, opt := range opts {
		if opt != nil {
			opt(&o)
		}
	}
	logger := o.logger
	if logger.GetSink() == nil {
		logger = log.FromContext(ctx)
	}

	loaded := o.rawConfig
	if loaded != nil {
		if loaded.RawConfig == nil {
			return nil, errors.New("raw configuration must not be nil")
		}
	} else {
		var err error
		loaded, err = LoadRawConfig(ctx, &cfg)
		if err != nil {
			return nil, err
		}
	}
	rawConfig := loaded.RawConfig
	dlRuntime := datalayer.NewRuntime(cfg.RefreshMetricsInterval)
	da, err := assembleDiscovery(ctx, &cfg, rawConfig, dlRuntime, o.endpointDiscovery, false)
	if err != nil {
		return nil, err
	}

	cfg.ApplyProcessSettings()

	checked, err := instantiateAndCheckConfig(ctx, &cfg, rawConfig, dlRuntime, da, &o, logger, false)
	if err != nil {
		return nil, err
	}
	eppConfig, handle, rcCfg, disc := checked.eppConfig, checked.handle, checked.requestControlConfig, checked.endpointDiscovery
	logger.Info("parsed config", "scheduler-config", eppConfig.SchedulerConfig)
	scheduler, reloadable := NewRuntimeScheduler(cfg.WatchConfigFile,
		scheduling.NewSchedulerWithConfig(eppConfig.SchedulerConfig).WithDecisionRecorder(o.decisionRecorder))

	endpointCandidates := contracts.EndpointCandidates(requestcontrol.NewDatastoreEndpointCandidates(da.datastore,
		requestcontrol.WithDisableEndpointSubsetFilter(cfg.DisableEndpointSubsetFilter)))
	admissionController, bandControlPlane, requestEvictor, startCrossReplicaPublisher, err := initAdmissionControl(
		ctx,
		cfg.RefreshMetricsInterval,
		cfg.MetricsStalenessThreshold,
		cfg.RequestBodyMemoryLimit,
		eppConfig,
		handle,
		cfg.AllowExperimentalPlugins,
		endpointCandidates,
		da.gknn.Name,
		da.gknn.NamespacedName.String(),
		logger,
	)
	if err != nil {
		return nil, err
	}
	ProvisionObjectiveBands(bandControlPlane, da.objectivePriorities)

	director := requestcontrol.NewDirectorWithConfig(da.datastore, scheduler, admissionController, endpointCandidates, rcCfg, da.gknn.Name)
	director.SetSpanKind(o.spanKind)
	if o.captureRecorder != nil {
		director.SetCaptureRecorder(o.captureRecorder)
	}
	var evictionLookup EvictionLookup
	if requestEvictor != nil {
		director.SetRequestEvictor(requestEvictor)
		if reg := requestEvictor.EvictionRegistry(); reg != nil {
			evictionLookup = reg
		}
	}

	checkers := PluginReadinessCheckers(handle.GetAllPlugins())
	if da.mode == RunModeK8s {
		checkers = append(checkers, dlRuntime)
	}
	if da.configuredDiscovery {
		checkers = append(checkers, DiscoveryReadiness{EndpointDiscovery: disc})
	}

	eng := NewWithDependencies(Dependencies{
		Config:                     cfg,
		GKNN:                       da.gknn,
		Datastore:                  da.datastore,
		Director:                   director,
		ParserRegistry:             eppConfig.ParserRegistry,
		PriorityBandControlPlane:   bandControlPlane,
		EvictionLookup:             evictionLookup,
		Responders:                 rcCfg.Responders(),
		PluginHandle:               handle,
		DecisionRecorder:           o.decisionRecorder,
		CaptureRecorder:            o.captureRecorder,
		ReadinessCheckers:          checkers,
		EndpointsReady:             EndpointsAPIReady(da.datastore, disc, da.configuredDiscovery),
		SpanKind:                   o.spanKind,
		Logger:                     logger,
		ForwardInputControlHeaders: eppConfig.ForwardInputControlHeaders,
	})
	startupSourceConfig := loaded.StartupSourceConfig
	if startupSourceConfig == nil && rawConfig != nil {
		startupSourceConfig = rawConfig.DeepCopy()
	}
	eng.dlRuntime = dlRuntime
	if eppConfig.DataConfig != nil {
		eng.dataLayerSyncer = eppConfig.DataConfig.Syncer
	}
	if eppConfig.FlowControlConfig != nil {
		eng.flowControlSyncer = eppConfig.FlowControlConfig.CrossReplica.Syncer
		eng.stageHolds = checked.stageHolds
		director.SetLocalLoadReader(checked.decodeLoadReader)
	}
	eng.endpointDiscovery = disc
	eng.reloadableScheduler = reloadable
	eng.runMode = da.mode
	eng.startCrossReplicaPublisher = startCrossReplicaPublisher
	eng.ctx = ctx
	// The caller keeps its pointer. A reload reads this configuration again.
	eng.rawConfig = rawConfig.DeepCopy()
	eng.publishConfig(rawConfig)
	eng.startupSourceConfig = startupSourceConfig
	eng.startupConfigBytes = slices.Clone(loaded.StartupConfigBytes)
	eng.configFile = cfg.ConfigFile
	eng.featureGates = slices.Clone(cfg.FeatureGates)
	eng.watchConfigFile = cfg.WatchConfigFile
	return eng, nil
}

// ValidateConfig runs the configuration checks of a real start against an
// empty datastore: discovery selection, the optional objectives file,
// plugin instantiation, endpoint and peer discovery resolution, plugin
// stability, data layer configuration, and scheduler presence. It requires no
// Kubernetes cluster, modifies no process-wide settings, and starts no servers
// or data sources.
func ValidateConfig(ctx context.Context, cfg Config, opts ...Option) error {
	if err := cfg.Validate(); err != nil {
		return err
	}
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	var o newOptions
	for _, opt := range opts {
		if opt != nil {
			opt(&o)
		}
	}
	logger := o.logger
	if logger.GetSink() == nil {
		logger = log.FromContext(ctx)
	}

	loaded := o.rawConfig
	if loaded != nil {
		if loaded.RawConfig == nil {
			return errors.New("raw configuration must not be nil")
		}
	} else {
		var err error
		loaded, err = LoadRawConfigForValidation(ctx, &cfg)
		if err != nil {
			return err
		}
	}
	rawConfig := loaded.RawConfig
	dlRuntime := datalayer.NewRuntime(cfg.RefreshMetricsInterval)
	da, err := assembleDiscovery(ctx, &cfg, rawConfig, dlRuntime, o.endpointDiscovery, true)
	if err != nil {
		return err
	}

	_, err = instantiateAndCheckConfig(ctx, &cfg, rawConfig, dlRuntime, da, &o, logger, true)
	return err
}

// WithRequestScopes opts a multi-stage pipeline into request-level admission.
func WithRequestScopes() Option { return func(o *newOptions) { o.requestScopes = true } }

// RequestScopesEnabled reports whether the pipeline shares admission across worker calls.
func (e *Engine) RequestScopesEnabled() bool { return e.stageHolds != nil }

// OpenRequestScope binds a scope to the pipeline context. The caller must close a non-nil scope.
func (e *Engine) OpenRequestScope(ctx context.Context) (context.Context, *requestcontrol.RequestScope) {
	if e.stageHolds == nil {
		return ctx, nil
	}
	scope := requestcontrol.NewRequestScope(ctx, e.stageHolds)
	return requestcontrol.WithRequestScope(ctx, scope), scope
}

// Configure leaves directly because a shared child may be reachable through several composites.
func (c *checkedConfig) resolveRunAhead(scoped, validateOnly bool, logger logr.Logger) error {
	if c.eppConfig.FlowControlConfig == nil || c.eppConfig.FlowControlConfig.RunAheadLimit == nil {
		return nil
	}
	limit := *c.eppConfig.FlowControlConfig.RunAheadLimit
	if !scoped && !validateOnly {
		limit = 0
	}
	root := c.eppConfig.SaturationDetector
	var shared fwkplugin.ProducerPlugin
	var source fwkplugin.TypedName
	var leafErrs []error
	visited, queue := map[fwkplugin.TypedName]bool{}, []fwkfc.SaturationDetector{root}
	for i := 0; i < len(queue); i++ {
		d := queue[i]
		tracker, ok := d.(fwkfc.StageHoldTracker)
		if !ok || visited[d.TypedName()] {
			continue
		}
		tn := d.TypedName()
		visited[tn] = tn.Name != ""
		switch det := d.(type) {
		case interface {
			StageChildDetectors(string) []fwkfc.SaturationDetector
		}:
			queue = append(queue, det.StageChildDetectors(fwkfc.SaturationStageDecode)...)
			continue
		case interface {
			ChildDetectors() []fwkfc.SaturationDetector
		}:
			queue = append(queue, det.ChildDetectors()...)
			continue
		}
		if err := tracker.SetRunAheadLimit(fwkfc.SaturationStageDecode, limit); err != nil {
			leafErrs = append(leafErrs, err)
			continue
		}
		prod := resolveInFlightLoadProducer(c.handle, d)
		if prod == nil || prod.TypedName().Name == "" {
			return fmt.Errorf("flowControl.runAheadLimit cannot resolve an InFlightLoad producer for %s", tn)
		}
		if shared != nil && prod.TypedName() != shared.TypedName() {
			return fmt.Errorf("flowControl.runAheadLimit requires one shared decode load producer: %s uses %s, %s uses %s", source, shared.TypedName(), tn, prod.TypedName())
		}
		source, shared = tn, prod
	}
	if shared == nil {
		return errors.Join(append(leafErrs, fmt.Errorf("flowControl.runAheadLimit requires a detector that counts decode holds in %s", root.TypedName()))...)
	}
	reader, ok := shared.(requestcontrol.AuthoritativeLoadReader)
	if !ok {
		return fmt.Errorf("flowControl.runAheadLimit requires %s to implement LocalInFlightLoad and HasInFlightRequest", shared.TypedName())
	}
	if scoped {
		c.stageHolds, c.decodeLoadReader = root.(fwkfc.StageHoldTracker), reader
		if ctrl := c.eppConfig.FlowControlConfig.Controller; ctrl != nil && !slices.Contains(ctrl.RequiredStages, fwkfc.SaturationStageDecode) {
			ctrl.RequiredStages = append(ctrl.RequiredStages, fwkfc.SaturationStageDecode)
		}
	} else if !validateOnly {
		logger.Info("WARNING: flowControl.runAheadLimit requires a multi-stage router pipeline and is inactive")
	}
	return nil
}

func resolveInFlightLoadProducer(h fwkplugin.Handle, d fwkfc.SaturationDetector) (found fwkplugin.ProducerPlugin) {
	if consumer, ok := d.(fwkplugin.ConsumerPlugin); ok {
		deps := consumer.Consumes()
		for _, p := range h.GetAllPlugins() {
			if prod, ok := p.(fwkplugin.ProducerPlugin); ok {
				for key := range prod.Produces() {
					_, required := deps.Required[key]
					_, optional := deps.Optional[key]
					if (required || optional) && key.WithNonEmptyProducerName(inflightload.InFlightLoadProducerType) == attr.InFlightLoadDataKey {
						if found != nil && found.TypedName() != prod.TypedName() {
							return nil
						}
						found = prod
					}
				}
			}
		}
	}
	return found
}
