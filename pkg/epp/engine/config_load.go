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
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"time"

	"github.com/go-logr/logr"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/wait"
	"sigs.k8s.io/controller-runtime/pkg/log"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	configapiv1 "github.com/llm-d/llm-d-router/apix/config/v1"
	"github.com/llm-d/llm-d-router/pkg/epp/config"
	"github.com/llm-d/llm-d-router/pkg/epp/config/loader"
	"github.com/llm-d/llm-d-router/pkg/epp/controller"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	srcmodels "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/models"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/modelhealth"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
)

// RawConfigResult holds the phase-one parsed configuration, its startup copy
// for reload comparisons, and the resolved feature gates.
type RawConfigResult struct {
	RawConfig           *configapiv1.EndpointPickerConfig
	StartupSourceConfig *configapiv1.EndpointPickerConfig
	StartupConfigBytes  []byte
	FeatureGates        map[string]bool
}

// ValidateConfigSource rejects conflicting or incomplete configuration source
// settings on cfg.
func ValidateConfigSource(cfg *Config) error {
	if cfg.ConfigText != "" && cfg.ConfigFile != "" {
		return errors.New("config-file and config-text cannot both be set")
	}
	if cfg.WatchConfigFile && cfg.ConfigFile == "" {
		return errors.New("watch-config-file requires config-file")
	}
	return nil
}

// LoadRawConfig validates the configuration source, reads ConfigText or
// ConfigFile, registers feature gates and built-in plugins, and parses the raw
// EndpointPickerConfig. Startup waits for the expected revision when file
// watching and revision pinning are enabled.
func LoadRawConfig(ctx context.Context, cfg *Config) (*RawConfigResult, error) {
	return loadRawConfig(ctx, cfg, false)
}

// LoadRawConfigForValidation checks the revision on the first read so config
// validation returns immediately if the expected revision is unavailable.
func LoadRawConfigForValidation(ctx context.Context, cfg *Config) (*RawConfigResult, error) {
	return loadRawConfig(ctx, cfg, true)
}

func loadRawConfig(ctx context.Context, cfg *Config, validateOnly bool) (*RawConfigResult, error) {
	if err := ValidateConfigSource(cfg); err != nil {
		return nil, err
	}
	logger := log.FromContext(ctx)

	var configBytes []byte
	if cfg.ConfigText != "" {
		configBytes = []byte(cfg.ConfigText)
	} else if cfg.ConfigFile != "" {
		var err error
		if cfg.WatchConfigFile {
			configBytes, err = readWatchedStartupConfig(ctx, cfg.ConfigFile, cfg.StartupConfigRevision, validateOnly)
		} else {
			configBytes, err = os.ReadFile(cfg.ConfigFile)
		}
		if err != nil {
			return nil, fmt.Errorf("failed to load config from a file '%s' - %w", cfg.ConfigFile, err)
		}
	}

	loader.RegisterFeatureGate(flowcontrol.FeatureGate, false)
	loader.RegisterFeatureGate(controller.HAPopulateNonLeaderDatastoreFeatureGate, true)

	RegisterInTreePlugins()

	rawConfig, featureGates, err := loader.LoadRawConfig(configBytes, logger, cfg.FeatureGates...)
	if err != nil {
		return nil, fmt.Errorf("failed to parse config - %w", err)
	}

	return &RawConfigResult{
		RawConfig: rawConfig,
		// Reload comparisons need a copy without the system defaults added during plugin setup.
		StartupSourceConfig: rawConfig.DeepCopy(),
		StartupConfigBytes:  append([]byte(nil), configBytes...),
		FeatureGates:        featureGates,
	}, nil
}

const startupConfigRevisionPrefix = "# llm-d-startup-config-revision: "

func readWatchedStartupConfig(ctx context.Context, path, revision string, validateOnly bool) ([]byte, error) {
	if revision == "" {
		return config.ReadWatchedConfigFile(path)
	}

	// Read the revision and configuration together so a ConfigMap symlink swap
	// cannot pair the revision from one projection with the contents of another.
	var content []byte
	var reason string
	logger := log.FromContext(ctx).WithValues("path", path, "revision", revision)
	recordWaitReason := func(observed string) {
		if !validateOnly && reason != observed {
			logger.Info("Waiting for startup config revision", "reason", observed)
		}
		reason = observed
	}
	readRevision := func(context.Context) (bool, error) {
		data, err := config.ReadWatchedConfigFile(path)
		if errors.Is(err, os.ErrNotExist) && !validateOnly {
			recordWaitReason("config file not found")
			return false, nil
		}
		if err != nil {
			reason = ""
			return false, err
		}
		line, _, _ := bytes.Cut(data, []byte("\n"))
		found, ok := bytes.CutPrefix(line, []byte(startupConfigRevisionPrefix))
		if !ok {
			recordWaitReason("file has no startup revision header")
			return false, nil
		}
		if !bytes.Equal(found, []byte(revision)) {
			recordWaitReason(fmt.Sprintf("found revision %q", found))
			return false, nil
		}
		content = data
		return true, nil
	}
	matched, err := readRevision(ctx)
	if matched || err != nil {
		return content, err
	}
	if validateOnly {
		return nil, fmt.Errorf("expected startup config revision %q, %s", revision, reason)
	}

	if err := wait.PollUntilContextCancel(ctx, time.Second, false, readRevision); err != nil {
		if reason != "" {
			return nil, fmt.Errorf("waiting for startup config revision %q, %s: %w", revision, reason, err)
		}
		return nil, fmt.Errorf("waiting for startup config revision %q: %w", revision, err)
	}
	return content, nil
}

func makePodListFunc(ds datastore.Datastore) func() []types.NamespacedName {
	return func() []types.NamespacedName {
		pods := ds.PodList(datastore.AllPodsPredicate)
		names := make([]types.NamespacedName, 0, len(pods))

		for _, p := range pods {
			names = append(names, p.GetMetadata().ID)
		}
		return names
	}
}

// defaultKeyAliaser is a producer that can also publish its data under the
// default key of the data type. The empty key turns that off again.
type defaultKeyAliaser interface {
	fwkplugin.Plugin
	EnableDefaultKeyAlias(defaultKey fwkplugin.DataKey)
}

// enableDefaultKeyAliases lets a producer also serve a default key that no
// plugin produces, when it is the only plugin that produces the data type.
// Consumers that read the default key then get its data instead of an
// auto-created producer's. Producers opt in through defaultKeyAliaser. It
// returns the producers it changed, by default key.
//
// defaultProducerRegistry maps a default data key to its producer type.
func enableDefaultKeyAliases(defaultProducerRegistry map[string]string, handle fwkplugin.Handle) map[fwkplugin.DataKey]defaultKeyAliaser {
	aliases := map[fwkplugin.DataKey]defaultKeyAliaser{}
	for defaultKeyStr, producerType := range defaultProducerRegistry {
		var defaultKey fwkplugin.DataKey
		var producers []fwkplugin.Plugin
		produced := false
		for _, p := range handle.GetAllPlugins() {
			producer, ok := p.(fwkplugin.ProducerPlugin)
			if !ok {
				continue
			}
			sameType := false
			for key := range producer.Produces() {
				produced = produced || key.String() == defaultKeyStr
				// A default key's producer name is its registry type, so the two are
				// equal only when the data types match.
				if k := key.WithNonEmptyProducerName(producerType); k.String() == defaultKeyStr {
					defaultKey, sameType = k, true
				}
			}
			if sameType {
				producers = append(producers, p)
			}
		}
		if produced || len(producers) != 1 {
			continue
		}
		if producer, ok := producers[0].(defaultKeyAliaser); ok {
			producer.EnableDefaultKeyAlias(defaultKey)
			aliases[defaultKey] = producer
		}
	}
	return aliases
}

// pruneUnusedDefaultKeyAliases turns off the aliases whose default key no plugin
// consumes, so that their producers do not write each result twice.
func pruneUnusedDefaultKeyAliases(aliases map[fwkplugin.DataKey]defaultKeyAliaser, handle fwkplugin.Handle, logger logr.Logger) {
	consumed := map[fwkplugin.DataKey]bool{}
	for _, p := range handle.GetAllPlugins() {
		consumer, ok := p.(fwkplugin.ConsumerPlugin)
		if !ok {
			continue
		}
		dependencies := consumer.Consumes()
		for key := range dependencies.Required {
			consumed[key] = true
		}
		for key := range dependencies.Optional {
			consumed[key] = true
		}
	}
	for defaultKey, producer := range aliases {
		if !consumed[defaultKey] {
			producer.EnableDefaultKeyAlias(fwkplugin.DataKey{})
			continue
		}
		logger.Info("Producer also publishes under the default data key because no other plugin produces this data type",
			"producer", producer.TypedName().String(), "dataKey", defaultKey.String())
	}
}

// InstantiateConfig instantiates plugins, adds an optional extraDiscovery
// plugin, aliases default data keys, creates missing data producers, orders the
// producer DAG, registers datalayer dependencies on dlRuntime, and populates
// rcCfg (or creates one when nil). It returns an error when extraDiscovery or
// the built-in poll-status producer shares a name with an existing plugin on the
// handle.
func InstantiateConfig(
	ctx context.Context,
	rawConfig *configapiv1.EndpointPickerConfig,
	ds datastore.Datastore,
	dlRuntime *datalayer.Runtime,
	refreshMetricsInterval time.Duration,
	rcCfg *requestcontrol.Config,
	extraDiscovery fwkdl.EndpointDiscovery,
) (*config.Config, fwkplugin.Handle, *requestcontrol.Config, error) {
	logger := log.FromContext(ctx)
	if rcCfg == nil {
		rcCfg = requestcontrol.NewConfig()
	}

	handle := fwkplugin.NewEppHandle(ctx, makePodListFunc(ds),
		fwkplugin.WithMetricsRecorder(ctrlmetrics.Registry),
		fwkplugin.WithRefreshMetricsInterval(refreshMetricsInterval),
		fwkplugin.WithSchedulingProfileNames(loader.SchedulingProfileNames(rawConfig)))
	cfg, err := loader.InstantiateAndConfigure(rawConfig, handle, logger)
	if err != nil {
		return nil, nil, nil, fmt.Errorf("failed to load the configuration - %w", err)
	}
	addUniquePlugin := func(p fwkplugin.Plugin) error {
		typedName := p.TypedName()
		if existing := handle.Plugin(typedName.Name); existing != nil {
			return fmt.Errorf("duplicate plugin name %q: plugin %s conflicts with built-in plugin %s; rename the configured plugin and update its pluginRef entries",
				typedName.Name, existing.TypedName(), typedName)
		}
		handle.AddPlugin(typedName.Name, p)
		return nil
	}
	if extraDiscovery != nil {
		if err := addUniquePlugin(extraDiscovery); err != nil {
			return nil, nil, nil, err
		}
	}
	if err := addUniquePlugin(datalayer.NewPollStatusProducer(cfg.DataConfig)); err != nil {
		return nil, nil, nil, err
	}

	// Must run before missing producers are created, so that an aliased default key
	// does not get an auto-created producer.
	aliases := enableDefaultKeyAliases(fwkplugin.DefaultProducerRegistry, handle)

	// Auto-create any DataProducer plugins that are needed by consumers already in
	// the config but not yet satisfied by an existing producer.
	if err := datalayer.CreateMissingDataProducers(ctx, fwkplugin.DefaultProducerRegistry, fwkplugin.Registry, handle); err != nil {
		return nil, nil, nil, fmt.Errorf("failed to create missing data producers - %w", err)
	}
	if err := ensureEvictionPlugins(handle, cfg); err != nil {
		return nil, nil, nil, fmt.Errorf("failed to create eviction plugins - %w", err)
	}
	// Must run after the last plugin is added, since an auto-created plugin can
	// consume a default key.
	pruneUnusedDefaultKeyAliases(aliases, handle, logger)

	// Add requestControl plugins.
	rcCfg.AddPlugins(handle.GetAllPlugins()...)
	// Resolve producer phases after auto-created producers are added, so they
	// follow the screeners and RequestHandling producers that consume their data.
	producerPhases := datalayer.ResolveDataProducerPhases(handle.GetAllPlugins(), cfg.DataProducerPhases)
	rcCfg.ApplyDataProducerPhases(producerPhases)
	for name, phase := range producerPhases {
		if phase == fwkrh.DataProducerPhaseRequestHandling {
			logger.Info("DataProducer runs before screeners", "plugin", name, "phase", phase)
		}
	}

	// Let plugins declare their datalayer source/extractor dependencies before Configure().
	for _, p := range handle.GetAllPlugins() {
		// Dependencies resolve by type. A responder's implicit source has no polling interval.
		if p.TypedName().Type == modelhealth.InferenceHealthProducerType {
			var sources []fwkdl.PollingDispatcher
			for _, src := range cfg.DataConfig.Sources {
				if d, ok := src.Plugin.(fwkdl.PollingDispatcher); ok && d.TypedName().Type == srcmodels.ModelsDataSourceType {
					sources = append(sources, d)
				}
			}
			if len(sources) != 1 || sources[0].Interval() <= 0 {
				return nil, nil, nil, fmt.Errorf("%s requires exactly one %s with a positive interval in dataLayer.sources", p.TypedName().Type, srcmodels.ModelsDataSourceType)
			}
		}
		if registrant, ok := p.(fwkdl.Registrant); ok {
			if err := registrant.RegisterDependencies(dlRuntime); err != nil {
				return nil, nil, nil, fmt.Errorf("plugin %s RegisterDependencies: %w", p.TypedName(), err)
			}
		}
	}

	// Sort data plugins in DAG order (topological sort). Also check DAG for cycles.
	// This must run after auto-created producers are added so they are included in the ordering.
	dag, err := datalayer.ValidateAndOrderDataDependencies(handle.GetAllPlugins(), datalayer.WithDataProducerPhases(producerPhases))
	if err != nil {
		return nil, nil, nil, fmt.Errorf("failed to load the configuration - %w", err)
	}

	// The plugins will be executed in topologically sorted order to ensure that data is produced before it is consumed.
	rcCfg.OrderPlugins(dag)

	// Reject a configuration where two RequestHeaderProcessors would fight over the
	// same request-override key: the Director applies the declared value after each
	// processor runs, so a second producer would silently overwrite the first.
	if err := rcCfg.Validate(); err != nil {
		return nil, nil, nil, fmt.Errorf("failed to load the configuration - %w", err)
	}

	// Derive the scope allowed-key sets while the full plugin set, including
	// auto-created producers, is known. A plugin missing here has its set
	// derived from its declarations on first use, with an error log.
	datalayer.RegisterScopeSpecs(handle.GetAllPlugins())

	rcCfg.WithPropagatePriority(cfg.PropagatePriority)
	rcCfg.WithComposeFairnessIDs(cfg.ComposeFairnessIDs)
	rcCfg.WithRequestStreamUsage(cfg.RequestStreamUsage)
	rcCfg.WithBodyFieldsSanitizationPolicy(cfg.BodyFieldsSanitizationPolicy)
	rcCfg.WithTrustedCallerAuth(cfg.TrustedCallerAuth)
	logger.Info("loaded configuration from file/text successfully")

	return cfg, handle, rcCfg, nil
}
