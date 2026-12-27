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

package datalayer

import (
	"context"
	"errors"
	"fmt"
	"runtime/debug"
	"slices"
	"sync"
	"time"

	"github.com/go-logr/logr"
	"k8s.io/apimachinery/pkg/runtime/schema"
	ctrl "sigs.k8s.io/controller-runtime"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

var (
	ErrSourceTypeCollision    = errors.New("source type registered across variants")
	ErrDuplicateExtractorType = errors.New("duplicate extractor type configured for the same source")
	ErrNoDefaultProducer      = errors.New("no default producer found for missing data key")
	ErrUnresolvedDataKeys     = errors.New("required data keys remain unproduced after default producer resolution")
)

type sourceVariant string

const (
	variantPolling      sourceVariant = "polling"
	variantNotification sourceVariant = "notification"
	variantEndpoint     sourceVariant = "endpoint"
)

// Runtime manages data sources, extractors, their mapping, and endpoint lifecycle.
type Runtime struct {
	pollingInterval time.Duration
	peers           scrapePeers

	dispatchers  *pollingDispatchers
	notification *notificationManager
	endpoint     *endpointManager
	extractors   *extractorMap

	crossReplicaSyncer fwkdl.CrossReplicaSyncer
	crossReplicaPub    *crossReplicaPublisher
	// sharded holds the sources that EPP replicas can split. Written only by Configure.
	sharded []ShardedSource

	notificationSyncMu sync.RWMutex
	// notificationSyncs remains nil until Start has registered every source.
	notificationSyncs []*notificationInitialSync
	// notificationsOnNonLeaders runs the notification controllers on every
	// replica instead of only on the elected leader. Set before Start.
	notificationsOnNonLeaders bool

	pendingMu            sync.Mutex
	pendingRegistrations []fwkdl.PendingRegistration // code-registered (source-type, extractor) pairs, resolved by Configure()
	// notificationOwners holds the owners of code-registered extractors that
	// Configure bound to a NotificationSource. Written only by Configure.
	notificationOwners map[fwkplugin.TypedName]struct{}

	collectors     *collectorManager // per-endpoint poller, keyed by namespaced name
	endpointClaims sync.Map          // per-endpoint ownership token held through ReleaseEndpoint EventDelete
	logger         logr.Logger       // Set in Configure; used where no context is available (e.g. ReleaseEndpoint).
}

const (
	defaultRefreshInterval = 50 * time.Millisecond
)

// NewRuntime creates a new Runtime with the given polling interval.
// If duration is <= defaultRefreshInterval, uses defaultRefreshInterval.
func NewRuntime(pollingInterval time.Duration) *Runtime {
	interval := defaultRefreshInterval
	if pollingInterval > defaultRefreshInterval {
		interval = pollingInterval
	}
	return &Runtime{
		pollingInterval: interval,
		peers:           scrapePeers{epoch: time.Now(), groups: map[scrapePeer]*peerGroup{}},
		dispatchers:     newPollingDispatchers(),
		notification:    newNotificationManager(),
		endpoint:        newEndpointManager(),
		extractors:      newExtractorMap(),
		collectors:      newCollectorManager(),
		logger:          logr.Discard(),
	}
}

// baseTick lowers pollingInterval to the smallest polling source interval in
// cfg, so that no source is forced to run slower than its configured cadence,
// and never below defaultRefreshInterval.
func baseTick(cfg *Config, pollingInterval time.Duration) time.Duration {
	tick := pollingInterval
	for _, srcCfg := range cfg.Sources {
		if disp, ok := srcCfg.Plugin.(fwkdl.PollingDispatcher); ok {
			if iv := disp.Interval(); iv > 0 && iv < tick {
				tick = iv
			}
		}
	}
	return max(tick, defaultRefreshInterval)
}

// PollingIntervals returns the interval at which a Runtime created with
// pollingInterval dispatches each polling source of cfg, keyed by source name.
func PollingIntervals(cfg *Config, pollingInterval time.Duration) map[string]time.Duration {
	tick := baseTick(cfg, pollingInterval)
	intervals := make(map[string]time.Duration)
	for _, srcCfg := range cfg.Sources {
		if disp, ok := srcCfg.Plugin.(fwkdl.PollingDispatcher); ok {
			// tick is at least defaultRefreshInterval, so periodTicks cannot fail.
			period, _ := periodTicks(disp.Interval(), tick)
			intervals[disp.TypedName().Name] = time.Duration(period) * tick
		}
	}
	return intervals
}

// RunNotificationsOnNonLeaders sets whether Start binds the notification
// sources to controllers that run on every replica. A notification source
// serves every extractor bound to its GVK, so the setting applies to all of
// them. By default the controllers run only on the elected leader.
func (r *Runtime) RunNotificationsOnNonLeaders(run bool) {
	r.notificationsOnNonLeaders = run
}

// Configure is called to transform the configuration information into the Runtime's
// internal fields.
func (r *Runtime) Configure(cfg *Config, logger logr.Logger) error {
	hasPending := len(r.pendingRegistrations) > 0
	if (cfg == nil || len(cfg.Sources) == 0) && !hasPending {
		return errors.New("data layer enabled but no data sources configured")
	}

	r.logger = logger
	numSources := 0
	if cfg != nil {
		numSources = len(cfg.Sources)
	}
	logger.Info("Configuring datalayer runtime", "numSources", numSources)

	if cfg != nil {
		r.pollingInterval = baseTick(cfg, r.pollingInterval)
	}

	// boundTypes tracks (srcName, extractor type) pairs bound by user config.
	// Pending registrations consult this so code-registered defaults yield to
	// user-config extractors of the same Type. Registrations from other plugins
	// are not recorded here: same-Type plugin instances are distinct extractors
	// (name-qualified data keys) and each must be wired.
	boundTypes := make(map[string]map[string]struct{})
	markBound := func(srcName, extType string) {
		if boundTypes[srcName] == nil {
			boundTypes[srcName] = make(map[string]struct{})
		}
		boundTypes[srcName][extType] = struct{}{}
	}

	var polled []polledSource
	gvk := newGvk()
	if cfg != nil {
		for _, srcCfg := range cfg.Sources {
			src := srcCfg.Plugin
			srcName := src.TypedName().Name

			logger.V(logging.DEFAULT).Info("Processing source", "source", srcName, "numExtractors", len(srcCfg.Extractors))
			if err := r.validateSourceExtractors(src, srcCfg.Extractors); err != nil {
				return err
			}

			if disp, ok := src.(fwkdl.PollingDispatcher); ok {
				period, err := periodTicks(disp.Interval(), r.pollingInterval)
				if err != nil {
					return fmt.Errorf("source %s: %w", srcName, err)
				}
				effective := time.Duration(period) * r.pollingInterval
				if requested := disp.Interval(); requested > 0 && effective != requested {
					logger.Info("source interval rounded to nearest base-tick multiple",
						"source", srcName, "requested", requested, "effective", effective)
				}
				src = newIntervalDispatcher(disp, period)
				polled = append(polled, polledSource{name: srcName, interval: effective, extractors: slices.Clone(srcCfg.Extractors)})
			}

			if err := r.registerSource(src, gvk); err != nil {
				return err
			}

			// PollingDispatchers own their extractors; notification/endpoint use extractorMap.
			if disp, ok := src.(fwkdl.PollingDispatcher); ok {
				for _, ext := range srcCfg.Extractors {
					if err := disp.AppendExtractor(ext); err != nil {
						return fmt.Errorf("dispatcher %s rejected extractor %s: %w",
							src.TypedName(), ext.TypedName(), err)
					}
					markBound(srcName, ext.TypedName().Type)
				}
			} else {
				for _, ext := range srcCfg.Extractors {
					r.extractors.Append(srcName, ext)
					markBound(srcName, ext.TypedName().Type)
				}
			}

			extractorNames := make([]string, len(srcCfg.Extractors))
			for i, ext := range srcCfg.Extractors {
				extractorNames[i] = ext.TypedName().String()
			}
			logger.V(logging.DEFAULT).Info("Source configured", "source", srcName, "extractors", extractorNames)
		}
	}

	if err := r.validateNoCrossVariantCollisions(); err != nil {
		return err
	}

	// Resolve code-registered pending registrations after processing user config.
	r.notificationOwners = make(map[fwkplugin.TypedName]struct{})
	for _, pending := range r.pendingRegistrations {
		var gvkFilter *schema.GroupVersionKind
		if ns, ok := pending.DefaultSource.(fwkdl.NotificationSource); ok {
			sourceGVK := ns.GVK()
			gvkFilter = &sourceGVK
		}
		srcName, matchedSrc, err := r.findSourceByType(pending.SourceType, gvkFilter)
		if err != nil {
			return fmt.Errorf("resolve %s: %w", pending.Extractor.TypedName(), err)
		}

		if matchedSrc == nil {
			if pending.DefaultSource == nil {
				msg := fmt.Sprintf("extractor %s requires source type %s, not configured",
					pending.Extractor.TypedName(), pending.SourceType)
				if pending.IfMissing == fwkdl.Warn {
					logger.Info("datalayer: skipping unresolved dependency", "reason", msg)
					continue
				}
				return errors.New(msg)
			}
			if err := r.registerSource(pending.DefaultSource, gvk); err != nil {
				return fmt.Errorf("auto-register default source for %s: %w", pending.Extractor.TypedName(), err)
			}
			srcName = pending.DefaultSource.TypedName().Name
			matchedSrc = pending.DefaultSource
		}

		if err := r.validateSourceExtractors(matchedSrc, []fwkplugin.Plugin{pending.Extractor}); err != nil {
			return fmt.Errorf("code-registered extractor %s incompatible with source %s: %w",
				pending.Extractor.TypedName(), srcName, err)
		}

		// Yield to user-config extractor of the same Type on this source.
		extType := pending.Extractor.TypedName().Type
		if _, alreadyBound := boundTypes[srcName][extType]; alreadyBound {
			continue
		}

		if disp, ok := matchedSrc.(fwkdl.PollingDispatcher); ok {
			if err := disp.AppendExtractor(pending.Extractor); err != nil {
				return fmt.Errorf("dispatcher %s rejected pending extractor %s: %w",
					matchedSrc.TypedName(), pending.Extractor.TypedName(), err)
			}
			i := slices.IndexFunc(polled, func(src polledSource) bool { return src.name == srcName })
			if i < 0 {
				// A default source is polled on every tick.
				i, polled = len(polled), append(polled, polledSource{name: srcName, interval: r.pollingInterval})
			}
			polled[i].extractors = append(polled[i].extractors, pending.Extractor)
		} else {
			r.extractors.Append(srcName, pending.Extractor)
			if _, ok := matchedSrc.(fwkdl.NotificationSource); ok {
				r.notificationOwners[pending.Owner] = struct{}{}
			}
		}
	}

	if cfg != nil {
		r.crossReplicaSyncer = cfg.Syncer
		r.crossReplicaPub = newCrossReplicaPublisher(cfg.Syncer, r.extractors, cfg.SyncInterval, cfg.PublishTimeout)
		r.sharded = shardedSources(cfg, polled)
		for _, src := range r.sharded {
			for _, ext := range src.extractors {
				ext.SetScrapeTiming(src.Interval, src.Fallback())
			}
		}
	} else {
		r.crossReplicaSyncer = nil
		r.crossReplicaPub = nil
		r.sharded = nil
	}

	logger.Info("Datalayer runtime configured",
		"pollers", r.dispatchers.Count(),
		"notifiers", r.notification.Count(),
		"endpointSources", r.endpoint.Count())
	return nil
}

// HasNotificationExtractor reports whether Configure bound an extractor that
// owner registered (see Register) to a NotificationSource, so owner receives
// Kubernetes notification events once Start binds the sources to a manager.
// Call it after Configure.
func (r *Runtime) HasNotificationExtractor(owner fwkplugin.TypedName) bool {
	_, ok := r.notificationOwners[owner]
	return ok
}

// Register stores a pending source/extractor dependency declared by a plugin.
// Called by plugins implementing Registrant.RegisterDependencies() before Configure() runs.
func (r *Runtime) Register(reg fwkdl.PendingRegistration) error {
	if reg.Extractor == nil {
		return fmt.Errorf("plugin %s: PendingRegistration.Extractor must not be nil", reg.Owner)
	}
	r.pendingMu.Lock()
	r.pendingRegistrations = append(r.pendingRegistrations, reg)
	r.pendingMu.Unlock()
	return nil
}

// registerSource dispatches src to the matching variant manager. g enforces
// per-Configure-call GVK uniqueness for NotificationSources. src may be a
// PollingDispatcher (not a DataSource), so the parameter is plugin.Plugin.
// A source that implements more than one variant interface is rejected: type-
// switch order would otherwise silently bind it to the first match, hiding the
// ambiguity until a notification or endpoint event mismatched its handler.
func (r *Runtime) registerSource(src fwkplugin.Plugin, g *gvk) error {
	var variants []string
	if _, ok := src.(fwkdl.PollingDispatcher); ok {
		variants = append(variants, string(variantPolling))
	}
	if _, ok := src.(fwkdl.NotificationSource); ok {
		variants = append(variants, string(variantNotification))
	}
	if _, ok := src.(fwkdl.EndpointSource); ok {
		variants = append(variants, string(variantEndpoint))
	}
	if len(variants) > 1 {
		return fmt.Errorf("source %s implements multiple variant interfaces (%v); a source must implement exactly one of PollingDispatcher, NotificationSource, EndpointSource",
			src.TypedName().String(), variants)
	}

	switch s := src.(type) {
	case fwkdl.PollingDispatcher:
		return r.dispatchers.Register(s)
	case fwkdl.NotificationSource:
		if err := g.Check(s); err != nil {
			return err
		}
		r.notification.Set(s)
		return nil
	case fwkdl.EndpointSource:
		r.endpoint.Set(s)
		return nil
	default:
		return fmt.Errorf("skipping unknown datasource plugin type %s", src.TypedName().String())
	}
}

// validateNoCrossVariantCollisions errors if any SourceType is registered in
// more than one variant manager. findSourceByType already catches this when
// a pending extractor references the colliding type; this check fires
// exhaustively at end of Configure for the no-pending case.
func (r *Runtime) validateNoCrossVariantCollisions() error {
	type seenSource struct {
		variant sourceVariant
		name    string
	}
	seen := make(map[string]seenSource)

	check := func(name string, src fwkplugin.Plugin, v sourceVariant) error {
		t := src.TypedName().Type
		if prior, ok := seen[t]; ok && prior.variant != v {
			return fmt.Errorf("%w: %q in %s (%s) and %s (%s)",
				ErrSourceTypeCollision, t, prior.variant, prior.name, v, name)
		}
		seen[t] = seenSource{variant: v, name: name}
		return nil
	}

	for name, disp := range r.dispatchers.Dispatchers() {
		if err := check(name, disp, variantPolling); err != nil {
			return err
		}
	}

	var firstErr error
	r.notification.Range(func(name string, src fwkdl.NotificationSource) bool {
		if err := check(name, src, variantNotification); err != nil {
			firstErr = err
			return false
		}
		return true
	})
	if firstErr != nil {
		return firstErr
	}
	r.endpoint.Range(func(name string, src fwkdl.EndpointSource) bool {
		if err := check(name, src, variantEndpoint); err != nil {
			firstErr = err
			return false
		}
		return true
	})
	return firstErr
}

// findSourceByType walks every variant manager and returns the matching source.
// Returns ErrSourceTypeCollision if sourceType is registered in more than one variant.
// Return type is plugin.Plugin because PollingDispatcher is not a DataSource.
func (r *Runtime) findSourceByType(sourceType string, gvkFilter *schema.GroupVersionKind) (string, fwkplugin.Plugin, error) {
	matches := func(src fwkplugin.Plugin) bool {
		if src.TypedName().Type != sourceType {
			return false
		}
		if gvkFilter != nil {
			if ns, ok := src.(fwkdl.NotificationSource); ok {
				if ns.GVK().String() != gvkFilter.String() {
					return false
				}
			}
		}
		return true
	}

	// Polling dispatchers searched first; one-pass scan.
	var pollingHit sourceHit
	for name, disp := range r.dispatchers.Dispatchers() {
		if matches(disp) {
			pollingHit = sourceHit{variant: variantPolling, name: name, src: disp}
			break
		}
	}

	matched, err := findUnique(sourceType,
		pollingHit,
		r.notification.findFirst(matches),
		r.endpoint.findFirst(matches),
	)
	if err != nil {
		return "", nil, err
	}
	return matched.name, matched.src, nil
}

// StartPollingSources starts polling sources' background work (e.g. cert reload).
func (r *Runtime) StartPollingSources(ctx context.Context) error {
	for _, d := range r.dispatchers.Dispatchers() {
		if id, ok := d.(*intervalDispatcher); ok {
			d = id.PollingDispatcher
		}
		if s, ok := d.(fwkdl.StartablePollingSource); ok {
			if err := s.Start(ctx); err != nil {
				return fmt.Errorf("failed to start polling source %s: %w", d.TypedName(), err)
			}
		}
	}
	return nil
}

// Start is called to enable the Runtime to start processing data collection. It wires
// Kubernetes notifications into the manager, starts cross-replica syncing and starts
// the background work of polling sources that have any.
func (r *Runtime) Start(ctx context.Context, mgr ctrl.Manager) error {
	r.notificationSyncMu.Lock()
	r.notificationSyncs = nil
	r.notificationSyncMu.Unlock()

	if err := r.StartCrossReplicaSync(ctx); err != nil {
		return err
	}
	if err := r.StartPollingSources(ctx); err != nil {
		return err
	}

	notificationSyncs := make([]*notificationInitialSync, 0, r.notification.Count())
	err := r.notification.ForEach(func(srcName string, src fwkdl.NotificationSource) error {
		var extractors []fwkdl.NotificationExtractor
		if rawExts, ok := r.extractors.Get(srcName); ok {
			extractors = make([]fwkdl.NotificationExtractor, len(rawExts))
			for i, e := range rawExts {
				extractors[i] = e.(fwkdl.NotificationExtractor)
			}
		}
		initialSync, err := bindNotificationSource(src, extractors, mgr, !r.notificationsOnNonLeaders)
		if err != nil {
			return fmt.Errorf("failed to bind notification source %s: %w", src.TypedName(), err)
		}
		notificationSyncs = append(notificationSyncs, initialSync)
		return nil
	})
	if err != nil {
		return err
	}

	r.notificationSyncMu.Lock()
	r.notificationSyncs = notificationSyncs
	r.notificationSyncMu.Unlock()
	return nil
}

// CheckReady reports readiness after Start has registered every notification
// source and each source has processed its initial Kubernetes events.
func (r *Runtime) CheckReady() error {
	r.notificationSyncMu.RLock()
	defer r.notificationSyncMu.RUnlock()

	if r.notificationSyncs == nil {
		return errors.New("notification sources have not been initialized")
	}
	for _, initialSync := range r.notificationSyncs {
		if !initialSync.hasSynced() {
			return fmt.Errorf("notification source %s has not processed its initial events", initialSync.tracker.Name())
		}
	}
	return nil
}

func (*Runtime) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "datalayer", Name: "runtime"}
}

// StartCrossReplicaSync starts the configured cross-replica syncer, when it
// implements CrossReplicaStarter, and the shared cross-replica publishing loop.
func (r *Runtime) StartCrossReplicaSync(ctx context.Context) error {
	syncer := r.crossReplicaSyncer
	if syncer == nil && r.crossReplicaPub != nil {
		syncer = r.crossReplicaPub.syncer
	}
	if starter, ok := syncer.(fwkdl.CrossReplicaStarter); ok {
		if err := starter.Start(ctx); err != nil {
			return fmt.Errorf("failed to start cross-replica syncer: %w", err)
		}
	}
	if r.crossReplicaPub != nil {
		r.crossReplicaPub.start(ctx)
	}
	return nil
}

// endpointClaim reserves an endpoint ID from NewEndpoint through ReleaseEndpoint
// EventDelete dispatch when no importing cross-replica publisher barrier is active.
// Non-zero fields guarantee distinct pointer addresses for CompareAndSwap and
// CompareAndDelete, and let ReleaseEndpoint match ownership without comparing
// arbitrary Endpoint interface implementations.
type endpointClaim struct {
	ep    *fwkdl.ModelServer
	attrs *fwkdl.Attributes
}

func (c *endpointClaim) matches(ep fwkdl.Endpoint) bool {
	if c == nil || c.ep == nil || ep == nil {
		return false
	}
	if ms, ok := ep.(*fwkdl.ModelServer); ok {
		return ms == c.ep
	}
	attrs, ok := ep.GetAttributes().(*fwkdl.Attributes)
	return ok && attrs != nil && attrs == c.attrs
}

func (r *Runtime) usesImporterDrain() bool {
	return r.crossReplicaPub != nil && r.crossReplicaPub.importing()
}

// claimEndpointForRelease keeps key reserved through EventDelete dispatch and
// returns a deferred release callback and whether teardown may proceed. When an
// importing cross-replica publisher barrier is active and no claim exists, it
// returns (nil, true) so the publisher drain wait handles ordering. Claims
// matching ep swap to a teardown token without a gap; synthetic endpoints
// without a prior claim install a teardown token only when absent. Mismatched,
// duplicate, or lost-CAS releases return (nil, false) so the caller leaves the
// active owner untouched.
func (r *Runtime) claimEndpointForRelease(key fwkdl.ID, ep fwkdl.Endpoint) (func(), bool) {
	teardown := &endpointClaim{}
	var existing any
	var loaded bool
	if r.usesImporterDrain() {
		existing, loaded = r.endpointClaims.Load(key)
		if !loaded {
			return nil, true
		}
	} else {
		existing, loaded = r.endpointClaims.LoadOrStore(key, teardown)
		if !loaded {
			return func() {
				r.endpointClaims.CompareAndDelete(key, teardown)
			}, true
		}
	}
	claim, _ := existing.(*endpointClaim)
	if claim.matches(ep) && r.endpointClaims.CompareAndSwap(key, existing, teardown) {
		return func() {
			r.endpointClaims.CompareAndDelete(key, teardown)
		}, true
	}
	return nil, false
}

// NewEndpoint sets up data polling on the provided endpoint.
func (r *Runtime) NewEndpoint(ctx context.Context, endpointMetadata *fwkdl.EndpointMetadata) fwkdl.Endpoint {
	key := endpointMetadata.GetID()
	logger, _ := logr.FromContext(ctx)
	logger = logger.WithValues("endpoint", key)

	endpoint := fwkdl.NewEndpoint(endpointMetadata, nil)
	committed := false
	if !r.usesImporterDrain() {
		attrs, _ := endpoint.GetAttributes().(*fwkdl.Attributes)
		claim := &endpointClaim{ep: endpoint, attrs: attrs}
		if _, loaded := r.endpointClaims.LoadOrStore(key, claim); loaded {
			logger.V(logging.VERBOSE).Info("endpoint registration already active or releasing")
			return nil
		}
		defer func() {
			if !committed {
				r.endpointClaims.CompareAndDelete(key, claim)
			}
		}()
	}

	registered := r.dispatchers.Dispatchers()
	dispatchers, ticker := r.alignDispatchers(endpoint, registered)
	if len(dispatchers) == 0 {
		dispatchers = make([]fwkdl.PollingDispatcher, 0, len(registered))
		for _, d := range registered {
			if id, ok := d.(*intervalDispatcher); ok {
				d = newIntervalDispatcher(id.PollingDispatcher, id.period)
			}
			dispatchers = append(dispatchers, d)
		}
	}
	// The collector is registered before the cross-replica publisher: a
	// ReleaseEndpoint of the same endpoint holds the collector until it has
	// deleted the registration, so an overlapping NewEndpoint is rejected here
	// and never re-registers the endpoint with the publisher mid-release.
	var collector *Collector
	if len(dispatchers) > 0 {
		collector = NewCollector()
		if !r.collectors.Register(key, collector) {
			logger.V(logging.DEFAULT).Info("collector already running for endpoint", "endpoint", key)
			return nil
		}
		if ticker == nil {
			ticker = NewTimeTicker(r.pollingInterval)
		}
		if err := collector.Start(ctx, ticker, endpoint, dispatchers); err != nil {
			logger.Error(err, "failed to start collector for endpoint", "endpoint", key)
			r.collectors.Remove(key)
			return nil
		}
	}
	if r.crossReplicaPub != nil && !r.crossReplicaPub.registerEndpoint(key) {
		logger.V(logging.DEFAULT).Info("endpoint already registered for cross-replica publishing", "endpoint", key)
		if collector != nil {
			r.collectors.Remove(key)
			collector.Stop()
		}
		return nil
	}
	if len(dispatchers) == 0 {
		logger.Info("No polling sources configured, creating endpoint without collector")
	}

	r.dispatchEndpointEvent(ctx, logger, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: endpoint})
	committed = true

	return endpoint
}

// ReleaseEndpoint terminates polling for data on the given endpoint.
func (r *Runtime) ReleaseEndpoint(ep fwkdl.Endpoint) {
	key := ep.GetMetadata().GetID()
	releaseClaim, ok := r.claimEndpointForRelease(key, ep)
	if !ok {
		r.logger.V(logging.VERBOSE).Info("skipping endpoint release owned by another registration or teardown", "endpoint", key)
		return
	}
	if releaseClaim != nil {
		defer releaseClaim()
	}
	if r.crossReplicaPub != nil {
		gen := r.crossReplicaPub.beginDelete(r.logger, key)
		// Deferred so a panic below cannot leave key draining, which would
		// block every later registration of the same key.
		defer r.crossReplicaPub.finishDelete(key, gen)
		_, err := r.crossReplicaPub.delete(context.Background(), key)
		if err != nil {
			r.logger.Error(err, "failed to delete cross-replica state", "endpoint", key)
		}
	}
	if collector, ok := r.collectors.Remove(key); ok {
		collector.Stop()
	}
	r.dispatchEndpointEvent(context.Background(), r.logger, fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: ep})
}

// UpdateEndpoint dispatches an add/update lifecycle event for an existing endpoint.
func (r *Runtime) UpdateEndpoint(ctx context.Context, ep fwkdl.Endpoint) {
	logger, _ := logr.FromContext(ctx)
	logger = logger.WithValues("endpoint", ep.GetMetadata().GetID())
	r.dispatchEndpointEvent(ctx, logger, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep})
}

// runRecoveredExtractor invokes one extractor under panic recovery, mirroring
// the http source's runExtractor: a panic is converted into an error carrying
// the stack in the log, so the caller's existing failure handling (counting,
// logging, and on the notification path retry via the reconciler) applies
// uniformly. Notification events are one-shot, so unlike the polling path a
// swallowed panic would permanently lose the event; returning the wrapped
// error keeps panics retryable exactly like ordinary extract failures.
func runRecoveredExtractor(logger logr.Logger, sourceType, extractorType string, extract func() error) (err error) {
	defer func() {
		if r := recover(); r != nil {
			logger.Error(fmt.Errorf("%v", r), "extractor panicked",
				"source", sourceType, "extractor", extractorType, "stack", string(debug.Stack()))
			err = fmt.Errorf("extractor panicked: %v", r)
		}
	}()
	return extract()
}

// dispatchEndpointEvent routes an endpoint lifecycle event to all registered
// EndpointSources and their extractors.
func (r *Runtime) dispatchEndpointEvent(ctx context.Context, logger logr.Logger, event fwkdl.EndpointEvent) {
	if r.endpoint.IsEmpty() {
		return
	}
	r.endpoint.Range(func(srcName string, src fwkdl.EndpointSource) bool {
		processed, err := src.NotifyEndpoint(ctx, event)
		if err != nil {
			logger.Error(err, "endpoint source failed to process event", "source", srcName)
			return true
		}
		if processed == nil {
			return true
		}

		exts, ok := r.extractors.Get(srcName)
		if !ok {
			return true
		}
		for _, ext := range exts {
			if epExt, ok := ext.(fwkdl.EndpointExtractor); ok {
				if err := runRecoveredExtractor(logger, src.TypedName().Type, ext.TypedName().Type, func() error {
					return epExt.Extract(ctx, *processed)
				}); err != nil {
					metrics.RecordDataLayerExtractError(src.TypedName().Type, ext.TypedName().Type)
					logger.Error(err, "endpoint extractor failed", "extractor", ext.TypedName())
				}
				if r.crossReplicaPub != nil {
					r.crossReplicaPub.handleEndpointEvent(ctx, *processed, ext)
				}
			}
		}
		return true
	})
}

// validateSourceExtractors enforces config-time invariants on the extractors
// declared for a source: duplicate Type detection, disallowed-type rejection,
// and variant-specific contracts (NotificationExtractor + GVK match for
// NotificationSources; EndpointExtractor for EndpointSources). Compile-time
// Extractor[T] dispatch replaces the prior reflect-based input/output checks.
//
// src is plugin.Plugin to accommodate PollingDispatcher (not a DataSource);
// dispatcher.AppendExtractor enforces its own typed contract.
func (r *Runtime) validateSourceExtractors(src fwkplugin.Plugin, extractors []fwkplugin.Plugin) error {
	seenTypes := make(map[string]struct{}, len(extractors))
	for _, ext := range extractors {
		extType := ext.TypedName().Type
		if _, dup := seenTypes[extType]; dup {
			return fmt.Errorf("%w: source=%s, extractor type=%s",
				ErrDuplicateExtractorType, src.TypedName().String(), extType)
		}
		seenTypes[extType] = struct{}{}
	}

	for _, ext := range extractors {
		if notifySrc, ok := src.(fwkdl.NotificationSource); ok {
			notifyExt, ok := ext.(fwkdl.NotificationExtractor)
			if !ok {
				return fmt.Errorf("notification source %s requires a NotificationExtractor; extractor %s does not implement it",
					src.TypedName(), ext.TypedName())
			}
			if notifySrc.GVK().String() != notifyExt.GVK().String() {
				return fmt.Errorf("extractor %s GVK %s does not match source %s GVK %s",
					ext.TypedName(), notifyExt.GVK(), src.TypedName(), notifySrc.GVK())
			}
		}
		if _, ok := src.(fwkdl.EndpointSource); ok {
			if _, ok := ext.(fwkdl.EndpointExtractor); !ok {
				return fmt.Errorf("endpoint source %s requires an EndpointExtractor; extractor %s does not implement it",
					src.TypedName(), ext.TypedName())
			}
		}
	}
	return nil
}

// gvk enforces per-Configure-call GVK uniqueness for NotificationSources.
type gvk struct {
	seen map[string]string // gvk -> registered source name
}

func newGvk() *gvk {
	return &gvk{seen: make(map[string]string)}
}

// Check rejects src if its GVK has already been seen by this tracker.
func (g *gvk) Check(src fwkdl.NotificationSource) error {
	key := src.GVK().String()
	if existing, ok := g.seen[key]; ok {
		return fmt.Errorf("duplicate notification source GVK %s: already used by source %s, cannot add %s",
			key, existing, src.TypedName().String())
	}
	g.seen[key] = src.TypedName().Name
	return nil
}

// findUnique returns the single matching source across hits.
// Returns ErrSourceTypeCollision if more than one hit is present.
func findUnique(sourceType string, hits ...sourceHit) (sourceHit, error) {
	var matched sourceHit
	for _, h := range hits {
		if h.src == nil {
			continue
		}
		if matched.src != nil {
			return sourceHit{}, fmt.Errorf("%w: %q in %s (%s) and %s (%s)",
				ErrSourceTypeCollision, sourceType,
				matched.variant, matched.name,
				h.variant, h.name)
		}
		matched = h
	}
	return matched, nil
}

var _ EndpointFactory = (*Runtime)(nil)
var _ fwkdl.Registrar = (*Runtime)(nil)
var _ fwkplugin.ReadinessChecker = (*Runtime)(nil)
