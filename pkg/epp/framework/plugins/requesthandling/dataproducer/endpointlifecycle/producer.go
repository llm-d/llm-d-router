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

// Package endpointlifecycle tracks endpoint lifecycle state and publishes
// snapshots through a DynamicAttribute.
package endpointlifecycle

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net"
	"slices"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	"github.com/llm-d/llm-d-router/pkg/common/routing"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrlifecycle "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/lifecycle"
	sourcenotifications "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/notifications"
	lifecycleconstants "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/endpointlifecycle/constants"
)

const (
	defaultMinCompletions int64 = 8
	defaultMaxJoining           = 60 * time.Second
	requestStateKey             = fwkplugin.StateKey("lifecycle")
)

// Config configures the endpoint lifecycle producer.
type Config struct {
	// MinCompletionsToActivate promotes joining endpoints to active once reached (default 8).
	MinCompletionsToActivate int64 `json:"minCompletionsToActivate,omitempty"`
	// MaxJoiningDuration caps time spent in joining starting at first admission
	// using monotonic now.Add (default 60s). Zero-admission endpoints stay joining.
	MaxJoiningDuration *metav1.Duration `json:"maxJoiningDuration,omitempty"`
	// SyncCrossReplicaState enables optional cross-replica aggregation when a syncer
	// is configured (default true).
	SyncCrossReplicaState *bool `json:"syncCrossReplicaState,omitempty"`
}

type resolvedConfig struct {
	minCompletionsToActivate int64
	maxJoiningDuration       time.Duration
	syncCrossReplicaState    bool
}

const (
	rankUnknown           = 0
	rankInitialSyncActive = 1
	rankJoining           = 2
	rankConfirmedActive   = 3
	rankDraining          = 4
	rankGone              = 5
)

func lifecycleRank(lc *attrlifecycle.EndpointLifecycle) int {
	if lc == nil {
		return rankUnknown
	}
	switch lc.State {
	case attrlifecycle.StateActive:
		if lc.IsInitialSync() {
			return rankInitialSyncActive
		}
		return rankConfirmedActive
	case attrlifecycle.StateJoining:
		return rankJoining
	case attrlifecycle.StateDraining:
		return rankDraining
	case attrlifecycle.StateGone:
		return rankGone
	default:
		return rankUnknown
	}
}

var (
	_ fwkplugin.ProducerPlugin          = (*Producer)(nil)
	_ fwkdl.Registrant                  = (*Producer)(nil)
	_ fwkdl.EndpointExtractor           = (*Producer)(nil)
	_ fwkrh.DataProducer                = (*Producer)(nil)
	_ fwkrh.PreRequest                  = (*Producer)(nil)
	_ fwkrh.ResponseBodyProcessor       = (*Producer)(nil)
	_ fwkrh.ResponseBodyEndOfStreamOnly = (*Producer)(nil)
	_ fwkrh.RequestAbandoned            = (*Producer)(nil)
	_ fwkplugin.StateDumper             = (*Producer)(nil)
	_ fwkdl.CrossReplicaContributor     = (*Producer)(nil)
)

// Producer tracks endpoint lifecycle state for a single EPP replica. All
// exported methods are safe for concurrent use.
//
// Endpoints delivered before the configured EndpointDiscovery Ready channel
// closes start in active (initial_sync); endpoints delivered after initial sync
// (or when no EndpointDiscovery plugin is registered on the handle) start in
// joining (discovered). Joining deadlines start at first admission and evaluate
// lazily on attribute read and end of stream, so the producer spawns no
// lifecycle timer goroutines. Per-request eviction uses fwkplugin.PluginState,
// whose cleanup goroutine exits when handle.Context() is canceled.
//
// mu guards endpoints, nextGen, discovery state, and mutable endpointState
// fields except inFlight, which is atomic so PluginState eviction never
// acquires mu. EventDelete checks Endpoint pointer identity before removing
// state. PreRequest checks an internal generation marker carried on the
// scheduled endpoint snapshot (or endpoint/metadata pointer identity when
// attributes are absent) so stale scheduling results do not charge a
// replacement generation.
//
// CrossReplicaState.Aggregate is pure: it does not mutate local state, gauges,
// or DumpState output.
type Producer struct {
	typedName                fwkplugin.TypedName
	handle                   fwkplugin.Handle
	dk                       fwkplugin.DataKey
	attrSlot                 *fwkdl.Slot[*fwkdl.DynamicAttribute]
	genKey                   fwkplugin.DataKey
	genSlot                  *fwkdl.Slot[*endpointGeneration]
	minCompletionsToActivate int64
	maxJoiningDuration       time.Duration
	syncCrossReplicaState    bool
	metrics                  *lifecycleMetrics
	now                      func() time.Time
	pluginState              *fwkplugin.PluginState

	mu                sync.RWMutex
	discoveryResolved bool
	initialSyncDone   bool
	discoveryReady    []<-chan struct{}
	endpoints         map[string]*endpointState
	nextGen           uint64
}

type endpointGeneration struct {
	producer   *Producer
	generation uint64
}

func (g *endpointGeneration) Clone() fwkdl.Cloneable {
	if g == nil {
		return nil
	}
	cp := *g
	return &cp
}

type endpointState struct {
	id              string
	endpoint        fwkdl.Endpoint
	generation      uint64
	hasGenMarker    bool
	state           attrlifecycle.State
	initialSync     bool
	enteredAt       time.Time
	joiningDeadline time.Time
	admissions      int64
	completions     int64
	inFlight        atomic.Int64
}

// lifecycleRequestEntry releases inFlight at most once across ResponseBody,
// RequestAbandoned, and PluginState eviction.
type lifecycleRequestEntry struct {
	released  atomic.Bool
	single    [1]*endpointState
	endpoints []*endpointState
}

var _ fwkplugin.EvictableStateData = (*lifecycleRequestEntry)(nil)

func (e *lifecycleRequestEntry) Clone() fwkplugin.StateData {
	if e == nil {
		return nil
	}
	cp := &lifecycleRequestEntry{
		endpoints: slices.Clone(e.endpoints),
	}
	cp.released.Store(e.released.Load())
	return cp
}

func (e *lifecycleRequestEntry) release() bool {
	if !e.released.CompareAndSwap(false, true) {
		return false
	}
	for _, ep := range e.endpoints {
		for {
			cur := ep.inFlight.Load()
			if cur <= 0 || ep.inFlight.CompareAndSwap(cur, cur-1) {
				break
			}
		}
	}
	return true
}

func (e *lifecycleRequestEntry) OnEvicted(_ string, _ fwkplugin.StateKey) {
	e.release()
}

// Factory validates parameters and constructs a Producer.
func Factory(name string, rawParameters *json.Decoder, handle fwkplugin.Handle) (fwkplugin.Plugin, error) {
	if handle == nil {
		return nil, errors.New("plugin handle is required")
	}
	if name == "" {
		name = lifecycleconstants.EndpointLifecycleProducerType
	}
	cfg := Config{MinCompletionsToActivate: defaultMinCompletions}
	if rawParameters != nil {
		rawParameters.DisallowUnknownFields()
		if err := rawParameters.Decode(&cfg); err != nil {
			return nil, fmt.Errorf("decode %s parameters: %w", lifecycleconstants.EndpointLifecycleProducerType, err)
		}
	}
	resolved, err := resolveConfig(cfg)
	if err != nil {
		return nil, fmt.Errorf("invalid %s parameters: %w", lifecycleconstants.EndpointLifecycleProducerType, err)
	}
	var metrics *lifecycleMetrics
	if rec := handle.Metrics(); rec != nil {
		metrics, err = newLifecycleMetrics(rec, name)
		if err != nil {
			return nil, err
		}
	}
	return newProducer(handle.Context(), handle, name, resolved, time.Now, metrics), nil
}

func resolveConfig(cfg Config) (resolvedConfig, error) {
	if cfg.MinCompletionsToActivate <= 0 {
		return resolvedConfig{}, fmt.Errorf("minCompletionsToActivate must be positive, got %d", cfg.MinCompletionsToActivate)
	}
	maxJoining := defaultMaxJoining
	if cfg.MaxJoiningDuration != nil {
		if cfg.MaxJoiningDuration.Duration <= 0 {
			return resolvedConfig{}, fmt.Errorf("maxJoiningDuration must be positive, got %s", cfg.MaxJoiningDuration.Duration)
		}
		maxJoining = cfg.MaxJoiningDuration.Duration
	}
	syncEnabled := true
	if cfg.SyncCrossReplicaState != nil {
		syncEnabled = *cfg.SyncCrossReplicaState
	}
	return resolvedConfig{
		minCompletionsToActivate: cfg.MinCompletionsToActivate,
		maxJoiningDuration:       maxJoining,
		syncCrossReplicaState:    syncEnabled,
	}, nil
}

func newProducer(
	ctx context.Context,
	handle fwkplugin.Handle,
	name string,
	cfg resolvedConfig,
	now func() time.Time,
	metrics *lifecycleMetrics,
) *Producer {
	if name == "" {
		name = lifecycleconstants.EndpointLifecycleProducerType
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if now == nil {
		now = time.Now
	}
	dk := attrlifecycle.EndpointLifecycleDataKey.WithNonEmptyProducerName(name)
	genKey := fwkplugin.NewDataKey("endpoint-lifecycle.generation", name)
	return &Producer{
		typedName: fwkplugin.TypedName{
			Type: lifecycleconstants.EndpointLifecycleProducerType,
			Name: name,
		},
		handle:                   handle,
		dk:                       dk,
		attrSlot:                 fwkdl.NewSlot[*fwkdl.DynamicAttribute](dk),
		genKey:                   genKey,
		genSlot:                  fwkdl.NewSlot[*endpointGeneration](genKey),
		minCompletionsToActivate: cfg.minCompletionsToActivate,
		maxJoiningDuration:       cfg.maxJoiningDuration,
		syncCrossReplicaState:    cfg.syncCrossReplicaState,
		metrics:                  metrics,
		now:                      now,
		pluginState:              fwkplugin.NewPluginState(ctx),
		endpoints:                make(map[string]*endpointState),
	}
}

func (p *Producer) TypedName() fwkplugin.TypedName {
	return p.typedName
}

func (p *Producer) Produces() map[fwkplugin.DataKey]any {
	return map[fwkplugin.DataKey]any{
		p.dk: attrlifecycle.EndpointLifecycle{},
	}
}

func collectDiscoveryReady(handle fwkplugin.Handle) []<-chan struct{} {
	if handle == nil {
		return nil
	}
	var ready []<-chan struct{}
	for _, plugin := range handle.GetAllPlugins() {
		disc, ok := plugin.(fwkdl.EndpointDiscovery)
		if !ok {
			continue
		}
		if ch := disc.Ready(); ch != nil {
			ready = append(ready, ch)
		}
	}
	return ready
}

func (p *Producer) inInitialDiscoverySnapshotLocked() bool {
	if p.initialSyncDone {
		return false
	}
	if !p.discoveryResolved {
		p.discoveryReady = collectDiscoveryReady(p.handle)
		p.discoveryResolved = true
	}
	if len(p.discoveryReady) == 0 {
		p.initialSyncDone = true
		return false
	}
	for _, ch := range p.discoveryReady {
		select {
		case <-ch:
			p.initialSyncDone = true
			p.discoveryReady = nil
			return false
		default:
		}
	}
	return true
}

func (p *Producer) RegisterDependencies(r fwkdl.Registrar) error {
	src := sourcenotifications.EndpointNotificationSourceType
	err := r.Register(fwkdl.PendingRegistration{
		Owner:         p.typedName,
		SourceType:    src,
		Extractor:     p,
		DefaultSource: sourcenotifications.NewEndpointDataSource(src, src),
	})
	if err == nil {
		if ready := collectDiscoveryReady(p.handle); len(ready) > 0 {
			p.mu.Lock()
			p.discoveryReady = ready
			p.discoveryResolved = true
			p.mu.Unlock()
		}
	}
	return err
}

// Extract updates endpoint lifecycle state from endpoint notifications. Each
// fwkdl.Endpoint object represents a single incarnation (matching
// datastore.NewDatastore), so delayed EventAddOrUpdate notifications carrying a
// retired endpoint object already stamped by this producer are ignored.
func (p *Producer) Extract(_ context.Context, event fwkdl.EndpointEvent) error {
	if event.Endpoint == nil || event.Endpoint.GetMetadata() == nil {
		return nil
	}
	id := event.Endpoint.GetMetadata().ID.String()
	switch event.Type {
	case fwkdl.EventAddOrUpdate:
		p.mu.Lock()
		entry := p.endpoints[id]
		created := entry == nil || entry.endpoint != event.Endpoint
		var attrs fwkdl.AttributeMap
		if created {
			attrs = event.Endpoint.GetAttributes()
			if existingGen, ok := peekGeneration(attrs, p.genKey); ok && existingGen.producer == p {
				p.mu.Unlock()
				return nil
			}
			now := p.now()
			if entry != nil {
				p.setStateLocked(entry, attrlifecycle.StateGone, now, reasonReplaced)
			}
			p.nextGen++
			initial := attrlifecycle.StateJoining
			reason := reasonDiscovered
			if p.inInitialDiscoverySnapshotLocked() {
				initial = attrlifecycle.StateActive
				reason = reasonInitialSync
			}
			entry = &endpointState{
				id:           id,
				endpoint:     event.Endpoint,
				generation:   p.nextGen,
				hasGenMarker: attrs != nil,
			}
			p.endpoints[id] = entry
			p.setStateLocked(entry, initial, now, reason)
			// Write the generation marker before releasing mu so PreRequest
			// never observes hasGenMarker without the matching attribute.
			if attrs != nil {
				p.genSlot.Put(attrs, &endpointGeneration{
					producer:   p,
					generation: entry.generation,
				})
			}
		}
		p.mu.Unlock()
		// Install DynamicAttribute only on creation so in-place metadata
		// updates do not overwrite a CrossReplicaSyncer wrapper at p.dk.
		if created && attrs != nil {
			p.attrSlot.Put(attrs, &fwkdl.DynamicAttribute{
				Get: func() fwkdl.Cloneable { return p.readEntry(entry) },
			})
		}
	case fwkdl.EventDelete:
		p.mu.Lock()
		if existing := p.endpoints[id]; existing != nil && existing.endpoint == event.Endpoint {
			p.setStateLocked(existing, attrlifecycle.StateGone, p.now(), reasonDeleted)
			delete(p.endpoints, id)
		}
		p.mu.Unlock()
	}
	return nil
}

func (p *Producer) setStateLocked(entry *endpointState, to attrlifecycle.State, now time.Time, reason string) {
	from := entry.state
	fromLabel := string(from)
	if from == "" {
		fromLabel = stateNew
	}
	entry.state = to
	entry.initialSync = to == attrlifecycle.StateActive && reason == reasonInitialSync
	entry.enteredAt = now
	if p.metrics == nil {
		return
	}
	if from != "" && from != attrlifecycle.StateGone {
		p.metrics.count.WithLabelValues(p.typedName.Name, fromLabel).Dec()
	}
	if to != attrlifecycle.StateGone {
		p.metrics.count.WithLabelValues(p.typedName.Name, string(to)).Inc()
	}
	p.metrics.transitions.WithLabelValues(p.typedName.Name, fromLabel, string(to), reason).Inc()
}

func snapshotLocked(e *endpointState) attrlifecycle.EndpointLifecycle {
	snap := attrlifecycle.EndpointLifecycle{
		State:       e.state,
		EnteredAt:   e.enteredAt,
		Admissions:  e.admissions,
		Completions: e.completions,
		InFlight:    e.inFlight.Load(),
	}
	if e.initialSync && e.state == attrlifecycle.StateActive {
		return snap.WithInitialSync()
	}
	return snap
}

func (p *Producer) readEntry(entry *endpointState) *attrlifecycle.EndpointLifecycle {
	p.mu.RLock()
	if entry.state == attrlifecycle.StateJoining && !entry.joiningDeadline.IsZero() {
		now := p.now()
		if !now.Before(entry.joiningDeadline) {
			p.mu.RUnlock()
			p.mu.Lock()
			if entry.state == attrlifecycle.StateJoining && !entry.joiningDeadline.IsZero() && p.endpoints[entry.id] == entry {
				p.setStateLocked(entry, attrlifecycle.StateActive, now, reasonJoiningTimeout)
			}
			snap := snapshotLocked(entry)
			p.mu.Unlock()
			return &snap
		}
	}
	snap := snapshotLocked(entry)
	p.mu.RUnlock()
	return &snap
}

// Produce is a no-op; implementing DataProducer enables auto-wiring and
// RequestAbandoned dispatch.
func (p *Producer) Produce(context.Context, *fwksched.InferenceRequest, []fwksched.Endpoint) error {
	return nil
}

func isSingleTargetProfile(result *fwksched.SchedulingResult, profileName string) bool {
	if profileName == result.PrimaryProfileName {
		return true
	}
	if result.PrefillProfileName != "" {
		return profileName == result.PrefillProfileName
	}
	return profileName == fwksched.DefaultPrefillProfile
}

func selectedTargetsForProfile(
	request *fwksched.InferenceRequest,
	result *fwksched.SchedulingResult,
	profileName string,
	pr *fwksched.ProfileRunResult,
	secondaryCount int,
) []fwksched.Endpoint {
	if pr == nil || len(pr.TargetEndpoints) == 0 {
		return nil
	}
	if len(pr.TargetEndpoints) == 1 || isSingleTargetProfile(result, profileName) {
		return pr.TargetEndpoints[:1]
	}
	var header string
	if request != nil && request.Headers != nil {
		header = strings.TrimSpace(request.Headers[routing.EncoderEndpointsHeader])
	}
	if header != "" {
		var selected []fwksched.Endpoint
		for _, target := range pr.TargetEndpoints[1:] {
			if target == nil || target.GetMetadata() == nil {
				continue
			}
			md := target.GetMetadata()
			if hostPortInHeader(header, md.Address, md.Port) {
				if selected == nil {
					selected = make([]fwksched.Endpoint, 1, len(pr.TargetEndpoints))
					selected[0] = pr.TargetEndpoints[0]
				}
				selected = append(selected, target)
			}
		}
		if selected == nil {
			return pr.TargetEndpoints[:1]
		}
		return selected
	}
	if secondaryCount == 1 || profileName == "encode" {
		return pr.TargetEndpoints
	}
	return pr.TargetEndpoints[:1]
}

func hostPortInHeader(header, addr, port string) bool {
	want := net.JoinHostPort(addr, port)
	for item := range strings.SplitSeq(header, ",") {
		if strings.TrimSpace(item) == want {
			return true
		}
	}
	return false
}

func peekGeneration(attrs fwkdl.AttributeMap, key fwkplugin.DataKey) (*endpointGeneration, bool) {
	if attrs == nil {
		return nil, false
	}
	type peeker interface {
		Peek(fwkplugin.DataKey) (fwkdl.Cloneable, bool)
	}
	var (
		raw fwkdl.Cloneable
		ok  bool
	)
	if pk, canPeek := attrs.(peeker); canPeek {
		raw, ok = pk.Peek(key)
	} else {
		raw, ok = attrs.Get(key)
	}
	if !ok {
		return nil, false
	}
	gen, ok := raw.(*endpointGeneration)
	return gen, ok && gen != nil
}

func (p *Producer) PreRequest(ctx context.Context, request *fwksched.InferenceRequest, result *fwksched.SchedulingResult) error {
	if request == nil || request.RequestID == "" || result == nil || len(result.ProfileResults) == 0 || p.pluginState == nil {
		return nil
	}
	secondaryCount := 0
	if len(result.ProfileResults) > 1 {
		for profileName, pr := range result.ProfileResults {
			if pr != nil && len(pr.TargetEndpoints) > 0 && !isSingleTargetProfile(result, profileName) {
				secondaryCount++
			}
		}
	}
	var seenBuf [4]string
	seen := seenBuf[:0]
	var entry *lifecycleRequestEntry
	p.mu.Lock()
	for profileName, pr := range result.ProfileResults {
		for _, target := range selectedTargetsForProfile(request, result, profileName, pr, secondaryCount) {
			if target == nil || target.GetMetadata() == nil {
				continue
			}
			id := target.GetMetadata().ID.String()
			if slices.Contains(seen, id) {
				continue
			}
			ep := p.endpoints[id]
			if ep == nil {
				continue
			}
			gen, hasGen := peekGeneration(target, p.genKey)
			switch {
			case hasGen:
				if gen.producer != p || gen.generation != ep.generation {
					continue
				}
			case ep.hasGenMarker:
				continue
			case target.GetMetadata() != ep.endpoint.GetMetadata() && any(target) != any(ep.endpoint):
				continue
			}
			seen = append(seen, id)
			ep.admissions++
			if ep.state == attrlifecycle.StateJoining && ep.joiningDeadline.IsZero() {
				ep.joiningDeadline = p.now().Add(p.maxJoiningDuration)
			}
			ep.inFlight.Add(1)
			if entry == nil {
				entry = &lifecycleRequestEntry{}
				entry.endpoints = entry.single[:0]
			}
			entry.endpoints = append(entry.endpoints, ep)
		}
	}
	p.mu.Unlock()
	if entry == nil {
		return nil
	}
	p.pluginState.DeleteKey(request.RequestID, requestStateKey)
	p.pluginState.Write(request.RequestID, requestStateKey, entry)
	p.pluginState.BindLiveness(ctx, request.RequestID)
	return nil
}

func (p *Producer) ResponseBodyEndOfStreamOnly() bool {
	return true
}

func (p *Producer) ResponseBody(_ context.Context, request *fwksched.InferenceRequest, resp *fwkrh.Response, _ *fwkdl.EndpointMetadata) {
	if request == nil || resp == nil || !resp.EndOfStream || request.RequestID == "" || p.pluginState == nil {
		return
	}
	entry, err := fwkplugin.ReadPluginStateKey[*lifecycleRequestEntry](p.pluginState, request.RequestID, requestStateKey)
	if err != nil || entry == nil {
		p.pluginState.Delete(request.RequestID)
		return
	}
	claimed := entry.release()
	p.pluginState.Delete(request.RequestID)
	if !claimed {
		return
	}
	completed := resp.TerminationCause == fwkrh.TerminationCauseNatural && !resp.IsErrorResponse()
	now := p.now()
	p.mu.Lock()
	for _, ep := range entry.endpoints {
		if p.endpoints[ep.id] != ep {
			continue
		}
		if completed {
			ep.completions++
		}
		if ep.state == attrlifecycle.StateActive && ep.initialSync && ep.completions >= p.minCompletionsToActivate {
			ep.initialSync = false
		}
		if ep.state == attrlifecycle.StateJoining {
			if ep.completions >= p.minCompletionsToActivate {
				p.setStateLocked(ep, attrlifecycle.StateActive, now, reasonCompletions)
			} else if !ep.joiningDeadline.IsZero() && !now.Before(ep.joiningDeadline) {
				p.setStateLocked(ep, attrlifecycle.StateActive, now, reasonJoiningTimeout)
			}
		}
	}
	p.mu.Unlock()
}

func (p *Producer) RequestAbandoned(_ context.Context, request *fwksched.InferenceRequest) {
	if request != nil && request.RequestID != "" && p.pluginState != nil {
		p.pluginState.Delete(request.RequestID)
	}
}

type endpointDebugState struct {
	Endpoint string `json:"endpoint"`
	attrlifecycle.EndpointLifecycle
}

// DumpState returns local-replica endpoint lifecycle snapshots sorted by
// endpoint ID and capped at fwkplugin.MaxDebugDumpEndpoints.
func (p *Producer) DumpState() (json.RawMessage, error) {
	p.mu.RLock()
	eps := make([]*endpointState, 0, len(p.endpoints))
	for _, ep := range p.endpoints {
		eps = append(eps, ep)
	}
	p.mu.RUnlock()
	sort.Slice(eps, func(i, j int) bool { return eps[i].id < eps[j].id })
	total := len(eps)
	truncated := total > fwkplugin.MaxDebugDumpEndpoints
	if truncated {
		eps = eps[:fwkplugin.MaxDebugDumpEndpoints]
	}
	out := make([]endpointDebugState, len(eps))
	for i, ep := range eps {
		out[i] = endpointDebugState{
			Endpoint:          ep.id,
			EndpointLifecycle: *p.readEntry(ep),
		}
	}
	return json.Marshal(struct {
		Endpoints      []endpointDebugState `json:"endpoints"`
		TotalEndpoints int                  `json:"totalEndpoints"`
		MaxEndpoints   int                  `json:"maxEndpoints"`
		Truncated      bool                 `json:"truncated"`
	}{
		Endpoints:      out,
		TotalEndpoints: total,
		MaxEndpoints:   fwkplugin.MaxDebugDumpEndpoints,
		Truncated:      truncated,
	})
}

// CrossReplicaState declares pure cross-replica aggregation with rank ordering
// unknown < initial_sync_active < joining < confirmed_active < draining < gone
// and non-negative saturating sums for Admissions/Completions/InFlight.
func (p *Producer) CrossReplicaState() fwkdl.CrossReplicaSpec {
	return fwkdl.CrossReplicaSpec{
		StateKey:     fwkdl.StateKey("endpoint-lifecycle:" + p.typedName.Name),
		AttributeKey: p.dk,
		SyncDisabled: !p.syncCrossReplicaState,
		Read: func(id string) fwkdl.Cloneable {
			p.mu.RLock()
			ep := p.endpoints[id]
			p.mu.RUnlock()
			if ep == nil {
				return &attrlifecycle.EndpointLifecycle{}
			}
			return p.readEntry(ep)
		},
		Aggregate: p.aggregateLifecycle,
	}
}

func addSaturated(a, b int64) int64 {
	if b <= 0 {
		return a
	}
	if a > math.MaxInt64-b {
		return math.MaxInt64
	}
	return a + b
}

func (p *Producer) aggregateLifecycle(values []any) any {
	var merged attrlifecycle.EndpointLifecycle
	bestRank := rankUnknown
	for _, v := range values {
		lc, ok := v.(*attrlifecycle.EndpointLifecycle)
		if !ok || lc == nil {
			continue
		}
		merged.Admissions = addSaturated(merged.Admissions, max(lc.Admissions, 0))
		merged.Completions = addSaturated(merged.Completions, max(lc.Completions, 0))
		merged.InFlight = addSaturated(merged.InFlight, max(lc.InFlight, 0))
		rank := lifecycleRank(lc)
		if rank > bestRank {
			bestRank = rank
			merged.State = lc.State
			merged.EnteredAt = lc.EnteredAt
		} else if rank == bestRank && rank > rankUnknown && !lc.EnteredAt.IsZero() && (merged.EnteredAt.IsZero() || lc.EnteredAt.Before(merged.EnteredAt)) {
			merged.EnteredAt = lc.EnteredAt
		}
	}
	// Clear EnteredAt on a synthesized promotion so recursive aggregation
	// remains associative across joining and natively active replicas.
	if bestRank == rankJoining && merged.Completions >= p.minCompletionsToActivate {
		bestRank = rankConfirmedActive
		merged.State = attrlifecycle.StateActive
		merged.EnteredAt = time.Time{}
	}
	if bestRank == rankInitialSyncActive {
		merged = merged.WithInitialSync()
	}
	return &merged
}
