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

package inflightload

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/prometheus/client_golang/prometheus"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	fwkplugins "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	srckvevents "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/kvevents"
	sourcenotifications "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/notifications"
	inflightloadconstants "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/inflightload/constants"
	tokenproducer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/requestheader/outlenbucket"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
)

const (
	InFlightLoadProducerType = inflightloadconstants.InFlightLoadProducerType
)

// Config controls optional behaviors of InFlightLoadProducer.
type Config struct {
	// AddEstimatedOutputTokens controls whether estimated output work is added to
	// the in-flight token counter. Defaults to false. For text requests the
	// per-request estimate comes from the output-length bucket published by the
	// outlen-bucket plugin; enable that plugin (ordered before this producer) so
	// requests are classified rather than all estimated as UNKNOWN. Image requests
	// use diffusion work instead.
	AddEstimatedOutputTokens bool `json:"addEstimatedOutputTokens"`
	// MaxEstimatedOutputTokens optionally caps the text output estimate added per
	// request when AddEstimatedOutputTokens is true, regardless of input length or
	// the client-requested output cap. Image diffusion work is not capped. Must be
	// non-negative. Unset means no cap.
	MaxEstimatedOutputTokens *int64 `json:"maxEstimatedOutputTokens,omitempty"`
	// PrefixMatchInfoProducerName selects which prefix-cache producer's
	// PrefixCacheMatchInfo to read for the cached-prefix discount. Empty defaults
	// to the approximate-prefix producer; set it to a precise-prefix-cache
	// producer's instance name to discount against precise cache state instead.
	PrefixMatchInfoProducerName string `json:"prefixMatchInfoProducerName,omitempty"`
	// SyncCrossReplicaState controls whether this producer's in-flight load is
	// synchronized across EPP replicas when a cross-replica syncer is configured.
	// Unset defaults to true; set false to keep the load local to this replica.
	SyncCrossReplicaState *bool `json:"syncCrossReplicaState,omitempty"`
	// KVEventsSourceRef names the kv-events-source covering the engines that
	// decode the requests. With it set, the producer stamps each request with
	// a session id the engines echo on their KV events and releases the
	// request's prefill load when the engine that decodes the request has
	// stored the prompt's last full block, or a block beyond the prompt when
	// the stamp is the request's own: the decode engine after pulling the
	// blocks in disaggregated serving, the computing engine otherwise. The
	// first response byte remains the fallback release.
	KVEventsSourceRef string `json:"kvEventsSourceRef,omitempty" pluginRef:""`
	// EngineLoadAttributeKey optionally names a core-metrics-extractor custom
	// scalar metric carrying engine-reported pending prompt token load. When
	// set and fresh within EngineLoadMaxAge, InFlightLoad.Tokens on eligible
	// endpoints is anchored to the gauge plus unreleased local dispatches
	// stamped after sample.ScrapeTime; otherwise it falls back to
	// router-tracked tokens. See README.md for role eligibility and
	// cross-replica semantics.
	EngineLoadAttributeKey string `json:"engineLoadAttributeKey,omitempty"`
	// EngineLoadMaxAge is the maximum sample age for EngineLoadAttributeKey
	// (e.g. "2s"). Defaults to 2s when EngineLoadAttributeKey is set.
	EngineLoadMaxAge *metav1.Duration `json:"engineLoadMaxAge,omitempty"`
	// KVGrowthMaxOutputTokens enables InFlightLoad.KVGrowthTokens. It is the
	// output length per sequence assumed for a request that sets no smaller
	// limit of its own. Must be non-negative. Unset or zero disables it.
	KVGrowthMaxOutputTokens int64 `json:"kvGrowthMaxOutputTokens,omitempty"`
	// TTFTPredictionMetrics, when set, records how the observed time to first
	// token of each streamed request compares with the TTFT predicted at
	// dispatch, and compares predicted vs engine-reported cached prefix tokens.
	// Unset (the default) records nothing and changes nothing.
	TTFTPredictionMetrics *TTFTPredictionMetricsConfig `json:"ttftPredictionMetrics,omitempty"`
}

func defaultConfig() Config {
	return Config{AddEstimatedOutputTokens: false}
}

// ConfigParser decodes the producer parameters over their defaults. The
// loader uses it to order the producer after the plugin kvEventsSourceRef
// names.
func ConfigParser(decoder *json.Decoder, _ fwkplugin.Handle) (any, error) {
	cfg := defaultConfig()
	if decoder != nil {
		if err := decoder.Decode(&cfg); err != nil {
			return nil, fmt.Errorf("failed to decode inflight-load-producer parameters: %w", err)
		}
	}
	return cfg, nil
}

func InFlightLoadProducerFactory(name string, decoder *json.Decoder, handle fwkplugin.Handle) (fwkplugin.Plugin, error) {
	if handle == nil {
		return nil, errors.New("handle is nil")
	}
	ctx := handle.Context()
	if ctx == nil {
		ctx = context.Background()
	}

	parsed, err := ConfigParser(decoder, handle)
	if err != nil {
		return nil, err
	}
	cfg := parsed.(Config)

	var source *srckvevents.Source
	var kvEventsEngineType string
	var kvEventsStampSessionID bool
	if cfg.KVEventsSourceRef != "" {
		if source, err = fwkplugin.PluginByType[*srckvevents.Source](handle, cfg.KVEventsSourceRef); err != nil {
			return nil, fmt.Errorf("inflight-load-producer kvEventsSourceRef: %w", err)
		}
		kvEventsEngineType = source.EngineType()
		kvEventsStampSessionID = source.StampSessionID()
	}

	if cfg.MaxEstimatedOutputTokens != nil && *cfg.MaxEstimatedOutputTokens < 0 {
		return nil, fmt.Errorf("maxEstimatedOutputTokens must be non-negative, got %v", *cfg.MaxEstimatedOutputTokens)
	}
	if cfg.KVGrowthMaxOutputTokens < 0 {
		return nil, fmt.Errorf("kvGrowthMaxOutputTokens must be non-negative, got %v", cfg.KVGrowthMaxOutputTokens)
	}
	var kvGrowth *kvGrowthTracker
	if cfg.KVGrowthMaxOutputTokens > 0 {
		kvGrowth = newKVGrowthTracker(cfg.KVGrowthMaxOutputTokens)
	}
	if err := cfg.TTFTPredictionMetrics.validate(); err != nil {
		return nil, err
	}

	if cfg.EngineLoadAttributeKey != "" {
		trimmed := strings.TrimSpace(cfg.EngineLoadAttributeKey)
		if trimmed == "" {
			return nil, errors.New("engineLoadAttributeKey must not be blank")
		}
		if trimmed != cfg.EngineLoadAttributeKey {
			return nil, fmt.Errorf("engineLoadAttributeKey %q must not contain leading or trailing whitespace", cfg.EngineLoadAttributeKey)
		}
		if attrmetrics.IsReservedAttributeKey(cfg.EngineLoadAttributeKey) {
			return nil, fmt.Errorf("engineLoadAttributeKey %q uses a prefix reserved for scalar sample keys", cfg.EngineLoadAttributeKey)
		}
	}

	var engineLoadMaxAge time.Duration
	if cfg.EngineLoadMaxAge != nil {
		if cfg.EngineLoadAttributeKey == "" {
			return nil, fmt.Errorf("engineLoadMaxAge (%s) requires engineLoadAttributeKey to be set", cfg.EngineLoadMaxAge.Duration)
		}
		if cfg.EngineLoadMaxAge.Duration <= 0 {
			return nil, fmt.Errorf("engineLoadMaxAge must be positive, got %s", cfg.EngineLoadMaxAge.Duration)
		}
		engineLoadMaxAge = cfg.EngineLoadMaxAge.Duration
	} else if cfg.EngineLoadAttributeKey != "" {
		engineLoadMaxAge = defaultEngineLoadMaxAge
	}

	syncCrossReplicaState := true
	if cfg.SyncCrossReplicaState != nil {
		syncCrossReplicaState = *cfg.SyncCrossReplicaState
	}

	if err := registerMetrics(handle.Metrics()); err != nil {
		return nil, err
	}

	var engineLedger *engineLoadTracker
	var syncDK fwkplugin.DataKey
	if cfg.EngineLoadAttributeKey != "" {
		engineLedger = newEngineLoadTracker()
		syncDK = fwkplugin.NewDataKey("InFlightLoadSynced", InFlightLoadProducerType).WithNonEmptyProducerName(name)
	}

	p := &InFlightLoadProducer{
		typedName:                 fwkplugin.TypedName{Type: InFlightLoadProducerType, Name: name},
		handle:                    handle,
		requestTracker:            newConcurrencyTracker(),
		tokenTracker:              newConcurrencyTracker(),
		reservationTracker:        newConcurrencyTracker(),
		reservationTokenTracker:   newConcurrencyTracker(),
		pendingTracker:            newConcurrencyTracker(),
		completionTracker:         newCompletionTracker(),
		tokenEstimator:            NewSimpleTokenEstimator(cfg.MaxEstimatedOutputTokens),
		addEstimatedOutputTokens:  cfg.AddEstimatedOutputTokens,
		dk:                        attrconcurrency.InFlightLoadDataKey.WithNonEmptyProducerName(name),
		syncDK:                    syncDK,
		syncStateKey:              datalayer.StateKey(inflightloadconstants.InFlightLoadStateKeyPrefix + name),
		prefixMatchInfoDK:         attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(cfg.PrefixMatchInfoProducerName),
		uncachedRequestTokensDk:   attrconcurrency.UncachedRequestTokensDataKey.WithNonEmptyProducerName(name),
		uncachedRequestTokensSlot: datalayer.NewSlot[*attrconcurrency.UncachedRequestTokens](attrconcurrency.UncachedRequestTokensDataKey.WithNonEmptyProducerName(name)),
		syncCrossReplicaState:     syncCrossReplicaState,
		ttftPrediction:            cfg.TTFTPredictionMetrics,
		now:                       time.Now,
		PluginState:               fwkplugin.NewPluginState(ctx),
		prefillFromKVEvents:       source != nil,
		kvEventsEngineType:        kvEventsEngineType,
		kvEventsStampSessionID:    kvEventsStampSessionID,
		watch:                     newPrefillWatch(prefillPending.WithLabelValues(name)),
		engineLoadAttributeKey:    cfg.EngineLoadAttributeKey,
		engineLoadMaxAge:          engineLoadMaxAge,
		engineLedger:              engineLedger,
		kvGrowth:                  kvGrowth,
	}
	if source != nil {
		if err := source.AddConsumer(p.TypedName(), p); err != nil {
			return nil, err
		}
	}
	return p, nil
}

var (
	_ fwksched.EndpointReserver         = &InFlightLoadProducer{}
	_ fwkrh.RequestAbandoned            = &InFlightLoadProducer{}
	_ fwkrh.PreRequest                  = &InFlightLoadProducer{}
	_ fwkrh.ResponseBodyProcessor       = &InFlightLoadProducer{}
	_ fwkrh.DataProducer                = &InFlightLoadProducer{}
	_ datalayer.EndpointExtractor       = (*InFlightLoadProducer)(nil)
	_ datalayer.Registrant              = &InFlightLoadProducer{}
	_ datalayer.CrossReplicaContributor = (*InFlightLoadProducer)(nil)
	_ datalayer.LocalInFlightLoadReader = (*InFlightLoadProducer)(nil)
	_ fwkplugin.ConsumerPlugin          = &InFlightLoadProducer{}
	_ fwkplugin.StateDumper             = &InFlightLoadProducer{}
)

type InFlightLoadProducer struct {
	typedName      fwkplugin.TypedName
	handle         fwkplugin.Handle
	requestTracker *concurrencyTracker
	tokenTracker   *concurrencyTracker
	// reservationTracker holds pick-time reservations: requests scheduled
	// but not yet dispatched. Included in the InFlightLoad the
	// scorers read, so concurrent scheduling cycles see each other's picks.
	// Decremented when a reservation entry is evicted (see reservationEntry).
	reservationTracker *concurrencyTracker
	// reservationTokenTracker holds the reserved uncached-token estimates.
	reservationTokenTracker  *concurrencyTracker
	pendingTracker           *concurrencyTracker
	completionTracker        *completionTracker
	tokenEstimator           TokenEstimator
	addEstimatedOutputTokens bool
	PluginState              *fwkplugin.PluginState
	dk                       fwkplugin.DataKey
	// syncDK holds the cross-replica merged raw load when engine-load
	// reconciliation is enabled, preventing crossReplicaPublisher from
	// overwriting p.dk while preserving synced counters and stale fallback.
	syncDK                  fwkplugin.DataKey
	syncStateKey            datalayer.StateKey
	prefixMatchInfoDK       fwkplugin.DataKey
	uncachedRequestTokensDk fwkplugin.DataKey
	// uncachedRequestTokensSlot pins the UncachedRequestTokens value type
	// so a future drift surfaces at the assignment boundary, not when a
	// scorer tries to read it.
	uncachedRequestTokensSlot *datalayer.Slot[*attrconcurrency.UncachedRequestTokens]
	syncCrossReplicaState     bool
	// ttftPrediction is nil unless TTFT prediction metrics are configured.
	ttftPrediction *TTFTPredictionMetricsConfig
	// now is the clock for TTFT measurements; tests replace it.
	now                 func() time.Time
	registeredEndpoints sync.Map // key: string (NamespacedName), value: datalayer.Endpoint
	// outlenBucketMissingWarn gates a single warning when AddEstimatedOutputTokens is
	// enabled but no outlen-bucket attribute is present on requests (the outlen-bucket
	// plugin is not configured or is ordered after this producer).
	outlenBucketMissingWarn sync.Once
	prefillFromKVEvents     bool
	kvEventsEngineType      string
	kvEventsStampSessionID  bool
	watch                   *prefillWatch
	engineLoadAttributeKey  string
	engineLoadMaxAge        time.Duration
	engineLedger            *engineLoadTracker
	kvGrowth                *kvGrowthTracker // nil unless kvGrowthMaxOutputTokens is set
}

// addedTokensEntry tracks a request's contribution to the global token and
// request counters. OnEvicted rolls back the contribution exactly once,
// whether triggered by explicit release at end-of-stream or by the janitor's
// TTL reaper. The fields are atomic so releaseTokensEarly and OnEvicted
// can race safely: whichever swaps first does the decrement, the other
// sees 0 and is a no-op.
type addedTokensEntry struct {
	tokens atomic.Int64
	// tokenCounter and requestCounter point at the exact tracker counter instances this request
	// incremented in PreRequest. A release decrements these instances directly, so it always lands
	// on the counter that received the increment. If the endpoint flaps (delete + recreate under the
	// same NamespacedName) between increment and release, the captured instance is the orphaned
	// counter; decrementing it leaves the live counter untouched.
	tokenCounter   *atomic.Int64
	requestCounter *atomic.Int64
	pendingCounter *atomic.Int64
	requests       atomic.Int32
	// Retain the original gauges so late releases cannot recreate deleted series
	// or decrement a replacement endpoint's series with the same labels.
	tokenGauge   prometheus.Gauge
	requestGauge prometheus.Gauge
	// onRelease drops the request's KV-event watch when the entry is evicted
	// by any path, so a watch never outlives the load it would release.
	onRelease func()
	// postScrape tracks this request in the endpoint's post-scrape engine-load
	// ledger when engine-load anchoring is enabled; released inside releaseTokens.
	postScrape *dispatchNode
	// pending is 1 while the request's tokens are counted, even when they are 0.
	pending atomic.Int32
}

var _ fwkplugin.EvictableStateData = (*addedTokensEntry)(nil)

// Clone returns a distinct copy of the entry with the current atomic values. The counter-instance
// and postScrape pointers stay shared (the clone releases against the same counters and post-scrape
// dispatch node the original incremented), but the cloned state object itself is independent so
// later mutation or eviction of the clone does not alias the original entry.
func (e *addedTokensEntry) Clone() fwkplugin.StateData {
	if e == nil {
		return nil
	}
	clone := &addedTokensEntry{
		tokenCounter:   e.tokenCounter,
		requestCounter: e.requestCounter,
		pendingCounter: e.pendingCounter,
		tokenGauge:     e.tokenGauge,
		requestGauge:   e.requestGauge,
		onRelease:      e.onRelease,
		postScrape:     e.postScrape,
	}
	clone.tokens.Store(e.tokens.Load())
	clone.requests.Store(e.requests.Load())
	clone.pending.Store(e.pending.Load())
	return clone
}

func (e *addedTokensEntry) OnEvicted(_ string, _ fwkplugin.StateKey) {
	e.releaseTokens()
	if e.requests.Swap(0) != 0 {
		decrementClamped(e.requestCounter, 1)
		e.requestGauge.Dec()
	}
	if e.onRelease != nil {
		e.onRelease()
	}
}

// releaseTokens rolls back the entry's token contribution and its pending count
// exactly once.
func (e *addedTokensEntry) releaseTokens() {
	if t := e.tokens.Swap(0); t != 0 {
		decrementClamped(e.tokenCounter, t)
		e.tokenGauge.Sub(float64(t))
		e.postScrape.release()
	}
	if e.pending.Swap(0) != 0 {
		decrementClamped(e.pendingCounter, 1)
	}
}

type inFlightLoadState struct {
	Endpoints      []endpointInFlightLoadState `json:"endpoints"`
	TotalEndpoints int                         `json:"totalEndpoints"`
	MaxEndpoints   int                         `json:"maxEndpoints"`
	Truncated      bool                        `json:"truncated"`
}

type endpointInFlightLoadState struct {
	Endpoint       string `json:"endpoint"`
	Requests       int64  `json:"requests"`
	Tokens         int64  `json:"tokens"`
	Reservations   int64  `json:"reservations"`
	KVGrowthTokens int64  `json:"kvGrowthTokens,omitempty"`
}

func (p *InFlightLoadProducer) TypedName() fwkplugin.TypedName {
	return p.typedName
}

// DumpState implements [fwkplugin.StateDumper] and exposes per-endpoint
// in-flight request and token counts for the /debug/plugins/state endpoint.
//
// The request and token tracker maps are snapshotted under separate read
// locks, so the returned per-endpoint Requests and Tokens values are not
// guaranteed to correspond to the same instant in time and the endpoint set
// itself may change between the two snapshots. This is acceptable for a
// debug endpoint, where best-effort visibility is preferred over coordinating
// a single global lock that would contend with the hot path.
//
// The endpoint list is capped to the busiest endpoints to keep the debug
// payload bounded when a deployment has a large endpoint set.
func (p *InFlightLoadProducer) DumpState() (json.RawMessage, error) {
	state := p.snapshotState()
	return json.Marshal(state)
}

func (p *InFlightLoadProducer) snapshotState() inFlightLoadState {
	requestCounts := map[string]int64{}
	if p.requestTracker != nil {
		requestCounts = p.requestTracker.snapshot()
	}

	tokenCounts := map[string]int64{}
	if p.tokenTracker != nil {
		tokenCounts = p.tokenTracker.snapshot()
	}

	reservationCounts := map[string]int64{}
	if p.reservationTracker != nil {
		reservationCounts = p.reservationTracker.snapshot()
	}

	endpointSet := make(map[string]struct{}, len(requestCounts)+len(tokenCounts))
	for endpointID := range requestCounts {
		endpointSet[endpointID] = struct{}{}
	}
	for endpointID := range tokenCounts {
		endpointSet[endpointID] = struct{}{}
	}
	for endpointID := range reservationCounts {
		endpointSet[endpointID] = struct{}{}
	}

	endpointIDs := make([]string, 0, len(endpointSet))
	for endpointID := range endpointSet {
		endpointIDs = append(endpointIDs, endpointID)
	}
	sort.Strings(endpointIDs)

	state := inFlightLoadState{
		Endpoints:      make([]endpointInFlightLoadState, 0, len(endpointIDs)),
		TotalEndpoints: len(endpointIDs),
		MaxEndpoints:   fwkplugin.MaxDebugDumpEndpoints,
	}
	now := time.Now()
	for _, endpointID := range endpointIDs {
		state.Endpoints = append(state.Endpoints, endpointInFlightLoadState{
			Endpoint:       endpointID,
			Requests:       requestCounts[endpointID],
			Tokens:         tokenCounts[endpointID],
			Reservations:   reservationCounts[endpointID],
			KVGrowthTokens: p.kvGrowthTokens(endpointID, now),
		})
	}

	sort.SliceStable(state.Endpoints, func(i, j int) bool {
		iLoad := state.Endpoints[i].Requests + state.Endpoints[i].Tokens
		jLoad := state.Endpoints[j].Requests + state.Endpoints[j].Tokens
		if iLoad != jLoad {
			return iLoad > jLoad
		}
		return state.Endpoints[i].Endpoint < state.Endpoints[j].Endpoint
	})
	if len(state.Endpoints) > fwkplugin.MaxDebugDumpEndpoints {
		state.Endpoints = state.Endpoints[:fwkplugin.MaxDebugDumpEndpoints]
		state.Truncated = true
	}

	return state
}

// RegisterDependencies declares that this plugin needs an endpoint-notification-source to track
// endpoint lifecycle events. The source is auto-created if not already in the config.
func (p *InFlightLoadProducer) RegisterDependencies(r datalayer.Registrar) error {
	return r.Register(datalayer.PendingRegistration{
		Owner:         p.TypedName(),
		SourceType:    sourcenotifications.EndpointNotificationSourceType,
		Extractor:     p,
		DefaultSource: sourcenotifications.NewEndpointDataSource(sourcenotifications.EndpointNotificationSourceType, sourcenotifications.EndpointNotificationSourceType),
	})
}

func zeroInFlightLoad(string) datalayer.Cloneable {
	return &attrconcurrency.InFlightLoad{}
}

func (p *InFlightLoadProducer) aggregateInFlightLoad(values []any) any {
	total := &attrconcurrency.InFlightLoad{}
	for _, v := range values {
		if ifl, ok := v.(*attrconcurrency.InFlightLoad); ok && ifl != nil {
			total.Requests += ifl.Requests
			total.Tokens += ifl.Tokens
			total.PendingRequests += ifl.PendingRequests
			total.CompletionsPerSecond += ifl.CompletionsPerSecond
			// Without kvGrowthMaxOutputTokens the value stays zero on this replica,
			// whatever its peers report.
			if p.kvGrowth != nil {
				total.KVGrowthTokens += ifl.KVGrowthTokens
			}
		}
	}
	return total
}

func (p *InFlightLoadProducer) stateKey() datalayer.StateKey {
	if p.syncStateKey != "" {
		return p.syncStateKey
	}
	return datalayer.StateKey(inflightloadconstants.InFlightLoadStateKeyPrefix + p.typedName.Name)
}

func (p *InFlightLoadProducer) peerReadSpec() datalayer.CrossReplicaSpec {
	return datalayer.CrossReplicaSpec{
		StateKey:  p.stateKey(),
		Read:      zeroInFlightLoad,
		Aggregate: p.aggregateInFlightLoad,
	}
}

// CrossReplicaState declares the cross-EPP state this plugin contributes.
// Read returns the same effective load the local dynamic attribute computes
// (real counters plus pick-time reservations), so a replica whose attribute
// was overwritten by the cross-replica publisher still exposes reservations
// to its scorers, and reservations propagate to remote replicas through the
// syncer with the same eventual-consistency slack as the real counters.
func (p *InFlightLoadProducer) CrossReplicaState() datalayer.CrossReplicaSpec {
	attrKey := p.dk
	if p.engineLedger != nil && p.syncCrossReplicaState {
		attrKey = p.syncDK
	}
	return datalayer.CrossReplicaSpec{
		StateKey:     p.stateKey(),
		AttributeKey: attrKey,
		SyncDisabled: !p.syncCrossReplicaState,
		Read: func(endpointID string) datalayer.Cloneable {
			return &attrconcurrency.InFlightLoad{
				Requests:             p.GetRequests(endpointID) + p.reservationTracker.get(endpointID),
				Tokens:               p.GetTokens(endpointID) + p.reservationTokenTracker.get(endpointID),
				PendingRequests:      p.pendingTracker.get(endpointID) + p.reservationTracker.get(endpointID),
				CompletionsPerSecond: p.completionTracker.rate(endpointID, time.Now()),
				KVGrowthTokens:       p.kvGrowthTokens(endpointID, time.Now()),
			}
		},
		Aggregate: p.aggregateInFlightLoad,
	}
}

// Extract handles endpoint lifecycle events to manage dynamic attributes.
func (p *InFlightLoadProducer) Extract(ctx context.Context, event datalayer.EndpointEvent) error {
	if event.Endpoint == nil || event.Endpoint.GetMetadata() == nil {
		return nil
	}

	id := event.Endpoint.GetMetadata().ID.String()

	switch event.Type {
	case datalayer.EventDelete:
		// This guard assumes the datalayer delivers the same Endpoint pointer for
		// delete as was used for the preceding add. If the datalayer ever
		// reconstructs endpoint objects on delete, this check would need to use a
		// generation counter instead of pointer identity.
		if registered, ok := p.registeredEndpoints.Load(id); ok && registered != event.Endpoint {
			log.FromContext(ctx).V(logutil.DEFAULT).Info("Ignoring stale delete for replaced endpoint", "endpoint", id)
			break
		}
		p.registeredEndpoints.Delete(id)
		endpointName, namespace := splitNamespacedName(event.Endpoint.GetMetadata().ID.String())
		labels := prometheus.Labels{
			"endpoint_name": endpointName,
			"namespace":     namespace,
			"producer_name": p.typedName.Name,
		}
		inflightTokens.DeletePartialMatch(labels)
		inflightRequests.DeletePartialMatch(labels)
		p.DeleteEndpoint(id)
		log.FromContext(ctx).V(logutil.DEFAULT).Info("Cleaned up in-flight load for deleted endpoint", "endpoint", id)
	case datalayer.EventAddOrUpdate:
		ep := event.Endpoint
		p.registeredEndpoints.Store(id, ep)
		window := p.completionTracker.add(id)
		attrs := ep.GetAttributes()
		var ledger *endpointEngineLoad
		if p.engineLedger != nil && p.engineLoadEligible(ep) {
			ledger = p.engineLedger.getOrCreate(id)
		}
		datalayer.NewSlot[*datalayer.DynamicAttribute](p.dk).Put(attrs, &datalayer.DynamicAttribute{
			Get: func() datalayer.Cloneable {
				now := time.Now()
				var reconciled int64
				anchored := false
				if ledger != nil {
					if m := ep.GetMetrics(); m != nil {
						if sample, ok := m.CustomScalarSample(p.engineLoadAttributeKey); ok {
							reconciled, anchored = ledger.reconcile(sample, now, p.engineLoadMaxAge)
						}
					}
				}
				if p.engineLedger != nil && p.syncerActive() {
					if raw, ok := peekAttribute(attrs, p.syncDK); ok {
						if synced, ok := raw.(*attrconcurrency.InFlightLoad); ok && synced != nil {
							if !anchored {
								return synced
							}
							copyLoad := *synced
							// reconciled holds the engine gauge plus this replica's
							// dispatches since the scrape. A pick-time reservation
							// becomes a dispatch only at PreRequest, so add it here,
							// as the unsynced return below does, or a pick-time
							// re-score misses the pick just made.
							copyLoad.Tokens = reconciled + p.reservationTokenTracker.get(id)
							return &copyLoad
						}
					}
				}
				tokens := reconciled
				if !anchored {
					tokens = p.GetTokens(id)
				}
				return &attrconcurrency.InFlightLoad{
					Tokens:               tokens + p.reservationTokenTracker.get(id),
					Requests:             p.GetRequests(id) + p.reservationTracker.get(id),
					PendingRequests:      p.pendingTracker.get(id) + p.reservationTracker.get(id),
					CompletionsPerSecond: window.rate(now),
					KVGrowthTokens:       p.kvGrowthTokens(id, now),
				}
			},
		})
		log.FromContext(ctx).V(logutil.DEFAULT).Info("Injected dynamic attribute into endpoint", "key", p.dk.String(), "endpoint", id)
	}
	return nil
}

// syncerActive reports whether cross-replica synchronization is enabled and a
// CrossReplicaSyncer is wired on the handle. Evaluated per call because the
// loader sets the syncer on the handle after plugin construction.
func (p *InFlightLoadProducer) syncerActive() bool {
	return p.syncCrossReplicaState && p.handle != nil && p.handle.CrossReplicaSyncer() != nil
}

type attributePeeker interface {
	Peek(fwkplugin.DataKey) (datalayer.Cloneable, bool)
}

func peekAttribute(attrs datalayer.AttributeMap, key fwkplugin.DataKey) (datalayer.Cloneable, bool) {
	if peeker, ok := attrs.(attributePeeker); ok {
		return peeker.Peek(key)
	}
	return attrs.Get(key)
}

func (p *InFlightLoadProducer) Produce(_ context.Context, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) error {
	var inputTokens int64
	var skipsCache bool
	if request != nil {
		inputTokens = p.tokenEstimator.EstimateInput(request)
		skipsCache = requestSkipsPrefixCache(request)
	}

	for _, e := range endpoints {
		if e == nil || e.GetMetadata() == nil {
			continue
		}
		if request != nil {
			tokens := p.estimateRequestTokens(e, request, inputTokens, skipsCache, false)
			p.uncachedRequestTokensSlot.Put(e, &attrconcurrency.UncachedRequestTokens{
				Tokens: tokens,
			})
		}
	}
	return nil
}

func (p *InFlightLoadProducer) PreRequest(ctx context.Context, request *fwksched.InferenceRequest, result *fwksched.SchedulingResult) error {
	if result == nil || len(result.ProfileResults) == 0 {
		return nil
	}

	if request == nil {
		log.FromContext(ctx).V(logutil.VERBOSE).Info("Skipping in-flight load tracking: request is nil")
		return nil
	}

	if request.RequestID == "" {
		log.FromContext(ctx).V(logutil.VERBOSE).Info("Skipping in-flight load tracking: missing RequestID")
		return nil
	}

	if p.PluginState == nil {
		log.FromContext(ctx).V(logutil.VERBOSE).Info("Skipping in-flight load tracking: PluginState is nil", "requestID", request.RequestID)
		return nil
	}

	inputTokens := p.tokenEstimator.EstimateInput(request)
	skipsCache := requestSkipsPrefixCache(request)
	// Bound the fairness_id label so a large number of distinct client IDs cannot grow this
	// plugin's series set. The bounded value is stored on the entry, so the eviction-time
	// decrement uses the same label as the increment here.
	fairnessID := metricsutil.BoundFairnessID(request.FairnessID)
	priority := strconv.Itoa(request.Objectives.Priority)

	if request.Body != nil && request.Body.Embeddings == nil {
		if bucket, ok := fwksched.ReadRequestAttribute[outlenbucket.Bucket](request, outlenbucket.AttributeKey); ok {
			// -1 signals "no client cap" so the log renders a value, not a pointer.
			maxOutputTokens := int64(-1)
			if request.Body.MaxOutputTokens != nil {
				maxOutputTokens = *request.Body.MaxOutputTokens
			}
			log.FromContext(ctx).V(logutil.VERBOSE).Info("outlen estimate",
				"requestID", request.RequestID,
				"bucket", bucket.String(),
				"maxOutputTokens", maxOutputTokens,
			)
		} else if p.addEstimatedOutputTokens {
			// addEstimatedOutputTokens is on but no outlen-bucket attribute was
			// published: every request is estimated as UNKNOWN. Warn once so the
			// misconfiguration is visible without spamming per request.
			p.warnMissingOutlenBucket(ctx)
		}
	}

	var stamp string
	var ownStamp bool
	var targets map[string]fwksched.Endpoint
	// A KV store carries no prompt index. Even distinct final blocks can
	// occur inside another prompt of the same batch.
	if p.prefillFromKVEvents && singleKVPrompt(request.Body) {
		if stamp, ownStamp, _ = sessionStamp(request, p.kvEventsEngineType, p.kvEventsStampSessionID); stamp != "" {
			targets = make(map[string]fwksched.Endpoint, len(result.ProfileResults))
		}
	}

	// Record TTFT prediction on the endpoint that actually executes prefill:
	// the prefill profile target in disaggregated P/D, otherwise the primary
	// (monolithic) profile target.
	ttftProfileName := result.PrimaryProfileName
	if result.PrefillProfileName != "" {
		if pr := result.ProfileResults[result.PrefillProfileName]; pr != nil && len(pr.TargetEndpoints) > 0 {
			ttftProfileName = result.PrefillProfileName
		}
	}

	tracked := false
	for profileName, profileResult := range result.ProfileResults {
		if profileResult == nil || len(profileResult.TargetEndpoints) == 0 {
			continue
		}
		// Only track the first endpoint (the primary target), as requested by reviewers.
		endpoint := profileResult.TargetEndpoints[0]
		if endpoint == nil || endpoint.GetMetadata() == nil {
			continue
		}
		eid := endpoint.GetMetadata().ID.String()
		name, namespace := splitNamespacedName(eid)

		requestCounter := p.requestTracker.inc(eid)

		// Compute the uncached prompt portion this endpoint must actually compute.
		// Prefer the prefix producer's view (real tokens) when available so the
		// match-length and the input length are in the same units; fall back to
		// the (estimated) input tokens otherwise.
		// Only the primary profile's endpoint receives the client's request.
		tokens := p.estimateRequestTokens(endpoint, request, inputTokens, skipsCache && profileName == result.PrimaryProfileName, result.PrefillDeclined)

		tokenCounter, localPreAdd := p.tokenTracker.add(eid, tokens)
		// Convert this request's pick-time reservation (if any) into the real
		// in-flight counters: deleting the entry fires OnEvicted, which
		// decrements the reservation side. A request that never reserved has
		// no entry, so it cannot decrement anyone else's reservation. The
		// key is per profile, so this finds the current pick even if the
		// profile re-ran and picked a different endpoint.
		p.PluginState.DeleteKey(request.RequestID, fwkplugin.StateKey(reservationKey(profileName)))
		pendingCounter := p.pendingTracker.inc(eid)

		requestGauge := inflightRequests.WithLabelValues(name, namespace, p.typedName.Name, fairnessID, priority)
		tokenGauge := inflightTokens.WithLabelValues(name, namespace, p.typedName.Name, fairnessID, priority)
		requestGauge.Inc()
		tokenGauge.Add(float64(tokens))

		trackTTFT := p.ttftPredictionEnabled() && profileName == ttftProfileName
		var postScrape *dispatchNode
		var enginePreAdd int64
		var engineAnchored bool
		if p.engineLedger != nil && p.engineLoadEligible(endpoint) {
			if trackTTFT {
				var sample datalayer.ScalarSample
				var hasSample bool
				if m := endpoint.GetMetrics(); m != nil {
					sample, hasSample = m.CustomScalarSample(p.engineLoadAttributeKey)
				}
				postScrape, enginePreAdd, engineAnchored = p.engineLedger.getOrCreate(eid).reconcileAndAdd(
					sample, hasSample, tokens, p.engineLoadMaxAge,
				)
			} else if tokens > 0 {
				postScrape = p.engineLedger.getOrCreate(eid).add(tokens, p.engineLoadMaxAge)
			}
		}
		if trackTTFT {
			preAddTokens := enginePreAdd
			if !engineAnchored {
				preAddTokens = p.preAddNonEngineTokens(ctx, eid, localPreAdd)
			}
			p.recordTTFTDispatch(request, endpoint, preAddTokens, inputTokens)
		}

		entry := &addedTokensEntry{
			tokenCounter:   tokenCounter,
			requestCounter: requestCounter,
			pendingCounter: pendingCounter,
			tokenGauge:     tokenGauge,
			requestGauge:   requestGauge,
			postScrape:     postScrape,
		}
		entry.tokens.Store(tokens)
		entry.requests.Store(1)
		key := fwkplugin.StateKey(addedTokensKey(eid, profileName))
		entry.pending.Store(1)
		if stamp != "" {
			entry.onRelease = func() { p.watch.remove(request.RequestID) }
			targets[profileName] = endpoint
		}
		p.PluginState.Write(request.RequestID, key, entry)
		tracked = true
		if p.kvGrowth != nil && profileName == result.PrimaryProfileName && !endpointHasPrefillOnlyRole(endpoint) &&
			(request.Body == nil || request.Body.Embeddings == nil) {
			var outputCap int64
			if request.Body != nil && request.Body.MaxOutputTokens != nil {
				outputCap = *request.Body.MaxOutputTokens
			}
			growthKey := kvGrowthKey(eid)
			// Write does not evict the entry it replaces, so a redispatch to the same endpoint
			// would leave the earlier entry counted until the pod is deleted.
			p.PluginState.DeleteKey(request.RequestID, growthKey)
			p.PluginState.Write(request.RequestID, growthKey, p.kvGrowth.add(eid,
				p.scaledUncachedInputTokens(endpoint, request, inputTokens), outputCap, requestedSequences(request)))
		}
	}
	if stamp != "" && tracked {
		p.watchPrefill(ctx, request, result, stamp, ownStamp, targets)
	}

	// ctx is the ext_proc stream context: it stays alive for the request's full
	// lifetime and is canceled on stream end or client disconnect. Binding it
	// keeps the janitor from reaping entries (and rolling back counters) for
	// requests that are still in flight but have produced no response chunk,
	// e.g. long prefill or a deep model-server queue.
	// Bind only when an entry exists: an unbacked binding is never reclaimed.
	if tracked {
		p.PluginState.BindLiveness(ctx, request.RequestID)
	}
	return nil
}

func (p *InFlightLoadProducer) scaledUncachedInputTokens(endpoint fwksched.Endpoint, request *fwksched.InferenceRequest, inputTokens int64) int64 {
	return scalePromptTokens(uncachedInputTokens(endpoint, inputTokens, p.prefixMatchInfoDK), requestPromptTokenScale(request))
}

// estimateRequestTokens returns the tokens the request adds to endpoint.
// Encode and prefill-only workers keep the prefix cache discount even when
// the client's request skips cache reads. prefillDeclined means that no prefill
// worker computes the prompt.
func (p *InFlightLoadProducer) estimateRequestTokens(endpoint fwksched.Endpoint, request *fwksched.InferenceRequest, inputTokens int64, skipsCache, prefillDeclined bool) int64 {
	prefillOnly := endpointHasPrefillOnlyRole(endpoint)
	recomputesPrompt := skipsCache && !prefillOnly && !endpointHasEncodeOnlyRole(endpoint) && endpointRunsVLLM(endpoint)
	var adjustedInput int64
	if recomputesPrompt {
		adjustedInput = scalePromptTokens(nonNeg(inputTokens), requestPromptTokenScale(request))
	} else {
		adjustedInput = p.scaledUncachedInputTokens(endpoint, request, inputTokens)
	}

	// Embeddings bypass separate prefill, so even a decode pod processes the input.
	if request != nil && request.Body != nil && request.Body.Embeddings != nil {
		return adjustedInput
	}

	// In P/D disaggregation the load is role-specific:
	//   prefill-only endpoint -> input tokens (it processes the prompt, not the output)
	//   decode-only endpoint  -> estimated output tokens (it generates the output; the
	//                            input was already handled by the prefill worker, unless
	//                            the prefill was declined or the endpoint recomputes the
	//                            prompt)
	//   monolithic / combined -> input + estimated output (existing behavior, no P/D split)
	// The split is derived from the pod-role label and only activates with known roles.
	if prefillOnly {
		return adjustedInput
	}

	if p.addEstimatedOutputTokens {
		// Estimated output comes from the output-length bucket the outlen-bucket
		// plugin published; an absent bucket is estimated as UNKNOWN (see PreRequest,
		// which warns once when that happens with this option enabled).
		output := p.tokenEstimator.EstimateOutputFromRequest(request)
		if endpointHasDecodeOnlyRole(endpoint) && !recomputesPrompt && !prefillDeclined {
			return output
		}
		return adjustedInput + output
	}
	return adjustedInput
}

func requestSkipsPrefixCache(request *fwksched.InferenceRequest) bool {
	if request == nil || request.Body == nil {
		return false
	}
	payload, ok := request.Body.Payload.(fwkrequest.PayloadMap)
	if !ok {
		return false
	}
	switch {
	case request.Body.ChatCompletions != nil:
		return reqcommon.SkipsPrefixCache(payload, reqcommon.APITypeChatCompletions)
	case request.Body.Completions != nil:
		return reqcommon.SkipsPrefixCache(payload, reqcommon.APITypeCompletions)
	case request.Body.Generate != nil:
		// SGLang's /generate shares the Generate body.
		apiType, ok := reqcommon.MatchAPIType(fwkrequest.GetRequestPath(request.Headers))
		return ok && apiType == reqcommon.APITypeVLLMGenerate &&
			reqcommon.SkipsPrefixCache(payload, reqcommon.APITypeVLLMGenerate)
	default:
		return false
	}
}

// endpointRunsVLLM reports whether endpoint runs vLLM. An endpoint without an
// engine type label counts as vLLM, as in the metrics extractor's default
// configuration.
func endpointRunsVLLM(endpoint fwksched.Endpoint) bool {
	if endpoint == nil || endpoint.GetMetadata() == nil {
		return true
	}
	engine := endpoint.GetMetadata().Labels[fwkplugins.EngineTypeLabelKey]
	return engine == "" || strings.EqualFold(engine, "vllm")
}

// endpointHasPrefillOnlyRole reports whether the endpoint is labeled as a
// prefill-only worker (including encode-prefill). Combined-role endpoints
// (prefill-decode, both) return false -- they also do decode work.
func endpointHasPrefillOnlyRole(endpoint fwksched.Endpoint) bool {
	if endpoint == nil || endpoint.GetMetadata() == nil {
		return false
	}
	role := endpoint.GetMetadata().Labels[bylabel.RoleLabel]
	return role == bylabel.RolePrefill || role == bylabel.RoleEncodePrefill
}

// endpointHasEncodeOnlyRole reports whether the endpoint is labeled as an
// encode-only worker.
func endpointHasEncodeOnlyRole(endpoint fwksched.Endpoint) bool {
	if endpoint == nil || endpoint.GetMetadata() == nil {
		return false
	}
	return endpoint.GetMetadata().Labels[bylabel.RoleLabel] == bylabel.RoleEncode
}

// endpointHasDecodeOnlyRole reports whether the endpoint is labeled as a
// decode-only worker. Combined-role endpoints (prefill-decode, both) return
// false -- they also do prefill work.
func endpointHasDecodeOnlyRole(endpoint fwksched.Endpoint) bool {
	if endpoint == nil || endpoint.GetMetadata() == nil {
		return false
	}
	return endpoint.GetMetadata().Labels[bylabel.RoleLabel] == bylabel.RoleDecode
}

type endpointWithMetadata interface {
	GetMetadata() *datalayer.EndpointMetadata
}

// engineLoadEligible reports whether the endpoint's local token charge is
// uncached prompt input alone, matching a prompt-backlog gauge.
func (p *InFlightLoadProducer) engineLoadEligible(endpoint endpointWithMetadata) bool {
	if endpoint == nil || endpoint.GetMetadata() == nil {
		return false
	}
	switch endpoint.GetMetadata().Labels[bylabel.RoleLabel] {
	case bylabel.RolePrefill, bylabel.RoleEncodePrefill:
		return true
	case "", bylabel.RolePrefillDecode, bylabel.RoleEncodePrefillDecode:
		return !p.addEstimatedOutputTokens
	default:
		return false
	}
}

// warnMissingOutlenBucket logs a single warning when AddEstimatedOutputTokens is
// enabled but no outlen-bucket attribute is present on the request, so every request
// is estimated as UNKNOWN. This surfaces a missing outlen-bucket plugin without
// emitting a log line per request.
func (p *InFlightLoadProducer) warnMissingOutlenBucket(ctx context.Context) {
	p.outlenBucketMissingWarn.Do(func() {
		log.FromContext(ctx).V(logutil.DEFAULT).Info(
			"addEstimatedOutputTokens is enabled but no outlen-bucket attribute is present; " +
				"every request is estimated as UNKNOWN. Add outlen-bucket to the plugins list in the EndpointPickerConfig to fix this.")
	})
}

func singleKVPrompt(body *fwkrequest.InferenceRequestBody) bool {
	if body == nil || body.TokenizedRequest == nil || len(body.TokenizedRequest.Prompts) != 1 {
		return false
	}
	payload, _ := body.Payload.(fwkrequest.PayloadMap)
	return payload[reqcommon.FieldPromptEmbeds] == nil
}

// Use the response snapshot even after the janitor has reclaimed the load.
func prefillComplete(body *fwkrequest.InferenceRequestBody, resp *fwkrh.Response) bool {
	if resp.BatchPrefill != fwkrh.BatchPrefillUntracked {
		return resp.BatchPrefill == fwkrh.BatchPrefillDone
	}
	if !resp.StartOfStream && !resp.EndOfStream {
		return false
	}
	if body != nil && body.TokenizedRequest != nil && len(body.TokenizedRequest.Prompts) > 1 {
		return resp.EndOfStream
	}
	return resp.StartOfStream
}

func (p *InFlightLoadProducer) ResponseBody(
	ctx context.Context,
	request *fwksched.InferenceRequest,
	resp *fwkrh.Response,
	_ *datalayer.EndpointMetadata,
) {
	if request == nil || resp == nil || request.RequestID == "" || p.PluginState == nil {
		return
	}

	observed := resp.TerminationCause != fwkrh.TerminationCauseNotObserved
	if observed && p.ttftPredictionEnabled() && resp.StartOfStream {
		p.observeTTFT(ctx, request.RequestID, resp.EndOfStream)
	}

	result := request.SchedulingResult
	if result == nil {
		return
	}

	if prefillComplete(request.Body, resp) {
		if eid, ok := primaryEndpointID(result.ProfileResults[result.PrefillProfileName]); observed && ok && !usedByOtherProfile(result, eid) {
			p.completionTracker.record(eid, time.Now())
		}
		p.onPrefillComplete(ctx, request.RequestID, result, signalFirstByte)
	}

	if p.kvGrowth != nil && !resp.EndOfStream {
		if eid, ok := primaryEndpointID(result.ProfileResults[result.PrimaryProfileName]); ok {
			if entry, err := fwkplugin.ReadPluginStateKey[*kvGrowthEntry](p.PluginState, request.RequestID, kvGrowthKey(eid)); err == nil {
				// Usage is exact when the chunk carries it; the stream event count approximates it otherwise.
				output := resp.Usage.CompletionTokens
				if output <= 0 {
					output = resp.StreamedEvents
				}
				entry.request.output.Store(int64(output))
			}
		}
	}

	// Full cleanup on completion vs. lifetime extension on an intermediate chunk.
	// PluginState.Delete iterates remaining entries via per-key LoadAndDelete,
	// firing OnEvicted at most once per entry; entries already released at
	// prefill completion cannot be decremented twice.
	if resp.EndOfStream {
		if observed {
			p.recordEndOfStreamCompletions(result)
			if p.ttftPredictionEnabled() {
				p.observeCachedTokens(ctx, request.RequestID, resp.Usage)
			}
		}
		// TTS, transcription, and image completion counts are not text
		// output-length samples; they must not train the text UNKNOWN average.
		if request.Body != nil && !isTextToSpeech(request) && !isTranscription(request) && !isImageGeneration(request) &&
			resp.TerminationCause == fwkrh.TerminationCauseNatural && resp.Usage.CompletionTokens > 0 {
			bucket, ok := fwksched.ReadRequestAttribute[outlenbucket.Bucket](request, outlenbucket.AttributeKey)
			// Chat usage sums all choices. Keep one per-choice sample per request.
			tokens := resp.Usage.CompletionTokens
			if n := request.Body.OutputChoiceCount; n > 1 {
				tokens /= n
			}
			p.tokenEstimator.ObserveOutput(bucket, int64(tokens))
			if ok {
				log.FromContext(ctx).V(logutil.VERBOSE).Info("outlen actual",
					"requestID", request.RequestID,
					"estimatedBucket", bucket.String(),
					"actualCompletionTokens", resp.Usage.CompletionTokens,
				)
			}
		}
		p.PluginState.Delete(request.RequestID)
	} else {
		// Refresh access time before unbinding so a concurrent janitor sweep cannot
		// reap a request whose prefill exceeded stalenessThreshold.
		p.PluginState.Touch(request.RequestID)
		// Once bytes arrive, inactivity bounds the lifetime even if the
		// parser cannot identify the last prompt (for example, with echo).
		if resp.StartOfStream {
			p.PluginState.UnbindLiveness(request.RequestID)
		}
	}
}

// isTextToSpeech reports whether request is a text-to-speech request. Once the
// request is forwarded the handler keeps only the response-phase view of the
// body, which drops TextToSpeech, so the path decides from then on.
func isTextToSpeech(request *fwksched.InferenceRequest) bool {
	if request.Body != nil && request.Body.TextToSpeech != nil {
		return true
	}
	return reqcommon.DetectAPIType(fwkrequest.GetRequestPath(request.Headers)) == reqcommon.APITypeAudioSpeech
}

// isTranscription reports whether request is an audio transcription or
// translation request. Once the request is forwarded the handler keeps only the
// response-phase view of the body, which drops Transcriptions, so the path
// decides from then on.
func isTranscription(request *fwksched.InferenceRequest) bool {
	if request.Body != nil && request.Body.Transcriptions != nil {
		return true
	}
	path := fwkrequest.GetRequestPath(request.Headers)
	return fwkrequest.MatchPathSuffix(path, reqcommon.PathAudioTranscriptions) ||
		fwkrequest.MatchPathSuffix(path, reqcommon.PathAudioTranslations)
}

// isImageGeneration reports whether request generates images. The response-phase
// body drops Images, so the path decides from then on.
func isImageGeneration(request *fwksched.InferenceRequest) bool {
	if request.Body != nil && request.Body.Images != nil {
		return true
	}
	path := fwkrequest.GetRequestPath(request.Headers)
	return fwkrequest.MatchPathSuffix(path, reqcommon.PathImagesGenerations) ||
		fwkrequest.MatchPathSuffix(path, reqcommon.PathImagesEdits)
}

// recordEndOfStreamCompletions counts each endpoint once across profiles.
func (p *InFlightLoadProducer) recordEndOfStreamCompletions(result *fwksched.SchedulingResult) {
	now := time.Now()
	var buf [4]string
	recorded := buf[:0]
	for profileName, profileResult := range result.ProfileResults {
		if profileName == result.PrefillProfileName {
			continue
		}
		eid, ok := primaryEndpointID(profileResult)
		if !ok || slices.Contains(recorded, eid) {
			continue
		}
		recorded = append(recorded, eid)
		p.completionTracker.record(eid, now)
	}
}

// usedByOtherProfile reports whether a profile other than prefill sent the
// request to the endpoint.
func usedByOtherProfile(result *fwksched.SchedulingResult, endpointID string) bool {
	for profileName, profileResult := range result.ProfileResults {
		if profileName == result.PrefillProfileName {
			continue
		}
		if eid, ok := primaryEndpointID(profileResult); ok && eid == endpointID {
			return true
		}
	}
	return false
}

// primaryEndpointID returns the ID of the endpoint a profile's request was sent to.
func primaryEndpointID(profileResult *fwksched.ProfileRunResult) (string, bool) {
	if profileResult == nil || len(profileResult.TargetEndpoints) == 0 {
		return "", false
	}
	endpoint := profileResult.TargetEndpoints[0]
	if endpoint == nil || endpoint.GetMetadata() == nil {
		return "", false
	}
	return endpoint.GetMetadata().ID.String(), true
}

// release surgically deletes a single profile's entry from PluginState,
// triggering OnEvicted to roll back that profile's counter contribution.
// Used at StartOfStream when a single profile needs to be released ahead of
// the EndOfStream bulk Delete.
func (p *InFlightLoadProducer) release(endpoint fwksched.Endpoint, requestID string, profileName string) {
	if endpoint == nil || requestID == "" || p.PluginState == nil {
		return
	}
	meta := endpoint.GetMetadata()
	if meta == nil {
		return
	}
	eid := meta.ID.String()
	key := fwkplugin.StateKey(addedTokensKey(eid, profileName))

	// DeleteKey triggers OnEvicted, which decrements the counters exactly once.
	// If the janitor already reaped the request, this is a no-op.
	p.PluginState.DeleteKey(requestID, key)
}

// releaseTokensEarly frees only the token portion of a profile's entry
// (request counter stays held), used at prefill completion for the
// addEstimatedOutputTokens=false path where prefill completion frees tokens
// but the request remains in-flight until EndOfStream.
func (p *InFlightLoadProducer) releaseTokensEarly(endpoint fwksched.Endpoint, requestID string, profileName string) {
	if endpoint == nil || requestID == "" || p.PluginState == nil {
		return
	}
	meta := endpoint.GetMetadata()
	if meta == nil {
		return
	}
	eid := meta.ID.String()

	key := fwkplugin.StateKey(addedTokensKey(eid, profileName))
	if entry, err := fwkplugin.ReadPluginStateKey[*addedTokensEntry](p.PluginState, requestID, key); err == nil {
		entry.releaseTokens()
	}
}

func addedTokensKey(endpointID, profileName string) string {
	return endpointID + "|" + profileName + "|added"
}

// uncachedInputTokens returns the prompt length after the prefix discount.
// An explicit token estimate accounts for partial blocks in each prompt.
// For block-only matches, use the unweighted cached count, include any tail
// beyond the index limit, and cap the charge at the input length.
func uncachedInputTokens(endpoint fwksched.Endpoint, inputTokens int64, prefixMatchInfoKey fwkplugin.DataKey) int64 {
	if endpoint == nil {
		return nonNeg(inputTokens)
	}
	raw, ok := endpoint.Get(prefixMatchInfoKey)
	if !ok {
		return nonNeg(inputTokens)
	}
	info, ok := raw.(*attrprefix.PrefixCacheMatchInfo)
	if !ok || info == nil || info.BlockSizeTokens() <= 0 {
		return nonNeg(inputTokens)
	}

	if info.HasCachedTokens() {
		cached := nonNeg(int64(info.CachedTokens()))
		if cached >= inputTokens {
			return 0
		}
		return inputTokens - cached
	}

	blockSize := int64(info.BlockSizeTokens())
	matched := int64(info.CachedBlockCount()) * blockSize
	indexed := int64(info.TotalBlocks()) * blockSize

	uncachedIndexed := indexed - matched
	if uncachedIndexed < 0 {
		uncachedIndexed = 0
	}

	// Tail beyond the indexed portion (e.g., when MaxPrefixTokensToMatch caps total).
	tail := inputTokens - indexed
	if tail < 0 {
		tail = 0
	}

	return min(uncachedIndexed+tail, nonNeg(inputTokens))
}

func nonNeg(v int64) int64 {
	if v < 0 {
		return 0
	}
	return v
}

func requestPromptTokenScale(request *fwksched.InferenceRequest) float64 {
	if request == nil || request.Body == nil {
		return 1.0
	}
	return request.Body.TokenizedRequest.EffectivePromptTokenScale()
}

// scalePromptTokens applies a calibrated pseudo-token-to-engine-token scale
// after prefix-cache subtraction (so cached blocks and prompt length stay in
// matching units). Returns tokens unchanged when scale is 1.0 or non-positive.
func scalePromptTokens(tokens int64, scale float64) int64 {
	if tokens <= 0 || scale == 1.0 || scale <= 0 || math.IsNaN(scale) || math.IsInf(scale, 0) {
		return tokens
	}
	scaled := math.Round(float64(tokens) * scale)
	if scaled >= float64(math.MaxInt64) {
		return math.MaxInt64
	}
	if scaled <= 0 {
		return 0
	}
	return int64(scaled)
}

func (p *InFlightLoadProducer) Produces() map[fwkplugin.DataKey]any {
	out := map[fwkplugin.DataKey]any{
		p.dk:                      attrconcurrency.InFlightLoad{},
		p.uncachedRequestTokensDk: attrconcurrency.UncachedRequestTokens{},
	}
	if p.engineLedger != nil && p.syncCrossReplicaState {
		out[p.syncDK] = attrconcurrency.InFlightLoad{}
	}
	return out
}

// Consumes declares TokenizedRequest as required so the data-layer DAG orders a
// token-producer ahead of this producer and auto-creates one when none is
// configured; without it the input-token estimate silently reads zero.
// PrefixCacheMatchInfo is optional -- used to discount the already-cached prompt
// prefix from the prefix producer selected by prefixMatchInfoProducerName
// (approximate by default, or a precise-prefix-cache producer). The outlen
// bucket is optional too: without it the output estimate falls back to UNKNOWN.
// When engineLoadAttributeKey is set, the corresponding core-metrics-extractor
// CustomScalarSample is declared optional so reconciliation degrades cleanly to
// router-tracked tokens when the metric is not configured or absent.
func (p *InFlightLoadProducer) Consumes() fwkplugin.DataDependencies {
	var tokenized any = fwkrequest.TokenizedRequest{}
	if p.prefillFromKVEvents {
		// The event match compares the request's token ids with the engine's,
		// so estimated ids would never complete a request.
		tokenized = fwkplugin.ConsumedData{
			Type: fwkrequest.TokenizedRequest{},
			Matches: fwkplugin.MatchKeyValues(map[string]string{
				tokenproducer.AttrExactTokens: tokenproducer.ExactTokensTrue,
			}),
		}
	}
	optional := map[fwkplugin.DataKey]any{
		p.prefixMatchInfoDK:       attrprefix.PrefixCacheMatchInfo{},
		outlenbucket.AttributeKey: outlenbucket.Bucket(0),
	}
	if p.engineLoadAttributeKey != "" {
		optional[attrmetrics.CustomScalarSampleDataKey(p.engineLoadAttributeKey)] = datalayer.ScalarSample{}
	}
	return fwkplugin.DataDependencies{
		Required: map[fwkplugin.DataKey]any{
			tokenproducer.TokenizedPromptDataKey: tokenized,
		},
		Optional: optional,
	}
}

// DeleteEndpoint removes an endpoint from the concurrency trackers to prevent memory leaks.
// This matches the design of the previous saturation detector and is called by the
// ExtractNotification hook to ensure deterministic cleanup of stateful data.
func (p *InFlightLoadProducer) DeleteEndpoint(endpointID string) {
	p.requestTracker.delete(endpointID)
	p.tokenTracker.delete(endpointID)
	p.reservationTracker.delete(endpointID)
	p.reservationTokenTracker.delete(endpointID)
	p.pendingTracker.delete(endpointID)
	p.completionTracker.delete(endpointID)
	if p.engineLedger != nil {
		p.engineLedger.delete(endpointID)
	}
	if p.kvGrowth != nil {
		p.kvGrowth.delete(endpointID)
	}
}

func (p *InFlightLoadProducer) kvGrowthTokens(endpointID string, now time.Time) int64 {
	if p.kvGrowth == nil {
		return 0
	}
	return p.kvGrowth.projected(endpointID, now)
}

func (p *InFlightLoadProducer) GetTokens(eid string) int64 {
	return p.tokenTracker.get(eid)
}

// reservationEntry is the request-scoped state backing one pick-time
// reservation. It is written by ReserveProfileResult and removed by PreRequest
// (conversion to the real counters) or by the plugin-state janitor when the
// request is abandoned after scheduling. OnEvicted rolls the reservation back
// exactly once.
type reservationEntry struct {
	// requestCtr and tokenCtr point at the reservation tracker counters this
	// entry incremented, so the rollback lands on the same instances even if
	// the endpoint flaps (same pattern as addedTokensEntry).
	requestCtr *atomic.Int64
	tokenCtr   *atomic.Int64
	requests   atomic.Int32
	tokens     atomic.Int64
}

var _ fwkplugin.EvictableStateData = (*reservationEntry)(nil)

// Clone returns a distinct copy sharing the counter instances, mirroring
// addedTokensEntry.Clone.
func (e *reservationEntry) Clone() fwkplugin.StateData {
	if e == nil {
		return nil
	}
	clone := &reservationEntry{
		requestCtr: e.requestCtr,
		tokenCtr:   e.tokenCtr,
	}
	clone.requests.Store(e.requests.Load())
	clone.tokens.Store(e.tokens.Load())
	return clone
}

func (e *reservationEntry) OnEvicted(_ string, _ fwkplugin.StateKey) {
	if n := e.requests.Swap(0); n != 0 {
		decrementClamped(e.requestCtr, int64(n))
	}
	if t := e.tokens.Swap(0); t != 0 {
		decrementClamped(e.tokenCtr, t)
	}
}

// ReserveProfileResult implements fwksched.EndpointReserver: the scheduler
// calls it immediately after a profile's picker has selected an endpoint,
// so concurrent scheduling cycles see this request's pick immediately. The
// primary target is reserved under the request's plugin state and converted
// to the real in-flight counters at PreRequest; an abandoned request's
// reservations are released by RequestAbandoned (janitor as fallback).
func (p *InFlightLoadProducer) ReserveProfileResult(ctx context.Context, requestID, profileName string, result *fwksched.ProfileRunResult) {
	if result == nil || requestID == "" || p.PluginState == nil {
		return
	}
	if len(result.TargetEndpoints) == 0 {
		return
	}
	endpoint := result.TargetEndpoints[0]
	if endpoint == nil || endpoint.GetMetadata() == nil {
		return
	}
	eid := endpoint.GetMetadata().ID.String()

	// The request's uncached-token estimate for this endpoint was recorded
	// by the Produce phase; reserve that much token load.
	var tokens int64
	if v, ok := endpoint.Get(p.uncachedRequestTokensDk); ok {
		if ut, ok2 := v.(*attrconcurrency.UncachedRequestTokens); ok2 && ut != nil {
			tokens = ut.Tokens
		}
	}

	// Roll back any displaced reservation for this request and profile
	// before writing the new one: PluginState.Write does not fire
	// OnEvicted on a displaced value, so a repeated reservation (which an
	// out-of-tree profile handler can issue through Schedule's Pick loop)
	// would otherwise strand the old entry's counter increments. This also
	// covers a profile re-run that picks a DIFFERENT endpoint: the key is
	// per profile, so the previous pick's entry is found and rolled back
	// regardless of which pod it reserved. Deleting first makes the
	// reserve idempotent. The key is computed once and reused for the
	// delete and the write.
	key := fwkplugin.StateKey(reservationKey(profileName))
	p.PluginState.DeleteKey(requestID, key)

	requestCtr := p.reservationTracker.inc(eid)
	tokenCtr, _ := p.reservationTokenTracker.add(eid, tokens)

	entry := &reservationEntry{requestCtr: requestCtr, tokenCtr: tokenCtr}
	entry.requests.Store(1)
	entry.tokens.Store(tokens)
	p.PluginState.Write(requestID, key, entry)
	// Bind the request's lifetime so the janitor reclaims reservations from
	// requests that were scheduled but never dispatched.
	p.PluginState.BindLiveness(ctx, requestID)
}

// reservationKey namespaces a pick-time reservation under the request's
// plugin state, per profile. Each profile run picks one primary endpoint
// per request, so keying by profile alone means a profile re-run that
// picks a different endpoint still finds and rolls back the previous
// pick's reservation through the displaced-entry delete in
// ReserveProfileResult.
func reservationKey(profileName string) string {
	return profileName + "|reserved"
}

// RequestAbandoned implements fwkrh.RequestAbandoned: the director calls it
// when a request leaves HandleRequest without being forwarded, releasing the
// request's plugin state immediately instead of waiting for the staleness
// janitor. Two cases arise:
//
//   - The request exits before PreRequest: only pick-time reservation
//     entries exist, and deleting them rolls back the reservations.
//   - prepareRequest fails partway: runPreRequestPlugins does not stop at
//     the first error, so this producer's PreRequest may already have
//     converted the reservation into real in-flight counters. Deleting the
//     request's state then rolls those back too, which is correct: the
//     request is never forwarded.
func (p *InFlightLoadProducer) RequestAbandoned(_ context.Context, request *fwksched.InferenceRequest) {
	if request == nil || request.RequestID == "" || p.PluginState == nil {
		return
	}
	p.PluginState.Delete(request.RequestID)
}

func (p *InFlightLoadProducer) GetRequests(eid string) int64 {
	return p.requestTracker.get(eid)
}

// LocalInFlightLoad implements datalayer.LocalInFlightLoadReader. It includes
// this replica's pick-time reservations, as the InFlightLoad attribute does:
// the director releases the flow-control dispatch reservation as soon as the
// pick is reserved, so without them a request between pick and PreRequest
// would be counted nowhere.
func (p *InFlightLoadProducer) LocalInFlightLoad(endpointID string) (requests, tokens int64) {
	return p.requestTracker.get(endpointID) + p.reservationTracker.get(endpointID),
		p.tokenTracker.get(endpointID) + p.reservationTokenTracker.get(endpointID)
}

// concurrencyTracker manages thread-safe counters for inflight requests.
type concurrencyTracker struct {
	mu     sync.RWMutex
	counts map[string]*atomic.Int64
}

func newConcurrencyTracker() *concurrencyTracker {
	return &concurrencyTracker{
		counts: make(map[string]*atomic.Int64),
	}
}

func (t *concurrencyTracker) get(endpointID string) int64 {
	t.mu.RLock()
	counter, exists := t.counts[endpointID]
	t.mu.RUnlock()

	if !exists {
		return 0
	}
	return counter.Load()
}

func (t *concurrencyTracker) snapshot() map[string]int64 {
	t.mu.RLock()
	defer t.mu.RUnlock()

	result := make(map[string]int64, len(t.counts))
	for endpointID, counter := range t.counts {
		result[endpointID] = counter.Load()
	}
	return result
}

func (t *concurrencyTracker) inc(endpointID string) *atomic.Int64 {
	counter, _ := t.add(endpointID, 1)
	return counter
}

// add applies delta to the endpoint's counter, creating it if absent, and returns the exact
// *atomic.Int64 instance that was mutated along with the counter's value immediately before
// delta was applied. Callers retain the returned pointer so the matching decrement always
// lands on this same instance, even if the endpoint is later deleted (flap) and a new
// counter is created under the same ID. See addedTokensEntry.
func (t *concurrencyTracker) add(endpointID string, delta int64) (*atomic.Int64, int64) {
	t.mu.RLock()
	counter, exists := t.counts[endpointID]
	t.mu.RUnlock()

	if exists {
		return counter, counter.Add(delta) - delta
	}

	t.mu.Lock()
	defer t.mu.Unlock()

	if counter, exists = t.counts[endpointID]; exists {
		return counter, counter.Add(delta) - delta
	}

	counter = &atomic.Int64{}
	counter.Store(delta)
	t.counts[endpointID] = counter
	return counter, 0
}

// decrementClamped subtracts delta from counter with a hard floor at zero, following the canonical
// CAS-floor pattern of predictedlatency.decrementEndpointCounter. It takes a bare *atomic.Int64,
// not a sync.Map entry, because callers decrement the captured counter instance for their request,
// which may be an orphaned counter after an endpoint flap and so must not be looked up in or
// deleted from the live map.
//
// The floor is defense-in-depth: the captured-instance routing already keeps a release on its own
// counter, and the floor additionally guarantees a release can never drive a counter negative. The
// CAS loop keeps the floor race-safe against a concurrent inc on the same live instance: a plain
// Add then Store(0) could clobber that inc.
func decrementClamped(counter *atomic.Int64, delta int64) {
	for {
		current := counter.Load()
		if current <= 0 {
			return
		}
		next := current - delta
		if next < 0 {
			next = 0
		}
		if counter.CompareAndSwap(current, next) {
			return
		}
	}
}

func (t *concurrencyTracker) delete(endpointID string) {
	t.mu.Lock()
	defer t.mu.Unlock()
	delete(t.counts, endpointID)
}
