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

// Package lmcacheresidency implements lmcache-residency-producer. The plugin
// keeps the chunks that each LMCache server holds, and their tier, in the
// kvblock index of a precise-prefix-cache-producer. For each request that
// producer asks this plugin for the prefix of the prompt that each endpoint
// can read through the LMCache server of its node, tier by tier, and writes
// it into PrefixCacheMatchInfo.CachedBlocksByTier.
//
// The index has two feeds. A snapshot of the coordinator directory (GET
// /directory/keys, GET /instances) gives the full state. A Kafka consumer of
// the cache-event topic applies each store and eviction after the snapshot.
// With Kafka, the producer reads the full directory again only for a
// reason: a sequence gap in the events of a server, a key count that is
// different from the directory, or a snapshot older than resyncInterval.
// Without Kafka, the producer reads the directory at each pollInterval.
package lmcacheresidency

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/go-logr/logr"
	"github.com/prometheus/client_golang/prometheus"
	"sigs.k8s.io/controller-runtime/pkg/log"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrtopology "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/topology"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/lmcacheresidency/coord"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/lmcacheresidency/feed"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/lmcacheresidency/hash"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/lmcacheresidency/index"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/preciseprefixcache"
)

// PluginType is the type name of the plugin.
const PluginType = "lmcache-residency-producer"

// Config is the parameters block of the plugin.
type Config struct {
	// SharedIndexProducerRef is the name of a precise-prefix-cache-producer
	// instance. It is required. The plugin keeps the chunk placements in the
	// kvblock index of that instance (each entry has a node or pool scope)
	// and gives it the cached prefix of each tier, which that instance writes
	// into PrefixCacheMatchInfo.CachedBlocksByTier. That instance also gives
	// the node of each endpoint: it reads the Topology attribute of the
	// topology-extractor that its topologyProducerName parameter selects.
	SharedIndexProducerRef string `json:"sharedIndexProducerRef" pluginRef:""`
	// CoordinatorURL is the LMCache coordinator, for the snapshot and the
	// registry (GET /directory/keys, GET /instances).
	CoordinatorURL string `json:"coordinatorURL"`
	// KafkaBootstrapServers (comma separated) enables the stream. Empty
	// means snapshot polling only.
	KafkaBootstrapServers string `json:"kafkaBootstrapServers"`
	// Topic is the cache-event topic. Default lmcache-cache-events.
	Topic string `json:"topic"`
	// ConsumerGroup for the stream. Default: llm-d-epp-<hostname>.
	ConsumerGroup string `json:"consumerGroup"`
	// PollInterval between directory snapshots. Default 1s without Kafka,
	// 60s with Kafka. 0 disables polling after the first load. With Kafka and
	// a ResyncInterval above 0, each interval is a check and not a snapshot:
	// see ResyncInterval.
	PollInterval string `json:"pollInterval"`
	// ResyncInterval applies with Kafka only. Above 0 (default 10m), the
	// producer reads the full directory only for a reason: no snapshot yet, a
	// sequence gap in the stream of a server, a key count of the directory
	// that is different from the key count of the index, or a last snapshot
	// that is older than ResyncInterval. It looks for a reason each
	// PollInterval. 0: each PollInterval is a full snapshot.
	ResyncInterval string `json:"resyncInterval"`
	// KeyCountTolerance is the part of the key count (0 to 1) by which the
	// directory and the index can be different without a full snapshot.
	// Default 0.01.
	KeyCountTolerance *float64 `json:"keyCountTolerance"`
	// ChunkSize and HashAlgorithm must equal the LMCache server's. Default 256, blake3.
	ChunkSize     int    `json:"chunkSize"`
	HashAlgorithm string `json:"hashAlgorithm"`
	// ModelName is the model_name LMCache keys carry (the engine's model path),
	// used for every request. ModelNames maps a request's target model to it
	// and takes precedence.
	ModelName  string            `json:"modelName"`
	ModelNames map[string]string `json:"modelNames"`
	// WorldSize and LocalWorldSize describe the engines' parallel layout; a
	// chunk counts only when the keys of every rank are present. Default 1.
	WorldSize      int `json:"worldSize"`
	LocalWorldSize int `json:"localWorldSize"`
	// ObjectGroups is the number of object groups per chunk. Default 1.
	ObjectGroups int `json:"objectGroups"`
	// L2Order lists the L2 adapter backends in the server's --l2-adapter
	// order, e.g. ["fs_native"]. Empty accepts any L2 placement.
	L2Order []string `json:"l2Order"`
	// StaleAfter is the silence after which a server's placements are not
	// trusted. Default 30s with Kafka, 3 x PollInterval without, and 0 (never)
	// when there is neither a stream nor polling.
	StaleAfter string `json:"staleAfter"`
	// LookupTimeout is the time limit of the index lookup of one request.
	// After it, the plugin gives no tier data for the request. Default 50ms.
	LookupTimeout string `json:"lookupTimeout,omitempty"`
	// TierNames are the device tier names of the LMCache tiers in the index. Defaults: l1 "cpu", l2 "storage", sharedL2 "shared_storage".
	TierNames index.TierNames `json:"tierNames,omitempty"`
}

type resolved struct {
	poll, stale       time.Duration
	lookup            time.Duration
	resync            time.Duration // 0: each poll is a full snapshot
	keyCountTolerance float64
	kafka             []string
}

func (c *Config) resolve() (resolved, error) {
	var r resolved
	if c.SharedIndexProducerRef == "" {
		return r, errors.New("sharedIndexProducerRef is required")
	}
	if c.CoordinatorURL == "" {
		return r, errors.New("coordinatorURL is required")
	}
	if c.ChunkSize == 0 {
		c.ChunkSize = 256
	}
	if c.HashAlgorithm == "" {
		c.HashAlgorithm = "blake3"
	}
	if c.HashAlgorithm != "blake3" {
		return r, fmt.Errorf("hashAlgorithm %q: only blake3 is implemented", c.HashAlgorithm)
	}
	if c.Topic == "" {
		c.Topic = "lmcache-cache-events"
	}
	if c.KafkaBootstrapServers != "" {
		for _, s := range strings.Split(c.KafkaBootstrapServers, ",") {
			if s = strings.TrimSpace(s); s != "" {
				r.kafka = append(r.kafka, s)
			}
		}
	}
	if c.ConsumerGroup == "" {
		h, _ := os.Hostname()
		c.ConsumerGroup = "llm-d-epp-" + h
	}
	if c.WorldSize == 0 {
		c.WorldSize = 1
	}
	if c.LocalWorldSize == 0 {
		c.LocalWorldSize = c.WorldSize
	}
	if c.ObjectGroups == 0 {
		c.ObjectGroups = 1
	}
	var err error
	if c.PollInterval == "" {
		r.poll = time.Second
		if len(r.kafka) > 0 {
			r.poll = time.Minute
		}
	} else if r.poll, err = time.ParseDuration(c.PollInterval); err != nil {
		return r, fmt.Errorf("pollInterval: %w", err)
	}
	if len(r.kafka) > 0 {
		if c.ResyncInterval == "" {
			r.resync = 10 * time.Minute
		} else if r.resync, err = time.ParseDuration(c.ResyncInterval); err != nil {
			return r, fmt.Errorf("resyncInterval: %w", err)
		}
	}
	r.keyCountTolerance = 0.01
	if c.KeyCountTolerance != nil {
		r.keyCountTolerance = *c.KeyCountTolerance
	}
	if r.keyCountTolerance < 0 || r.keyCountTolerance > 1 {
		return r, errors.New("keyCountTolerance must be in 0..1")
	}
	if c.StaleAfter == "" {
		switch {
		case len(r.kafka) > 0:
			r.stale = 30 * time.Second
		case r.poll > 0:
			r.stale = 3 * r.poll
		default:
			r.stale = 0 // one snapshot and no stream: nothing refreshes LastSeen, so nothing goes stale
		}
	} else if r.stale, err = time.ParseDuration(c.StaleAfter); err != nil {
		return r, fmt.Errorf("staleAfter: %w", err)
	}
	if c.LookupTimeout == "" {
		r.lookup = 50 * time.Millisecond
	} else if r.lookup, err = time.ParseDuration(c.LookupTimeout); err != nil {
		return r, fmt.Errorf("lookupTimeout: %w", err)
	}
	if r.lookup <= 0 {
		return r, errors.New("lookupTimeout must be > 0")
	}
	return r, nil
}

// Producer is the plugin. It is a tier source of a
// precise-prefix-cache-producer.
type Producer struct {
	typedName plugin.TypedName
	cfg       Config
	res       resolved
	hasher    *hash.Hasher
	ix        *index.Index
	// topoKey is the key of the Topology attribute that the host consumes.
	topoKey plugin.DataKey
	poller  *feed.Poller
	kafka   *feed.KafkaConsumer
	log     logr.Logger
	kvRanks []int
	metrics *metrics

	// configMu guards lastCheck, the last configuration check result.
	configMu  sync.Mutex
	lastCheck configCheck
}

// configCheck lists the configured model and L2 adapter names that the last
// snapshot does not contain. Such a name matches no chunk.
type configCheck struct {
	MissingModels     []string `json:"missingModels"`
	MissingL2Adapters []string `json:"missingL2Adapters"`
	SnapshotModels    []string `json:"snapshotModels"`
	SnapshotL2        []string `json:"snapshotL2Adapters"`
}

var (
	_ plugin.Plugin                 = &Producer{}
	_ plugin.StateDumper            = &Producer{}
	_ preciseprefixcache.TierSource = &Producer{}
)

// decodeConfig reads the parameters block. It rejects a field that it does
// not know.
func decodeConfig(decoder *json.Decoder) (Config, error) {
	var cfg Config
	if decoder != nil {
		decoder.DisallowUnknownFields()
		if err := decoder.Decode(&cfg); err != nil {
			return cfg, fmt.Errorf("%s parameters: %w", PluginType, err)
		}
	}
	return cfg, nil
}

// Factory builds the plugin from its parameters.
func Factory(name string, decoder *json.Decoder, handle plugin.Handle) (plugin.Plugin, error) {
	cfg, err := decodeConfig(decoder)
	if err != nil {
		return nil, err
	}
	if cfg.SharedIndexProducerRef == "" {
		return nil, fmt.Errorf("%s: sharedIndexProducerRef is required", PluginType)
	}
	host, ok := handle.Plugin(cfg.SharedIndexProducerRef).(preciseprefixcache.TierSourceHost)
	if !ok {
		return nil, fmt.Errorf("%s sharedIndexProducerRef %q: no %s plugin with this name is defined before this plugin",
			PluginType, cfg.SharedIndexProducerRef, preciseprefixcache.PluginType)
	}
	ctx := handle.Context()
	p, err := New(ctx, name, cfg, handle.Metrics(), host)
	if err != nil {
		return nil, err
	}
	p.Start(ctx)
	return p, nil
}

// New builds the plugin without starting its feeds. The plugin keeps its
// placements in the index of the host and registers as a tier source of the
// host.
func New(ctx context.Context, name string, cfg Config, reg prometheus.Registerer, host preciseprefixcache.TierSourceHost) (*Producer, error) {
	if host == nil {
		return nil, errors.New("a precise-prefix-cache-producer is required")
	}
	res, err := cfg.resolve()
	if err != nil {
		return nil, err
	}
	p := &Producer{
		typedName: plugin.TypedName{Type: PluginType, Name: name},
		cfg:       cfg,
		res:       res,
		hasher:    hash.New(cfg.ChunkSize),
		ix:        index.New(host.KVBlockIndex(), cfg.TierNames),
		topoKey:   host.TopologyDataKey(),
		log:       log.FromContext(ctx).WithName(PluginType),
	}
	for r := 0; r < cfg.WorldSize; r++ {
		p.kvRanks = append(p.kvRanks, coord.KVRank(cfg.WorldSize, r, cfg.LocalWorldSize, r%cfg.LocalWorldSize))
	}
	m, err := newMetrics(reg, name)
	if err != nil {
		return nil, err
	}
	p.metrics = m
	client := coord.NewClient(cfg.CoordinatorURL, 10*time.Second)
	p.poller = feed.NewPoller(client, p.ix, res.poll, p.log)
	p.poller.OnLoad = p.checkConfig
	if res.resync > 0 {
		p.poller.SetOnDemand(res.resync, res.keyCountTolerance)
	}
	if len(res.kafka) > 0 {
		k, err := feed.NewKafkaConsumer(feed.KafkaConfig{BootstrapServers: res.kafka, Topic: cfg.Topic, Group: cfg.ConsumerGroup}, p.ix, p.log)
		if err != nil {
			return nil, err
		}
		p.kafka = k
	}
	host.AddTierSource(p)
	p.log.Info("LMCache residency producer configured", "prefixProducer", cfg.SharedIndexProducerRef, "coordinator", cfg.CoordinatorURL, "kafka", res.kafka, "pollInterval", res.poll.String(), "resyncInterval", res.resync.String(), "staleAfter", res.stale.String(), "lookupTimeout", res.lookup.String(), "chunkSize", cfg.ChunkSize, "worldSize", cfg.WorldSize, "l2Order", cfg.L2Order)
	return p, nil
}

// Start runs the feeds: the snapshot first, then the stream.
func (p *Producer) Start(ctx context.Context) {
	go func() {
		if err := p.poller.LoadOnce(ctx); err != nil {
			p.log.Error(err, "first coordinator snapshot failed; the plugin gives no tier data until one succeeds")
		}
		if p.kafka != nil {
			go p.kafka.Run(ctx)
		}
		p.poller.Tick(ctx) // the first snapshot was taken above; Run would take it again
	}()
}

// TypedName implements plugin.Plugin.
func (p *Producer) TypedName() plugin.TypedName { return p.typedName }

func (p *Producer) modelName(target string) string {
	if m, ok := p.cfg.ModelNames[target]; ok {
		return m
	}
	return p.cfg.ModelName
}

// serverFor maps an endpoint to the LMCache server of its node, or "". The
// node name comes from the Topology attribute, which the host declares as an
// optional input. An LMCache server that runs with host networking registers
// with the node IP, so the node address of the endpoint finds it when the
// attribute is absent.
func (p *Producer) serverFor(ep fwksched.Endpoint) string {
	if topo, ok := fwkdl.ReadAttribute[*attrtopology.Topology](ep, p.topoKey); ok && topo != nil && topo.Hostname != "" {
		if s := p.ix.ServerForNode(topo.Hostname); s != "" {
			return s
		}
	}
	if md := ep.GetMetadata(); md != nil {
		if addr := md.GetNodeAddress(); addr != "" {
			return p.ix.ServerForIP(addr)
		}
	}
	return ""
}

// TierPrefixTokens implements preciseprefixcache.TierSource. For each
// endpoint whose node has a known LMCache server, it returns the cached
// prefix in tokens for each tier name of the index. A tier with no chunk has
// the value 0, so the value of the server replaces an older value for that
// tier. An endpoint with no server, or with a server that sent no event
// within staleAfter, is absent. The result is nil when the index lookup fails
// or does not end within lookupTimeout.
func (p *Producer) TierPrefixTokens(ctx context.Context, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) map[fwkdl.ID]map[string]int {
	start := time.Now()
	defer func() { p.metrics.produce.Observe(time.Since(start).Seconds()) }()

	noData := p.poller.Loads() == 0 && (p.kafka == nil || p.kafka.LastReceived().IsZero())
	var tokens []uint32
	var salt string
	if request != nil && request.Body != nil && request.Body.TokenizedRequest != nil && len(request.Body.TokenizedRequest.Prompts) > 0 {
		tokens = request.Body.TokenizedRequest.Prompts[0].TokenIDs
		salt = request.Body.TokenizedRequest.CacheSalt
	}
	model := ""
	if request != nil {
		model = p.modelName(request.TargetModel)
	}
	digests := p.hasher.ChunkHashes(tokens)
	if noData || model == "" || len(digests) == 0 {
		if model == "" && len(tokens) > 0 {
			p.metrics.noModel.Inc()
		}
		if noData {
			p.metrics.tierRequests.WithLabelValues("no_data").Inc()
		}
		return nil
	}
	keys := make([][]index.Key, len(digests))
	for i, d := range digests {
		ks := make([]index.Key, 0, len(p.kvRanks)*p.cfg.ObjectGroups)
		for _, r := range p.kvRanks {
			for g := 0; g < p.cfg.ObjectGroups; g++ {
				ks = append(ks, index.Key{ModelName: model, CacheSalt: salt, KVRank: r, ObjectGroup: g, Hash: d})
			}
		}
		keys[i] = ks
	}
	var servers []string
	byEndpoint := make(map[fwksched.Endpoint]string, len(endpoints))
	seen := map[string]bool{}
	for _, ep := range endpoints {
		s := p.serverFor(ep)
		byEndpoint[ep] = s
		if s != "" && !seen[s] {
			seen[s] = true
			servers = append(servers, s)
		}
	}
	// The lookup holds no lock of the index. It ends with the request or
	// after lookupTimeout. A lookup that fails gives no data: a tier with the
	// value 0 would replace the value that the host has for that tier.
	lookupCtx, cancel := context.WithTimeout(ctx, p.res.lookup)
	matches, err := p.ix.LookupByTier(lookupCtx, index.Query{Keys: keys, Servers: servers, L2Order: p.cfg.L2Order, StaleAfter: p.res.stale})
	cancel()
	if err != nil || ctx.Err() != nil {
		p.metrics.tierRequests.WithLabelValues("error").Inc()
		return nil
	}
	names := p.ix.TierNames()
	chunk := p.cfg.ChunkSize
	out := make(map[fwkdl.ID]map[string]int, len(endpoints))
	hit := false
	for _, ep := range endpoints {
		md := ep.GetMetadata()
		if md == nil {
			continue
		}
		server := byEndpoint[ep]
		if server == "" {
			p.metrics.noServer.Inc()
			continue
		}
		m := matches[server]
		if m.Unknown {
			p.metrics.unknownServer.Inc()
			continue
		}
		tiers := map[string]int{names.L1: 0, names.L2: 0, names.SharedL2: 0}
		longest := 0
		for tier, n := range m.Chunks {
			tiers[tier] = n * chunk
			longest = max(longest, n)
		}
		if m.ReadOrder > 0 {
			hit = true
		}
		// The chunks that LMCache reads and that no tier prefix covers: the
		// prefix changes tier in the middle, and a prefix for each tier
		// cannot say this.
		p.metrics.tierReadChunks.Add(float64(m.ReadOrder))
		p.metrics.tierLostChunks.Add(float64(m.ReadOrder - longest))
		if m.ReadOrder > longest {
			p.metrics.tierLostEndpoints.Inc()
		}
		out[md.ID] = tiers
	}
	st := p.ix.Stats()
	p.metrics.indexKeys.Set(float64(st.Keys))
	p.metrics.indexServers.Set(float64(st.Servers))
	if hit {
		p.metrics.tierRequests.WithLabelValues("hit").Inc()
	} else {
		p.metrics.tierRequests.WithLabelValues("miss").Inc()
	}
	return out
}

// checkConfig compares the configured model paths and L2 adapter order
// with the names the last snapshot contains, after every load. It logs a
// change and sets the config_missing gauges; a snapshot with no keys says
// nothing and is skipped.
func (p *Producer) checkConfig() {
	models, l2 := p.ix.Models(), p.ix.L2Backends()
	if len(models) == 0 {
		return
	}
	in := func(list []string, x string) bool {
		for _, v := range list {
			if v == x {
				return true
			}
		}
		return false
	}
	c := configCheck{SnapshotModels: models, SnapshotL2: l2, MissingModels: []string{}, MissingL2Adapters: []string{}}
	seen := map[string]bool{}
	for _, m := range append([]string{p.cfg.ModelName}, mapValues(p.cfg.ModelNames)...) {
		if m == "" || seen[m] {
			continue
		}
		seen[m] = true
		if !in(models, m) {
			c.MissingModels = append(c.MissingModels, m)
		}
	}
	if len(l2) > 0 {
		for _, a := range p.cfg.L2Order {
			if !in(l2, a) {
				c.MissingL2Adapters = append(c.MissingL2Adapters, a)
			}
		}
	}
	sort.Strings(c.MissingModels)
	sort.Strings(c.MissingL2Adapters)
	p.metrics.configMissing.WithLabelValues("model").Set(float64(len(c.MissingModels)))
	p.metrics.configMissing.WithLabelValues("l2_adapter").Set(float64(len(c.MissingL2Adapters)))

	p.configMu.Lock()
	changed := strings.Join(c.MissingModels, ",") != strings.Join(p.lastCheck.MissingModels, ",") ||
		strings.Join(c.MissingL2Adapters, ",") != strings.Join(p.lastCheck.MissingL2Adapters, ",")
	p.lastCheck = c
	p.configMu.Unlock()
	if changed {
		if len(c.MissingModels) > 0 || len(c.MissingL2Adapters) > 0 {
			p.log.Info("configured names are absent from the coordinator directory and match no LMCache chunk",
				"missingModels", c.MissingModels, "missingL2Adapters", c.MissingL2Adapters, "snapshotModels", models, "snapshotL2Adapters", l2)
		} else {
			p.log.Info("configured model names and L2 adapters all present in the coordinator directory", "models", models, "l2Adapters", l2)
		}
	}
}

func mapValues(m map[string]string) []string {
	out := make([]string, 0, len(m))
	for _, v := range m {
		out = append(out, v)
	}
	sort.Strings(out)
	return out
}

func (p *Producer) configMismatch() configCheck {
	p.configMu.Lock()
	defer p.configMu.Unlock()
	return p.lastCheck
}

// maxDumpServers caps the LMCache servers that DumpState lists.
const maxDumpServers = 64

// DumpState reports the index totals, the feed counters and the state of at
// most maxDumpServers LMCache servers, in the order of their IDs.
func (p *Producer) DumpState() (json.RawMessage, error) {
	st := p.ix.Stats()
	ids := p.ix.Servers()
	sort.Strings(ids)
	total := len(ids)
	if total > maxDumpServers {
		ids = ids[:maxDumpServers]
	}
	out := map[string]any{
		"configCheck":    p.configMismatch(),
		"index":          st,
		"servers":        map[string]any{},
		"totalServers":   total,
		"maxServers":     maxDumpServers,
		"poller":         map[string]any{"loads": p.poller.Loads(), "failures": p.poller.Failures(), "lastOK": p.poller.LastOK(), "onDemand": p.poller.OnDemand(), "resyncs": p.poller.Resyncs(), "skipped": p.poller.Skipped(), "checkFailures": p.poller.CheckFailures()},
		"kafka":          p.kafka != nil,
		"prefixProducer": p.cfg.SharedIndexProducerRef,
		"tierNames":      p.ix.TierNames(),
		"kvRanks":        p.kvRanks,
		"l2Order":        p.cfg.L2Order,
		"chunkSz":        p.cfg.ChunkSize,
	}
	servers := out["servers"].(map[string]any)
	for _, id := range ids {
		if s := p.ix.Server(id); s != nil {
			servers[id] = map[string]any{"node": s.Node, "p2p": s.P2P, "incarnation": s.Incarnation, "lastSeq": s.LastSeq, "incomplete": s.Incomplete, "lastSeen": s.LastSeen}
		}
	}
	if p.kafka != nil {
		rec, bat, bad, res := p.kafka.Counters()
		out["kafkaCounters"] = map[string]any{"records": rec, "batches": bat, "bad": bad, "results": res, "lastReceived": p.kafka.LastReceived()}
	}
	return json.Marshal(out)
}

// LoadOnce reads one directory snapshot from the coordinator.
func (p *Producer) LoadOnce(ctx context.Context) error { return p.poller.LoadOnce(ctx) }

// ConfigParser decodes the plugin parameters. The loader uses it to create
// this plugin after the plugin that sharedIndexProducerRef names.
func ConfigParser(decoder *json.Decoder, _ plugin.Handle) (any, error) {
	cfg, err := decodeConfig(decoder)
	if err != nil {
		return nil, err
	}
	return &cfg, nil
}
