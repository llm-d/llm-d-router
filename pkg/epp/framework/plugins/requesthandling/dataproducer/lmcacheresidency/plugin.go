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

// Package lmcacheresidency implements lmcache-residency-producer. The
// producer keeps an index of the chunks that each LMCache server holds and
// on which tier. For each request it hashes the tokenized prompt into
// LMCache chunk keys and writes a ResidencyMatchInfo attribute on each
// endpoint: the prefix of the prompt that the endpoint can read through the
// LMCache server of its node.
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

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrlmcache "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/lmcache"
	attrtopology "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/topology"
	tokenproducer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/lmcacheresidency/coord"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/lmcacheresidency/feed"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/lmcacheresidency/hash"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/lmcacheresidency/index"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/lmcacheresidency/mpmetrics"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/preciseprefixcache"
)

// Config is the parameters block of the plugin.
type Config struct {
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
	// TopologyProducerName selects the topology-extractor instance that
	// gives the node name of each endpoint. Empty selects the default one.
	TopologyProducerName string `json:"topologyProducerName,omitempty"`
	// ServerMetricsPort is the LMCache servers' HTTP metrics port (--http-port).
	// When set, the producer polls each server's in-flight retrieves and
	// stores and publishes them on MatchInfo, so the scorer sees the fetch
	// load of every pod on the node, also from other EPP replicas or pools.
	// 0 (the default) disables it.
	ServerMetricsPort int `json:"serverMetricsPort"`
	// ServerMetricsInterval between polls of the server metrics. Default 500ms.
	ServerMetricsInterval string `json:"serverMetricsInterval"`
	// SharedIndexProducerRef is the name of a precise-prefix-cache-producer
	// instance. When it is set, the producer keeps the chunk placements in
	// the kvblock index of that instance (each entry has a node or pool
	// scope) and gives it the cached prefix of each tier, which that instance
	// writes into PrefixCacheMatchInfo.CachedBlocksByTier. The producer then
	// publishes no ResidencyMatchInfo. That instance must be before this
	// plugin in the configuration.
	SharedIndexProducerRef string `json:"sharedIndexProducerRef,omitempty" pluginRef:""`
	// TierNames are the device tier names of the LMCache tiers in the shared
	// index. Defaults: l1 "cpu", l2 "storage", sharedL2 "shared_storage".
	TierNames index.TierNames `json:"tierNames,omitempty"`
}

type resolved struct {
	poll, stale, serverMetrics time.Duration
	resync                     time.Duration // 0: each poll is a full snapshot
	keyCountTolerance          float64
	kafka                      []string
}

func (c *Config) resolve() (resolved, error) {
	var r resolved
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
	if c.ServerMetricsPort < 0 || c.ServerMetricsPort > 65535 {
		return r, fmt.Errorf("serverMetricsPort %d: want 0 (off) or a port", c.ServerMetricsPort)
	}
	if c.ServerMetricsInterval == "" {
		r.serverMetrics = 500 * time.Millisecond
	} else if r.serverMetrics, err = time.ParseDuration(c.ServerMetricsInterval); err != nil {
		return r, fmt.Errorf("serverMetricsInterval: %w", err)
	}
	if r.serverMetrics <= 0 {
		return r, errors.New("serverMetricsInterval must be > 0")
	}
	return r, nil
}

// Producer is the plugin.
type Producer struct {
	typedName plugin.TypedName
	dk        plugin.DataKey
	cfg       Config
	res       resolved
	hasher    *hash.Hasher
	ix        *index.Index
	// shared is true when the placements are in the index of a
	// precise-prefix-cache-producer and the result goes to that producer.
	shared bool
	// epServers is the server of each endpoint (datalayer ID to server id),
	// recorded by Produce in shared mode.
	epServers sync.Map
	topoKey   plugin.DataKey
	poller    *feed.Poller
	kafka     *feed.KafkaConsumer
	load      *mpmetrics.Poller // nil when serverMetricsPort is 0
	log       logr.Logger
	kvRanks   []int
	metrics   *metrics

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
	_ fwkrh.DataProducer = &Producer{}
	_ plugin.StateDumper = &Producer{}
)

// Factory builds the plugin from its parameters.
func Factory(name string, decoder *json.Decoder, handle plugin.Handle) (plugin.Plugin, error) {
	var cfg Config
	if decoder != nil {
		if err := decoder.Decode(&cfg); err != nil {
			return nil, fmt.Errorf("%s parameters: %w", attrlmcache.ResidencyProducerType, err)
		}
	}
	ctx := handle.Context()
	var host preciseprefixcache.TierSourceHost
	if cfg.SharedIndexProducerRef != "" {
		h, ok := handle.Plugin(cfg.SharedIndexProducerRef).(preciseprefixcache.TierSourceHost)
		if !ok {
			return nil, fmt.Errorf("%s sharedIndexProducerRef %q: no %s plugin with this name is defined before this plugin",
				attrlmcache.ResidencyProducerType, cfg.SharedIndexProducerRef, preciseprefixcache.PluginType)
		}
		host = h
	}
	p, err := NewWithHost(ctx, name, cfg, handle.Metrics(), host)
	if err != nil {
		return nil, err
	}
	p.Start(ctx)
	return p, nil
}

// New builds a producer without starting its feeds.
func New(ctx context.Context, name string, cfg Config, reg prometheus.Registerer) (*Producer, error) {
	return NewWithHost(ctx, name, cfg, reg, nil)
}

// NewWithHost builds a producer without starting its feeds. With a host, the
// producer keeps its placements in the index of the host and registers as a
// tier source of the host.
func NewWithHost(ctx context.Context, name string, cfg Config, reg prometheus.Registerer, host preciseprefixcache.TierSourceHost) (*Producer, error) {
	res, err := cfg.resolve()
	if err != nil {
		return nil, err
	}
	p := &Producer{
		typedName: plugin.TypedName{Type: attrlmcache.ResidencyProducerType, Name: name},
		dk:        attrlmcache.ResidencyDataKey.WithNonEmptyProducerName(name),
		cfg:       cfg,
		res:       res,
		hasher:    hash.New(cfg.ChunkSize),
		ix:        index.New(),
		shared:    host != nil,
		topoKey:   attrtopology.TopologyAttributeKey.WithNonEmptyProducerName(cfg.TopologyProducerName),
		log:       log.FromContext(ctx).WithName(attrlmcache.ResidencyProducerType),
	}
	if host != nil {
		p.ix = index.NewShared(host.KVBlockIndex(), cfg.TierNames)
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
	if cfg.ServerMetricsPort > 0 {
		p.load = mpmetrics.New(cfg.ServerMetricsPort, res.serverMetrics, p.serverTargets, p.log)
	}
	if len(res.kafka) > 0 {
		k, err := feed.NewKafkaConsumer(feed.KafkaConfig{BootstrapServers: res.kafka, Topic: cfg.Topic, Group: cfg.ConsumerGroup}, p.ix, p.log)
		if err != nil {
			return nil, err
		}
		p.kafka = k
	}
	if host != nil {
		host.AddTierSource(p)
	}
	p.log.Info("LMCache residency producer configured", "sharedIndex", p.shared, "coordinator", cfg.CoordinatorURL, "kafka", res.kafka, "pollInterval", res.poll.String(), "resyncInterval", res.resync.String(), "staleAfter", res.stale.String(), "chunkSize", cfg.ChunkSize, "worldSize", cfg.WorldSize, "l2Order", cfg.L2Order, "serverMetricsPort", cfg.ServerMetricsPort, "serverMetricsInterval", res.serverMetrics.String())
	return p, nil
}

// serverTargets lists the registered servers that have an IP, for the
// metrics poller. The IP is the one the server registered with the
// coordinator; its metrics endpoint is serverMetricsPort on that IP.
func (p *Producer) serverTargets() []mpmetrics.Target {
	ids := p.ix.Servers()
	out := make([]mpmetrics.Target, 0, len(ids))
	for _, id := range ids {
		if s := p.ix.Server(id); s != nil && s.IP != "" {
			out = append(out, mpmetrics.Target{ID: id, IP: s.IP})
		}
	}
	return out
}

// Start runs the feeds (snapshot first, then the stream) and the node map.
func (p *Producer) Start(ctx context.Context) {
	go func() {
		if err := p.poller.LoadOnce(ctx); err != nil {
			p.log.Error(err, "first coordinator snapshot failed; scoring stays neutral until one succeeds")
		}
		if p.kafka != nil {
			go p.kafka.Run(ctx)
		}
		if p.load != nil {
			go p.load.Run(ctx)
		}
		p.poller.Tick(ctx) // the first snapshot was taken above; Run would take it again
	}()
}

// TypedName implements plugin.Plugin.
func (p *Producer) TypedName() plugin.TypedName { return p.typedName }

// Produces declares the per-endpoint attribute.
func (p *Producer) Produces() map[plugin.DataKey]any {
	if p.shared {
		return map[plugin.DataKey]any{}
	}
	return map[plugin.DataKey]any{p.dk: attrlmcache.ResidencyMatchInfo{}}
}

// Consumes declares the tokenized prompt from token-producer.
func (p *Producer) Consumes() plugin.DataDependencies {
	return plugin.DataDependencies{
		Required: map[plugin.DataKey]any{
			tokenproducer.TokenizedPromptDataKey: plugin.ConsumedData{
				Type: fwkrequest.TokenizedRequest{},
				Matches: plugin.MatchKeyValues(map[string]string{
					tokenproducer.AttrExactTokens: tokenproducer.ExactTokensTrue,
				}),
			},
		},
		Optional: map[plugin.DataKey]any{p.topoKey: attrtopology.Topology{}},
	}
}

// DataKey returns the key consumers must use for this instance.
func (p *Producer) DataKey() plugin.DataKey { return p.dk }

func (p *Producer) modelName(target string) string {
	if m, ok := p.cfg.ModelNames[target]; ok {
		return m
	}
	return p.cfg.ModelName
}

// serverFor maps an endpoint to the LMCache server of its node, or "". The
// node name comes from the Topology attribute. An LMCache server that runs
// with host networking registers with the node IP, so the node address of the
// endpoint finds it when the attribute is absent.
func (p *Producer) serverFor(ep fwksched.Endpoint) string {
	if topo, ok := fwkdl.ReadAttribute[*attrtopology.Topology](ep, p.topoKey); ok && topo.Hostname != "" {
		if s := p.ix.ServerForNode(topo.Hostname); s != "" {
			return s
		}
	}
	if addr := ep.GetMetadata().GetNodeAddress(); addr != "" {
		return p.ix.ServerForIP(addr)
	}
	return ""
}

// cachedServerFor returns the server that Produce recorded for the endpoint.
// For an endpoint that Produce did not see yet, it uses the node address,
// which is metadata and needs no attribute.
func (p *Producer) cachedServerFor(ep fwksched.Endpoint) string {
	md := ep.GetMetadata()
	if md == nil {
		return ""
	}
	if v, ok := p.epServers.Load(md.ID); ok {
		if s := v.(string); s != "" {
			return s
		}
	}
	if addr := md.GetNodeAddress(); addr != "" {
		return p.ix.ServerForIP(addr)
	}
	return ""
}

// Produce publishes a MatchInfo on every candidate endpoint.
func (p *Producer) Produce(ctx context.Context, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) error {
	if p.shared {
		// The precise producer calls TierPrefixTokens and publishes the
		// result. That call runs in the data scope of the precise producer,
		// which cannot read the Topology attribute. Record the server of each
		// endpoint here, in the scope of this plugin.
		for _, ep := range endpoints {
			if md := ep.GetMetadata(); md != nil {
				p.epServers.Store(md.ID, p.serverFor(ep))
			}
		}
		return nil
	}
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
	base := attrlmcache.ResidencyMatchInfo{ChunkSize: p.cfg.ChunkSize, TotalChunks: len(digests), PromptTokens: len(tokens), NoData: noData}

	if noData || model == "" || len(digests) == 0 {
		if model == "" && len(tokens) > 0 {
			p.metrics.noModel.Inc()
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		for _, ep := range endpoints {
			info := base
			info.Server = p.serverFor(ep)
			info.TiersByCount = map[string]int{}
			ep.Put(p.dk, &info)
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
	servers := make([]string, 0, len(endpoints))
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
	matches := p.ix.Lookup(index.Query{Keys: keys, Servers: servers, L2Order: p.cfg.L2Order, StaleAfter: p.res.stale})
	var loads map[string]mpmetrics.Load
	if p.load != nil {
		loads = p.load.Snapshot()
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	hit := false
	for _, ep := range endpoints {
		info := base
		info.Server = byEndpoint[ep]
		info.TiersByCount = map[string]int{}
		if info.Server == "" {
			info.Unknown = true
			p.metrics.noServer.Inc()
		} else {
			m := matches[info.Server]
			info.Tiers, info.Backends, info.Unknown, info.Incomplete = m.Tiers, m.Backends, m.Unknown, m.Incomplete
			for _, t := range m.Tiers {
				info.TiersByCount[t]++
			}
			if len(m.Tiers) > 0 {
				hit = true
			}
			if m.Unknown {
				p.metrics.unknownServer.Inc()
			}
			if l, ok := loads[info.Server]; ok {
				info.ServerRetrieves, info.ServerStores, info.ServerLoadAt = l.Retrieves, l.Stores, l.At
			}
		}
		ep.Put(p.dk, &info)
	}
	st := p.ix.Stats()
	p.metrics.indexKeys.Set(float64(st.Keys))
	p.metrics.indexServers.Set(float64(st.Servers))
	switch {
	case hit:
		p.metrics.prompts.WithLabelValues("hit").Inc()
	case st.Keys == 0:
		p.metrics.prompts.WithLabelValues("no_index").Inc()
	default:
		p.metrics.prompts.WithLabelValues("miss").Inc()
	}
	return nil
}

var _ preciseprefixcache.TierSource = &Producer{}

// TierPrefixTokens implements preciseprefixcache.TierSource. For each
// endpoint whose node has a known LMCache server, it returns the cached
// prefix in tokens for each tier name of the index. A tier with no chunk has
// the value 0, so the value of the server replaces an older value for that
// tier. An endpoint with no server, or with a server that sent no event
// within staleAfter, is absent.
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
		s := p.cachedServerFor(ep)
		byEndpoint[ep] = s
		if s != "" && !seen[s] {
			seen[s] = true
			servers = append(servers, s)
		}
	}
	matches := p.ix.LookupByTier(index.Query{Keys: keys, Servers: servers, L2Order: p.cfg.L2Order, StaleAfter: p.res.stale})
	if ctx.Err() != nil {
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
		"configCheck":  p.configMismatch(),
		"index":        st,
		"servers":      map[string]any{},
		"totalServers": total,
		"maxServers":   maxDumpServers,
		"poller":       map[string]any{"loads": p.poller.Loads(), "failures": p.poller.Failures(), "lastOK": p.poller.LastOK(), "onDemand": p.poller.OnDemand(), "resyncs": p.poller.Resyncs(), "skipped": p.poller.Skipped(), "checkFailures": p.poller.CheckFailures()},
		"kafka":        p.kafka != nil,
		"sharedIndex":  p.shared,
		"tierNames":    p.ix.TierNames(),
		"kvRanks":      p.kvRanks,
		"l2Order":      p.cfg.L2Order,
		"chunkSz":      p.cfg.ChunkSize,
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
	if p.load != nil {
		scrapes, failures := p.load.Counters()
		all := p.load.Snapshot()
		load := make(map[string]mpmetrics.Load, len(ids))
		for _, id := range ids {
			if l, ok := all[id]; ok {
				load[id] = l
			}
		}
		out["serverLoad"] = map[string]any{"port": p.cfg.ServerMetricsPort, "interval": p.res.serverMetrics.String(), "scrapes": scrapes, "failures": failures, "servers": load}
	}
	return json.Marshal(out)
}

// LoadOnce reads one directory snapshot from the coordinator.
func (p *Producer) LoadOnce(ctx context.Context) error { return p.poller.LoadOnce(ctx) }

// ConfigParser decodes the plugin parameters. The loader uses it to create
// this producer after the plugin that sharedIndexProducerRef names.
func ConfigParser(decoder *json.Decoder, _ plugin.Handle) (any, error) {
	var cfg Config
	if decoder != nil {
		if err := decoder.Decode(&cfg); err != nil {
			return nil, fmt.Errorf("%s parameters: %w", attrlmcache.ResidencyProducerType, err)
		}
	}
	return &cfg, nil
}
