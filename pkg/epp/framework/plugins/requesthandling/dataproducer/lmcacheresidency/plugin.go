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
// producer asks this plugin for the chunks of the prompt that each LMCache
// location holds, and for the locations that each endpoint reads through the
// LMCache server of its node. That producer matches them and writes the
// result into PrefixCacheMatchInfo.CachedBlocksByTier.
//
// The index has one feed. A snapshot of the coordinator directory (GET
// /directory/keys, GET /instances, GET /instances/usage) gives the full state. The producer reads
// the directory at each pollInterval.
package lmcacheresidency

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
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
	// PollInterval between directory snapshots. Default 1s. 0 disables
	// polling after the first load.
	PollInterval string `json:"pollInterval"`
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
	// trusted. Default 3 x PollInterval, and 0 (never) when there is no
	// polling.
	StaleAfter string `json:"staleAfter"`
	// LookupTimeout is the time limit of the index lookup of one request.
	// After it, the plugin gives no tier data for the request. Default 50ms.
	LookupTimeout string `json:"lookupTimeout,omitempty"`
	// TierNames are the device tier names of the LMCache tiers in the index. Defaults: l1 "node_cpu", l2 "storage", sharedL2 "shared_storage".
	TierNames index.TierNames `json:"tierNames,omitempty"`
	// EntriesPerKey is the maximum number of placements that the plugin puts
	// into one key of the kvblock index. It must not be more than the limit
	// of entries for each key of that index (podCacheSize of the in-memory
	// index, default 10). A chunk with more placements uses more keys.
	// Default 8.
	EntriesPerKey int `json:"entriesPerKey,omitempty"`
	// FullWriteInterval is the time between two full writes of the
	// placements into the kvblock index. Between them, a snapshot writes
	// only its changes. Default 1m.
	FullWriteInterval string `json:"fullWriteInterval,omitempty"`
}

type resolved struct {
	poll, stale time.Duration
	lookup      time.Duration
	fullWrite   time.Duration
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
	} else if r.poll, err = time.ParseDuration(c.PollInterval); err != nil {
		return r, fmt.Errorf("pollInterval: %w", err)
	}
	if c.StaleAfter == "" {
		// With no polling nothing refreshes LastSeen, so nothing goes stale.
		r.stale = 3 * r.poll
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
	if c.EntriesPerKey < 0 {
		return r, errors.New("entriesPerKey must be > 0")
	}
	if c.EntriesPerKey == 0 {
		c.EntriesPerKey = index.DefaultEntriesPerKey
	}
	if c.FullWriteInterval == "" {
		r.fullWrite = time.Minute
	} else if r.fullWrite, err = time.ParseDuration(c.FullWriteInterval); err != nil {
		return r, fmt.Errorf("fullWriteInterval: %w", err)
	}
	if r.fullWrite <= 0 {
		return r, errors.New("fullWriteInterval must be > 0")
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
	p.ix.SetEntriesPerKey(cfg.EntriesPerKey)
	p.ix.SetFullWriteInterval(res.fullWrite)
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
	host.AddTierSource(p)
	p.log.Info("LMCache residency producer configured", "prefixProducer", cfg.SharedIndexProducerRef, "coordinator", cfg.CoordinatorURL, "pollInterval", res.poll.String(), "staleAfter", res.stale.String(), "lookupTimeout", res.lookup.String(), "chunkSize", cfg.ChunkSize, "worldSize", cfg.WorldSize, "l2Order", cfg.L2Order)
	return p, nil
}

// Start runs the feed: the first snapshot, then one snapshot each interval.
func (p *Producer) Start(ctx context.Context) {
	go func() {
		if err := p.poller.LoadOnce(ctx); err != nil {
			p.log.Error(err, "first coordinator snapshot failed; the plugin gives no tier data until one succeeds")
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

// TierPlacements implements preciseprefixcache.TierSource. It returns the
// chunks of the prompt that each LMCache location holds, as token ranges,
// and for each endpoint whose node has a known LMCache server the locations
// that the server reads, in its read order. A chunk is in the result when a
// location has the keys of all its ranks and object groups, also when the
// chunk before it is in no location. An endpoint with no server, or with a
// server that no snapshot of the last staleAfter has, is absent. The result
// is nil when the index lookup fails or does not end within lookupTimeout.
func (p *Producer) TierPlacements(ctx context.Context, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) *preciseprefixcache.TierPlacements {
	start := time.Now()
	defer func() { p.metrics.produce.Observe(time.Since(start).Seconds()) }()

	noData := p.poller.Loads() == 0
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
	// after lookupTimeout. A lookup that fails gives no data.
	lookupCtx, cancel := context.WithTimeout(ctx, p.res.lookup)
	found, err := p.ix.LookupPlacements(lookupCtx, index.Query{Keys: keys, Servers: servers, L2Order: p.cfg.L2Order, StaleAfter: p.res.stale})
	cancel()
	if err != nil || ctx.Err() != nil {
		p.metrics.tierRequests.WithLabelValues("error").Inc()
		return nil
	}
	chunk := p.cfg.ChunkSize
	out := &preciseprefixcache.TierPlacements{
		Placements: make([]preciseprefixcache.TierPlacement, 0, len(found.Runs)),
		Readers:    make(map[fwkdl.ID][]string, len(endpoints)),
	}
	chunks, afterGap := 0, 0
	for _, run := range found.Runs {
		loc := found.Locations[run.Location]
		out.Placements = append(out.Placements, preciseprefixcache.TierPlacement{
			LocationID: loc.ID, Generation: loc.Generation, Tier: loc.Tier,
			StartToken: run.Start * chunk, EndToken: run.End * chunk,
		})
		chunks += run.End - run.Start
		if run.Start > 0 {
			afterGap += run.End - run.Start
		}
	}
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
		read := found.Servers[server]
		if read.Unknown {
			p.metrics.unknownServer.Inc()
			continue
		}
		out.Readers[md.ID] = read.Order
	}
	// The chunks of the placements, and the part of them that is in a run
	// that does not start at the first chunk of the prompt.
	p.metrics.placementChunks.Add(float64(chunks))
	p.metrics.sparseChunks.Add(float64(afterGap))
	st := p.ix.Stats()
	p.metrics.indexKeys.Set(float64(st.Keys))
	p.metrics.indexServers.Set(float64(st.Servers))
	if chunks > 0 {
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

// DumpState reports the index totals, the poller counters and the state of at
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
		"poller":         map[string]any{"loads": p.poller.Loads(), "failures": p.poller.Failures(), "lastOK": p.poller.LastOK()},
		"prefixProducer": p.cfg.SharedIndexProducerRef,
		"tierNames":      p.ix.TierNames(),
		"kvRanks":        p.kvRanks,
		"l2Order":        p.cfg.L2Order,
		"chunkSz":        p.cfg.ChunkSize,
	}
	servers := out["servers"].(map[string]any)
	for _, id := range ids {
		if s := p.ix.Server(id); s != nil {
			servers[id] = map[string]any{"node": s.Node, "p2p": s.P2P, "lastSeen": s.LastSeen}
		}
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
