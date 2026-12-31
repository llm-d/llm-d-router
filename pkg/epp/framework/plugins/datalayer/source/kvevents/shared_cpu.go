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

package kvevents

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/google/uuid"
	"k8s.io/apimachinery/pkg/labels"
	"sigs.k8s.io/controller-runtime/pkg/log"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/kvcache"
	"github.com/llm-d/llm-d-router/pkg/kvcache/metrics"
	events "github.com/llm-d/llm-d-router/pkg/kvevents"
)

const SharedCPUPluginType = "shared-cpu-events-source"

// A pool stream must describe a single compatible full-attention namespace.
type sharedCPUConfig struct {
	ModelName       string `json:"modelName"`
	ChunkSizeTokens int    `json:"chunkSizeTokens"`
	MinLoadTokens   int    `json:"minLoadTokens,omitempty"`
}

type poolMember struct {
	node string
	pod  string
}

// The location identifies the node across subscriptions. Each attachment
// lifetime has a distinct index key so retiring events cannot affect a new pool.
type nodePool struct {
	location    string
	generation  string
	readers     int
	unsupported bool
}

// SharedCPU tracks which rank endpoints share each node's CPU event stream.
// Index entries belong to the subscription, so detaching one reader cannot
// evict a chunk that another reader can still load.
type SharedCPU struct {
	config       sharedCPUConfig
	stream       *Source
	byGeneration map[string]*nodePool
	mu           sync.RWMutex
	members      map[fwkdl.ID]poolMember
	nodes        map[string]*nodePool
	version      atomic.Uint64
}

// SharedCPUFactory creates one pool subscriber per node with attached readers.
func SharedCPUFactory(name string, parameters *json.Decoder, handle plugin.Handle) (plugin.Plugin, error) {
	params := struct {
		events.Config
		sharedCPUConfig
	}{Config: *events.DefaultConfig()}
	// The engine port can expose a private CPU stream on the node IP.
	params.PodDiscoveryConfig.SocketPort = 0
	if parameters != nil {
		if err := parameters.Decode(&params); err != nil {
			return nil, fmt.Errorf("parse %s config: %w", SharedCPUPluginType, err)
		}
	}
	cfg, transport := params.sharedCPUConfig, &params.Config
	pd := transport.PodDiscoveryConfig
	if pd == nil || strings.TrimSpace(pd.PodLabelSelector) == "" {
		return nil, errors.New(SharedCPUPluginType + " requires a podLabelSelector for attached readers")
	}
	if pd.SocketPort < 1 || pd.SocketPort > 65535 {
		return nil, errors.New(SharedCPUPluginType + " requires an explicit socketPort in [1, 65535]")
	}
	if pd.SnapshotSocketPort < 0 || pd.SnapshotSocketPort > 65535 || pd.SnapshotSocketPort == pd.SocketPort {
		return nil, errors.New(SharedCPUPluginType + " requires a valid snapshotSocketPort distinct from socketPort")
	}
	if transport.TopicFilter != "kv@" {
		return nil, errors.New(SharedCPUPluginType + " requires topicFilter kv@ to receive every sequence number")
	}
	if pd.GrpcBasePort != 0 {
		return nil, errors.New(SharedCPUPluginType + " does not support grpcBasePort on a node-local pool")
	}
	if transport.EngineType != "" && transport.EngineType != events.EngineTypeVLLM {
		return nil, errors.New(SharedCPUPluginType + " requires vLLM events")
	}
	if cfg.ModelName == "" || cfg.ChunkSizeTokens <= 0 || cfg.MinLoadTokens < 0 || cfg.MinLoadTokens > cfg.ChunkSizeTokens {
		return nil, errors.New(SharedCPUPluginType + " requires modelName, positive chunkSizeTokens and minLoadTokens between zero and chunkSizeTokens")
	}
	if cfg.MinLoadTokens == 0 {
		cfg.MinLoadTokens = cfg.ChunkSizeTokens
	}
	d := &SharedCPU{
		config:       cfg,
		members:      make(map[fwkdl.ID]poolMember),
		nodes:        make(map[string]*nodePool),
		byGeneration: make(map[string]*nodePool),
		stream:       &Source{typedName: plugin.TypedName{Type: SharedCPUPluginType, Name: name}, ctx: handle.Context(), config: transport},
	}
	if err := d.stream.start(d, events.WithResetOnLoss()); err != nil {
		return nil, err
	}
	return d, nil
}

func (d *SharedCPU) TypedName() plugin.TypedName                  { return d.stream.TypedName() }
func (d *SharedCPU) DumpState() (json.RawMessage, error)          { return d.stream.DumpState() }
func (d *SharedCPU) RegisterDependencies(r fwkdl.Registrar) error { return d.stream.register(r, d) }

// MinLoadTokens is the smallest suffix the pool connector will load.
func (d *SharedCPU) MinLoadTokens() int { return d.config.MinLoadTokens }

// AddConsumer binds a precise index with a compatible block size.
func (d *SharedCPU) AddConsumer(owner plugin.TypedName, c events.EventConsumer, blockSize int) error {
	if blockSize <= 0 || d.config.ChunkSizeTokens%blockSize != 0 {
		return errors.New(SharedCPUPluginType + " chunkSizeTokens must be a multiple of blockSizeTokens")
	}
	if c == nil {
		return fmt.Errorf("%s bound a nil KV event consumer", owner)
	}
	return d.stream.AddConsumer(owner, sharedConsumer{EventConsumer: c, version: &d.version})
}

// Source can reset an individual consumer after a failed batch. Invalidate
// matches even when the other consumers keep their inventory.
type sharedConsumer struct {
	events.EventConsumer
	version *atomic.Uint64
}

func (c sharedConsumer) Reset(ctx context.Context, source events.EventSource) error {
	defer c.version.Add(1)
	return c.EventConsumer.Reset(ctx, source)
}

// Extract tracks reader membership independently of the engine publishers.
func (d *SharedCPU) Extract(ctx context.Context, event fwkdl.EndpointEvent) error {
	s := d.stream
	s.sealConsumers()
	meta := event.Endpoint.GetMetadata()
	if meta == nil || meta.ID.Name == "" {
		return nil
	}
	remove := event.Type == fwkdl.EventDelete
	var next poolMember
	if !remove && meta.Address != "" && meta.Port != "" && net.ParseIP(meta.NodeAddress) != nil && d.stream.selector.Matches(labels.Set(meta.Labels)) {
		next = poolMember{node: meta.NodeAddress, pod: PodIdentifier(meta)}
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	old := d.members[meta.ID]
	if old == next {
		return nil
	}
	if old.node != "" {
		delete(d.members, meta.ID)
		pool := d.nodes[old.node]
		pool.readers--
		if pool.readers == 0 {
			delete(d.nodes, old.node)
			delete(d.byGeneration, pool.generation)
			s.subscribers.RemoveSubscriber(ctx, pool.location)
		}
		d.version.Add(1)
	}
	if next.node == "" {
		return nil
	}
	pool := d.nodes[next.node]
	if pool == nil {
		location := "shared-cpu/" + s.typedName.Name + "/" + next.node
		generation := "shared-cpu/" + uuid.NewString()
		// Both ports belong to the node publisher, without a rank offset.
		address, snapshot := SubscriberEndpoints(&fwkdl.EndpointMetadata{Address: next.node}, s.config.PodDiscoveryConfig)
		if err := s.subscribers.EnsureSubscriber(s.ctx, location, generation, address, snapshot, s.config.TopicFilter, true); err != nil {
			return err
		}
		pool = &nodePool{location: location, generation: generation}
		d.nodes[next.node] = pool
		d.byGeneration[generation] = pool
	}
	pool.readers++
	d.members[meta.ID] = next
	return nil
}

// Version changes when a binding or pool inventory is invalidated.
func (d *SharedCPU) Version() uint64 { return d.version.Load() }

// Reader resolves only a currently attached endpoint with matching identity.
func (d *SharedCPU) Reader(meta *fwkdl.EndpointMetadata, model string, blockSize int) (kvcache.SharedCPUReader, bool) {
	cfg := d.config
	if meta == nil || model != cfg.ModelName || blockSize <= 0 || cfg.ChunkSizeTokens%blockSize != 0 || !d.stream.selector.Matches(labels.Set(meta.Labels)) {
		return kvcache.SharedCPUReader{}, false
	}
	d.mu.RLock()
	defer d.mu.RUnlock()
	member, ok := d.members[meta.ID]
	if !ok || member.node != meta.NodeAddress || member.pod != PodIdentifier(meta) {
		return kvcache.SharedCPUReader{}, false
	}
	pool := d.nodes[member.node]
	if pool.unsupported {
		return kvcache.SharedCPUReader{}, false
	}
	return kvcache.SharedCPUReader{
		Pool:           pool.generation,
		BlocksPerChunk: cfg.ChunkSizeTokens / blockSize,
		MinLoadBlocks:  1 + (cfg.MinLoadTokens-1)/blockSize,
	}, true
}

// Reset drops only this subscription's inventory. An incompatible stream
// stays disabled across reconnects until its last reader detaches.
func (d *SharedCPU) Reset(ctx context.Context, source events.EventSource) error {
	return d.stream.Reset(ctx, source)
}

// ProcessEvents accepts one full-attention group. A mixed stream cannot
// prove that all required groups of a chunk are readable.
func (d *SharedCPU) ProcessEvents(ctx context.Context, source events.EventSource, batch events.EventBatch) error {
	d.mu.RLock()
	pool := d.byGeneration[source.Endpoint]
	if pool == nil || pool.unsupported {
		d.mu.RUnlock()
		return nil
	}
	// Finish per-location metric writes before the last reader can detach.
	if source.ModelName != d.config.ModelName {
		metrics.EventsDropped.WithLabelValues(pool.location, "pool_model_mismatch").Inc()
		d.mu.RUnlock()
		return nil
	}
	d.mu.RUnlock()
	kept := make([]events.GenericEvent, 0, len(batch.Events))
	cleared := false
	for _, event := range batch.Events {
		switch e := event.(type) {
		case *events.BlockStoredEvent:
			tier := poolTier(e.DeviceTier, source.Replayed)
			if tier == "" {
				d.recordDrop(source.Endpoint, "pool_store_medium_mismatch")
				continue
			}
			if (e.GroupIdx != nil && *e.GroupIdx != 0) ||
				(e.KVCacheSpecKind != "" && e.KVCacheSpecKind != events.KVCacheSpecKindFullAttention) {
				return d.disable(ctx, source, e, e.GroupIdx, e.KVCacheSpecKind)
			}
			if reason := d.skipReason(e, source.Replayed); reason != "" {
				kind := e.KVCacheSpecKind
				if kind == "" {
					kind = events.KVCacheSpecKindUnknown
				}
				metrics.KVEventStoresSkipped.WithLabelValues(string(kind), reason).Inc()
				continue
			}
			store := *e
			store.DeviceTier = tier
			event = &store
		case *events.BlockRemovedEvent:
			tier := poolTier(e.DeviceTier, source.Replayed)
			if tier == "" {
				d.recordDrop(source.Endpoint, "pool_removal_medium_mismatch")
				continue
			}
			if e.GroupIdx != nil && *e.GroupIdx != 0 {
				return d.disable(ctx, source, e, e.GroupIdx, "")
			}
			removal := *e
			removal.DeviceTier = tier
			event = &removal
		case *events.AllBlocksClearedEvent:
			if e.DeviceTier != "" {
				if !strings.EqualFold(e.DeviceTier, kvcache.CPUTier) {
					d.recordDrop(source.Endpoint, "pool_clear_medium_mismatch")
					continue
				}
				clearEvent := *e
				clearEvent.DeviceTier = kvcache.NodeCPUTier
				event = &clearEvent
			}
			cleared = true
		}
		kept = append(kept, event)
	}
	if len(kept) == 0 {
		return nil
	}
	if cleared {
		defer d.version.Add(1)
	}
	batch.Events = kept
	return d.stream.ProcessEvents(ctx, source, batch)
}

// A detached generation must not recreate its location's metric series.
func (d *SharedCPU) recordDrop(generation, reason string) {
	d.mu.RLock()
	defer d.mu.RUnlock()
	if pool := d.byGeneration[generation]; pool != nil {
		metrics.EventsDropped.WithLabelValues(pool.location, reason).Inc()
	}
}

// vLLM snapshots use temporary GPU entries for evicted ancestors. Keep
// their hash chain under the pool owner, outside the readable node_cpu tier.
func poolTier(medium string, replayed bool) string {
	switch {
	case strings.EqualFold(medium, kvcache.CPUTier):
		return kvcache.NodeCPUTier
	case replayed && strings.EqualFold(medium, kvcache.GPUTier):
		return kvcache.GPUTier
	default:
		return ""
	}
}

func (d *SharedCPU) skipReason(e *events.BlockStoredEvent, replayed bool) string {
	switch {
	case len(e.Tokens) == 0:
		return "hash_only"
	// Snapshots split runs at branches. The matcher requires complete chunks.
	case !replayed && len(e.Tokens)%d.config.ChunkSizeTokens != 0:
		return "partial_chunk"
	case e.BlockSize <= 0 || len(e.Tokens)%e.BlockSize != 0 || len(e.Tokens)/e.BlockSize != len(e.BlockHashes):
		return "invalid_block_layout"
	case e.LoraName != nil || e.LoraID != nil:
		return "lora"
	case e.MaskMMTokens:
		return "mm_mask"
	case e.LookaheadToken != nil:
		return "lookahead"
	default:
		return ""
	}
}

func (d *SharedCPU) disable(ctx context.Context, source events.EventSource, event events.GenericEvent, group *int, kind events.KVCacheSpecKind) error {
	d.mu.Lock()
	pool := d.byGeneration[source.Endpoint]
	if pool == nil || pool.unsupported {
		d.mu.Unlock()
		return nil
	}
	pool.unsupported = true
	metrics.EventsDropped.WithLabelValues(pool.location, "unsupported_pool_layout").Inc()
	d.mu.Unlock()
	log.FromContext(ctx).Info("Disabled shared CPU pool with unsupported cache layout", "location", pool.location, "event", fmt.Sprintf("%T", event), "group", group, "kind", kind)
	return d.Reset(ctx, source)
}
