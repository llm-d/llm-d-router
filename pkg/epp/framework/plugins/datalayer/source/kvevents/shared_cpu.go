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
	"errors"
	"net"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/google/uuid"
	"k8s.io/apimachinery/pkg/labels"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/kvcache"
	events "github.com/llm-d/llm-d-router/pkg/kvevents"
)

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

type nodePool struct {
	subscriber string
	owner      string
	readers    int
}

// SharedCPU tracks which rank endpoints share each node's CPU event stream.
// Index entries belong to the subscription, so detaching one reader cannot
// evict a chunk that another reader can still load.
type SharedCPU struct {
	config   sharedCPUConfig
	selector labels.Selector
	mu       sync.RWMutex
	members  map[fwkdl.ID]poolMember
	nodes    map[string]*nodePool
	version  atomic.Uint64
}

func newSharedCPU(cfg sharedCPUConfig, transport *events.Config) (*SharedCPU, error) {
	pd := transport.PodDiscoveryConfig
	if pd == nil || strings.TrimSpace(pd.PodLabelSelector) == "" {
		return nil, errors.New("sharedCPU requires a podLabelSelector for attached readers")
	}
	if pd.SocketPort < 1 || pd.SocketPort > 65535 || pd.SnapshotSocketPort != 0 {
		return nil, errors.New("sharedCPU requires a valid socketPort and live events only")
	}
	if transport.EngineType != "" && transport.EngineType != events.EngineTypeVLLM {
		return nil, errors.New("sharedCPU requires vLLM events")
	}
	if cfg.ModelName == "" || cfg.ChunkSizeTokens <= 0 || cfg.MinLoadTokens < 0 || cfg.MinLoadTokens > cfg.ChunkSizeTokens {
		return nil, errors.New("sharedCPU requires modelName, positive chunkSizeTokens and minLoadTokens between zero and chunkSizeTokens")
	}
	if cfg.MinLoadTokens == 0 {
		cfg.MinLoadTokens = cfg.ChunkSizeTokens
	}
	return &SharedCPU{config: cfg, members: make(map[fwkdl.ID]poolMember), nodes: make(map[string]*nodePool)}, nil
}

// AddSharedCPUConsumer binds a precise index to a dedicated pool source.
func (s *Source) AddSharedCPUConsumer(owner plugin.TypedName, c events.EventConsumer, blockSize int) (*SharedCPU, error) {
	if s.sharedCPU == nil {
		return nil, errors.New("sharedCPUEventsSourceRef requires a source configured with sharedCPU")
	}
	if blockSize <= 0 || s.sharedCPU.config.ChunkSizeTokens%blockSize != 0 {
		return nil, errors.New("sharedCPU chunkSizeTokens must be a multiple of blockSizeTokens")
	}
	if err := s.addConsumer(owner, c); err != nil {
		return nil, err
	}
	return s.sharedCPU, nil
}

func (s *Source) updateReader(ctx context.Context, meta *fwkdl.EndpointMetadata, remove bool) error {
	d := s.sharedCPU
	var next poolMember
	if !remove && meta.Address != "" && meta.Port != "" && net.ParseIP(meta.NodeAddress) != nil && d.selector.Matches(labels.Set(meta.Labels)) {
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
			s.subscribers.RemoveSubscriber(ctx, pool.subscriber)
		}
		d.version.Add(1)
	}
	if next.node == "" {
		return nil
	}
	pool := d.nodes[next.node]
	if pool == nil {
		// A retiring subscriber may still have queued events for this node.
		subscriber := "shared-cpu/" + s.typedName.Name + "/" + next.node
		owner := subscriber + "/" + uuid.NewString()
		address := "tcp://" + net.JoinHostPort(next.node, strconv.Itoa(s.config.PodDiscoveryConfig.SocketPort))
		if err := s.subscribers.EnsureSubscriber(s.ctx, subscriber, owner, address, "", s.config.TopicFilter, true); err != nil {
			return err
		}
		pool = &nodePool{subscriber: subscriber, owner: owner}
		d.nodes[next.node] = pool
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
	if meta == nil || model != cfg.ModelName || blockSize <= 0 || cfg.ChunkSizeTokens%blockSize != 0 || !d.selector.Matches(labels.Set(meta.Labels)) {
		return kvcache.SharedCPUReader{}, false
	}
	d.mu.RLock()
	defer d.mu.RUnlock()
	member, ok := d.members[meta.ID]
	if !ok || member.node != meta.NodeAddress || member.pod != PodIdentifier(meta) {
		return kvcache.SharedCPUReader{}, false
	}
	return kvcache.SharedCPUReader{
		Pool:           d.nodes[member.node].owner,
		BlocksPerChunk: cfg.ChunkSizeTokens / blockSize,
		MinLoadBlocks:  1 + (cfg.MinLoadTokens-1)/blockSize,
	}, true
}

// Pool publishers can send hash-only placeholders. Resolving those hashes
// against an engine's mapping would attribute unverified chunks to every
// reader. Keep removals and clears even in a batch with skipped stores.
func (d *SharedCPU) filter(batch events.EventBatch) (events.EventBatch, bool) {
	kept := make([]events.GenericEvent, 0, len(batch.Events))
	cleared := false
	for _, event := range batch.Events {
		switch e := event.(type) {
		case *events.BlockStoredEvent:
			if !strings.EqualFold(e.DeviceTier, kvcache.CPUTier) || e.BlockSize <= 0 ||
				len(e.Tokens) == 0 || len(e.Tokens)%d.config.ChunkSizeTokens != 0 ||
				len(e.Tokens)%e.BlockSize != 0 || len(e.Tokens)/e.BlockSize != len(e.BlockHashes) ||
				(e.GroupIdx != nil && *e.GroupIdx != 0) ||
				(e.KVCacheSpecKind != "" && e.KVCacheSpecKind != events.KVCacheSpecKindFullAttention) ||
				e.LoraName != nil || e.LoraID != nil || e.MaskMMTokens || e.LookaheadToken != nil {
				continue
			}
		case *events.AllBlocksClearedEvent:
			cleared = true
		}
		kept = append(kept, event)
	}
	batch.Events = kept
	return batch, cleared
}
