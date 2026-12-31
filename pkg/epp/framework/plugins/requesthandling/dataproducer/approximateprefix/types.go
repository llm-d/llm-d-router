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

package approximateprefix

import (
	"math"
	"sync"
	"time"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	k8stypes "k8s.io/apimachinery/pkg/types"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/prefixhash"
)

// indexerInterface maintains an LRU cache of prompt prefix hashes and the server(s) that might have that
// prefix cached.
type indexerInterface interface {
	// MatchLongestPrefix returns, for each candidate, the number of leading
	// blocks of hashes the candidate holds.
	MatchLongestPrefix(hashes []blockHash, candidates []ServerID) []int
	// Add records that server holds hashes. hashes must be a prompt's block
	// hashes starting at block 0; MatchLongestPrefix relies on this. It
	// returns the hashes this call newly inserted; hashes already present
	// are refreshed and not returned.
	Add(hashes []blockHash, server server) []blockHash
	// Remove deletes hashes from server, undoing an Add whose request never
	// ran on the server.
	Remove(hashes []blockHash, server ServerID)
	RemovePod(server ServerID)
	Pods() []ServerID
	PodBlockCounts() map[ServerID]int
	// Version changes whenever an entry may have been inserted or removed, so
	// an unchanged Version means MatchLongestPrefix returns the same result.
	Version() uint64
}

// blockHash is a hash of a block of request data. It aliases prefixhash.BlockHash
// so this package and other prefix-aware producers share one block-hash type.
type blockHash = prefixhash.BlockHash

// server contains information about a specific server/pod and its cache capacity.
type server struct {
	ServerID
	NumOfGPUBlocks int
	// CapacityFromMetrics reports whether NumOfGPUBlocks was derived from the
	// endpoint's metrics rather than from configuration or the default. The
	// indexer lets a metrics-derived capacity replace any earlier capacity,
	// but never lets a fallback capacity replace a metrics-derived one.
	CapacityFromMetrics bool
	// OffloadCapacityUnknown reports that the index covers the offload tier but
	// the endpoint offloads KV cache without reporting that tier's capacity, so
	// NumOfGPUBlocks covers the HBM tier only and undercounts the cache. The
	// indexer logs a warning for such a pod once.
	OffloadCapacityUnknown bool
}

// Values of config.CapacityTiers.
const (
	// capacityTierHBM is the model server's GPU KV cache.
	capacityTierHBM = "hbm"
	// capacityTierCPU is the model server's host-memory offload tier.
	capacityTierCPU = "cpu"
)

// ServerID is a unique identifier for a server, based on its NamespacedName.
type ServerID k8stypes.NamespacedName

func (s ServerID) String() string {
	return k8stypes.NamespacedName(s).String()
}

// SchedulingContextState is the state of this plugin to be used during a scheduling cycle.
type SchedulingContextState struct {
	// PerPromptHashes holds the prefix hashes for each prompt in the request,
	// one inner slice per prompt. Single-prompt requests use a length-1 outer slice.
	PerPromptHashes [][]blockHash
	// A map of candidate server to its longest prefix cache match length in
	// blocks, summed across prompts. Candidates without a match are absent.
	PrefixCacheServers map[ServerID]int
	// A map of server to the prompt tokens it is expected to serve from cache.
	// Blocks are converted to tokens during Produce, which holds both the block
	// size the hashes were derived at and each prompt's length; the conversion
	// is bounded per prompt because a prompt's final block may be partial.
	PredictedCachedTokens map[ServerID]int
	// The highest PredictedCachedTokens across the request's candidate
	// endpoints. Taken during Produce, the only stage that sees the candidates
	// as they were before the scheduler's filters narrowed them.
	BestAvailableCachedTokens int
	// BlockSize is the block size in tokens the hashes were derived at.
	BlockSize int
	// ScheduledEpoch is the producer's registration epoch when the request was
	// scheduled. A write for the request is dropped for an endpoint that has
	// since been deleted or registered again.
	ScheduledEpoch uint64
}

// Clone creates a deep copy of the SchedulingContextState.
func (s *SchedulingContextState) Clone() plugin.StateData {
	perPromptHashes := make([][]blockHash, len(s.PerPromptHashes))
	for i, hashes := range s.PerPromptHashes {
		perPromptHashes[i] = make([]blockHash, len(hashes))
		copy(perPromptHashes[i], hashes)
	}
	prefixCacheServers := make(map[ServerID]int, len(s.PrefixCacheServers))
	for key, value := range s.PrefixCacheServers {
		prefixCacheServers[key] = value
	}
	predictedCachedTokens := make(map[ServerID]int, len(s.PredictedCachedTokens))
	for key, value := range s.PredictedCachedTokens {
		predictedCachedTokens[key] = value
	}

	return &SchedulingContextState{
		PerPromptHashes:           perPromptHashes,
		PrefixCacheServers:        prefixCacheServers,
		PredictedCachedTokens:     predictedCachedTokens,
		BestAvailableCachedTokens: s.BestAvailableCachedTokens,
		BlockSize:                 s.BlockSize,
		ScheduledEpoch:            s.ScheduledEpoch,
	}
}

// updateCell orders the asynchronous indexer Add queued in PreRequest
// against rollback by RequestAbandoned or ResponseBody.
type updateCell struct {
	mu         sync.Mutex
	rolledBack bool
}

// indexUpdateRecord tracks the prompt hashes and servers for one request
// so the producer can undo its optimistic index update.
type indexUpdateRecord struct {
	servers         []server
	perPromptHashes [][]blockHash
	// inserted holds, per server, the block hashes this request's Add newly
	// inserted. The rollback removes only those, so blocks an earlier request
	// contributed stay indexed. Written by the queued Add under cell.mu.
	inserted map[ServerID][][]blockHash
	// cell is shared, not copied, so every holder of the record observes one
	// rollback flag.
	cell *updateCell
}

// Clone shares cell and inserted deliberately: they are coordination state
// between the queued Add and the rollback.
func (r *indexUpdateRecord) Clone() plugin.StateData {
	cp := *r
	return &cp
}

const (
	// podActiveCheckInterval is the interval at which we check if pods are still active.
	podActiveCheckInterval = 2 * time.Minute

	// defaultBlockSizeTokens is the default token block size. It equals
	// minBlockSizeTokens so an unset value does not trigger the below-minimum
	// override and its startup warning.
	defaultBlockSizeTokens = 64

	// defaultMaxPrefixBlocks is the fallback block cap, consulted only when
	// MaxPrefixTokensToMatch is 0 and MaxPrefixBlocksToMatch is non-zero; the
	// default token cap otherwise supersedes it.
	// Two long requests with the same prefix up to this limit will be indistinguishable.
	// This parameter provides a trade-off between cache size, prefix matching speed and matching
	// accuracy. Use a small value if most requests are short to reduce cache size and speed up the
	// matching process. Use a large value if most requests are long to increase the matching accuracy.
	defaultMaxPrefixBlocks = 2048

	// defaultMaxPrefixTokens caps prefix matching at the context window of large
	// production models (128K tokens, e.g. gpt-oss 120b), a reasonable upper bound
	// that covers the long-prompt use cases seen in production. It takes precedence
	// over defaultMaxPrefixBlocks: maxBlocks = defaultMaxPrefixTokens / blockSizeTokens.
	defaultMaxPrefixTokens = 131072

	// unlimitedPrefixBlocks is the block cap used when both MaxPrefixTokensToMatch
	// and MaxPrefixBlocksToMatch are 0. Prompt length is already bounded by the
	// model server's context window, so an absent cap matches at most one context
	// window of tokens.
	unlimitedPrefixBlocks = math.MaxInt

	// defaultLRUCapacityPerServer is the default capacity of the LRU indexer per server.
	// The indexer is an approximation to the actual prefix LRU cache state on the model servers per server (pod).
	// A small capacity ensures a high accuracy of cache hit on the model server, but it will
	// increase the chance of false negatives. A high capacity does the opposite.
	// Each entry is one router block, so at defaultBlockSizeTokens the default covers
	// 31250 * 64 = 2,000,000 tokens per server.
	defaultLRUCapacityPerServer = 31250

	// defaultHitMatchRatio is the block-match fraction that counts as a hit when
	// Classify is set and hitMatchRatio is omitted.
	defaultHitMatchRatio = 0.3

	// defaultMinMatchedTokens is the matched-token floor for a hit when Classify
	// is set and minMatchedTokens is omitted. A short prefix below this floor
	// stays a miss even when its block ratio is high.
	defaultMinMatchedTokens = 1024

	// defaultMaxSyncedTokens caps the recent-window published per endpoint when
	// cross-replica sync is enabled. Sized to the default per-pod index
	// (defaultLRUCapacityPerServer blocks × defaultBlockSizeTokens) so one
	// replica can publish a full index's worth of recent hashes for an endpoint.
	defaultMaxSyncedTokens = defaultLRUCapacityPerServer * defaultBlockSizeTokens
)

// config defines the configuration for the prefix cache plugins.
type config struct {
	// If set to true, the plugin will automatically adjust the configuration based on various
	// metrics from the model servers.
	AutoTune bool `json:"autoTune"`
	// The input prompt is broken into sizes of BlockSizeTokens to calculate block hashes.
	BlockSizeTokens int `json:"blockSizeTokens"`
	// Deprecated: Legacy block size defined in number of characters.
	BlockSize int `json:"blockSize"`
	// Deprecated: use MaxPrefixTokensToMatch, which caps prefix matching in tokens
	// independent of BlockSizeTokens. MaxPrefixBlocksToMatch applies only when
	// MaxPrefixTokensToMatch is 0. Setting both to 0 matches the whole prompt.
	MaxPrefixBlocksToMatch int `json:"maxPrefixBlocksToMatch"`
	// MaxPrefixTokensToMatch is the maximum number of prefix tokens to match.
	// When set (> 0), it takes precedence over MaxPrefixBlocksToMatch by computing
	// maxBlocks = MaxPrefixTokensToMatch / blockSizeTokens. Setting both caps to 0
	// matches the whole prompt.
	MaxPrefixTokensToMatch int `json:"maxPrefixTokensToMatch"`
	// Max capacity size of the LRU indexer in number of entries per server (pod).
	LRUCapacityPerServer int `json:"lruCapacityPerServer"`
	// CapacityTiers lists the KV cache tiers the auto-tuned per-pod capacity
	// covers: "hbm" (the GPU cache) and "cpu" (a host-memory offload tier such
	// as SGLang's HiCache host pool or vLLM's CPU offload tier). The index is
	// sized to the largest listed tier the model server reports. Empty covers
	// both. A single tier is for a producer that tracks one tier next to a
	// producer tracking the other. Ignored when AutoTune is false.
	CapacityTiers []string `json:"capacityTiers,omitempty"`
	// SyncCrossReplicaState controls whether recent per-prompt prefix hashes are
	// published through a configured CrossReplicaSyncer. Unset defaults to true.
	SyncCrossReplicaState *bool `json:"syncCrossReplicaState,omitempty"`
	// MaxSyncedTokens caps both the per-replica and merged recent windows
	// for each endpoint. Non-positive values use defaultMaxSyncedTokens.
	MaxSyncedTokens int `json:"maxSyncedTokens,omitempty"`
	// CrossReplicaStateTTL extends the syncer's TTL for recent windows.
	// redis-syncer applies it to published windows. Each p2p-syncer applies
	// its local setting to received windows. A shorter TTL has no effect.
	CrossReplicaStateTTL *metav1.Duration `json:"crossReplicaStateTTL,omitempty"`
	// ExcludeDecodeWhenDisaggregated records a disaggregated request on the prefill endpoint only,
	// for hybrid Mamba/GDN models whose decode endpoints cannot reuse KV received over the P/D
	// transfer. It also removes decode-side prefix affinity for disaggregated requests.
	ExcludeDecodeWhenDisaggregated bool `json:"excludeDecodeWhenDisaggregated,omitempty"`
	// IndexCompletions records the prompt followed by the generated text of a
	// non-streamed /v1/completions request on the decode endpoint that served it.
	// It applies only with the estimate token-producer backend.
	IndexCompletions bool `json:"indexCompletions,omitempty"`
	// Classify publishes a pre-admission cache class from this producer's indexer.
	// Unset leaves scheduling behavior unchanged and publishes no class attribute.
	Classify bool `json:"classify,omitempty"`
	// HitMatchRatio is the fraction of hashed blocks that must match, across the
	// best pod for each prompt, before the class is a hit. Nil uses
	// defaultHitMatchRatio. Read only when Classify is true.
	HitMatchRatio *float64 `json:"hitMatchRatio,omitempty"`
	// MinMatchedTokens is the matched-token floor for a hit. Nil uses
	// defaultMinMatchedTokens. Read only when Classify is true.
	MinMatchedTokens *int `json:"minMatchedTokens,omitempty"`
}

// defaultConfig provides sensible defaults for the prefix cache plugins.
var defaultConfig = config{
	AutoTune:               true,
	BlockSize:              0,
	BlockSizeTokens:        defaultBlockSizeTokens,
	MaxPrefixBlocksToMatch: defaultMaxPrefixBlocks,
	MaxPrefixTokensToMatch: defaultMaxPrefixTokens,
	LRUCapacityPerServer:   defaultLRUCapacityPerServer,
	MaxSyncedTokens:        defaultMaxSyncedTokens,
}
