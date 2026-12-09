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

// Package lmcache declares the ResidencyMatchInfo attribute: the part of a
// prompt that an endpoint can read from the LMCache tiers of its node.
package lmcache

import (
	"maps"
	"slices"
	"time"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

// ResidencyProducerType is the plugin type of the producer of ResidencyMatchInfo.
const ResidencyProducerType = "lmcache-residency-producer"

// The LMCache tiers of a cached chunk, in read order.
const (
	// TierL1 is the CPU memory of the LMCache server on the node of the endpoint.
	TierL1 = "l1"
	// TierL2 is a storage backend of the LMCache server.
	TierL2 = "l2"
	// TierP2P is the CPU memory of an LMCache server on another node.
	TierP2P = "p2p"
)

// ResidencyDataKey identifies the ResidencyMatchInfo attribute stored on each endpoint.
var ResidencyDataKey = plugin.NewDataKey("LMCacheResidencyMatchInfo", ResidencyProducerType)

// ResidencyMatchInfo is the cached prefix one pod can read through LMCache, chunk by
// chunk in read order, stopping at the first chunk it cannot read.
type ResidencyMatchInfo struct {
	// Server is the LMCache server (instance_id) of the pod's node, "" if none.
	Server string
	// Tiers is the tier of each cached chunk: TierL1, TierL2 or TierP2P.
	Tiers []string
	// Backends is the L2 adapter for each TierL2 entry, "" otherwise.
	Backends []string
	// ChunkSize is the LMCache chunk size in tokens.
	ChunkSize int
	// TotalChunks is the number of complete chunks in the prompt.
	TotalChunks int
	// PromptTokens is the prompt length in tokens.
	PromptTokens int
	// Unknown is true when the server sent no event within staleAfter (or
	// is not registered): its placements are not trusted.
	Unknown bool
	// Incomplete is true when the server lost events: its L1 placements may
	// be missing, so they get a lower weight.
	Incomplete bool
	// NoData is true when the index had no feed yet (no snapshot, no stream).
	NoData bool
	// TiersByCount is the number of cached chunks per tier.
	TiersByCount map[string]int
	// ServerRetrieves is the number of requests the pod's LMCache server was
	// loading KV for at the last scrape of its metrics (submitted minus
	// finished retrieves), from every pod on the node, whichever EPP replica
	// or pool sent them. 0 when server metrics are not polled
	// (serverMetricsPort) or the last scrape failed.
	ServerRetrieves int
	// ServerStores is the same for stores (KV going into L1 after a prefill).
	ServerStores int
	// ServerLoadAt is the time of that scrape; zero when there is none.
	ServerLoadAt time.Time
}

// Clone implements datalayer.Cloneable.
func (m *ResidencyMatchInfo) Clone() fwkdl.Cloneable {
	if m == nil {
		return nil
	}
	c := *m
	c.Tiers = slices.Clone(m.Tiers)
	c.Backends = slices.Clone(m.Backends)
	c.TiersByCount = maps.Clone(m.TiersByCount)
	return &c
}

// CachedChunks returns the length of the readable prefix in chunks.
func (m *ResidencyMatchInfo) CachedChunks() int {
	if m == nil {
		return 0
	}
	return len(m.Tiers)
}
