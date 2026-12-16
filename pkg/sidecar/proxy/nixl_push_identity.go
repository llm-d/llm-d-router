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

package proxy

import (
	"context"
	"net/http"
	"slices"
	"sync"

	"github.com/hashicorp/golang-lru/v2/simplelru"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
)

// NIXL push kv_transfer_params fields and values.
const (
	requestFieldTPSize       = "tp_size"
	requestFieldPPSize       = "pp_size"
	requestFieldDCPSize      = "dcp_size"
	requestFieldTransferMode = "transfer_mode"

	nixlTransferModePush = "push"
)

// The sidecar saves the engine fields that stay the same across requests.
// It uses them to start decode before the next prefill response arrives.
// JSON numbers keep their original float64 type.
type nixlPushIdentity struct {
	engineID string
	host     string
	port     float64
	tpSize   float64
	// Zero means the engine omitted the field.
	ppSize  float64
	dcpSize float64
}

// Decode needs the engine address and sizes. Leave out transfer_mode
// and any optional sizes that prefill did not report.
func (id nixlPushIdentity) kvTransferParams() map[string]any {
	kv := map[string]any{
		reqcommon.FieldRemoteEngineID: id.engineID,
		reqcommon.FieldRemoteHost:     id.host,
		reqcommon.FieldRemotePort:     id.port,
		requestFieldTPSize:            id.tpSize,
	}
	if id.ppSize != 0 {
		kv[requestFieldPPSize] = id.ppSize
	}
	if id.dcpSize != 0 {
		kv[requestFieldDCPSize] = id.dcpSize
	}
	return kv
}

// Only a push response can identify an engine for parallel dispatch.
// Check each field before caching it. Older engines can omit pp_size
// and dcp_size.
func extractNIXLPushIdentity(kvTransferParams any) (nixlPushIdentity, bool) {
	kv, ok := kvTransferParams.(map[string]any)
	if !ok || kv[requestFieldTransferMode] != nixlTransferModePush {
		return nixlPushIdentity{}, false
	}
	var identity nixlPushIdentity
	if identity.engineID, ok = kv[reqcommon.FieldRemoteEngineID].(string); !ok {
		return nixlPushIdentity{}, false
	}
	if identity.host, ok = kv[reqcommon.FieldRemoteHost].(string); !ok {
		return nixlPushIdentity{}, false
	}
	if identity.port, ok = kv[reqcommon.FieldRemotePort].(float64); !ok {
		return nixlPushIdentity{}, false
	}
	if identity.tpSize, ok = kv[requestFieldTPSize].(float64); !ok {
		return nixlPushIdentity{}, false
	}
	if identity.ppSize, ok = optionalNumber(kv, requestFieldPPSize); !ok {
		return nixlPushIdentity{}, false
	}
	if identity.dcpSize, ok = optionalNumber(kv, requestFieldDCPSize); !ok {
		return nixlPushIdentity{}, false
	}
	return identity, true
}

// A missing size defaults to zero. If the field is present,
// its value must be a number.
func optionalNumber(kv map[string]any, field string) (float64, bool) {
	value, present := kv[field]
	if !present {
		return 0, true
	}
	number, ok := value.(float64)
	return number, ok
}

// Keep a short history of engine identities for each endpoint.
// An identity that returns can mean several engines share the endpoint.
// A restart usually produces a new identity.
const nixlPushReplacedIdentities = 16

// Each data-parallel rank runs its own engine. Include the rank
// in the cache key when the request specifies one.
func nixlPushCacheKey(prefillPodHostPort string, r *http.Request) string {
	if rank := prefillDPRankHeader(r); rank != "" {
		return prefillPodHostPort + "#" + rank
	}
	return prefillPodHostPort
}

type nixlPushEntry struct {
	identity nixlPushIdentity
	// Keep the oldest identity first so it can be removed
	// when the history is full.
	replaced []nixlPushIdentity
	// Use serial dispatch when several engines share an endpoint.
	multipleEngines bool
}

// Each entry tracks one endpoint and its optional rank.
// All request handlers share this cache.
type nixlPushIdentityCache struct {
	mu  sync.Mutex
	lru *simplelru.LRU[string, *nixlPushEntry]
	// Warn once across all ranks.
	noIdentityWarning sync.Once
}

// Parallel dispatch needs one known engine. Distinguish an empty cache
// from a shared endpoint so the dispatch metrics show the reason.
func (c *nixlPushIdentityCache) get(key string) (identity nixlPushIdentity, ok, multipleEngines bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	entry, found := c.lru.Get(key)
	if !found {
		return nixlPushIdentity{}, false, false
	}
	if entry.multipleEngines {
		return nixlPushIdentity{}, false, true
	}
	return entry.identity, true, false
}

// put reports the first time we see several engines for this key.
func (c *nixlPushIdentityCache) put(key string, identity nixlPushIdentity) bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	entry, found := c.lru.Get(key)
	if !found {
		c.lru.Add(key, &nixlPushEntry{identity: identity})
		return false
	}
	if entry.multipleEngines || entry.identity == identity {
		return false
	}
	// A new port on the same host or a previous identity returning suggests
	// multiple engines. A restart on the same port only changes the ID.
	if identity.host == entry.identity.host && identity.port != entry.identity.port || slices.Contains(entry.replaced, identity) {
		entry.multipleEngines = true
		entry.replaced = nil
		return true
	}
	if len(entry.replaced) == nixlPushReplacedIdentities {
		entry.replaced = slices.Delete(entry.replaced, 0, 1)
	}
	entry.replaced = append(entry.replaced, entry.identity)
	entry.identity = identity
	return false
}

func (c *nixlPushIdentityCache) remove(key string) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.lru.Remove(key)
}

// A late failure must not erase a newer identity or a shared endpoint marker.
func (c *nixlPushIdentityCache) dropIfMatches(key string, identity nixlPushIdentity) bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	entry, ok := c.lru.Peek(key)
	if !ok || entry.multipleEngines || entry.identity != identity {
		return false
	}
	return c.lru.Remove(key)
}

func newNIXLPushIdentityCache(size int) (*nixlPushIdentityCache, error) {
	lru, err := simplelru.NewLRU[string, *nixlPushEntry](size, nil)
	if err != nil {
		return nil, err
	}
	return &nixlPushIdentityCache{lru: lru}, nil
}

// Refresh the cache after prefill. Remove the entry if the response has no identity.
func (s *Server) storeNIXLPushIdentity(ctx context.Context, key string, kvTransferParams any) (nixlPushIdentity, bool) {
	logger := log.FromContext(ctx)
	identity, ok := extractNIXLPushIdentity(kvTransferParams)
	if !ok {
		s.nixlPushIdentities.remove(key)
		s.logMissingNIXLPushIdentity(ctx, key, kvTransferParams)
		return nixlPushIdentity{}, false
	}
	if s.nixlPushIdentities.put(key, identity) {
		logger.Info("warning: several vLLM engines answer the prefill requests to one NIXL push endpoint, "+
			"so its requests run serially. Give every data-parallel rank its own HTTP port or let the EPP "+
			"route prefill to rank endpoints to send prefill and decode at once.",
			"target", key)
	}
	logger.V(logging.TRACE).Info("stored NIXL push identity", "target", key,
		"engine_id", identity.engineID, "remote_host", identity.host, "remote_port", identity.port)
	return identity, true
}

// Warn once about a missing identity. The connector or vLLM version may be wrong.
func (s *Server) logMissingNIXLPushIdentity(ctx context.Context, key string, kvTransferParams any) {
	logger := log.FromContext(ctx)
	var transferMode any
	if kv, ok := kvTransferParams.(map[string]any); ok {
		transferMode = kv[requestFieldTransferMode]
	}
	logger.V(logging.TRACE).Info("prefill answer carries no NIXL push identity",
		"target", key, "transfer_mode", transferMode)
	s.nixlPushIdentities.noIdentityWarning.Do(func() {
		logger.Info("warning: NIXL push mode is enabled but a prefill answer carries no NIXL push identity, "+
			"so its requests run serially. Run NixlPushConnector on vLLM v0.28.0 or newer on the prefill pods to fix this.",
			"target", key, "transfer_mode", transferMode)
	})
}
