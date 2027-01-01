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
	"net/http"
	"net/netip"
	"sync"
	"sync/atomic"
	"time"

	"github.com/go-logr/logr"
	"github.com/google/uuid"
)

const drainPollInterval = 100 * time.Millisecond

// drainGate lets a preStop hook on the model server container wait for the
// inference requests the sidecar has accepted, including those still waiting for
// prefill, which the engine's own shutdown drain cannot see. All data parallel
// ranks share one gate.
type drainGate struct {
	active  atomic.Int64 // inference requests being handled
	waiting atomic.Int64 // open drain calls plus one while a hold exists

	// Only lifecycle requests take this lock. The data plane uses waiting.
	mu       sync.Mutex
	owner    uuid.UUID
	drained  bool
	released uuid.UUID // last released attempt
}

// heldDrainReadPaths stay readable while admission is held: the EPP scrapes
// them and probes use them. Other GET routes stay closed, because some of them
// start engine work, such as /v1/realtime and /health_generate.
var heldDrainReadPaths = []string{defaultHealthPath, "/metrics", "/v1/loads", "/v1/models"}

// track counts a request for the lifetime of its handler and rejects it while a
// drain call is open.
func (g *drainGate) track(next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		// Count before checking, so that either the drain sees this request or
		// this request sees the drain.
		g.active.Add(1)
		defer g.active.Add(-1)
		if g.waiting.Load() > 0 {
			_ = sendError(w, r, http.StatusServiceUnavailable, "pod is draining")
			return
		}
		next(w, r)
	}
}

func localDrainCaller(w http.ResponseWriter, r *http.Request) bool {
	if peer, err := netip.ParseAddrPort(r.RemoteAddr); err != nil || !peer.Addr().IsLoopback() {
		http.Error(w, "loopback only", http.StatusForbidden)
		return false
	}
	return true
}

// serve holds admission for the lifetime of a preStop request only.
func (g *drainGate) serve(w http.ResponseWriter, r *http.Request, logger logr.Logger) {
	if !localDrainCaller(w, r) {
		return
	}
	g.waiting.Add(1)
	defer g.waiting.Add(-1)
	g.wait(r, logger)
}

func (g *drainGate) wait(r *http.Request, logger logr.Logger) bool {
	ticker := time.NewTicker(drainPollInterval)
	defer ticker.Stop()
	for g.active.Load() > 0 {
		select {
		case <-r.Context().Done():
			logger.Info("drain ended before active requests finished", "active", g.active.Load())
			return false
		case <-ticker.C:
		}
	}
	return r.Context().Err() == nil
}

// held serializes the two transitions. A lost or canceled hold leaves the gate
// closed until its owner retries or releases it. Repeating the last release
// succeeds while no hold exists, and a hold that arrives after its own release
// is refused.
func (g *drainGate) held(w http.ResponseWriter, r *http.Request, logger logr.Logger, release bool) {
	if !localDrainCaller(w, r) {
		return
	}
	raw := r.PathValue("attempt")
	id, err := uuid.Parse(raw)
	if err != nil || id == uuid.Nil || id.String() != raw {
		http.Error(w, "expected a canonical nonzero attempt UUID", http.StatusBadRequest)
		return
	}
	if !g.mu.TryLock() {
		http.Error(w, "drain transition in progress", http.StatusConflict)
		return
	}
	defer g.mu.Unlock()
	if release {
		if g.owner == uuid.Nil && g.released == id {
			return
		}
		if g.owner != id {
			http.Error(w, "no matching hold", http.StatusConflict)
			return
		}
		g.owner = uuid.Nil
		g.drained = false
		g.released = id
		g.waiting.Add(-1)
		return
	}
	if g.released == id {
		http.Error(w, "attempt already released", http.StatusConflict)
		return
	}
	if g.owner != uuid.Nil && g.owner != id {
		http.Error(w, "another hold owns admission", http.StatusConflict)
		return
	}
	if g.owner == uuid.Nil {
		g.waiting.Add(1)
		g.owner = id
	}
	if !g.drained {
		g.drained = g.wait(r, logger)
		if !g.drained {
			http.Error(w, "hold remains active", http.StatusRequestTimeout)
		}
	}
}
