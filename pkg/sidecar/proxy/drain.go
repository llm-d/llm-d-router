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
	"sync/atomic"
	"time"

	"github.com/go-logr/logr"
)

const drainPollInterval = 100 * time.Millisecond

// drainGate lets a preStop hook on the model server container wait for the
// inference requests the sidecar has accepted, including those still waiting for
// prefill, which the engine's own shutdown drain cannot see. All data parallel
// ranks share one gate.
type drainGate struct {
	active  atomic.Int64 // inference requests being handled
	waiting atomic.Int64 // open drain calls; admission is closed while above zero
}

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

// serve handles POST /drain. It returns once no inference request is active, or
// when the caller gives up. Admission reopens when the call ends: Kubernetes also
// runs preStop before restarting a single container, so staying closed would
// leave a restarted model server unreachable.
func (g *drainGate) serve(w http.ResponseWriter, r *http.Request, logger logr.Logger) {
	if peer, err := netip.ParseAddrPort(r.RemoteAddr); err != nil || !peer.Addr().IsLoopback() {
		http.Error(w, "loopback only", http.StatusForbidden)
		return
	}
	g.waiting.Add(1)
	defer g.waiting.Add(-1)

	ticker := time.NewTicker(drainPollInterval)
	defer ticker.Stop()
	for g.active.Load() > 0 {
		select {
		case <-r.Context().Done():
			logger.Info("drain ended before active requests finished", "active", g.active.Load())
			return
		case <-ticker.C:
		}
	}
}
