/*
Copyright 2025 The llm-d Authors.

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
)

// All ranks share admission so a Decode preStop can wait for pending Prefill calls.
type drainState struct {
	mu       sync.Mutex
	active   int
	draining bool
	done     chan struct{}
}

func (d *drainState) wrap(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			next.ServeHTTP(w, r)
			return
		}
		d.mu.Lock()
		if d.draining {
			d.mu.Unlock()
			http.Error(w, "pod is draining", http.StatusServiceUnavailable)
			return
		}
		d.active++
		d.mu.Unlock()
		defer func() {
			d.mu.Lock()
			defer d.mu.Unlock()
			d.active--
			if d.draining && d.active == 0 {
				close(d.done)
			}
		}()
		next.ServeHTTP(w, r)
	})
}

// The model container invokes this hook over loopback from an exec preStop.
func (d *drainState) serve(w http.ResponseWriter, r *http.Request) {
	peer, err := netip.ParseAddrPort(r.RemoteAddr)
	if err != nil || !peer.Addr().IsLoopback() {
		http.Error(w, "loopback only", http.StatusForbidden)
		return
	}
	d.mu.Lock()
	if !d.draining {
		d.draining = true
		if d.active == 0 {
			close(d.done)
		}
	}
	d.mu.Unlock()
	select {
	case <-d.done:
		w.WriteHeader(http.StatusOK)
	case <-r.Context().Done():
	}
}
