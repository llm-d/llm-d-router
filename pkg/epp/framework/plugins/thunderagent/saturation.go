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

package thunderagent

import (
	"context"
	"time"

	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
)

// Saturation refreshes the pod ledger from the live endpoint list and returns
// 0.0 while the pool has at least one endpoint.
//
// Returning 0 is deliberate: the flow controller's saturation gate is a
// band-level head-of-line block, and while it reports saturated nothing
// dispatches, including the turns of sessions already admitted. Those turns
// are what complete trajectories and free capacity, so blocking them can
// only stall the pool. The per-session gate lives in Pick instead, where an
// admitted session's turn can be told apart from a new one. This hook is
// used because it is the only flow-control callback that receives the
// endpoint list each dispatch cycle.
//
// An empty pool returns 1.0, like the built-in detectors: there is no pod to
// dispatch to, so gating blocks nothing that could be served, and it keeps
// queued requests waiting for a pod to become Ready.
func (a *ThunderAgent) Saturation(ctx context.Context, endpoints []datalayer.Endpoint) float64 {
	now := time.Now()
	m := a.mgr

	var prefillPods []string
	m.mu.Lock()
	for _, endpoint := range endpoints {
		md := endpoint.GetMetadata()
		if md == nil {
			continue
		}
		id := md.ID.String()
		_, known := m.endpoints[id]
		m.ensureEndpointLocked(id, a.endpointCapacity(endpoint.GetMetrics()), now)
		if role := md.Labels[bylabel.RoleLabel]; !known && (role == bylabel.RolePrefill || role == bylabel.RoleEncodePrefill) {
			prefillPods = append(prefillPods, id)
		}
	}
	// A pod the endpoint list has stopped reporting is gone: unbind its
	// sessions so their next turn re-enters as new, and drop the entry.
	for id, p := range m.endpoints {
		if now.Sub(p.updatedAt) <= endpointStaleAfter {
			continue
		}
		for sid, s := range p.sessions {
			s.endpoint = nil
			s.paused = false
			delete(p.sessions, sid)
		}
		delete(m.endpoints, id)
	}
	m.mu.Unlock()
	for _, id := range prefillPods {
		log.FromContext(ctx).V(logutil.DEFAULT).Info("thunder-agent does not support prefill/decode disaggregation: prefill pods enter its session manager", "pod", id)
	}
	if len(endpoints) == 0 {
		return 1.0
	}
	return 0.0
}
