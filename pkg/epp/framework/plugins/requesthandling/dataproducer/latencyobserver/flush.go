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

package latencyobserver

import (
	"context"
	"errors"
	"time"

	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	attrlatency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/latency"
)

// Interval is the cadence at which the datalayer calls Dispatch.
func (p *Observer) Interval() time.Duration { return p.cfg.interval }

// AppendExtractor rejects extractors: this dispatcher publishes its own state
// rather than sourcing data for others. The caller adds the plugin names.
func (p *Observer) AppendExtractor(fwkplugin.Plugin) error {
	return errors.New("latency observer does not accept extractors")
}

// Dispatch recomputes and publishes one endpoint's snapshot; the datalayer's
// collector calls it once per Interval. An endpoint with no recent traffic is
// still visited, so its window ages out rather than freezing.
func (p *Observer) Dispatch(ctx context.Context, ep fwkdl.Endpoint) error {
	if ep == nil || ep.GetMetadata() == nil {
		return nil
	}
	id := ep.GetMetadata().ID.String()
	state, ok := p.lookup(id)
	if !ok {
		return nil
	}
	p.publish(ctx, id, state)
	return nil
}

// publish decays both windows and swaps in their snapshots. The log is the only
// view of the curve in file-discovery mode, which serves no StateDumper.
func (p *Observer) publish(ctx context.Context, id string, state *endpointState) {
	state.mu.Lock()
	// One decay per tick for the endpoint, not one per axis: applying it twice
	// would square the factor and make the window half as long as configured.
	state.byRequests.decay(p.cfg.decayFactor)
	state.byTokens.decay(p.cfg.decayFactor)
	requestMass := state.byRequests.mass()
	tokenMass := state.byTokens.mass()
	byRequests := state.byRequests.snapshot(attrlatency.LoadAxisRequests, p.cfg.minObservations, p.cfg.minBucketObservations, state.observations)
	byTokens := state.byTokens.snapshot(attrlatency.LoadAxisTokens, p.cfg.minObservations, p.cfg.minBucketObservations, state.observations)
	state.mu.Unlock()

	state.publishedByRequests.Store(byRequests)
	state.publishedByTokens.Store(byTokens)

	if debugLogger := log.FromContext(ctx).V(logutil.DEBUG); debugLogger.Enabled() {
		for _, snapshot := range []*attrlatency.LoadBuckets{byRequests, byTokens} {
			// An endpoint holding no evidence has nothing to report. Logging it
			// anyway costs two lines per second per endpoint, which on a hundred
			// endpoints is the bulk of this process's output.
			if snapshot.TotalRequests == 0 {
				continue
			}
			// observedMass is the evidence the curve currently rests on. It
			// plateaus under a steady arrival rate while totalRequests keeps
			// climbing, which is what decay is supposed to do.
			mass := requestMass
			if snapshot.Axis == attrlatency.LoadAxisTokens {
				mass = tokenMass
			}
			debugLogger.Info("ttft-percentiles published",
				"endpoint", id, "axis", string(snapshot.Axis),
				"buckets", len(snapshot.Buckets), "totalRequests", snapshot.TotalRequests,
				"observedMass", mass)
			// Per-bucket lines are TRACE, not DEBUG: at 100 endpoints a bucket
			// list per axis per flush per second is an order of magnitude more log
			// than the rest of the process produces, which makes DEBUG unusable on
			// a real fleet.
			traceLogger := log.FromContext(ctx).V(logutil.TRACE)
			if !traceLogger.Enabled() {
				continue
			}
			for _, bucket := range snapshot.Buckets {
				traceLogger.Info("ttft-bucket",
					"endpoint", id, "axis", string(snapshot.Axis),
					"loadMin", bucket.LoadMin, "loadMax", bucket.LoadMax,
					"meanLoad", bucket.MeanLoad, "requests", bucket.Requests,
					"p10", bucket.P10, "p50", bucket.P50, "p95", bucket.P95)
			}
		}
	}
}
