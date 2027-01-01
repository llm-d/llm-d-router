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
	"math"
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
	p.publish(ctx, id, state, time.Now())
	return nil
}

// publish decays both windows and swaps in their snapshots. The log is the only
// view of the curve in file-discovery mode, which serves no StateDumper.
func (p *Observer) publish(ctx context.Context, id string, state *endpointState, now time.Time) {
	state.mu.Lock()
	// Decay from the time elapsed since the previous flush. The datalayer rounds
	// the interval to its base tick, so a factor computed per call would make the
	// real half-life follow the tick rather than decayHalfLife.
	factor := 1.0
	if !state.lastDecay.IsZero() {
		if elapsed := now.Sub(state.lastDecay); elapsed > 0 {
			factor = math.Pow(0.5, float64(elapsed)/float64(p.cfg.halfLife))
		}
	}
	state.lastDecay = now
	// Decay applies once per window. Running it twice would square the factor and
	// halve the configured half-life.
	state.byRequests.decay(factor)
	state.byTokens.decay(factor)
	state.tpotByRequests.decay(factor)
	state.tpotByTokens.decay(factor)

	ttftByRequests := state.byRequests.snapshot(attrlatency.LoadAxisRequests, p.cfg.minObservations, p.cfg.minBucketObservations, state.observations, now)
	ttftByTokens := state.byTokens.snapshot(attrlatency.LoadAxisTokens, p.cfg.minObservations, p.cfg.minBucketObservations, state.observations, now)
	tpotByRequests := state.tpotByRequests.snapshot(attrlatency.LoadAxisRequests, p.cfg.minObservations, p.cfg.minBucketObservations, state.tpotObservations, now)
	tpotByTokens := state.tpotByTokens.snapshot(attrlatency.LoadAxisTokens, p.cfg.minObservations, p.cfg.minBucketObservations, state.tpotObservations, now)
	ttftRequestMass := state.byRequests.mass()
	ttftTokenMass := state.byTokens.mass()
	tpotRequestMass := state.tpotByRequests.mass()
	tpotTokenMass := state.tpotByTokens.mass()
	state.mu.Unlock()

	state.publishedByRequests.Store(ttftByRequests)
	state.publishedByTokens.Store(ttftByTokens)
	state.tpotPublishedByRequests.Store(tpotByRequests)
	state.tpotPublishedByTokens.Store(tpotByTokens)

	if debugLogger := log.FromContext(ctx).V(logutil.DEBUG); debugLogger.Enabled() {
		traceLogger := log.FromContext(ctx).V(logutil.TRACE)
		entries := []struct {
			name     string
			snapshot *attrlatency.LoadBuckets
			mass     float64
		}{
			{"ttft", ttftByRequests, ttftRequestMass},
			{"ttft", ttftByTokens, ttftTokenMass},
			{"tpot", tpotByRequests, tpotRequestMass},
			{"tpot", tpotByTokens, tpotTokenMass},
		}
		for _, entry := range entries {
			snapshot := entry.snapshot
			// An endpoint holding no evidence has nothing to report. Logging it
			// anyway costs two lines per second per endpoint, which on a hundred
			// endpoints is the bulk of this process's output.
			if snapshot.TotalRequests == 0 {
				continue
			}
			// observedMass is the evidence the curve currently rests on. It
			// plateaus under a steady arrival rate while totalRequests keeps
			// climbing, which is what decay is supposed to do.
			debugLogger.Info(entry.name+"-percentiles published",
				"endpoint", id, "axis", string(snapshot.Axis),
				"buckets", len(snapshot.Buckets), "totalRequests", snapshot.TotalRequests,
				"observedMass", entry.mass)
			// Per-bucket detail sits at TRACE. At a hundred endpoints a bucket list
			// per axis per flush per second is an order of magnitude more log than
			// the rest of the process produces, which makes DEBUG unusable.
			if !traceLogger.Enabled() {
				continue
			}
			for _, bucket := range snapshot.Buckets {
				traceLogger.Info(entry.name+"-bucket",
					"endpoint", id, "axis", string(snapshot.Axis),
					"loadMin", bucket.LoadMin, "loadMax", bucket.LoadMax,
					"meanLoad", bucket.MeanLoad, "requests", bucket.Requests,
					"p10", bucket.P10, "p50", bucket.P50, "p95", bucket.P95)
			}
		}
	}
}
