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

package disaggregatedsetrollout

import (
	"context"
	"sort"

	"k8s.io/apimachinery/pkg/labels"

	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/util/rendezvous"
)

type resolvedOverflowGuard struct {
	role   string
	filter fwksched.Filter
}

func (c *Screener) resolveOverflowGuard() error {
	if c.config.RevisionGating == nil || c.config.RevisionGating.Overflow == nil {
		return nil
	}
	var guards []resolvedOverflowGuard
	for _, configured := range c.config.RevisionGating.Overflow.guards() {
		guard, err := rendezvous.ResolveGuard(c.handle, configured.GuardPluginName,
			"revisionGating.overflow.guardPluginName")
		if err != nil {
			return err
		}
		guards = append(guards, resolvedOverflowGuard{role: configured.Role, filter: guard})
	}
	c.overflowGuards = guards
	return nil
}

// overflowRevision keeps chosen when every guard admits an endpoint of its
// role, or selects among revisions satisfying every guard. It keeps chosen
// when no revision has room.
func (c *Screener) overflowRevision(ctx context.Context, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint,
	shares map[string]float64, capped map[string]struct{}, chosen string, pick func(withRoom map[string]float64) string) string {
	if len(c.overflowGuards) == 0 || chosen == "" {
		return chosen
	}
	// A revision with no endpoint of the role in the pool has no room, for
	// example while its Pods are still counted Ready but gone from the pool.
	byRevision := map[string][]fwksched.Endpoint{}
	for _, endpoint := range endpoints {
		if revision := c.overflowRevisionOf(endpoint); revision != "" {
			byRevision[revision] = append(byRevision[revision], endpoint)
		}
	}
	// A revision of a listed traffic-split class must not take overflow, or
	// it would exceed its percent.
	hasRoom := func(revision string) bool {
		if _, isCapped := capped[revision]; isCapped && revision != chosen {
			return false
		}
		candidates := byRevision[revision]
		return len(candidates) > 0 && c.hasRoom(ctx, request, candidates)
	}
	return rendezvous.Overflow(chosen, shares, hasRoom, pick)
}

// overflowRevisionOf skips out-of-scope endpoints: they are not counted in the
// shares, so they must not count as room.
func (c *Screener) overflowRevisionOf(endpoint fwksched.Endpoint) string {
	if endpoint == nil {
		return ""
	}
	metadata := endpoint.GetMetadata()
	if metadata == nil {
		return ""
	}
	if c.scope != nil && !c.scope.Matches(labels.Set(metadata.Labels)) {
		return ""
	}
	return metadata.Labels[c.revisionLabelKey]
}

func (c *Screener) hasRoom(ctx context.Context, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) bool {
	for _, guard := range c.overflowGuards {
		var candidates []fwksched.Endpoint
		for _, endpoint := range endpoints {
			if endpoint.GetMetadata().Labels[c.roleLabelKey] == guard.role {
				candidates = append(candidates, endpoint)
			}
		}
		if len(candidates) == 0 || len(guard.filter.Filter(ctx, request, candidates)) == 0 {
			return false
		}
	}
	return true
}

// drawWithin rescales draw from revision's slice of the pickWeightedRevision
// layout back to [0, 1), so the overflow pick spreads over the remaining
// revisions by their shares instead of landing at the start of the layout.
func drawWithin(shares map[string]float64, revision string, draw float64) float64 {
	revisions := make([]string, 0, len(shares))
	total := 0.0
	for r, share := range shares {
		revisions = append(revisions, r)
		total += share
	}
	sort.Strings(revisions)
	low := 0.0
	for _, r := range revisions {
		if r == revision {
			if shares[r] <= 0 || total <= 0 {
				return draw
			}
			rescaled := (draw*total - low) / shares[r]
			return min(max(rescaled, 0), 1-1e-12)
		}
		low += shares[r]
	}
	return draw
}
