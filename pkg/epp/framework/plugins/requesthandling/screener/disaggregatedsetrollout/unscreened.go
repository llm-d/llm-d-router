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
	"maps"
	"slices"
	"time"

	"sigs.k8s.io/controller-runtime/pkg/log"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

// Configured reports whether plugins include a Screener.
func Configured(plugins []fwkplugin.Plugin) bool {
	return slices.ContainsFunc(plugins, func(p fwkplugin.Plugin) bool {
		_, ok := p.(*Screener)
		return ok
	})
}

// EndpointLister lists the endpoints of an EPP's pool.
type EndpointLister interface {
	PodList(predicate func(fwkdl.Endpoint) bool) []fwkdl.Endpoint
}

// WatchUnscreened counts the revisions of each DisaggregatedSet among the pool's
// endpoints, every interval until ctx ends. It is for an EPP without a Screener,
// where nothing keeps a request on one revision during a rollout. It logs once
// when a set first appears, so that the missing plugin is known before the first
// rollout, and at the start of every rollout.
func WatchUnscreened(ctx context.Context, pool EndpointLister, interval time.Duration) {
	registerMetrics()
	logger := log.FromContext(ctx)
	// counts holds the number of revisions last seen per set. A set whose
	// endpoints are gone keeps a zero, so it is not announced again.
	counts := map[string]int{}
	ticker := time.NewTicker(interval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
		}
		revisions := setRevisions(pool)
		for set := range counts {
			if len(revisions[set]) == 0 {
				counts[set] = 0
				unscreenedRevisions.DeleteLabelValues(set)
			}
		}
		for set, seen := range revisions {
			previous, known := counts[set]
			counts[set] = len(seen)
			unscreenedRevisions.WithLabelValues(set).Set(float64(len(seen)))
			switch {
			case len(seen) > 1 && previous <= 1:
				logger.Info("Endpoints of several DisaggregatedSet revisions, and no "+PluginType+" is configured. "+
					"A request can pair Pods of different revisions",
					"disaggregatedSet", set, "revisions", slices.Sorted(maps.Keys(seen)))
			case !known:
				logger.Info("Endpoints belong to a DisaggregatedSet, and no "+PluginType+" is configured. "+
					"During a rollout, a request can pair Pods of different revisions",
					"disaggregatedSet", set)
			}
		}
	}
}

// setRevisions returns the revisions among the pool's endpoints per DisaggregatedSet.
func setRevisions(pool EndpointLister) map[string]map[string]struct{} {
	revisions := map[string]map[string]struct{}{}
	for _, endpoint := range pool.PodList(func(fwkdl.Endpoint) bool { return true }) {
		metadata := endpoint.GetMetadata()
		if metadata == nil {
			continue
		}
		set, revision := metadata.Labels[DefaultSetNameLabel], metadata.Labels[DefaultRevisionLabel]
		if set == "" || revision == "" {
			continue
		}
		if revisions[set] == nil {
			revisions[set] = map[string]struct{}{}
		}
		revisions[set][revision] = struct{}{}
	}
	return revisions
}
