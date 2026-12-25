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

package datalayer

import (
	"time"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
)

// ShardedSource is a polling source whose endpoints EPP replicas that know each
// other split between them, so that one replica polls each.
type ShardedSource struct {
	Name string
	// Interval is the time between two polls of an endpoint, and SyncInterval the
	// time between two exchanges of what the replicas scraped.
	Interval, SyncInterval time.Duration

	extractors []fwkdl.ScrapeSharer
}

// ShardedSources returns the polling sources of cfg that a Runtime created with
// pollingInterval can shard: the syncer imports what peers publish, and all
// extractors of the source share their scrapes.
func ShardedSources(cfg *Config, pollingInterval time.Duration) []ShardedSource {
	if _, ok := cfg.Syncer.(fwkdl.CrossReplicaPeerReader); !ok {
		return nil
	}
	var sharded []ShardedSource
	intervals := PollingIntervals(cfg, pollingInterval)
	for _, src := range cfg.Sources {
		name := src.Plugin.TypedName().Name
		var extractors []fwkdl.ScrapeSharer
		for _, ext := range src.Extractors {
			if sharer, ok := ext.(fwkdl.ScrapeSharer); ok && sharer.SharesScrapes() {
				extractors = append(extractors, sharer)
			}
		}
		if interval, ok := intervals[name]; ok && len(extractors) > 0 && len(extractors) == len(src.Extractors) {
			sharded = append(sharded, ShardedSource{
				Name: name, Interval: interval, SyncInterval: effectiveSyncInterval(cfg.SyncInterval), extractors: extractors,
			})
		}
	}
	return sharded
}

// Fallback returns the age at which the last scrape a replica got from its peers
// no longer replaces a poll. In steady state that age stays below Interval +
// SyncInterval, so one late exchange does not make the replica poll.
func (s ShardedSource) Fallback() time.Duration {
	return max(2*s.Interval, s.Interval+2*s.SyncInterval)
}

func effectiveSyncInterval(interval time.Duration) time.Duration {
	if interval <= 0 {
		return defaultCrossReplicaSyncInterval
	}
	return interval
}
