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
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/statesync"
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

// polledSource is a polling source with the extractors that Configure bound to
// it, from the configuration and from code.
type polledSource struct {
	name       string
	interval   time.Duration
	extractors []fwkplugin.Plugin
}

// ShardedSources returns the polling sources that EPP replicas can split: the
// syncer imports what peers publish, and all extractors bound to the source
// share their scrapes. Call it after Configure.
func (r *Runtime) ShardedSources() []ShardedSource { return r.sharded }

func shardedSources(cfg *Config, polled []polledSource) []ShardedSource {
	if _, ok := cfg.Syncer.(fwkdl.CrossReplicaPeerReader); !ok {
		return nil
	}
	var sharded []ShardedSource
	for _, src := range polled {
		var extractors []fwkdl.ScrapeSharer
		for _, ext := range src.extractors {
			if sharer, ok := ext.(fwkdl.ScrapeSharer); ok && sharer.SharesScrapes() {
				extractors = append(extractors, sharer)
			}
		}
		if len(extractors) > 0 && len(extractors) == len(src.extractors) {
			sharded = append(sharded, ShardedSource{
				Name: src.name, Interval: src.interval, SyncInterval: effectiveSyncInterval(cfg.SyncInterval), extractors: extractors,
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
		return statesync.DefaultSyncInterval
	}
	return interval
}
