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
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

type importingSyncer struct {
	fwkdl.CrossReplicaSyncer
	fwkdl.CrossReplicaPeerReader
}

type otherSyncer struct{ fwkdl.CrossReplicaSyncer }

type stubSharer struct {
	stubExtractor
	shares             bool
	interval, fallback time.Duration
}

func (s *stubSharer) SharesScrapes() bool                     { return s.shares }
func (s *stubSharer) SetPeerSource(fwkdl.PeerSource)          {}
func (s *stubSharer) NeedsScrape(fwkdl.Endpoint, string) bool { return true }
func (s *stubSharer) SetScrapeTiming(interval, fallback time.Duration) {
	s.interval, s.fallback = interval, fallback
}

type intervalSource struct {
	dataSource
	interval time.Duration
}

func (s *intervalSource) Interval() time.Duration { return s.interval }

// TestConfigureSharesTiming checks which sources EPP replicas can shard, and the
// timing that their extractors get.
func TestConfigureSharesTiming(t *testing.T) {
	const ms = time.Millisecond
	for _, tc := range []struct {
		name             string
		syncer           fwkdl.CrossReplicaSyncer
		off              bool
		other            []fwkplugin.Plugin
		interval, sync   time.Duration
		wantInt, wantAge time.Duration // zero: not sharded
	}{
		{name: "unset_sync_interval", syncer: importingSyncer{}, wantInt: 50 * ms, wantAge: 450 * ms},
		{name: "fast_sync", syncer: importingSyncer{}, sync: 20 * ms, wantInt: 50 * ms, wantAge: 100 * ms},
		{name: "slow_source", syncer: importingSyncer{}, sync: 200 * ms, interval: time.Second, wantInt: time.Second, wantAge: 2 * time.Second},
		{name: "no_syncer"},
		{name: "syncer_without_imports", syncer: otherSyncer{}},
		{name: "another_extractor", syncer: importingSyncer{}, other: []fwkplugin.Plugin{&stubExtractor{kind: "other"}}},
		{name: "sharing_off", syncer: importingSyncer{}, off: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			sharer := &stubSharer{stubExtractor: stubExtractor{kind: "sharer"}, shares: !tc.off}
			require.NoError(t, NewRuntime(50*ms).Configure(&Config{
				Sources: []DataSourceConfig{{
					Plugin:     &intervalSource{dataSource: dataSource{kind: "source"}, interval: tc.interval},
					Extractors: append(tc.other, sharer),
				}},
				Syncer:       tc.syncer,
				SyncInterval: tc.sync,
			}, logr.Discard()))
			assert.Equal(t, tc.wantInt, sharer.interval)
			assert.Equal(t, tc.wantAge, sharer.fallback)
		})
	}
}
