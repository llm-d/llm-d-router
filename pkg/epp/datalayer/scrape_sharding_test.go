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
		pending          []fwkplugin.Plugin // registered from code
		interval, sync   time.Duration
		wantInt, wantAge time.Duration // zero: not sharded
	}{
		{name: "unset_sync_interval", syncer: importingSyncer{}, wantInt: 50 * ms, wantAge: 450 * ms},
		{name: "fast_sync", syncer: importingSyncer{}, sync: 20 * ms, wantInt: 50 * ms, wantAge: 100 * ms},
		{name: "slow_source", syncer: importingSyncer{}, sync: 200 * ms, interval: time.Second, wantInt: time.Second, wantAge: 2 * time.Second},
		{name: "no_syncer"},
		{name: "syncer_without_imports", syncer: otherSyncer{}},
		{name: "another_extractor", syncer: importingSyncer{}, other: []fwkplugin.Plugin{&stubExtractor{kind: "other"}}},
		{name: "another_extractor_from_code", syncer: importingSyncer{}, pending: []fwkplugin.Plugin{&stubExtractor{kind: "other"}}},
		{
			name: "sharing_extractor_from_code", syncer: importingSyncer{}, wantInt: 50 * ms, wantAge: 450 * ms,
			pending: []fwkplugin.Plugin{&stubSharer{stubExtractor: stubExtractor{kind: "other"}, shares: true}},
		},
		{
			// The configured extractor of the same type wins, so this one is not bound.
			name: "same_extractor_from_code", syncer: importingSyncer{}, wantInt: 50 * ms, wantAge: 450 * ms,
			pending: []fwkplugin.Plugin{&stubExtractor{kind: "sharer"}},
		},
		{name: "sharing_off", syncer: importingSyncer{}, off: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			sharer := &stubSharer{stubExtractor: stubExtractor{kind: "sharer"}, shares: !tc.off}
			r := NewRuntime(50 * ms)
			for _, ext := range tc.pending {
				require.NoError(t, r.Register(fwkdl.PendingRegistration{SourceType: "source", Extractor: ext}))
			}
			require.NoError(t, r.Configure(&Config{
				Sources: []DataSourceConfig{{
					Plugin:     &intervalSource{dataSource: dataSource{kind: "source"}, interval: tc.interval},
					Extractors: append(tc.other, sharer),
				}},
				Syncer:       tc.syncer,
				SyncInterval: tc.sync,
			}, logr.Discard()))
			assert.Equal(t, tc.wantInt, sharer.interval)
			assert.Equal(t, tc.wantAge, sharer.fallback)
			if tc.wantAge == 0 {
				assert.Empty(t, r.ShardedSources())
				return
			}
			require.Len(t, r.ShardedSources(), 1)
			assert.Equal(t, tc.wantAge, r.ShardedSources()[0].Fallback())
			for _, ext := range tc.pending {
				if other, ok := ext.(*stubSharer); ok {
					assert.Equal(t, tc.wantAge, other.fallback)
				}
			}
		})
	}
}

// TestConfigureSharesTimingOfDefaultSource registers the source and its
// extractor from code. Such a source is polled on every tick.
func TestConfigureSharesTimingOfDefaultSource(t *testing.T) {
	sharer := &stubSharer{stubExtractor: stubExtractor{kind: "sharer"}, shares: true}
	r := NewRuntime(50 * time.Millisecond)
	require.NoError(t, r.Register(fwkdl.PendingRegistration{
		SourceType: "source", Extractor: sharer, DefaultSource: &intervalSource{dataSource: dataSource{kind: "source"}},
	}))
	require.NoError(t, r.Configure(&Config{Syncer: importingSyncer{}}, logr.Discard()))
	assert.Equal(t, 50*time.Millisecond, sharer.interval)
	assert.Equal(t, 450*time.Millisecond, sharer.fallback)
}
