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
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrloadsnapshot "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/loadsnapshot"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/p2p"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/orcaload"
)

// TestReplicaReadsLoadReportedToItsPeer runs two data layers with an
// orca-load-source over the p2p syncer. Only the first one gets responses.
func TestReplicaReadsLoadReportedToItsPeer(t *testing.T) {
	for _, protocol := range []string{"v1", "v2"} {
		t.Run(protocol, func(t *testing.T) {
			peers := localReplicas(t, 2)
			sources, endpoints := make([]*orcaload.Source, len(peers)), make([]fwkdl.Endpoint, len(peers))
			for i := range peers {
				plugin, err := p2p.P2PSyncerFactory("test", json.NewDecoder(strings.NewReader(
					fmt.Sprintf(`{"port": %q, "protocolVersion": %q}`, peers[i].Port, protocol))), fwkplugin.NewEppHandle(t.Context(), nil))
				require.NoError(t, err)
				syncer := plugin.(*p2p.P2PSyncer)
				syncer.SetPeerSource(fixedPeers(slices.Delete(slices.Clone(peers), i, i+1)))
				sources[i], err = orcaload.NewSource("", orcaload.Config{})
				require.NoError(t, err)

				r := NewRuntime(time.Second)
				require.NoError(t, sources[i].RegisterDependencies(r))
				require.NoError(t, r.Configure(&Config{Syncer: syncer, SyncInterval: 20 * time.Millisecond}, logr.Discard()))
				require.NoError(t, r.StartCrossReplicaSync(t.Context()))
				endpoints[i] = r.NewEndpoint(t.Context(), &fwkdl.EndpointMetadata{ID: fwkdl.ID{Namespace: "ns", Name: "pod"}})
				require.NotNil(t, endpoints[i])
				t.Cleanup(func() { r.ReleaseEndpoint(endpoints[i]) })
				endpoints[i].UpdateMetrics(&fwkdl.Metrics{KVCacheUsageSeries: 1})
			}
			second := fwksched.NewEndpoint(endpoints[1].GetMetadata(), endpoints[1].GetMetrics(), endpoints[1].GetAttributes())
			key := attrloadsnapshot.LoadSnapshotDataKey.WithNonEmptyProducerName(orcaload.PluginType)

			for waiting := range int64(3) {
				answered := time.Now()
				sources[0].ResponseHeader(t.Context(), nil, &fwkrh.Response{Headers: map[string]string{
					"endpoint-load-metrics": fmt.Sprintf("TEXT named_metrics.num_requests_waiting=%d", waiting+1),
				}}, endpoints[0].GetMetadata())
				require.EventuallyWithT(t, func(c *assert.CollectT) {
					snapshot, ok := attrloadsnapshot.Peek(second, key)
					if assert.True(c, ok) {
						assert.Equal(c, waiting+1, snapshot.WaitingReqs)
						assert.False(c, snapshot.ObservedAt.Before(answered))
						assert.True(c, snapshot.FreshAt(time.Now()))
					}
				}, 10*time.Second, 5*time.Millisecond)
			}
		})
	}
}
