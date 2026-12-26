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
	"context"
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"slices"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/p2p"
	extractormetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/metrics"
	sourcemetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/metrics"
)

type fixedPeers []fwkdl.PeerMetadata

func (p fixedPeers) Peers() []fwkdl.PeerMetadata { return p }

func (fixedPeers) SelfID() fwkdl.ID { return fwkdl.ID{} }

// TestReplicaReadsEndpointScrapedByItsPeers runs three data layers over the p2p
// syncer. The first scrapes the endpoint until it crashes, then the second does.
// The third never reaches the engine.
func TestReplicaReadsEndpointScrapedByItsPeers(t *testing.T) {
	for _, protocol := range []string{"v1", "v2"} {
		t.Run(protocol, func(t *testing.T) {
			const replicas = 3
			peers := make([]fwkdl.PeerMetadata, replicas)
			listeners := make([]net.Listener, replicas)
			for i := range replicas {
				var err error
				listeners[i], err = net.Listen("tcp", "127.0.0.1:0")
				require.NoError(t, err)
				port := strconv.Itoa(listeners[i].Addr().(*net.TCPAddr).Port)
				peers[i] = fwkdl.PeerMetadata{ID: fwkdl.ID{Namespace: "router", Name: "epp-" + port}, Address: "127.0.0.1", Port: port}
			}
			for _, listener := range listeners {
				require.NoError(t, listener.Close())
			}

			var owner, scrapes atomic.Int64
			endpoints := make([]fwkdl.Endpoint, replicas)
			crash := make([]context.CancelFunc, replicas)
			for i := range replicas {
				engine := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					if owner.Load() != int64(i) {
						http.NotFound(w, r)
						return
					}
					fmt.Fprintf(w, "vllm:num_requests_waiting %d\nvllm:num_requests_running 2\nvllm:kv_cache_usage_perc 0.5\n", scrapes.Add(1))
				}))
				t.Cleanup(engine.Close)
				var ctx context.Context
				ctx, crash[i] = context.WithCancel(t.Context())
				handle := fwkplugin.NewEppHandle(ctx, nil)
				create := func(factory fwkplugin.FactoryFunc, params string) fwkplugin.Plugin {
					plugin, err := factory("test", json.NewDecoder(strings.NewReader(params)), handle)
					require.NoError(t, err)
					return plugin
				}
				syncer := create(p2p.P2PSyncerFactory, fmt.Sprintf(`{"port": %q, "protocolVersion": %q, "stateTTL": "1m"}`, peers[i].Port, protocol)).(*p2p.P2PSyncer)
				syncer.SetPeerSource(fixedPeers(slices.Delete(slices.Clone(peers), i, i+1)))
				extractor := create(extractormetrics.CoreMetricsExtractorFactory, `{"syncCrossReplicaState": true}`)

				r := NewRuntime(50 * time.Millisecond)
				require.NoError(t, extractor.(fwkdl.Registrant).RegisterDependencies(r))
				require.NoError(t, r.Configure(&Config{
					Sources:      []DataSourceConfig{{Plugin: create(sourcemetrics.MetricsDataSourceFactory, `{}`), Extractors: []fwkplugin.Plugin{extractor}}},
					Syncer:       syncer,
					SyncInterval: 20 * time.Millisecond,
				}, logr.Discard()))
				require.NoError(t, r.StartCrossReplicaSync(ctx))
				endpoints[i] = r.NewEndpoint(ctx, &fwkdl.EndpointMetadata{ID: fwkdl.ID{Namespace: "ns", Name: "pod"}, MetricsHost: engine.Listener.Addr().String()})
				require.NotNil(t, endpoints[i])
				t.Cleanup(func() { r.ReleaseEndpoint(endpoints[i]) })
			}
			assert.NotContains(t, endpoints[2].GetAttributes().Keys(), fwkplugin.DataKey{}, "the extractor writes its imports itself")

			follows := func() {
				t.Helper()
				from := int(scrapes.Load())
				require.EventuallyWithT(t, func(c *assert.CollectT) {
					metrics := endpoints[2].GetMetrics()
					assert.Greater(c, metrics.WaitingQueueSize, from+3)
					assert.InDelta(c, 0.5, metrics.KVCacheUsagePercent, 0)
					assert.Less(c, time.Since(metrics.UpdateTime), 500*time.Millisecond)
				}, 10*time.Second, 10*time.Millisecond)
			}
			follows()
			crash[0]()
			owner.Store(1)
			follows()
		})
	}
}
