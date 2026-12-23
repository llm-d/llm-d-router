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
	"net"
	"net/http"
	"net/http/httptest"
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

// TestReplicaReadsEndpointScrapedByItsPeer runs two data layers over the p2p
// syncer. Only one of them reaches the endpoint's metrics.
func TestReplicaReadsEndpointScrapedByItsPeer(t *testing.T) {
	var waiting atomic.Int64
	engine := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		fmt.Fprintf(w, "vllm:num_requests_waiting %d\nvllm:num_requests_running 2\nvllm:kv_cache_usage_perc 0.5\n", waiting.Load())
	}))
	t.Cleanup(engine.Close)
	unreachable := httptest.NewServer(http.NotFoundHandler())
	t.Cleanup(unreachable.Close)

	listener, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	other, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	ports := []string{strconv.Itoa(listener.Addr().(*net.TCPAddr).Port), strconv.Itoa(other.Addr().(*net.TCPAddr).Port)}
	require.NoError(t, listener.Close())
	require.NoError(t, other.Close())

	endpoints := make([]fwkdl.Endpoint, 2)
	for i, host := range []string{engine.Listener.Addr().String(), unreachable.Listener.Addr().String()} {
		handle := fwkplugin.NewEppHandle(t.Context(), nil)
		create := func(factory fwkplugin.FactoryFunc, params string) fwkplugin.Plugin {
			plugin, err := factory("test", json.NewDecoder(strings.NewReader(params)), handle)
			require.NoError(t, err)
			return plugin
		}
		syncer := create(p2p.P2PSyncerFactory, `{"port": "`+ports[i]+`"}`).(*p2p.P2PSyncer)
		syncer.SetPeerSource(fixedPeers{{ID: fwkdl.ID{Namespace: "router", Name: "epp-" + ports[1-i]}, Address: "127.0.0.1", Port: ports[1-i]}})
		extractor := create(extractormetrics.CoreMetricsExtractorFactory, `{"syncCrossReplicaState": true}`)

		r := NewRuntime(50 * time.Millisecond)
		require.NoError(t, extractor.(fwkdl.Registrant).RegisterDependencies(r))
		require.NoError(t, r.Configure(&Config{
			Sources:      []DataSourceConfig{{Plugin: create(sourcemetrics.MetricsDataSourceFactory, `{}`), Extractors: []fwkplugin.Plugin{extractor}}},
			Syncer:       syncer,
			SyncInterval: 50 * time.Millisecond,
		}, logr.Discard()))
		require.NoError(t, r.StartCrossReplicaSync(t.Context()))
		endpoints[i] = r.NewEndpoint(t.Context(), &fwkdl.EndpointMetadata{ID: fwkdl.ID{Namespace: "ns", Name: "pod"}, MetricsHost: host})
		require.NotNil(t, endpoints[i])
		t.Cleanup(func() { r.ReleaseEndpoint(endpoints[i]) })
	}

	assert.NotContains(t, endpoints[1].GetAttributes().Keys(), fwkplugin.DataKey{}, "the extractor writes its imports itself")
	for _, want := range []int{3, 5} {
		waiting.Store(int64(want))
		require.EventuallyWithT(t, func(c *assert.CollectT) {
			metrics := endpoints[1].GetMetrics()
			assert.Equal(c, want, metrics.WaitingQueueSize)
			assert.InDelta(c, 0.5, metrics.KVCacheUsagePercent, 0)
			assert.Less(c, time.Since(metrics.UpdateTime), 500*time.Millisecond)
		}, 5*time.Second, 10*time.Millisecond)
	}
}
