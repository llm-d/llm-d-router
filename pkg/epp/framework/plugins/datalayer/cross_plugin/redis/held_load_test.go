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

package redis

import (
	"testing"
	"time"

	"github.com/alicebob/miniredis/v2"
	"github.com/go-logr/logr"
	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/saturationdetector/utilization"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/inflightload"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

// Peer requests that finish during a Redis outage must not keep an idle pool saturated.
func TestRedisOutageKeepsIdlePoolUnsaturated(t *testing.T) {
	plugin, err := inflightload.InFlightLoadProducerFactory("inflight-load-producer", nil, testutils.NewTestHandle(t.Context()))
	require.NoError(t, err)
	spec := plugin.(fwkdl.CrossReplicaContributor).CrossReplicaState()

	server := miniredis.RunT(t)
	syncer, _ := newTestSyncer(t, server, testReplicaID)
	seedReplica(t, server, spec.StateKey, "epp-b", &attrconcurrency.InFlightLoad{Requests: 6})
	require.NoError(t, syncer.Set(t.Context(), spec, testEndpointID))

	detector := utilization.NewDetector("detector", utilization.Config{
		QueueDepthThreshold:       utilization.DefaultQueueDepthThreshold,
		KVCacheUtilThreshold:      utilization.DefaultKVCacheUtilThreshold,
		MetricsStalenessThreshold: time.Minute,
	}, logr.Discard())
	idleSaturation := func() float64 {
		load, _, err := syncer.Get(t.Context(), spec, testEndpointID)
		require.NoError(t, err)
		require.Equal(t, int64(6), load.(*attrconcurrency.InFlightLoad).Requests, "peer load keeps counting for other consumers")
		endpoint := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{}, &fwkdl.Metrics{UpdateTime: time.Now()})
		endpoint.GetAttributes().Put(attrconcurrency.InFlightLoadDataKey, load.(fwkdl.Cloneable))
		return detector.Saturation(t.Context(), []fwkdl.Endpoint{endpoint})
	}
	require.InDelta(t, 1.2, idleSaturation(), 1e-9, "current peer load can be ahead of the scrape")

	server.Close()
	require.Error(t, syncer.Set(t.Context(), spec, testEndpointID))
	require.InDelta(t, 1.2, idleSaturation(), 1e-9, "a failed refresh within the TTL changes nothing")

	agePeerAggregate(t, syncer, spec.StateKey, testStateTTL+time.Second)
	require.Zero(t, idleSaturation())
}
