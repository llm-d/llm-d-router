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

package p2p

import (
	"context"
	"encoding/json"
	"sync/atomic"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/google/uuid"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"

	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/approximateprefix"
)

type observingRegistrar struct {
	inner        fwkdl.Registrar
	emptyImports *atomic.Int64
}

func (r *observingRegistrar) Register(reg fwkdl.PendingRegistration) error {
	epExt, okEp := reg.Extractor.(fwkdl.EndpointExtractor)
	contrib, okContrib := reg.Extractor.(fwkdl.CrossReplicaContributor)
	imp, okImp := reg.Extractor.(fwkdl.CrossReplicaImporter)
	if okEp && okContrib && okImp {
		reg.Extractor = &observingExtractor{
			EndpointExtractor:       epExt,
			CrossReplicaContributor: contrib,
			importer:                imp,
			emptyImports:            r.emptyImports,
		}
	}
	return r.inner.Register(reg)
}

type observingExtractor struct {
	fwkdl.EndpointExtractor
	fwkdl.CrossReplicaContributor
	importer     fwkdl.CrossReplicaImporter
	emptyImports *atomic.Int64
}

func (o *observingExtractor) ImportCrossReplica(ctx context.Context, endpointID string, peer any) error {
	err := o.importer.ImportCrossReplica(ctx, endpointID, peer)
	if err == nil {
		if set, ok := peer.(*attrprefix.PrefixHashSet); ok && len(set.Prompts) == 0 {
			o.emptyImports.Add(1)
		}
	}
	return err
}

type prefixStandbyNode struct {
	syncer       *P2PSyncer
	peers        *staticPeers
	runtime      *datalayer.Runtime
	producer     fwkplugin.Plugin
	endpoint     fwkdl.Endpoint
	emptyImports *atomic.Int64
	cancel       context.CancelFunc
}

func newPrefixStandbyNode(t *testing.T, name string, endpointID types.NamespacedName, stateTTL, refreshInterval, syncInterval time.Duration) *prefixStandbyNode {
	t.Helper()
	ctx, cancel := context.WithCancel(t.Context())
	t.Cleanup(cancel)

	syncer := newP2PSyncer(ctx, "p2p", name, "127.0.0.1:0", "", stateTTL, refreshInterval)
	peers := &staticPeers{}
	syncer.SetPeerSource(peers)

	handle := fwkplugin.NewEppHandle(ctx, func() []types.NamespacedName {
		return []types.NamespacedName{endpointID}
	}, fwkplugin.WithMetricsRecorder(prometheus.NewRegistry()))
	handle.SetCrossReplicaSyncer(syncer)

	rawParams := json.RawMessage(`{"autoTune":false,"blockSizeTokens":64,"lruCapacityPerServer":1000,"syncCrossReplicaState":true}`)
	producer, err := approximateprefix.ApproxPrefixCacheFactory(
		approximateprefix.ApproxPrefixCachePluginType,
		fwkplugin.StrictDecoder(rawParams),
		handle,
	)
	require.NoError(t, err)

	emptyImports := &atomic.Int64{}
	rt := datalayer.NewRuntime(time.Second)
	require.NoError(t, producer.(fwkdl.Registrant).RegisterDependencies(&observingRegistrar{
		inner:        rt,
		emptyImports: emptyImports,
	}))
	require.NoError(t, rt.Configure(&datalayer.Config{
		Syncer:         syncer,
		SyncInterval:   syncInterval,
		PublishTimeout: time.Second,
	}, logr.Discard()))
	require.NoError(t, rt.Start(ctx, nil))

	ep := rt.NewEndpoint(ctx, &fwkdl.EndpointMetadata{ID: endpointID})
	require.NotNil(t, ep)

	return &prefixStandbyNode{
		syncer:       syncer,
		peers:        peers,
		runtime:      rt,
		producer:     producer,
		endpoint:     ep,
		emptyImports: emptyImports,
		cancel:       cancel,
	}
}

func dumpPodBlocks(dumper fwkplugin.StateDumper, endpointID string) (int, error) {
	raw, err := dumper.DumpState()
	if err != nil {
		return 0, err
	}
	var state struct {
		Pods []struct {
			Pod    string `json:"pod"`
			Blocks int    `json:"blocks"`
		} `json:"pods"`
	}
	if err := json.Unmarshal(raw, &state); err != nil {
		return 0, err
	}
	for _, pod := range state.Pods {
		if pod.Pod == endpointID {
			return pod.Blocks, nil
		}
	}
	return 0, nil
}

func TestP2PWarmStandbyPrefixFailover(t *testing.T) {
	const (
		stateTTL        = 200 * time.Millisecond
		refreshInterval = 40 * time.Millisecond
		syncInterval    = 15 * time.Millisecond
	)
	epID := types.NamespacedName{Namespace: "ns", Name: "backend-0"}
	epKey := epID.String()

	active := newPrefixStandbyNode(t, "active", epID, stateTTL, refreshInterval, syncInterval)
	standby := newPrefixStandbyNode(t, "standby", epID, stateTTL, refreshInterval, syncInterval)

	active.peers.set(peerOf("standby", standby.syncer.listener.Addr().String()))
	standby.peers.set(peerOf("active", active.syncer.listener.Addr().String()))

	// Build a 128-token prompt (2 full blocks at blockSizeTokens=64).
	tokens := make([]uint32, 128)
	for i := range tokens {
		tokens[i] = uint32(i + 1)
	}
	makeReq := func() *fwksched.InferenceRequest {
		return &fwksched.InferenceRequest{
			RequestID:   uuid.NewString(),
			TargetModel: "test-model",
			Body: &fwkrequest.InferenceRequestBody{
				TokenizedRequest: &fwkrequest.TokenizedRequest{
					Prompts: []fwkrequest.PromptTokens{{TokenIDs: tokens}},
				},
			},
		}
	}

	// Warm the prompt on active only; standby receives zero request traffic.
	activeSchedEP := fwksched.NewEndpoint(active.endpoint.GetMetadata(), active.endpoint.GetMetrics(), active.endpoint.GetAttributes())
	warmReq := makeReq()
	require.NoError(t, active.producer.(fwkrh.DataProducer).Produce(t.Context(), warmReq, []fwksched.Endpoint{activeSchedEP}))
	require.NoError(t, active.producer.(fwkrh.PreRequest).PreRequest(t.Context(), warmReq, &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"default": {TargetEndpoints: []fwksched.Endpoint{activeSchedEP}},
		},
	}))

	standbyDumper := standby.producer.(fwkplugin.StateDumper)
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		blocks, err := dumpPodBlocks(standbyDumper, epKey)
		require.NoError(c, err)
		require.Equal(c, 2, blocks)
	}, eventually, tick, "standby must import prefix hashes off the request path without serving traffic")

	standbySpec := standby.producer.(fwkdl.CrossReplicaContributor).CrossReplicaState()
	_, versionWithPeer, ok := standby.syncer.PeerSnapshot(standbySpec, epKey)
	require.True(t, ok)
	require.NotZero(t, versionWithPeer)
	emptyImportsBeforeCancel := standby.emptyImports.Load()

	// Shut down active, wait for its peer state in standby's P2PSyncer to expire,
	// and wait for standby's importWorker to process the empty post-expiry snapshot.
	active.cancel()
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		peer, version, ok := standby.syncer.PeerSnapshot(standbySpec, epKey)
		require.True(c, ok)
		require.NotEqual(c, versionWithPeer, version)
		set, ok := peer.(*attrprefix.PrefixHashSet)
		require.True(c, ok)
		require.Empty(c, set.Prompts)
	}, eventually, tick, "expired peer state must transition to an empty snapshot with a new version")

	require.EventuallyWithT(t, func(c *assert.CollectT) {
		require.Greater(c, standby.emptyImports.Load(), emptyImportsBeforeCancel)
	}, eventually, tick, "standby importWorker must process the empty post-expiry snapshot")

	blocksAfterEmptyImport, err := dumpPodBlocks(standbyDumper, epKey)
	require.NoError(t, err)
	require.Equal(t, 2, blocksAfterEmptyImport, "empty post-expiry import must keep already-imported prefix blocks")

	// Simulate failover: route the follow-up request to standby after stateTTL expiry.
	standbySchedEP := fwksched.NewEndpoint(standby.endpoint.GetMetadata(), standby.endpoint.GetMetrics(), standby.endpoint.GetAttributes())
	failoverReq := makeReq()
	require.NoError(t, standby.producer.(fwkrh.DataProducer).Produce(t.Context(), failoverReq, []fwksched.Endpoint{standbySchedEP}))

	matchKey := attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(approximateprefix.ApproxPrefixCachePluginType)
	rawMatch, ok := standbySchedEP.Get(matchKey)
	require.True(t, ok, "standby Produce must populate PrefixCacheMatchInfo")
	matchInfo, ok := rawMatch.(*attrprefix.PrefixCacheMatchInfo)
	require.True(t, ok)
	require.Equal(t, 2, matchInfo.MatchBlocks(), "standby must keep imported prefix blocks after active failure and stateTTL expiry")
	require.Equal(t, 2, matchInfo.TotalBlocks())
}
