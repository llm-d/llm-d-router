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
	"slices"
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
	imported     *atomic.Pointer[attrprefix.PrefixHashSet]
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
			imported:                r.imported,
		}
	}
	return r.inner.Register(reg)
}

type observingExtractor struct {
	fwkdl.EndpointExtractor
	fwkdl.CrossReplicaContributor
	importer     fwkdl.CrossReplicaImporter
	emptyImports *atomic.Int64
	// imported is the peer window of the last import.
	imported *atomic.Pointer[attrprefix.PrefixHashSet]
}

func (o *observingExtractor) ImportCrossReplica(ctx context.Context, endpointID string, peer any) error {
	err := o.importer.ImportCrossReplica(ctx, endpointID, peer)
	if set, ok := peer.(*attrprefix.PrefixHashSet); ok && err == nil {
		o.imported.Store(set)
		if len(set.Prompts) == 0 {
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
	imported     *atomic.Pointer[attrprefix.PrefixHashSet]
	cancel       context.CancelFunc
}

// newPrefixStandbyNode starts a replica whose approx-prefix-cache-producer has params.
func newPrefixStandbyNode(t *testing.T, name, protocolVersion, params string, endpointID types.NamespacedName, stateTTL, refreshInterval, syncInterval time.Duration) *prefixStandbyNode {
	t.Helper()
	ctx, cancel := context.WithCancel(t.Context())
	t.Cleanup(cancel)

	syncer := newP2PSyncer(ctx, "p2p", name, "127.0.0.1:0", "", stateTTL, refreshInterval)
	syncer.protocolVersion = protocolVersion
	peers := &staticPeers{}
	syncer.SetPeerSource(peers)

	handle := fwkplugin.NewEppHandle(ctx, func() []types.NamespacedName {
		return []types.NamespacedName{endpointID}
	}, fwkplugin.WithMetricsRecorder(prometheus.NewRegistry()))
	handle.SetCrossReplicaSyncer(syncer)

	producer, err := approximateprefix.ApproxPrefixCacheFactory(
		approximateprefix.ApproxPrefixCachePluginType,
		fwkplugin.StrictDecoder(json.RawMessage(params)),
		handle,
	)
	require.NoError(t, err)

	emptyImports := &atomic.Int64{}
	imported := &atomic.Pointer[attrprefix.PrefixHashSet]{}
	rt := datalayer.NewRuntime(time.Second)
	require.NoError(t, producer.(fwkdl.Registrant).RegisterDependencies(&observingRegistrar{
		inner:        rt,
		emptyImports: emptyImports,
		imported:     imported,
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
		imported:     imported,
		cancel:       cancel,
	}
}

// match schedules prompt on the node's endpoint and returns the prefix match.
func (n *prefixStandbyNode) match(t *testing.T, prompt []uint32) (*fwksched.InferenceRequest, fwksched.Endpoint, *attrprefix.PrefixCacheMatchInfo) {
	t.Helper()
	req := &fwksched.InferenceRequest{
		RequestID:   uuid.NewString(),
		TargetModel: "test-model",
		Body: &fwkrequest.InferenceRequestBody{
			TokenizedRequest: &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{TokenIDs: prompt}}},
		},
	}
	ep := fwksched.NewEndpoint(n.endpoint.GetMetadata(), n.endpoint.GetMetrics(), n.endpoint.GetAttributes())
	require.NoError(t, n.producer.(fwkrh.DataProducer).Produce(t.Context(), req, []fwksched.Endpoint{ep}))
	info, ok := fwkdl.ReadAttribute[*attrprefix.PrefixCacheMatchInfo](ep,
		attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(approximateprefix.ApproxPrefixCachePluginType))
	require.True(t, ok, "Produce must populate PrefixCacheMatchInfo")
	return req, ep, info
}

// serve sends prompt to the node's endpoint.
func (n *prefixStandbyNode) serve(t *testing.T, prompt []uint32) {
	t.Helper()
	req, ep, _ := n.match(t, prompt)
	require.NoError(t, n.producer.(fwkrh.PreRequest).PreRequest(t.Context(), req, &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults:     map[string]*fwksched.ProfileRunResult{"default": {TargetEndpoints: []fwksched.Endpoint{ep}}},
	}))
}

// window is what the node publishes for its endpoint.
func (n *prefixStandbyNode) window() *attrprefix.PrefixHashSet {
	spec := n.producer.(fwkdl.CrossReplicaContributor).CrossReplicaState()
	return spec.Read(n.endpoint.GetMetadata().ID.String()).(*attrprefix.PrefixHashSet)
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

// blocks returns the tokens of 64-token blocks, each filled with its number.
func blocks(numbers ...uint32) []uint32 {
	tokens := make([]uint32, 0, 64*len(numbers))
	for _, number := range numbers {
		tokens = append(tokens, slices.Repeat([]uint32{number}, 64)...)
	}
	return tokens
}

type prefixFailoverCase struct {
	name string
	// params configures the approx-prefix-cache-producer of both replicas.
	params string
	// prompts reach the active replica one after the other, each once the standby knows the one before.
	prompts [][]uint32
	// indexed is the number of blocks in the standby's index after each prompt.
	indexed []int
	// published is the number of prompts in the active replica's window at the end.
	published int
	// matched is the number of blocks of each prompt that the standby finds after the failover.
	matched []int
}

func TestP2PWarmStandbyPrefixFailover(t *testing.T) {
	for _, protocolVersion := range protocolVersions {
		t.Run(protocolVersion, func(t *testing.T) {
			for _, tc := range []prefixFailoverCase{
				{
					name:    "append",
					params:  `{"autoTune":false,"blockSizeTokens":64,"lruCapacityPerServer":1000}`,
					prompts: [][]uint32{blocks(1, 2), blocks(1, 2, 3, 4)},
					indexed: []int{2, 4}, published: 2, matched: []int{2, 4},
				},
				{
					// The window holds four blocks, so the third prompt trims the first. The standby
					// indexed that one before.
					name:    "trim",
					params:  `{"autoTune":false,"blockSizeTokens":64,"lruCapacityPerServer":1000,"maxSyncedTokens":256}`,
					prompts: [][]uint32{blocks(1, 2), blocks(3, 4), blocks(5, 6)},
					indexed: []int{2, 4, 6}, published: 2, matched: []int{2, 2, 2},
				},
				{
					// The index holds four blocks, so the third prompt evicts the first.
					name:    "eviction",
					params:  `{"autoTune":false,"blockSizeTokens":64,"lruCapacityPerServer":4}`,
					prompts: [][]uint32{blocks(1, 2), blocks(3, 4), blocks(5, 6)},
					indexed: []int{2, 4, 4}, published: 3, matched: []int{0, 2, 2},
				},
			} {
				t.Run(tc.name, func(t *testing.T) { testPrefixFailover(t, protocolVersion, tc) })
			}
		})
	}
}

func testPrefixFailover(t *testing.T, protocolVersion string, tc prefixFailoverCase) {
	const (
		stateTTL        = 200 * time.Millisecond
		refreshInterval = 40 * time.Millisecond
		syncInterval    = 15 * time.Millisecond
	)
	epID := types.NamespacedName{Namespace: "ns", Name: "backend-0"}
	epKey := epID.String()

	active := newPrefixStandbyNode(t, "active", protocolVersion, tc.params, epID, stateTTL, refreshInterval, syncInterval)
	standby := newPrefixStandbyNode(t, "standby", protocolVersion, tc.params, epID, stateTTL, refreshInterval, syncInterval)

	active.peers.set(peerOf("standby", standby.syncer.listener.Addr().String()))
	standby.peers.set(peerOf("active", active.syncer.listener.Addr().String()))

	// Warm the prompts on active only; standby receives zero request traffic.
	standbyDumper := standby.producer.(fwkplugin.StateDumper)
	for i, prompt := range tc.prompts {
		active.serve(t, prompt)
		require.Eventually(t, func() bool {
			window := active.window()
			return window.Base+uint64(len(window.Prompts)) == uint64(i+1)
		}, eventually, tick, "active must record prompt %d", i)
		require.EventuallyWithT(t, func(c *assert.CollectT) {
			imported := standby.imported.Load()
			require.NotNil(c, imported)
			require.Equal(c, active.window().Prompts, imported.Prompts)
		}, eventually, tick, "standby must import prompt %d off the request path without serving traffic", i)
		indexed, err := dumpPodBlocks(standbyDumper, epKey)
		require.NoError(t, err)
		require.Equal(t, tc.indexed[i], indexed)
	}
	require.Len(t, active.window().Prompts, tc.published)
	require.Equal(t, protocolVersion, (&replica{syncer: active.syncer}).linkProtocol("standby"))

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

	indexed, err := dumpPodBlocks(standbyDumper, epKey)
	require.NoError(t, err)
	require.Equal(t, tc.indexed[len(tc.indexed)-1], indexed, "empty post-expiry import must keep already-imported prefix blocks")

	// Simulate failover: route the prompts to standby after stateTTL expiry.
	for i, prompt := range tc.prompts {
		_, _, match := standby.match(t, prompt)
		require.Equal(t, tc.matched[i], match.MatchBlocks(), "prompt %d after active failure and stateTTL expiry", i)
		require.Equal(t, len(prompt)/64, match.TotalBlocks())
	}
}
