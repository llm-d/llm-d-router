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

package preciseprefixcache

import (
	"bytes"
	"context"
	"encoding/json"
	"strings"
	"sync"
	"testing"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"sigs.k8s.io/controller-runtime/pkg/log"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	eppdatalayer "github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	"github.com/llm-d/llm-d-router/pkg/kvcache"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvevents"
)

func blockSizeMismatchEndpointsGauge(t *testing.T, pluginName string) float64 {
	t.Helper()
	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	for _, family := range families {
		if family.GetName() != "llm_d_epp_prefix_block_size_mismatch_endpoints" {
			continue
		}
		for _, metric := range family.GetMetric() {
			labels := map[string]string{}
			for _, label := range metric.GetLabel() {
				labels[label.GetName()] = label.GetValue()
			}
			if labels["plugin_name"] == pluginName && labels["plugin_type"] == PluginType {
				return metric.GetGauge().GetValue()
			}
		}
	}
	return 0
}

func blockSizeTestRequest(id string, numTokens int) *scheduling.InferenceRequest {
	tokens := make([]uint32, numTokens)
	for i := range tokens {
		tokens[i] = uint32(i + 1) //#nosec G115 -- test data
	}
	return &scheduling.InferenceRequest{
		RequestID:   id,
		TargetModel: "glm-5",
		Body: &fwkrequest.InferenceRequestBody{
			TokenizedRequest: &fwkrequest.TokenizedRequest{
				Prompts: []fwkrequest.PromptTokens{{TokenIDs: tokens}},
			},
		},
	}
}

func newTestBlockSizeProducer(ctx context.Context, t *testing.T, name string, tpCfg *kvblock.TokenProcessorConfig) *Producer {
	t.Helper()
	idxCfg, err := kvcache.NewDefaultConfig()
	require.NoError(t, err)
	kvCfg := kvevents.DefaultConfig()
	kvCfg.DiscoverPods = false
	p, err := New(ctx, name, PluginConfig{
		TokenProcessorConfig: tpCfg,
		IndexerConfig:        idxCfg,
		KVEventsConfig:       kvCfg,
	})
	require.NoError(t, err)
	return p
}

func TestConfigParser_BlockSizeTokensAuto(t *testing.T) {
	parsed, err := ConfigParser(json.NewDecoder(strings.NewReader(
		`{"tokenProcessorConfig":{"blockSizeTokens":"auto","hashSeed":"s"}}`,
	)), nil)
	require.NoError(t, err)
	cfg := parsed.(PluginConfig)
	require.NotNil(t, cfg.TokenProcessorConfig)
	assert.Equal(t, 0, cfg.TokenProcessorConfig.BlockSizeTokens)
	assert.Equal(t, "s", cfg.TokenProcessorConfig.HashSeed)

	_, err = ConfigParser(json.NewDecoder(strings.NewReader(
		`{"tokenProcessorConfig":{"blockSizeTokens":"invalid"}}`,
	)), nil)
	require.Error(t, err)
}

func TestProducer_AutoDerivesBlockSizeFromEffectiveAttentionBlockSize(t *testing.T) {
	cases := []struct {
		name  string
		tpCfg *kvblock.TokenProcessorConfig
	}{
		{name: "unset_token_processor_config", tpCfg: nil},
		{name: "explicit_auto_zero_block_size", tpCfg: &kvblock.TokenProcessorConfig{}},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var logBuf bytes.Buffer
			ctx, cancel := context.WithCancel(log.IntoContext(t.Context(), logging.NewTestLoggerWithWriter(&logBuf)))
			t.Cleanup(cancel)

			pluginName := "auto-derive-" + tc.name
			p := newTestBlockSizeProducer(ctx, t, pluginName, tc.tpCfg)

			ep := endpointWithMetrics("prefill-0", "10.0.0.1", &datalayer.Metrics{
				CacheBlockSize:          64,
				CacheEffectiveBlockSize: 256,
			})
			req := blockSizeTestRequest("req-1", 512)
			require.NoError(t, p.Produce(ctx, req, []scheduling.Endpoint{ep}))

			raw, ok := ep.Get(attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(pluginName))
			require.True(t, ok)
			info := raw.(*attrprefix.PrefixCacheMatchInfo)
			assert.Equal(t, 256, info.BlockSizeTokens())
			assert.Equal(t, 2, info.TotalBlocks())

			payload, err := p.DumpState()
			require.NoError(t, err)
			var state precisePrefixState
			require.NoError(t, json.Unmarshal(payload, &state))
			assert.Equal(t, 256, state.BlockSizeTokens)

			assert.Equal(t, 0.0, blockSizeMismatchEndpointsGauge(t, pluginName))
			assert.Contains(t, logBuf.String(), "Derived blockSizeTokens from endpoint metrics")
			assert.NotContains(t, logBuf.String(), "1:many block mapping")
		})
	}
}

func TestProducer_AutoDerivesBlockSizeFallsBackToCacheBlockSize(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	t.Cleanup(cancel)

	const pluginName = "auto-derive-fallback-block-size"
	p := newTestBlockSizeProducer(ctx, t, pluginName, nil)

	ep := endpointWithMetrics("prefill-0", "10.0.0.1", &datalayer.Metrics{
		CacheBlockSize: 64,
	})
	require.NoError(t, p.Produce(ctx, blockSizeTestRequest("req-fallback", 256), []scheduling.Endpoint{ep}))

	raw, ok := ep.Get(attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(pluginName))
	require.True(t, ok)
	info := raw.(*attrprefix.PrefixCacheMatchInfo)
	assert.Equal(t, 64, info.BlockSizeTokens())
	assert.Equal(t, 4, info.TotalBlocks())
	assert.Equal(t, 0.0, blockSizeMismatchEndpointsGauge(t, pluginName))
}

func TestProducer_ExplicitBlockSizeBelowEngineWarnsOnceAndSetsMetric(t *testing.T) {
	var logBuf bytes.Buffer
	ctx, cancel := context.WithCancel(log.IntoContext(t.Context(), logging.NewTestLoggerWithWriter(&logBuf)))
	t.Cleanup(cancel)

	const pluginName = "explicit-below-engine"
	p := newTestBlockSizeProducer(ctx, t, pluginName, &kvblock.TokenProcessorConfig{
		BlockSizeTokens: 64,
	})

	epA := endpointWithMetrics("prefill-a", "10.0.0.1", &datalayer.Metrics{
		CacheBlockSize:          64,
		CacheEffectiveBlockSize: 256,
	})
	epB := endpointWithMetrics("prefill-b", "10.0.0.2", &datalayer.Metrics{
		CacheBlockSize:          64,
		CacheEffectiveBlockSize: 256,
	})

	// Two requests against the same endpoints should warn only once per endpoint.
	require.NoError(t, p.Produce(ctx, blockSizeTestRequest("req-1", 512), []scheduling.Endpoint{epA, epB}))
	require.NoError(t, p.Produce(ctx, blockSizeTestRequest("req-2", 512), []scheduling.Endpoint{epA, epB}))

	raw, ok := epA.Get(attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(pluginName))
	require.True(t, ok)
	assert.Equal(t, 64, raw.(*attrprefix.PrefixCacheMatchInfo).BlockSizeTokens(), "explicit config must not be overridden")

	assert.Equal(t, 2.0, blockSizeMismatchEndpointsGauge(t, pluginName))
	assert.Equal(t, 2, strings.Count(logBuf.String(), "1:many block mapping"), "each mismatched endpoint must warn once")

	// Removing one endpoint decrements the mismatch gauge; matching the other clears it to 0.
	p.removeEndpointBlockSize(ctx, p.indexPodIdentifier(epA.GetMetadata()))
	assert.Equal(t, 1.0, blockSizeMismatchEndpointsGauge(t, pluginName))

	epBAligned := endpointWithMetrics("prefill-b", "10.0.0.2", &datalayer.Metrics{
		CacheBlockSize:          64,
		CacheEffectiveBlockSize: 64,
	})
	require.NoError(t, p.Produce(ctx, blockSizeTestRequest("req-3", 512), []scheduling.Endpoint{epBAligned}))
	assert.Equal(t, 0.0, blockSizeMismatchEndpointsGauge(t, pluginName))
}

func TestProducer_HeterogeneousEndpointBlockSizesDerivesLargestAndWarnsOnce(t *testing.T) {
	cases := []struct {
		name           string
		tpCfg          *kvblock.TokenProcessorConfig
		wantBlockSize  int
		wantMismatches float64
	}{
		{
			name:           "auto_uses_largest_on_heterogeneous_endpoints",
			tpCfg:          nil,
			wantBlockSize:  256,
			wantMismatches: 0,
		},
		{
			name:           "explicit_keeps_configured_on_heterogeneous_endpoints",
			tpCfg:          &kvblock.TokenProcessorConfig{BlockSizeTokens: 64},
			wantBlockSize:  64,
			wantMismatches: 1,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var logBuf bytes.Buffer
			ctx, cancel := context.WithCancel(log.IntoContext(t.Context(), logging.NewTestLoggerWithWriter(&logBuf)))
			t.Cleanup(cancel)

			pluginName := "heterogeneous-" + tc.name
			p := newTestBlockSizeProducer(ctx, t, pluginName, tc.tpCfg)

			epSmall := endpointWithMetrics("pod-small", "10.0.0.1", &datalayer.Metrics{
				CacheBlockSize: 64,
			})
			epLarge := endpointWithMetrics("pod-large", "10.0.0.2", &datalayer.Metrics{
				CacheBlockSize:          64,
				CacheEffectiveBlockSize: 256,
			})

			require.NoError(t, p.Produce(ctx, blockSizeTestRequest("req-1", 512), []scheduling.Endpoint{epSmall, epLarge}))
			require.NoError(t, p.Produce(ctx, blockSizeTestRequest("req-2", 512), []scheduling.Endpoint{epSmall, epLarge}))

			assert.Equal(t, tc.wantBlockSize, p.currentBlockSize())
			assert.Equal(t, tc.wantMismatches, blockSizeMismatchEndpointsGauge(t, pluginName))
			assert.Equal(t, 1, strings.Count(logBuf.String(), "endpoints report different effective KV block sizes"))
		})
	}
}

func TestProducer_AutoDerivesBlockSizeFloorsAt16ForSmallPageSize(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	t.Cleanup(cancel)

	const pluginName = "auto-sglang-page-size-1"
	p := newTestBlockSizeProducer(ctx, t, pluginName, nil)

	// SGLang reports page_size=1 on most platforms; auto must floor at 16
	// instead of hashing one key per token.
	epSGLang := endpointWithMetrics("sglang-0", "10.0.0.1", &datalayer.Metrics{
		CacheBlockSize: 1,
	})
	require.NoError(t, p.Produce(ctx, blockSizeTestRequest("req-sglang", 64), []scheduling.Endpoint{epSGLang}))
	assert.Equal(t, 16, p.currentBlockSize())
	assert.Equal(t, 0.0, blockSizeMismatchEndpointsGauge(t, pluginName))

	// Adding a larger endpoint raises auto to 64; removing it returns to the 16 floor.
	epVLLM := endpointWithMetrics("vllm-0", "10.0.0.2", &datalayer.Metrics{
		CacheBlockSize: 64,
	})
	require.NoError(t, p.Produce(ctx, blockSizeTestRequest("req-mixed", 128), []scheduling.Endpoint{epSGLang, epVLLM}))
	assert.Equal(t, 64, p.currentBlockSize())

	p.removeEndpointBlockSize(ctx, p.indexPodIdentifier(epVLLM.GetMetadata()))
	assert.Equal(t, 16, p.currentBlockSize())
}

type fakeSharedEventSource struct {
	mu      sync.Mutex
	resyncs []string
}

func (f *fakeSharedEventSource) RequestResync(_ kvevents.EventConsumer, sourceEndpoint string) bool {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.resyncs = append(f.resyncs, sourceEndpoint)
	return true
}

func TestProducer_AutoDeriveRequestsResyncForSnapshotSubscribers(t *testing.T) {
	t.Run("owned_subscribers", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		t.Cleanup(cancel)

		p := newTestBlockSizeProducer(ctx, t, "auto-resync-owned", nil)
		fakeSM := &fakeSubscriberManager{
			sourceEndpoints:   []string{"10.0.0.1:8080", "10.0.0.2:8080"},
			snapshotEndpoints: []string{"tcp://10.0.0.1:5558", "tcp://10.0.0.2:5558"},
		}
		p.subscribersManager = fakeSM

		// Second pod joined before its metrics were scraped; both must resync
		// when the first pod triggers an auto block-size update.
		epPending := endpointWithMetrics("pod-pending", "10.0.0.2", &datalayer.Metrics{})
		epScraped := endpointWithMetrics("pod-scraped", "10.0.0.1", &datalayer.Metrics{
			CacheBlockSize:          64,
			CacheEffectiveBlockSize: 256,
		})
		require.NoError(t, p.Produce(ctx, blockSizeTestRequest("req-resync", 512), []scheduling.Endpoint{epPending, epScraped}))
		assert.Equal(t, 256, p.currentBlockSize())
		assert.ElementsMatch(t, []string{"10.0.0.1:8080", "10.0.0.2:8080"}, fakeSM.resyncs)
	})

	t.Run("shared_kv_events_source", func(t *testing.T) {
		handle, _ := newHandle(t)
		instance, err := PluginFactory("auto-resync-shared", json.NewDecoder(strings.NewReader(
			`{"kvEventsSourceRef":"events","tokenProcessorConfig":{"blockSizeTokens":"auto"}}`,
		)), handle)
		require.NoError(t, err)
		p := instance.(*Producer)
		fakeSrc := &fakeSharedEventSource{}
		p.sharedSource = fakeSrc

		ep := endpointWithMetrics("pod-shared", "10.0.0.1", &datalayer.Metrics{
			CacheBlockSize:          64,
			CacheEffectiveBlockSize: 256,
		})
		require.NoError(t, p.Produce(handle.Context(), blockSizeTestRequest("req-shared", 512), []scheduling.Endpoint{ep}))
		assert.Equal(t, 256, p.currentBlockSize())
		assert.Equal(t, []string{"10.0.0.1:8080"}, fakeSrc.resyncs)
	})
}

func TestProducer_RemovedPodUnsticksAutoAcrossNonDiscoveryModes(t *testing.T) {
	cases := []struct {
		name   string
		params string
	}{
		{
			name:   "kvEventsSourceRef",
			params: `{"kvEventsSourceRef":"events","tokenProcessorConfig":{"blockSizeTokens":"auto"}}`,
		},
		{
			name:   "global_zmqEndpoint",
			params: `{"kvEventsConfig":{"zmqEndpoint":"tcp://127.0.0.1:0","allowUntrustedPublishers":true},"tokenProcessorConfig":{"blockSizeTokens":"auto"}}`,
		},
		{
			name:   "discoverPods_false",
			params: `{"kvEventsConfig":{"discoverPods":false},"tokenProcessorConfig":{"blockSizeTokens":"auto"}}`,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			handle, _ := newHandle(t)
			ctx := handle.Context()
			instance, err := PluginFactory("rollout-"+tc.name, json.NewDecoder(strings.NewReader(tc.params)), handle)
			require.NoError(t, err)
			p := instance.(*Producer)

			rt := eppdatalayer.NewRuntime(0)
			require.NoError(t, p.RegisterDependencies(rt))
			require.NoError(t, rt.Configure(nil, logr.Discard()))

			oldEP := endpointWithMetrics("pod-old", "10.0.0.1", &datalayer.Metrics{
				CacheBlockSize:          64,
				CacheEffectiveBlockSize: 256,
			})
			newEP := endpointWithMetrics("pod-new", "10.0.0.2", &datalayer.Metrics{
				CacheBlockSize: 64,
			})

			oldRuntimeEP := rt.NewEndpoint(ctx, oldEP.GetMetadata())
			rt.NewEndpoint(ctx, newEP.GetMetadata())
			require.NoError(t, p.Produce(ctx, blockSizeTestRequest("rollout-mid", 512), []scheduling.Endpoint{oldEP, newEP}))
			assert.Equal(t, 256, p.currentBlockSize())

			// Deleting the old pod via runtime notifications must evict it from
			// blockSizeTracker so auto drops to the new pod's 64-token block size.
			rt.ReleaseEndpoint(oldRuntimeEP)
			assert.Equal(t, 64, p.currentBlockSize())
		})
	}
}

func TestPreRequest_SpeculativeKeysStopAtEffectiveAttentionBlockSize(t *testing.T) {
	ctx := t.Context()
	p := newProducerForPreRequest(ctx, true, &fakeKVBlockIndex{})

	// Router block size is 16 (testBlockSize). Raw block_size is 16, but DCP=4
	// makes effective_attention_block_size = 64 (4 router blocks per engine block).
	// Six router blocks cover 96 tokens, so only the first 4 keys (64 tokens)
	// fall inside a whole effective engine block.
	endpoint := endpointWithMetrics("pod-dcp", "10.0.0.1", &datalayer.Metrics{
		CacheBlockSize:          testBlockSize,
		CacheEffectiveBlockSize: 4 * testBlockSize,
	})
	keys := keyRange(1, 6)
	req := &scheduling.InferenceRequest{RequestID: "req-dcp-speculative"}
	p.pluginState.Write(req.RequestID, blockKeysStateKey, &blockKeysState{
		perFormatKeys: map[kvblock.CacheFormat][][]kvblock.BlockHash{{BlockSize: testBlockSize}: {keys}},
	})

	require.NoError(t, p.PreRequest(ctx, req, primaryOnly("default", endpoint)))
	assert.Equal(t, 4, p.speculative.Match(keys, nil)["10.0.0.1:8080"])
}

func TestProducer_AutoDeriveConcurrentProduceAndDumpState(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	t.Cleanup(cancel)

	const pluginName = "auto-derive-concurrent"
	p := newTestBlockSizeProducer(ctx, t, pluginName, nil)

	var wg sync.WaitGroup
	for i := range 8 {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			metrics := &datalayer.Metrics{CacheBlockSize: 64, CacheEffectiveBlockSize: 256}
			if id%2 == 0 {
				metrics = &datalayer.Metrics{}
			}
			ep := endpointWithMetrics("pod-a", "10.0.0.1", metrics)
			for range 10 {
				_ = p.Produce(ctx, blockSizeTestRequest("req-concurrent", 512), []scheduling.Endpoint{ep})
				_, _ = p.DumpState()
			}
		}(i)
	}
	wg.Wait()
	assert.Equal(t, 256, p.currentBlockSize())
}

func TestProducer_AutoDerivesBlockSizeEndToEndKVEventMatch(t *testing.T) {
	handle, _ := newHandle(t)
	instance, err := PluginFactory("auto-e2e", json.NewDecoder(strings.NewReader(
		`{"kvEventsSourceRef":"events","tokenProcessorConfig":{"blockSizeTokens":"auto"}}`,
	)), handle)
	require.NoError(t, err)
	p := instance.(*Producer)
	ctx := handle.Context()

	ep := endpointWithMetrics("prefill-0", "10.0.0.1", &datalayer.Metrics{
		CacheBlockSize:          64,
		CacheEffectiveBlockSize: 256,
	})
	// First Produce derives blockSizeTokens=256 from effective_attention_block_size.
	require.NoError(t, p.Produce(ctx, blockSizeTestRequest("warmup", 300), []scheduling.Endpoint{ep}))
	require.Equal(t, 256, p.currentBlockSize())

	// Ingest a 256-token GPU BlockStoredEvent matching the engine's DCP effective block.
	req := blockSizeTestRequest("lookup", 300)
	storedTokens := req.Body.TokenizedRequest.Prompts[0].TokenIDs[:256]
	stored := &kvevents.BlockStoredEvent{
		BlockHashes: []uint64{42},
		Tokens:      storedTokens,
		BlockSize:   256,
		DeviceTier:  kvcache.GPUTier,
	}
	eventSource := kvevents.EventSource{Endpoint: p.indexPodIdentifier(ep.GetMetadata()), ModelName: req.TargetModel}
	require.NoError(t, p.sharedEvents.ProcessEvents(ctx, eventSource, kvevents.EventBatch{
		Events: []kvevents.GenericEvent{stored},
	}))

	// Lookup matches 1 full 256-token GPU block (1:1 mapping).
	epMatch := endpointWithMetrics("prefill-0", "10.0.0.1", &datalayer.Metrics{
		CacheBlockSize:          64,
		CacheEffectiveBlockSize: 256,
	})
	require.NoError(t, p.Produce(ctx, req, []scheduling.Endpoint{epMatch}))
	raw, ok := epMatch.Get(attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName("auto-e2e"))
	require.True(t, ok)
	info := raw.(*attrprefix.PrefixCacheMatchInfo)
	assert.Equal(t, 256, info.BlockSizeTokens())
	assert.Equal(t, 1, info.CachedBlockCount())
	gpuBlocks, _ := info.CachedBlocksForTier(kvcache.GPUTier)
	assert.Equal(t, 1, gpuBlocks)
}
