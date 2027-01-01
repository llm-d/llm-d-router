/*
Copyright 2025 The Kubernetes Authors.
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

package prefixcacheaffinity

import (
	"context"
	"fmt"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/utils/ptr"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrenginecapacity "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/enginecapacity"
	attrlatency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/latency"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
)

// makeEndpoint creates a test endpoint with the given prefix cache match ratio
// (prefixMatch out of 100 total blocks), predicted TTFT, and in-flight tokens.
func makeEndpoint(name string, prefixMatch int, ttft float64, tokens int64, uncached int64) fwksched.Endpoint {
	meta := &fwkdl.EndpointMetadata{
		ID: types.NamespacedName{Name: name, Namespace: "default"},
	}
	ep := fwksched.NewEndpoint(meta, &fwkdl.Metrics{}, fwkdl.NewAttributes())
	if prefixMatch >= 0 {
		ep.Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(prefixMatch, 100, 16))
	}
	if ttft >= 0 {
		ep.Put(attrlatency.LatencyPredictionInfoDataKey, attrlatency.NewLatencyPredictionInfo(true, true, 0, 0, ttft, 0, 0))
	}
	if tokens >= 0 {
		ep.Put(attrconcurrency.InFlightLoadDataKey, &attrconcurrency.InFlightLoad{Tokens: tokens})
	}
	if uncached >= 0 {
		ep.Put(attrconcurrency.UncachedRequestTokensDataKey, &attrconcurrency.UncachedRequestTokens{Tokens: uncached})
	}
	return ep
}

func newTestPlugin(config Config) *Plugin {
	return &Plugin{
		typedName:                    fwkplugin.TypedName{Type: PluginType, Name: "test"},
		config:                       config,
		prefixMatchDataKey:           attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(config.PrefixMatchInfoProducerName),
		latencyPredictionInfoDataKey: attrlatency.LatencyPredictionInfoDataKey.WithNonEmptyProducerName(config.LatencyPredictionInfoProducerName),
		inFlightLoadDataKey:          attrconcurrency.InFlightLoadDataKey.WithNonEmptyProducerName(config.InFlightLoadProducerName),
		outcomeDataKey:               fwkplugin.NewDataKey("affinity-outcome", PluginType).WithNonEmptyProducerName("test"),
		p2pDecisionDataKey:           attrprefix.P2PSourceDecisionDataKey.WithNonEmptyProducerName(config.P2PSourceProducerName),
		uncachedRequestDataKey:       attrconcurrency.UncachedRequestTokensDataKey.WithNonEmptyProducerName(config.InFlightLoadProducerName),
		engineCapacityDataKey:        attrenginecapacity.EngineCapacityAttributeKey.WithNonEmptyProducerName(config.EngineCapacityExtractorName),
	}
}

func TestFilter_AffinityThresholdDisabled(t *testing.T) {
	p := newTestPlugin(Config{AffinityThreshold: 0})
	endpoints := []fwksched.Endpoint{
		makeEndpoint("a", 0, 10, 0, -1),
		makeEndpoint("b", 90, 20, 0, -1),
	}
	result := p.Filter(context.Background(), nil, endpoints)
	assert.Equal(t, 2, len(result), "affinityThreshold=0 should return all")
}

func TestFilter_SingleEndpoint(t *testing.T) {
	p := newTestPlugin(Config{AffinityThreshold: 0.80})
	endpoints := []fwksched.Endpoint{makeEndpoint("a", 90, 10, 0, -1)}
	result := p.Filter(context.Background(), nil, endpoints)
	assert.Equal(t, 1, len(result), "single endpoint should always pass")
}

func TestFilter_NoStickyEndpoints(t *testing.T) {
	p := newTestPlugin(Config{AffinityThreshold: 0.80, ExplorationProbability: 0})
	endpoints := []fwksched.Endpoint{
		makeEndpoint("a", 10, 10, 0, -1),
		makeEndpoint("b", 20, 20, 0, -1),
		makeEndpoint("c", 50, 30, 0, -1),
	}
	result := p.Filter(context.Background(), nil, endpoints)
	assert.Equal(t, 3, len(result), "no sticky endpoints should return all")
}

func TestFilter_NarrowToSticky(t *testing.T) {
	p := newTestPlugin(Config{AffinityThreshold: 0.80, ExplorationProbability: 0, MaxTTFTPenaltyMs: 5000, TTFTSource: TTFTSourceLatencyPredictor})
	endpoints := []fwksched.Endpoint{
		makeEndpoint("a", 90, 100, 0, -1),
		makeEndpoint("b", 85, 120, 0, -1),
		makeEndpoint("c", 10, 50, 0, -1),
	}
	result := p.Filter(context.Background(), nil, endpoints)
	assert.Equal(t, 2, len(result), "should narrow to sticky endpoints")
}

func TestFilter_LowerTierCacheCountsFullyTowardThreshold(t *testing.T) {
	p := newTestPlugin(Config{AffinityThreshold: 0.80, ExplorationProbability: 0})
	cpuCached := makeEndpoint("cpu-cached", -1, -1, -1, -1)
	// Seven of seven blocks cached in a tier weighted 0.8: the weighted match is floor(5.6) = 5.
	cpuCached.Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(5, 7, 16).WithCachedBlockCount(7))
	endpoints := []fwksched.Endpoint{cpuCached, makeEndpoint("cold", 0, -1, -1, -1)}
	result := p.Filter(context.Background(), nil, endpoints)
	assert.Equal(t, []string{"cpu-cached"}, endpointNames(result))
}

func TestFilter_TTFTPenaltyBreaksStickiness(t *testing.T) {
	p := newTestPlugin(Config{AffinityThreshold: 0.80, ExplorationProbability: 0, MaxTTFTPenaltyMs: 100, TTFTSource: TTFTSourceLatencyPredictor})
	endpoints := []fwksched.Endpoint{
		makeEndpoint("a", 90, 500, 0, -1),
		makeEndpoint("b", 10, 50, 0, -1),
	}
	result := p.Filter(context.Background(), nil, endpoints)
	assert.Equal(t, 2, len(result), "TTFT penalty should break stickiness")
}

// With PeakPrefillThroughput=1000 tokens/sec, in-flight tokens map to TTFT as
// tokens/1000*1000 = tokens ms: endpoint "a" -> 500ms, "b" -> 50ms.
func TestFilter_ThroughputTTFTBreaksStickiness(t *testing.T) {
	p := newTestPlugin(Config{AffinityThreshold: 0.80, ExplorationProbability: 0, MaxTTFTPenaltyMs: 100, TTFTSource: TTFTSourcePrefillThroughput, PeakPrefillThroughput: 1000})
	endpoints := []fwksched.Endpoint{
		makeEndpoint("a", 90, 10, 500, -1),
		makeEndpoint("b", 10, 10, 50, -1),
	}
	result := p.Filter(context.Background(), nil, endpoints)
	assert.Equal(t, 2, len(result), "throughput-derived TTFT penalty should break stickiness")
}

func TestFilter_ThroughputTTFTWithinThreshold(t *testing.T) {
	p := newTestPlugin(Config{AffinityThreshold: 0.80, ExplorationProbability: 0, MaxTTFTPenaltyMs: 1000, TTFTSource: TTFTSourcePrefillThroughput, PeakPrefillThroughput: 1000})
	endpoints := []fwksched.Endpoint{
		makeEndpoint("a", 90, 10, 500, -1),
		makeEndpoint("b", 10, 10, 50, -1),
	}
	result := p.Filter(context.Background(), nil, endpoints)
	assert.Equal(t, 1, len(result), "throughput-derived TTFT within threshold should NOT break stickiness")
	assert.Equal(t, "a", result[0].GetMetadata().ID.Name)
}

// makeQueuedEndpoint creates a test endpoint with the EPP's in-flight load and
// the model server's waiting queue and KV cache usage.
func makeQueuedEndpoint(name string, prefixMatch int, load attrconcurrency.InFlightLoad, waiting int, kvCacheUsage float64) fwksched.Endpoint {
	meta := &fwkdl.EndpointMetadata{
		ID: types.NamespacedName{Name: name, Namespace: "default"},
	}
	metrics := &fwkdl.Metrics{WaitingQueueSize: waiting, KVCacheUsagePercent: kvCacheUsage}
	ep := fwksched.NewEndpoint(meta, metrics, fwkdl.NewAttributes())
	ep.Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(prefixMatch, 100, 16))
	ep.Put(attrconcurrency.InFlightLoadDataKey, &load)
	ep.Put(attrconcurrency.UncachedRequestTokensDataKey, &attrconcurrency.UncachedRequestTokens{Tokens: 0})
	return ep
}

// With PeakPrefillThroughput=1000 tokens/sec, 1000 in-flight tokens map to 1000ms;
// each queued request adds 1 / completionsPerSecond seconds.
func TestEndpointTTFT_QueueWait(t *testing.T) {
	full := Config{TTFTSource: TTFTSourcePrefillThroughput, PeakPrefillThroughput: 1000, TTFTEstimate: TTFTEstimateFull, MaxNumSeqs: 64}
	backlog := full
	backlog.TTFTEstimate = TTFTEstimateBackLog
	noLimit := full
	noLimit.MaxNumSeqs = 0
	kv := noLimit
	kv.QueueWaitKVCacheThreshold = 0.95
	fullKV := full
	fullKV.QueueWaitKVCacheThreshold = 0.95
	for _, tc := range []struct {
		name         string
		config       Config
		load         attrconcurrency.InFlightLoad
		waiting      int
		deferred     int
		kvCacheUsage float64
		want         float64
	}{
		{name: "no queue", config: full,
			load: attrconcurrency.InFlightLoad{Requests: 64, PendingRequests: 2, Tokens: 1000, CompletionsPerSecond: 2}, want: 1000},
		{name: "requests beyond the running limit", config: full,
			load: attrconcurrency.InFlightLoad{Requests: 74, PendingRequests: 10, Tokens: 1000, CompletionsPerSecond: 2}, want: 10 / 2.0 * 1000},
		{name: "queued share of pending tokens left out", config: full,
			load: attrconcurrency.InFlightLoad{Requests: 68, PendingRequests: 8, Tokens: 1000, CompletionsPerSecond: 2}, want: 500 + 4/2.0*1000},
		{name: "queued requests without completions", config: full,
			load: attrconcurrency.InFlightLoad{Requests: 66, PendingRequests: 4, Tokens: 1000}, want: 500 + 2*30*1000},
		{name: "scraped waiting ignored below the KV threshold", config: full, waiting: 20,
			load: attrconcurrency.InFlightLoad{Requests: 10, PendingRequests: 2, Tokens: 1000, CompletionsPerSecond: 2}, want: 1000},
		{name: "backlog ignores queue", config: backlog,
			load: attrconcurrency.InFlightLoad{Requests: 74, PendingRequests: 10, Tokens: 1000, CompletionsPerSecond: 2}, want: 1000},
		{name: "no running limit configured", config: noLimit,
			load: attrconcurrency.InFlightLoad{Requests: 74, PendingRequests: 10, Tokens: 1000, CompletionsPerSecond: 2}, want: 1000},
		{name: "KV cache full", config: kv, waiting: 8, kvCacheUsage: 0.97,
			load: attrconcurrency.InFlightLoad{Requests: 20, PendingRequests: 10, Tokens: 1000, CompletionsPerSecond: 2}, want: 200 + 8/2.0*1000},
		{name: "KV transfer waits left out of the KV queue", config: kv, waiting: 8, deferred: 6, kvCacheUsage: 0.97,
			load: attrconcurrency.InFlightLoad{Requests: 20, PendingRequests: 10, Tokens: 1000, CompletionsPerSecond: 2}, want: 800 + 2/2.0*1000},
		{name: "KV cache below threshold", config: kv, waiting: 8, kvCacheUsage: 0.90,
			load: attrconcurrency.InFlightLoad{Requests: 20, PendingRequests: 10, Tokens: 1000, CompletionsPerSecond: 2}, want: 1000},
		{name: "KV threshold not configured", config: noLimit, waiting: 8, kvCacheUsage: 0.97,
			load: attrconcurrency.InFlightLoad{Requests: 20, PendingRequests: 10, Tokens: 1000, CompletionsPerSecond: 2}, want: 1000},
		{name: "larger of slot queue and KV waiting", config: fullKV, waiting: 3, kvCacheUsage: 0.97,
			load: attrconcurrency.InFlightLoad{Requests: 69, PendingRequests: 10, Tokens: 1000, CompletionsPerSecond: 2}, want: 500 + 5/2.0*1000},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p := newTestPlugin(tc.config)
			ep := makeQueuedEndpoint("a", 90, tc.load, tc.waiting, tc.kvCacheUsage)
			if tc.deferred > 0 {
				ep.Put(attrmetrics.DeferredQueueSizeDataKey, attrmetrics.ScalarMetricValue(tc.deferred))
			}
			ttft, ok := p.endpointTTFT(ep)
			assert.True(t, ok)
			assert.InDelta(t, tc.want, ttft, 1e-6)
		})
	}
}

// A sticky endpoint with little prefill work but a long slot queue breaks
// stickiness through the queue wait alone.
func TestFilter_QueueWaitBreaksStickiness(t *testing.T) {
	p := newTestPlugin(Config{AffinityThreshold: 0.80, MaxTTFTPenaltyMs: 2000, TTFTSource: TTFTSourcePrefillThroughput,
		PeakPrefillThroughput: 1000, TTFTEstimate: TTFTEstimateFull, MaxNumSeqs: 64})
	endpoints := []fwksched.Endpoint{
		makeQueuedEndpoint("a", 90, attrconcurrency.InFlightLoad{Requests: 85, PendingRequests: 21, Tokens: 100, CompletionsPerSecond: 1.6}, 21, 0),
		makeQueuedEndpoint("b", 10, attrconcurrency.InFlightLoad{}, 0, 0),
	}
	result := p.Filter(context.Background(), nil, endpoints)
	assert.Equal(t, 2, len(result), "queue wait should break stickiness")
}

// Equal queues on every endpoint give equal queue waits, so the sticky endpoint
// stays sticky.
func TestFilter_EqualQueuesKeepStickiness(t *testing.T) {
	p := newTestPlugin(Config{AffinityThreshold: 0.80, MaxTTFTPenaltyMs: 2000, TTFTSource: TTFTSourcePrefillThroughput,
		PeakPrefillThroughput: 1000, TTFTEstimate: TTFTEstimateFull, MaxNumSeqs: 8})
	load := attrconcurrency.InFlightLoad{Requests: 28, PendingRequests: 22, Tokens: 1000, CompletionsPerSecond: 0.5}
	endpoints := []fwksched.Endpoint{
		makeQueuedEndpoint("a", 90, load, 20, 0),
		makeQueuedEndpoint("b", 10, load, 20, 0),
	}
	result := p.Filter(context.Background(), nil, endpoints)
	assert.Equal(t, 1, len(result))
}

func TestFilter_TTFTPenaltyDisabled(t *testing.T) {
	p := newTestPlugin(Config{AffinityThreshold: 0.80, ExplorationProbability: 0, MaxTTFTPenaltyMs: 0, TTFTSource: TTFTSourcePrefillThroughput, PeakPrefillThroughput: 1000})
	endpoints := []fwksched.Endpoint{
		makeEndpoint("a", 90, 10, 5000, -1), // Huge load
		makeEndpoint("b", 10, 10, 50, -1),
	}
	result := p.Filter(context.Background(), nil, endpoints)
	assert.Equal(t, 1, len(result), "maxTTFTPenaltyMs=0 should NOT break stickiness")
	assert.Equal(t, "a", result[0].GetMetadata().ID.Name)
}

func TestFilter_ExplorationProbability(t *testing.T) {
	p := newTestPlugin(Config{AffinityThreshold: 0.80, ExplorationProbability: 1.0})
	endpoints := []fwksched.Endpoint{
		makeEndpoint("a", 90, 100, 0, -1),
		makeEndpoint("b", 10, 50, 0, -1),
	}
	result := p.Filter(context.Background(), nil, endpoints)
	assert.Equal(t, 2, len(result), "epsilon=1.0 should always skip gate")
}

func TestFilter_StickyMissingSignalPredictor(t *testing.T) {
	p := newTestPlugin(Config{AffinityThreshold: 0.80, MaxTTFTPenaltyMs: 100, TTFTSource: TTFTSourceLatencyPredictor})
	endpoints := []fwksched.Endpoint{
		makeEndpoint("a", 90, -1, 0, -1),
		makeEndpoint("b", 10, 50, 0, -1),
	}
	result := p.Filter(context.Background(), nil, endpoints)
	assert.Equal(t, endpoints, result, "missing sticky signal should return all endpoints")
}

func TestFilter_NonStickyMissingSignalPredictor(t *testing.T) {
	p := newTestPlugin(Config{AffinityThreshold: 0.80, MaxTTFTPenaltyMs: 100, TTFTSource: TTFTSourceLatencyPredictor})
	endpoints := []fwksched.Endpoint{
		makeEndpoint("a", 90, 5000, 0, -1),
		makeEndpoint("b", 10, -1, 0, -1),
	}
	result := p.Filter(context.Background(), nil, endpoints)
	assert.Equal(t, endpoints, result, "missing non-sticky signal should return all endpoints")
}

func TestFilter_NonStickyMissingSignalThroughput(t *testing.T) {
	p := newTestPlugin(Config{AffinityThreshold: 0.80, MaxTTFTPenaltyMs: 100, TTFTSource: TTFTSourcePrefillThroughput, PeakPrefillThroughput: 1000})
	endpoints := []fwksched.Endpoint{
		makeEndpoint("a", 90, -1, 500, -1),
		makeEndpoint("b", 10, -1, -1, -1),
	}
	result := p.Filter(context.Background(), nil, endpoints)
	assert.Equal(t, endpoints, result, "missing non-sticky signal should return all endpoints")
}

func TestFilter_StickyMissingSignalThroughput(t *testing.T) {
	p := newTestPlugin(Config{AffinityThreshold: 0.80, MaxTTFTPenaltyMs: 100, TTFTSource: TTFTSourcePrefillThroughput, PeakPrefillThroughput: 1000})
	endpoints := []fwksched.Endpoint{
		makeEndpoint("a", 90, -1, -1, -1),
		makeEndpoint("b", 10, -1, 50, -1),
	}
	result := p.Filter(context.Background(), nil, endpoints)
	assert.Equal(t, endpoints, result, "missing sticky signal should return all endpoints")
}

func TestFilter_MissingSignalBothPredictor(t *testing.T) {
	p := newTestPlugin(Config{AffinityThreshold: 0.80, MaxTTFTPenaltyMs: 100, TTFTSource: TTFTSourceLatencyPredictor})
	endpoints := []fwksched.Endpoint{
		makeEndpoint("a", 90, -1, 0, -1),
		makeEndpoint("b", 10, -1, 0, -1),
	}
	result := p.Filter(context.Background(), nil, endpoints)
	assert.Equal(t, endpoints, result, "missing signals should return all endpoints")
}

func TestFilter_BusyWarmEndpointPreservesStickiness(t *testing.T) {
	p := newTestPlugin(Config{AffinityThreshold: 0.80, MaxTTFTPenaltyMs: 5000, PeakPrefillThroughput: 1000, TTFTSource: TTFTSourcePrefillThroughput, TTFTEstimate: TTFTEstimateFull})
	endpoints := []fwksched.Endpoint{
		makeEndpoint("a", 90, -1, 10000, 100),
		makeEndpoint("b", 90, -1, 7000, 2000),
		makeEndpoint("c", 10, -1, 1000, 8000),
	}
	result := p.Filter(context.Background(), nil, endpoints)
	assert.Equal(t, 2, len(result), "uncached tokens should keep sticky set within penalty threshold")
}

func TestFilter_FlagOffIgnoresUncachedTokens(t *testing.T) {
	// Same endpoints as BusyWarmEndpointPreservesStickiness but with
	// TTFTEstimate: TTFTEstimateBackLog.
	p := newTestPlugin(Config{AffinityThreshold: 0.80, MaxTTFTPenaltyMs: 5000, PeakPrefillThroughput: 1000, TTFTSource: TTFTSourcePrefillThroughput, TTFTEstimate: TTFTEstimateBackLog})
	endpoints := []fwksched.Endpoint{
		makeEndpoint("a", 90, -1, 10000, 100),
		makeEndpoint("b", 90, -1, 7000, 2000),
		makeEndpoint("c", 10, -1, 1000, 8000),
	}
	result := p.Filter(context.Background(), nil, endpoints)
	assert.Equal(t, 3, len(result), "without the flag, uncached tokens are ignored and stickiness breaks")
}

func TestFilter_StickyLoadExceedsPenaltyThreshold(t *testing.T) {
	p := newTestPlugin(Config{AffinityThreshold: 0.80, MaxTTFTPenaltyMs: 5000, PeakPrefillThroughput: 1000, TTFTSource: TTFTSourcePrefillThroughput, TTFTEstimate: TTFTEstimateFull})
	endpoints := []fwksched.Endpoint{
		makeEndpoint("a", 90, -1, 10000, 100),
		makeEndpoint("b", 90, -1, 7000, 2000),
		makeEndpoint("c", 10, -1, 100, 3000),
	}
	result := p.Filter(context.Background(), nil, endpoints)
	assert.Equal(t, 3, len(result), "sticky load exceeds penalty threshold")
}

func TestFilter_MissingUncachedTokensReturnAll(t *testing.T) {
	p := newTestPlugin(Config{AffinityThreshold: 0.80, MaxTTFTPenaltyMs: 5000, PeakPrefillThroughput: 1000, TTFTSource: TTFTSourcePrefillThroughput, TTFTEstimate: TTFTEstimateFull})
	endpoints := []fwksched.Endpoint{
		makeEndpoint("a", 90, -1, 500, -1),
		makeEndpoint("b", 10, -1, 100, 200),
	}
	result := p.Filter(context.Background(), nil, endpoints)
	assert.Equal(t, endpoints, result, "missing uncached tokens signal should return all endpoints")
}

func TestConsumes_ConditionalAttributes(t *testing.T) {
	// Gate disabled: neither TTFT source is consumed.
	p := newTestPlugin(Config{MaxTTFTPenaltyMs: 0})
	consumed := p.Consumes()
	_, ok := consumed.Required[p.inFlightLoadDataKey]
	assert.False(t, ok, "InFlightLoadDataKey should not be consumed when the gate is disabled")
	_, ok = consumed.Required[p.latencyPredictionInfoDataKey]
	assert.False(t, ok, "LatencyPredictionInfoDataKey should not be consumed when the gate is disabled")
	assert.Contains(t, consumed.Optional, p.inFlightLoadDataKey, "the queue cap reads the in-flight requests in every mode")
	assert.Contains(t, consumed.Optional, attrenginecapacity.EngineCapacityAttributeKey)

	// Gate using the latency predictor.
	p = newTestPlugin(Config{MaxTTFTPenaltyMs: 5000, TTFTSource: TTFTSourceLatencyPredictor})
	consumed = p.Consumes()
	_, ok = consumed.Required[p.latencyPredictionInfoDataKey]
	assert.True(t, ok)
	_, ok = consumed.Required[p.inFlightLoadDataKey]
	assert.False(t, ok)

	// Gate using peak prefill throughput.
	p = newTestPlugin(Config{MaxTTFTPenaltyMs: 5000, TTFTSource: TTFTSourcePrefillThroughput, PeakPrefillThroughput: 1000})
	consumed = p.Consumes()
	_, ok = consumed.Required[p.inFlightLoadDataKey]
	assert.True(t, ok)
	_, ok = consumed.Required[p.latencyPredictionInfoDataKey]
	assert.False(t, ok)
	_, ok = consumed.Required[p.uncachedRequestDataKey]
	assert.False(t, ok)

	// Gate using peak prefill throughput with uncached tokens.
	p = newTestPlugin(Config{MaxTTFTPenaltyMs: 5000, TTFTSource: TTFTSourcePrefillThroughput, PeakPrefillThroughput: 1000, TTFTEstimate: TTFTEstimateFull})
	consumed = p.Consumes()
	_, ok = consumed.Required[p.inFlightLoadDataKey]
	assert.True(t, ok)
	_, ok = consumed.Required[p.uncachedRequestDataKey]
	assert.True(t, ok)
}

func TestFactory_ValidConfig(t *testing.T) {
	plugin, err := Factory("test", fwkplugin.StrictDecoder(nil), nil)
	assert.NoError(t, err)
	assert.NotNil(t, plugin)
	assert.Equal(t, PluginType, plugin.TypedName().Type)
}

func TestFactory_PartialConfigPreservesDefaults(t *testing.T) {
	// Setting only affinityThreshold should preserve defaults for other params.
	plugin, err := Factory("test", fwkplugin.StrictDecoder([]byte(`{"affinityThreshold": 0.95}`)), nil)
	assert.NoError(t, err)
	p := plugin.(*Plugin)
	assert.Equal(t, 0.95, p.config.AffinityThreshold)
	assert.Equal(t, DefaultConfig.ExplorationProbability, p.config.ExplorationProbability)
	assert.Equal(t, DefaultConfig.MaxTTFTPenaltyMs, p.config.MaxTTFTPenaltyMs)
	assert.Equal(t, DefaultConfig.TTFTEstimate, p.config.TTFTEstimate)

	// Setting only explorationProbability should preserve defaults for other params.
	plugin, err = Factory("test", fwkplugin.StrictDecoder([]byte(`{"explorationProbability": 0.05}`)), nil)
	assert.NoError(t, err)
	p = plugin.(*Plugin)
	assert.Equal(t, DefaultConfig.AffinityThreshold, p.config.AffinityThreshold)
	assert.Equal(t, 0.05, p.config.ExplorationProbability)
	assert.Equal(t, DefaultConfig.MaxTTFTPenaltyMs, p.config.MaxTTFTPenaltyMs)
	assert.Equal(t, DefaultConfig.TTFTEstimate, p.config.TTFTEstimate)

	// Setting only maxTTFTPenaltyMs should preserve defaults for other params.
	plugin, err = Factory("test", fwkplugin.StrictDecoder([]byte(`{"maxTTFTPenaltyMs": 10000}`)), nil)
	assert.NoError(t, err)
	p = plugin.(*Plugin)
	assert.Equal(t, DefaultConfig.AffinityThreshold, p.config.AffinityThreshold)
	assert.Equal(t, DefaultConfig.ExplorationProbability, p.config.ExplorationProbability)
	assert.Equal(t, float64(10000), p.config.MaxTTFTPenaltyMs)
	assert.Equal(t, DefaultConfig.TTFTSource, p.config.TTFTSource)
	assert.Equal(t, DefaultConfig.PeakPrefillThroughput, p.config.PeakPrefillThroughput)
	assert.Equal(t, DefaultConfig.TTFTEstimate, p.config.TTFTEstimate)
	assert.Equal(t, DefaultConfig.MaxColdKVCacheUsage, p.config.MaxColdKVCacheUsage)
}

func TestFactory_InvalidAffinityThreshold(t *testing.T) {
	for _, tc := range []struct {
		name string
		raw  string
	}{
		{
			name: "below zero",
			raw:  `{"affinityThreshold": -0.1}`,
		},
		{
			name: "above one",
			raw:  `{"affinityThreshold": 1.5}`,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := Factory("test", fwkplugin.StrictDecoder([]byte(tc.raw)), nil)
			assert.Error(t, err)
			assert.Contains(t, err.Error(), "affinityThreshold must be in [0, 1]")
		})
	}
}

func TestFactory_InvalidExplorationProbability(t *testing.T) {
	_, err := Factory("test", fwkplugin.StrictDecoder([]byte(`{"explorationProbability": -0.1}`)), nil)
	assert.Error(t, err)
	assert.Contains(t, err.Error(), "explorationProbability must be in [0, 1]")
}

func TestFactory_InvalidPeakPrefillThroughput(t *testing.T) {
	_, err := Factory("test", fwkplugin.StrictDecoder([]byte(`{"peakPrefillThroughput": -1}`)), nil)
	assert.Error(t, err)
	assert.Contains(t, err.Error(), "peakPrefillThroughput must be >= 0")
}

// The throughput TTFT source needs a non-zero divisor: with the gate enabled
// (maxTTFTPenaltyMs defaults to 5000) and ttftSource=prefillThroughput,
// peakPrefillThroughput=0 must be rejected.
func TestFactory_ThroughputModeRequiresPeakPrefillThroughput(t *testing.T) {
	_, err := Factory("test", fwkplugin.StrictDecoder([]byte(`{"ttftSource": "prefillThroughput", "peakPrefillThroughput": 0}`)), nil)
	assert.Error(t, err)
	assert.Contains(t, err.Error(), "peakPrefillThroughput must be > 0 when ttftSource is prefillThroughput")
}

func TestFactory_ThroughputModeValid(t *testing.T) {
	plugin, err := Factory("test", fwkplugin.StrictDecoder([]byte(`{"ttftSource": "prefillThroughput", "peakPrefillThroughput": 1000}`)), nil)
	assert.NoError(t, err)
	p := plugin.(*Plugin)
	assert.Equal(t, TTFTSourcePrefillThroughput, p.config.TTFTSource)
	assert.Equal(t, float64(1000), p.config.PeakPrefillThroughput)
}

// An unrecognized ttftSource value is rejected rather than silently treated as
// the default.
func TestFactory_InvalidTTFTSource(t *testing.T) {
	_, err := Factory("test", fwkplugin.StrictDecoder([]byte(`{"ttftSource": "bogus"}`)), nil)
	assert.Error(t, err)
	assert.Contains(t, err.Error(), "ttftSource must be")
}

// An unrecognized ttftEstimate value is rejected rather than silently treated as
// the default.
func TestFactory_InvalidTTFTEstimate(t *testing.T) {
	_, err := Factory("test", fwkplugin.StrictDecoder([]byte(`{"ttftEstimate": "bogus"}`)), nil)
	assert.Error(t, err)
	assert.Contains(t, err.Error(), "ttftEstimate must be")
}

func TestFactory_NegativeMaxNumSeqs(t *testing.T) {
	_, err := Factory("test", fwkplugin.StrictDecoder([]byte(`{"maxNumSeqs": -1}`)), nil)
	assert.Error(t, err)
	assert.Contains(t, err.Error(), "maxNumSeqs must be")
}

func TestFactory_InvalidQueueWaitKVCacheThreshold(t *testing.T) {
	for _, raw := range []string{`{"queueWaitKVCacheThreshold": -0.1}`, `{"queueWaitKVCacheThreshold": 1.1}`} {
		_, err := Factory("test", fwkplugin.StrictDecoder([]byte(raw)), nil)
		assert.Error(t, err)
		assert.Contains(t, err.Error(), "queueWaitKVCacheThreshold must be")
	}
}

func TestFactory_DefaultQueueWaitKVCacheThreshold(t *testing.T) {
	plugin, err := Factory("test", fwkplugin.StrictDecoder([]byte(`{}`)), nil)
	assert.NoError(t, err)
	assert.Equal(t, 0.95, plugin.(*Plugin).config.QueueWaitKVCacheThreshold)

	plugin, err = Factory("test", fwkplugin.StrictDecoder([]byte(`{"queueWaitKVCacheThreshold": 0}`)), nil)
	assert.NoError(t, err)
	assert.Zero(t, plugin.(*Plugin).config.QueueWaitKVCacheThreshold, "an explicit 0 turns the KV queue wait off")
}

func TestFactory_InvalidMaxColdKVCacheUsage(t *testing.T) {
	for _, tc := range []struct {
		name string
		raw  string
	}{
		{name: "below_zero", raw: `{"maxColdKVCacheUsage": -0.1}`},
		{name: "above_one", raw: `{"maxColdKVCacheUsage": 1.1}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := Factory("test", fwkplugin.StrictDecoder([]byte(tc.raw)), nil)
			assert.Error(t, err)
			assert.Contains(t, err.Error(), "maxColdKVCacheUsage must be in [0, 1]")
		})
	}
}

func TestFactory_DefaultMaxColdKVCacheUsage(t *testing.T) {
	plugin, err := Factory("test", fwkplugin.StrictDecoder([]byte(`{}`)), nil)
	assert.NoError(t, err)
	assert.Equal(t, 0.85, plugin.(*Plugin).config.MaxColdKVCacheUsage)

	plugin, err = Factory("test", fwkplugin.StrictDecoder([]byte(`{"maxColdKVCacheUsage": 0}`)), nil)
	assert.NoError(t, err)
	assert.Zero(t, plugin.(*Plugin).config.MaxColdKVCacheUsage, "an explicit 0 disables the cold-target KV guard")

	plugin, err = Factory("test", fwkplugin.StrictDecoder([]byte(`{"maxColdKVCacheUsage": 1}`)), nil)
	assert.NoError(t, err)
	assert.Equal(t, 1.0, plugin.(*Plugin).config.MaxColdKVCacheUsage)
}

func endpointNames(endpoints []fwksched.Endpoint) []string {
	names := make([]string, len(endpoints))
	for i, ep := range endpoints {
		names[i] = ep.GetMetadata().ID.Name
	}
	return names
}

func makeEndpointWithKV(name string, prefixMatch int, ttft float64, tokens int64, uncached int64, kv float64) fwksched.Endpoint {
	ep := makeEndpoint(name, prefixMatch, ttft, tokens, uncached)
	ep.GetMetrics().KVCacheUsagePercent = kv
	return ep
}

func makeEndpointNilMetrics(name string, prefixMatch int, tokens int64, uncached int64) fwksched.Endpoint {
	meta := &fwkdl.EndpointMetadata{
		ID: types.NamespacedName{Name: name, Namespace: "default"},
	}
	ep := fwksched.NewEndpoint(meta, nil, fwkdl.NewAttributes())
	ep.Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(prefixMatch, 100, 16))
	ep.Put(attrconcurrency.InFlightLoadDataKey, &attrconcurrency.InFlightLoad{Tokens: tokens})
	ep.Put(attrconcurrency.UncachedRequestTokensDataKey, &attrconcurrency.UncachedRequestTokens{Tokens: uncached})
	return ep
}

func TestFilter_MaxColdKVCacheUsage(t *testing.T) {
	fullCfg := Config{
		AffinityThreshold:         0.80,
		MaxTTFTPenaltyMs:          5000,
		TTFTSource:                TTFTSourcePrefillThroughput,
		PeakPrefillThroughput:     1000,
		TTFTEstimate:              TTFTEstimateFull,
		QueueWaitKVCacheThreshold: 0.95,
		MaxColdKVCacheUsage:       0.85,
	}
	disabledCfg := fullCfg
	disabledCfg.MaxColdKVCacheUsage = 0

	predictorCfg := Config{
		AffinityThreshold:   0.80,
		MaxTTFTPenaltyMs:    100,
		TTFTSource:          TTFTSourceLatencyPredictor,
		MaxColdKVCacheUsage: 0.85,
	}

	tightCfg := Config{
		AffinityThreshold:     0.80,
		MaxTTFTPenaltyMs:      500,
		TTFTSource:            TTFTSourcePrefillThroughput,
		PeakPrefillThroughput: 1000,
		TTFTEstimate:          TTFTEstimateFull,
		MaxColdKVCacheUsage:   0.85,
	}

	outageEndpoints := func() []fwksched.Endpoint {
		return []fwksched.Endpoint{
			makeQueuedEndpoint("a", 90, attrconcurrency.InFlightLoad{Tokens: 100, CompletionsPerSecond: 2}, 60, 0.96),
			makeQueuedEndpoint("b", 10, attrconcurrency.InFlightLoad{Tokens: 100, CompletionsPerSecond: 2}, 55, 0.94),
			makeQueuedEndpoint("c", 10, attrconcurrency.InFlightLoad{Tokens: 100, CompletionsPerSecond: 2}, 40, 0.98),
		}
	}

	for _, tc := range []struct {
		name      string
		config    Config
		endpoints []fwksched.Endpoint
		want      []string
	}{
		{
			name:      "all_cold_congested_keeps_sticky",
			config:    fullCfg,
			endpoints: outageEndpoints(),
			want:      []string{"a"},
		},
		{
			name:      "disabled_when_zero_allows_override",
			config:    disabledCfg,
			endpoints: outageEndpoints(),
			want:      []string{"a", "b", "c"},
		},
		{
			name:   "exact_threshold_excluded",
			config: tightCfg,
			endpoints: []fwksched.Endpoint{
				makeEndpointWithKV("a", 90, -1, 1000, 0, 0.96),
				makeEndpointWithKV("b", 10, -1, 50, 0, 0.85),
			},
			want: []string{"a"},
		},
		{
			name:   "below_threshold_allows_override",
			config: tightCfg,
			endpoints: []fwksched.Endpoint{
				makeEndpointWithKV("a", 90, -1, 1000, 0, 0.96),
				makeEndpointWithKV("b", 10, -1, 50, 0, 0.84),
			},
			want: []string{"a", "b"},
		},
		{
			name:   "mixed_cold_targets_excludes_congested",
			config: fullCfg,
			endpoints: []fwksched.Endpoint{
				makeQueuedEndpoint("a", 90, attrconcurrency.InFlightLoad{Tokens: 100, CompletionsPerSecond: 2}, 60, 0.98),
				makeQueuedEndpoint("b", 10, attrconcurrency.InFlightLoad{Tokens: 0, CompletionsPerSecond: 2}, 0, 0.92),
				makeQueuedEndpoint("c", 10, attrconcurrency.InFlightLoad{Tokens: 200, CompletionsPerSecond: 2}, 0, 0.30),
			},
			want: []string{"a", "c"},
		},
		{
			name:   "mixed_first_cold_eligible_second_congested",
			config: tightCfg,
			endpoints: []fwksched.Endpoint{
				makeEndpointWithKV("a", 90, -1, 1000, 0, 0.96),
				makeEndpointWithKV("b", 10, -1, 50, 0, 0.30),
				makeEndpointWithKV("c", 10, -1, 50, 0, 0.90),
			},
			want: []string{"a", "b"},
		},
		{
			name:   "congested_fast_cold_cannot_override_slow_eligible_cold",
			config: tightCfg,
			endpoints: []fwksched.Endpoint{
				makeEndpointWithKV("a", 90, -1, 1000, 0, 0.96),
				makeEndpointWithKV("b", 10, -1, 0, 0, 0.90),
				makeEndpointWithKV("c", 10, -1, 800, 0, 0.30),
			},
			want: []string{"a"},
		},
		{
			name:   "nil_metrics_stays_eligible",
			config: tightCfg,
			endpoints: []fwksched.Endpoint{
				makeEndpointWithKV("a", 90, -1, 1000, 0, 0.96),
				makeEndpointNilMetrics("b", 10, 50, 0),
			},
			want: []string{"a", "b"},
		},
		{
			name:   "latency_predictor_source_honors_guard",
			config: predictorCfg,
			endpoints: []fwksched.Endpoint{
				makeEndpointWithKV("a", 90, 500, 0, -1, 0.96),
				makeEndpointWithKV("b", 10, 50, 0, -1, 0.90),
				makeEndpointWithKV("c", 10, 80, 0, -1, 0.40),
			},
			want: []string{"a", "c"},
		},
		{
			name:   "no_sticky_match_keeps_all_even_when_congested",
			config: fullCfg,
			endpoints: []fwksched.Endpoint{
				makeEndpointWithKV("a", 10, -1, 100, 0, 0.95),
				makeEndpointWithKV("b", 10, -1, 100, 0, 0.96),
			},
			want: []string{"a", "b"},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p := newTestPlugin(tc.config)
			got := p.Filter(context.Background(), nil, tc.endpoints)
			assert.Equal(t, tc.want, endpointNames(got))
		})
	}
}

// cappedEndpoint is an endpoint whose engine runs 8 requests and lets 10 wait. inFlight is the EPP's
// count, running and waiting are the last scrape.
func cappedEndpoint(name string, prefixMatch int, inFlight int64, running, waiting int, kvCacheUsage float64) fwksched.Endpoint {
	ep := makeQueuedEndpoint(name, prefixMatch, attrconcurrency.InFlightLoad{Requests: inFlight}, waiting, kvCacheUsage)
	ep.GetMetrics().RunningRequestsSize = running
	return withCapacity(ep, &attrenginecapacity.EngineCapacity{MaxNumSeqs: ptr.To(int64(8)), MaxQueuedRequests: ptr.To(int64(10))})
}

func withCapacity(ep fwksched.Endpoint, capacity *attrenginecapacity.EngineCapacity) fwksched.Endpoint {
	ep.Put(attrenginecapacity.EngineCapacityAttributeKey, capacity)
	return ep
}

func TestFilter_QueueCap(t *testing.T) {
	alwaysStick := DefaultConfig
	alwaysStick.MaxTTFTPenaltyMs = 0
	for _, tc := range []struct {
		name string
		// config is DefaultConfig when nil.
		config    *Config
		endpoints []fwksched.Endpoint
		want      []string
		outcome   string
	}{
		{
			// The filter leaves two of the ten places free.
			name: "last_place_that_the_filter_uses",
			endpoints: []fwksched.Endpoint{
				cappedEndpoint("warm", 100, 15, 8, 7, 0.1), cappedEndpoint("cold", 0, 0, 0, 0, 0.1),
			},
			want: []string{"warm"}, outcome: OutcomeSticky,
		},
		{
			// The scrape is older than the burst.
			name: "full_by_the_in_flight_requests",
			endpoints: []fwksched.Endpoint{
				cappedEndpoint("warm", 100, 16, 0, 0, 0.1), cappedEndpoint("cold-1", 0, 0, 0, 0, 0.1), cappedEndpoint("cold-2", 0, 3, 3, 0, 0.1),
			},
			want: []string{"cold-1", "cold-2"}, outcome: outcomeQueueCapOverride,
		},
		{
			// Another replica sent the requests.
			name: "full_by_the_scraped_queue",
			endpoints: []fwksched.Endpoint{
				cappedEndpoint("warm", 100, 0, 8, 8, 0.1), cappedEndpoint("cold", 0, 0, 0, 0, 0.1),
			},
			want: []string{"cold"}, outcome: outcomeQueueCapOverride,
		},
		{
			// Requests wait although slots are free, so new ones wait too.
			name: "full_with_free_slots",
			endpoints: []fwksched.Endpoint{
				cappedEndpoint("warm", 100, 10, 2, 1, 0.98), cappedEndpoint("cold", 0, 0, 0, 0, 0.1),
			},
			want: []string{"cold"}, outcome: outcomeQueueCapOverride,
		},
		{
			name: "one_warm_endpoint_has_room",
			endpoints: []fwksched.Endpoint{
				cappedEndpoint("warm-full", 100, 18, 8, 10, 0.1), cappedEndpoint("warm", 100, 9, 8, 1, 0.1), cappedEndpoint("cold", 0, 0, 0, 0, 0.1),
			},
			want: []string{"warm"}, outcome: OutcomeSticky,
		},
		{
			name: "full_and_congested_cold_endpoints_are_no_targets",
			endpoints: []fwksched.Endpoint{
				cappedEndpoint("warm", 100, 18, 8, 10, 0.1), cappedEndpoint("cold-full", 0, 18, 8, 10, 0.1),
				cappedEndpoint("cold-kv", 0, 0, 0, 0, 0.85), cappedEndpoint("cold", 0, 0, 0, 0, 0.84),
			},
			want: []string{"cold"}, outcome: outcomeQueueCapOverride,
		},
		{
			name: "no_cold_target_keeps_the_warm_endpoint",
			endpoints: []fwksched.Endpoint{
				cappedEndpoint("warm", 100, 18, 8, 10, 0.1), cappedEndpoint("cold-full", 0, 18, 8, 10, 0.1), cappedEndpoint("cold-kv", 0, 0, 0, 0, 0.85),
			},
			want: []string{"warm"}, outcome: outcomeColdTargetGuard,
		},
		{
			name: "all_endpoints_warm_and_full",
			endpoints: []fwksched.Endpoint{
				cappedEndpoint("warm-1", 100, 18, 8, 10, 0.1), cappedEndpoint("warm-2", 100, 18, 8, 10, 0.1),
			},
			want: []string{"warm-1", "warm-2"}, outcome: outcomeColdTargetGuard,
		},
		{
			name: "unknown_cap",
			endpoints: []fwksched.Endpoint{
				makeQueuedEndpoint("warm", 100, attrconcurrency.InFlightLoad{Requests: 18}, 10, 0.1),
				withCapacity(makeQueuedEndpoint("warm-seqs", 100, attrconcurrency.InFlightLoad{Requests: 18}, 10, 0.1),
					&attrenginecapacity.EngineCapacity{MaxNumSeqs: ptr.To(int64(8))}),
				withCapacity(makeQueuedEndpoint("warm-nil", 100, attrconcurrency.InFlightLoad{Requests: 18}, 10, 0.1), nil),
				cappedEndpoint("cold", 0, 0, 0, 0, 0.1),
			},
			want: []string{"warm", "warm-seqs", "warm-nil"}, outcome: OutcomeSticky,
		},
		{
			// A queue with three places keeps one free, a queue with one place uses it.
			name: "short_queues",
			endpoints: []fwksched.Endpoint{
				withCapacity(cappedEndpoint("warm-three-full", 100, 10, 8, 0, 0.1), &attrenginecapacity.EngineCapacity{MaxNumSeqs: ptr.To(int64(8)), MaxQueuedRequests: ptr.To(int64(3))}),
				withCapacity(cappedEndpoint("warm-three", 100, 9, 8, 0, 0.1), &attrenginecapacity.EngineCapacity{MaxNumSeqs: ptr.To(int64(8)), MaxQueuedRequests: ptr.To(int64(3))}),
				withCapacity(cappedEndpoint("warm-one-full", 100, 9, 8, 0, 0.1), &attrenginecapacity.EngineCapacity{MaxNumSeqs: ptr.To(int64(8)), MaxQueuedRequests: ptr.To(int64(1))}),
				withCapacity(cappedEndpoint("warm-one", 100, 8, 8, 0, 0.1), &attrenginecapacity.EngineCapacity{MaxNumSeqs: ptr.To(int64(8)), MaxQueuedRequests: ptr.To(int64(1))}),
				cappedEndpoint("cold", 0, 0, 0, 0, 0.1),
			},
			want: []string{"warm-three", "warm-one"}, outcome: OutcomeSticky,
		},
		{
			// The scraped running requests stand in for the slots.
			name: "unknown_slots",
			endpoints: []fwksched.Endpoint{
				withCapacity(cappedEndpoint("warm-full", 100, 16, 8, 0, 0.1), &attrenginecapacity.EngineCapacity{MaxQueuedRequests: ptr.To(int64(10))}),
				withCapacity(cappedEndpoint("warm", 100, 15, 8, 0, 0.1), &attrenginecapacity.EngineCapacity{MaxQueuedRequests: ptr.To(int64(10))}),
				cappedEndpoint("cold", 0, 0, 0, 0, 0.1),
			},
			want: []string{"warm"}, outcome: OutcomeSticky,
		},
		{
			// The scrape alone shows that every slot of the second endpoint is taken.
			name: "engine_without_a_queue",
			endpoints: []fwksched.Endpoint{
				withCapacity(cappedEndpoint("warm-full", 100, 8, 8, 0, 0.1), &attrenginecapacity.EngineCapacity{MaxNumSeqs: ptr.To(int64(8)), MaxQueuedRequests: ptr.To(int64(0))}),
				withCapacity(cappedEndpoint("warm-full-scraped", 100, 0, 8, 0, 0.1), &attrenginecapacity.EngineCapacity{MaxNumSeqs: ptr.To(int64(8)), MaxQueuedRequests: ptr.To(int64(0))}),
				withCapacity(cappedEndpoint("warm", 100, 7, 7, 0, 0.1), &attrenginecapacity.EngineCapacity{MaxNumSeqs: ptr.To(int64(8)), MaxQueuedRequests: ptr.To(int64(0))}),
				cappedEndpoint("cold", 0, 0, 0, 0, 0.1),
			},
			want: []string{"warm"}, outcome: OutcomeSticky,
		},
		{
			name:   "without_the_ttft_gate",
			config: &alwaysStick,
			endpoints: []fwksched.Endpoint{
				cappedEndpoint("warm", 100, 18, 8, 10, 0.1), cappedEndpoint("cold", 0, 0, 0, 0, 0.1),
			},
			want: []string{"cold"}, outcome: outcomeQueueCapOverride,
		},
		{
			// 7 queued requests at one completion in 30 s are above maxTTFTPenaltyMs.
			name: "the_ttft_gate_does_not_bring_a_full_endpoint_back",
			config: &Config{AffinityThreshold: 0.80, MaxTTFTPenaltyMs: 5000, TTFTSource: TTFTSourcePrefillThroughput,
				PeakPrefillThroughput: 15928, TTFTEstimate: TTFTEstimateFull, MaxNumSeqs: 8},
			endpoints: []fwksched.Endpoint{
				cappedEndpoint("warm-full", 100, 18, 8, 10, 0.1), cappedEndpoint("warm", 100, 15, 8, 7, 0.1), cappedEndpoint("cold", 0, 0, 0, 0, 0.1),
			},
			want: []string{"warm", "cold"}, outcome: OutcomeLoadOverride,
		},
		{
			// The cold endpoint has no in-flight load, so the TTFT gate cannot compare.
			name: "a_missing_ttft_signal_does_not_bring_a_full_endpoint_back",
			endpoints: []fwksched.Endpoint{
				cappedEndpoint("warm-full", 100, 18, 8, 10, 0.1), cappedEndpoint("warm", 100, 9, 8, 1, 0.1), makeEndpoint("cold", 0, -1, -1, -1),
			},
			want: []string{"warm", "cold"}, outcome: outcomeMissingSignal,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			config := DefaultConfig
			if tc.config != nil {
				config = *tc.config
			}
			request := &fwksched.InferenceRequest{RequestID: "req"}

			got := newTestPlugin(config).Filter(t.Context(), request, tc.endpoints)

			assert.Equal(t, tc.want, endpointNames(got))
			assert.Equal(t, tc.outcome, Decision(request, "test"))
		})
	}
}

// An empty ttftSource is rejected rather than silently defaulted: the default is
// supplied by DefaultConfig, so an explicit empty value is a configuration error.
// TestFilter_QueueCapOfNamedExtractor reads the cap of an extractor with a name of its own.
func TestFilter_QueueCapOfNamedExtractor(t *testing.T) {
	key := attrenginecapacity.EngineCapacityAttributeKey.WithNonEmptyProducerName("capacity")
	warm, cold := cappedEndpoint("warm-full", 100, 18, 8, 0, 0.1), cappedEndpoint("cold", 0, 0, 0, 0, 0.1)
	for _, ep := range []fwksched.Endpoint{warm, cold} {
		withCapacity(ep, &attrenginecapacity.EngineCapacity{})
		ep.Put(key, &attrenginecapacity.EngineCapacity{MaxNumSeqs: ptr.To(int64(8)), MaxQueuedRequests: ptr.To(int64(10))})
	}
	for name, want := range map[string]string{"": "warm-full", "capacity": "cold"} {
		raw := fmt.Sprintf(`{"engineCapacityExtractorName": %q}`, name)
		p, err := Factory("affinity", fwkplugin.StrictDecoder([]byte(raw)), nil)
		require.NoError(t, err)
		kept := p.(*Plugin).Filter(t.Context(), nil, []fwksched.Endpoint{warm, cold})
		require.Len(t, kept, 1, "extractor %q", name)
		require.Equal(t, want, kept[0].GetMetadata().ID.Name, "extractor %q", name)
	}
	p, err := Factory("affinity", fwkplugin.StrictDecoder([]byte(`{"engineCapacityExtractorName": "capacity"}`)), nil)
	require.NoError(t, err)
	require.Contains(t, p.(*Plugin).Consumes().Optional, key)
}

func TestFactory_EmptyTTFTSourceRejected(t *testing.T) {
	_, err := Factory("test", fwkplugin.StrictDecoder([]byte(`{"ttftSource": ""}`)), nil)
	assert.Error(t, err)
	assert.Contains(t, err.Error(), "ttftSource must be")
}

// peakPrefillThroughput=0 is valid as long as the throughput source is unused:
// either the gate is disabled (maxTTFTPenaltyMs=0) or the latency predictor
// supplies TTFT.
func TestFactory_ZeroPeakPrefillThroughputAllowedWhenUnused(t *testing.T) {
	_, err := Factory("test", fwkplugin.StrictDecoder([]byte(`{"maxTTFTPenaltyMs": 0, "ttftSource": "prefillThroughput", "peakPrefillThroughput": 0}`)), nil)
	assert.NoError(t, err, "throughput source unused when the gate is disabled")

	_, err = Factory("test", fwkplugin.StrictDecoder([]byte(`{"ttftSource": "latencyPredictor", "peakPrefillThroughput": 0}`)), nil)
	assert.NoError(t, err, "throughput source unused when the latency predictor supplies TTFT")
}

// The default TTFT source is prefillThroughput, so an unset ttftSource selects
// the throughput estimate: it consumes InFlightLoad and requires a non-zero
// peakPrefillThroughput when the gate is enabled.
func TestFactory_DefaultsToPrefillThroughput(t *testing.T) {
	assert.Equal(t, TTFTSourcePrefillThroughput, DefaultConfig.TTFTSource)

	plugin, err := Factory("test", fwkplugin.StrictDecoder(nil), nil)
	assert.NoError(t, err)
	p := plugin.(*Plugin)
	assert.Equal(t, TTFTSourcePrefillThroughput, p.config.TTFTSource)

	_, err = Factory("test", fwkplugin.StrictDecoder([]byte(`{"peakPrefillThroughput": 0}`)), nil)
	assert.Error(t, err, "default throughput source needs a non-zero peakPrefillThroughput")
	assert.Contains(t, err.Error(), "peakPrefillThroughput must be > 0")
}

// The default TTFT estimate is full, so an unset ttftEstimate consumes
// UncachedRequestTokens and DeferredQueueSizeDataKey; setting backlog opts out.
func TestFactory_DefaultsToFullEstimate(t *testing.T) {
	assert.Equal(t, TTFTEstimateFull, DefaultConfig.TTFTEstimate)

	plugin, err := Factory("test", fwkplugin.StrictDecoder(nil), nil)
	assert.NoError(t, err)
	p := plugin.(*Plugin)
	assert.Equal(t, TTFTEstimateFull, p.config.TTFTEstimate)
	consumed := p.Consumes()
	assert.Contains(t, consumed.Required, p.inFlightLoadDataKey)
	assert.Contains(t, consumed.Required, p.uncachedRequestDataKey)
	assert.Contains(t, consumed.Optional, attrmetrics.DeferredQueueSizeDataKey)

	plugin, err = Factory("test", fwkplugin.StrictDecoder([]byte(`{"ttftEstimate": "backlog"}`)), nil)
	assert.NoError(t, err)
	p = plugin.(*Plugin)
	assert.Equal(t, TTFTEstimateBackLog, p.config.TTFTEstimate)
	consumed = p.Consumes()
	assert.Contains(t, consumed.Required, p.inFlightLoadDataKey)
	assert.NotContains(t, consumed.Required, p.uncachedRequestDataKey)
	assert.NotContains(t, consumed.Optional, attrmetrics.DeferredQueueSizeDataKey)

	_, err = Factory("test", fwkplugin.StrictDecoder([]byte(`{"ttftEstimate": ""}`)), nil)
	assert.Error(t, err)
	assert.Contains(t, err.Error(), "ttftEstimate must be")
}

func TestFactory_DefaultMaxTTFTPenaltyMs(t *testing.T) {
	assert.Equal(t, float64(5000), DefaultConfig.MaxTTFTPenaltyMs)

	plugin, err := Factory("test", fwkplugin.StrictDecoder(nil), nil)
	if assert.NoError(t, err) {
		assert.Equal(t, float64(5000), plugin.(*Plugin).config.MaxTTFTPenaltyMs)
	}

	plugin, err = Factory("test", fwkplugin.StrictDecoder([]byte("{}")), nil)
	if assert.NoError(t, err) {
		p := plugin.(*Plugin)
		assert.Equal(t, float64(5000), p.config.MaxTTFTPenaltyMs)
		consumed := p.Consumes()
		assert.Contains(t, consumed.Required, p.inFlightLoadDataKey)
		assert.Contains(t, consumed.Required, p.uncachedRequestDataKey)
		assert.Contains(t, consumed.Optional, attrmetrics.DeferredQueueSizeDataKey)
	}

	plugin, err = Factory("test", fwkplugin.StrictDecoder([]byte(`{"maxTTFTPenaltyMs": 0}`)), nil)
	if assert.NoError(t, err) {
		p := plugin.(*Plugin)
		assert.Zero(t, p.config.MaxTTFTPenaltyMs)
		consumed := p.Consumes()
		assert.NotContains(t, consumed.Required, p.inFlightLoadDataKey)
		assert.NotContains(t, consumed.Required, p.uncachedRequestDataKey)
		assert.NotContains(t, consumed.Optional, attrmetrics.DeferredQueueSizeDataKey)
	}

	_, err = Factory("test", fwkplugin.StrictDecoder([]byte(`{"maxTTFTPenaltyMs": -1}`)), nil)
	assert.Error(t, err)
	assert.Contains(t, err.Error(), "maxTTFTPenaltyMs must be >= 0")
}

func TestFilter_DefaultMaxTTFTPenaltyMs(t *testing.T) {
	for _, tc := range []struct {
		name         string
		params       string
		stickyTokens int64
		want         []string
	}{
		{
			name:         "default_breaks_stickiness_above_5000ms",
			params:       `{"peakPrefillThroughput": 1000}`,
			stickyTokens: 6500,
			want:         []string{"a", "b"},
		},
		{
			name:         "default_keeps_stickiness_at_exact_5000ms",
			params:       `{"peakPrefillThroughput": 1000}`,
			stickyTokens: 5500,
			want:         []string{"a"},
		},
		{
			name:         "default_keeps_stickiness_within_5000ms",
			params:       `{"peakPrefillThroughput": 1000}`,
			stickyTokens: 5000,
			want:         []string{"a"},
		},
		{
			name:         "explicit_zero_disables_gate",
			params:       `{"peakPrefillThroughput": 1000, "maxTTFTPenaltyMs": 0}`,
			stickyTokens: 6500,
			want:         []string{"a"},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			plugin, err := Factory("test", fwkplugin.StrictDecoder([]byte(tc.params)), nil)
			if !assert.NoError(t, err) {
				return
			}
			endpoints := []fwksched.Endpoint{
				makeEndpoint("a", 90, -1, tc.stickyTokens, 0),
				makeEndpoint("b", 10, -1, 0, 500),
			}
			got := plugin.(*Plugin).Filter(t.Context(), nil, endpoints)
			assert.Equal(t, tc.want, endpointNames(got))
		})
	}
}
