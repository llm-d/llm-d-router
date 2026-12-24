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
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"k8s.io/apimachinery/pkg/types"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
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
		estimatedTTFTDataKey:         attrconcurrency.EstimatedTTFTDataKey.WithNonEmptyProducerName(config.InFlightLoadProducerName),
		outcomeDataKey:               fwkplugin.NewDataKey("affinity-outcome", PluginType).WithNonEmptyProducerName("test"),
		p2pDecisionDataKey:           attrprefix.P2PSourceDecisionDataKey.WithNonEmptyProducerName(config.P2PSourceProducerName),
		uncachedRequestDataKey:       attrconcurrency.UncachedRequestTokensDataKey.WithNonEmptyProducerName(config.InFlightLoadProducerName),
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

// An empty ttftSource is rejected rather than silently defaulted: the default is
// supplied by DefaultConfig, so an explicit empty value is a configuration error.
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

func TestFilter_RelativePenaltyPreservesAffinityUnderSymmetricSaturation(t *testing.T) {
	p := newTestPlugin(Config{
		AffinityThreshold:      0.80,
		MaxTTFTPenaltyMs:       50,
		MaxTTFTRelativePenalty: 0.50,
		TTFTSource:             TTFTSourceLatencyPredictor,
	})

	// Symmetric saturation (2906 ms sticky vs 2853 ms non-sticky):
	// penalty = 53 ms > 50 ms absolute, but below 0.50 * 2853 = 1426.5 ms -> stays sticky.
	symResult := p.Filter(context.Background(), nil, []fwksched.Endpoint{
		makeEndpoint("sticky", 95, 2906, 0, 0),
		makeEndpoint("cold", 0, 2853, 0, 0),
	})
	assert.Len(t, symResult, 1, "symmetric saturation should preserve prefix-cache affinity")
	assert.Equal(t, "sticky", symResult[0].GetMetadata().ID.Name)

	// Genuine overload even under saturation (4500 ms vs 2853 ms: penalty 1647 > 1426.5 ms) -> breaks.
	overloadResult := p.Filter(context.Background(), nil, []fwksched.Endpoint{
		makeEndpoint("sticky", 95, 4500, 0, 0),
		makeEndpoint("cold", 0, 2853, 0, 0),
	})
	assert.Len(t, overloadResult, 2, "genuine overload (> 1.5x slower) should still spill")

	// Free sibling (1000 ms sticky vs 40 ms non-sticky): max(50, 0.50*40=20) = 50 ms,
	// penalty = 960 ms > 50 ms -> breaks immediately.
	freeSiblingResult := p.Filter(context.Background(), nil, []fwksched.Endpoint{
		makeEndpoint("sticky", 95, 1000, 0, 0),
		makeEndpoint("idle", 0, 40, 0, 0),
	})
	assert.Len(t, freeSiblingResult, 2, "free sibling must break stickiness at the 50 ms floor")
}

func TestFactory_MaxTTFTRelativePenaltyValidation(t *testing.T) {
	plugin, err := Factory("test", fwkplugin.StrictDecoder([]byte(`{"ttftSource": "latencyPredictor", "maxTTFTPenaltyMs": 50, "maxTTFTRelativePenalty": 0.5}`)), nil)
	assert.NoError(t, err)
	assert.Equal(t, 0.5, plugin.(*Plugin).config.MaxTTFTRelativePenalty)

	_, err = Factory("test", fwkplugin.StrictDecoder([]byte(`{"ttftSource": "latencyPredictor", "maxTTFTRelativePenalty": -0.1}`)), nil)
	assert.Error(t, err)
	assert.Contains(t, err.Error(), "maxTTFTRelativePenalty must be finite and >= 0")

	// Relative-only gate (maxTTFTPenaltyMs=0, maxTTFTRelativePenalty>0) still requires signal deps.
	relOnly, err := Factory("test", fwkplugin.StrictDecoder([]byte(`{"ttftSource": "latencyPredictor", "maxTTFTPenaltyMs": 0, "maxTTFTRelativePenalty": 0.5}`)), nil)
	assert.NoError(t, err)
	deps := relOnly.(*Plugin).Consumes()
	assert.Contains(t, deps.Required, attrlatency.LatencyPredictionInfoDataKey)
}

func TestFilter_AffinityMarginDemotesLowerHitSiblingsToLoadGate(t *testing.T) {
	p := newTestPlugin(Config{
		AffinityThreshold:      0.80,
		AffinityMargin:         0.05,
		MaxTTFTPenaltyMs:       10,
		MaxTTFTRelativePenalty: 0.75,
		TTFTSource:             TTFTSourceLatencyPredictor,
	})

	// Full-history pod (99% hit, 120 ms) vs system-only sibling (83% hit, 110 ms):
	// effectiveThreshold = max(0.80, 0.99 - 0.05) = 0.94, so 83% is demoted to
	// non-sticky and evaluated by the load gate (10 ms penalty <= 82.5 ms -> stays on 99%).
	marginStickyResult := p.Filter(context.Background(), nil, []fwksched.Endpoint{
		makeEndpoint("full", 99, 120, 0, 0),
		makeEndpoint("sys-only", 83, 110, 0, 0),
	})
	assert.Len(t, marginStickyResult, 1, "lower-hit partial sibling should not enter sticky set silently")
	assert.Equal(t, "full", marginStickyResult[0].GetMetadata().ID.Name)

	// Endpoints within affinityMargin of maxScore (99% and 96% >= 94%) both remain sticky.
	tiedTopResult := p.Filter(context.Background(), nil, []fwksched.Endpoint{
		makeEndpoint("full-a", 99, 100, 0, 0),
		makeEndpoint("full-b", 96, 95, 0, 0),
		makeEndpoint("sys-only", 83, 90, 0, 0),
	})
	assert.Len(t, tiedTopResult, 2, "endpoints within affinityMargin of maxScore remain sticky")
	assert.Equal(t, "full-a", tiedTopResult[0].GetMetadata().ID.Name)
	assert.Equal(t, "full-b", tiedTopResult[1].GetMetadata().ID.Name)

	// When maxScore is 0.83, effectiveThreshold remains AffinityThreshold (0.80).
	partialOnlyResult := p.Filter(context.Background(), nil, []fwksched.Endpoint{
		makeEndpoint("sys-a", 83, 100, 0, 0),
		makeEndpoint("cold", 0, 95, 0, 0),
	})
	assert.Len(t, partialOnlyResult, 1, "when maxScore is 0.83, effectiveThreshold stays 0.80")
	assert.Equal(t, "sys-a", partialOnlyResult[0].GetMetadata().ID.Name)

	// Short prompt (~20 ms idle TTFT): maxPenalty = max(10, 0.75*20) = 15 ms,
	// breaking single-pod pinning at 45 ms sticky TTFT.
	shortPromptResult := p.Filter(context.Background(), nil, []fwksched.Endpoint{
		makeEndpoint("pinned", 95, 45, 0, 0),
		makeEndpoint("idle", 0, 20, 0, 0),
	})
	assert.Len(t, shortPromptResult, 2, "10 ms floor / 0.75 relative gate should unpin queued short prompts")
}

func TestFactory_AffinityMarginValidation(t *testing.T) {
	plugin, err := Factory("test", fwkplugin.StrictDecoder([]byte(`{"ttftSource": "latencyPredictor", "affinityMargin": 0.05}`)), nil)
	assert.NoError(t, err)
	assert.Equal(t, 0.05, plugin.(*Plugin).config.AffinityMargin)

	for _, tc := range []struct {
		name string
		raw  string
	}{
		{name: "below zero", raw: `{"ttftSource": "latencyPredictor", "affinityMargin": -0.01}`},
		{name: "above one", raw: `{"ttftSource": "latencyPredictor", "affinityMargin": 1.1}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := Factory("test", fwkplugin.StrictDecoder([]byte(tc.raw)), nil)
			assert.Error(t, err)
			assert.Contains(t, err.Error(), "affinityMargin must be in [0, 1]")
		})
	}
}

func makeEstimatedEndpoint(name string, prefixMatch int, ttftMs, ownMs float64, decoding int) fwksched.Endpoint {
	meta := &fwkdl.EndpointMetadata{
		ID: types.NamespacedName{Name: name, Namespace: "default"},
	}
	ep := fwksched.NewEndpoint(meta, &fwkdl.Metrics{}, fwkdl.NewAttributes())
	if prefixMatch >= 0 {
		ep.Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(prefixMatch, 100, 16))
	}
	if ttftMs >= 0 {
		ep.Put(attrconcurrency.EstimatedTTFTDataKey, &attrconcurrency.EstimatedTTFT{
			Seconds:    ttftMs / 1000,
			OwnSeconds: ownMs / 1000,
			Decoding:   decoding,
		})
	}
	return ep
}

func makeEstimatedEndpointWithKV(name string, prefixMatch int, ttftMs, ownMs float64, decoding int, kv float64) fwksched.Endpoint {
	ep := makeEstimatedEndpoint(name, prefixMatch, ttftMs, ownMs, decoding)
	ep.GetMetrics().KVCacheUsagePercent = kv
	return ep
}

func TestFilter_PairwiseCacheSavingsAndDecodeExternality(t *testing.T) {
	p := newTestPlugin(Config{
		AffinityThreshold:         0.80,
		AffinityMargin:            0.05,
		MaxTTFTPenaltyMs:          0,
		MaxTTFTRelativePenalty:    0.75,
		CacheSavingsPenaltyFactor: 0.5,
		DecodeExternalityFactor:   0.75,
		TTFTSource:                TTFTSourceEstimatedTTFT,
	})

	// 1. Tiny shared prefix (lmb-short-input): deltaTau = 0.6 ms, B_n = 0, idle
	// sibling has wait = 0 -> threshold = max(0, 0.75*0, 0.5*0.6) = 0.3 ms.
	// Queued sticky pod (25 ms) breaks immediately to idle sibling (16 ms).
	shortRes := p.Filter(context.Background(), nil, []fwksched.Endpoint{
		makeEstimatedEndpoint("sticky", 95, 25.0, 15.4, 0),
		makeEstimatedEndpoint("idle", 0, 16.0, 16.0, 0),
	})
	assert.Len(t, shortRes, 2, "tiny prefix savings with idle sibling should spread immediately")

	// 2. Pairwise non-sticky filtering (h100 b2b-38):
	// sticky is slot-full (160 ms, own 18 ms);
	// sys-only has deltaTau = 4 ms, B_n = 15 -> cache threshold = (0.5 + 0.75*15)*4 = 47 ms,
	//   wait = 58 ms -> rel = 43.5 ms, penalty = 80 ms > 47 ms -> PASSES;
	// cold has deltaTau = 23 ms, B_n = 15 -> cache threshold = (0.5 + 0.75*15)*23 = 270.25 ms,
	//   penalty = 85 ms <= 270.25 ms -> BLOCKED (must not leak despite 75 ms < 80 ms!).
	pairwiseRes := p.Filter(context.Background(), nil, []fwksched.Endpoint{
		makeEstimatedEndpoint("sticky", 99, 160.0, 18.0, 16),
		makeEstimatedEndpoint("sys-only", 83, 80.0, 22.0, 15),
		makeEstimatedEndpoint("cold", 0, 75.0, 41.0, 15),
	})
	assert.Len(t, pairwiseRes, 2, "cold pod failing pairwise threshold must not leak when sys-only passes")
	assert.Equal(t, "sticky", pairwiseRes[0].GetMetadata().ID.Name)
	assert.Equal(t, "sys-only", pairwiseRes[1].GetMetadata().ID.Name)

	// 3. Deep symmetric queue (h100 b2b-40 / L4 b2b-7.5): wait = 2000 ms ->
	// rel * wait = 1500 ms blocks noise spills (penalty = 459 ms <= 1500 ms).
	deepRes := p.Filter(context.Background(), nil, []fwksched.Endpoint{
		makeEstimatedEndpoint("sticky", 99, 2500.0, 18.0, 16),
		makeEstimatedEndpoint("sys-only", 83, 2022.0, 22.0, 16),
		makeEstimatedEndpoint("cold", 0, 2041.0, 41.0, 16),
	})
	assert.Len(t, deepRes, 1, "wait-relative threshold should preserve affinity under deep symmetric queueing")
	assert.Equal(t, "sticky", deepRes[0].GetMetadata().ID.Name)

	// 4. Genuine 2+-slot backup (sticky = 400 ms, cold = 41 ms idle, B_n = 15):
	// penalty = 359 ms > max(0, 0, 270.25) -> breaks to cold sibling.
	severeRes := p.Filter(context.Background(), nil, []fwksched.Endpoint{
		makeEstimatedEndpoint("sticky", 99, 400.0, 18.0, 16),
		makeEstimatedEndpoint("cold", 0, 41.0, 41.0, 15),
	})
	assert.Len(t, severeRes, 2, "severe backup exceeding decode-externality cost should still spill")

	// 5. Missing signal returns all endpoints.
	missingRes := p.Filter(context.Background(), nil, []fwksched.Endpoint{
		makeEstimatedEndpoint("sticky", 99, -1, 0, 0),
		makeEstimatedEndpoint("cold", 0, 41.0, 41.0, 0),
	})
	assert.Len(t, missingRes, 2)

	// 6. MaxColdKVCacheUsage excludes congested cold targets under estimatedTTFT
	// (even with PeakPrefillThroughput=0) and keeps sticky when none remain.
	guardedCfg := p.config
	guardedCfg.MaxColdKVCacheUsage = 0.85
	guardedCfg.PeakPrefillThroughput = 0
	guarded := newTestPlugin(guardedCfg)

	mixedKVRes := guarded.Filter(context.Background(), nil, []fwksched.Endpoint{
		makeEstimatedEndpointWithKV("sticky", 99, 400.0, 18.0, 16, 0.5),
		makeEstimatedEndpointWithKV("congested", 0, 20.0, 20.0, 0, 0.90),
		makeEstimatedEndpointWithKV("eligible", 0, 41.0, 41.0, 15, 0.50),
	})
	assert.Equal(t, []string{"sticky", "eligible"}, endpointNames(mixedKVRes))

	allCongestedRes := guarded.Filter(context.Background(), nil, []fwksched.Endpoint{
		makeEstimatedEndpointWithKV("sticky", 99, 400.0, 18.0, 16, 0.5),
		makeEstimatedEndpointWithKV("congested", 0, 41.0, 41.0, 15, 0.90),
	})
	assert.Equal(t, []string{"sticky"}, endpointNames(allCongestedRes))

	// 7. Non-finite (NaN / Inf) EstimatedTTFT values are treated as missing signal:
	// unguarded skips the gate (returns all endpoints); guarded stays sticky.
	nanSecRes := p.Filter(context.Background(), nil, []fwksched.Endpoint{
		makeEstimatedEndpoint("sticky", 99, 400.0, 18.0, 16),
		makeEstimatedEndpoint("nan-sec", 0, math.NaN(), 41.0, 0),
	})
	assert.Equal(t, []string{"sticky", "nan-sec"}, endpointNames(nanSecRes))

	nanOwnRes := p.Filter(context.Background(), nil, []fwksched.Endpoint{
		makeEstimatedEndpoint("sticky", 99, 400.0, 18.0, 16),
		makeEstimatedEndpoint("nan-own", 0, 41.0, math.NaN(), 0),
	})
	assert.Equal(t, []string{"sticky", "nan-own"}, endpointNames(nanOwnRes))

	infGuardedRes := guarded.Filter(context.Background(), nil, []fwksched.Endpoint{
		makeEstimatedEndpointWithKV("sticky", 99, 400.0, 18.0, 16, 0.5),
		makeEstimatedEndpointWithKV("inf-cold", 0, math.Inf(1), 41.0, 0, 0.90),
	})
	assert.Equal(t, []string{"sticky"}, endpointNames(infGuardedRes))
}

func TestFactory_EstimatedTTFTAndCacheCostValidation(t *testing.T) {
	plugin, err := Factory("test", fwkplugin.StrictDecoder([]byte(`{
		"ttftSource": "estimatedTTFT",
		"maxTTFTPenaltyMs": 0,
		"maxTTFTRelativePenalty": 0.75,
		"cacheSavingsPenaltyFactor": 0.5,
		"decodeExternalityFactor": 0.75,
		"peakPrefillThroughput": 0
	}`)), nil)
	assert.NoError(t, err)
	p := plugin.(*Plugin)
	assert.Equal(t, TTFTSourceEstimatedTTFT, p.config.TTFTSource)
	deps := p.Consumes()
	assert.Contains(t, deps.Required, p.estimatedTTFTDataKey)
	assert.NotContains(t, deps.Required, p.inFlightLoadDataKey)

	// latencyPredictor + cache-cost factors + P2P pairing preserves both Optional keys.
	paired, err := Factory("paired", fwkplugin.StrictDecoder([]byte(`{
		"ttftSource": "latencyPredictor",
		"cacheSavingsPenaltyFactor": 0.5,
		"p2pSourceProducerName": "p2p"
	}`)), nil)
	assert.NoError(t, err)
	pairedDeps := paired.(*pairedPlugin).Consumes()
	assert.Contains(t, pairedDeps.Required, paired.(*pairedPlugin).latencyPredictionInfoDataKey)
	assert.Contains(t, pairedDeps.Optional, paired.(*pairedPlugin).estimatedTTFTDataKey)
	assert.Contains(t, pairedDeps.Optional, paired.(*pairedPlugin).p2pDecisionDataKey)

	_, err = Factory("bad-beta", fwkplugin.StrictDecoder([]byte(`{"ttftSource": "estimatedTTFT", "cacheSavingsPenaltyFactor": -0.1}`)), nil)
	assert.Error(t, err)
	assert.Contains(t, err.Error(), "cacheSavingsPenaltyFactor must be finite and >= 0")

	_, err = Factory("bad-alpha", fwkplugin.StrictDecoder([]byte(`{"ttftSource": "estimatedTTFT", "decodeExternalityFactor": -0.1}`)), nil)
	assert.Error(t, err)
	assert.Contains(t, err.Error(), "decodeExternalityFactor must be finite and >= 0")
}
