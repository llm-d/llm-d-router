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

package inflightload

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	promtestutil "github.com/prometheus/client_golang/prometheus/testutil"
	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
	"github.com/llm-d/llm-d-router/pkg/kvcache"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

// fakeClock is a settable clock for TTFT measurements.
type fakeClock struct{ t time.Time }

func (c *fakeClock) now() time.Time          { return c.t }
func (c *fakeClock) advance(d time.Duration) { c.t = c.t.Add(d) }
func newFakeClock() *fakeClock               { return &fakeClock{t: time.Unix(1_000_000, 0)} }
func ttftCfg(r float64) *TTFTPredictionMetricsConfig {
	return &TTFTPredictionMetricsConfig{PeakPrefillThroughput: r}
}

// newTTFTProducer builds a producer with a unique name (keeping test series
// isolated in the shared metric vectors) and optional TTFT prediction metrics.
func newTTFTProducer(t *testing.T, name string, addOutput bool, cfg *TTFTPredictionMetricsConfig) (*InFlightLoadProducer, *fakeClock) {
	t.Helper()
	raw, err := json.Marshal(Config{AddEstimatedOutputTokens: addOutput, TTFTPredictionMetrics: cfg})
	require.NoError(t, err)
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	p, err := InFlightLoadProducerFactory(name, json.NewDecoder(bytes.NewReader(raw)), testutils.NewTestHandle(ctx))
	require.NoError(t, err)
	producer := p.(*InFlightLoadProducer)
	clock := newFakeClock()
	producer.now = clock.now
	return producer, clock
}

// histogram reads one series of a histogram vector; ok is false when no samples
// have been recorded.
func histogram(t *testing.T, vec *prometheus.HistogramVec, labels ...string) (count uint64, sum float64, ok bool) {
	t.Helper()
	observer, err := vec.GetMetricWithLabelValues(labels...)
	require.NoError(t, err)
	m := &dto.Metric{}
	require.NoError(t, observer.(prometheus.Metric).Write(m))
	h := m.GetHistogram()
	return h.GetSampleCount(), h.GetSampleSum(), h.GetSampleCount() > 0
}

// dispatch runs PreRequest for a request of inputTokens prompt tokens to
// endpoint and attaches the scheduling result to the returned request.
func dispatch(t *testing.T, p *InFlightLoadProducer, id string, inputTokens int, endpoint fwksched.Endpoint) *fwksched.InferenceRequest {
	t.Helper()
	req := makeTokenRequest(id, inputTokens)
	res := &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults:     map[string]*fwksched.ProfileRunResult{"default": {TargetEndpoints: []fwksched.Endpoint{endpoint}}},
	}
	require.NoError(t, p.PreRequest(context.Background(), req, res))
	req.SchedulingResult = res
	return req
}

func readDispatch(p *InFlightLoadProducer, requestID string) (*ttftDispatch, error) {
	return fwkplugin.ReadPluginStateKey[*ttftDispatch](p.PluginState, requestID, ttftPredictionStateKey)
}

func TestTTFTPredictionMetricsConfigValidation(t *testing.T) {
	for _, tc := range []struct {
		name         string
		cfg          *TTFTPredictionMetricsConfig
		hasEstimator bool
		wantErr      bool
	}{
		{name: "unset", cfg: nil},
		{name: "positive", cfg: ttftCfg(27170)},
		{name: "zero without estimator", cfg: ttftCfg(0), wantErr: true},
		{name: "zero with estimator", cfg: ttftCfg(0), hasEstimator: true},
		{name: "negative", cfg: ttftCfg(-1), wantErr: true},
		{name: "negative with estimator", cfg: ttftCfg(-1), hasEstimator: true, wantErr: true},
		{name: "infinite", cfg: ttftCfg(math.Inf(1)), wantErr: true},
		{name: "nan", cfg: ttftCfg(math.NaN()), wantErr: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			err := tc.cfg.validate(tc.hasEstimator)
			if tc.wantErr {
				require.Error(t, err)
			} else {
				require.NoError(t, err)
			}
		})
	}

	t.Run("factory rejects zero without estimator", func(t *testing.T) {
		raw := []byte(`{"ttftPredictionMetrics": {"peakPrefillThroughput": 0}}`)
		_, err := InFlightLoadProducerFactory("bad", json.NewDecoder(bytes.NewReader(raw)), testutils.NewTestHandle(context.Background()))
		require.ErrorContains(t, err, "peakPrefillThroughput")
	})
}

// R = 1000 tokens/s. Request A (1000 prompt tokens) lands on an idle endpoint;
// request B (3000 tokens) follows while A's 1000 tokens are in flight. B's
// first chunk arrives 2.5 s after dispatch: inflight predicts 1000/1000 = 1 s
// (ratio 2.5, error +1.5 s) and inflight_plus_request (1000+3000)/1000 = 4 s
// (ratio 0.625, error -1.5 s). Each request is observed once on its first chunk.
func TestTTFTPrediction_RecordsOnceOnFirstChunk(t *testing.T) {
	const name = "ttft-once"
	p, clock := newTTFTProducer(t, name, false, ttftCfg(1000))
	endpoint := newStubSchedulingEndpoint("ep")

	reqA := dispatch(t, p, "a", 1000, endpoint)
	reqB := dispatch(t, p, "b", 3000, endpoint)
	clock.advance(2500 * time.Millisecond)
	p.ResponseBody(context.Background(), reqB, &fwkrh.Response{StartOfStream: true}, nil)
	p.ResponseBody(context.Background(), reqB, &fwkrh.Response{}, nil) // later chunk: no new observation
	p.ResponseBody(context.Background(), reqB, &fwkrh.Response{EndOfStream: true}, nil)

	count, sum, _ := histogram(t, ttftObserved, name)
	assert.Equal(t, uint64(1), count)
	assert.InDelta(t, 2.5, sum, 1e-9)
	_, ratio, _ := histogram(t, ttftPredictionRatio, name, estimatorInFlight, "2k-8k")
	assert.InDelta(t, 2.5, ratio, 1e-9)
	_, ratio, _ = histogram(t, ttftPredictionRatio, name, estimatorInFlightPlusRequest, "2k-8k")
	assert.InDelta(t, 0.625, ratio, 1e-9)
	_, errSum, _ := histogram(t, ttftPredictionError, name, estimatorInFlight, "2k-8k")
	assert.InDelta(t, 1.5, errSum, 1e-9)
	_, errSum, _ = histogram(t, ttftPredictionError, name, estimatorInFlightPlusRequest, "2k-8k")
	assert.InDelta(t, -1.5, errSum, 1e-9)

	p.ResponseBody(context.Background(), reqA, &fwkrh.Response{StartOfStream: true}, nil)
	count, _, _ = histogram(t, ttftPredicted, name, estimatorInFlight)
	assert.Equal(t, uint64(2), count, "A's zero prediction is still counted as a prediction alongside B")
	_, _, ok := histogram(t, ttftPredictionRatio, name, estimatorInFlight, "512-2k")
	assert.False(t, ok, "a zero prediction has no ratio")
	_, ratio, _ = histogram(t, ttftPredictionRatio, name, estimatorInFlightPlusRequest, "512-2k")
	assert.InDelta(t, 2.5, ratio, 1e-9, "A: 2.5 s observed vs (0+1000)/1000 = 1 s")
}

// Requests that produce no TTFT observation: a non-streamed response (first
// chunk is also the last), a stream that ends without a first chunk, and a
// response after the janitor reaped the request.
func TestTTFTPrediction_NoObservation(t *testing.T) {
	for _, tc := range []struct {
		name      string
		responses []*fwkrh.Response
		reap      bool
	}{
		{name: "non-streamed", responses: []*fwkrh.Response{{StartOfStream: true, EndOfStream: true}}},
		{name: "end without first chunk", responses: []*fwkrh.Response{{EndOfStream: true}, {StartOfStream: true}}},
		{name: "reaped", responses: []*fwkrh.Response{{StartOfStream: true}}, reap: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			name := "ttft-none-" + tc.name
			p, clock := newTTFTProducer(t, name, false, ttftCfg(1000))
			req := dispatch(t, p, "r", 100, newStubSchedulingEndpoint("ep"))
			if tc.reap {
				p.PluginState.Delete(req.RequestID)
			}
			clock.advance(time.Second)
			for _, resp := range tc.responses {
				p.ResponseBody(context.Background(), req, resp, nil)
			}
			_, _, ok := histogram(t, ttftObserved, name)
			assert.False(t, ok)
		})
	}
}

// In disaggregated serving the first token arrives from the primary (decode)
// profile's endpoint, so only that profile is recorded.
func TestTTFTPrediction_PrimaryProfileOnly(t *testing.T) {
	const name = "ttft-pd"
	p, clock := newTTFTProducer(t, name, false, ttftCfg(1000))
	req := makeTokenRequest("pd", 600)
	res := &fwksched.SchedulingResult{
		PrimaryProfileName: "decode",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"prefill": {TargetEndpoints: []fwksched.Endpoint{newStubSchedulingEndpoint("prefill-ep")}},
			"decode":  {TargetEndpoints: []fwksched.Endpoint{newStubSchedulingEndpoint("decode-ep")}},
		},
	}
	require.NoError(t, p.PreRequest(context.Background(), req, res))
	req.SchedulingResult = res

	dispatched, err := readDispatch(p, req.RequestID)
	require.NoError(t, err)
	assert.Equal(t, fullEndpointName("decode-ep"), dispatched.endpointID)

	clock.advance(time.Second)
	p.ResponseBody(context.Background(), req, &fwkrh.Response{StartOfStream: true}, nil)
	count, _, _ := histogram(t, ttftObserved, name)
	assert.Equal(t, uint64(1), count)
}

// With addEstimatedOutputTokens enabled, the in-flight counter includes
// estimated output, while the request's own u counts only its uncached prompt.
func TestTTFTPrediction_ExcludesEstimatedOutputFromRequestTokens(t *testing.T) {
	p, _ := newTTFTProducer(t, "ttft-output", true, ttftCfg(1000))
	endpoint := newStubSchedulingEndpoint("ep")
	endpoint.Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(1, 2, 4))

	first := dispatch(t, p, "first", 8, endpoint)
	second := dispatch(t, p, "second", 8, endpoint)

	d1, err := readDispatch(p, first.RequestID)
	require.NoError(t, err)
	assert.Equal(t, int64(0), d1.inFlightTokens)
	assert.Equal(t, int64(4), d1.uncachedPromptTokens, "u excludes estimated output tokens")
	d2, err := readDispatch(p, second.RequestID)
	require.NoError(t, err)
	assert.Equal(t, int64(4)+UnknownOutputTokens, d2.inFlightTokens, "in-flight tokens match what the filter sees")
	assert.Equal(t, int64(4), d2.predictedCachedTokens)
}

// Disabled (the default): no dispatch record, no observation, and identical
// in-flight counters.
func TestTTFTPrediction_DisabledChangesNothing(t *testing.T) {
	off, _ := newTTFTProducer(t, "ttft-off", true, nil)
	on, _ := newTTFTProducer(t, "ttft-on", true, ttftCfg(1000))
	for _, p := range []*InFlightLoadProducer{off, on} {
		endpoint := newStubSchedulingEndpoint("ep")
		endpoint.Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(1, 2, 4))
		dispatch(t, p, "a", 8, endpoint)
		dispatch(t, p, "b", 300, endpoint)
	}
	id := fullEndpointName("ep")
	assert.Equal(t, on.tokenTracker.get(id), off.tokenTracker.get(id))
	assert.Equal(t, on.requestTracker.get(id), off.requestTracker.get(id))

	_, err := readDispatch(off, "a")
	assert.Error(t, err, "no dispatch record when disabled")
	off.ResponseBody(context.Background(), &fwksched.InferenceRequest{RequestID: "a"}, &fwkrh.Response{StartOfStream: true}, nil)
	_, _, ok := histogram(t, ttftObserved, "ttft-off")
	assert.False(t, ok)
}

func TestTTFTPredictionBuckets(t *testing.T) {
	for _, tc := range []struct {
		prompt int64
		want   string
	}{
		{0, "lt512"}, {511, "lt512"}, {512, "512-2k"}, {2047, "512-2k"}, {2048, "2k-8k"},
		{8191, "2k-8k"}, {8192, "8k-32k"}, {32767, "8k-32k"}, {32768, "ge32k"},
	} {
		assert.Equal(t, tc.want, promptTokensBucket(tc.prompt), "prompt %d", tc.prompt)
	}
}

func TestCachedTokensCheck(t *testing.T) {
	usage := func(prompt, cached int) fwkrequest.Usage {
		return fwkrequest.Usage{PromptTokens: prompt, PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: cached}}
	}
	for _, tc := range []struct {
		name          string
		info          *attrprefix.PrefixCacheMatchInfo
		usage         fwkrequest.Usage
		wantOutcome   string
		wantPredicted float64
		wantActual    float64
		wantErrFrac   float64
	}{
		// Router predicted 12 of 16 blocks cached; server evicted them.
		{
			name: "evicted", info: attrprefix.NewPrefixCacheMatchInfo(12, 16, 64),
			usage: usage(1024, 0), wantOutcome: "over", wantPredicted: 768, wantActual: 0, wantErrFrac: 0.75,
		},
		// Block rounding within 64 tokens counts as match.
		{
			name: "match", info: attrprefix.NewPrefixCacheMatchInfo(12, 16, 64),
			usage: usage(1024, 752), wantOutcome: "match", wantPredicted: 768, wantActual: 752, wantErrFrac: 16.0 / 1024,
		},
		// Server held cached prefix unknown to the router.
		{
			name: "unknown hit", info: attrprefix.NewPrefixCacheMatchInfo(0, 16, 64),
			usage: usage(1024, 512), wantOutcome: "under", wantPredicted: 0, wantActual: 512, wantErrFrac: -0.5,
		},
		// Two 12-token hits and a 1000-token miss span 18 blocks.
		{
			name: "partial_prompt_hits", info: attrprefix.NewPrefixCacheMatchInfo(2, 18, 64).WithCachedTokens(24),
			usage: usage(1024, 16), wantOutcome: "match", wantPredicted: 24, wantActual: 16, wantErrFrac: 8.0 / 1024,
		},
		{
			name: "explicit_zero", info: attrprefix.NewPrefixCacheMatchInfo(2, 16, 64).WithCachedTokens(0),
			usage: usage(1024, 0), wantOutcome: "match", wantPredicted: 0, wantActual: 0, wantErrFrac: 0,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			name := "cached-check-" + tc.name
			p, _ := newTTFTProducer(t, name, false, ttftCfg(1000))
			endpoint := newStubSchedulingEndpoint("ep")
			endpoint.Put(attrprefix.PrefixCacheMatchInfoDataKey, tc.info)
			req := dispatch(t, p, "r", 1024, endpoint)
			p.ResponseBody(context.Background(), req, &fwkrh.Response{StartOfStream: true}, nil)
			p.ResponseBody(context.Background(), req, &fwkrh.Response{EndOfStream: true, Usage: tc.usage}, nil)
			// Duplicate end of stream is not counted again.
			p.ResponseBody(context.Background(), req, &fwkrh.Response{EndOfStream: true, Usage: tc.usage}, nil)

			assert.Equal(t, 1024.0, promtestutil.ToFloat64(cachedTokensPromptTotal.WithLabelValues(name, "512-2k")))
			assert.Equal(t, tc.wantPredicted, promtestutil.ToFloat64(cachedTokensPredictedTotal.WithLabelValues(name, "512-2k")))
			assert.Equal(t, tc.wantActual, promtestutil.ToFloat64(cachedTokensActualTotal.WithLabelValues(name, "512-2k")))
			assert.Equal(t, 1.0, promtestutil.ToFloat64(cachedTokensOutcomes.WithLabelValues(name, "512-2k", tc.wantOutcome)))
			count, sum, _ := histogram(t, cachedFractionError, name, "512-2k")
			assert.Equal(t, uint64(1), count)
			assert.InDelta(t, tc.wantErrFrac, sum, 1e-9)
		})
	}
}

func TestCachedTokensCheck_Skipped(t *testing.T) {
	for _, tc := range []struct {
		name string
		cfg  *TTFTPredictionMetricsConfig
	}{
		{name: "no details", cfg: ttftCfg(1000)},
		{name: "disabled", cfg: nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			name := "cached-check-skip-" + tc.name
			p, _ := newTTFTProducer(t, name, false, tc.cfg)
			req := dispatch(t, p, "r", 1024, newStubSchedulingEndpoint("ep"))
			details := (*fwkrequest.PromptTokenDetails)(nil)
			if tc.cfg == nil {
				details = &fwkrequest.PromptTokenDetails{CachedTokens: 512}
			}
			p.ResponseBody(context.Background(), req, &fwkrh.Response{
				StartOfStream: true, EndOfStream: true,
				Usage: fwkrequest.Usage{PromptTokens: 1024, PromptTokenDetails: details},
			}, nil)
			_, _, ok := histogram(t, cachedFractionError, name, "512-2k")
			assert.False(t, ok)
			assert.Equal(t, 0.0, promtestutil.ToFloat64(cachedTokensPromptTotal.WithLabelValues(name, "512-2k")))
		})
	}
}

func TestTTFTPrediction_ConcurrentPreAddSnapshotNoDuplicates(t *testing.T) {
	const (
		n      = 128
		tokens = 100
	)
	p, _ := newTTFTProducer(t, "ttft-concurrent-preadd", false, ttftCfg(1000))
	endpoint := newStubSchedulingEndpoint("ep")

	var wg sync.WaitGroup
	start := make(chan struct{})
	for i := range n {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			<-start
			req := makeTokenRequest(fmt.Sprintf("req-%d", idx), tokens)
			res := &fwksched.SchedulingResult{
				PrimaryProfileName: "default",
				ProfileResults:     map[string]*fwksched.ProfileRunResult{"default": {TargetEndpoints: []fwksched.Endpoint{endpoint}}},
			}
			require.NoError(t, p.PreRequest(context.Background(), req, res))
		}(i)
	}
	close(start)
	wg.Wait()

	got := make([]int64, 0, n)
	for i := range n {
		d, err := readDispatch(p, fmt.Sprintf("req-%d", i))
		require.NoError(t, err)
		got = append(got, d.inFlightTokens)
	}
	slices.Sort(got)
	for i := range n {
		assert.Equal(t, int64(i*tokens), got[i], "slot %d", i)
	}
}

func TestTTFTPrediction_CrossReplicaSyncIncludesPeerTokens(t *testing.T) {
	const name = "ttft-cross-replica"
	raw, err := json.Marshal(Config{TTFTPredictionMetrics: ttftCfg(1000)})
	require.NoError(t, err)
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)

	handle := testutils.NewTestHandle(ctx)
	syncer := &stubPeerSyncer{peerLoad: &attrconcurrency.InFlightLoad{Tokens: 500}}
	handle.SetCrossReplicaSyncer(syncer)

	plugin, err := InFlightLoadProducerFactory(name, json.NewDecoder(bytes.NewReader(raw)), handle)
	require.NoError(t, err)
	p := plugin.(*InFlightLoadProducer)

	endpoint := newStubSchedulingEndpoint("ep")
	eid := endpoint.GetMetadata().ID.String()
	spec := p.CrossReplicaState()
	endpoint.Put(spec.AttributeKey, &datalayer.DynamicAttribute{
		Get: func() datalayer.Cloneable {
			v, _, _ := syncer.Get(ctx, spec, eid)
			return v.(datalayer.Cloneable)
		},
	})

	req1 := dispatch(t, p, "r1", 100, endpoint)
	d1, err := readDispatch(p, req1.RequestID)
	require.NoError(t, err)
	assert.Equal(t, int64(500), d1.inFlightTokens, "first dispatch sees peer tokens without double-counting local tokens")

	req2 := dispatch(t, p, "r2", 200, endpoint)
	d2, err := readDispatch(p, req2.RequestID)
	require.NoError(t, err)
	assert.Equal(t, int64(600), d2.inFlightTokens, "second dispatch sees local pre-add (100) + peer tokens (500)")
}

// stubPeerReaderSyncer implements both datalayer.CrossReplicaSyncer and
// datalayer.CrossReplicaPeerReader (matching P2PSyncer / RedisSyncer).
type stubPeerReaderSyncer struct {
	stubPeerSyncer
	snapshotOK    bool
	zeroPeers     bool
	snapshotCalls atomic.Int64
	getCalls      atomic.Int64
	onSnapshot    func(spec datalayer.CrossReplicaSpec, endpointID string)
}

var (
	_ datalayer.CrossReplicaSyncer     = (*stubPeerReaderSyncer)(nil)
	_ datalayer.CrossReplicaPeerReader = (*stubPeerReaderSyncer)(nil)
)

func (s *stubPeerReaderSyncer) Get(ctx context.Context, spec datalayer.CrossReplicaSpec, endpointID string) (any, bool, error) {
	s.getCalls.Add(1)
	return s.stubPeerSyncer.Get(ctx, spec, endpointID)
}

func (s *stubPeerReaderSyncer) PeerSnapshot(spec datalayer.CrossReplicaSpec, endpointID string) (any, uint64, bool) {
	s.snapshotCalls.Add(1)
	if s.onSnapshot != nil {
		s.onSnapshot(spec, endpointID)
	}
	if !s.snapshotOK {
		return nil, 0, false
	}
	if s.zeroPeers {
		return spec.Aggregate(nil), 1, true
	}
	return s.peerLoad, 1, true
}

// blockingGetSyncer implements datalayer.CrossReplicaSyncer without
// CrossReplicaPeerReader to exercise the zero-local Get fallback path.
type blockingGetSyncer struct {
	stubPeerSyncer
	getCalls atomic.Int64
	getErr   error
	getOK    bool
	onGet    func(spec datalayer.CrossReplicaSpec, endpointID string)
}

var _ datalayer.CrossReplicaSyncer = (*blockingGetSyncer)(nil)

func (s *blockingGetSyncer) Get(ctx context.Context, spec datalayer.CrossReplicaSpec, endpointID string) (any, bool, error) {
	s.getCalls.Add(1)
	if s.onGet != nil {
		s.onGet(spec, endpointID)
	}
	if s.getErr != nil {
		return nil, false, s.getErr
	}
	if !s.getOK {
		return nil, false, nil
	}
	return s.stubPeerSyncer.Get(ctx, spec, endpointID)
}

func newCrossReplicaTTFTProducer(t *testing.T, name string, cfg Config, syncer fwkplugin.Plugin) *InFlightLoadProducer {
	t.Helper()
	raw, err := json.Marshal(cfg)
	require.NoError(t, err)
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	handle := testutils.NewTestHandle(ctx)
	if syncer != nil {
		handle.SetCrossReplicaSyncer(syncer)
	}
	plugin, err := InFlightLoadProducerFactory(name, json.NewDecoder(bytes.NewReader(raw)), handle)
	require.NoError(t, err)
	return plugin.(*InFlightLoadProducer)
}

func TestTTFTPrediction_CrossReplicaConcurrentInterleaving(t *testing.T) {
	for _, peerReader := range []bool{true, false} {
		mode := "SyncerFallback"
		if peerReader {
			mode = "PeerReader"
		}
		t.Run(mode+"/concurrent_add", func(t *testing.T) {
			paused := make(chan struct{})
			release := make(chan struct{})
			var pauseFirst atomic.Bool
			var sawZeroLocal atomic.Bool
			var sawStateKey atomic.Value

			hook := func(spec datalayer.CrossReplicaSpec, endpointID string) {
				sawStateKey.Store(spec.StateKey)
				if !peerReader {
					if local, ok := spec.Read(endpointID).(*attrconcurrency.InFlightLoad); ok && local != nil && local.Tokens == 0 {
						sawZeroLocal.Store(true)
					}
				}
				if pauseFirst.CompareAndSwap(false, true) {
					close(paused)
					<-release
				}
			}

			var syncer fwkplugin.Plugin
			var prSyncer *stubPeerReaderSyncer
			if peerReader {
				prSyncer = &stubPeerReaderSyncer{
					stubPeerSyncer: stubPeerSyncer{peerLoad: &attrconcurrency.InFlightLoad{Tokens: 500}},
					snapshotOK:     true,
					onSnapshot:     hook,
				}
				syncer = prSyncer
			} else {
				fbSyncer := &blockingGetSyncer{
					stubPeerSyncer: stubPeerSyncer{peerLoad: &attrconcurrency.InFlightLoad{Tokens: 500}},
					getOK:          true,
					onGet:          hook,
				}
				_, isReader := any(fbSyncer).(datalayer.CrossReplicaPeerReader)
				require.False(t, isReader)
				syncer = fbSyncer
			}

			p := newCrossReplicaTTFTProducer(t, "ttft-xrep-add-"+mode, Config{TTFTPredictionMetrics: ttftCfg(1000)}, syncer)
			endpoint := newStubSchedulingEndpoint("ep")
			eid := endpoint.GetMetadata().ID.String()

			r1Done := make(chan error, 1)
			go func() {
				req1 := makeTokenRequest("r1", 100)
				res1 := &fwksched.SchedulingResult{
					PrimaryProfileName: "default",
					ProfileResults:     map[string]*fwksched.ProfileRunResult{"default": {TargetEndpoints: []fwksched.Endpoint{endpoint}}},
				}
				r1Done <- p.PreRequest(context.Background(), req1, res1)
			}()

			<-paused
			// r1 has incremented local tokenTracker to 100 and is paused mid-peer-read.
			assert.Equal(t, int64(100), p.tokenTracker.get(eid))

			// Concurrent 200-token dispatch raises live local tokens to 300 while r1 is paused.
			dispatch(t, p, "r2", 200, endpoint)
			assert.Equal(t, int64(300), p.tokenTracker.get(eid))

			close(release)
			require.NoError(t, <-r1Done)

			d1, err := readDispatch(p, "r1")
			require.NoError(t, err)
			d2, err := readDispatch(p, "r2")
			require.NoError(t, err)
			assert.Equal(t, int64(500), d1.inFlightTokens, "r1 must record localPreAdd(0) + peer(500), unaffected by concurrent r2")
			assert.Equal(t, int64(600), d2.inFlightTokens, "r2 must record localPreAdd(100) + peer(500)")
			assert.Equal(t, p.CrossReplicaState().StateKey, sawStateKey.Load())
			if peerReader {
				assert.Equal(t, int64(2), prSyncer.snapshotCalls.Load())
				assert.Equal(t, int64(0), prSyncer.getCalls.Load())
			} else {
				assert.True(t, sawZeroLocal.Load(), "fallback Get must use a zero-local spec.Read")
			}
		})

		t.Run(mode+"/concurrent_release", func(t *testing.T) {
			var armed atomic.Bool
			paused := make(chan struct{})
			release := make(chan struct{})
			var pauseFirst atomic.Bool

			hook := func(_ datalayer.CrossReplicaSpec, _ string) {
				if !armed.Load() {
					return
				}
				if pauseFirst.CompareAndSwap(false, true) {
					close(paused)
					<-release
				}
			}

			var syncer fwkplugin.Plugin
			if peerReader {
				syncer = &stubPeerReaderSyncer{
					stubPeerSyncer: stubPeerSyncer{peerLoad: &attrconcurrency.InFlightLoad{Tokens: 500}},
					snapshotOK:     true,
					onSnapshot:     hook,
				}
			} else {
				syncer = &blockingGetSyncer{
					stubPeerSyncer: stubPeerSyncer{peerLoad: &attrconcurrency.InFlightLoad{Tokens: 500}},
					getOK:          true,
					onGet:          hook,
				}
			}

			p := newCrossReplicaTTFTProducer(t, "ttft-xrep-rel-"+mode, Config{TTFTPredictionMetrics: ttftCfg(1000)}, syncer)
			endpoint := newStubSchedulingEndpoint("ep")
			eid := endpoint.GetMetadata().ID.String()

			// Seed an in-flight 400-token request.
			req0 := dispatch(t, p, "r0", 400, endpoint)
			assert.Equal(t, int64(400), p.tokenTracker.get(eid))

			armed.Store(true)
			r1Done := make(chan error, 1)
			go func() {
				req1 := makeTokenRequest("r1", 100)
				res1 := &fwksched.SchedulingResult{
					PrimaryProfileName: "default",
					ProfileResults:     map[string]*fwksched.ProfileRunResult{"default": {TargetEndpoints: []fwksched.Endpoint{endpoint}}},
				}
				r1Done <- p.PreRequest(context.Background(), req1, res1)
			}()

			<-paused
			// r1 captured localPreAdd=400 and raised local to 500. Release r0 while r1 is paused.
			p.ResponseBody(context.Background(), req0, &fwkrh.Response{StartOfStream: true}, nil)
			assert.Equal(t, int64(100), p.tokenTracker.get(eid))

			close(release)
			require.NoError(t, <-r1Done)

			d1, err := readDispatch(p, "r1")
			require.NoError(t, err)
			assert.Equal(t, int64(900), d1.inFlightTokens, "r1 must record localPreAdd(400) + peer(500), unaffected by concurrent r0 release")
		})
	}
}

func TestTTFTPrediction_CrossReplicaEdgeCases(t *testing.T) {
	t.Run("PeerReader cache miss does not fall back to Get", func(t *testing.T) {
		syncer := &stubPeerReaderSyncer{
			stubPeerSyncer: stubPeerSyncer{peerLoad: &attrconcurrency.InFlightLoad{Tokens: 500}},
			snapshotOK:     false,
		}
		p := newCrossReplicaTTFTProducer(t, "ttft-xrep-miss", Config{TTFTPredictionMetrics: ttftCfg(1000)}, syncer)
		endpoint := newStubSchedulingEndpoint("ep")

		dispatch(t, p, "r1", 100, endpoint)
		dispatch(t, p, "r2", 200, endpoint)

		d1, err := readDispatch(p, "r1")
		require.NoError(t, err)
		d2, err := readDispatch(p, "r2")
		require.NoError(t, err)
		assert.Equal(t, int64(0), d1.inFlightTokens)
		assert.Equal(t, int64(100), d2.inFlightTokens)
		assert.Equal(t, int64(2), syncer.snapshotCalls.Load())
		assert.Equal(t, int64(0), syncer.getCalls.Load())
	})

	t.Run("PeerReader zero peers returns local only", func(t *testing.T) {
		syncer := &stubPeerReaderSyncer{
			stubPeerSyncer: stubPeerSyncer{peerLoad: &attrconcurrency.InFlightLoad{Tokens: 500}},
			snapshotOK:     true,
			zeroPeers:      true,
		}
		p := newCrossReplicaTTFTProducer(t, "ttft-xrep-zero", Config{TTFTPredictionMetrics: ttftCfg(1000)}, syncer)
		endpoint := newStubSchedulingEndpoint("ep")

		dispatch(t, p, "r1", 100, endpoint)
		dispatch(t, p, "r2", 200, endpoint)

		d1, err := readDispatch(p, "r1")
		require.NoError(t, err)
		d2, err := readDispatch(p, "r2")
		require.NoError(t, err)
		assert.Equal(t, int64(0), d1.inFlightTokens)
		assert.Equal(t, int64(100), d2.inFlightTokens)
		assert.Equal(t, int64(2), syncer.snapshotCalls.Load())
		assert.Equal(t, int64(0), syncer.getCalls.Load())
	})

	t.Run("syncCrossReplicaState false ignores peer tokens", func(t *testing.T) {
		syncer := &stubPeerReaderSyncer{
			stubPeerSyncer: stubPeerSyncer{peerLoad: &attrconcurrency.InFlightLoad{Tokens: 500}},
			snapshotOK:     true,
		}
		syncDisabled := false
		p := newCrossReplicaTTFTProducer(t, "ttft-xrep-disabled", Config{
			SyncCrossReplicaState: &syncDisabled,
			TTFTPredictionMetrics: ttftCfg(1000),
		}, syncer)
		endpoint := newStubSchedulingEndpoint("ep")

		dispatch(t, p, "r1", 100, endpoint)
		dispatch(t, p, "r2", 200, endpoint)

		d1, err := readDispatch(p, "r1")
		require.NoError(t, err)
		d2, err := readDispatch(p, "r2")
		require.NoError(t, err)
		assert.Equal(t, int64(0), d1.inFlightTokens)
		assert.Equal(t, int64(100), d2.inFlightTokens)
		assert.Equal(t, int64(0), syncer.snapshotCalls.Load())
		assert.Equal(t, int64(0), syncer.getCalls.Load())
	})

	t.Run("SyncerFallback Get error returns local only", func(t *testing.T) {
		syncer := &blockingGetSyncer{
			stubPeerSyncer: stubPeerSyncer{peerLoad: &attrconcurrency.InFlightLoad{Tokens: 500}},
			getErr:         errors.New("syncer error"),
		}
		p := newCrossReplicaTTFTProducer(t, "ttft-xrep-err", Config{TTFTPredictionMetrics: ttftCfg(1000)}, syncer)
		endpoint := newStubSchedulingEndpoint("ep")

		dispatch(t, p, "r1", 100, endpoint)
		dispatch(t, p, "r2", 200, endpoint)

		d1, err := readDispatch(p, "r1")
		require.NoError(t, err)
		d2, err := readDispatch(p, "r2")
		require.NoError(t, err)
		assert.Equal(t, int64(0), d1.inFlightTokens)
		assert.Equal(t, int64(100), d2.inFlightTokens)
		assert.Equal(t, int64(2), syncer.getCalls.Load())
	})

	t.Run("SyncerFallback Get miss returns local only", func(t *testing.T) {
		syncer := &blockingGetSyncer{
			stubPeerSyncer: stubPeerSyncer{peerLoad: &attrconcurrency.InFlightLoad{Tokens: 500}},
			getOK:          false,
		}
		p := newCrossReplicaTTFTProducer(t, "ttft-xrep-getmiss", Config{TTFTPredictionMetrics: ttftCfg(1000)}, syncer)
		endpoint := newStubSchedulingEndpoint("ep")

		dispatch(t, p, "r1", 100, endpoint)
		dispatch(t, p, "r2", 200, endpoint)

		d1, err := readDispatch(p, "r1")
		require.NoError(t, err)
		d2, err := readDispatch(p, "r2")
		require.NoError(t, err)
		assert.Equal(t, int64(0), d1.inFlightTokens)
		assert.Equal(t, int64(100), d2.inFlightTokens)
		assert.Equal(t, int64(2), syncer.getCalls.Load())
	})
}

func TestTTFTPrediction_CrossReplicaConcurrentNoDuplicates(t *testing.T) {
	const (
		n          = 64
		tokens     = 100
		peerTokens = 500
	)
	for _, peerReader := range []bool{true, false} {
		mode := "SyncerFallback"
		if peerReader {
			mode = "PeerReader"
		}
		t.Run(mode, func(t *testing.T) {
			var syncer fwkplugin.Plugin
			if peerReader {
				syncer = &stubPeerReaderSyncer{
					stubPeerSyncer: stubPeerSyncer{peerLoad: &attrconcurrency.InFlightLoad{Tokens: peerTokens}},
					snapshotOK:     true,
				}
			} else {
				syncer = &stubPeerSyncer{peerLoad: &attrconcurrency.InFlightLoad{Tokens: peerTokens}}
			}

			p := newCrossReplicaTTFTProducer(t, "ttft-xrep-conc-"+mode, Config{TTFTPredictionMetrics: ttftCfg(1000)}, syncer)
			endpoint := newStubSchedulingEndpoint("ep")

			var wg sync.WaitGroup
			start := make(chan struct{})
			errs := make(chan error, n)
			for i := range n {
				wg.Add(1)
				go func(idx int) {
					defer wg.Done()
					<-start
					req := makeTokenRequest(fmt.Sprintf("xrep-%d", idx), tokens)
					res := &fwksched.SchedulingResult{
						PrimaryProfileName: "default",
						ProfileResults:     map[string]*fwksched.ProfileRunResult{"default": {TargetEndpoints: []fwksched.Endpoint{endpoint}}},
					}
					if err := p.PreRequest(context.Background(), req, res); err != nil {
						errs <- err
					}
				}(i)
			}
			close(start)
			wg.Wait()
			close(errs)
			for err := range errs {
				require.NoError(t, err)
			}

			got := make([]int64, 0, n)
			for i := range n {
				d, err := readDispatch(p, fmt.Sprintf("xrep-%d", i))
				require.NoError(t, err)
				got = append(got, d.inFlightTokens)
			}
			slices.Sort(got)
			for i := range n {
				assert.Equal(t, int64(peerTokens+i*tokens), got[i], "slot %d", i)
			}
		})
	}
}

func TestTTFTPrediction_PredictedCachedTokensFromPrefixMatchInfo(t *testing.T) {
	const name = "ttft-prefix-units"
	p, _ := newTTFTProducer(t, name, false, ttftCfg(1000))
	endpoint := newStubSchedulingEndpoint("ep")
	// Prefix producer reports 12 cached blocks of 64 tokens (768 cached, 1024 indexed)
	// while estimated inputTokens underestimates the prompt at 500 tokens.
	endpoint.Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(12, 16, 64))

	req := dispatch(t, p, "r", 500, endpoint)
	d, err := readDispatch(p, req.RequestID)
	require.NoError(t, err)
	assert.Equal(t, int64(768), d.predictedCachedTokens, "predicted cached tokens should come directly from PrefixCacheMatchInfo")

	p.ResponseBody(context.Background(), req, &fwkrh.Response{
		EndOfStream: true,
		Usage: fwkrequest.Usage{
			PromptTokens:       1024,
			PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 768},
		},
	}, nil)
	assert.Equal(t, 768.0, promtestutil.ToFloat64(cachedTokensPredictedTotal.WithLabelValues(name, "512-2k")))
	assert.Equal(t, 1.0, promtestutil.ToFloat64(cachedTokensOutcomes.WithLabelValues(name, "512-2k", "match")))
}

func TestTTFTPrediction_SingleChunkStreamRecordsCachedTokensAndSkipsTTFT(t *testing.T) {
	const name = "ttft-single-chunk-cached"
	p, clock := newTTFTProducer(t, name, false, ttftCfg(1000))
	endpoint := newStubSchedulingEndpoint("ep")
	endpoint.Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(8, 16, 64))

	req := dispatch(t, p, "r", 1024, endpoint)
	clock.advance(500 * time.Millisecond)
	p.ResponseBody(context.Background(), req, &fwkrh.Response{
		StartOfStream: true,
		EndOfStream:   true,
		Usage: fwkrequest.Usage{
			PromptTokens:       1024,
			PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 512},
		},
	}, nil)

	_, _, ok := histogram(t, ttftObserved, name)
	assert.False(t, ok, "single-chunk response should not record TTFT")
	assert.Equal(t, 512.0, promtestutil.ToFloat64(cachedTokensPredictedTotal.WithLabelValues(name, "512-2k")))
	assert.Equal(t, 1.0, promtestutil.ToFloat64(cachedTokensOutcomes.WithLabelValues(name, "512-2k", "match")))
	_, err := readDispatch(p, req.RequestID)
	assert.Error(t, err, "dispatch state should be deleted on EndOfStream")
}

func TestTTFTPrediction_EngineLoadConcurrentPreAddNoDuplicates(t *testing.T) {
	const (
		baseTokens = 5000
		tokens     = 500
		n          = 64
	)
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)

	p := newEngineLoadTestProducer(ctx, t, Config{
		EngineLoadAttributeKey: testEngineLoadAttrKey,
		TTFTPredictionMetrics:  ttftCfg(1000),
	})
	ep := newModelServerWithRole("ep-engine", "")
	scrapeTime := time.Now().Add(-50 * time.Millisecond)
	setEngineLoadSample(ep, testEngineLoadAttrKey, baseTokens, scrapeTime)
	schedEp := fwksched.NewEndpoint(ep.GetMetadata(), ep.GetMetrics(), ep.GetAttributes())

	var wg sync.WaitGroup
	start := make(chan struct{})
	for i := range n {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			<-start
			req := makeTokenRequest(fmt.Sprintf("eng-req-%d", idx), tokens)
			res := &fwksched.SchedulingResult{
				PrimaryProfileName: "default",
				ProfileResults: map[string]*fwksched.ProfileRunResult{
					"default": {TargetEndpoints: []fwksched.Endpoint{schedEp}},
				},
			}
			require.NoError(t, p.PreRequest(ctx, req, res))
		}(i)
	}
	close(start)
	wg.Wait()

	got := make([]int64, 0, n)
	for i := range n {
		d, err := readDispatch(p, fmt.Sprintf("eng-req-%d", i))
		require.NoError(t, err)
		got = append(got, d.inFlightTokens)
	}
	slices.Sort(got)
	for i := range n {
		assert.Equal(t, int64(baseTokens+i*tokens), got[i], "slot %d", i)
	}

	// Verify final reconciled ledger total equals base + n*tokens.
	sample, ok := ep.GetMetrics().CustomScalarSample(testEngineLoadAttrKey)
	require.True(t, ok)
	eid := ep.GetMetadata().ID.String()
	total, anchored := p.engineLedger.getOrCreate(eid).reconcile(sample, time.Now(), p.engineLoadMaxAge)
	require.True(t, anchored)
	assert.Equal(t, int64(baseTokens+n*tokens), total)
}

func TestTTFTPrediction_EngineLoadTwoDispatches5000And5500(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)

	p := newEngineLoadTestProducer(ctx, t, Config{
		EngineLoadAttributeKey: testEngineLoadAttrKey,
		TTFTPredictionMetrics:  ttftCfg(1000),
	})
	ep := newModelServerWithRole("ep-engine-two", "")
	scrapeTime := time.Now().Add(-50 * time.Millisecond)
	setEngineLoadSample(ep, testEngineLoadAttrKey, 5000, scrapeTime)
	schedEp := fwksched.NewEndpoint(ep.GetMetadata(), ep.GetMetrics(), ep.GetAttributes())

	for _, id := range []string{"r1", "r2"} {
		req := makeTokenRequest(id, 500)
		res := &fwksched.SchedulingResult{
			PrimaryProfileName: "default",
			ProfileResults: map[string]*fwksched.ProfileRunResult{
				"default": {TargetEndpoints: []fwksched.Endpoint{schedEp}},
			},
		}
		require.NoError(t, p.PreRequest(ctx, req, res))
	}

	d1, err := readDispatch(p, "r1")
	require.NoError(t, err)
	d2, err := readDispatch(p, "r2")
	require.NoError(t, err)
	assert.Equal(t, int64(5000), d1.inFlightTokens)
	assert.Equal(t, int64(5500), d2.inFlightTokens)

	sample, ok := ep.GetMetrics().CustomScalarSample(testEngineLoadAttrKey)
	require.True(t, ok)
	total, anchored := p.engineLedger.getOrCreate(ep.GetMetadata().ID.String()).reconcile(sample, time.Now(), p.engineLoadMaxAge)
	require.True(t, anchored)
	assert.Equal(t, int64(6000), total)
}

func TestTTFTPrediction_DisaggregatedPDTracksPrefillProfile(t *testing.T) {
	p, _ := newTTFTProducer(t, "ttft-pd-prefill", false, ttftCfg(1000))
	prefillEp := newModelServerWithRole("prefill-0", bylabel.RolePrefill)
	decodeEp := newModelServerWithRole("decode-0", bylabel.RoleDecode)
	schedPrefill := fwksched.NewEndpoint(prefillEp.GetMetadata(), prefillEp.GetMetrics(), prefillEp.GetAttributes())
	schedDecode := fwksched.NewEndpoint(decodeEp.GetMetadata(), decodeEp.GetMetrics(), decodeEp.GetAttributes())

	// Seed decode pod with unrelated load so we can distinguish prefill vs decode tracking.
	p.tokenTracker.add(decodeEp.GetMetadata().ID.String(), 9000)

	// First disaggregated request: prefill pod starts at 0 in-flight tokens.
	res := &fwksched.SchedulingResult{
		PrimaryProfileName: "decode",
		PrefillProfileName: "prefill",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"prefill": {TargetEndpoints: []fwksched.Endpoint{schedPrefill}},
			"decode":  {TargetEndpoints: []fwksched.Endpoint{schedDecode}},
		},
	}
	require.NoError(t, p.PreRequest(context.Background(), makeTokenRequest("pd-1", 400), res))
	d1, err := readDispatch(p, "pd-1")
	require.NoError(t, err)
	assert.Equal(t, prefillEp.GetMetadata().ID.String(), d1.endpointID)
	assert.Equal(t, int64(0), d1.inFlightTokens)

	// Second disaggregated request sees the first request's 400 tokens on the prefill pod.
	require.NoError(t, p.PreRequest(context.Background(), makeTokenRequest("pd-2", 600), res))
	d2, err := readDispatch(p, "pd-2")
	require.NoError(t, err)
	assert.Equal(t, prefillEp.GetMetadata().ID.String(), d2.endpointID)
	assert.Equal(t, int64(400), d2.inFlightTokens)
}

func BenchmarkObserveTTFT(b *testing.B) {
	raw, err := json.Marshal(Config{TTFTPredictionMetrics: ttftCfg(1000)})
	require.NoError(b, err)
	ctx, cancel := context.WithCancel(context.Background())
	b.Cleanup(cancel)
	plugin, err := InFlightLoadProducerFactory("bench-ttft", json.NewDecoder(bytes.NewReader(raw)), testutils.NewTestHandle(ctx))
	require.NoError(b, err)
	p := plugin.(*InFlightLoadProducer)
	clock := newFakeClock()
	p.now = clock.now
	d := &ttftDispatch{
		endpointID:           "default/ep",
		inFlightTokens:       1000,
		uncachedPromptTokens: 2048,
		promptTokens:         2048,
		dispatchedAt:         clock.now().Add(-time.Second),
	}
	p.PluginState.Write("req", ttftPredictionStateKey, d)

	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		d.ttftObserved.Store(false)
		p.observeTTFT(ctx, "req", false, true)
	}
}

// linearCurve is tau(u) = 0.001 s per token: 3000 tokens cost 3 s and 100
// tokens cost 0.1 s.
func linearCurve() *PrefillCostCurveConfig {
	return &PrefillCostCurveConfig{SecondsPerToken: 0.001}
}

func newConfiguredProducer(t *testing.T, name string, cfg Config) (*InFlightLoadProducer, *fakeClock) {
	t.Helper()
	raw, err := json.Marshal(cfg)
	require.NoError(t, err)
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	p, err := InFlightLoadProducerFactory(name, json.NewDecoder(bytes.NewReader(raw)), testutils.NewTestHandle(ctx))
	require.NoError(t, err)
	producer := p.(*InFlightLoadProducer)
	clock := newFakeClock()
	producer.now = clock.now
	return producer, clock
}

func TestPrefillCostCurveConfigValidation(t *testing.T) {
	valid := func() *PrefillCostCurveConfig {
		return &PrefillCostCurveConfig{
			OverheadSeconds: 0.01, SecondsPerToken: 1e-4,
			Knots: []int64{2048, 8192}, SlopeIncrements: []float64{1e-5, 2e-5},
			CachedContextSecondsPerTokenPair: 1e-9,
		}
	}
	for _, tc := range []struct {
		name    string
		mutate  func(c *PrefillCostCurveConfig)
		wantErr string
	}{
		{name: "valid", mutate: func(*PrefillCostCurveConfig) {}},
		{name: "linear, no knots", mutate: func(c *PrefillCostCurveConfig) { c.Knots, c.SlopeIncrements = nil, nil }},
		{name: "negative overhead", mutate: func(c *PrefillCostCurveConfig) { c.OverheadSeconds = -1 }, wantErr: "overheadSeconds"},
		{name: "zero slope", mutate: func(c *PrefillCostCurveConfig) { c.SecondsPerToken = 0 }, wantErr: "secondsPerToken"},
		{name: "nan slope", mutate: func(c *PrefillCostCurveConfig) { c.SecondsPerToken = math.NaN() }, wantErr: "secondsPerToken"},
		{name: "length mismatch", mutate: func(c *PrefillCostCurveConfig) { c.SlopeIncrements = []float64{0} }, wantErr: "same length"},
		{name: "unsorted knots", mutate: func(c *PrefillCostCurveConfig) { c.Knots = []int64{8192, 2048} }, wantErr: "ascending"},
		{name: "duplicate knots", mutate: func(c *PrefillCostCurveConfig) { c.Knots = []int64{2048, 2048} }, wantErr: "ascending"},
		{name: "zero knot", mutate: func(c *PrefillCostCurveConfig) { c.Knots = []int64{0, 2048} }, wantErr: "ascending"},
		{name: "negative increment", mutate: func(c *PrefillCostCurveConfig) { c.SlopeIncrements = []float64{1e-5, -1e-5} }, wantErr: "slopeIncrements"},
		{name: "infinite cached term", mutate: func(c *PrefillCostCurveConfig) { c.CachedContextSecondsPerTokenPair = math.Inf(1) }, wantErr: "cachedContext"},
		{name: "negative cached per-token term", mutate: func(c *PrefillCostCurveConfig) { c.CachedSecondsPerToken = -1e-6 }, wantErr: "cachedSecondsPerToken"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := valid()
			tc.mutate(c)
			err := (&TTFTEstimatorConfig{PrefillCostCurve: c}).validate()
			if tc.wantErr == "" {
				require.NoError(t, err)
			} else {
				require.ErrorContains(t, err, "prefillCostCurve")
				require.ErrorContains(t, err, tc.wantErr)
			}
		})
	}
}

func TestTTFTEstimatorConfigValidation(t *testing.T) {
	for _, tc := range []struct {
		name    string
		cfg     Config
		wantErr string
	}{
		{name: "missing curve", cfg: Config{TTFTEstimator: &TTFTEstimatorConfig{}}, wantErr: "prefillCostCurve is required"},
		{name: "unknown start time", cfg: Config{TTFTEstimator: &TTFTEstimatorConfig{PrefillCostCurve: linearCurve(), StartTime: "arrival"}}, wantErr: "startTime"},
		{name: "negative step tokens", cfg: Config{TTFTEstimator: &TTFTEstimatorConfig{PrefillCostCurve: linearCurve(), EngineStepTokens: -1}}, wantErr: "engineStepTokens"},
		{name: "negative scrape age", cfg: Config{TTFTEstimator: &TTFTEstimatorConfig{PrefillCostCurve: linearCurve(), MaxScrapeAgeMs: -1}}, wantErr: "maxScrapeAgeMs"},
		{name: "negative transit delay", cfg: Config{TTFTEstimator: &TTFTEstimatorConfig{PrefillCostCurve: linearCurve(), TransitDelayMs: -1}}, wantErr: "transitDelayMs"},
		{name: "standalone without metrics", cfg: Config{TTFTEstimator: &TTFTEstimatorConfig{PrefillCostCurve: linearCurve(), StartTime: StartTimeEngineQueue, EngineStepTokens: 4096, MaxScrapeAgeMs: 100, TransitDelayMs: 5}}},
		{name: "metrics without peakPrefillThroughput", cfg: Config{TTFTEstimator: &TTFTEstimatorConfig{PrefillCostCurve: linearCurve()}, TTFTPredictionMetrics: &TTFTPredictionMetricsConfig{}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			raw, err := json.Marshal(tc.cfg)
			require.NoError(t, err)
			_, err = InFlightLoadProducerFactory("validate-est-"+strings.ReplaceAll(tc.name, " ", "-"),
				json.NewDecoder(bytes.NewReader(raw)), testutils.NewTestHandle(context.Background()))
			if tc.wantErr == "" {
				require.NoError(t, err)
			} else {
				require.ErrorContains(t, err, tc.wantErr)
			}
		})
	}
}

// tau(u, c) = 0.01 + 0.001u + 0.001 max(0, u-1000) + 0.002 max(0, u-4000) + 1e-6 u c + 1e-5 c.
func TestPrefillCostCurveSeconds(t *testing.T) {
	curve := &PrefillCostCurveConfig{
		OverheadSeconds: 0.01, SecondsPerToken: 0.001,
		Knots: []int64{1000, 4000}, SlopeIncrements: []float64{0.001, 0.002},
		CachedContextSecondsPerTokenPair: 1e-6, CachedSecondsPerToken: 1e-5,
	}
	for _, tc := range []struct {
		u, c int64
		want float64
	}{
		{u: 0, c: 5000, want: 0},
		{u: 1, c: 1000, want: 0.011 + 1e-3 + 1e-2},
		{u: -5, c: 0, want: 0},
		{u: 1, c: 0, want: 0.011},
		{u: 1000, c: 0, want: 1.01},
		{u: 2000, c: 0, want: 0.01 + 2 + 1},
		{u: 4000, c: 0, want: 0.01 + 4 + 3},
		{u: 5000, c: 0, want: 0.01 + 5 + 4 + 2},
		{u: 1000, c: 3000, want: 1.01 + 3 + 0.03},
		{u: 1000, c: -3000, want: 1.01},
	} {
		assert.InDelta(t, tc.want, curve.Seconds(tc.u, tc.c), 1e-9, "u=%d c=%d", tc.u, tc.c)
	}

	t.Run("convex and non-decreasing in u", func(t *testing.T) {
		prev, prevSlope := 0.0, 0.0
		for u := int64(1); u <= 8000; u += 250 {
			cur := curve.Seconds(u, 0)
			require.GreaterOrEqual(t, cur, prev, "u=%d", u)
			if u > 1 {
				slope := (cur - prev) / 250
				require.GreaterOrEqual(t, slope, prevSlope-1e-12, "u=%d", u)
				prevSlope = slope
			}
			prev = cur
		}
	})
}

// A fully cached non-empty prompt still charges one computed token plus
// overhead and cached-token cost: 0.01 + 0.001*1 + 0.0001*7 = 0.0117 s.
func TestTTFTEstimator_FullyCachedPromptChargesFinalToken(t *testing.T) {
	curve := &PrefillCostCurveConfig{OverheadSeconds: 0.01, SecondsPerToken: 0.001, CachedSecondsPerToken: 0.0001}
	p, _ := newConfiguredProducer(t, "ttft-fully-cached", Config{
		TTFTEstimator:         &TTFTEstimatorConfig{PrefillCostCurve: curve},
		TTFTPredictionMetrics: ttftCfg(1000),
	})
	endpoint := newStubSchedulingEndpoint("ep")
	endpoint.Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(2, 2, 4))
	req := dispatch(t, p, "r", 8, endpoint)
	d, err := readDispatch(p, req.RequestID)
	require.NoError(t, err)
	assert.Equal(t, int64(0), d.uncachedPromptTokens)
	assert.InDelta(t, 0.0117, d.pwlOwnSeconds, 1e-9)
}

// pwl_ledger records remaining prefill time plus own tau, and works even when
// peakPrefillThroughput is omitted from ttftPredictionMetrics.
func TestTTFTPrediction_PWLLedgerMetric(t *testing.T) {
	const name = "ttft-pwl-ledger"
	p, clock := newConfiguredProducer(t, name, Config{
		TTFTEstimator:         &TTFTEstimatorConfig{PrefillCostCurve: linearCurve()},
		TTFTPredictionMetrics: &TTFTPredictionMetricsConfig{},
	})
	ep := newStubSchedulingEndpoint("ep")
	dispatch(t, p, "a", 3000, ep)
	clock.advance(time.Second)
	b := dispatch(t, p, "b", 100, ep)
	clock.advance(2500 * time.Millisecond)
	p.ResponseBody(context.Background(), b, &fwkrh.Response{StartOfStream: true}, nil)

	_, sum, ok := histogram(t, ttftPredicted, name, estimatorPWLLedger)
	require.True(t, ok)
	assert.InDelta(t, 2.1, sum, 1e-6)
	_, _, inflightOK := histogram(t, ttftPredicted, name, estimatorInFlight)
	assert.False(t, inflightOK, "inflight series omitted when peakPrefillThroughput is 0")
}

// Non-streaming responses fire ResponseBody once at end of decode
// (StartOfStream && EndOfStream && !Streaming). They must remove their entry
// without shifting queued prefill floors or advancing lastFirstToken.
func TestTTFTEstimator_NonStreamingCompletionDoesNotReanchorQueuedFloors(t *testing.T) {
	p, clock := newConfiguredProducer(t, "ttft-non-streaming", Config{
		TTFTEstimator: &TTFTEstimatorConfig{PrefillCostCurve: linearCurve()},
	})
	ep := newStubSchedulingEndpoint("ep")
	nonStream := dispatch(t, p, "ns", 1000, ep) // 1 s prefill, dispatched at t0
	clock.advance(200 * time.Millisecond)
	behind := dispatch(t, p, "behind", 1000, ep) // 1 s prefill, dispatched at t0+0.2 s
	// Advance 8 s to end of decode for the non-streaming request.
	clock.advance(7800 * time.Millisecond)
	p.ResponseBody(context.Background(), nonStream, &fwkrh.Response{
		StartOfStream: true,
		EndOfStream:   true,
		Streaming:     false,
	}, nil)

	l := p.ledgers.peek(fullEndpointName("ep"))
	require.NotNil(t, l)
	assert.True(t, l.lastFirstToken.IsZero(), "non-streaming completion must not advance lastFirstToken")
	// behind was dispatched at t0+0.2 s with 1 s of work: by t0+8 s it is
	// overdue and held at one step (not re-anchored to a full 1 s at t0+8 s).
	assert.Equal(t, min(l.step, time.Second), l.backlog(clock.now()))
	p.ResponseBody(context.Background(), behind, &fwkrh.Response{StartOfStream: true}, nil)
	assert.Equal(t, 0, l.len())
}

// Endpoint flap safety: deleting and recreating an endpoint leaves late first
// chunks from the old instance acting on the orphaned ledger rather than
// mutating the replacement ledger.
func TestTTFTEstimator_EndpointFlapSafety(t *testing.T) {
	p, clock := newConfiguredProducer(t, "ttft-flap", Config{
		TTFTEstimator: &TTFTEstimatorConfig{PrefillCostCurve: linearCurve()},
	})
	ep := newStubSchedulingEndpoint("ep")
	id := fullEndpointName("ep")

	oldReq := dispatch(t, p, "old", 1000, ep)
	p.DeleteEndpoint(id)
	assert.Nil(t, p.ledgers.peek(id))

	dispatch(t, p, "new", 2000, ep)
	clock.advance(500 * time.Millisecond)
	p.ResponseBody(context.Background(), oldReq, &fwkrh.Response{StartOfStream: true}, nil)

	l := p.ledgers.peek(id)
	require.NotNil(t, l)
	assert.Equal(t, 1, l.len())
	assert.True(t, l.lastFirstToken.IsZero(), "old request must not mutate replacement ledger")
	assert.InDelta(t, 1.5, p.ledgerSeconds(id), 1e-6)
}

// Produce respects ctx cancellation before reconciling or mutating attributes.
func TestInFlightLoadProducer_ProduceChecksContextCancellation(t *testing.T) {
	p, _ := newConfiguredProducer(t, "ttft-ctx-cancel", Config{
		TTFTEstimator: &TTFTEstimatorConfig{
			PrefillCostCurve: linearCurve(),
			StartTime:        StartTimeEngineQueue,
		},
	})
	ep := newStubSchedulingEndpoint("ep")
	ep.metrics = &datalayer.Metrics{RunningRequestsSize: 1, WaitingQueueSize: 1, UpdateTime: p.now()}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	err := p.Produce(ctx, makeTokenRequest("r", 100), []fwksched.Endpoint{ep})
	require.ErrorIs(t, err, context.Canceled)
	_, ok := ep.Get(p.uncachedRequestTokensDk)
	assert.False(t, ok, "cancelled Produce must not write attributes")
	assert.Nil(t, p.ledgers.peek(fullEndpointName("ep")), "cancelled Produce must not create or reconcile ledger")
}

func TestTTFTEstimatorConfig_RestoreAndHandoffValidation(t *testing.T) {
	for _, tc := range []struct {
		name    string
		cfg     TTFTEstimatorConfig
		wantErr string
	}{
		{name: "valid zero", cfg: TTFTEstimatorConfig{PrefillCostCurve: linearCurve()}},
		{name: "valid positive", cfg: TTFTEstimatorConfig{PrefillCostCurve: linearCurve(), RestoreMs: 120, HandoffMs: 45}},
		{name: "negative restoreMs", cfg: TTFTEstimatorConfig{PrefillCostCurve: linearCurve(), RestoreMs: -1}, wantErr: "restoreMs"},
		{name: "nan restoreMs", cfg: TTFTEstimatorConfig{PrefillCostCurve: linearCurve(), RestoreMs: math.NaN()}, wantErr: "restoreMs"},
		{name: "inf restoreMs", cfg: TTFTEstimatorConfig{PrefillCostCurve: linearCurve(), RestoreMs: math.Inf(1)}, wantErr: "restoreMs"},
		{name: "negative handoffMs", cfg: TTFTEstimatorConfig{PrefillCostCurve: linearCurve(), HandoffMs: -0.5}, wantErr: "handoffMs"},
		{name: "nan handoffMs", cfg: TTFTEstimatorConfig{PrefillCostCurve: linearCurve(), HandoffMs: math.NaN()}, wantErr: "handoffMs"},
		{name: "inf handoffMs", cfg: TTFTEstimatorConfig{PrefillCostCurve: linearCurve(), HandoffMs: math.Inf(1)}, wantErr: "handoffMs"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			err := tc.cfg.validate()
			if tc.wantErr != "" {
				require.ErrorContains(t, err, tc.wantErr)
			} else {
				require.NoError(t, err)
			}
		})
	}
}

func TestTTFTEstimator_RestoreMsOffGPUConfirmedOnly(t *testing.T) {
	p, _ := newConfiguredProducer(t, "ttft-restore", Config{
		TTFTEstimator: &TTFTEstimatorConfig{
			PrefillCostCurve: linearCurve(),
			RestoreMs:        150,
		},
		TTFTPredictionMetrics: &TTFTPredictionMetricsConfig{},
	})

	prefillWork := func(ep fwksched.Endpoint, inputTokens int64) float64 {
		return p.prefillWorkSeconds(ep, uncachedInputTokens(ep, inputTokens, p.prefixMatchInfoDK), inputTokens)
	}

	// 1. Confirmed blocks in CPU tier -> charges restoreMs (0.15 s) on top of
	// tau(64, 64): 4 of 8 blocks (64 of 128 tokens) cached on CPU -> u=64, tau=0.064 s.
	epCPU := newStubSchedulingEndpoint("ep-cpu")
	epCPU.Put(attrprefix.PrefixCacheMatchInfoDataKey,
		attrprefix.NewPrefixCacheMatchInfo(4, 8, 16).
			WithCachedBlockCount(4).
			WithConfirmedCachedBlockCount(4).
			WithCachedBlocksByTier(map[string]int{kvcache.GPUTier: 2, kvcache.CPUTier: 2}))
	assert.InDelta(t, 0.064+0.150, prefillWork(epCPU, 128), 1e-9)

	// 2. All confirmed blocks in GPU tier -> no restoreMs penalty.
	epGPU := newStubSchedulingEndpoint("ep-gpu")
	epGPU.Put(attrprefix.PrefixCacheMatchInfoDataKey,
		attrprefix.NewPrefixCacheMatchInfo(4, 8, 16).
			WithCachedBlockCount(4).
			WithConfirmedCachedBlockCount(4).
			WithCachedBlocksByTier(map[string]int{kvcache.GPUTier: 4}))
	assert.InDelta(t, 0.064, prefillWork(epGPU, 128), 1e-9)

	// 3. No tier data -> no restoreMs penalty.
	epNoTier := newStubSchedulingEndpoint("ep-notier")
	epNoTier.Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(4, 8, 16))
	assert.InDelta(t, 0.064, prefillWork(epNoTier, 128), 1e-9)

	// 4. Speculative-only blocks beyond GPU tier -> confirmed == gpuBlocks, no restoreMs.
	epSpec := newStubSchedulingEndpoint("ep-spec")
	epSpec.Put(attrprefix.PrefixCacheMatchInfoDataKey,
		attrprefix.NewPrefixCacheMatchInfo(4, 8, 16).
			WithCachedBlockCount(4).
			WithConfirmedCachedBlockCount(2).
			WithCachedBlocksByTier(map[string]int{kvcache.GPUTier: 2, kvcache.SpeculativeTier: 2}))
	assert.InDelta(t, 0.064, prefillWork(epSpec, 128), 1e-9)
}

// HandoffMs is added to each request's predicted TTFT (pwlOwn) without entering
// the serial prefill ledger, so queued requests do not pay handoffMs multiple times.
func TestTTFTEstimator_HandoffMsDoesNotMultiplyInQueue(t *testing.T) {
	p, _ := newConfiguredProducer(t, "ttft-handoff", Config{
		TTFTEstimator: &TTFTEstimatorConfig{
			PrefillCostCurve: linearCurve(), // 1 ms per token
			HandoffMs:        200,
		},
		TTFTPredictionMetrics: &TTFTPredictionMetricsConfig{},
	})
	ep := newStubSchedulingEndpoint("ep")
	reqA := dispatch(t, p, "a", 1000, ep) // work = 1.0 s, handoff = 0.2 s
	reqB := dispatch(t, p, "b", 1000, ep) // backlog = 1.0 s (not 1.2 s), own = 1.2 s

	dA, err := readDispatch(p, reqA.RequestID)
	require.NoError(t, err)
	assert.InDelta(t, 0.0, dA.pwlLedgerBacklogSeconds, 1e-9)
	assert.InDelta(t, 1.2, dA.pwlOwnSeconds, 1e-9)

	dB, err := readDispatch(p, reqB.RequestID)
	require.NoError(t, err)
	assert.InDelta(t, 1.0, dB.pwlLedgerBacklogSeconds, 1e-9, "handoffMs must not inflate serial ledger backlog")
	assert.InDelta(t, 1.2, dB.pwlOwnSeconds, 1e-9)
}

func TestTTFTEstimator_EstimatedTTFTWithRestoreAndHandoff(t *testing.T) {
	p, _ := newConfiguredProducer(t, "ttft-est-restore-handoff", Config{
		TTFTEstimator: &TTFTEstimatorConfig{
			PrefillCostCurve:     linearCurve(), // 1 ms per token
			RestoreMs:            150,
			HandoffMs:            200,
			PublishEstimatedTTFT: true,
			Scoreboard:           &ScoreboardConfig{Slots: 4, TPOTMs: 10},
		},
	})
	epCPU := newStubSchedulingEndpoint("ep-cpu")
	epCPU.Put(attrprefix.PrefixCacheMatchInfoDataKey,
		attrprefix.NewPrefixCacheMatchInfo(4, 8, 16).
			WithCachedBlockCount(4).
			WithConfirmedCachedBlockCount(4).
			WithCachedBlocksByTier(map[string]int{kvcache.GPUTier: 2, kvcache.CPUTier: 2}))

	// Idle endpoint: u = 64 -> tau = 0.064 s, restore = 0.150 s, handoff = 0.200 s.
	// Wait (Seconds - OwnSeconds) must stay 0 on an idle endpoint.
	est := p.estimatedTTFT(epCPU, 128)
	assert.InDelta(t, 0.064+0.150+0.200, est.Seconds, 1e-9)
	assert.InDelta(t, 0.064+0.150+0.200, est.OwnSeconds, 1e-9)
	assert.InDelta(t, 0.0, est.Seconds-est.OwnSeconds, 1e-9)

	// After dispatching a 1000-token request (work = 1.0 s, handoff = 0.2 s),
	// a second request sees 1.0 s wait (not 1.2 s) plus its own work + restore + handoff.
	epQueue := newStubSchedulingEndpoint("ep-queue")
	dispatch(t, p, "q1", 1000, epQueue)
	estQueued := p.estimatedTTFT(epQueue, 1000)
	assert.InDelta(t, 1.0+1.0+0.2, estQueued.Seconds, 1e-6)
	assert.InDelta(t, 1.0+0.2, estQueued.OwnSeconds, 1e-6)
}
