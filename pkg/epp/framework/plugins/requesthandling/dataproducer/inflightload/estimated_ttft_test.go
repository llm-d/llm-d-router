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
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrlatency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/latency"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	latencyscorer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/latency"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/tokenload"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
)

func estimatedTTFT(t *testing.T, p *InFlightLoadProducer, e fwksched.Endpoint) float64 {
	t.Helper()
	raw, ok := e.Get(p.estimatedTTFTDk)
	require.True(t, ok, "EstimatedTTFT not published")
	est, ok := raw.(*attrconcurrency.EstimatedTTFT)
	require.True(t, ok)
	return est.Seconds
}

func lpi(t *testing.T, p *InFlightLoadProducer, e fwksched.Endpoint) *attrlatency.LatencyPredictionInfo {
	t.Helper()
	raw, ok := e.Get(p.lpiDk)
	require.True(t, ok, "LatencyPredictionInfo not published")
	info, ok := raw.(*attrlatency.LatencyPredictionInfo)
	require.True(t, ok)
	return info
}

// Produce publishes per-endpoint pending prefill time plus the request's own
// tau with that endpoint's cached prefix.
func TestPublishEstimatedTTFT_PerEndpoint(t *testing.T) {
	curve := &PrefillCostCurveConfig{
		OverheadSeconds: 0.01, SecondsPerToken: 0.001,
		Knots: []int64{1000}, SlopeIncrements: []float64{0.001},
	}
	p, _ := newConfiguredProducer(t, "est-ttft-per-endpoint", Config{
		TTFTEstimator: &TTFTEstimatorConfig{
			PrefillCostCurve:     curve,
			PublishEstimatedTTFT: true,
		},
	})
	busy := newStubSchedulingEndpoint("busy")
	cached := newStubSchedulingEndpoint("cached")
	idle := newStubSchedulingEndpoint("idle")
	dispatch(t, p, "pending", 2000, busy)

	cached.Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(24, 25, 4))
	req := makeTokenRequest("r", 100)
	require.NoError(t, p.Produce(context.Background(), req, []fwksched.Endpoint{busy, cached, idle}))

	assert.InDelta(t, 3.01+0.11, estimatedTTFT(t, p, busy), 1e-6)
	assert.InDelta(t, 0.014, estimatedTTFT(t, p, cached), 1e-6)
	assert.InDelta(t, 0.11, estimatedTTFT(t, p, idle), 1e-6)
	assert.Contains(t, p.Produces(), p.estimatedTTFTDk)
}

// Off by default: neither attribute is published or declared in Produces.
func TestPublishEstimatedTTFT_Off(t *testing.T) {
	p, _ := newConfiguredProducer(t, "est-ttft-off", Config{
		TTFTEstimator: &TTFTEstimatorConfig{PrefillCostCurve: linearCurve()},
	})
	e := newStubSchedulingEndpoint("ep")
	require.NoError(t, p.Produce(context.Background(), makeTokenRequest("r", 100), []fwksched.Endpoint{e}))
	_, ok := e.Get(p.estimatedTTFTDk)
	assert.False(t, ok)
	_, ok = e.Get(p.lpiDk)
	assert.False(t, ok)
	assert.NotContains(t, p.Produces(), p.estimatedTTFTDk)
	assert.NotContains(t, p.Produces(), p.lpiDk)
}

// A 3 s prefill dispatched at t0 is 1 s along at t0+1 s: the published estimate
// charges the 2 s left, and an early first chunk at t0+2 s re-anchors the next
// entry to t0+2 s.
func TestEstimatedTTFT_DrainsAndCorrects(t *testing.T) {
	for _, startTime := range []string{StartTimeDispatch, StartTimeEngineQueue} {
		t.Run(startTime, func(t *testing.T) {
			p, clock := newConfiguredProducer(t, "est-ttft-drain-"+startTime, Config{
				TTFTEstimator: &TTFTEstimatorConfig{
					PrefillCostCurve:     linearCurve(),
					PublishEstimatedTTFT: true,
					StartTime:            startTime,
				},
			})
			ep := newStubSchedulingEndpoint("ep")
			long := dispatch(t, p, "long", 3000, ep)
			clock.advance(1000 * time.Millisecond)

			require.NoError(t, p.Produce(context.Background(), makeTokenRequest("probe", 100), []fwksched.Endpoint{ep}))
			assert.InDelta(t, 2.1, estimatedTTFT(t, p, ep), 1e-6)

			dispatch(t, p, "short", 100, ep)
			clock.advance(1000 * time.Millisecond)
			p.ResponseBody(context.Background(), long, &fwkrh.Response{StartOfStream: true}, nil)
			require.NoError(t, p.Produce(context.Background(), makeTokenRequest("probe2", 100), []fwksched.Endpoint{ep}))
			assert.InDelta(t, 0.2, estimatedTTFT(t, p, ep), 1e-6, "0.1 s pending plus probe's own 0.1 s")
		})
	}
}

// With startTime engineQueue, Produce reconciles fresh scrapes and ignores
// scrapes older than maxScrapeAgeMs; startTime dispatch never reads scrapes.
func TestEstimatedTTFT_EngineQueue(t *testing.T) {
	for _, startTime := range []string{StartTimeDispatch, StartTimeEngineQueue} {
		t.Run(startTime, func(t *testing.T) {
			p, clock := newConfiguredProducer(t, "est-ttft-queue-"+startTime, Config{
				TTFTEstimator: &TTFTEstimatorConfig{
					PrefillCostCurve:     linearCurve(),
					PublishEstimatedTTFT: true,
					StartTime:            startTime,
				},
			})
			t0 := clock.now()
			ep := newStubSchedulingEndpoint("ep")
			dispatch(t, p, "a", 1000, ep)
			dispatch(t, p, "b", 1000, ep)
			clock.advance(500 * time.Millisecond)
			ep.metrics = &datalayer.Metrics{RunningRequestsSize: 1, WaitingQueueSize: 1, UpdateTime: clock.now()}
			require.NoError(t, p.Produce(context.Background(), makeTokenRequest("p1", 100), []fwksched.Endpoint{ep}))
			assert.InDelta(t, 1.6, estimatedTTFT(t, p, ep), 1e-6)
			l := p.ledgers.get(ep.GetMetadata().ID.String())

			clock.advance(200 * time.Millisecond)
			ep.metrics = &datalayer.Metrics{RunningRequestsSize: 0, WaitingQueueSize: 2, UpdateTime: t0.Add(650 * time.Millisecond)}
			require.NoError(t, p.Produce(context.Background(), makeTokenRequest("p2", 100), []fwksched.Endpoint{ep}))
			assert.InDelta(t, 1.4, estimatedTTFT(t, p, ep), 1e-6)
			if startTime == StartTimeEngineQueue {
				unknown, admitted, queued := l.stateCounts()
				assert.Equal(t, []int{0, 1, 1}, []int{unknown, admitted, queued})
				assert.Equal(t, 1, l.queueState().external)
			}

			// A stale scrape changes nothing.
			clock.advance(time.Second)
			ep.metrics = &datalayer.Metrics{RunningRequestsSize: 0, WaitingQueueSize: 5, UpdateTime: clock.now().Add(-time.Second)}
			require.NoError(t, p.Produce(context.Background(), makeTokenRequest("p3", 100), []fwksched.Endpoint{ep}))
			if startTime == StartTimeEngineQueue {
				assert.Equal(t, 1, l.queueState().external, "stale scrape not applied")
				assert.Equal(t, t0.Add(650*time.Millisecond), l.queueState().scrapeTime)
			} else {
				assert.True(t, l.queueState().scrapeTime.IsZero(), "dispatch never reads scrapes")
			}
		})
	}
}

// A request that ends without a first chunk leaves the ledger and restores the
// remaining estimate.
func TestEstimatedTTFT_ReleasedWithoutFirstChunk(t *testing.T) {
	p, clock := newConfiguredProducer(t, "est-ttft-abandoned", Config{
		TTFTEstimator: &TTFTEstimatorConfig{
			PrefillCostCurve:     linearCurve(),
			PublishEstimatedTTFT: true,
		},
	})
	ep := newStubSchedulingEndpoint("ep")
	long := dispatch(t, p, "long", 3000, ep)
	clock.advance(time.Second)
	p.ResponseBody(context.Background(), long, &fwkrh.Response{EndOfStream: true}, nil)

	require.NoError(t, p.Produce(context.Background(), makeTokenRequest("probe", 100), []fwksched.Endpoint{ep}))
	assert.InDelta(t, 0.1, estimatedTTFT(t, p, ep), 1e-6)
	assert.Equal(t, 0, p.ledgers.get(ep.GetMetadata().ID.String()).len())
}

// LatencyPredictionInfo carries the same estimate in ms, SLO headroom, and
// dispatched request count.
func TestPublishLatencyPredictionInfo(t *testing.T) {
	p, _ := newConfiguredProducer(t, "lpi-publish", Config{
		TTFTEstimator: &TTFTEstimatorConfig{
			PrefillCostCurve:             linearCurve(),
			PublishEstimatedTTFT:         true,
			PublishLatencyPredictionInfo: true,
		},
	})
	busy := newStubSchedulingEndpoint("busy")
	idle := newStubSchedulingEndpoint("idle")
	dispatch(t, p, "pending", 2000, busy)
	assert.Contains(t, p.Produces(), p.lpiDk)
	assert.Equal(t, "LatencyPredictionInfoDataKey/lpi-publish", p.lpiDk.String())

	t.Run("no SLO", func(t *testing.T) {
		req := makeTokenRequest("r", 100)
		require.NoError(t, p.Produce(context.Background(), req, []fwksched.Endpoint{busy, idle}))
		b := lpi(t, p, busy)
		assert.InDelta(t, 2100, b.TTFT(), 1e-6)
		assert.InDelta(t, estimatedTTFT(t, p, busy)*1000, b.TTFT(), 1e-6)
		assert.InDelta(t, -2100, b.TTFTHeadroom(), 1e-6)
		assert.False(t, b.TTFTValid())
		assert.True(t, b.TPOTValid())
		assert.Zero(t, b.TPOTHeadroom())
		assert.Equal(t, 1, b.DispatchedRequestCount())
		i := lpi(t, p, idle)
		assert.InDelta(t, 100, i.TTFT(), 1e-6)
		assert.Equal(t, 0, i.DispatchedRequestCount())
	})
	t.Run("with SLO", func(t *testing.T) {
		req := makeTokenRequest("r2", 100)
		req.Headers = map[string]string{metadata.TTFTSLOHeaderKey: "500"}
		require.NoError(t, p.Produce(context.Background(), req, []fwksched.Endpoint{busy, idle}))
		assert.InDelta(t, 500-2100, lpi(t, p, busy).TTFTHeadroom(), 1e-6)
		assert.False(t, lpi(t, p, busy).TTFTValid())
		assert.InDelta(t, 400, lpi(t, p, idle).TTFTHeadroom(), 1e-6)
		assert.True(t, lpi(t, p, idle).TTFTValid())
	})
	t.Run("deprecated header name", func(t *testing.T) {
		req := makeTokenRequest("r3", 100)
		req.Headers = map[string]string{metadata.OldTTFTSLOHeaderKey: "500"}
		require.NoError(t, p.Produce(context.Background(), req, []fwksched.Endpoint{idle}))
		assert.InDelta(t, 400, lpi(t, p, idle).TTFTHeadroom(), 1e-6)
	})
	t.Run("invalid SLO header ignored", func(t *testing.T) {
		req := makeTokenRequest("r4", 100)
		req.Headers = map[string]string{metadata.TTFTSLOHeaderKey: "-100"}
		require.NoError(t, p.Produce(context.Background(), req, []fwksched.Endpoint{idle}))
		assert.InDelta(t, -100, lpi(t, p, idle).TTFTHeadroom(), 1e-6)
	})
}

// Given the same published estimates, token-load-scorer (scoreBy: estimatedTTFT)
// and latency-scorer (ttftWeight 1, tpotWeight 0) select the same endpoint.
func TestBothScorerPathsPickTheSameEndpoint(t *testing.T) {
	const name = "both-paths"
	for _, mode := range []string{StartTimeDispatch, StartTimeEngineQueue} {
		t.Run(mode, func(t *testing.T) {
			p, clock := newConfiguredProducer(t, name+"-"+mode, Config{
				TTFTEstimator: &TTFTEstimatorConfig{
					PrefillCostCurve:             linearCurve(),
					PublishEstimatedTTFT:         true,
					PublishLatencyPredictionInfo: true,
					StartTime:                    mode,
				},
			})
			tlRaw := []byte(`{"scoreBy": "estimatedTTFT", "inFlightLoadProducerName": "` + name + "-" + mode + `"}`)
			tl, err := tokenload.TokenLoadScorerFactory("tl", json.NewDecoder(bytes.NewReader(tlRaw)), nil)
			require.NoError(t, err)
			ls := latencyscorer.NewPlugin(latencyscorer.Config{
				TTFTWeight: 1, TPOTWeight: 0, HeadroomSelectionStrategy: latencyscorer.StrategyLeast,
				LatencyPredictionInfoProducerName: name + "-" + mode,
			})

			a := newStubSchedulingEndpoint("a")
			b := newStubSchedulingEndpoint("b")
			c := newStubSchedulingEndpoint("c")
			dispatch(t, p, "ra", 3000, a)
			clock.advance(2000 * time.Millisecond)
			dispatch(t, p, "rc", 2000, c)
			clock.advance(500 * time.Millisecond)
			dispatch(t, p, "rb", 1000, b)
			eps := make([]fwksched.Endpoint, 0, 4)
			eps = append(eps, a, b, c)

			argmax := func(scores map[fwksched.Endpoint]float64) string {
				best, bestScore := "", -1.0
				for _, e := range eps {
					if s := scores[e]; s > bestScore {
						best, bestScore = e.GetMetadata().ID.Name, s
					}
				}
				return best
			}
			req := makeTokenRequest("r", 100)
			require.NoError(t, p.Produce(context.Background(), req, eps))
			// Remaining: a 0.5 s, b 1.0 s, c 1.5 s -> a wins on both paths.
			assert.Equal(t, "a", argmax(tl.(fwksched.Scorer).Score(context.Background(), req, eps)))
			assert.Equal(t, "a", argmax(ls.Score(context.Background(), req, eps)))

			d := newStubSchedulingEndpoint("d")
			eps = append(eps, d)
			require.NoError(t, p.Produce(context.Background(), makeTokenRequest("r2", 100), eps))
			assert.Equal(t, "d", argmax(tl.(fwksched.Scorer).Score(context.Background(), req, eps)))
			assert.Equal(t, "d", argmax(ls.Score(context.Background(), req, eps)))
		})
	}
}
