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

package ttftforecast

import (
	"context"
	"encoding/json"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrforecast "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/forecast"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	"github.com/llm-d/llm-d-router/pkg/kvcache"
)

const blockSize = 1000

var start = time.Unix(1000, 0)

// linear returns a forecast read at `start` whose time grows by one second
// per 10,000 new tokens: `wait` seconds of queue plus 0.5 s for the request's
// own first step.
func linear(wait float64) *attrforecast.TTFTForecast {
	knots := []int{0, 100000}
	return &attrforecast.TTFTForecast{
		ReadAt: start,
		Curves: []attrforecast.Curve{{
			CachedTokens: 0,
			NewTokens:    knots,
			Seconds:      []float64{wait + 0.5, wait + 10.5},
			IdleSeconds:  []float64{0.5, 10.5},
		}},
	}
}

func newScorer(costWeight float64, now time.Time) *Scorer {
	s := New("test", "", costWeight, 2*time.Second)
	s.now = func() time.Time { return now }
	return s
}

func endpoint(s *Scorer, name string, forecast *attrforecast.TTFTForecast, match *attrprefix.PrefixCacheMatchInfo) fwksched.Endpoint {
	ep := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: name}}, &fwkdl.Metrics{}, nil)
	if forecast != nil {
		ep.Put(attrforecast.TTFTForecastDataKey, forecast)
	}
	if match != nil {
		ep.Put(s.prefixMatchDataKey, match)
	}
	return ep
}

// match describes a 20,000-token prompt of which the endpoint holds `cached`
// blocks.
func match(cached int) *attrprefix.PrefixCacheMatchInfo {
	return attrprefix.NewPrefixCacheMatchInfo(cached, 20, blockSize)
}

func send(t *testing.T, s *Scorer, ep fwksched.Endpoint) {
	t.Helper()
	require.NoError(t, s.PreRequest(context.Background(), &fwksched.InferenceRequest{}, &fwksched.SchedulingResult{
		ProfileResults: map[string]*fwksched.ProfileRunResult{"default": {TargetEndpoints: []fwksched.Endpoint{ep}}},
	}))
}

func TestPricedSeconds(t *testing.T) {
	t.Run("reads the curve at the endpoint's new tokens", func(t *testing.T) {
		s := newScorer(0, start)
		// 20,000 new tokens: 2 s of compute on top of the 0.5 s first step.
		_, v, ok := s.pricedSeconds(endpoint(s, "cold", linear(1), match(0)), nil, start)
		require.True(t, ok)
		assert.InDelta(t, 3.5, v, 1e-9)
		// 15 of 20 blocks held: 5,000 new tokens.
		_, v, ok = s.pricedSeconds(endpoint(s, "warm", linear(1), match(15)), nil, start)
		require.True(t, ok)
		assert.InDelta(t, 2.0, v, 1e-9)
	})

	t.Run("queued work drains with the age of the read, own compute does not", func(t *testing.T) {
		s := newScorer(0, start)
		ep := endpoint(s, "a", linear(1), match(15))
		_, v, _ := s.pricedSeconds(ep, nil, start.Add(400*time.Millisecond))
		assert.InDelta(t, 1.6, v, 1e-9)
		_, v, _ = s.pricedSeconds(ep, nil, start.Add(1900*time.Millisecond))
		assert.InDelta(t, 1.0, v, 1e-9, "the idle-engine time is the least it comes down to")
	})

	t.Run("adds what this router sent after the read", func(t *testing.T) {
		now := start.Add(100 * time.Millisecond)
		s := newScorer(0, now)
		ep := endpoint(s, "a", linear(0), match(15))
		_, before, _ := s.pricedSeconds(ep, nil, now)
		send(t, s, ep)
		_, after, _ := s.pricedSeconds(ep, nil, now)
		// The 5,000 new tokens just sent are 0.5 s of work ahead of the
		// request, less the 0.1 s since the read.
		assert.InDelta(t, 0.4, after-before, 1e-9)

		// A later read includes them.
		fresh := linear(0.5)
		fresh.ReadAt = now.Add(50 * time.Millisecond)
		_, v, _ := s.pricedSeconds(endpoint(s, "a", fresh, match(15)), nil, fresh.ReadAt)
		assert.InDelta(t, 1.5, v, 1e-9)
	})

	t.Run("adds the restore time when confirmed blocks are outside GPU memory", func(t *testing.T) {
		s := newScorer(0, start)
		forecast := linear(0)
		forecast.RestoreSeconds = 0.8
		onGPU := match(15).WithCachedBlocksByTier(map[string]int{kvcache.GPUTier: 15})
		_, v, _ := s.pricedSeconds(endpoint(s, "gpu", forecast, onGPU), nil, start)
		assert.InDelta(t, 1.0, v, 1e-9)
		onCPU := match(15).WithCachedBlocksByTier(map[string]int{kvcache.GPUTier: 4, "cpu": 15})
		_, v, _ = s.pricedSeconds(endpoint(s, "cpu", forecast, onCPU), nil, start)
		assert.InDelta(t, 1.8, v, 1e-9)
		speculative := match(15).WithConfirmedCachedBlockCount(4).
			WithCachedBlocksByTier(map[string]int{kvcache.GPUTier: 4, attrprefix.SpeculativeTierKey: 15})
		_, v, _ = s.pricedSeconds(endpoint(s, "speculative", forecast, speculative), nil, start)
		assert.InDelta(t, 1.0, v, 1e-9)
	})

	t.Run("prices the delay caused to later arrivals", func(t *testing.T) {
		s := newScorer(1, start)
		forecast := linear(1)
		forecast.BusyShare = 0.5
		ep := endpoint(s, "a", forecast, match(15))
		for range 20 {
			send(t, s, ep)
		}
		// A later read includes the 20 dispatches made at `start`.
		later := linear(1)
		later.BusyShare = 0.5
		later.ReadAt = start.Add(time.Millisecond)
		own, idle, rate := 2.0, 1.0, 1.0
		_, v, ok := s.pricedSeconds(endpoint(s, "a", later, match(15)), nil, later.ReadAt)
		require.True(t, ok)
		assert.InDelta(t, own+rate/(1-0.5)*(idle*(own-idle)+idle*idle/2), v, 1e-3)
	})

	t.Run("an old read is credited with no more than maxAge of drain", func(t *testing.T) {
		s := newScorer(0, start)
		// 5 s of queue, 0.5 s of compute and the 0.5 s first step.
		ep := endpoint(s, "silent", linear(5), match(15))
		_, v, ok := s.pricedSeconds(ep, nil, start.Add(3*time.Second))
		require.True(t, ok)
		assert.InDelta(t, 4.0, v, 1e-9)
		_, v, _ = s.pricedSeconds(ep, nil, start.Add(time.Minute))
		assert.InDelta(t, 4.0, v, 1e-9)
		// What the router sends meanwhile stays ahead of the request.
		s.now = func() time.Time { return start.Add(3 * time.Second) }
		send(t, s, ep)
		_, v, _ = s.pricedSeconds(ep, nil, start.Add(time.Minute))
		assert.InDelta(t, 4.5, v, 1e-9)
		// An engine without a curve has no queue to hold on to.
		_, _, ok = s.pricedSeconds(endpoint(s, "fresh", &attrforecast.TTFTForecast{ReadAt: start}, match(0)), linear(0), start.Add(3*time.Second))
		assert.False(t, ok)
	})

	t.Run("no usable forecast", func(t *testing.T) {
		s := newScorer(1, start)
		_, _, ok := s.pricedSeconds(endpoint(s, "none", nil, match(15)), nil, start)
		assert.False(t, ok)
		_, _, ok = s.pricedSeconds(endpoint(s, "empty", &attrforecast.TTFTForecast{ReadAt: start}, match(15)), nil, start)
		assert.False(t, ok)
	})

	t.Run("an engine without a curve is scored on a peer's idle curve", func(t *testing.T) {
		s := newScorer(0, start)
		fresh := endpoint(s, "fresh", &attrforecast.TTFTForecast{ReadAt: start}, match(0))
		_, v, ok := s.pricedSeconds(fresh, linear(3), start)
		require.True(t, ok)
		assert.InDelta(t, 2.5, v, 1e-9, "the peer's queue is not the endpoint's")
		send(t, s, fresh)
		_, v, _ = s.pricedSeconds(fresh, linear(3), start)
		assert.InDelta(t, 4.5, v, 1e-9, "the 20,000 tokens this router sent it are ahead of the request")
	})
}

func TestScore(t *testing.T) {
	s := newScorer(0, start)
	holder := endpoint(s, "holder", linear(0.2), match(15))      // 1.2 s
	queued := endpoint(s, "holder-queued", linear(3), match(15)) // 4.0 s
	cold := endpoint(s, "cold", linear(0), match(0))             // 2.5 s
	silent := endpoint(s, "no-forecast", nil, match(20))

	scores := s.Score(context.Background(), &fwksched.InferenceRequest{}, []fwksched.Endpoint{holder, queued, cold, silent})
	assert.InDelta(t, 1.0, scores[holder], 1e-9)
	assert.InDelta(t, 0.0, scores[queued], 1e-9, "a holder whose queue costs more than recomputing elsewhere loses")
	assert.InDelta(t, (4.0-2.5)/(4.0-1.2), scores[cold], 1e-9)
	assert.NotContains(t, scores, silent)

	fresh := endpoint(s, "no-curve-yet", &attrforecast.TTFTForecast{ReadAt: start}, match(0)) // 2.5 s on a peer's idle curve
	scores = s.Score(context.Background(), &fwksched.InferenceRequest{}, []fwksched.Endpoint{fresh, holder, queued})
	assert.InDelta(t, (4.0-2.5)/(4.0-1.2), scores[fresh], 1e-9)

	scores = s.Score(context.Background(), &fwksched.InferenceRequest{}, []fwksched.Endpoint{holder})
	assert.Equal(t, 1.0, scores[holder])
}

func TestDispatchesAreForgotten(t *testing.T) {
	now := start
	s := newScorer(1, now)
	s.now = func() time.Time { return now }
	a := endpoint(s, "a", linear(0), match(15))
	b := endpoint(s, "b", linear(0), match(15))
	send(t, s, a)
	now = now.Add(4 * time.Minute)
	send(t, s, b)
	assert.NotContains(t, s.dispatched, endpointID(a))
	assert.Len(t, s.dispatched[endpointID(b)].recent, 1)
}

func TestFactory(t *testing.T) {
	p, err := Factory("forecast", nil, nil)
	require.NoError(t, err)
	s := p.(*Scorer)
	assert.Equal(t, defaultCostWeight, s.costWeight)
	assert.Equal(t, 2*time.Second, s.maxAge)

	p, err = Factory("forecast", json.NewDecoder(strings.NewReader(`{"costWeight": 0, "maxAgeSeconds": 0.5}`)), nil)
	require.NoError(t, err)
	s = p.(*Scorer)
	assert.Zero(t, s.costWeight)
	assert.Equal(t, 500*time.Millisecond, s.maxAge)

	_, err = Factory("forecast", json.NewDecoder(strings.NewReader(`{"costWeight": -1}`)), nil)
	assert.Error(t, err)
	_, err = Factory("forecast", json.NewDecoder(strings.NewReader(`{"maxAgeSeconds": 0}`)), nil)
	assert.Error(t, err)
}
