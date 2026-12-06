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

// Package ttftforecast scores endpoints by the seconds to first token each
// engine forecasts for the request.
package ttftforecast

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"sync"
	"time"

	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrforecast "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/forecast"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	"github.com/llm-d/llm-d-router/pkg/kvcache"
)

const (
	ScorerType = "ttft-forecast-scorer"

	defaultCostWeight    = 1.0
	defaultMaxAgeSeconds = 2.0

	// rateWindow is the time constant of the per-endpoint dispatch rate.
	rateWindow = 20 * time.Second
	// sentWindow bounds how long a dispatch is kept to be added to a forecast
	// read before it. It only has to exceed the oldest forecast still scored.
	sentWindow = 5 * time.Second
	// maxBusyShare keeps the price finite on an engine that is always busy.
	maxBusyShare = 0.9
	pruneEvery   = time.Minute
)

// Config holds the configuration for the Scorer.
type Config struct {
	// PrefixMatchInfoProducerName names the producer of the PrefixCacheMatchInfo
	// the scorer reads the request's cached and new tokens from.
	PrefixMatchInfoProducerName string `json:"prefixMatchInfoProducerName,omitempty"`
	// CostWeight scales the price of the delay the request's compute causes to
	// later arrivals on the endpoint. 0 scores by the request's own forecast.
	// Defaults to 1.
	CostWeight *float64 `json:"costWeight,omitempty"`
	// MaxAgeSeconds is the oldest forecast the scorer uses. An endpoint whose
	// forecast is older is left unscored. Defaults to 2.
	MaxAgeSeconds float64 `json:"maxAgeSeconds,omitempty"`
}

var (
	_ fwksched.Scorer          = &Scorer{}
	_ fwkplugin.ConsumerPlugin = &Scorer{}
	_ fwkrh.PreRequest         = &Scorer{}
)

// Scorer ranks endpoints by forecast seconds to first token. Each engine
// publishes the forecast as a curve over the prompt tokens it would have to
// compute; the scorer reads the curve at the request's new tokens on that
// endpoint, corrects it for what happened since the read, and adds the delay
// the request would cause to later arrivals.
type Scorer struct {
	typedName          fwkplugin.TypedName
	prefixMatchDataKey fwkplugin.DataKey
	costWeight         float64
	maxAge             time.Duration
	now                func() time.Time

	mu         sync.Mutex
	dispatched map[string]*dispatches
	prunedAt   time.Time
}

// dispatches is what this router sent to one endpoint recently.
type dispatches struct {
	recent []dispatch
	// rate is requests per second, decayed exponentially over rateWindow as
	// of rateAt.
	rate   float64
	rateAt time.Time
}

type dispatch struct {
	at        time.Time
	newTokens int
}

// Factory instantiates a ttft-forecast-scorer plugin from configuration.
func Factory(name string, params *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
	cfg := Config{MaxAgeSeconds: defaultMaxAgeSeconds}
	if params != nil {
		if err := params.Decode(&cfg); err != nil {
			return nil, fmt.Errorf("failed to decode %s parameters: %w", ScorerType, err)
		}
	}
	costWeight := defaultCostWeight
	if cfg.CostWeight != nil {
		costWeight = *cfg.CostWeight
	}
	if costWeight < 0 {
		return nil, fmt.Errorf("costWeight must not be negative, got %f", costWeight)
	}
	if cfg.MaxAgeSeconds <= 0 {
		return nil, fmt.Errorf("maxAgeSeconds must be positive, got %f", cfg.MaxAgeSeconds)
	}
	return New(name, cfg.PrefixMatchInfoProducerName, costWeight, time.Duration(cfg.MaxAgeSeconds*float64(time.Second))), nil
}

// New returns a Scorer.
func New(name, prefixMatchInfoProducerName string, costWeight float64, maxAge time.Duration) *Scorer {
	return &Scorer{
		typedName:          fwkplugin.TypedName{Type: ScorerType, Name: name},
		prefixMatchDataKey: attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(prefixMatchInfoProducerName),
		costWeight:         costWeight,
		maxAge:             maxAge,
		now:                time.Now,
		dispatched:         map[string]*dispatches{},
	}
}

func (s *Scorer) TypedName() fwkplugin.TypedName {
	return s.typedName
}

// Category returns Balance: the forecast carries both the prefix an endpoint
// holds, as fewer new tokens, and the endpoint's queue.
func (s *Scorer) Category() fwksched.ScorerCategory {
	return fwksched.Balance
}

// Consumes declares the engine forecast and the prefix match the scorer reads.
func (s *Scorer) Consumes() fwkplugin.DataDependencies {
	return fwkplugin.DataDependencies{
		Required: map[fwkplugin.DataKey]any{
			attrforecast.TTFTForecastDataKey: attrforecast.TTFTForecast{},
			s.prefixMatchDataKey:             attrprefix.PrefixCacheMatchInfo{},
		},
	}
}

// Score scores each endpoint by its priced forecast in seconds, min-max
// normalized: the lowest scores 1, the highest 0, and equal values score 1.
// Endpoints without a usable forecast are left unscored.
func (s *Scorer) Score(ctx context.Context, _ *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) map[fwksched.Endpoint]float64 {
	now := s.now()
	seconds := make(map[fwksched.Endpoint]float64, len(endpoints))
	own := make(map[string]float64, len(endpoints))
	lowest, highest := math.Inf(1), math.Inf(-1)
	peer := s.peerForecast(endpoints, now)
	for _, endpoint := range endpoints {
		forecast, priced, ok := s.pricedSeconds(endpoint, peer, now)
		if !ok {
			continue
		}
		seconds[endpoint] = priced
		own[endpointID(endpoint)] = forecast
		lowest, highest = math.Min(lowest, priced), math.Max(highest, priced)
	}
	if v := log.FromContext(ctx).V(logging.DEBUG); v.Enabled() {
		v.Info("Forecast seconds to first token by endpoint", "seconds", own)
	}
	scores := make(map[fwksched.Endpoint]float64, len(seconds))
	for endpoint, v := range seconds {
		if highest == lowest {
			scores[endpoint] = 1.0
			continue
		}
		scores[endpoint] = (highest - v) / (highest - lowest)
	}
	return scores
}

// peerForecast returns the forecast of the first endpoint that has a fresh
// one with curves, or nil.
func (s *Scorer) peerForecast(endpoints []fwksched.Endpoint, now time.Time) *attrforecast.TTFTForecast {
	for _, endpoint := range endpoints {
		if f := endpointForecast(endpoint); f != nil && len(f.Curves) > 0 && now.Sub(f.ReadAt) <= s.maxAge {
			return f
		}
	}
	return nil
}

// pricedSeconds returns the request's forecast seconds to first token on the
// endpoint, and that forecast plus the delay the request would cause to later
// arrivals there.
//
// An engine publishes no curve until it has timed enough of its own steps.
// Such an endpoint is taken as an engine holding only what this router sent
// it recently, on the idle-engine curve of peer, so that it receives the
// traffic it needs to publish a forecast. Without a peer, or once that state
// is older than maxAge, it is left unscored.
func (s *Scorer) pricedSeconds(endpoint fwksched.Endpoint, peer *attrforecast.TTFTForecast, now time.Time) (forecastSeconds, priced float64, ok bool) {
	forecast := endpointForecast(endpoint)
	if forecast == nil {
		return 0, 0, false
	}
	age := now.Sub(forecast.ReadAt)
	if len(forecast.Curves) == 0 {
		if peer == nil || age > s.maxAge {
			return 0, 0, false
		}
		newTokens, cachedTokens, _ := s.requestTokens(endpoint)
		sent, rate := s.sentSince(endpoint, now.Add(-sentWindow), now)
		_, idle, _ := peer.At(newTokens, cachedTokens)
		_, own, _ := peer.At(newTokens+sent, cachedTokens)
		return own, own + s.costWeight*rate*(idle*(own-idle)+idle*idle/2), true
	}
	newTokens, cachedTokens, restores := s.requestTokens(endpoint)
	sentSince, rate := s.sentSince(endpoint, forecast.ReadAt, now)

	queued, _, ok := forecast.At(newTokens+sentSince, cachedTokens)
	if !ok {
		return 0, 0, false
	}
	_, idle, _ := forecast.At(newTokens, cachedTokens)
	// The engine has worked for `age` since the read, so queued work has
	// drained by that much. The request's own compute has not. An engine
	// whose forecast stops arriving gives no sign of progress: its queue is
	// credited with at most maxAge of drain, and what this router keeps
	// sending it stays ahead of the request.
	own := math.Max(idle, queued-min(age, s.maxAge).Seconds())
	if restores {
		own += forecast.RestoreSeconds
	}
	// Everyone who arrives before the engine next goes idle waits `idle`
	// longer: the single-server queue result for the delay caused to others.
	wait := own - idle
	busy := math.Min(forecast.BusyShare, maxBusyShare)
	return own, own + s.costWeight*rate/(1-busy)*(idle*wait+idle*idle/2), true
}

// requestTokens returns the prompt tokens the endpoint would compute for the
// request, the tokens it holds, and whether part of what it holds is outside
// GPU memory and has to be restored first.
func (s *Scorer) requestTokens(endpoint fwksched.Endpoint) (newTokens, cachedTokens int, restores bool) {
	v, ok := endpoint.Get(s.prefixMatchDataKey)
	if !ok {
		return 0, 0, false
	}
	info, ok := v.(*attrprefix.PrefixCacheMatchInfo)
	if !ok || info == nil {
		return 0, 0, false
	}
	cached := min(info.CachedBlockCount(), info.TotalBlocks())
	blockSize := info.BlockSizeTokens()
	if byTier := info.CachedBlocksByTier(); byTier != nil {
		restores = info.ConfirmedCachedBlockCount() > byTier[kvcache.GPUTier]
	}
	return (info.TotalBlocks() - cached) * blockSize, cached * blockSize, restores
}

// sentSince returns the new tokens this router dispatched to the endpoint
// after `since`, which a forecast read at `since` does not include, and the
// router's current dispatch rate to the endpoint in requests per second.
func (s *Scorer) sentSince(endpoint fwksched.Endpoint, since, now time.Time) (tokens int, rate float64) {
	s.mu.Lock()
	defer s.mu.Unlock()
	d := s.dispatched[endpointID(endpoint)]
	if d == nil {
		return 0, 0
	}
	for _, sent := range d.recent {
		if sent.at.After(since) {
			tokens += sent.newTokens
		}
	}
	return tokens, d.rate * decay(now.Sub(d.rateAt))
}

// PreRequest records the dispatch to each profile's first target endpoint.
func (s *Scorer) PreRequest(_ context.Context, _ *fwksched.InferenceRequest, result *fwksched.SchedulingResult) error {
	if result == nil {
		return nil
	}
	now := s.now()
	for _, profileResult := range result.ProfileResults {
		if profileResult == nil || len(profileResult.TargetEndpoints) == 0 {
			continue
		}
		endpoint := profileResult.TargetEndpoints[0]
		if endpoint == nil || endpoint.GetMetadata() == nil || endpointForecast(endpoint) == nil {
			continue
		}
		newTokens, _, _ := s.requestTokens(endpoint)
		s.record(endpointID(endpoint), newTokens, now)
	}
	return nil
}

func (s *Scorer) record(id string, newTokens int, now time.Time) {
	s.mu.Lock()
	defer s.mu.Unlock()
	d := s.dispatched[id]
	if d == nil {
		d = &dispatches{}
		s.dispatched[id] = d
	}
	keep := d.recent[:0]
	for _, sent := range d.recent {
		if now.Sub(sent.at) < sentWindow {
			keep = append(keep, sent)
		}
	}
	keep = append(keep, dispatch{at: now, newTokens: newTokens})
	d.recent = keep
	d.rate = d.rate*decay(now.Sub(d.rateAt)) + 1/rateWindow.Seconds()
	d.rateAt = now

	if now.Sub(s.prunedAt) > pruneEvery {
		s.prunedAt = now
		for other, od := range s.dispatched {
			if now.Sub(od.rateAt) > 10*rateWindow {
				delete(s.dispatched, other)
			}
		}
	}
}

func decay(elapsed time.Duration) float64 {
	return math.Exp(-elapsed.Seconds() / rateWindow.Seconds())
}

func endpointForecast(endpoint fwksched.Endpoint) *attrforecast.TTFTForecast {
	v, ok := endpoint.Get(attrforecast.TTFTForecastDataKey)
	if !ok {
		return nil
	}
	forecast, _ := v.(*attrforecast.TTFTForecast)
	return forecast
}

func endpointID(endpoint fwksched.Endpoint) string {
	if md := endpoint.GetMetadata(); md != nil {
		return md.ID.String()
	}
	return ""
}
