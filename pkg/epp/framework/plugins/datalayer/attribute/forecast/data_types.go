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

// Package forecast holds the endpoint attribute for the TTFT forecast an
// engine publishes about itself.
package forecast

import (
	"slices"
	"sort"
	"time"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

// ExtractorType is the plugin type for the TTFT forecast extractor.
const ExtractorType = "ttft-forecast-extractor"

// TTFTForecastDataKey identifies the per-endpoint TTFT forecast published by
// the TTFT forecast extractor.
var TTFTForecastDataKey = plugin.NewDataKey("TTFTForecast", ExtractorType)

// Curve is the forecast for requests with one cached-prefix length: seconds
// to first token over the prompt tokens the engine would have to compute.
type Curve struct {
	CachedTokens int
	// NewTokens holds the knots in ascending order. Seconds and IdleSeconds
	// are aligned with it.
	NewTokens []int
	// Seconds is the forecast for a request arriving at the time of the read.
	Seconds []float64
	// IdleSeconds is the same request on the engine with nothing queued.
	IdleSeconds []float64
}

// TTFTForecast is an engine's own forecast of seconds to first token, as read
// from its metrics endpoint.
type TTFTForecast struct {
	// ReadAt is when the forecast was read.
	ReadAt time.Time
	// Curves are ordered by ascending CachedTokens.
	Curves []Curve
	// RestoreSeconds is the time a request waits for the engine to load its
	// prefix from another KV tier before it can be scheduled.
	RestoreSeconds float64
	// BusyShare is the share of recent time the engine had a step in flight.
	BusyShare float64
}

// At returns the forecast and the idle-engine time for a request with the
// given new and cached prompt tokens. It interpolates linearly between knots
// and between the curves of the two nearest cached-prefix lengths, and holds
// the end values outside the published range.
func (f *TTFTForecast) At(newTokens, cachedTokens int) (seconds, idle float64, ok bool) {
	if f == nil || len(f.Curves) == 0 {
		return 0, 0, false
	}
	i := sort.Search(len(f.Curves), func(i int) bool { return f.Curves[i].CachedTokens >= cachedTokens })
	if i == 0 {
		return f.Curves[0].at(newTokens)
	}
	if i == len(f.Curves) {
		return f.Curves[i-1].at(newTokens)
	}
	lo, hi := &f.Curves[i-1], &f.Curves[i]
	s0, i0, ok0 := lo.at(newTokens)
	s1, i1, ok1 := hi.at(newTokens)
	if !ok0 || !ok1 {
		return 0, 0, false
	}
	w := float64(cachedTokens-lo.CachedTokens) / float64(hi.CachedTokens-lo.CachedTokens)
	return s0 + (s1-s0)*w, i0 + (i1-i0)*w, true
}

func (c *Curve) at(newTokens int) (seconds, idle float64, ok bool) {
	n := len(c.NewTokens)
	if n == 0 {
		return 0, 0, false
	}
	i := sort.SearchInts(c.NewTokens, newTokens)
	if i == 0 {
		return c.Seconds[0], c.IdleSeconds[0], true
	}
	if i == n {
		return c.Seconds[n-1], c.IdleSeconds[n-1], true
	}
	w := float64(newTokens-c.NewTokens[i-1]) / float64(c.NewTokens[i]-c.NewTokens[i-1])
	return c.Seconds[i-1] + (c.Seconds[i]-c.Seconds[i-1])*w,
		c.IdleSeconds[i-1] + (c.IdleSeconds[i]-c.IdleSeconds[i-1])*w, true
}

// Clone returns an independent copy of the forecast.
func (f *TTFTForecast) Clone() fwkdl.Cloneable {
	if f == nil {
		return nil
	}
	cp := *f
	cp.Curves = make([]Curve, len(f.Curves))
	for i, c := range f.Curves {
		cp.Curves[i] = Curve{
			CachedTokens: c.CachedTokens,
			NewTokens:    slices.Clone(c.NewTokens),
			Seconds:      slices.Clone(c.Seconds),
			IdleSeconds:  slices.Clone(c.IdleSeconds),
		}
	}
	return &cp
}
