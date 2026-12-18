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

// Package forecast extracts the TTFT forecast an engine publishes in its
// metrics endpoint into an endpoint attribute.
package forecast

import (
	"context"
	"encoding/json"
	"fmt"
	"sort"
	"strconv"
	"time"

	dto "github.com/prometheus/client_model/go"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	attrforecast "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/forecast"
	sourcemetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/metrics"
)

const (
	forecastMetricName = "vllm:ttft_forecast_seconds"
	idleMetricName     = "vllm:ttft_forecast_idle_seconds"
	restoreMetricName  = "vllm:ttft_forecast_restore_seconds"
	busyMetricName     = "vllm:ttft_forecast_busy_share"
	ageMetricName      = "vllm:ttft_forecast_age_seconds"

	newTokensLabel    = "new_tokens"
	cachedTokensLabel = "cached_tokens" // #nosec G101 -- a Prometheus label name
)

var _ fwkplugin.ProducerPlugin = &Extractor{}

var _ fwkdl.PollingExtractor[sourcemetrics.PrometheusMetricMap] = &Extractor{}

// Extractor reads the engine's TTFT forecast gauges from a metrics scrape and
// stores them as one TTFTForecast in the endpoint's AttributeMap.
type Extractor struct {
	typedName fwkplugin.TypedName
	slot      *fwkdl.Slot[*attrforecast.TTFTForecast]
	now       func() time.Time
}

// NewExtractor returns a new TTFT forecast extractor.
func NewExtractor() *Extractor {
	return &Extractor{
		typedName: fwkplugin.TypedName{Type: attrforecast.ExtractorType, Name: attrforecast.ExtractorType},
		slot:      fwkdl.NewSlot[*attrforecast.TTFTForecast](attrforecast.TTFTForecastDataKey),
		now:       time.Now,
	}
}

// Factory instantiates a ttft-forecast-extractor plugin from configuration.
func Factory(name string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
	ext := NewExtractor()
	ext.typedName.Name = name
	return ext, nil
}

func (e *Extractor) TypedName() fwkplugin.TypedName {
	return e.typedName
}

// Produces declares the data key this extractor publishes.
func (e *Extractor) Produces() map[fwkplugin.DataKey]any {
	return map[fwkplugin.DataKey]any{attrforecast.TTFTForecastDataKey: attrforecast.TTFTForecast{}}
}

type knot struct {
	newTokens     int
	seconds, idle float64
	hasSeconds    bool
	hasIdle       bool
}

var _ sourcemetrics.FamilyReader = &Extractor{}

// MetricFamilies lists the families the extractor reads.
func (e *Extractor) MetricFamilies() []string {
	return []string{forecastMetricName, idleMetricName, restoreMetricName, busyMetricName, ageMetricName}
}

// Extract builds the endpoint's TTFTForecast from the forecast gauges. A knot
// is kept when both the forecast and the idle-engine series carry it.
func (e *Extractor) Extract(_ context.Context, in fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]) error {
	family, hasForecast := in.Payload[forecastMetricName]
	idleFamily, hasIdle := in.Payload[idleMetricName]
	// An engine that has not timed enough of its own steps publishes the curve
	// families without samples, which the text parser drops, next to the
	// unlabeled gauges. Its forecast is stored without curves so that consumers
	// can tell that state from an engine that publishes no forecast.
	_, fitting := in.Payload[busyMetricName]
	switch {
	case !hasForecast && !hasIdle && fitting:
	case !hasForecast:
		return fmt.Errorf("metric %q not found", forecastMetricName)
	case !hasIdle:
		return fmt.Errorf("metric %q not found", idleMetricName)
	}

	byCached := map[int]map[int]*knot{}
	collect := func(fam *dto.MetricFamily, set func(k *knot, v float64)) error {
		for _, m := range fam.GetMetric() {
			newTokens, cachedTokens, err := knotLabels(m)
			if err != nil {
				return fmt.Errorf("metric %q: %w", fam.GetName(), err)
			}
			g := m.GetGauge()
			if g == nil {
				return fmt.Errorf("metric %q is not a gauge", fam.GetName())
			}
			knots := byCached[cachedTokens]
			if knots == nil {
				knots = map[int]*knot{}
				byCached[cachedTokens] = knots
			}
			k := knots[newTokens]
			if k == nil {
				k = &knot{newTokens: newTokens}
				knots[newTokens] = k
			}
			set(k, g.GetValue())
		}
		return nil
	}
	if err := collect(family, func(k *knot, v float64) { k.seconds, k.hasSeconds = v, true }); err != nil {
		return err
	}
	if err := collect(idleFamily, func(k *knot, v float64) { k.idle, k.hasIdle = v, true }); err != nil {
		return err
	}

	// An engine that is slow to answer its own scrape serves the gauges it last
	// computed and publishes how old they are.
	age := time.Duration(scalarGauge(in.Payload[ageMetricName]) * float64(time.Second))
	forecast := &attrforecast.TTFTForecast{
		ReadAt:         e.now().Add(-age),
		RestoreSeconds: scalarGauge(in.Payload[restoreMetricName]),
		BusyShare:      scalarGauge(in.Payload[busyMetricName]),
	}
	for cachedTokens, knots := range byCached {
		ordered := make([]*knot, 0, len(knots))
		for _, k := range knots {
			if k.hasSeconds && k.hasIdle {
				ordered = append(ordered, k)
			}
		}
		if len(ordered) == 0 {
			continue
		}
		sort.Slice(ordered, func(i, j int) bool { return ordered[i].newTokens < ordered[j].newTokens })
		curve := attrforecast.Curve{
			CachedTokens: cachedTokens,
			NewTokens:    make([]int, len(ordered)),
			Seconds:      make([]float64, len(ordered)),
			IdleSeconds:  make([]float64, len(ordered)),
		}
		for i, k := range ordered {
			curve.NewTokens[i], curve.Seconds[i], curve.IdleSeconds[i] = k.newTokens, k.seconds, k.idle
		}
		forecast.Curves = append(forecast.Curves, curve)
	}
	sort.Slice(forecast.Curves, func(i, j int) bool {
		return forecast.Curves[i].CachedTokens < forecast.Curves[j].CachedTokens
	})
	e.slot.Put(in.Endpoint.GetAttributes(), forecast)
	return nil
}

func knotLabels(m *dto.Metric) (newTokens, cachedTokens int, err error) {
	var haveNew, haveCached bool
	for _, l := range m.GetLabel() {
		switch l.GetName() {
		case newTokensLabel:
			newTokens, err = strconv.Atoi(l.GetValue())
			haveNew = true
		case cachedTokensLabel:
			cachedTokens, err = strconv.Atoi(l.GetValue())
			haveCached = true
		}
		if err != nil {
			return 0, 0, fmt.Errorf("label %q: %w", l.GetName(), err)
		}
	}
	if !haveNew || !haveCached {
		return 0, 0, fmt.Errorf("sample without %q and %q labels", newTokensLabel, cachedTokensLabel)
	}
	return newTokens, cachedTokens, nil
}

// scalarGauge returns the value of an unlabeled gauge, or 0 when the engine
// does not publish it.
func scalarGauge(fam *dto.MetricFamily) float64 {
	if fam == nil || len(fam.GetMetric()) == 0 {
		return 0
	}
	return fam.GetMetric()[0].GetGauge().GetValue()
}
