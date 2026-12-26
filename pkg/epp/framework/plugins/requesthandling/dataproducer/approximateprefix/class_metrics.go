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

package approximateprefix

import (
	"errors"
	"fmt"

	"github.com/prometheus/client_golang/prometheus"
	compbasemetrics "k8s.io/component-base/metrics"

	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	eppmetrics "github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

const (
	cacheClassHit     = "hit"
	cacheClassMiss    = "miss"
	cacheClassUnready = "unready"
)

var (
	cacheClassRequests = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "cache_class_requests_total",
			Help: metricsutil.HelpMsgWithStability(
				"Requests classified before admission, by cache class.", compbasemetrics.ALPHA),
		},
		[]string{"plugin_name", "plugin_type", "cache_class"},
	)

	cacheClassMatchRatio = prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "cache_class_match_ratio",
			Help: metricsutil.HelpMsgWithStability(
				"Block match ratio at admission for requests whose class is hit or miss.",
				compbasemetrics.ALPHA),
			Buckets: []float64{0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0},
		},
		[]string{"plugin_name", "plugin_type"},
	)

	cacheClassTurnedAwayRequests = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "cache_class_turned_away_requests_total",
			Help: metricsutil.HelpMsgWithStability(
				"Requests classified and then abandoned before dispatch, by cache class.",
				compbasemetrics.ALPHA),
		},
		[]string{"plugin_name", "plugin_type", "cache_class"},
	)

	cacheClassTurnedAwayTokens = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "cache_class_turned_away_tokens_total",
			Help: metricsutil.HelpMsgWithStability(
				"MatchedTokens on requests classified and then abandoned before dispatch, by cache class.",
				compbasemetrics.ALPHA),
		},
		[]string{"plugin_name", "plugin_type", "cache_class"},
	)

	cacheClassPredictedFraction = prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "cache_class_predicted_matched_fraction",
			Help: metricsutil.HelpMsgWithStability(
				"Fraction of the prompt the selected endpoint was predicted to serve from cache, by that prediction's class.",
				compbasemetrics.ALPHA),
			Buckets: []float64{0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0},
		},
		[]string{"plugin_name", "plugin_type", "cache_class"},
	)

	cacheClassEngineFraction = prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "cache_class_engine_cached_fraction",
			Help: metricsutil.HelpMsgWithStability(
				"Fraction of the prompt reported as cached_tokens, for the same requests as cache_class_predicted_matched_fraction, by predicted class.",
				compbasemetrics.ALPHA),
			Buckets: []float64{0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0},
		},
		[]string{"plugin_name", "plugin_type", "cache_class"},
	)
)

func registerCacheClassMetrics(registerer prometheus.Registerer) error {
	if registerer == nil {
		return errors.New("cache class metrics registerer is required")
	}
	for _, collector := range []prometheus.Collector{
		cacheClassRequests,
		cacheClassMatchRatio,
		cacheClassTurnedAwayRequests,
		cacheClassTurnedAwayTokens,
		cacheClassPredictedFraction,
		cacheClassEngineFraction,
	} {
		if err := registerer.Register(collector); err != nil {
			var already prometheus.AlreadyRegisteredError
			if errors.As(err, &already) && already.ExistingCollector == collector {
				continue
			}
			return fmt.Errorf("register cache class metric: %w", err)
		}
	}
	return nil
}

func initCacheClassSeries(tn plugin.TypedName) {
	for _, class := range []string{cacheClassHit, cacheClassMiss, cacheClassUnready} {
		cacheClassRequests.WithLabelValues(tn.Name, tn.Type, class)
		cacheClassTurnedAwayRequests.WithLabelValues(tn.Name, tn.Type, class)
		cacheClassTurnedAwayTokens.WithLabelValues(tn.Name, tn.Type, class)
		cacheClassPredictedFraction.WithLabelValues(tn.Name, tn.Type, class)
		cacheClassEngineFraction.WithLabelValues(tn.Name, tn.Type, class)
	}
	cacheClassMatchRatio.WithLabelValues(tn.Name, tn.Type)
}

func (p *dataProducer) recordClassAdmission(class CacheClass) {
	label := class.cacheClassLabel()
	cacheClassRequests.WithLabelValues(p.typedName.Name, p.typedName.Type, label).Inc()
	if class.Ready {
		cacheClassMatchRatio.WithLabelValues(p.typedName.Name, p.typedName.Type).Observe(class.MatchRatio)
	}
}

func recordTurnedAway(tn plugin.TypedName, class CacheClass) {
	label := class.cacheClassLabel()
	cacheClassTurnedAwayRequests.WithLabelValues(tn.Name, tn.Type, label).Inc()
	cacheClassTurnedAwayTokens.WithLabelValues(tn.Name, tn.Type, label).Add(float64(class.MatchedTokens))
}

func recordClassFractions(tn plugin.TypedName, class string, predicted, observed float64) {
	cacheClassPredictedFraction.WithLabelValues(tn.Name, tn.Type, class).Observe(predicted)
	cacheClassEngineFraction.WithLabelValues(tn.Name, tn.Type, class).Observe(observed)
}

func (c CacheClass) cacheClassLabel() string {
	if !c.Ready {
		return cacheClassUnready
	}
	if c.Hit {
		return cacheClassHit
	}
	return cacheClassMiss
}

func resetCacheClassMetrics() {
	cacheClassRequests.Reset()
	cacheClassMatchRatio.Reset()
	cacheClassTurnedAwayRequests.Reset()
	cacheClassTurnedAwayTokens.Reset()
	cacheClassPredictedFraction.Reset()
	cacheClassEngineFraction.Reset()
}
