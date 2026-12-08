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

package loader

import (
	"maps"
	"slices"

	"github.com/go-logr/logr"

	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	extractormetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/saturationdetector/utilization"
)

// warnStaleScrapeIntervals logs a warning for each utilization detector whose
// metricsStalenessThreshold is shorter than the interval of a polling source
// that sets its own interval and runs the core metrics extractor, since that
// extractor sets the scrape time the detector ages. Sources without their own
// interval run at least every --refresh-metrics-interval, which the detector
// factory checks.
func warnStaleScrapeIntervals(handle fwkplugin.Handle, dataConfig *datalayer.Config, logger logr.Logger) {
	intervals := datalayer.PollingIntervals(dataConfig, handle.RefreshMetricsInterval())
	plugins := handle.GetAllPluginsWithNames()
	for _, name := range slices.Sorted(maps.Keys(plugins)) {
		detector, ok := plugins[name].(*utilization.Detector)
		if !ok {
			continue
		}
		threshold := detector.MetricsStalenessThreshold()
		for _, src := range dataConfig.Sources {
			disp, ok := src.Plugin.(fwkdl.PollingDispatcher)
			if !ok || disp.Interval() <= 0 || !slices.ContainsFunc(src.Extractors, isCoreMetricsExtractor) {
				continue
			}
			if interval := intervals[disp.TypedName().Name]; interval > threshold {
				logger.Info("Warning: metrics source interval exceeds metricsStalenessThreshold; "+
					"metrics will be stale between polls",
					"detector", name,
					"source", disp.TypedName().Name,
					"interval", interval.String(),
					"metricsStalenessThreshold", threshold.String())
			}
		}
	}
}

func isCoreMetricsExtractor(p fwkplugin.Plugin) bool {
	return p.TypedName().Type == extractormetrics.MetricsExtractorType
}
