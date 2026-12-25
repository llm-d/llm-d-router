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
	"cmp"
	"errors"
	"fmt"
	"maps"
	"slices"
	"time"

	"github.com/go-logr/logr"

	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkfc "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	extractormetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/saturationdetector/composite"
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

// chartSyncInterval is the syncInterval that the Helm charts set for p2p-syncer.
const chartSyncInterval = 20 * time.Millisecond

// ValidateScrapeSharding rejects staleness thresholds that are not above the
// fallback time of a sharded source. Up to that age a replica relies on the
// scrapes of its peers, so a lower threshold would mark healthy endpoints stale,
// and by default utilization-detector counts those as saturated. Call it when
// peer discovery is configured: a replica without peers scrapes every endpoint.
func ValidateScrapeSharding(handle fwkplugin.Handle, dataConfig *datalayer.Config, metricsStalenessThreshold time.Duration) error {
	sharded := datalayer.ShardedSources(dataConfig, handle.RefreshMetricsInterval())
	if len(sharded) == 0 {
		return nil
	}
	src := slices.MaxFunc(sharded, func(a, b datalayer.ShardedSource) int { return cmp.Compare(a.Fallback(), b.Fallback()) })
	var errs []error
	check := func(setting string, threshold time.Duration) {
		if threshold > src.Fallback() {
			return
		}
		fix := fmt.Sprintf("raise the threshold above %s", src.Fallback())
		faster := src
		faster.SyncInterval = chartSyncInterval
		if threshold > faster.Fallback() {
			fix = fmt.Sprintf("lower dataLayer.crossReplica.syncInterval (%s gives %s) or %s", faster.SyncInterval, faster.Fallback(), fix)
		}
		errs = append(errs, fmt.Errorf("%s is %s, but an EPP replica relies on its peers' scrapes until they are %s old "+
			"(source %s polls every %s, crossReplica.syncInterval is %s): %s",
			setting, threshold, src.Fallback(), src.Name, src.Interval, src.SyncInterval, fix))
	}
	check("--metrics-staleness-threshold", metricsStalenessThreshold)
	plugins := handle.GetAllPluginsWithNames()
	for _, name := range slices.Sorted(maps.Keys(plugins)) {
		// max-saturation-detector repeats a threshold of its children, and each child is a plugin of its own here.
		if plugins[name].TypedName().Type == composite.MaxSaturationDetectorType {
			continue
		}
		// utilization-detector and utilization-filter.
		if p, ok := plugins[name].(fwkfc.MetricsStalenessReporter); ok && p.MetricsStalenessThreshold() > 0 {
			check("metricsStalenessThreshold of plugin "+name, p.MetricsStalenessThreshold())
		}
	}
	return errors.Join(errs...)
}
