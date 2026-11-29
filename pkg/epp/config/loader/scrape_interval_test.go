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
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/go-logr/logr/funcr"
	"github.com/stretchr/testify/require"

	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	attrgpu "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/gpu"
	extdcgm "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/dcgm"
	srcdcgm "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/dcgm"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/saturationdetector/utilization"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

// metricsSourceConfigText runs the core metrics extractor on a metrics source
// with the interval given by the first verb. The second verb adds plugin specs.
const metricsSourceConfigText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: metrics-data-source
  parameters:
    interval: "%s"
- type: core-metrics-extractor
%s
dataLayer:
  sources:
  - pluginRef: metrics-data-source
    extractors:
    - pluginRef: core-metrics-extractor
`

// dcgmSourceConfigText is the dcgm-data-source README example. The default
// metrics source is injected next to it and scrapes every base tick.
const dcgmSourceConfigText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: dcgm-data-source
  name: dcgm-source
  parameters:
    port: 9400
    useNodeAddress: true
    interval: "1s"
- type: dcgm-extractor
  name: dcgm-extractor
dataLayer:
  sources:
  - pluginRef: dcgm-source
    extractors:
    - pluginRef: dcgm-extractor
`

// TestScrapeIntervalStalenessWarning verifies that a source running the core
// metrics extractor less often than a utilization detector's
// metricsStalenessThreshold logs a warning naming the detector, the source, its
// effective interval and the threshold, and that no other config warns.
func TestScrapeIntervalStalenessWarning(t *testing.T) {
	// Not parallel because it modifies the global plugin registry.
	registerTestPlugins(t)
	fwkplugin.Register(utilization.UtilizationDetectorType, fwkplugin.StabilityStable, utilization.UtilizationDetectorFactory)
	fwkplugin.Register(srcdcgm.DCGMDataSourceType, fwkplugin.StabilityAlpha, srcdcgm.DCGMDataSourceFactory)
	fwkplugin.Register(attrgpu.DCGMExtractorType, fwkplugin.StabilityAlpha, extdcgm.DCGMExtractorFactory)

	const raisedThreshold = `- type: utilization-detector
  parameters:
    metricsStalenessThreshold: 2s`

	tests := []struct {
		name         string
		configText   string
		wantWarnings []string
	}{
		{
			name:       "interval_above_threshold",
			configText: fmt.Sprintf(metricsSourceConfigText, "1s", ""),
			wantWarnings: []string{
				`"detector"="utilization-detector" "source"="metrics-data-source" "interval"="1s" "metricsStalenessThreshold"="200ms"`,
			},
		},
		{
			// 230ms rounds to five 50ms base ticks.
			name:       "rounded_interval_above_threshold",
			configText: fmt.Sprintf(metricsSourceConfigText, "230ms", ""),
			wantWarnings: []string{
				`"detector"="utilization-detector" "source"="metrics-data-source" "interval"="250ms" "metricsStalenessThreshold"="200ms"`,
			},
		},
		{
			name:       "interval_equals_threshold",
			configText: fmt.Sprintf(metricsSourceConfigText, "200ms", ""),
		},
		{
			name:       "threshold_above_interval",
			configText: fmt.Sprintf(metricsSourceConfigText, "1s", raisedThreshold),
		},
		{
			name:       "every_base_tick",
			configText: fmt.Sprintf(metricsSourceConfigText, "", ""),
		},
		{
			// The DCGM source does not run the core metrics extractor, so its
			// interval does not age the metrics the detector reads.
			name:       "slow_source_without_core_metrics",
			configText: dcgmSourceConfigText,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			warnings := scrapeIntervalWarnings(t, tc.configText, testutils.NewTestHandle(t.Context()))

			require.Len(t, warnings, len(tc.wantWarnings), "warnings: %v", warnings)
			for i, want := range tc.wantWarnings {
				require.Contains(t, warnings[i], want)
			}
		})
	}
}

// TestScrapeIntervalStalenessWarningSlowBaseTick runs with
// --refresh-metrics-interval=1s. A source interval below it lowers the base
// tick, and the warning reports the interval the runtime dispatches the source
// at. A source without its own interval is left to the detector factory, which
// warns about the flag itself.
func TestScrapeIntervalStalenessWarningSlowBaseTick(t *testing.T) {
	// Not parallel because it modifies the global plugin registry.
	registerTestPlugins(t)
	fwkplugin.Register(utilization.UtilizationDetectorType, fwkplugin.StabilityStable, utilization.UtilizationDetectorFactory)

	tests := []struct {
		name         string
		interval     string
		wantWarnings []string
	}{
		{
			name:         "source_interval_lowers_base_tick",
			interval:     "230ms",
			wantWarnings: []string{`"source"="metrics-data-source" "interval"="230ms"`},
		},
		{
			name:     "no_source_interval",
			interval: "",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			handle := fwkplugin.NewEppHandle(t.Context(), nil, fwkplugin.WithRefreshMetricsInterval(time.Second))
			warnings := scrapeIntervalWarnings(t, fmt.Sprintf(metricsSourceConfigText, tc.interval, ""), handle)

			require.Len(t, warnings, len(tc.wantWarnings), "warnings: %v", warnings)
			for i, want := range tc.wantWarnings {
				require.Contains(t, warnings[i], want)
			}
		})
	}
}

// scrapeIntervalWarnings loads configText with handle and returns the staleness
// warnings InstantiateAndConfigure logs at the default verbosity.
func scrapeIntervalWarnings(t *testing.T, configText string, handle fwkplugin.Handle) []string {
	t.Helper()
	var warnings []string
	logger := funcr.New(func(_, args string) {
		if strings.Contains(args, "metrics source interval exceeds metricsStalenessThreshold") {
			warnings = append(warnings, args)
		}
	}, funcr.Options{})

	rawConfig, _, err := LoadRawConfig([]byte(configText), logger)
	require.NoError(t, err)
	_, err = InstantiateAndConfigure(rawConfig, handle, logger)
	require.NoError(t, err)
	return warnings
}
