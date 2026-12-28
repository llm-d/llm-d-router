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

package engine

import (
	"context"
	"encoding/json"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkfc "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/saturationdetector/composite"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/saturationdetector/concurrency"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/saturationdetector/utilization"
)

// fakeSaturationDetector is a saturation detector of any plugin type that reports no load.
type fakeSaturationDetector struct {
	pluginType string
}

func (f *fakeSaturationDetector) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: f.pluginType, Name: "fake"}
}

func (f *fakeSaturationDetector) Saturation(context.Context, []datalayer.Endpoint) float64 {
	return 0
}

// fakeStalenessReporter is a fakeSaturationDetector that reports a staleness threshold.
type fakeStalenessReporter struct {
	fakeSaturationDetector
	threshold time.Duration
}

func (f *fakeStalenessReporter) MetricsStalenessThreshold() time.Duration {
	return f.threshold
}

// maxSaturationDetector returns a max-saturation-detector over the given children.
func maxSaturationDetector(t *testing.T, children ...fwkfc.SaturationDetector) fwkfc.SaturationDetector {
	t.Helper()
	handle := fwkplugin.NewEppHandle(t.Context(), nil)
	names := make([]string, 0, len(children))
	for _, child := range children {
		name := child.TypedName().Name
		handle.AddPlugin(name, child)
		names = append(names, name)
	}
	params, err := json.Marshal(map[string]any{"detectors": names})
	require.NoError(t, err)
	plugin, err := composite.MaxSaturationDetectorFactory("pool-saturation", fwkplugin.StrictDecoder(params), handle)
	require.NoError(t, err)
	return plugin.(fwkfc.SaturationDetector)
}

// TestDeriveEvictionConfirmationGrace checks the grace for each detector kind with
// --refresh-metrics-interval 50ms and --metrics-staleness-threshold 2s. For a detector that
// reports a staleness threshold, the grace uses the larger of the flag and that threshold, also as a
// child of a max-saturation-detector; for other scraped detectors it uses the flag.
func TestDeriveEvictionConfirmationGrace(t *testing.T) {
	tests := []struct {
		name     string
		detector fwkfc.SaturationDetector
		want     time.Duration
	}{
		{
			name: "utilization_default_threshold_keeps_flag",
			detector: utilization.NewDetector("pool-queue",
				utilization.Config{MetricsStalenessThreshold: 200 * time.Millisecond}, logr.Discard()),
			want: 2300 * time.Millisecond,
		},
		{
			name: "utilization_threshold_above_flag",
			detector: utilization.NewDetector("pool-queue",
				utilization.Config{MetricsStalenessThreshold: 5 * time.Second}, logr.Discard()),
			want: 5300 * time.Millisecond,
		},
		{
			name:     "concurrency",
			detector: &fakeSaturationDetector{pluginType: concurrency.ConcurrencyDetectorType},
			want:     10 * time.Millisecond,
		},
		{
			name:     "other_detector_uses_flag",
			detector: &fakeSaturationDetector{pluginType: "custom-detector"},
			want:     2300 * time.Millisecond,
		},
		{
			name: "other_detector_reports_threshold_above_flag",
			detector: &fakeStalenessReporter{
				fakeSaturationDetector: fakeSaturationDetector{pluginType: "custom-detector"},
				threshold:              7 * time.Second,
			},
			want: 7300 * time.Millisecond,
		},
		{
			name: "composite_child_threshold_below_flag",
			detector: maxSaturationDetector(t,
				&fakeSaturationDetector{pluginType: concurrency.ConcurrencyDetectorType},
				utilization.NewDetector("pool-queue",
					utilization.Config{MetricsStalenessThreshold: 200 * time.Millisecond}, logr.Discard())),
			want: 2300 * time.Millisecond,
		},
		{
			name: "composite_child_threshold_above_flag",
			detector: maxSaturationDetector(t,
				&fakeSaturationDetector{pluginType: concurrency.ConcurrencyDetectorType},
				utilization.NewDetector("pool-queue",
					utilization.Config{MetricsStalenessThreshold: 5 * time.Second}, logr.Discard())),
			want: 5300 * time.Millisecond,
		},
		{
			name: "composite_of_concurrency_uses_flag",
			detector: maxSaturationDetector(t,
				&fakeSaturationDetector{pluginType: concurrency.ConcurrencyDetectorType}),
			want: 2300 * time.Millisecond,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			require.Equal(t, tc.want, deriveEvictionConfirmationGrace(tc.detector, 50*time.Millisecond, 2*time.Second))
		})
	}
}
