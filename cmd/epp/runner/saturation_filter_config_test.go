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

package runner

import (
	"fmt"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	runserver "github.com/llm-d/llm-d-router/pkg/epp/server"
)

// TestInjectSaturationFilter loads configs without featureGates and flowControl,
// like the one of #4646. The default saturation detector becomes a filter of the
// profile unless the profile opts out, and flow control keeps it either way.
func TestInjectSaturationFilter(t *testing.T) {
	const config = `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: single-profile-handler
- type: max-score-picker
%sschedulingProfiles:
- name: default
%s  plugins:
%s  - pluginRef: max-score-picker
`
	const appended = "Filters: [utilization-detector/utilization-detector]"
	for _, tc := range []struct {
		name                      string
		pluginType, field, listed string
		want                      string
	}{
		{name: "unset", want: appended},
		{name: "opt_in", field: "  injectSaturationFilter: true\n", want: appended},
		{name: "opt_out", field: "  injectSaturationFilter: false\n", want: "Filters: []"},
		{
			name:       "opt_out_of_a_listed_detector",
			pluginType: "- type: utilization-detector\n",
			field:      "  injectSaturationFilter: false\n",
			listed:     "  - pluginRef: utilization-detector\n",
			want:       appended,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			opts := runserver.NewOptions()
			opts.ConfigText = fmt.Sprintf(config, tc.pluginType, tc.field, tc.listed)
			opts.PoolName = "saturation-filter-test-pool"

			r := NewRunner()
			rawConfig, err := r.parseConfigurationPhaseOne(t.Context(), opts)
			require.NoError(t, err)
			ds := datastore.NewDatastore(t.Context(), r.setupMetricsCollection(opts))
			cfg, err := r.parseConfigurationPhaseTwo(t.Context(), rawConfig, ds, opts.RefreshMetricsInterval)
			require.NoError(t, err)
			require.Contains(t, cfg.SchedulerConfig.String(), tc.want)
			require.Equal(t, "utilization-detector", cfg.SaturationDetector.TypedName().Name)
		})
	}
}
