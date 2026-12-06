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
	"context"
	"fmt"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/completionrate"
	runserver "github.com/llm-d/llm-d-router/pkg/epp/server"
)

// A prefix-cache-affinity-filter with a queue wait consumes the completion
// rate, so a config that does not list completion-rate-producer still loads,
// with the producer created as the default; the backlog estimate creates none.
func TestCompletionRateProducerCreatedForQueueWait(t *testing.T) {
	for _, test := range []struct {
		name         string
		ttftEstimate string
		wantProducer bool
	}{
		{name: "full estimate with a queue wait", ttftEstimate: "full", wantProducer: true},
		{name: "backlog estimate", ttftEstimate: "backlog", wantProducer: false},
	} {
		t.Run(test.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()

			opts := runserver.NewOptions()
			opts.ConfigText = fmt.Sprintf(`apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: prefix-cache-affinity-filter
  parameters:
    maxTTFTPenaltyMs: 2000
    ttftEstimate: %s
    maxNumSeqs: 64
- type: random-picker
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: prefix-cache-affinity-filter
  - pluginRef: random-picker
`, test.ttftEstimate)
			opts.PoolName = "completion-rate-test-pool"

			r := NewRunner()
			rawConfig, err := r.parseConfigurationPhaseOne(ctx, opts)
			require.NoError(t, err)
			ds := datastore.NewDatastore(ctx, r.setupMetricsCollection(opts))
			_, err = r.parseConfigurationPhaseTwo(ctx, rawConfig, ds, opts.RefreshMetricsInterval)
			require.NoError(t, err)

			_, ok := r.PluginHandle.Plugin(completionrate.CompletionRateProducerType).(*completionrate.Producer)
			require.Equal(t, test.wantProducer, ok)
		})
	}
}
