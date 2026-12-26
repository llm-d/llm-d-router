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

package registry

import (
	"context"
	"strings"
	"testing"

	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkfcmocks "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol/mocks"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

func TestFlowRegistry_FairnessNewStatePanicRecovers(t *testing.T) {
	metrics.Register()
	metrics.Reset()
	t.Cleanup(metrics.Reset)

	defaults := newTestPriorityBandPolicyDefaults()
	cfg, err := NewConfig(defaults, WithPriorityBand(&PriorityBandConfig{
		Priority: 0,
		FairnessPolicy: &fwkfcmocks.MockFairnessPolicy{
			TypedNameV:   fwkplugin.TypedName{Type: "fair", Name: "boom"},
			NewStateFunc: func(context.Context) any { panic("state boom") },
		},
	}))
	require.NoError(t, err)

	logs := &strings.Builder{}
	fr := NewFlowRegistry(cfg, logutil.NewTestLoggerWithWriter(logs))

	band, err := fr.PriorityBandAccessor(0)
	require.NoError(t, err)
	assert.Nil(t, band.PolicyState())
	assert.Contains(t, logs.String(), "Plugin panicked")
	require.NoError(t, testutil.GatherAndCompare(ctrlmetrics.Registry, strings.NewReader(`
# HELP llm_d_epp_plugin_panics_total [ALPHA] Total number of plugin panics recovered, by extension point, plugin type and plugin name.
# TYPE llm_d_epp_plugin_panics_total counter
llm_d_epp_plugin_panics_total{extension_point="FairnessPolicy",plugin_name="boom",plugin_type="fair"} 1
`), "llm_d_epp_plugin_panics_total"))
}
