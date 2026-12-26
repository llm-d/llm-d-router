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

package controller

import (
	"strings"
	"testing"

	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

type panicReleaseDetector struct {
	flowcontrol.SaturationDetector
}

func (*panicReleaseDetector) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "sat", Name: "boom"}
}

func (*panicReleaseDetector) ReserveDispatch(string) bool { return false }
func (*panicReleaseDetector) ReleaseDispatch(string) bool { panic("release boom") }

func TestFlowController_ReleaseDispatchReservationPanicRecovers(t *testing.T) {
	metrics.Register()
	metrics.Reset()
	t.Cleanup(metrics.Reset)

	logs := &strings.Builder{}
	fc := &FlowController{
		logger:             logutil.NewTestLoggerWithWriter(logs),
		saturationDetector: &panicReleaseDetector{},
	}

	fc.ReleaseDispatchReservation("req-1")

	assert.Contains(t, logs.String(), "Plugin panicked")
	require.NoError(t, testutil.GatherAndCompare(ctrlmetrics.Registry, strings.NewReader(`
# HELP llm_d_epp_plugin_panics_total [ALPHA] Total number of plugin panics recovered, by extension point, plugin type and plugin name.
# TYPE llm_d_epp_plugin_panics_total counter
llm_d_epp_plugin_panics_total{extension_point="SaturationDetector",plugin_name="boom",plugin_type="sat"} 1
`), "llm_d_epp_plugin_panics_total"))
}
