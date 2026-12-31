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

package policyguard

import (
	"strings"
	"testing"

	"github.com/go-logr/logr/funcr"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"sigs.k8s.io/controller-runtime/pkg/log"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

type panicPolicy struct{}

func (panicPolicy) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "panic", Name: "boom"}
}

func (panicPolicy) less() bool { panic("no deadline") }

func TestRecover(t *testing.T) {
	metrics.Register()
	metrics.Reset()
	t.Cleanup(metrics.Reset)
	var logged string
	oldLog := log.Log
	log.Log = funcr.New(func(_, args string) { logged += args }, funcr.Options{})
	t.Cleanup(func() { log.Log = oldLog })

	compare := func() (less, ok bool) {
		defer Recover("OrderingPolicy", panicPolicy{})
		return panicPolicy{}.less(), true
	}
	_, ok := compare()
	assert.False(t, ok, "the guarded function returns its zero results")

	assert.Contains(t, logged, `"error"="no deadline" "extensionPoint"="OrderingPolicy" "plugin"="boom/panic"`)
	assert.Contains(t, logged, "policyguard.panicPolicy.less", "the stack shows where the policy panicked")

	require.NoError(t, testutil.GatherAndCompare(ctrlmetrics.Registry, strings.NewReader(`
# HELP llm_d_epp_plugin_panics_total [ALPHA] Total number of plugin panics recovered, by extension point, plugin type and plugin name.
# TYPE llm_d_epp_plugin_panics_total counter
llm_d_epp_plugin_panics_total{extension_point="OrderingPolicy",plugin_name="boom",plugin_type="panic"} 1
`), "llm_d_epp_plugin_panics_total"))
}
