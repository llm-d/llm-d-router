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
	"maps"
	"slices"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"

	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

func TestRegisteredPluginsHandleEmptyStrictDecoderWithoutPanic(t *testing.T) {
	engine.RegisterInTreePlugins()

	require.NotEmpty(t, fwkplugin.Registry)
	require.NotEmpty(t, fwkplugin.PluginsWithPluginDependencies)

	for _, pluginType := range slices.Sorted(maps.Keys(fwkplugin.Registry)) {
		factory := fwkplugin.Registry[pluginType]
		subtest := "factory_" + strings.NewReplacer("-", "_", "/", "_").Replace(pluginType)
		t.Run(subtest, func(t *testing.T) {
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			handle := fwkplugin.NewEppHandle(ctx, func() []types.NamespacedName { return nil })

			require.NotPanics(t, func() {
				_, _ = factory(pluginType, fwkplugin.StrictDecoder(nil), handle)
			}, "factory for %q panicked with empty StrictDecoder", pluginType)
		})
	}

	for _, pluginType := range slices.Sorted(maps.Keys(fwkplugin.PluginsWithPluginDependencies)) {
		parser := fwkplugin.PluginsWithPluginDependencies[pluginType]
		subtest := "config_parser_" + strings.NewReplacer("-", "_", "/", "_").Replace(pluginType)
		t.Run(subtest, func(t *testing.T) {
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			handle := fwkplugin.NewEppHandle(ctx, func() []types.NamespacedName { return nil })

			require.NotPanics(t, func() {
				_, _ = parser(fwkplugin.StrictDecoder(nil), handle)
			}, "config parser for %q panicked with empty StrictDecoder", pluginType)
		})
	}
}
